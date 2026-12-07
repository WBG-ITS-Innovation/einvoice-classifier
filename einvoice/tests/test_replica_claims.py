from __future__ import annotations

import os
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pytest

from einvoice import jobs
from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.adapters.postgres.locks import PostgresLockService
from einvoice.tests.test_deployment import IMAGE, needs_image
from einvoice.types import Item

REPO_ROOT = Path(__file__).resolve().parents[2]

BACKLOG = 100
SHARE = 50
BARRIER_TIMEOUT = 60.0
RUN_TIMEOUT = 120.0

LOW_BAND_VALUE = Decimal("100.00")

REPLICAS = (
    {
        "actor": "replica-claim-test-a",
        "flags": ("--tier1-confidence", "0.9,1.0"),
        "final_source": "tier1",
    },
    {
        "actor": "replica-claim-test-b",
        "flags": ("--tier1-confidence", "0.0,0.1", "--tier2-confidence", "0.9,1.0"),
        "final_source": "tier2",
    },
)


def _dsn_with_application_name(dsn: str, application_name: str) -> str:
    parts = urlsplit(dsn)
    query = dict(parse_qsl(parts.query))
    query["application_name"] = application_name
    return urlunsplit(parts._replace(query=urlencode(query)))


def _seed_backlog(pool, count: int) -> None:
    store = PostgresItemStore(pool)
    items = [
        Item(
            invoice_id=f"REPLICA-CLAIM-{n:04d}",
            line_no=1,
            description=f"suministro de oficina variado numero {n}",
            line_value=LOW_BAND_VALUE,
            currency="XTS",
        )
        for n in range(count)
    ]
    inserted = store.insert_items(items)
    assert inserted == count, f"expected to land {count} fresh items, inserted {inserted}"


def _count_advisory_waiters(pool, application_names) -> int:
    with pool.connection() as conn:
        (count,) = conn.execute(
            """
            SELECT count(*) FROM pg_stat_activity
             WHERE application_name = ANY(%s)
               AND wait_event_type = 'Lock'
               AND wait_event = 'advisory'
            """,
            (list(application_names),),
        ).fetchone()
    return count


def _kill_all(procs) -> None:
    for proc in procs.values():
        if proc.poll() is None:
            proc.kill()


def _capture_all(procs) -> str:
    parts = []
    for name, proc in procs.items():
        try:
            out, err = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            out, err = "<did not exit after being killed>", ""
        parts.append(
            f"{name} (exit={proc.returncode}):\n--- stdout ---\n{out}\n--- stderr ---\n{err}"
        )
    return "\n".join(parts)


def _wait_for_the_barrier(pool, procs, timeout: float) -> None:
    names = list(procs)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for name, proc in procs.items():
            if proc.poll() is not None:
                details = _capture_all(procs)
                pytest.fail(f"{name} exited before reaching the barrier\n{details}")
        if _count_advisory_waiters(pool, names) == len(names):
            return
        time.sleep(0.05)

    reached = _count_advisory_waiters(pool, names)
    _kill_all(procs)
    details = _capture_all(procs)
    pytest.fail(
        f"only {reached} of {len(names)} replicas reached the barrier within {timeout}s\n{details}"
    )


def _run_two_replicas(pool, launch):
    _seed_backlog(pool, BACKLOG)

    holder = PostgresLockService(pool)
    with holder.acquire_exclusive(jobs.TAXONOMY_LOCK):
        procs = {
            replica["actor"]: launch(replica["actor"], replica["flags"]) for replica in REPLICAS
        }
        _wait_for_the_barrier(pool, procs, BARRIER_TIMEOUT)

    outcomes = {}
    timed_out = None
    for actor, proc in procs.items():
        try:
            out, err = proc.communicate(timeout=RUN_TIMEOUT)
            outcomes[actor] = {"returncode": proc.returncode, "stdout": out, "stderr": err}
        except subprocess.TimeoutExpired:
            timed_out = actor
            break
    if timed_out is not None:
        _kill_all(procs)
        details = _capture_all(procs)
        pytest.fail(f"{timed_out} did not finish within {RUN_TIMEOUT}s\n{details}")

    return outcomes


def _assert_the_backlog_was_partitioned(pool, outcomes) -> None:
    with pool.connection() as conn:
        (pending,) = conn.execute(
            "SELECT count(*) FROM invoice_items WHERE state = 'PENDING'"
        ).fetchone()
    assert pending == 0, "items were left unclaimed, so the two replicas claimed the same rows."

    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT final_source, count(*) FROM invoice_items GROUP BY final_source"
        ).fetchall()
    histogram = dict(rows)
    expected = {replica["final_source"]: SHARE for replica in REPLICAS}
    assert histogram == expected, f"final_source histogram was {histogram}, expected {expected}"

    for replica in REPLICAS:
        stdout = outcomes[replica["actor"]]["stdout"]
        assert f"processed {SHARE}" in stdout, (
            f"{replica['actor']} did not report 'processed {SHARE}' on stdout:\n{stdout}"
        )

    with pool.connection() as conn:
        (crossed,) = conn.execute(
            """
            SELECT count(*) FROM invoice_items i
            JOIN predictions_log p ON p.item_id = i.id AND p.tier = 'tier2'
            WHERE i.final_source = 'tier1'
            """
        ).fetchone()
    assert crossed == 0, (
        f"{crossed} item(s) whose final_source is tier1 also carry a tier2 predictions_log row"
    )

    actors = [replica["actor"] for replica in REPLICAS]
    with pool.connection() as conn:
        rows = conn.execute(
            """
            SELECT actor, started_at, finished_at, exit_status
              FROM command_runs
             WHERE command = 'classify' AND actor = ANY(%s)
            """,
            (actors,),
        ).fetchall()
    by_actor: dict = {}
    for actor, started_at, finished_at, exit_status in rows:
        by_actor.setdefault(actor, []).append((started_at, finished_at, exit_status))
    for actor in actors:
        runs = by_actor.get(actor, [])
        assert len(runs) == 1, (
            f"expected exactly one command_runs row for {actor}, found {len(runs)}"
        )
        ((_, _, exit_status),) = runs
        assert exit_status == 0, (
            f"{actor}'s classify command_runs row has exit_status {exit_status}"
        )
    ((started_a, finished_a, _),) = by_actor[actors[0]]
    ((started_b, finished_b, _),) = by_actor[actors[1]]
    assert started_a <= finished_b and started_b <= finished_a, (
        f"{actors[0]} ran {started_a} to {finished_a} and {actors[1]} ran "
        f"{started_b} to {finished_b}; those intervals do not intersect, so "
        "the replicas were not actually concurrent."
    )


def _launch_via_subprocess(postgres_dsn, actor, flags):
    dsn = _dsn_with_application_name(postgres_dsn, actor)
    env = os.environ.copy()
    env["EINVOICE_ACTOR"] = actor
    argv = [
        sys.executable,
        "-m",
        "einvoice",
        "classify",
        "--dsn",
        dsn,
        "--limit",
        str(SHARE),
        "--cache-mode",
        "off",
        *flags,
    ]
    return subprocess.Popen(
        argv,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


@pytest.mark.postgres
def test_two_classify_processes_partition_the_backlog(clean_db, postgres_dsn):
    pool = clean_db

    def launch(actor, flags):
        return _launch_via_subprocess(postgres_dsn, actor, flags)

    outcomes = _run_two_replicas(pool, launch)
    _assert_the_backlog_was_partitioned(pool, outcomes)


@pytest.mark.postgres
def test_the_partition_check_fails_when_the_same_items_are_claimed_twice(clean_db, postgres_dsn):
    pool = clean_db
    _seed_backlog(pool, BACKLOG)

    replica_a, replica_b = REPLICAS

    proc_a = _launch_via_subprocess(postgres_dsn, replica_a["actor"], replica_a["flags"])
    try:
        out_a, err_a = proc_a.communicate(timeout=RUN_TIMEOUT)
    except subprocess.TimeoutExpired:
        proc_a.kill()
        pytest.fail(f"replica A did not finish within {RUN_TIMEOUT}s")
    assert proc_a.returncode == 0, f"replica A failed:\n{out_a}\n{err_a}"

    with pool.connection() as conn:
        conn.execute(
            """
            UPDATE invoice_items
               SET state = 'PENDING', final_source = NULL, final_category = NULL,
                   final_confidence = NULL, finalized_at = NULL
             WHERE state = 'DONE'
            """
        )
        conn.commit()

    proc_b = _launch_via_subprocess(postgres_dsn, replica_b["actor"], replica_b["flags"])
    try:
        out_b, err_b = proc_b.communicate(timeout=RUN_TIMEOUT)
    except subprocess.TimeoutExpired:
        proc_b.kill()
        pytest.fail(f"replica B did not finish within {RUN_TIMEOUT}s")
    assert proc_b.returncode == 0, f"replica B failed:\n{out_b}\n{err_b}"

    outcomes = {
        replica_a["actor"]: {"returncode": proc_a.returncode, "stdout": out_a, "stderr": err_a},
        replica_b["actor"]: {"returncode": proc_b.returncode, "stdout": out_b, "stderr": err_b},
    }
    with pytest.raises(AssertionError, match="unclaimed"):
        _assert_the_backlog_was_partitioned(pool, outcomes)


CONTAINER_DSN = os.environ.get("EINVOICE_TEST_CONTAINER_DSN")
needs_container_dsn = pytest.mark.skipif(
    not CONTAINER_DSN,
    reason="set EINVOICE_TEST_CONTAINER_DSN to a DSN reachable from inside a "
    "container to run this test",
)


def _launch_via_container(container_dsn, actor, flags):
    dsn = _dsn_with_application_name(container_dsn, actor)
    argv = [
        "docker",
        "run",
        "--rm",
        "--add-host=host.docker.internal:host-gateway",
        "--env",
        f"EINVOICE_ACTOR={actor}",
        IMAGE,
        "classify",
        "--dsn",
        dsn,
        "--limit",
        str(SHARE),
        "--cache-mode",
        "off",
        *flags,
    ]
    return subprocess.Popen(
        argv,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


@pytest.mark.postgres
@pytest.mark.docker
@needs_image
@needs_container_dsn
def test_two_classify_containers_partition_the_backlog(clean_db):
    pool = clean_db

    def launch(actor, flags):
        return _launch_via_container(CONTAINER_DSN, actor, flags)

    outcomes = _run_two_replicas(pool, launch)
    _assert_the_backlog_was_partitioned(pool, outcomes)
