import os
import socket
import subprocess
import sys
import threading
import time

import psycopg
import pytest

from einvoice.adapters.postgres.commands import PostgresCommandLog
from einvoice.adapters.postgres.locks import PostgresLockService
from einvoice.adapters.postgres.notify import CHANNEL, PostgresWaker
from einvoice.conformance.contracts import WakerContract
from einvoice.tests.test_replica_claims import (
    BACKLOG,
    REPLICAS,
    REPO_ROOT,
    SHARE,
    _dsn_with_application_name,
    _run_two_replicas,
)
from einvoice.worker import Chore, Worker, every

pytestmark = pytest.mark.postgres


def _notify(dsn):
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(f"NOTIFY {CHANNEL}")


class TestPostgresWaker(WakerContract):
    @pytest.fixture(autouse=True)
    def _db(self, clean_db, postgres_dsn):
        self.dsn = postgres_dsn

    def make_waker(self):
        return PostgresWaker(self.dsn), lambda: _notify(self.dsn)


def _closed_port_dsn() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return f"postgresql://u:hunter2@127.0.0.1:{port}/x"


def test_construction_against_an_unreachable_dsn_neither_raises_nor_leaks_the_password(capsys):
    dsn = _closed_port_dsn()

    started = time.monotonic()
    waker = PostgresWaker(dsn)
    try:
        assert waker.wait(1.0) is False
        assert time.monotonic() - started < 5.0
    finally:
        waker.close()

    assert "hunter2" not in capsys.readouterr().err


def test_a_listen_failure_after_connecting_does_not_leak_the_connection(monkeypatch, postgres_dsn):
    closed = []
    real_connect = psycopg.connect

    def _connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        real_execute = conn.execute
        real_close = conn.close

        def _execute(query, *a, **kw):
            if isinstance(query, str) and query.startswith("LISTEN"):
                raise psycopg.OperationalError("simulated LISTEN failure")
            return real_execute(query, *a, **kw)

        def _close(*a, **kw):
            closed.append(True)
            return real_close(*a, **kw)

        conn.execute = _execute
        conn.close = _close
        return conn

    monkeypatch.setattr(psycopg, "connect", _connect)

    waker = PostgresWaker(postgres_dsn)
    try:
        assert closed == [True]
    finally:
        waker.close()


def test_a_landing_insert_wakes_the_waker(clean_db, postgres_dsn):
    waker = PostgresWaker(postgres_dsn)
    try:
        with clean_db.connection() as conn:
            conn.execute(
                "INSERT INTO invoice_landing (invoice_id, line_no, description) "
                "VALUES ('INV-1', 1, 'aceite')"
            )
            conn.commit()
        assert waker.wait(2.0) is True
    finally:
        waker.close()


def test_a_multi_row_insert_delivers_one_wake(clean_db, postgres_dsn):
    waker = PostgresWaker(postgres_dsn)
    try:
        with clean_db.connection() as conn:
            conn.execute(
                "INSERT INTO invoice_landing (invoice_id, line_no, description) "
                "SELECT 'INV-' || n, 1, 'aceite' FROM generate_series(1, 500) AS n"
            )
            conn.commit()
        assert waker.wait(2.0) is True
        assert waker.wait(0.3) is False
    finally:
        waker.close()


def _terminate_listeners(pool):
    with pool.connection() as conn:
        killed = conn.execute(
            "SELECT count(*) FROM (SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE query LIKE 'LISTEN%%' AND pid <> pg_backend_pid()) terminated"
        ).fetchone()[0]
        conn.commit()
    assert killed, "no listening backend found to terminate"


def _wait_until_listening(pool, *, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with pool.connection() as conn:
            (listening,) = conn.execute(
                "SELECT EXISTS (SELECT 1 FROM pg_stat_activity "
                "WHERE query LIKE 'LISTEN%%' AND pid <> pg_backend_pid())"
            ).fetchone()
            conn.commit()
        if listening:
            return True
        time.sleep(0.05)
    return False


def test_a_lost_listen_connection_is_reconnected(clean_db, postgres_dsn):
    waker = PostgresWaker(postgres_dsn)
    try:
        _terminate_listeners(clean_db)
        assert waker.wait(1.0) is False

        time.sleep(1.2)

        def _notify_once_reconnected():
            if _wait_until_listening(clean_db):
                _notify(postgres_dsn)

        threading.Thread(target=_notify_once_reconnected).start()
        assert waker.wait(5.0) is True
    finally:
        waker.close()


def _launch_worker(postgres_dsn, tmp_path, actor, flags):
    dsn = _dsn_with_application_name(postgres_dsn, actor)
    env = os.environ.copy()
    env["EINVOICE_ACTOR"] = actor
    argv = [
        sys.executable,
        "-m",
        "einvoice",
        "worker",
        "--once",
        "--dsn",
        dsn,
        "--limit",
        str(SHARE),
        "--cache-mode",
        "off",
        "--heartbeat",
        str(tmp_path / f"{actor}.heartbeat"),
        "--no-tier3",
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


def _assert_the_backlog_drained_once(pool, outcomes):
    for actor, outcome in outcomes.items():
        assert outcome["returncode"] == 0, (
            f"{actor} exited {outcome['returncode']}: {outcome['stderr']}"
        )

    with pool.connection() as conn:
        (unfinished,) = conn.execute(
            "SELECT count(*) FROM invoice_items WHERE state IN ('PENDING', 'PROCESSING')"
        ).fetchone()
        (total,) = conn.execute("SELECT count(*) FROM invoice_items").fetchone()
        actors = {
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT actor FROM command_runs WHERE command = 'classify'"
            ).fetchall()
        }
    assert unfinished == 0
    assert total == BACKLOG
    assert actors == {replica["actor"] for replica in REPLICAS}


def test_two_worker_processes_partition_the_backlog(clean_db, postgres_dsn, tmp_path):
    def launch(actor, flags):
        return _launch_worker(postgres_dsn, tmp_path, actor, flags)

    outcomes = _run_two_replicas(clean_db, launch)
    _assert_the_backlog_drained_once(clean_db, outcomes)


def test_a_review_no_taxonomy_recognizes_does_not_spin_the_worker(clean_db, postgres_dsn, tmp_path):
    with clean_db.connection() as conn:
        conn.execute(
            """
            INSERT INTO invoice_items (
                invoice_id, line_no, description, normalized_description,
                is_numeric_only, state, final_category, final_confidence,
                final_source, taxonomy_version, finalized_at,
                reviewed_category, reviewed_by, reviewed_at
            ) VALUES (
                'INV-STUCK', 1, 'aceite de oliva', 'aceite de oliva', false,
                'REVIEWED', 'alimentos', 0.4, 'tier1', 'v1', now(),
                'no_such_category', 'reviewer', now()
            )
            """
        )
        conn.commit()

    env = os.environ.copy()
    env["EINVOICE_ACTOR"] = "stuck-review-test"
    argv = [
        sys.executable,
        "-m",
        "einvoice",
        "worker",
        "--once",
        "--dsn",
        postgres_dsn,
        "--cache-mode",
        "off",
        "--no-tier2",
        "--no-tier3",
        "--heartbeat",
        str(tmp_path / "heartbeat"),
    ]
    completed = subprocess.run(
        argv,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr

    with clean_db.connection() as conn:
        (harvests,) = conn.execute(
            "SELECT count(*) FROM command_runs WHERE command = 'review harvest'"
        ).fetchone()
        (pending,) = conn.execute(
            "SELECT count(*) FROM invoice_items WHERE state = 'REVIEWED'"
        ).fetchone()
        (examples,) = conn.execute("SELECT count(*) FROM reviewed_examples").fetchone()

    assert harvests <= 5, f"{harvests} harvest passes for one review that cannot be recorded"
    assert pending == 1, "the review stays pending, so correcting the row is enough"
    assert examples == 0, "and no unknown category reaches the training corpus"


class _StopOnIdle:
    def __init__(self, stop):
        self._stop = stop

    def wait(self, timeout):
        self._stop.set()
        return False

    def close(self):
        pass


def _record(log, name, fn):
    handle = log.start(name, arguments={}, actor="w", trigger="worker")
    fn()
    log.finish(handle, exit_status=0)


def test_only_one_of_two_workers_runs_a_due_purge(clean_db):
    log = PostgresCommandLog(clean_db)
    runs = []

    def purge():
        runs.append(1)
        time.sleep(0.5)

    def make(stop):
        return Worker(
            jobs=[],
            chores=[Chore("purge", purge, every(3600), lock="worker-purge")],
            waker=_StopOnIdle(stop),
            locks=PostgresLockService(clean_db),
            last_finished=log.last_finished,
            audited=lambda name, fn: _record(log, name, fn),
            heartbeat=lambda: None,
            poll_seconds=1,
        )

    stops = [threading.Event(), threading.Event()]
    threads = [threading.Thread(target=make(stop).run, args=(stop,)) for stop in stops]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    for thread in threads:
        assert not thread.is_alive(), "a worker thread did not finish within the join timeout"

    assert runs == [1]
    assert len(list(log.runs("purge"))) == 1


class _StaleThenLive:
    def __init__(self, log):
        self._log = log
        self._first = True

    def __call__(self, name):
        if self._first:
            self._first = False
            return None
        return self._log.last_finished(name)


def test_a_worker_does_not_rerun_a_purge_a_peer_already_committed(clean_db):
    log = PostgresCommandLog(clean_db)
    runs = []

    def purge():
        runs.append(1)

    def make(stop, last_finished):
        return Worker(
            jobs=[],
            chores=[Chore("purge", purge, every(3600), lock="worker-purge")],
            waker=_StopOnIdle(stop),
            locks=PostgresLockService(clean_db),
            last_finished=last_finished,
            audited=lambda name, fn: _record(log, name, fn),
            heartbeat=lambda: None,
            poll_seconds=1,
        )

    stop1 = threading.Event()
    thread1 = threading.Thread(target=make(stop1, log.last_finished).run, args=(stop1,))
    thread1.start()
    thread1.join(10)
    assert not thread1.is_alive(), "the first worker did not finish within the join timeout"

    stop2 = threading.Event()
    thread2 = threading.Thread(target=make(stop2, _StaleThenLive(log)).run, args=(stop2,))
    thread2.start()
    thread2.join(10)
    assert not thread2.is_alive(), "the second worker did not finish within the join timeout"

    assert runs == [1]
    assert len(list(log.runs("purge"))) == 1


IMAGE = os.environ.get("EINVOICE_TEST_IMAGE")
CONTAINER_DSN = os.environ.get("EINVOICE_TEST_CONTAINER_DSN")
needs_image = pytest.mark.skipif(not IMAGE, reason="set EINVOICE_TEST_IMAGE to a built tag")
needs_container_dsn = pytest.mark.skipif(
    not CONTAINER_DSN, reason="set EINVOICE_TEST_CONTAINER_DSN to the DSN as a container sees it"
)


def _docker(*args, check=True):
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check)


@pytest.mark.docker
@needs_image
@needs_container_dsn
def test_the_worker_container_takes_landed_rows_to_done_unattended(clean_db):
    name = "einvoice-worker-test"
    _docker("rm", "-f", name, check=False)
    _docker(
        "run",
        "-d",
        "--name",
        name,
        "--env",
        f"EINVOICE_DSN={CONTAINER_DSN}",
        "--env",
        "EINVOICE_ACTOR=worker-container-test",
        "--health-cmd",
        "find /tmp/einvoice-worker-heartbeat -mmin -10 | grep -q .",
        "--health-interval",
        "2s",
        "--health-start-period",
        "5s",
        "--health-retries",
        "3",
        "--stop-timeout",
        "60",
        IMAGE,
        "worker",
        "--tier1-confidence",
        "0.9,1.0",
        "--no-tier2",
        "--no-tier3",
        "--poll-seconds",
        "3",
    )
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            with clean_db.connection() as conn:
                (ready,) = conn.execute(
                    "SELECT EXISTS (SELECT 1 FROM command_runs WHERE command = 'worker')"
                ).fetchone()
            if ready:
                break
            time.sleep(1)
        assert ready, _docker("logs", name, check=False).stderr

        with clean_db.connection() as conn:
            conn.execute(
                "INSERT INTO invoice_landing (invoice_id, line_no, description, line_value, currency) "
                "SELECT 'INV-' || n, 1, 'aceite de oliva', 100, 'XTS' FROM generate_series(1, 5) AS n"
            )
            conn.commit()

        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            with clean_db.connection() as conn:
                (done,) = conn.execute(
                    "SELECT count(*) FROM invoice_items WHERE state = 'DONE' AND exported_at IS NOT NULL"
                ).fetchone()
            if done == 5:
                break
            time.sleep(1)
        assert done == 5, _docker("logs", name, check=False).stderr

        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            health = _docker("inspect", "--format", "{{.State.Health.Status}}", name).stdout.strip()
            if health == "healthy":
                break
            time.sleep(1)
        assert health == "healthy"

        with clean_db.connection() as conn:
            triggers = {
                row[0]
                for row in conn.execute(
                    "SELECT DISTINCT trigger FROM command_runs WHERE command IN ('ingest', 'classify', 'output')"
                ).fetchall()
            }
        assert triggers == {"worker"}

        _docker("stop", name)
        exit_code = _docker("inspect", "--format", "{{.State.ExitCode}}", name).stdout.strip()
        assert exit_code == "0", _docker("logs", name, check=False).stderr

        with clean_db.connection() as conn:
            (status,) = conn.execute(
                "SELECT exit_status FROM command_runs WHERE command = 'worker'"
            ).fetchone()
        assert status == 0
    finally:
        _docker("rm", "-f", name, check=False)
