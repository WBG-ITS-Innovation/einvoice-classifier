import argparse
import os
import signal
import threading
import time as clock
from datetime import UTC, datetime, time, timedelta

import pytest

from einvoice import config, jobs
from einvoice.adapters.memory import InMemoryLockService, InMemoryWaker
from einvoice.conformance._fixtures import _items
from einvoice.types import ItemState
from einvoice.worker import (
    MAX_CONSECUTIVE_FAILURES,
    WAIT_SLICE_SECONDS,
    Chore,
    Job,
    Worker,
    daily_at,
    every,
)

NOW = datetime(2026, 9, 15, 12, 0, tzinfo=UTC)

DEFAULT_POLL_SECONDS = float(config.BY_NAME["EINVOICE_WORKER_POLL_SECONDS"].default)


class _Queue:
    def __init__(self, remaining):
        self.remaining = remaining
        self.runs = 0

    def has_work(self):
        return self.remaining > 0

    def run(self):
        self.remaining -= 1
        self.runs += 1
        return f"ran {self.runs}"

    @staticmethod
    def progressed(report):
        return True


class _Spun(BaseException): ...


class _Stuck:
    def __init__(self, bound=50):
        self.runs = 0
        self._bound = bound

    def has_work(self):
        return True

    def run(self):
        self.runs += 1
        if self.runs > self._bound:
            raise _Spun(f"ran {self.runs} times without the loop ever going idle")
        return "offered one, recorded none"

    @staticmethod
    def progressed(report):
        return False


class _StopOnIdle:
    def __init__(self, stop):
        self._stop = stop
        self.waits = 0

    def wait(self, timeout):
        self.waits += 1
        self._stop.set()
        return False

    def close(self):
        pass


def _worker(
    jobs=(),
    chores=(),
    *,
    waker=None,
    stop=None,
    last=None,
    now=NOW,
    heartbeats=None,
    locks=None,
    poll_seconds=WAIT_SLICE_SECONDS,
):
    ran = []
    stop = stop or threading.Event()
    worker = Worker(
        jobs=jobs,
        chores=chores,
        waker=waker or _StopOnIdle(stop),
        locks=locks or InMemoryLockService(),
        last_finished=(last or {}).get,
        audited=lambda name, fn: (ran.append(name), fn())[1],
        heartbeat=lambda: (heartbeats if heartbeats is not None else []).append(1),
        poll_seconds=poll_seconds,
        now=lambda: now,
    )
    return worker, stop, ran


def test_jobs_run_in_table_order_one_chunk_at_a_time():
    queues = {name: _Queue(1) for name in ("ingest", "classify", "output", "tier3 run")}
    jobs = [Job(name, q.has_work, q.run, q.progressed) for name, q in queues.items()]
    worker, stop, ran = _worker(jobs)

    assert worker.run(stop) == 0
    assert ran == ["ingest", "classify", "output", "tier3 run"]


def test_every_job_with_work_gets_a_turn():
    queues = {name: _Queue(2) for name in ("classify", "output", "tier3 run")}
    jobs = [Job(name, q.has_work, q.run, q.progressed) for name, q in queues.items()]
    worker, stop, ran = _worker(jobs)

    worker.run(stop)
    assert ran == ["classify", "output", "tier3 run"] * 2


def test_a_job_without_work_is_skipped_without_losing_its_place():
    classify = _Queue(2)
    output = _Queue(0)
    tier3 = _Queue(2)
    jobs = [
        Job("classify", classify.has_work, classify.run, _Queue.progressed),
        Job("output", output.has_work, output.run, _Queue.progressed),
        Job("tier3 run", tier3.has_work, tier3.run, _Queue.progressed),
    ]
    worker, stop, ran = _worker(jobs)

    worker.run(stop)
    assert ran == ["classify", "tier3 run", "classify", "tier3 run"]


def test_a_job_with_work_but_no_progress_neither_pins_the_worker_nor_moves_next():
    stuck = _Stuck()
    idle = _Queue(0)
    jobs = [
        Job("classify", idle.has_work, idle.run, _Queue.progressed),
        Job("review harvest", stuck.has_work, stuck.run, stuck.progressed),
        Job("tier3 run", idle.has_work, idle.run, _Queue.progressed),
    ]
    worker, _stop, ran = _worker(jobs)
    worker._next = 1

    assert worker._one_pass({}) is None
    assert stuck.runs == 1
    assert worker._next == 1
    assert ran == ["review harvest"]


def test_a_backlog_in_one_job_does_not_starve_a_later_one():
    big = _Queue(100)
    small = _Queue(3)
    jobs = [
        Job("output", big.has_work, big.run, _Queue.progressed),
        Job("tier3 run", small.has_work, small.run, _Queue.progressed),
    ]
    worker, stop, ran = _worker(jobs)

    worker.run(stop)
    assert ran[:6] == ["output", "tier3 run"] * 3
    assert small.runs == 3


def test_tier3_keeps_running_while_nothing_above_it_has_work():
    tier3 = _Queue(3)
    jobs = [
        Job("classify", _Queue(0).has_work, lambda: None, _Queue.progressed),
        Job("tier3 run", tier3.has_work, tier3.run, _Queue.progressed),
    ]
    worker, stop, ran = _worker(jobs)

    worker.run(stop)
    assert ran == ["tier3 run"] * 3


def test_a_landing_wake_during_a_tier3_drain_gets_ingest_next():
    tier3 = _Queue(3)
    ingest = _Queue(0)

    def tier3_run():
        result = tier3.run()
        if tier3.runs == 1:
            ingest.remaining = 1
        return result

    jobs = [
        Job("ingest", ingest.has_work, ingest.run, _Queue.progressed),
        Job("tier3 run", tier3.has_work, tier3_run, _Queue.progressed),
    ]
    worker, stop, ran = _worker(jobs)

    worker.run(stop)
    assert ran == ["tier3 run", "ingest", "tier3 run", "tier3 run"]


def test_a_queue_that_never_drains_still_reaches_the_waker():
    stuck = _Stuck()
    job = Job("review harvest", stuck.has_work, stuck.run, stuck.progressed)
    worker, stop, ran = _worker([job])

    assert worker.run(stop) == 0
    assert stuck.runs == 1, "the chunk is still attempted once per wake"
    assert ran == ["review harvest"], "and still audits the pass it made"


def test_a_stuck_job_does_not_starve_the_one_below_it():
    stuck = _Stuck()
    below = _Queue(2)
    jobs = [
        Job("review harvest", stuck.has_work, stuck.run, stuck.progressed),
        Job("classify", below.has_work, below.run, _Queue.progressed),
    ]
    worker, stop, ran = _worker(jobs)

    assert worker.run(stop) == 0
    assert below.runs == 2
    assert ran == ["review harvest", "classify"] * 2 + ["review harvest"]


def test_a_chunk_that_takes_nothing_does_not_spin():
    taken = []

    def take_nothing():
        taken.append(1)
        if len(taken) > 10:
            raise _Spun(f"ran {len(taken)} empty chunks without the loop going idle")

    worker, stop, _ran = _worker(
        [Job("classify", lambda: True, take_nothing, lambda report: False)]
    )

    assert worker.run(stop) == 0
    assert taken == [1]


_POSITIVE_WORKER_FLAGS = (
    ("--limit", None),
    ("--tier3-chunk", "EINVOICE_WORKER_TIER3_CHUNK"),
    ("--output-chunk", "EINVOICE_WORKER_OUTPUT_CHUNK"),
    ("--poll-seconds", "EINVOICE_WORKER_POLL_SECONDS"),
    ("--janitor-every", "EINVOICE_WORKER_JANITOR_EVERY"),
    ("--metrics-fold-every", "EINVOICE_WORKER_METRICS_FOLD_EVERY"),
    ("--snapshot-every", "EINVOICE_WORKER_SNAPSHOT_EVERY"),
)


def _worker_parser():
    from einvoice.cli import build_parser

    for action in build_parser()._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action.choices["worker"]
    raise AssertionError("no subparsers on the top-level parser")


def test_a_nonpositive_chunk_size_or_interval_is_refused(monkeypatch):
    for flag, variable in _POSITIVE_WORKER_FLAGS:
        for value in ("0", "-5"):
            with pytest.raises(SystemExit):
                _worker_parser().parse_args([flag, value])
            if variable is None:
                continue
            monkeypatch.setenv(variable, value)
            try:
                with pytest.raises(SystemExit):
                    _worker_parser().parse_args([])
            finally:
                monkeypatch.delenv(variable)


def test_the_output_job_exports_in_chunks_of_output_chunk_not_limit(monkeypatch):
    from types import SimpleNamespace

    from einvoice.cli import pipeline

    asked = []

    class _Drain:
        def run(self, store, sink, *, limit, audit=None, now=None):
            asked.append(limit)
            return jobs.ExportReport(offered=0, written=0, marked=0, sink="")

    monkeypatch.setattr(pipeline.jobs, "ExportDrain", _Drain)
    monkeypatch.setattr(pipeline, "_build_sink", lambda target, db_pool: None)
    monkeypatch.setenv("EINVOICE_WORKER_OUTPUT_CHUNK", "7000")
    parts = SimpleNamespace(args=_worker_parser().parse_args(["--limit", "300"]), pool=None)
    parts.store = SimpleNamespace(has_pending=None, has_unexported=None)
    parts.audit = None
    landing = SimpleNamespace(has_unconsumed=None)

    built = pipeline._tier12_jobs(parts, None, landing)
    output = next(job for job in built if job.name == "output")
    output.run()

    assert asked == [7000]


def test_the_metrics_fold_chore_folds_the_workers_pool_and_reports_no_count(monkeypatch):
    from types import SimpleNamespace

    from einvoice import retention
    from einvoice.cli import pipeline

    folded = []

    def fold(pool):
        folded.append(pool)
        return 7

    monkeypatch.setattr(pipeline, "fold_metric_deltas", fold)
    monkeypatch.setenv("EINVOICE_WORKER_METRICS_FOLD_EVERY", "45")
    parts = SimpleNamespace(args=_worker_parser().parse_args([]), pool=object())
    parts.store = parts.audit = parts.log = parts.metrics = None

    chores = pipeline._worker_chores(parts, retention.resolve_retention({}))
    [chore] = [c for c in chores if c.name == "metrics fold"]

    assert chore.run() is None
    assert folded == [parts.pool]
    assert chore.lock == "worker-metrics-fold"
    assert chore.due(NOW - timedelta(seconds=44), NOW) is False
    assert chore.due(NOW - timedelta(seconds=45), NOW) is True


def test_the_backlog_snapshot_chore_records_the_backlog_and_reports_no_count(monkeypatch):
    from types import SimpleNamespace

    from einvoice import retention
    from einvoice.adapters.memory import InMemoryAuditLog, InMemoryItemStore, InMemoryMetricsStore
    from einvoice.cli import pipeline

    store, audit = InMemoryItemStore(), InMemoryAuditLog()
    monkeypatch.setenv("EINVOICE_WORKER_SNAPSHOT_EVERY", "45")
    parts = SimpleNamespace(args=_worker_parser().parse_args([]), pool=object(), log=None)
    parts.store, parts.audit = store, audit
    parts.metrics = InMemoryMetricsStore(store, audit)
    store.insert_items(_items(2))
    for item in store.claim_pending(2):
        store.transition(item, to=ItemState.AWAITING_TIER3, expected=ItemState.PROCESSING)

    chores = pipeline._worker_chores(parts, retention.resolve_retention({}))
    [chore] = [c for c in chores if c.name == "backlog snapshot"]

    assert chore.run() is None, "an int would be recorded as the run's exit status"
    assert [e["awaiting_tier3"] for e in audit.entries("backlog_snapshot")] == [2]
    assert chore.lock == "worker-backlog-snapshot"
    assert chore.due(NOW - timedelta(seconds=44), NOW) is False
    assert chore.due(NOW - timedelta(seconds=45), NOW) is True


def test_the_backlog_snapshot_runs_every_minute_by_default():
    assert _worker_parser().parse_args([]).snapshot_every == 60
    assert config.BY_NAME["EINVOICE_WORKER_SNAPSHOT_EVERY"].default == "60"


def test_the_metrics_fold_runs_every_minute_by_default():
    assert _worker_parser().parse_args([]).metrics_fold_every == 60
    assert config.BY_NAME["EINVOICE_WORKER_METRICS_FOLD_EVERY"].default == "60"


def test_the_output_chunk_defaults_to_its_measured_setting():
    assert _worker_parser().parse_args([]).output_chunk == 5000
    assert config.BY_NAME["EINVOICE_WORKER_OUTPUT_CHUNK"].default == "5000"


def test_every_positivity_guard_on_the_worker_reaches_its_default():
    from einvoice.cli import _positive_float, _positive_int

    guarded = [
        action
        for action in _worker_parser()._actions
        if action.type in (_positive_int, _positive_float)
    ]
    assert guarded, "no positivity guards on the worker parser - has its shape changed?"
    for action in guarded:
        assert action.default is None or isinstance(action.default, str), (
            f"{'/'.join(action.option_strings)} defaults to a "
            f"{type(action.default).__name__}, which argparse never passes through its type"
        )


def test_a_stop_during_the_idle_wait_is_acted_on_within_a_slice():
    stop = threading.Event()
    worker = Worker(
        jobs=[Job("classify", lambda: False, lambda: None, _Queue.progressed)],
        chores=[],
        waker=InMemoryWaker(),
        locks=InMemoryLockService(),
        last_finished=lambda name: None,
        audited=lambda name, fn: fn(),
        heartbeat=lambda: None,
        poll_seconds=DEFAULT_POLL_SECONDS,
        now=lambda: NOW,
    )
    exits = []
    thread = threading.Thread(target=lambda: exits.append(worker.run(stop)), daemon=True)

    thread.start()
    clock.sleep(0.2)
    assert thread.is_alive(), "the loop exited before it ever waited"

    started = clock.monotonic()
    stop.set()
    thread.join(WAIT_SLICE_SECONDS * 4)
    elapsed = clock.monotonic() - started

    assert not thread.is_alive(), (
        f"still waiting {elapsed:.1f}s after the stop, out of a "
        f"{DEFAULT_POLL_SECONDS:.0f}s poll interval"
    )
    assert exits == [0]


def test_the_heartbeat_is_touched_during_the_idle_wait():
    beats = []
    passes = []
    stop = threading.Event()

    class _ThreeSlices:
        waits = 0

        def wait(self, timeout):
            self.waits += 1
            if self.waits == 3:
                stop.set()
            return False

        def close(self):
            pass

    def has_work():
        passes.append(1)
        return False

    worker, stop, _ran = _worker(
        [Job("classify", has_work, lambda: None, _Queue.progressed)],
        waker=_ThreeSlices(),
        stop=stop,
        heartbeats=beats,
        poll_seconds=WAIT_SLICE_SECONDS * 3,
    )
    worker.run(stop)

    assert passes == [1], "three waits inside one idle sleep, not three passes"
    assert len(beats) == 3, "touched once per pass and once between slices"


def test_an_unwritable_heartbeat_is_counted_rather_than_fatal():
    def boom():
        raise OSError("read-only file system")

    worker = Worker(
        jobs=[],
        chores=[],
        waker=InMemoryWaker(),
        locks=InMemoryLockService(),
        last_finished=lambda name: None,
        audited=lambda name, fn: fn(),
        heartbeat=boom,
        poll_seconds=0.0,
        now=lambda: NOW,
    )

    assert worker.run(threading.Event()) == 1


def test_an_idle_iteration_runs_nothing_and_touches_the_heartbeat():
    beats = []
    worker, stop, ran = _worker(
        [Job("classify", lambda: False, lambda: None, _Queue.progressed)],
        heartbeats=beats,
    )

    worker.run(stop)
    assert ran == []
    assert beats == [1]


def test_a_chore_runs_when_due_and_not_before():
    janitor = _Queue(99)
    chore = Chore("janitor", janitor.run, every(3600), lock="worker-janitor")

    worker, stop, ran = _worker(chores=[chore], last={"janitor": NOW - timedelta(minutes=10)})
    worker.run(stop)
    assert ran == []

    worker, stop, ran = _worker(chores=[chore], last={"janitor": NOW - timedelta(hours=2)})
    worker.run(stop)
    assert ran == ["janitor"]


def test_a_chore_that_never_ran_is_due():
    chore = Chore("janitor", lambda: None, every(3600), lock="worker-janitor")
    worker, stop, ran = _worker(chores=[chore])
    worker.run(stop)
    assert ran == ["janitor"]


def test_a_chore_runs_once_per_interval():
    chore = Chore("janitor", lambda: None, every(3600), lock="worker-janitor")
    stop = threading.Event()

    class _TwoIdles:
        waits = 0

        def wait(self, timeout):
            self.waits += 1
            if self.waits == 2:
                stop.set()
            return False

        def close(self):
            pass

    worker, stop, ran = _worker(chores=[chore], waker=_TwoIdles(), stop=stop)
    worker.run(stop)
    assert ran == ["janitor"]


def test_a_chore_held_by_a_peer_is_skipped_for_the_interval():
    runs = []
    chore = Chore("purge", lambda: runs.append(1), daily_at(time(3, 30)), lock="worker-purge")
    locks = InMemoryLockService()
    stop = threading.Event()

    class _ReleaseThenIdle:
        waits = 0

        def wait(self, timeout):
            self.waits += 1
            if self.waits == 1:
                held.__exit__(None, None, None)
            else:
                stop.set()
            return False

        def close(self):
            pass

    held = locks.acquire_exclusive("worker-purge", timeout=0)
    held.__enter__()
    worker, stop, ran = _worker(chores=[chore], locks=locks, waker=_ReleaseThenIdle(), stop=stop)
    worker.run(stop)
    assert ran == []
    assert runs == []


def test_a_chore_re_reads_the_log_under_the_lock():
    answers = iter([None, NOW - timedelta(seconds=1)])
    chore = Chore("purge", lambda: None, every(3600), lock="worker-purge")
    stop = threading.Event()
    worker = Worker(
        jobs=[],
        chores=[chore],
        waker=_StopOnIdle(stop),
        locks=InMemoryLockService(),
        last_finished=lambda name: next(answers),
        audited=lambda name, fn: pytest.fail("ran a chore a peer had just finished"),
        heartbeat=lambda: None,
        poll_seconds=300,
        now=lambda: NOW,
    )
    assert worker.run(stop) == 0


def test_daily_at_is_due_once_the_local_slot_has_passed():
    due = daily_at(time(3, 30))
    local_now = datetime(2026, 9, 15, 12, 0).astimezone()
    slot_today = local_now.replace(hour=3, minute=30, second=0, microsecond=0)

    assert due(None, local_now) is True
    assert due(slot_today - timedelta(minutes=1), local_now) is True
    assert due(slot_today + timedelta(minutes=1), local_now) is False


def test_daily_at_before_the_slot_counts_yesterdays_run():
    due = daily_at(time(3, 30))
    local_now = datetime(2026, 9, 15, 1, 0).astimezone()
    yesterday_slot = local_now.replace(hour=3, minute=30, second=0, microsecond=0) - timedelta(
        days=1
    )

    assert due(yesterday_slot + timedelta(minutes=1), local_now) is False
    assert due(yesterday_slot - timedelta(minutes=1), local_now) is True


def test_stop_ends_the_loop_after_the_chunk_in_flight():
    stop = threading.Event()
    first = _Queue(5)
    second = _Queue(5)

    def first_run():
        stop.set()
        return first.run()

    jobs = [
        Job("ingest", first.has_work, first_run, _Queue.progressed),
        Job("classify", second.has_work, second.run, _Queue.progressed),
    ]
    worker, stop, ran = _worker(jobs, stop=stop)

    assert worker.run(stop) == 0
    assert ran == ["ingest"]


def test_a_real_signal_stops_the_loop_after_the_chunk_in_flight():
    from einvoice.cli import _restore_signals, _stop_on_signal

    stop = threading.Event()
    previous = _stop_on_signal(stop)
    try:
        first = _Queue(5)
        second = _Queue(5)
        set_before_the_chunk_finished = []

        def first_run():
            os.kill(os.getpid(), signal.SIGTERM)
            result = first.run()
            set_before_the_chunk_finished.append(stop.is_set())
            return result

        jobs = [
            Job("ingest", first.has_work, first_run, _Queue.progressed),
            Job("classify", second.has_work, second.run, _Queue.progressed),
        ]
        worker, stop, ran = _worker(jobs, stop=stop)

        assert worker.run(stop) == 0
        assert ran == ["ingest"]
        assert set_before_the_chunk_finished == [True]
        assert first.remaining == 4, "the chunk in flight must complete, not abort partway"
    finally:
        _restore_signals(previous)


def test_a_stop_during_a_failing_pass_exits_nonzero():
    def boom():
        raise RuntimeError("boom")

    worker, stop, ran = _worker([Job("classify", lambda: True, boom, _Queue.progressed)])

    assert worker.run(stop) == 1
    assert ran == ["classify"]


def test_consecutive_failures_exit_nonzero(capsys):
    def boom():
        raise RuntimeError("database gone")

    worker, stop, ran = _worker(
        [Job("classify", lambda: True, boom, _Queue.progressed)],
        waker=InMemoryWaker(),
        poll_seconds=0.0,
    )

    assert worker.run(stop) == 1
    assert ran == ["classify"] * MAX_CONSECUTIVE_FAILURES
    assert "database gone" in capsys.readouterr().err


def test_a_success_resets_the_failure_count():
    calls = []
    total = 2 * MAX_CONSECUTIVE_FAILURES

    def flaky():
        calls.append(1)
        if len(calls) % MAX_CONSECUTIVE_FAILURES != 0:
            raise RuntimeError("flaky")
        return "ok"

    stop = threading.Event()

    class _IdleStops:
        def wait(self, timeout):
            if len(calls) >= total:
                stop.set()
            return False

        def close(self):
            pass

    job = Job("classify", lambda: len(calls) < total, flaky, _Queue.progressed)
    worker, stop, _ran = _worker([job], waker=_IdleStops(), stop=stop, poll_seconds=0.0)

    assert worker.run(stop) == 0
    assert len(calls) == total


def test_a_failing_chore_is_not_recorded_as_done():
    def boom():
        raise RuntimeError("purge failed")

    chore = Chore("purge", boom, daily_at(time(3, 30)), lock="worker-purge")
    stop = threading.Event()
    clock = _Clock()
    attempts = []

    class _CountIdles:
        def wait(self, timeout):
            attempts.append(1)
            clock.advance(seconds=timeout)
            if len(attempts) == 2:
                stop.set()
            return False

        def close(self):
            pass

    ran = []
    worker = Worker(
        jobs=[],
        chores=[chore],
        waker=_CountIdles(),
        locks=InMemoryLockService(),
        last_finished=lambda name: None,
        audited=lambda name, fn: (ran.append(name), fn())[1],
        heartbeat=lambda: None,
        poll_seconds=WAIT_SLICE_SECONDS,
        now=clock,
    )
    worker.run(stop)
    assert ran == ["purge", "purge"]


def test_a_tripped_purge_chore_is_never_due_again():
    from einvoice.cli import _due_unless_tripped, _guarded_purge

    calls = []

    def run_purge():
        calls.append(1)
        raise jobs.PurgeChunkBoundExceeded(
            "purge target 'invoice_landing' did not drain within 3 chunks of 2"
        )

    pass_, tripped = _guarded_purge(run_purge, lambda report: None)
    due = _due_unless_tripped(every(0), tripped)
    chore = Chore("purge", pass_, due, lock="worker-purge")

    runs = []

    def audited(name, fn):
        try:
            result = fn()
        except BaseException:
            runs.append({"name": name, "ok": False})
            raise
        runs.append({"name": name, "ok": True})
        return result

    stop = threading.Event()

    class _StopAfterNWaits:
        def __init__(self, n):
            self._remaining = n

        def wait(self, timeout):
            self._remaining -= 1
            if self._remaining <= 0:
                stop.set()
            return False

        def close(self):
            pass

    worker = Worker(
        jobs=[],
        chores=[chore],
        waker=_StopAfterNWaits(MAX_CONSECUTIVE_FAILURES + 5),
        locks=InMemoryLockService(),
        last_finished=lambda name: None,
        audited=audited,
        heartbeat=lambda: None,
        poll_seconds=0.0,
        now=lambda: NOW,
    )

    assert worker.run(stop) == 0
    assert calls == [1], "purge must never be attempted again once tripped"
    purge_runs = [r for r in runs if r["name"] == "purge"]
    assert len(purge_runs) == 1, "a tripped purge must not be audited again"
    assert purge_runs[0]["ok"] is False


class _Clock:
    def __init__(self, start=NOW):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, **delta):
        self.now += timedelta(**delta)


class _SharedLog:
    def __init__(self, clock):
        self._clock = clock
        self.finished = {}
        self.runs = []

    def last_finished(self, name):
        return self.finished.get(name)

    def audited(self, name, fn):
        result = fn()
        self.runs.append((name, self._clock()))
        if name in ("janitor", "purge"):
            self.finished[name] = self._clock()
        return result


def _busy_tier3(clock, chunks, stop, minutes_per_chunk=10):
    done = []

    def run():
        done.append(1)
        clock.advance(minutes=minutes_per_chunk)
        if len(done) >= chunks:
            stop.set()
        return "progressed 200"

    return Job("tier3 run", lambda: True, run, _Queue.progressed)


def _busy_worker(clock, log, chore, *, chunks, stop, locks=None, minutes_per_chunk=10):
    return Worker(
        jobs=[_busy_tier3(clock, chunks, stop, minutes_per_chunk)],
        chores=[chore],
        waker=_StopOnIdle(stop),
        locks=locks or InMemoryLockService(),
        last_finished=log.last_finished,
        audited=log.audited,
        heartbeat=lambda: None,
        poll_seconds=300,
        now=clock,
    )


def test_a_due_janitor_runs_while_tier3_always_has_work():
    clock = _Clock()
    log = _SharedLog(clock)
    stop = threading.Event()
    janitor = Chore("janitor", lambda: None, every(3600), lock="worker-janitor")
    worker = _busy_worker(clock, log, janitor, chunks=13, stop=stop)

    assert worker.run(stop) == 0
    janitor_at = [at for name, at in log.runs if name == "janitor"]
    assert janitor_at == [NOW, NOW + timedelta(minutes=60), NOW + timedelta(minutes=120)]
    assert sum(name == "tier3 run" for name, _ in log.runs) == 13


def test_a_due_janitor_runs_once_per_interval_across_two_busy_replicas():
    clock = _Clock()
    log = _SharedLog(clock)
    locks = InMemoryLockService()
    stop = threading.Event()
    replicas = [
        _busy_worker(
            clock,
            log,
            Chore("janitor", lambda: None, every(3600), lock="worker-janitor"),
            chunks=10**6,
            stop=stop,
            locks=locks,
            minutes_per_chunk=5,
        )
        for _ in range(2)
    ]
    stale = [{"janitor": None} for _ in replicas]

    for turn in range(60):
        replicas[turn % 2]._one_pass(stale[turn % 2])

    janitor_at = [at for name, at in log.runs if name == "janitor"]
    assert janitor_at == [NOW + timedelta(hours=hours) for hours in range(5)]
    assert clock.now - janitor_at[-1] < timedelta(hours=1)


def test_a_due_purge_runs_while_tier3_always_has_work():
    clock = _Clock(datetime(2026, 9, 15, 3, 0).astimezone())
    log = _SharedLog(clock)
    log.finished["purge"] = clock.now - timedelta(hours=1)
    stop = threading.Event()
    purge = Chore("purge", lambda: None, daily_at(time(3, 30)), lock="worker-purge")
    worker = _busy_worker(clock, log, purge, chunks=12, stop=stop)

    assert worker.run(stop) == 0
    assert [at for name, at in log.runs if name == "purge"] == [
        datetime(2026, 9, 15, 3, 30).astimezone()
    ]


def test_a_failing_chore_waits_a_poll_interval_and_does_not_hold_up_the_jobs(capsys):
    clock = _Clock()
    log = _SharedLog(clock)
    stop = threading.Event()
    attempts = []

    def boom():
        attempts.append(clock.now)
        raise RuntimeError("janitor failed")

    janitor = Chore("janitor", boom, every(3600), lock="worker-janitor")
    worker = _busy_worker(clock, log, janitor, chunks=12, stop=stop, minutes_per_chunk=1)
    worker._wait = lambda stop: None

    assert worker.run(stop) == 0
    assert sum(name == "tier3 run" for name, _ in log.runs) == 12
    assert attempts == [NOW + timedelta(minutes=minutes) for minutes in (0, 5, 10)]
    assert capsys.readouterr().err.count("RuntimeError escaped a job") == 3


def test_an_unaudited_chore_runs_without_a_command_log_row_by_its_own_clock():
    clock = _Clock()
    log = _SharedLog(clock)
    stop = threading.Event()
    folds = []
    fold = Chore(
        "metrics fold",
        lambda: folds.append(clock.now),
        every(60),
        lock="worker-metrics-fold",
        audited=False,
    )
    worker = Worker(
        jobs=[_busy_tier3(clock, 7, stop, minutes_per_chunk=0.5)],
        chores=[fold],
        waker=_StopOnIdle(stop),
        locks=InMemoryLockService(),
        last_finished=lambda name: pytest.fail(f"read the command log for {name}"),
        audited=log.audited,
        heartbeat=lambda: None,
        poll_seconds=300,
        now=clock,
    )

    assert worker.run(stop) == 0
    assert folds == [NOW + timedelta(minutes=minutes) for minutes in (0, 1, 2, 3)]
    assert {name for name, _ in log.runs} == {"tier3 run"}


def test_a_failing_unaudited_chore_still_reaches_the_warning_log_and_failure_count(capsys):
    def boom():
        raise RuntimeError("fold failed")

    fold = Chore("metrics fold", boom, every(60), lock="worker-metrics-fold", audited=False)
    stop = threading.Event()
    worker = Worker(
        jobs=[],
        chores=[fold],
        waker=InMemoryWaker(),
        locks=InMemoryLockService(),
        last_finished=lambda name: None,
        audited=lambda name, fn: pytest.fail("audited an unaudited chore"),
        heartbeat=lambda: None,
        poll_seconds=0.0,
        now=_Clock(),
    )

    assert worker.run(stop) == 1
    assert capsys.readouterr().err.count("RuntimeError escaped a job") == MAX_CONSECUTIVE_FAILURES


def test_only_the_once_a_minute_chores_skip_the_command_log():
    from types import SimpleNamespace

    from einvoice import retention
    from einvoice.cli import pipeline

    parts = SimpleNamespace(args=_worker_parser().parse_args([]), pool=object())
    parts.store = parts.audit = parts.log = parts.metrics = None

    chores = pipeline._worker_chores(parts, retention.resolve_retention({}))

    assert {c.name: c.audited for c in chores} == {
        "janitor": True,
        "metrics fold": False,
        "backlog snapshot": False,
        "purge": True,
    }
