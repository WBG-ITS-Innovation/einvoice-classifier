from __future__ import annotations

import threading
from datetime import timedelta
from typing import Any

import pytest

from einvoice.conformance._fixtures import _now
from einvoice.ports import UnknownCommandRun
from einvoice.types import PurgeRecord


class AuditLogContract:
    def make_log(self) -> Any:
        raise NotImplementedError

    def test_records_are_readable_in_order(self) -> None:
        log = self.make_log()
        log.record("janitor_run", {"command": "first"})
        log.record("janitor_run", {"command": "second"})

        commands = [e["command"] for e in log.entries("janitor_run")]
        assert commands == ["first", "second"]

    def test_entries_can_be_filtered_by_kind(self) -> None:
        log = self.make_log()
        log.record("janitor_run", {"command": "x"})
        log.record("cache_invalidation", {"reset": 1})

        assert len(list(log.entries("cache_invalidation"))) == 1

    def test_an_unknown_kind_is_accepted(self) -> None:
        log = self.make_log()
        log.record("something_new", {"a": 1})

        assert len(list(log.entries("something_new"))) == 1

    def test_concurrent_writes_are_not_lossy(self) -> None:
        log = self.make_log()
        barrier = threading.Barrier(8)

        def worker(n: int) -> None:
            barrier.wait()
            for i in range(25):
                log.record("janitor_run", {"worker": n, "i": i})

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(list(log.entries("janitor_run"))) == 200

    def test_purge_removes_entries_older_than_the_cutoff(self) -> None:
        log = self.make_log()
        log.record("janitor_run", {"note": "old"})
        log.record("janitor_run", {"note": "also old"})

        removed = log.purge(_now() + timedelta(days=1))

        assert removed == 2
        assert list(log.entries()) == []

    def test_purge_leaves_entries_newer_than_the_cutoff(self) -> None:
        log = self.make_log()
        log.record("janitor_run", {"note": "recent"})

        removed = log.purge(_now() - timedelta(days=1))

        assert removed == 0
        assert len(list(log.entries())) == 1

    def test_purge_honours_limit_oldest_first(self) -> None:
        log = self.make_log()
        log.record("janitor_run", {"note": "first"})
        log.record("janitor_run", {"note": "second"})
        log.record("janitor_run", {"note": "third"})

        removed = log.purge(_now() + timedelta(days=1), limit=2)

        assert removed == 2
        assert [e["note"] for e in log.entries()] == ["third"]

    def test_purge_refuses_a_non_positive_limit(self) -> None:
        log = self.make_log()
        log.record("janitor_run", {"note": "x"})

        with pytest.raises(ValueError):
            log.purge(_now() + timedelta(days=1), limit=0)

        assert len(list(log.entries())) == 1

    def test_a_dry_run_counts_without_removing_anything(self) -> None:
        log = self.make_log()
        log.record("janitor_run", {"note": "x"})
        log.record("janitor_run", {"note": "y"})

        counted = log.purge(_now() + timedelta(days=1), dry_run=True)

        assert counted == 2
        assert len(list(log.entries())) == 2

        removed = log.purge(_now() + timedelta(days=1))
        assert removed == 2

    def test_purge_is_not_filtered_by_kind(self) -> None:
        log = self.make_log()
        for kind in ("janitor_run", "cache_invalidation", "backlog_snapshot", "export_run"):
            log.record(kind, {"note": kind})
        removed = log.purge(_now() + timedelta(days=1))
        assert removed == 4
        assert list(log.entries()) == []


class CommandLogContract:
    def make_log(self) -> Any:
        raise NotImplementedError

    def test_a_started_run_is_visible_before_it_finishes(self) -> None:
        log = self.make_log()
        log.start("classify", arguments={"limit": 10}, actor="ana", trigger="human")

        (run,) = list(log.runs())
        assert run["command"] == "classify"
        assert run["arguments"] == {"limit": 10}
        assert run["actor"] == "ana"
        assert run["trigger"] == "human"
        assert run["started_at"] is not None
        assert run["finished_at"] is None
        assert run["exit_status"] is None

    def test_finishing_records_the_outcome(self) -> None:
        log = self.make_log()
        handle = log.start("classify", arguments={}, actor="scheduler", trigger="scheduler")

        log.finish(handle, exit_status=0)

        (run,) = list(log.runs())
        assert run["exit_status"] == 0
        assert run["finished_at"] is not None
        assert run["error_message"] is None

    def test_finishing_records_a_failure_message(self) -> None:
        log = self.make_log()
        handle = log.start("migrate", arguments={}, actor="ana", trigger="human")

        log.finish(handle, exit_status=1, error_message="relation does not exist")

        (run,) = list(log.runs())
        assert run["exit_status"] == 1
        assert run["error_message"] == "relation does not exist"

    def test_finishing_leaves_the_opened_fields_untouched(self) -> None:
        log = self.make_log()
        handle = log.start(
            "taxonomy promote",
            arguments={"version": "v2"},
            actor="ana",
            trigger="human",
            image_tag="einvoice:1.2.3",
        )
        opened = next(iter(log.runs()))

        log.finish(handle, exit_status=0)

        closed = next(iter(log.runs()))
        for field in ("command", "arguments", "actor", "trigger", "image_tag", "started_at"):
            assert closed[field] == opened[field], f"{field} changed after finish"

    def test_runs_are_readable_oldest_first(self) -> None:
        log = self.make_log()
        log.start("ingest", arguments={}, actor="a", trigger="scheduler")
        log.start("classify", arguments={}, actor="a", trigger="scheduler")

        assert [r["command"] for r in log.runs()] == ["ingest", "classify"]

    def test_runs_can_be_filtered_by_command(self) -> None:
        log = self.make_log()
        log.start("ingest", arguments={}, actor="a", trigger="scheduler")
        log.start("classify", arguments={}, actor="a", trigger="scheduler")

        assert [r["command"] for r in log.runs("classify")] == ["classify"]

    def test_last_finished_is_none_when_nothing_has_finished(self) -> None:
        log = self.make_log()
        log.start("purge", arguments={}, actor="w", trigger="worker")
        assert log.last_finished("purge") is None

    def test_last_finished_reports_the_latest_clean_run(self) -> None:
        log = self.make_log()
        first = log.start("purge", arguments={}, actor="w", trigger="worker")
        log.finish(first, exit_status=0)
        second = log.start("purge", arguments={}, actor="w", trigger="worker")
        log.finish(second, exit_status=0)

        runs = list(log.runs("purge"))
        assert log.last_finished("purge") == runs[1]["finished_at"]

    def test_last_finished_ignores_a_failed_run(self) -> None:
        log = self.make_log()
        clean = log.start("purge", arguments={}, actor="w", trigger="worker")
        log.finish(clean, exit_status=0)
        failed = log.start("purge", arguments={}, actor="w", trigger="worker")
        log.finish(failed, exit_status=1, error_message="boom")

        runs = list(log.runs("purge"))
        assert log.last_finished("purge") == runs[0]["finished_at"]

    def test_last_finished_is_per_command(self) -> None:
        log = self.make_log()
        handle = log.start("janitor", arguments={}, actor="w", trigger="worker")
        log.finish(handle, exit_status=0)
        assert log.last_finished("purge") is None

    def test_last_finished_can_be_restricted_to_one_trigger(self) -> None:
        log = self.make_log()
        by_hand = log.start("purge", arguments={}, actor="a", trigger="human")
        log.finish(by_hand, exit_status=0)

        assert log.last_finished("purge") is not None
        assert log.last_finished("purge", trigger="worker") is None

        scheduled = log.start("purge", arguments={}, actor="w", trigger="worker")
        log.finish(scheduled, exit_status=0)
        runs = list(log.runs("purge"))
        assert log.last_finished("purge", trigger="worker") == runs[1]["finished_at"]

    def test_an_unrecognised_command_is_accepted(self) -> None:
        log = self.make_log()
        log.start("something-new", arguments={}, actor="a", trigger="human")

        assert len(list(log.runs("something-new"))) == 1

    def test_an_unrecognised_trigger_is_refused(self) -> None:
        log = self.make_log()

        with pytest.raises(ValueError):
            log.start("classify", arguments={}, actor="a", trigger="cron")

        assert list(log.runs()) == []

    def test_finishing_an_unknown_handle_is_refused(self) -> None:
        log = self.make_log()

        with pytest.raises(UnknownCommandRun):
            log.finish("nonexistent", exit_status=0)

        assert list(log.runs()) == []

    def test_finishing_a_negative_handle_is_refused(self) -> None:
        log = self.make_log()
        log.start("classify", arguments={}, actor="a", trigger="human")

        with pytest.raises(UnknownCommandRun):
            log.finish("-1", exit_status=0, error_message="should not succeed")

        (run,) = list(log.runs())
        assert run["finished_at"] is None
        assert run["exit_status"] is None
        assert run["error_message"] is None

    def test_finishing_twice_lets_the_last_write_stand(self) -> None:
        log = self.make_log()
        handle = log.start("classify", arguments={}, actor="a", trigger="human")

        log.finish(handle, exit_status=0)
        log.finish(handle, exit_status=1, error_message="failed on the way out")

        (run,) = list(log.runs())
        assert run["exit_status"] == 1
        assert run["error_message"] == "failed on the way out"

    def test_concurrent_starts_get_distinct_handles(self) -> None:
        log = self.make_log()
        barrier = threading.Barrier(8)
        handles: list[str] = []
        guard = threading.Lock()

        def worker(n: int) -> None:
            barrier.wait()
            mine = [
                log.start(
                    "classify", arguments={"worker": n, "i": i}, actor="a", trigger="scheduler"
                )
                for i in range(25)
            ]
            with guard:
                handles.extend(mine)

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(handles) == 200
        assert len(set(handles)) == 200, "handles collided across concurrent starts"
        assert len(list(log.runs())) == 200

    def test_purge_removes_runs_older_than_the_cutoff(self) -> None:
        log = self.make_log()
        handle = log.start("classify", arguments={}, actor="a", trigger="scheduler")
        log.finish(handle, exit_status=0)

        removed = log.purge(_now() + timedelta(days=1))

        assert removed == 1
        assert list(log.runs()) == []

    def test_purge_leaves_runs_newer_than_the_cutoff(self) -> None:
        log = self.make_log()
        handle = log.start("classify", arguments={}, actor="a", trigger="scheduler")
        log.finish(handle, exit_status=0)

        removed = log.purge(_now() - timedelta(days=1))

        assert removed == 0
        assert len(list(log.runs())) == 1

    def test_purge_honours_limit_oldest_first(self) -> None:
        log = self.make_log()
        log.start("ingest", arguments={}, actor="a", trigger="scheduler")
        log.start("classify", arguments={}, actor="a", trigger="scheduler")
        log.start("output", arguments={}, actor="a", trigger="scheduler")

        removed = log.purge(_now() + timedelta(days=1), limit=2)

        assert removed == 2
        assert [r["command"] for r in log.runs()] == ["output"]

    def test_purge_refuses_a_non_positive_limit(self) -> None:
        log = self.make_log()
        log.start("classify", arguments={}, actor="a", trigger="scheduler")

        with pytest.raises(ValueError):
            log.purge(_now() + timedelta(days=1), limit=0)

        assert len(list(log.runs())) == 1

    def test_a_dry_run_counts_without_removing_anything(self) -> None:
        log = self.make_log()
        log.start("ingest", arguments={}, actor="a", trigger="scheduler")
        log.start("classify", arguments={}, actor="a", trigger="scheduler")

        counted = log.purge(_now() + timedelta(days=1), dry_run=True)

        assert counted == 2
        assert len(list(log.runs())) == 2

    def test_purge_removes_an_unfinished_run(self) -> None:
        log = self.make_log()
        log.start("classify", arguments={}, actor="a", trigger="scheduler")

        removed = log.purge(_now() + timedelta(days=1))

        assert removed == 1
        assert list(log.runs()) == []


class RetentionLogContract:
    def make_log(self) -> Any:
        raise NotImplementedError

    def test_records_are_readable_oldest_first(self) -> None:
        log = self.make_log()
        log.record(
            [
                PurgeRecord(
                    run_id="run-1",
                    target="invoice_items",
                    retention=timedelta(days=30),
                    cutoff=_now(),
                    deleted=3,
                    retained=1,
                    chunks=1,
                ),
            ]
        )
        log.record(
            [
                PurgeRecord(
                    run_id="run-2",
                    target="invoice_items",
                    retention=timedelta(days=30),
                    cutoff=_now(),
                    deleted=2,
                    retained=0,
                    chunks=1,
                ),
            ]
        )

        assert [r["run_id"] for r in log.records()] == ["run-1", "run-2"]

    def test_records_can_be_filtered_by_target(self) -> None:
        log = self.make_log()
        log.record(
            [
                PurgeRecord(
                    run_id="run-1",
                    target="invoice_items",
                    retention=timedelta(days=30),
                    cutoff=_now(),
                    deleted=1,
                    retained=0,
                    chunks=1,
                ),
                PurgeRecord(
                    run_id="run-1",
                    target="command_runs",
                    retention=timedelta(days=90),
                    cutoff=_now(),
                    deleted=5,
                    retained=0,
                    chunks=1,
                ),
            ]
        )

        assert len(list(log.records("command_runs"))) == 1

    def test_an_unknown_target_is_accepted(self) -> None:
        log = self.make_log()
        log.record(
            [
                PurgeRecord(
                    run_id="run-1",
                    target="something_new",
                    retention=timedelta(days=1),
                    cutoff=_now(),
                    deleted=0,
                    retained=0,
                    chunks=0,
                ),
            ]
        )

        assert len(list(log.records("something_new"))) == 1

    def test_every_record_in_one_call_lands_together(self) -> None:
        log = self.make_log()
        log.record(
            [
                PurgeRecord(
                    run_id="run-1",
                    target="invoice_items",
                    retention=timedelta(days=30),
                    cutoff=_now(),
                    deleted=1,
                    retained=0,
                    chunks=1,
                ),
                PurgeRecord(
                    run_id="run-1",
                    target="command_runs",
                    retention=timedelta(days=90),
                    cutoff=_now(),
                    deleted=2,
                    retained=0,
                    chunks=1,
                ),
            ]
        )

        assert {r["target"] for r in log.records()} == {"invoice_items", "command_runs"}

    def test_concurrent_writes_are_not_lossy(self) -> None:
        log = self.make_log()
        barrier = threading.Barrier(8)

        def worker(n: int) -> None:
            barrier.wait()
            for i in range(25):
                log.record(
                    [
                        PurgeRecord(
                            run_id=f"run-{n}-{i}",
                            target="invoice_items",
                            retention=timedelta(days=30),
                            cutoff=_now(),
                            deleted=i,
                            retained=0,
                            chunks=1,
                        ),
                    ]
                )

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(list(log.records())) == 200
