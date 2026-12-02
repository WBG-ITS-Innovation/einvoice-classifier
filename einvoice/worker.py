from __future__ import annotations

import contextlib
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from datetime import time as time_of_day

MAX_CONSECUTIVE_FAILURES = 10

WAIT_SLICE_SECONDS = 2.0

DueRule = Callable[[datetime | None, datetime], bool]


@dataclass(frozen=True)
class Job[R]:
    name: str
    has_work: Callable[[], bool]
    run: Callable[[], R]
    progress: Callable[[R], bool]


@dataclass(frozen=True)
class Chore:
    name: str
    run: Callable[[], object]
    due: DueRule
    lock: str
    audited: bool = True


def every(seconds: float) -> DueRule:
    interval = timedelta(seconds=seconds)

    def due(last: datetime | None, now: datetime) -> bool:
        return last is None or now - last >= interval

    return due


def daily_at(slot: time_of_day) -> DueRule:
    def due(last: datetime | None, now: datetime) -> bool:
        local = now.astimezone()
        latest_slot = local.replace(hour=slot.hour, minute=slot.minute, second=0, microsecond=0)
        if local < latest_slot:
            latest_slot -= timedelta(days=1)
        return last is None or last < latest_slot

    return due


class Worker:
    def __init__(
        self,
        *,
        jobs: Sequence[Job],
        chores: Sequence[Chore],
        waker,
        locks,
        last_finished: Callable[[str], datetime | None],
        audited: Callable[[str, Callable[[], object]], object],
        heartbeat: Callable[[], None],
        poll_seconds: float,
        now: Callable[[], datetime] | None = None,
        log=None,
    ):
        self._jobs = tuple(jobs)
        self._chores = tuple(chores)
        self._waker = waker
        self._locks = locks
        self._last_finished = last_finished
        self._audited = audited
        self._heartbeat = heartbeat
        self._poll_seconds = poll_seconds
        self._now = now or (lambda: datetime.now(UTC))
        self._log = log if log is not None else sys.stderr
        self._retry_after = timedelta(seconds=poll_seconds)
        self._failed_at: dict[str, datetime] = {}
        self._next = 0

    def run(self, stop: threading.Event) -> int:
        last = {
            chore.name: self._last_finished(chore.name) if chore.audited else None
            for chore in self._chores
        }
        failures = 0
        while not stop.is_set():
            try:
                self._heartbeat()
                ran = self._one_pass(last)
            except Exception as exc:  # noqa: BLE001 - the loop outlives any one job
                failures += 1
                print(
                    f"warning: {type(exc).__name__} escaped a job "
                    f"({failures} of {MAX_CONSECUTIVE_FAILURES} before exit): {exc}",
                    file=self._log,
                )
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    print("error: too many consecutive failures; exiting", file=self._log)
                    return 1
                self._wait(stop)
                continue
            failures = 0
            if ran is None:
                self._wait(stop)
        return 1 if failures else 0

    def _wait(self, stop: threading.Event) -> None:
        remaining = self._poll_seconds
        while True:
            taken = min(WAIT_SLICE_SECONDS, remaining)
            if self._waker.wait(taken):
                return
            remaining -= taken
            if remaining <= 0 or stop.is_set():
                return
            with contextlib.suppress(Exception):
                self._heartbeat()

    def _one_pass(self, last: dict) -> str | None:
        ran = self._due_chore(last)
        if ran is not None:
            return ran
        count = len(self._jobs)
        for offset in range(count):
            index = (self._next + offset) % count
            job = self._jobs[index]
            if not job.has_work():
                continue
            if job.progress(self._audited(job.name, job.run)):
                self._next = (index + 1) % count
                return job.name
        return None

    def _due_chore(self, last: dict) -> str | None:
        now = self._now()
        for chore in self._chores:
            if not chore.due(last.get(chore.name), now):
                continue
            failed_at = self._failed_at.get(chore.name)
            if failed_at is not None and now - failed_at < self._retry_after:
                continue
            with contextlib.ExitStack() as stack:
                try:
                    stack.enter_context(self._locks.acquire_exclusive(chore.lock, timeout=0))
                except TimeoutError:
                    last[chore.name] = now
                    continue
                fresh = self._last_finished(chore.name) if chore.audited else None
                if fresh is not None and not chore.due(fresh, now):
                    last[chore.name] = fresh
                    continue
                try:
                    if chore.audited:
                        self._audited(chore.name, chore.run)
                    else:
                        chore.run()
                except Exception:
                    self._failed_at[chore.name] = now
                    raise
            self._failed_at.pop(chore.name, None)
            last[chore.name] = now
            return chore.name
        return None
