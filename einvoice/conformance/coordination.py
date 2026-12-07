from __future__ import annotations

import threading
import time
from typing import Any

import pytest


class LockServiceContract:
    def make_locks(self) -> Any:
        raise NotImplementedError

    def test_exclusive_excludes_exclusive(self) -> None:
        locks = self.make_locks()
        acquired_second = []

        with locks.acquire_exclusive("promote"):

            def other() -> None:
                try:
                    with locks.acquire_exclusive("promote", timeout=0.1):
                        acquired_second.append(True)
                except TimeoutError:
                    acquired_second.append(False)

            thread = threading.Thread(target=other)
            thread.start()
            thread.join()

        assert acquired_second == [False], "two holders held the same exclusive lock"

    def test_different_names_do_not_contend(self) -> None:
        locks = self.make_locks()

        with locks.acquire_exclusive("a"), locks.acquire_exclusive("b"):
            pass

    def test_shared_admits_shared(self) -> None:
        locks = self.make_locks()
        entered = []

        with locks.acquire_shared("classify"):

            def other() -> None:
                with locks.acquire_shared("classify", timeout=0.5):
                    entered.append(True)

            thread = threading.Thread(target=other)
            thread.start()
            thread.join()

        assert entered == [True]

    def test_exclusive_waits_for_shared_to_drain(self) -> None:
        locks = self.make_locks()
        order = []
        released = threading.Event()
        holding = threading.Event()

        def holder() -> None:
            with locks.acquire_shared("classify"):
                order.append("shared-in")
                holding.set()
                released.wait(1.0)
                order.append("shared-out")

        thread = threading.Thread(target=holder)
        thread.start()
        assert holding.wait(2.0), "shared holder never acquired the lock"

        def promote() -> None:
            with locks.acquire_exclusive("classify", timeout=2.0):
                order.append("exclusive")

        promoter = threading.Thread(target=promote)
        promoter.start()
        released.set()
        thread.join()
        promoter.join()

        assert order == ["shared-in", "shared-out", "exclusive"]

    def test_a_lock_is_released_when_its_holder_errors(self) -> None:
        locks = self.make_locks()

        with pytest.raises(RuntimeError), locks.acquire_exclusive("promote"):
            raise RuntimeError("holder died")

        with locks.acquire_exclusive("promote", timeout=0.1):
            pass

    def test_a_zero_timeout_does_not_wait(self) -> None:
        locks = self.make_locks()
        outcome = []

        with locks.acquire_exclusive("promote"):

            def other() -> None:
                try:
                    with locks.acquire_exclusive("promote", timeout=0):
                        outcome.append("acquired")
                except TimeoutError:
                    outcome.append("timed out")

            thread = threading.Thread(target=other)
            thread.start()
            thread.join(timeout=2.0)
            assert not thread.is_alive(), "timeout=0 blocked instead of returning immediately"

        assert outcome == ["timed out"]


class WakerContract:
    def make_waker(self) -> Any:
        raise NotImplementedError

    def test_a_wake_before_the_wait_is_delivered(self) -> None:
        waker, wake = self.make_waker()
        try:
            wake()
            assert waker.wait(2.0) is True
        finally:
            waker.close()

    def test_wakes_coalesce_into_one(self) -> None:
        waker, wake = self.make_waker()
        try:
            wake()
            wake()
            wake()
            assert waker.wait(2.0) is True
            assert waker.wait(0.2) is False
        finally:
            waker.close()

    def test_no_wake_times_out(self) -> None:
        waker, _wake = self.make_waker()
        try:
            started = time.monotonic()
            assert waker.wait(0.2) is False
            assert time.monotonic() - started < 2.0
        finally:
            waker.close()

    def test_the_timeout_is_an_upper_bound_a_caller_can_shorten(self) -> None:
        waker, _wake = self.make_waker()
        try:
            started = time.monotonic()
            for _ in range(5):
                assert waker.wait(0.1) is False
            assert time.monotonic() - started < 2.0
        finally:
            waker.close()

    def test_a_wake_during_the_wait_ends_it_early(self) -> None:
        waker, wake = self.make_waker()
        try:
            threading.Timer(0.2, wake).start()
            started = time.monotonic()
            assert waker.wait(5.0) is True
            assert time.monotonic() - started < 4.0
        finally:
            waker.close()

    def test_close_is_idempotent(self) -> None:
        waker, _wake = self.make_waker()
        waker.close()
        waker.close()
