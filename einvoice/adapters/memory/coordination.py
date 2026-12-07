from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from einvoice.adapters.memory.capabilities import MEMORY_CAPABILITIES
from einvoice.ports import StoreCapabilities


class InMemoryLockService:
    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._state: dict[str, dict[str, Any]] = {}

    @property
    def capabilities(self) -> StoreCapabilities:
        return MEMORY_CAPABILITIES

    def _for(self, name: str) -> dict[str, Any]:
        with self._guard:
            if name not in self._state:
                self._state[name] = {
                    "condition": threading.Condition(),
                    "shared": 0,
                    "exclusive": False,
                }
            return self._state[name]

    @contextmanager
    def acquire_exclusive(self, name: str, *, timeout: float | None = None) -> Iterator[None]:
        state = self._for(name)
        condition = state["condition"]
        with condition:
            if not condition.wait_for(
                lambda: not state["exclusive"] and state["shared"] == 0, timeout=timeout
            ):
                raise TimeoutError(f"could not acquire exclusive lock {name!r}")
            state["exclusive"] = True
        try:
            yield
        finally:
            with condition:
                state["exclusive"] = False
                condition.notify_all()

    @contextmanager
    def acquire_shared(self, name: str, *, timeout: float | None = None) -> Iterator[None]:
        state = self._for(name)
        condition = state["condition"]
        with condition:
            if not condition.wait_for(lambda: not state["exclusive"], timeout=timeout):
                raise TimeoutError(f"could not acquire shared lock {name!r}")
            state["shared"] += 1
        try:
            yield
        finally:
            with condition:
                state["shared"] -= 1
                condition.notify_all()


class InMemoryWaker:
    def __init__(self) -> None:
        self._event = threading.Event()

    def wake(self) -> None:
        self._event.set()

    def wait(self, timeout: float) -> bool:
        woken = self._event.wait(timeout)
        if woken:
            self._event.clear()
        return woken

    def close(self) -> None:
        pass
