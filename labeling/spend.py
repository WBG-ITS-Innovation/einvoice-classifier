from __future__ import annotations

import json
import threading
from pathlib import Path

from einvoice.llm.spend import (  # noqa: F401 - re-exported: labelling modules import these names from here
    CACHE_READ_MULTIPLIER,
    CACHE_WRITE_MULTIPLIER,
    Prices,
    Usage,
    worst_case,
)
from labeling.io import _atomic_write


class BudgetExceeded(Exception): ...


class SpendLedger:
    def __init__(self, path: Path | str, *, cap_usd: float):
        if cap_usd <= 0:
            raise ValueError(f"a spend cap must be positive, got {cap_usd}")
        self._path = Path(path)
        self._cap = cap_usd
        if self._path.exists():
            self._state = json.loads(self._path.read_text(encoding="utf-8"))
        else:
            self._state = {"spent_usd": 0.0, "by_run": {}, "calls": 0}
        self._reserved = 0.0
        self._lock = threading.RLock()

    @property
    def spent(self) -> float:
        return self._state["spent_usd"]

    @property
    def cap(self) -> float:
        return self._cap

    def check(self, estimate_usd: float) -> None:
        with self._lock:
            if self.spent + self._reserved + estimate_usd > self._cap:
                raise BudgetExceeded(
                    f"${self.spent:.4f} spent of the ${self._cap:.2f} cap and ${self._reserved:.4f} reserved by "
                    f"calls in flight; the next call could cost up to ${estimate_usd:.4f}, so it was not sent"
                )

    def reserve(self, estimate_usd: float) -> None:
        with self._lock:
            self.check(estimate_usd)
            self._reserved += estimate_usd

    def release(self, reserved_usd: float) -> None:
        with self._lock:
            self._reserved -= reserved_usd

    def settle(self, run_id: str, *, reserved_usd: float, cost_usd: float) -> None:
        with self._lock:
            self._reserved -= reserved_usd
            self.record(run_id, cost_usd)

    def record(self, run_id: str, cost_usd: float) -> None:
        with self._lock:
            self._state["spent_usd"] += cost_usd
            self._state["by_run"][run_id] = self._state["by_run"].get(run_id, 0.0) + cost_usd
            self._state["calls"] += 1
            self._state["cap_usd"] = self._cap
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with _atomic_write(self._path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(self._state, indent=2) + "\n")
