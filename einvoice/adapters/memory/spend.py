from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from einvoice.adapters.memory.capabilities import MEMORY_CAPABILITIES
from einvoice.llm.spend import check_period, usd
from einvoice.ports import StoreCapabilities


class InMemorySpendStore:
    def __init__(self, now: Callable[[], datetime] | None = None) -> None:
        self._reservations: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._now = now or (lambda: datetime.now(UTC))

    @property
    def capabilities(self) -> StoreCapabilities:
        return MEMORY_CAPABILITIES

    def _committed(self, period: str, stale_after: timedelta) -> tuple[Decimal, Decimal]:
        horizon = self._now() - stale_after
        settled = live = Decimal(0)
        for r in self._reservations.values():
            if r["period"] != period:
                continue
            if r["actual"] is not None:
                settled += r["actual"]
            elif r["created_at"] > horizon:
                live += r["amount"]
        return settled, live

    def reserve(
        self, period: str, amount_usd: float, *, cap_usd: float, stale_after: timedelta
    ) -> str | None:
        check_period(period)
        amount = usd(amount_usd, "amount_usd")
        with self._lock:
            settled, live = self._committed(period, stale_after)
            if settled + live + amount > Decimal(repr(float(cap_usd))):
                return None
            reservation = uuid.uuid4().hex
            self._reservations[reservation] = {
                "period": period,
                "amount": amount,
                "actual": None,
                "created_at": self._now(),
            }
            return reservation

    def settle(self, reservation_id: str, actual_usd: float) -> None:
        actual = usd(actual_usd, "actual_usd")
        with self._lock:
            if reservation_id not in self._reservations:
                raise KeyError(f"no reservation {reservation_id!r}")
            self._reservations[reservation_id]["actual"] = actual

    def release(self, reservation_id: str) -> None:
        with self._lock:
            held = self._reservations.get(reservation_id)
            if held is not None and held["actual"] is None:
                del self._reservations[reservation_id]

    def spent(self, period: str) -> float:
        check_period(period)
        with self._lock:
            return float(self._committed(period, timedelta(0))[0])

    def reserved(self, period: str, *, stale_after: timedelta) -> float:
        check_period(period)
        with self._lock:
            return float(self._committed(period, stale_after)[1])

    def has_rows(self, period: str) -> bool:
        check_period(period)
        with self._lock:
            return any(r["period"] == period for r in self._reservations.values())
