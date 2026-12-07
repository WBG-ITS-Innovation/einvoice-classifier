from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING

from einvoice.adapters.postgres.connection import transaction
from einvoice.adapters.postgres.items import POSTGRES_CAPABILITIES
from einvoice.adapters.postgres.locks import lock_key
from einvoice.llm.spend import check_period, usd
from einvoice.ports import StoreCapabilities

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

SPEND_LOCK_PREFIX = "llm-spend:"

_COMMITTED_SQL = """
    SELECT COALESCE(SUM(actual_usd) FILTER (WHERE settled_at IS NOT NULL), 0) AS settled,
           COALESCE(SUM(amount_usd) FILTER (WHERE settled_at IS NULL AND created_at > %s), 0) AS live
      FROM llm_spend
     WHERE period = %s
"""


class PostgresSpendStore:
    def __init__(self, pool: ConnectionPool, now: Callable[[], datetime] | None = None) -> None:
        self._pool = pool
        self._now = now or (lambda: datetime.now(UTC))

    @property
    def capabilities(self) -> StoreCapabilities:
        return POSTGRES_CAPABILITIES

    def _committed(self, conn, period: str, stale_after: timedelta) -> tuple[Decimal, Decimal]:
        settled, live = conn.execute(_COMMITTED_SQL, (self._now() - stale_after, period)).fetchone()
        return settled, live

    def reserve(
        self, period: str, amount_usd: float, *, cap_usd: float, stale_after: timedelta
    ) -> str | None:
        check_period(period)
        amount = usd(amount_usd, "amount_usd")
        cap = Decimal(repr(float(cap_usd)))
        with transaction(self._pool) as conn:
            conn.execute(
                "SELECT pg_advisory_xact_lock(%s)", (lock_key(SPEND_LOCK_PREFIX + period),)
            )
            settled, live = self._committed(conn, period, stale_after)
            if settled + live + amount > cap:
                return None
            reservation = uuid.uuid4().hex
            conn.execute(
                "INSERT INTO llm_spend (id, period, amount_usd, created_at) VALUES (%s, %s, %s, %s)",
                (reservation, period, amount, self._now()),
            )
            return reservation

    def settle(self, reservation_id: str, actual_usd: float) -> None:
        actual = usd(actual_usd, "actual_usd")
        with transaction(self._pool) as conn:
            updated = conn.execute(
                "UPDATE llm_spend SET actual_usd = %s, settled_at = %s WHERE id = %s",
                (actual, self._now(), reservation_id),
            ).rowcount
        if not updated:
            raise KeyError(f"no reservation {reservation_id!r}")

    def release(self, reservation_id: str) -> None:
        with transaction(self._pool) as conn:
            conn.execute(
                "DELETE FROM llm_spend WHERE id = %s AND settled_at IS NULL", (reservation_id,)
            )

    def spent(self, period: str) -> float:
        check_period(period)
        with self._pool.connection() as conn:
            return float(self._committed(conn, period, timedelta(0))[0])

    def reserved(self, period: str, *, stale_after: timedelta) -> float:
        check_period(period)
        with self._pool.connection() as conn:
            return float(self._committed(conn, period, stale_after)[1])
