from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from einvoice.adapters.postgres.connection import transaction
from einvoice.adapters.postgres.items._base import _ItemStoreBase
from einvoice.adapters.postgres.items._sql import _PURGE_CANDIDATES_SQL, _PURGE_RETAINED_SQL
from einvoice.types import TERMINAL_STATES, ItemState, PurgeOutcome


class _PurgeMixin(_ItemStoreBase):
    def purge(
        self,
        before: datetime,
        *,
        states: Sequence[ItemState] = (),
        limit: int | None = None,
        dry_run: bool = False,
    ) -> PurgeOutcome:
        if limit is not None and limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        allowed = sorted(
            {s.value for s in (states or TERMINAL_STATES)} & {s.value for s in TERMINAL_STATES}
        )
        with transaction(self._pool) as conn:
            retained = conn.execute(_PURGE_RETAINED_SQL, (allowed, before)).fetchone()[0]  # type: ignore[index]
            if dry_run:
                deleted = conn.execute(  # type: ignore[index]
                    f"SELECT count(*) FROM ({_PURGE_CANDIDATES_SQL}) doomed",  # noqa: S608 - interpolates module SQL constants and ItemState values; every value is a bound parameter
                    (allowed, before, limit),
                ).fetchone()[0]
            else:
                deleted = conn.execute(
                    f"DELETE FROM invoice_items WHERE id IN ({_PURGE_CANDIDATES_SQL})",  # noqa: S608 - interpolates module SQL constants and ItemState values; every value is a bound parameter
                    (allowed, before, limit),
                ).rowcount
        return PurgeOutcome(deleted=deleted, retained_unexported=retained)
