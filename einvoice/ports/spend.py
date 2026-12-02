from __future__ import annotations

from datetime import timedelta
from typing import Protocol, runtime_checkable

from einvoice.ports.capabilities import StoreCapabilities


@runtime_checkable
class SpendStore(Protocol):
    """Money committed to a paid model call, per calendar month, against a cap.

    A port rather than a counter in the process because the cap is monthly and
    the worker that spends against it runs as several replicas and restarts:
    a counter held in one process forgets on restart and is not seen by its
    peers, so each would spend the whole cap on its own.

    A `period` is a UTC calendar month written `YYYY-MM`. Anything else is
    caller misuse and raises `ValueError` before the store is touched.
    Amounts are US dollars.
    """

    @property
    def capabilities(self) -> StoreCapabilities:
        """What this adapter guarantees."""
        ...

    def reserve(
        self, period: str, amount_usd: float, *, cap_usd: float, stale_after: timedelta
    ) -> str | None:
        """Hold `amount_usd` against `period`'s cap before the call it pays for.

        Returns a reservation id, or None when the period's settled spend plus
        its live reservations plus `amount_usd` would exceed `cap_usd`. Reaching
        the cap exactly is allowed.

        **Must be atomic across processes and handles.** The check and the hold
        are one step: two reservers that each see room for one more must not
        both be granted it. A caller running several replicas relies on this,
        and the conformance suite reserves from two handles at once.

        A reservation is live until it is settled, released, or older than
        `stale_after` by this store's clock. A stale one stops counting, because
        the process that made it may have died between the reserve and the
        settle, and a hold nobody will ever release would otherwise shrink the
        cap for the rest of the month.

        Raises `ValueError` for a negative `amount_usd`.
        """
        ...

    def settle(self, reservation_id: str, actual_usd: float) -> None:
        """Replace a reservation's held amount with what the call actually cost.

        Settled spend counts against its period for good, stale or not: the
        money is spent. Settling a reservation that is already settled
        overwrites its actual, so a retried settle cannot count a call twice.

        Raises `KeyError` naming "no reservation" for an id this store never
        issued or has released, and `ValueError` for a negative `actual_usd`.
        """
        ...

    def release(self, reservation_id: str) -> None:
        """Give back a reservation whose call did not happen or did not finish.

        Must be a no-op for an id already released, never issued, or settled:
        a caller releases from a `finally`, and settled spend is not given back.
        """
        ...

    def spent(self, period: str) -> float:
        """The settled spend in `period`. Live reservations are not counted."""
        ...

    def reserved(self, period: str, *, stale_after: timedelta) -> float:
        """The amount held by `period`'s live, unsettled reservations."""
        ...
