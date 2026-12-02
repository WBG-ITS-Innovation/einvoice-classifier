from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from einvoice.conformance._fixtures import _PERIOD, _STALE, _Clock


class SpendStoreContract:
    def make_store(self, now: Callable[[], datetime]) -> Any:
        raise NotImplementedError

    def another_handle(self, store: Any, now: Callable[[], datetime]) -> Any:
        raise NotImplementedError

    def _store(self) -> tuple[Any, _Clock]:
        clock = _Clock(datetime(2026, 11, 13, 12, 0, tzinfo=UTC))
        return self.make_store(clock), clock

    def test_a_reservation_past_the_cap_is_refused(self) -> None:
        store, _ = self._store()

        first = store.reserve(_PERIOD, 0.60, cap_usd=1.00, stale_after=_STALE)
        refused = store.reserve(_PERIOD, 0.50, cap_usd=1.00, stale_after=_STALE)
        exact = store.reserve(_PERIOD, 0.40, cap_usd=1.00, stale_after=_STALE)

        assert first is not None
        assert refused is None
        assert exact is not None and exact != first
        assert store.reserved(_PERIOD, stale_after=_STALE) == pytest.approx(1.00)
        assert store.spent(_PERIOD) == 0.0

    def test_concurrent_reservations_never_overshoot(self) -> None:
        store, clock = self._store()
        handles = [store, self.another_handle(store, clock)]
        barrier = threading.Barrier(20)
        granted: list[str] = []
        guard = threading.Lock()

        def reserve(n: int) -> None:
            barrier.wait()
            reservation = handles[n % 2].reserve(_PERIOD, 0.10, cap_usd=1.00, stale_after=_STALE)
            if reservation is not None:
                with guard:
                    granted.append(reservation)

        threads = [threading.Thread(target=reserve, args=(n,)) for n in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(granted) <= 10, (
            f"{len(granted)} reservations of 0.10 were granted against a 1.00 cap"
        )
        assert len(granted) == 10, f"only {len(granted)} of the ten that fit were granted"
        assert len(set(granted)) == 10
        assert store.reserved(_PERIOD, stale_after=_STALE) == pytest.approx(1.00)

    def test_a_stale_reservation_stops_counting(self) -> None:
        store, clock = self._store()
        store.reserve(_PERIOD, 0.80, cap_usd=1.00, stale_after=_STALE)
        assert store.reserve(_PERIOD, 0.50, cap_usd=1.00, stale_after=_STALE) is None

        clock.advance(_STALE + timedelta(seconds=1))

        assert store.reserved(_PERIOD, stale_after=_STALE) == 0.0
        assert store.reserve(_PERIOD, 0.50, cap_usd=1.00, stale_after=_STALE) is not None

    def test_a_reservation_younger_than_stale_after_still_counts(self) -> None:
        store, clock = self._store()
        store.reserve(_PERIOD, 0.80, cap_usd=1.00, stale_after=_STALE)

        clock.advance(_STALE - timedelta(seconds=1))

        assert store.reserved(_PERIOD, stale_after=_STALE) == pytest.approx(0.80)
        assert store.reserve(_PERIOD, 0.50, cap_usd=1.00, stale_after=_STALE) is None

    def test_settle_replaces_the_reservation_with_the_actual(self) -> None:
        store, _clock = self._store()
        reservation = store.reserve(_PERIOD, 0.80, cap_usd=1.00, stale_after=_STALE)

        store.settle(reservation, 0.30)

        assert store.spent(_PERIOD) == pytest.approx(0.30)
        assert store.reserved(_PERIOD, stale_after=_STALE) == 0.0
        assert store.reserve(_PERIOD, 0.80, cap_usd=1.00, stale_after=_STALE) is None
        assert store.reserve(_PERIOD, 0.70, cap_usd=1.00, stale_after=_STALE) is not None

    def test_settled_spend_never_goes_stale(self) -> None:
        store, clock = self._store()
        store.settle(store.reserve(_PERIOD, 0.80, cap_usd=1.00, stale_after=_STALE), 0.90)

        clock.advance(timedelta(days=3))

        assert store.spent(_PERIOD) == pytest.approx(0.90)
        assert store.reserve(_PERIOD, 0.20, cap_usd=1.00, stale_after=_STALE) is None

    def test_a_release_frees_the_reservation(self) -> None:
        store, _ = self._store()
        reservation = store.reserve(_PERIOD, 0.80, cap_usd=1.00, stale_after=_STALE)

        store.release(reservation)
        store.release(reservation)

        assert store.reserved(_PERIOD, stale_after=_STALE) == 0.0
        assert store.spent(_PERIOD) == 0.0
        assert store.reserve(_PERIOD, 1.00, cap_usd=1.00, stale_after=_STALE) is not None

    def test_releasing_a_settled_reservation_keeps_its_spend(self) -> None:
        store, _ = self._store()
        reservation = store.reserve(_PERIOD, 0.80, cap_usd=1.00, stale_after=_STALE)
        store.settle(reservation, 0.30)

        store.release(reservation)

        assert store.spent(_PERIOD) == pytest.approx(0.30)

    def test_settling_an_unknown_reservation_raises(self) -> None:
        store, _ = self._store()
        reservation = store.reserve(_PERIOD, 0.10, cap_usd=1.00, stale_after=_STALE)
        store.release(reservation)

        with pytest.raises(KeyError, match="no reservation"):
            store.settle(reservation, 0.10)
        with pytest.raises(KeyError, match="no reservation"):
            store.settle("never-issued", 0.10)

        assert store.spent(_PERIOD) == 0.0

    def test_a_negative_amount_is_refused(self) -> None:
        store, _ = self._store()

        with pytest.raises(ValueError, match="amount_usd must not be negative"):
            store.reserve(_PERIOD, -0.10, cap_usd=1.00, stale_after=_STALE)
        reservation = store.reserve(_PERIOD, 0.10, cap_usd=1.00, stale_after=_STALE)
        with pytest.raises(ValueError, match="actual_usd must not be negative"):
            store.settle(reservation, -0.10)

    def test_a_malformed_period_is_refused(self) -> None:
        store, _ = self._store()

        for period in ("2026-1", "2026-13", "November", "2026-11-13"):
            with pytest.raises(ValueError, match="YYYY-MM"):
                store.reserve(period, 0.10, cap_usd=1.00, stale_after=_STALE)

    def test_periods_are_independent(self) -> None:
        store, _ = self._store()
        november = store.reserve("2026-11", 1.00, cap_usd=1.00, stale_after=_STALE)
        store.settle(november, 1.00)

        december = store.reserve("2026-12", 1.00, cap_usd=1.00, stale_after=_STALE)

        assert december is not None
        assert store.spent("2026-11") == pytest.approx(1.00)
        assert store.spent("2026-12") == 0.0
        assert store.reserved("2026-12", stale_after=_STALE) == pytest.approx(1.00)
        assert store.reserved("2026-11", stale_after=_STALE) == 0.0
