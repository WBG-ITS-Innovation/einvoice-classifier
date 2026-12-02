from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest

from einvoice.adapters.memory import InMemorySpendStore
from einvoice.llm.provider import ProviderUnavailable
from einvoice.llm.spend import store_budget, utc_period

NOW = datetime(2026, 11, 13, 12, 0, tzinfo=UTC)
STALE = timedelta(minutes=30)


class Clock:
    def __init__(self, at: datetime = NOW):
        self.at = at

    def __call__(self) -> datetime:
        return self.at


def _budget(store, *, cap_usd=1.00, clock=None, **kwargs):
    return store_budget(store, cap_usd=cap_usd, clock=clock or Clock(), **kwargs)


def test_the_period_is_the_utc_month():
    evening_four_hours_west = datetime(2026, 11, 30, 21, 0, tzinfo=timezone(timedelta(hours=-4)))

    assert utc_period(NOW) == "2026-11"
    assert utc_period(evening_four_hours_west) == "2026-12"


def test_a_naive_clock_is_refused():
    with pytest.raises(ValueError, match="timezone-aware"):
        utc_period(datetime(2026, 11, 13, 12, 0))  # noqa: DTZ001 - the naive value is the input under test


def test_a_settled_call_records_its_actual_in_the_clocks_month():
    store = InMemorySpendStore(now=Clock())
    budget = _budget(store, clock=Clock(datetime(2026, 12, 1, 0, 30, tzinfo=UTC)))

    with budget(0.40) as settle:
        assert store.reserved("2026-12", stale_after=STALE) == pytest.approx(0.40)
        settle(0.25)

    assert store.spent("2026-12") == pytest.approx(0.25)
    assert store.reserved("2026-12", stale_after=STALE) == 0.0
    assert store.spent("2026-11") == 0.0


def test_an_exception_inside_the_block_releases_the_reservation():
    store = InMemorySpendStore(now=Clock())

    with pytest.raises(RuntimeError, match="the call failed"), _budget(store)(0.40):
        raise RuntimeError("the call failed")

    assert store.reserved("2026-11", stale_after=STALE) == 0.0
    assert store.spent("2026-11") == 0.0


def test_a_block_left_without_settling_releases_the_reservation():
    store = InMemorySpendStore(now=Clock())

    with _budget(store)(0.40):
        pass

    assert store.reserved("2026-11", stale_after=STALE) == 0.0


def test_an_exception_after_settling_keeps_the_spend():
    store = InMemorySpendStore(now=Clock())

    with pytest.raises(RuntimeError, match="after the call"), _budget(store)(0.40) as settle:
        settle(0.30)
        raise RuntimeError("after the call")

    assert store.spent("2026-11") == pytest.approx(0.30)
    assert store.reserved("2026-11", stale_after=STALE) == 0.0


def test_a_reservation_past_the_cap_raises_provider_unavailable():
    store = InMemorySpendStore(now=Clock())
    budget = _budget(store, cap_usd=1.00)
    with budget(0.80) as settle:
        settle(0.80)

    with (
        pytest.raises(ProviderUnavailable, match=r"monthly cap of 1.00 USD for 2026-11"),
        budget(0.30),
    ):
        pytest.fail("the block ran although the cap refused the reservation")

    assert store.spent("2026-11") == pytest.approx(0.80)
    assert store.reserved("2026-11", stale_after=STALE) == 0.0


def test_stale_after_reaches_the_store():
    clock = Clock()
    store = InMemorySpendStore(now=clock)
    budget = _budget(store, clock=clock, stale_after=timedelta(minutes=5))
    abandoned = budget(0.90)
    abandoned.__enter__()
    with pytest.raises(ProviderUnavailable, match="monthly cap"):
        budget(0.90).__enter__()

    clock.at = NOW + timedelta(minutes=6)

    with budget(0.90) as settle:
        settle(0.10)
    assert store.spent("2026-11") == pytest.approx(0.10)


def test_the_default_staleness_is_thirty_minutes():
    clock = Clock()
    store = InMemorySpendStore(now=clock)
    budget = _budget(store, clock=clock)
    abandoned = budget(0.90)
    abandoned.__enter__()

    clock.at = NOW + timedelta(minutes=29)
    with pytest.raises(ProviderUnavailable, match="monthly cap"):
        budget(0.90).__enter__()

    clock.at = NOW + timedelta(minutes=31)
    with budget(0.90) as settle:
        settle(0.10)
    assert store.spent("2026-11") == pytest.approx(0.10)


@pytest.mark.parametrize("cap_usd", [0.0, -1.0])
def test_a_cap_that_is_not_positive_is_refused(cap_usd):
    with pytest.raises(ValueError, match="cap_usd must be positive"):
        _budget(InMemorySpendStore(), cap_usd=cap_usd)


def test_a_stale_reservation_settled_past_the_cap_is_reported(capsys):
    clock = Clock()
    store = InMemorySpendStore(now=clock)
    budget = _budget(store, clock=clock)
    slow = budget(0.60)
    settle_slow = slow.__enter__()

    clock.at = NOW + STALE + timedelta(minutes=1)
    with budget(0.60) as settle:
        settle(0.60)
    assert capsys.readouterr().err == ""
    settle_slow(0.50)
    slow.__exit__(None, None, None)

    assert store.spent("2026-11") == pytest.approx(1.10)
    assert capsys.readouterr().err == (
        "llm spend for 2026-11 settled at 1.1000 USD, past the monthly cap of 1.00 USD\n"
    )


def test_a_settle_within_the_cap_reports_nothing(capsys):
    store = InMemorySpendStore(now=Clock())
    with _budget(store)(0.90) as settle:
        settle(1.00)

    assert capsys.readouterr().err == ""
