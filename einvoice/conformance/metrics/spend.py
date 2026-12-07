from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from einvoice.conformance._fixtures import _PERIOD, _STALE, _Clock
from einvoice.conformance.metrics._base import MetricsStoreContractBase


class MetricsSpendContract(MetricsStoreContractBase):
    def _spend_metrics(self) -> tuple[Any, Any, _Clock]:
        clock = _Clock(datetime(2026, 11, 13, 12, 0, tzinfo=UTC))
        metrics, spend = self.make_spend_metrics(clock)
        return metrics, spend, clock

    def test_llm_spend_is_none_for_a_period_with_no_spend_row(self) -> None:
        metrics, spend, _ = self._spend_metrics()
        spend.reserve("2026-10", 1.0, cap_usd=5.0, stale_after=_STALE)

        assert metrics.llm_spend(_PERIOD) is None

    def test_llm_spend_separates_settled_from_live_reserved_and_leaves_the_cap_unset(self) -> None:
        metrics, spend, _ = self._spend_metrics()
        settled = spend.reserve(_PERIOD, 1.0, cap_usd=10.0, stale_after=_STALE)
        spend.settle(settled, 0.75)
        spend.reserve(_PERIOD, 0.5, cap_usd=10.0, stale_after=_STALE)
        spend.settle(spend.reserve(_PERIOD, 2.0, cap_usd=10.0, stale_after=_STALE), 1.25)
        spend.reserve("2026-10", 3.0, cap_usd=10.0, stale_after=_STALE)

        found = metrics.llm_spend(_PERIOD)

        assert found.spent_usd == pytest.approx(2.0)
        assert found.reserved_usd == pytest.approx(0.5)
        assert found.cap_usd is None

    def test_llm_spend_stops_counting_a_stale_reservation_but_still_reports_the_period(
        self,
    ) -> None:
        metrics, spend, clock = self._spend_metrics()
        spend.reserve(_PERIOD, 0.5, cap_usd=10.0, stale_after=_STALE)
        clock.advance(_STALE + timedelta(seconds=1))

        found = metrics.llm_spend(_PERIOD)

        assert found is not None
        assert found.reserved_usd == 0.0

    def test_llm_spend_refuses_a_period_that_is_not_a_month(self) -> None:
        metrics, _, _ = self._spend_metrics()

        with pytest.raises(ValueError, match="YYYY-MM"):
            metrics.llm_spend("2026-13")
