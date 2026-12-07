from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from einvoice import drift
from einvoice.drift import (
    DriftSettings,
    DriftWindows,
    drift_signals,
    jensen_shannon,
    resolve_drift,
)
from einvoice.metrics import CategoryCount, ConfidenceBin, TierEscalation

NOW = datetime(2026, 11, 2, 12, tzinfo=UTC)
CURRENT = (NOW - timedelta(days=7), NOW)
BASELINE = (NOW - timedelta(days=35), NOW - timedelta(days=7))
LOOSE = DriftSettings(min_items=1)


class FakeMetrics:
    def __init__(self, categories=None, bins=None, escalation=None):
        self.categories = categories or {}
        self.bins = bins or {}
        self.escalation = escalation or {}
        self.calls = []

    def category_counts(self, start, end):
        self.calls.append(("category_counts", start, end))
        return self.categories.get((start, end), [])

    def confidence_bins(self, start, end):
        self.calls.append(("confidence_bins", start, end))
        return self.bins.get((start, end), [])

    def tier_escalation(self, since=None, until=None):
        self.calls.append(("tier_escalation", since, until))
        return self.escalation.get((since, until), [])


def _by_signal(signals):
    return {(s.signal, s.subject): s for s in signals}


def test_identical_distributions_do_not_diverge():
    assert jensen_shannon({"a": 3, "b": 1}, {"a": 30, "b": 10}) == pytest.approx(0.0)


def test_disjoint_distributions_diverge_completely():
    assert jensen_shannon({"a": 5}, {"b": 2}) == pytest.approx(1.0)


def test_divergence_matches_a_value_worked_by_hand():
    assert jensen_shannon({"a": 1}, {"a": 1, "b": 1}) == pytest.approx(0.311278, abs=1e-6)


def test_divergence_refuses_an_empty_distribution():
    with pytest.raises(ValueError, match="at least one item"):
        jensen_shannon({}, {"a": 1})


def test_the_windows_are_the_last_week_and_the_four_before_it():
    windows = DriftWindows.ending(NOW)
    assert (windows.current_start, windows.end) == CURRENT
    assert (windows.baseline_start, windows.current_start) == BASELINE


def test_the_current_window_starts_on_the_hour_so_the_baseline_ends_where_it_starts():
    windows = DriftWindows.ending(NOW + timedelta(minutes=20))
    assert windows.current_start == NOW - timedelta(days=7) + timedelta(hours=1)
    assert windows.baseline_start == windows.current_start - timedelta(days=28)
    assert windows.end == NOW + timedelta(minutes=20)


def test_the_windows_refuse_a_naive_now():
    with pytest.raises(ValueError, match="now must be timezone-aware"):
        DriftWindows.ending(datetime(2026, 11, 2))  # noqa: DTZ001 - the naive value is the input under test


def test_each_signal_reads_both_windows():
    metrics = FakeMetrics()
    drift_signals(metrics, NOW, LOOSE)
    assert sorted(metrics.calls) == sorted(
        [
            ("category_counts", *CURRENT),
            ("category_counts", *BASELINE),
            ("confidence_bins", *CURRENT),
            ("confidence_bins", *BASELINE),
            ("tier_escalation", *CURRENT),
            ("tier_escalation", *BASELINE),
        ]
    )


def test_a_category_shift_past_the_threshold_fires():
    metrics = FakeMetrics(
        categories={
            CURRENT: [CategoryCount("alimentos", 10)],
            BASELINE: [CategoryCount("bebidas", 40)],
        }
    )
    signal = _by_signal(drift_signals(metrics, NOW, LOOSE))[("category_shift", "categories")]
    assert signal.value == pytest.approx(1.0)
    assert signal.fired
    assert (signal.current_items, signal.baseline_items) == (10, 40)


def test_an_unchanged_category_mix_does_not_fire():
    metrics = FakeMetrics(
        categories={
            CURRENT: [CategoryCount("alimentos", 10), CategoryCount("bebidas", 10)],
            BASELINE: [CategoryCount("alimentos", 40), CategoryCount("bebidas", 40)],
        }
    )
    signal = _by_signal(drift_signals(metrics, NOW, LOOSE))[("category_shift", "categories")]
    assert signal.measured
    assert not signal.fired


def test_a_window_below_the_floor_is_not_measured_and_never_fires():
    metrics = FakeMetrics(
        categories={
            CURRENT: [CategoryCount("alimentos", 99)],
            BASELINE: [CategoryCount("bebidas", 400)],
        }
    )
    signal = _by_signal(drift_signals(metrics, NOW, DriftSettings(min_items=100)))[
        ("category_shift", "categories")
    ]
    assert signal.value is None
    assert not signal.measured
    assert not signal.fired


def test_a_tiers_falling_mean_confidence_fires():
    metrics = FakeMetrics(
        bins={
            CURRENT: [ConfidenceBin("tier1", 6, 10, 6.5)],
            BASELINE: [ConfidenceBin("tier1", 9, 30, 27.6), ConfidenceBin("tier1", 8, 10, 8.4)],
        }
    )
    signal = _by_signal(drift_signals(metrics, NOW, LOOSE))[("confidence_shift", "tier1")]
    assert signal.current == pytest.approx(0.65)
    assert signal.baseline == pytest.approx(0.9)
    assert signal.value == pytest.approx(0.25)
    assert signal.fired
    assert (signal.current_items, signal.baseline_items) == (10, 40)


def test_a_rising_mean_confidence_does_not_fire():
    metrics = FakeMetrics(
        bins={
            CURRENT: [ConfidenceBin("tier2", 9, 10, 9.5)],
            BASELINE: [ConfidenceBin("tier2", 6, 10, 6.5)],
        }
    )
    signal = _by_signal(drift_signals(metrics, NOW, LOOSE))[("confidence_shift", "tier2")]
    assert signal.value == pytest.approx(-0.3)
    assert not signal.fired


def test_a_tier_with_no_predictions_in_either_window_has_no_signal():
    metrics = FakeMetrics(bins={CURRENT: [ConfidenceBin("tier1", 9, 1, 0.9)]})
    subjects = [
        s.subject for s in drift_signals(metrics, NOW, LOOSE) if s.signal == "confidence_shift"
    ]
    assert subjects == ["tier1"]


def test_a_tier_seen_in_only_one_window_is_reported_but_not_measured():
    metrics = FakeMetrics(bins={CURRENT: [ConfidenceBin("tier1", 9, 1, 0.9)]})
    signal = _by_signal(drift_signals(metrics, NOW, LOOSE))[("confidence_shift", "tier1")]
    assert signal.current == pytest.approx(0.9)
    assert signal.baseline is None
    assert not signal.measured


def test_tier1_escalation_creeping_up_fires():
    metrics = FakeMetrics(
        escalation={
            CURRENT: [TierEscalation("tier1", 100, 30), TierEscalation("tier2", 30, 30)],
            BASELINE: [TierEscalation("tier1", 400, 80)],
        }
    )
    signal = _by_signal(drift_signals(metrics, NOW, LOOSE))[("escalation_creep", "tier1")]
    assert signal.current == pytest.approx(0.3)
    assert signal.baseline == pytest.approx(0.2)
    assert signal.value == pytest.approx(0.1)
    assert signal.fired


def test_a_signal_exactly_at_its_threshold_fires():
    metrics = FakeMetrics(
        escalation={
            CURRENT: [TierEscalation("tier1", 100, 25)],
            BASELINE: [TierEscalation("tier1", 100, 20)],
        }
    )
    signal = _by_signal(
        drift_signals(metrics, NOW, DriftSettings(min_items=1, escalation_rise=0.05))
    )[("escalation_creep", "tier1")]
    assert signal.value == pytest.approx(0.05)
    assert signal.fired


def test_settings_default_to_the_documented_starting_points():
    assert resolve_drift({}) == DriftSettings(
        category_divergence=0.05,
        confidence_drop=0.05,
        escalation_rise=0.05,
        min_items=5000,
    )


def test_settings_read_the_environment():
    settings = resolve_drift(
        {
            "EINVOICE_DRIFT_CATEGORY_DIVERGENCE": "0.1",
            "EINVOICE_DRIFT_CONFIDENCE_DROP": "0.02",
            "EINVOICE_DRIFT_ESCALATION_RISE": "1",
            "EINVOICE_DRIFT_MIN_ITEMS": "50",
        }
    )
    assert settings == DriftSettings(0.1, 0.02, 1.0, 50)


@pytest.mark.parametrize(
    "name, raw, message",
    [
        ("EINVOICE_DRIFT_CATEGORY_DIVERGENCE", "0", "must be greater than 0 and at most 1"),
        ("EINVOICE_DRIFT_CONFIDENCE_DROP", "1.5", "must be greater than 0 and at most 1"),
        ("EINVOICE_DRIFT_ESCALATION_RISE", "nan", "must be greater than 0 and at most 1"),
        ("EINVOICE_DRIFT_ESCALATION_RISE", "lots", "must be a number"),
        ("EINVOICE_DRIFT_MIN_ITEMS", "0", "must be at least 1"),
        ("EINVOICE_DRIFT_MIN_ITEMS", "2.5", "must be a whole number"),
    ],
)
def test_settings_refuse_a_value_out_of_range(name, raw, message):
    with pytest.raises(ValueError, match=f"{name} {message}"):
        resolve_drift({name: raw})


def test_every_setting_is_in_the_config_schema():
    from einvoice import config

    assert set(drift.SETTING_NAMES.values()) <= set(config.BY_NAME)
