from decimal import Decimal

import pytest

from thresholds.routing import (
    REVIEW_TIER,
    TIER1,
    TIER2,
    TIER3,
    admission_reason,
    admit,
    resolve_thresholds,
)
from thresholds.schema import Band, ThresholdPolicy, Thresholds


def _band(band_id, min_value, max_value, tau1, tau2, tau3):
    return Band(
        band_id=band_id,
        min_value=Decimal(str(min_value)),
        max_value=None if max_value is None else Decimal(str(max_value)),
        tau1=tau1,
        tau2=tau2,
        tau3=tau3,
    )


def _policy():
    return ThresholdPolicy(
        version="v1",
        currency="XTS",
        unknown_value_band="critical",
        bands=[
            _band("low", 0, 5000, 0.55, 0.45, 0.40),
            _band("standard", 5000, 100000, 0.70, 0.60, 0.50),
            _band("critical", 100000, None, 0.90, 0.82, 0.75),
        ],
    )


@pytest.mark.parametrize(
    "value,expected_band",
    [
        (0, "low"),
        (1, "low"),
        (4999.99, "low"),
        (5000, "standard"),
        (99999.99, "standard"),
        (100000, "critical"),
        (999999999, "critical"),
    ],
)
def test_resolve_picks_the_band_containing_the_value(value, expected_band):
    thresholds = resolve_thresholds(_policy(), Decimal(str(value)))

    assert thresholds.band_id == expected_band


def test_resolve_returns_that_bands_taus_and_audit_identifiers():
    thresholds = resolve_thresholds(_policy(), Decimal("7500"))

    assert (thresholds.tau1, thresholds.tau2, thresholds.tau3) == (0.70, 0.60, 0.50)
    assert thresholds.band_id == "standard"
    assert thresholds.policy_version == "v1"


def test_missing_value_resolves_to_the_unknown_value_band():
    thresholds = resolve_thresholds(_policy(), None)

    assert thresholds.band_id == "critical"


def test_negative_value_resolves_to_the_unknown_value_band():
    thresholds = resolve_thresholds(_policy(), Decimal("-250"))

    assert thresholds.band_id == "critical"


def test_foreign_currency_resolves_to_the_unknown_value_band():
    thresholds = resolve_thresholds(_policy(), Decimal("100"), currency="USD")

    assert thresholds.band_id == "critical"


def test_matching_currency_resolves_normally():
    thresholds = resolve_thresholds(_policy(), Decimal("100"), currency="XTS")

    assert thresholds.band_id == "low"


def test_currency_match_is_case_and_whitespace_insensitive():
    thresholds = resolve_thresholds(_policy(), Decimal("100"), currency=" xts ")

    assert thresholds.band_id == "low"


def test_absent_currency_is_assumed_to_be_the_policy_currency():
    thresholds = resolve_thresholds(_policy(), Decimal("100"), currency=None)

    assert thresholds.band_id == "low"


def test_resolve_accepts_an_int_or_str_value():
    assert resolve_thresholds(_policy(), 100).band_id == "low"
    assert resolve_thresholds(_policy(), "7500").band_id == "standard"


def test_unparseable_value_resolves_to_the_unknown_value_band():
    assert resolve_thresholds(_policy(), "not a number").band_id == "critical"


def _lenient_policy():
    return ThresholdPolicy(
        version="v1",
        currency="XTS",
        unknown_value_band="standard",
        bands=[
            _band("low", 0, 5000, 0.55, 0.45, 0.40),
            _band("standard", 5000, 100000, 0.70, 0.60, 0.50),
            _band("critical", 100000, None, 0.90, 0.82, 0.75),
        ],
    )


def test_a_missing_value_follows_the_policy_rather_than_the_strictest_band():
    thresholds = resolve_thresholds(_lenient_policy(), None)

    assert thresholds.band_id == "standard"
    assert thresholds.tau1 == 0.70


@pytest.mark.parametrize(
    "line_value,currency",
    [(None, None), ("not a number", None), (Decimal("-250"), None), (Decimal("100"), "USD")],
)
def test_strict_mode_holds_every_unusable_value_to_the_highest_value_band(line_value, currency):
    thresholds = resolve_thresholds(
        _lenient_policy(), line_value, currency, strict_unknown_value=True
    )

    assert thresholds.band_id == "critical"
    assert thresholds.tau1 == 0.90


def test_strict_mode_leaves_a_usable_value_alone():
    thresholds = resolve_thresholds(_lenient_policy(), Decimal("100"), strict_unknown_value=True)

    assert thresholds.band_id == "low"


def test_strict_mode_names_a_band_the_policy_declares():
    policy = _lenient_policy()

    strict = resolve_thresholds(policy, None, strict_unknown_value=True)

    assert strict.band_id in policy.by_id()
    assert (strict.tau1, strict.tau2, strict.tau3) == (0.90, 0.82, 0.75)


def _thresholds(tau1=0.70, tau2=0.60, tau3=0.50, band_id="standard"):
    return Thresholds(tau1=tau1, tau2=tau2, tau3=tau3, band_id=band_id, policy_version="v1")


@pytest.mark.parametrize("confidence", [0.0, 0.5, 1.0])
def test_human_reviewed_entries_are_always_admitted(confidence):
    assert admit(REVIEW_TIER, confidence, _thresholds()) is True


@pytest.mark.parametrize(
    "tier,confidence,expected",
    [
        (TIER1, 0.71, True),
        (TIER1, 0.70, True),
        (TIER1, 0.69, False),
        (TIER2, 0.61, True),
        (TIER2, 0.60, True),
        (TIER2, 0.59, False),
        (TIER3, 0.51, True),
        (TIER3, 0.50, True),
        (TIER3, 0.49, False),
    ],
)
def test_each_tier_is_compared_against_its_own_threshold(tier, confidence, expected):
    assert admit(tier, confidence, _thresholds()) is expected


def test_a_tier2_entry_is_not_judged_by_tau1():
    assert admit(TIER2, 0.65, _thresholds(tau1=0.70, tau2=0.60)) is True


def test_a_tier1_entry_is_not_judged_by_tau2():
    assert admit(TIER1, 0.65, _thresholds(tau1=0.70, tau2=0.60)) is False


def test_unknown_source_tier_raises():
    with pytest.raises(ValueError, match="unrecognised source_tier"):
        admit("tier9", 0.99, _thresholds())


def test_the_documented_defeat_scenario_is_prevented():
    policy = _policy()
    cheap = resolve_thresholds(policy, Decimal("50"))
    expensive = resolve_thresholds(policy, Decimal("800000"))

    assert cheap.band_id == "low"
    assert expensive.band_id == "critical"

    assert admit(TIER1, 0.62, cheap) is True
    assert admit(TIER1, 0.62, expensive) is False


def test_context_independent_entries_admit_on_thresholds_alone():
    assert admit(TIER1, 0.80, _thresholds(), entry_fingerprint=None) is True


def test_a_context_dependent_entry_is_refused_when_context_differs():
    assert (
        admit(
            TIER3,
            0.99,
            _thresholds(),
            entry_fingerprint="abc",
            item_fingerprint="def",
        )
        is False
    )


def test_a_context_dependent_entry_is_admitted_when_context_matches():
    assert (
        admit(
            TIER3,
            0.99,
            _thresholds(),
            entry_fingerprint="abc",
            item_fingerprint="abc",
        )
        is True
    )


def test_a_context_dependent_entry_still_needs_to_clear_its_threshold():
    assert (
        admit(
            TIER3,
            0.10,
            _thresholds(tau3=0.50),
            entry_fingerprint="abc",
            item_fingerprint="abc",
        )
        is False
    )


def test_a_context_dependent_entry_is_refused_when_the_item_has_no_context():
    assert (
        admit(TIER3, 0.99, _thresholds(), entry_fingerprint="abc", item_fingerprint=None) is False
    )


def test_reviewed_entries_admit_even_when_context_differs():
    assert (
        admit(
            REVIEW_TIER,
            0.0,
            _thresholds(),
            entry_fingerprint="abc",
            item_fingerprint="def",
        )
        is True
    )


def test_admission_reason_separates_the_two_conditions():
    thresholds = _thresholds()

    assert admission_reason(TIER1, 0.95, thresholds) == "admitted"
    assert admission_reason(TIER1, 0.50, thresholds) == "weak"
    assert (
        admission_reason(TIER1, 0.95, thresholds, entry_fingerprint="a", item_fingerprint="b")
        == "context"
    )


def test_the_admission_rule_reads_the_same_both_ways():
    thresholds = _thresholds(tau1=0.70, tau2=0.60, tau3=0.50)

    table = {
        (REVIEW_TIER, 0.0, None, None): "admitted",
        (REVIEW_TIER, 0.0, "a", "b"): "admitted",
        (TIER1, 0.99, "a", "b"): "context",
        (TIER1, 0.10, "a", "b"): "context",
        (TIER1, 0.70, "a", "a"): "admitted",
        (TIER1, 0.69, "a", "a"): "weak",
        (TIER1, 0.99, None, None): "admitted",
        (TIER2, 0.65, None, None): "admitted",
        (TIER2, 0.59, None, None): "weak",
        (TIER3, 0.55, None, None): "admitted",
        (TIER3, 0.49, None, None): "weak",
    }

    for (tier, confidence, entry_fp, item_fp), expected in table.items():
        reason = admission_reason(
            tier,
            confidence,
            thresholds,
            entry_fingerprint=entry_fp,
            item_fingerprint=item_fp,
        )
        assert reason == expected, (tier, confidence, entry_fp, item_fp, reason)
        allowed = admit(
            tier,
            confidence,
            thresholds,
            entry_fingerprint=entry_fp,
            item_fingerprint=item_fp,
        )
        assert allowed is (expected == "admitted"), (tier, confidence, entry_fp, item_fp)
