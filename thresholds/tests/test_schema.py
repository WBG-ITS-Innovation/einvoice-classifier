from decimal import Decimal

import pytest

from thresholds.schema import Band, ThresholdPolicy, Thresholds, load_policy, validate_policy


def _band(band_id, min_value, max_value, tau1=0.7, tau2=0.6, tau3=0.5):
    return Band(
        band_id=band_id,
        min_value=Decimal(str(min_value)),
        max_value=None if max_value is None else Decimal(str(max_value)),
        tau1=tau1,
        tau2=tau2,
        tau3=tau3,
    )


def _policy(*bands, unknown_value_band="high", currency="XTS", version="v1"):
    return ThresholdPolicy(
        version=version,
        currency=currency,
        unknown_value_band=unknown_value_band,
        bands=list(bands),
    )


def _valid_policy():
    return _policy(
        _band("low", 0, 5000, 0.55, 0.45, 0.40),
        _band("high", 5000, None, 0.90, 0.82, 0.75),
    )


def test_valid_policy_has_no_errors():
    assert validate_policy(_valid_policy()) == []


def test_policy_with_no_bands_is_rejected():
    errors = validate_policy(_policy(unknown_value_band="low"))
    assert any("at least one band" in e for e in errors)


def test_duplicate_band_id_is_rejected():
    policy = _policy(_band("low", 0, 5000), _band("low", 5000, None))
    assert any("duplicate band_id: low" in e for e in validate_policy(policy))


def test_gap_between_bands_is_rejected():
    policy = _policy(_band("low", 0, 5000), _band("high", 6000, None))
    errors = validate_policy(policy)
    assert any("gap" in e.lower() for e in errors)


def test_overlapping_bands_are_rejected():
    policy = _policy(_band("low", 0, 5000), _band("high", 4000, None))
    errors = validate_policy(policy)
    assert any("overlap" in e.lower() for e in errors)


def test_policy_not_starting_at_zero_is_rejected():
    policy = _policy(_band("low", 100, 5000), _band("high", 5000, None))
    errors = validate_policy(policy)
    assert any("must start at 0" in e for e in errors)


def test_policy_without_an_unbounded_band_is_rejected():
    policy = _policy(_band("low", 0, 5000), _band("high", 5000, 100000))
    errors = validate_policy(policy)
    assert any("unbounded" in e.lower() for e in errors)


def test_policy_with_two_unbounded_bands_is_rejected():
    policy = _policy(_band("low", 0, None), _band("high", 5000, None))
    errors = validate_policy(policy)
    assert any("unbounded" in e.lower() for e in errors)


def test_band_with_max_not_above_min_is_rejected():
    policy = _policy(_band("low", 5000, 5000), _band("high", 5000, None))
    errors = validate_policy(policy)
    assert any("max_value" in e for e in errors)


@pytest.mark.parametrize("bad_tau", [-0.1, 1.1])
def test_tau_outside_zero_to_one_is_rejected(bad_tau):
    policy = _policy(
        _band("low", 0, 5000, tau1=bad_tau),
        _band("high", 5000, None),
    )
    errors = validate_policy(policy)
    assert any("tau1" in e for e in errors)


def test_unknown_value_band_must_name_a_real_band():
    policy = _policy(
        _band("low", 0, 5000),
        _band("high", 5000, None),
        unknown_value_band="does_not_exist",
    )
    errors = validate_policy(policy)
    assert any("unknown_value_band" in e for e in errors)


def test_blank_currency_is_rejected():
    policy = _policy(_band("low", 0, 5000), _band("high", 5000, None), currency="  ")
    errors = validate_policy(policy)
    assert any("currency" in e for e in errors)


def test_by_id_and_sorted_bands():
    policy = _policy(_band("high", 5000, None), _band("low", 0, 5000))

    assert set(policy.by_id()) == {"low", "high"}
    assert [b.band_id for b in policy.sorted_bands()] == ["low", "high"]


def test_load_policy_round_trips(tmp_path):
    path = tmp_path / "v1.yaml"
    path.write_text(
        """
version: v1
currency: XTS
unknown_value_band: critical
description: test policy
bands:
  - band_id: low
    min_value: 0
    max_value: 5000
    tau1: 0.55
    tau2: 0.45
    tau3: 0.40
  - band_id: critical
    min_value: 5000
    max_value: null
    tau1: 0.90
    tau2: 0.82
    tau3: 0.75
    notes: strictest
""",
        encoding="utf-8",
    )

    policy = load_policy(str(path))

    assert policy.version == "v1"
    assert policy.currency == "XTS"
    assert policy.unknown_value_band == "critical"
    assert [b.band_id for b in policy.bands] == ["low", "critical"]
    assert policy.bands[1].max_value is None
    assert policy.bands[1].notes == "strictest"
    assert validate_policy(policy) == []


def test_load_policy_parses_bounds_as_exact_decimals(tmp_path):
    path = tmp_path / "v1.yaml"
    path.write_text(
        """
version: v1
currency: XTS
unknown_value_band: high
bands:
  - band_id: low
    min_value: 0
    max_value: 5000.10
    tau1: 0.5
    tau2: 0.5
    tau3: 0.5
  - band_id: high
    min_value: 5000.10
    max_value: null
    tau1: 0.9
    tau2: 0.9
    tau3: 0.9
""",
        encoding="utf-8",
    )

    policy = load_policy(str(path))

    assert policy.bands[0].max_value == Decimal("5000.10")
    assert isinstance(policy.bands[0].min_value, Decimal)


def test_shipped_policy_is_valid():
    policy = load_policy("profiles/example/thresholds/v1.yaml")

    assert validate_policy(policy) == []
    assert policy.currency == "XTS"
    assert policy.unknown_value_band in policy.by_id()


def test_thresholds_carries_audit_identifiers():
    thresholds = Thresholds(tau1=0.7, tau2=0.6, tau3=0.5, band_id="standard", policy_version="v1")

    assert thresholds.band_id == "standard"
    assert thresholds.policy_version == "v1"
