from __future__ import annotations

from decimal import Decimal, InvalidOperation

from thresholds.schema import ThresholdPolicy, Thresholds

TIER1 = "tier1"
TIER2 = "tier2"
TIER3 = "tier3"
REVIEW_TIER = "review"


def _as_decimal(value: object) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, Decimal):
        return value
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None


def _thresholds_for(policy: ThresholdPolicy, band_id: str) -> Thresholds:
    band = policy.by_id()[band_id]
    return Thresholds(
        tau1=band.tau1,
        tau2=band.tau2,
        tau3=band.tau3,
        band_id=band.band_id,
        policy_version=policy.version,
    )


def _fallback_band(policy: ThresholdPolicy, strict: bool) -> str:
    if not strict:
        return policy.unknown_value_band
    return policy.sorted_bands()[-1].band_id


def resolve_thresholds(
    policy: ThresholdPolicy,
    line_value: object,
    currency: str | None = None,
    *,
    strict_unknown_value: bool = False,
) -> Thresholds:
    fallback = _fallback_band(policy, strict_unknown_value)

    if currency is not None and currency.strip().upper() != policy.currency.strip().upper():
        return _thresholds_for(policy, fallback)

    value = _as_decimal(line_value)
    if value is None or value < Decimal("0"):
        return _thresholds_for(policy, fallback)

    for band in policy.sorted_bands():
        if value < band.min_value:
            continue
        if band.max_value is None or value < band.max_value:
            return _thresholds_for(policy, band.band_id)

    return _thresholds_for(policy, fallback)


def _strong_enough(source_tier: str, confidence: float, thresholds: Thresholds) -> bool:
    if source_tier == TIER1:
        return confidence >= thresholds.tau1
    if source_tier == TIER2:
        return confidence >= thresholds.tau2
    if source_tier == TIER3:
        return confidence >= thresholds.tau3
    raise ValueError(
        f"unrecognised source_tier {source_tier!r}; "
        f"expected one of {REVIEW_TIER!r}, {TIER1!r}, {TIER2!r}, {TIER3!r}"
    )


def admission_reason(
    source_tier: str,
    confidence: float,
    thresholds: Thresholds,
    *,
    entry_fingerprint: str | None = None,
    item_fingerprint: str | None = None,
) -> str:
    if source_tier == REVIEW_TIER:
        return "admitted"
    if entry_fingerprint is not None and entry_fingerprint != item_fingerprint:
        return "context"
    if not _strong_enough(source_tier, confidence, thresholds):
        return "weak"
    return "admitted"


def admit(
    source_tier: str,
    confidence: float,
    thresholds: Thresholds,
    *,
    entry_fingerprint: str | None = None,
    item_fingerprint: str | None = None,
) -> bool:
    return (
        admission_reason(
            source_tier,
            confidence,
            thresholds,
            entry_fingerprint=entry_fingerprint,
            item_fingerprint=item_fingerprint,
        )
        == "admitted"
    )
