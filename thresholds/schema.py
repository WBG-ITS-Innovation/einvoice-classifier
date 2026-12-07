from __future__ import annotations

import itertools
import os
from dataclasses import dataclass, field
from decimal import Decimal

import yaml


@dataclass(frozen=True)
class Band:
    band_id: str
    min_value: Decimal
    max_value: Decimal | None
    tau1: float
    tau2: float
    tau3: float
    notes: str | None = None


@dataclass(frozen=True)
class ThresholdPolicy:
    version: str
    currency: str
    unknown_value_band: str
    bands: list[Band] = field(default_factory=list)
    description: str | None = None

    def by_id(self) -> dict[str, Band]:
        return {b.band_id: b for b in self.bands}

    def sorted_bands(self) -> list[Band]:
        return sorted(self.bands, key=lambda b: b.min_value)


@dataclass(frozen=True)
class Thresholds:
    tau1: float
    tau2: float
    tau3: float
    band_id: str
    policy_version: str


def _to_decimal(value: object) -> Decimal:
    return Decimal(str(value))


def load_policy(path: str | os.PathLike[str]) -> ThresholdPolicy:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    bands = [
        Band(
            band_id=entry["band_id"],
            min_value=_to_decimal(entry["min_value"]),
            max_value=None if entry.get("max_value") is None else _to_decimal(entry["max_value"]),
            tau1=float(entry["tau1"]),
            tau2=float(entry["tau2"]),
            tau3=float(entry["tau3"]),
            notes=entry.get("notes"),
        )
        for entry in raw["bands"]
    ]
    return ThresholdPolicy(
        version=raw["version"],
        currency=raw["currency"],
        unknown_value_band=raw["unknown_value_band"],
        bands=bands,
        description=raw.get("description"),
    )


def validate_policy(policy: ThresholdPolicy) -> list[str]:
    errors: list[str] = []

    if not policy.currency or not policy.currency.strip():
        errors.append("currency must be a non-empty string")

    if not policy.bands:
        errors.append("policy must define at least one band")
        return errors

    errors.extend(_band_errors(policy.bands))
    errors.extend(_coverage_errors(policy))

    if policy.unknown_value_band not in policy.by_id():
        errors.append(
            f"unknown_value_band '{policy.unknown_value_band}' does not name a defined band"
        )

    refusal = placeholder_refusal(policy)
    if refusal is not None:
        errors.append(refusal)

    return errors


def _band_errors(bands: list[Band]) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for band in bands:
        if band.band_id in seen:
            errors.append(f"duplicate band_id: {band.band_id}")
        seen.add(band.band_id)

        if band.max_value is not None and band.max_value <= band.min_value:
            errors.append(
                f"band '{band.band_id}': max_value ({band.max_value}) "
                f"must be greater than min_value ({band.min_value})"
            )

        for name, tau in (("tau1", band.tau1), ("tau2", band.tau2), ("tau3", band.tau3)):
            if not 0.0 <= tau <= 1.0:
                errors.append(f"band '{band.band_id}': {name} ({tau}) must be within [0, 1]")
    return errors


def _coverage_errors(policy: ThresholdPolicy) -> list[str]:
    errors: list[str] = []
    unbounded = [b.band_id for b in policy.bands if b.max_value is None]
    if len(unbounded) != 1:
        errors.append(
            "exactly one band must be unbounded above (max_value: null) so the policy "
            f"covers [0, inf); found {len(unbounded)}: {sorted(unbounded)}"
        )

    ordered = policy.sorted_bands()

    if ordered[0].min_value != Decimal("0"):
        errors.append(f"the lowest band must start at 0, not {ordered[0].min_value}")

    for current, following in itertools.pairwise(ordered):
        errors.extend(_adjacency_errors(current, following))
    return errors


def _adjacency_errors(current: Band, following: Band) -> list[str]:
    if current.max_value is None:
        return [
            f"band '{current.band_id}' is unbounded above but is not the highest band; "
            f"'{following.band_id}' starts at {following.min_value}"
        ]
    if current.max_value < following.min_value:
        return [
            f"gap between '{current.band_id}' (ends {current.max_value}) and "
            f"'{following.band_id}' (starts {following.min_value})"
        ]
    if current.max_value > following.min_value:
        return [
            f"overlap between '{current.band_id}' (ends {current.max_value}) and "
            f"'{following.band_id}' (starts {following.min_value})"
        ]
    return []


PLACEHOLDER_MARKER = "PLACEHOLDER"


def placeholder_refusal(policy: ThresholdPolicy) -> str | None:
    texts = [("description", policy.description)] + [
        (f"band '{band.band_id}' notes", band.notes) for band in policy.bands
    ]
    marked = [where for where, text in texts if text and PLACEHOLDER_MARKER in text]
    if not marked:
        return None
    return (
        f"threshold policy {policy.version} is a placeholder ({', '.join(marked)} carries "
        f"{PLACEHOLDER_MARKER!r}): read its thresholds off gold as "
        "docs/runbooks/reapply-threshold-policy.md describes, then remove the marker"
    )
