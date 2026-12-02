from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta

from einvoice import config
from einvoice.types import ItemState

TARGETS: tuple[str, ...] = (
    "invoice_landing",
    "invoice_items:DONE",
    "invoice_items:UNCLASSIFIABLE_NUMERIC",
    "invoice_items:OUT_OF_SCOPE",
    "invoice_items:LOW_CONFIDENCE",
    "invoice_items:FAILED",
    "invoice_items:REVIEWED",
    "classified_items_output",
    "audit_entries",
    "command_runs",
)

WINDOW_SETTING: Mapping[str, str] = {
    "invoice_landing": "EINVOICE_RETENTION_LANDING_DAYS",
    "invoice_items:DONE": "EINVOICE_RETENTION_DONE_DAYS",
    "invoice_items:UNCLASSIFIABLE_NUMERIC": "EINVOICE_RETENTION_UNCLASSIFIABLE_NUMERIC_DAYS",
    "invoice_items:OUT_OF_SCOPE": "EINVOICE_RETENTION_OUT_OF_SCOPE_DAYS",
    "invoice_items:LOW_CONFIDENCE": "EINVOICE_RETENTION_LOW_CONFIDENCE_DAYS",
    "invoice_items:FAILED": "EINVOICE_RETENTION_FAILED_DAYS",
    "invoice_items:REVIEWED": "EINVOICE_RETENTION_REVIEWED_DAYS",
    "classified_items_output": "EINVOICE_RETENTION_OUTPUT_DAYS",
    "audit_entries": "EINVOICE_RETENTION_AUDIT_DAYS",
    "command_runs": "EINVOICE_RETENTION_COMMANDS_DAYS",
}

INDEFINITE: tuple[str, ...] = (
    "classification_cache",
    "reviewed_examples",
    "threshold_policies",
    "threshold_bands",
    "purge_runs",
    "reference_changes",
    "schema_migrations",
    "predictions_log",
)

_ITEM_PREFIX = "invoice_items:"


def item_state(target: str) -> ItemState | None:
    if not target.startswith(_ITEM_PREFIX):
        return None
    return ItemState(target[len(_ITEM_PREFIX) :])


@dataclass(frozen=True)
class RetentionPolicy:
    windows: Mapping[str, timedelta]

    def cutoff(self, target: str, now: datetime) -> datetime:
        return now - self.windows[target]

    def summary(self) -> str:
        return ", ".join(f"{target}={int(self.windows[target].days)}d" for target in TARGETS)


def validate_retention(policy: RetentionPolicy) -> list[str]:
    errors: list[str] = []
    missing = set(TARGETS) - set(policy.windows)
    errors.extend(f"{target} has no retention window" for target in sorted(missing))
    unknown = set(policy.windows) - set(TARGETS)
    errors.extend(
        f"{target} has a retention window but is not a purge target" for target in sorted(unknown)
    )

    item_windows = [
        policy.windows[t] for t in TARGETS if t.startswith(_ITEM_PREFIX) and t in policy.windows
    ]
    output = policy.windows.get("classified_items_output")
    if item_windows and output is not None and output < max(item_windows):
        errors.append(
            "classified_items_output must be retained at least as long as the "
            f"longest item window ({max(item_windows).days}d), or a published "
            "row can be deleted while its item is still counted"
        )
    return errors


def resolve_retention(env: Mapping[str, str] | None = None) -> RetentionPolicy:
    windows: dict[str, timedelta] = {}
    errors: list[str] = []
    for target in TARGETS:
        name = WINDOW_SETTING[target]
        raw = config.get(name, env)
        try:
            days = int(raw)
        except (TypeError, ValueError):
            errors.append(f"{name} must be a whole number of days, got {raw!r}")
            continue
        if days <= 0:
            errors.append(f"{name} must be greater than zero, got {days}")
            continue
        windows[target] = timedelta(days=days)
    if errors:
        raise ValueError("invalid retention configuration:\n" + "\n".join(errors))
    return RetentionPolicy(windows=windows)
