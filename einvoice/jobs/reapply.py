from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from einvoice.jobs._audit import _record_quietly
from einvoice.metrics import TIER_ORDER
from einvoice.tiers import admissible
from einvoice.types import HeldItem, ItemState, Resettlement
from thresholds.routing import resolve_thresholds

if TYPE_CHECKING:
    from einvoice.ports import AuditLog, ItemStore
    from thresholds.schema import ThresholdPolicy, Thresholds

TIER_THRESHOLD = {"tier1": "tau1", "tier2": "tau2", "tier3": "tau3"}

STAYS = "stays"
VERSION_MISMATCH = "version_mismatch"
NO_PREDICTIONS = "no_predictions"

DEFAULT_REAPPLY_BATCH = 1000


@dataclass(frozen=True)
class Decision:
    thresholds: Thresholds
    outcome: str
    change: Resettlement | None = None


@dataclass
class ReapplyReport:
    policy_version: str
    applied: bool
    scanned: int = 0
    qualified: int = 0
    moved: int = 0
    by_band: Counter[tuple[str, str]] = field(default_factory=Counter)
    from_policy: Counter[str] = field(default_factory=Counter)
    batches: int = 0
    cursor: str | None = None
    exit_reason: str = "drained"

    @property
    def raced(self) -> int:
        return self.qualified - self.moved if self.applied else 0


def decide(
    held: HeldItem,
    policy: ThresholdPolicy,
    *,
    strict_unknown_value: bool = False,
    model_versions: Mapping[str, str] | None = None,
) -> Decision:
    item = held.item
    thresholds = resolve_thresholds(
        policy, item.line_value, item.currency, strict_unknown_value=strict_unknown_value
    )
    if not held.tier_predictions:
        return Decision(thresholds, NO_PREDICTIONS)
    required = model_versions or {}
    for tier in TIER_ORDER:
        answer = held.tier_predictions.get(tier)
        if not answer or not admissible(answer):
            continue
        top = answer[0]
        if top.confidence < getattr(thresholds, TIER_THRESHOLD[tier]):
            continue
        if tier in required and held.model_versions.get(tier) != required[tier]:
            return Decision(thresholds, VERSION_MISMATCH)
        return Decision(
            thresholds,
            f"{ItemState.DONE.value} via {tier}",
            Resettlement(
                invoice_id=item.invoice_id,
                line_no=item.line_no,
                category=top.category,
                confidence=top.confidence,
                source=tier,
                thresholds=thresholds,
            ),
        )
    return Decision(thresholds, STAYS)


def reapply_policy(
    store: ItemStore,
    policy: ThresholdPolicy,
    *,
    apply: bool,
    batch_size: int = DEFAULT_REAPPLY_BATCH,
    limit: int | None = None,
    after: str | None = None,
    strict_unknown_value: bool = False,
    model_versions: Mapping[str, str] | None = None,
    audit: AuditLog | None = None,
    progress: Callable[[ReapplyReport], None] | None = None,
) -> ReapplyReport:
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, not {batch_size}")
    report = ReapplyReport(policy_version=policy.version, applied=apply, cursor=after)
    while limit is None or report.scanned < limit:
        size = batch_size if limit is None else min(batch_size, limit - report.scanned)
        batch = store.held_low_confidence(size, after=report.cursor)
        if not batch.items:
            break
        changes = _decide_batch(
            batch.items,
            policy,
            report,
            strict_unknown_value=strict_unknown_value,
            model_versions=model_versions,
        )
        moved = store.resettle(changes) if apply and changes else []
        report.moved += len(moved)
        report.batches += 1
        report.cursor = batch.cursor
        if apply and audit is not None:
            _audit_batch(audit, policy, changes, moved, batch.cursor)
        if progress is not None:
            progress(report)
    else:
        report.exit_reason = "limit"
    if audit is not None and apply:
        _record_quietly(audit, "threshold_reapply_run", _summary(report))
    return report


def _decide_batch(
    items: Sequence[HeldItem],
    policy: ThresholdPolicy,
    report: ReapplyReport,
    *,
    strict_unknown_value: bool,
    model_versions: Mapping[str, str] | None,
) -> list[Resettlement]:
    changes: list[Resettlement] = []
    for held in items:
        decision = decide(
            held,
            policy,
            strict_unknown_value=strict_unknown_value,
            model_versions=model_versions,
        )
        report.scanned += 1
        report.by_band[(decision.thresholds.band_id, decision.outcome)] += 1
        report.from_policy[held.thresholds.policy_version if held.thresholds else "none"] += 1
        if decision.change is not None:
            report.qualified += 1
            changes.append(decision.change)
    return changes


def _audit_batch(
    audit: AuditLog,
    policy: ThresholdPolicy,
    changes: list[Resettlement],
    moved: list[tuple[str, int]],
    cursor: str | None,
) -> None:
    landed = set(moved)
    _record_quietly(
        audit,
        "threshold_reapply",
        {
            "policy_version": policy.version,
            "qualified": len(changes),
            "moved": len(moved),
            "cursor": cursor,
            "items": [
                [c.invoice_id, c.line_no, c.source, c.thresholds.band_id, c.category]
                for c in changes
                if (c.invoice_id, c.line_no) in landed
            ],
        },
    )


def _summary(report: ReapplyReport) -> dict[str, Any]:
    return {
        "policy_version": report.policy_version,
        "scanned": report.scanned,
        "qualified": report.qualified,
        "moved": report.moved,
        "raced": report.raced,
        "batches": report.batches,
        "cursor": report.cursor,
        "exit_reason": report.exit_reason,
        "by_band": [
            {"band": band, "outcome": outcome, "items": count}
            for (band, outcome), count in sorted(report.by_band.items())
        ],
        "from_policy": dict(report.from_policy),
    }
