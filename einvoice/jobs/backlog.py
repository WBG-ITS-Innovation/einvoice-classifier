from __future__ import annotations

from typing import TYPE_CHECKING

from einvoice.jobs._audit import _record_quietly
from einvoice.types import ItemState

if TYPE_CHECKING:
    from einvoice.ports import AuditLog, MetricsStore


def awaiting_tier3(metrics: MetricsStore) -> int:
    return sum(row.items for row in metrics.states() if row.state == str(ItemState.AWAITING_TIER3))


def snapshot_backlog(metrics: MetricsStore, audit: AuditLog) -> int:
    awaiting = awaiting_tier3(metrics)
    _record_quietly(audit, "backlog_snapshot", {"awaiting_tier3": awaiting})
    return awaiting
