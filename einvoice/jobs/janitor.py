from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING

from einvoice.jobs._audit import _record_quietly
from einvoice.types import ItemState

if TYPE_CHECKING:
    from einvoice.ports import AuditLog, ItemStore


@dataclass(frozen=True)
class JanitorReport:
    requeued: int
    failed: int


def run_janitor(
    store: ItemStore,
    audit: AuditLog,
    *,
    tier12_after: timedelta,
    tier3_after: timedelta,
    max_retries: int,
) -> JanitorReport:
    stuck = [
        *store.find_stuck(tier12_after, states=[ItemState.PROCESSING]),
        *store.find_stuck(tier3_after, states=[ItemState.TIER3_PROCESSING]),
    ]

    requeued = failed = 0
    for item in stuck:
        if store.requeue(item, max_retries=max_retries) is ItemState.FAILED:
            failed += 1
        else:
            requeued += 1

    _record_quietly(
        audit, "janitor_run", {"requeued": requeued, "failed": failed, "stuck": len(stuck)}
    )
    return JanitorReport(requeued=requeued, failed=failed)
