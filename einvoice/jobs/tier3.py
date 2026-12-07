from __future__ import annotations

import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from einvoice.jobs._audit import _record_quietly
from einvoice.jobs._record import record_chunk
from einvoice.jobs.backlog import awaiting_tier3
from einvoice.tiers import TierUnavailable
from einvoice.types import ItemState

if TYPE_CHECKING:
    from einvoice.cascade import ItemClassifier
    from einvoice.ports import AuditLog, Cache, ItemStore, MetricsStore
    from einvoice.types import Item

UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class Tier3RunReport:
    processed: int
    by_state: dict[str, int] = field(default_factory=dict)
    cache: dict[str, int] = field(default_factory=dict)
    remaining: int | None = None
    batches: int = 0
    exit_reason: str = "drained"
    unavailable: str | None = None

    @property
    def progressed(self) -> bool:
        return self.processed > 0 and self.exit_reason != UNAVAILABLE


CLAIM_REFRESH_SECONDS = 60.0


@contextmanager
def _refreshing(store: ItemStore, items: Sequence[Item], every: float | None) -> Iterator[None]:
    if every is None or not every > 0:
        yield
        return
    done = threading.Event()

    def refresh() -> None:
        while not done.wait(every):
            try:
                store.refresh_claims(items)
            except Exception as exc:  # noqa: BLE001 - a missed refresh must not end the pass
                print(
                    f"warning: could not refresh tier-3 claims: {type(exc).__name__}",
                    file=sys.stderr,
                )

    refresher = threading.Thread(target=refresh, name="tier3-claim-refresh", daemon=True)
    refresher.start()
    try:
        yield
    finally:
        done.set()
        refresher.join()


def _classify_claimed(
    store: ItemStore,
    classifier: ItemClassifier,
    items: Sequence[Item],
    by_state: Counter[str],
    *,
    heartbeat: Callable[[], None] | None,
    claim_refresh_seconds: float | None,
) -> tuple[int, str | None]:
    recorded: set[tuple[str, int]] = set()
    try:
        with _refreshing(store, items, claim_refresh_seconds):
            for results in classifier.classify_chunks(
                items,
                prior=store.tier_predictions(items),
                prior_versions=store.tier_model_versions(items),
            ):
                if heartbeat is not None:
                    heartbeat()
                written, failure = record_chunk(store, results)
                recorded.update((r.item.invoice_id, r.item.line_no) for r in written)
                by_state.update(str(result.state) for result in written)
                if failure is not None:
                    raise failure
    except TierUnavailable as exc:
        store.release_claims(
            [i for i in items if (i.invoice_id, i.line_no) not in recorded],
            to=ItemState.AWAITING_TIER3,
        )
        return len(recorded), str(exc)
    return len(items), None


def _awaiting_tier3(metrics: MetricsStore | None) -> int | None:
    if metrics is None:
        return None
    return awaiting_tier3(metrics)


def _audit_run(audit: AuditLog | None, report: Tier3RunReport) -> None:
    if audit is None:
        return
    payload: dict[str, Any] = {
        "processed": report.processed,
        "by_state": report.by_state,
        "cache": report.cache,
        "remaining": report.remaining,
        "batches": report.batches,
        "exit_reason": report.exit_reason,
    }
    if report.unavailable is not None:
        payload[UNAVAILABLE] = report.unavailable
    _record_quietly(audit, "tier3_run", payload)


def tier3_once(
    store: ItemStore,
    cache: Cache,
    classifier: ItemClassifier,
    *,
    limit: int,
    batch_size: int = 200,
    deadline: float | None = None,
    audit: AuditLog | None = None,
    metrics: MetricsStore | None = None,
    heartbeat: Callable[[], None] | None = None,
    claim_refresh_seconds: float | None = None,
) -> Tier3RunReport:
    stop_at = None if deadline is None else time.monotonic() + deadline
    cache_before = classifier.cache.counters.snapshot()
    by_state: Counter[str] = Counter()
    processed = batches = 0
    exit_reason = "drained"
    unavailable: str | None = None

    while processed < limit:
        if stop_at is not None and time.monotonic() >= stop_at:
            exit_reason = "deadline"
            break
        items = store.claim_pending(
            min(batch_size, limit - processed),
            states=[ItemState.AWAITING_TIER3],
            order_by="line_value DESC",
        )
        if not items:
            break
        batches += 1
        if heartbeat is not None:
            heartbeat()
        count, unavailable = _classify_claimed(
            store,
            classifier,
            items,
            by_state,
            heartbeat=heartbeat,
            claim_refresh_seconds=claim_refresh_seconds,
        )
        processed += count
        if unavailable is not None:
            exit_reason = UNAVAILABLE
            break
    else:
        exit_reason = "limit"

    remaining = _awaiting_tier3(metrics)
    report = Tier3RunReport(
        processed=processed,
        by_state=dict(by_state),
        cache=classifier.cache.counters.since(cache_before),
        remaining=remaining,
        batches=batches,
        exit_reason=exit_reason,
        unavailable=unavailable,
    )
    _audit_run(audit, report)
    return report
