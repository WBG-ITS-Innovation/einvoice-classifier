from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from psycopg.rows import dict_row

from einvoice.adapters.postgres.connection import transaction
from einvoice.adapters.postgres.rows import row_to_item
from einvoice.jobs._audit import _record_quietly
from einvoice.jobs._record import record_chunk
from einvoice.types import ItemState

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

    from einvoice.adapters.postgres.items import PostgresItemStore
    from einvoice.cascade import ItemClassifier
    from einvoice.ports import AuditLog, Cache, ItemStore, MetricsStore


@dataclass(frozen=True)
class IngestReport:
    claimed: int
    inserted: int
    duplicates: int


_LANDING_CLAIM_COLUMNS_SQL = (
    "landing_id, invoice_id, line_no, description, line_value, currency, context"
)


def ingest_once(
    pool: ConnectionPool, store: PostgresItemStore, *, batch_size: int = 1000
) -> IngestReport:
    with transaction(pool) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(
                f"""
                SELECT {_LANDING_CLAIM_COLUMNS_SQL}
                FROM invoice_landing
                WHERE ingested_at IS NULL
                ORDER BY landing_id
                LIMIT %s
                FOR UPDATE SKIP LOCKED
                """,  # noqa: S608 - interpolates module SQL constants; every value is a bound parameter
                (batch_size,),
            ).fetchall()
        if not rows:
            return IngestReport(claimed=0, inserted=0, duplicates=0)

        items = [row_to_item(row) for row in rows]
        inserted = store.on(conn).insert_items(items)
        conn.execute(
            "UPDATE invoice_landing SET ingested_at = now() WHERE landing_id = ANY(%s)",
            ([row["landing_id"] for row in rows],),
        )
    return IngestReport(claimed=len(rows), inserted=inserted, duplicates=len(rows) - inserted)


@dataclass(frozen=True)
class ClassifyReport:
    processed: int
    by_state: dict[str, int] = field(default_factory=dict)
    cache: dict[str, int] = field(default_factory=dict)
    remaining: int | None = None


def classify_once(
    store: ItemStore,
    cache: Cache,
    classifier: ItemClassifier,
    *,
    limit: int,
    states: Sequence[ItemState] = (),
    audit: AuditLog | None = None,
    metrics: MetricsStore | None = None,
    remaining_state: ItemState | None = None,
    order_by: str | None = None,
) -> ClassifyReport:
    items = store.claim_pending(limit, states=states, order_by=order_by)
    cache_before = classifier.cache.counters.snapshot()
    by_state: Counter[str] = Counter()
    for results in classifier.classify_chunks(items):
        written, failure = record_chunk(store, results)
        by_state.update(str(result.state) for result in written)
        if failure is not None:
            raise failure

    remaining = None
    if metrics is not None and remaining_state is not None:
        remaining = sum(row.items for row in metrics.states() if row.state == str(remaining_state))

    report = ClassifyReport(
        processed=len(items),
        by_state=dict(by_state),
        cache=classifier.cache.counters.since(cache_before),
        remaining=remaining,
    )
    if audit is not None:
        _record_quietly(
            audit,
            "classify_run",
            {
                "processed": report.processed,
                "by_state": report.by_state,
                "cache": report.cache,
                "remaining": report.remaining,
                "states": [str(s) for s in states],
            },
        )
    return report
