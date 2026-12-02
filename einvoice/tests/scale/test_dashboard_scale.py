from __future__ import annotations

from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from typing import Any

import pytest

from dashboard.reads import WINDOWS, read_window
from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.adapters.postgres.metrics import PostgresMetricsStore
from einvoice.drift import DriftSettings, read_drift
from einvoice.jobs import awaiting_tier3
from einvoice.tests.scale import load
from einvoice.tests.scale.conftest import ScaleDatabase, ScaleFactory
from einvoice.types import ItemState

pytestmark = pytest.mark.scale

PENDING = 1_000
CLAIMED = 200
WHOLE_TABLES = {"invoice_items", "predictions_log"}
SLACK_BUFFERS = 2_500


class _Explained(PostgresMetricsStore):
    def __init__(self, db: ScaleDatabase) -> None:
        super().__init__(db.pool)
        self.plans: list[tuple[str, Mapping[str, Any]]] = []

    def _query(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        with self._pool.connection() as conn:
            row = conn.execute(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {sql}", params).fetchone()
            conn.rollback()
        assert row is not None
        self.plans.append((sql, row[0][0]["Plan"]))
        return super()._query(sql, params)


def _nodes(plan: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    yield plan
    for child in plan.get("Plans", ()):
        yield from _nodes(child)


def _buffers(plan: Mapping[str, Any]) -> int:
    return int(plan["Shared Hit Blocks"]) + int(plan["Shared Read Blocks"])


@pytest.fixture
def scale(scale_db: ScaleFactory) -> ScaleDatabase:
    db = scale_db(predictions=True, pending=PENDING)
    store = PostgresItemStore(db.pool)
    assert len(store.claim_pending(CLAIMED)) == CLAIMED
    claimed = store.claim_pending(CLAIMED, states=[ItemState.AWAITING_TIER3])
    assert len(claimed) == CLAIMED
    return db


def _every_page_read(metrics: PostgresMetricsStore) -> None:
    now = datetime.now(UTC)
    for window in WINDOWS:
        read_window(metrics, window, now)
    read_drift(metrics, now, DriftSettings())
    awaiting_tier3(metrics)


def _rollup_pages(db: ScaleDatabase) -> int:
    with db.pool.connection() as conn:
        row = conn.execute(
            "SELECT (pg_total_relation_size('metric_rollup')"
            " + pg_total_relation_size('metric_deltas')) / current_setting('block_size')::int"
        ).fetchone()
    assert row is not None
    return int(row[0])


def test_every_dashboard_read_is_bounded(scale: ScaleDatabase) -> None:
    metrics = _Explained(scale)
    _every_page_read(metrics)
    bound = _rollup_pages(scale) + SLACK_BUFFERS

    assert metrics.plans
    for sql, plan in metrics.plans:
        scanned = {
            str(node["Relation Name"])
            for node in _nodes(plan)
            if node["Node Type"] == "Seq Scan" and "Relation Name" in node
        }
        assert not scanned & WHOLE_TABLES, f"{sorted(scanned)} scanned whole by:\n{sql}"
        assert _buffers(plan) <= bound, f"{_buffers(plan):,} buffers, over {bound:,}, by:\n{sql}"


def test_the_load_spreads_arrivals_over_its_whole_span(scale: ScaleDatabase) -> None:
    with scale.pool.connection() as conn:
        row = conn.execute(
            """
            SELECT extract(epoch FROM now() - min(arrived_at)) / 86400,
                   extract(epoch FROM now() - max(arrived_at)) / 86400,
                   count(*) FILTER (WHERE arrived_at >= now() - interval '7 days')::float
                       / count(*)
              FROM invoice_items
             WHERE invoice_id LIKE 'INV-%'
            """
        ).fetchone()
    assert row is not None
    oldest, newest, last_week = (float(value) for value in row)

    assert oldest == pytest.approx(load.SPAN_DAYS, abs=0.1)
    assert newest < 0.1
    assert last_week == pytest.approx(7 / load.SPAN_DAYS, abs=0.01)


def test_the_rollup_states_are_the_tables_states(scale: ScaleDatabase) -> None:
    metrics = PostgresMetricsStore(scale.pool)
    with scale.pool.connection() as conn:
        counted: dict[str, int] = dict(
            conn.execute("SELECT state::text, count(*) FROM invoice_items GROUP BY 1").fetchall()
        )

    assert {row.state: row.items for row in metrics.states()} == counted
    assert counted[str(ItemState.PROCESSING)] == CLAIMED
    assert counted[str(ItemState.TIER3_PROCESSING)] == CLAIMED
