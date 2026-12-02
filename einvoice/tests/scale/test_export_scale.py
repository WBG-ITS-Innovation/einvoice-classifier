from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from typing import Any, LiteralString

import pytest

from einvoice.adapters.postgres.items import (
    _HAS_UNEXPORTED_SQL,
    _UNEXPORTED_AFTER_SQL,
    _UNEXPORTED_SQL,
    PostgresItemStore,
)
from einvoice.adapters.postgres.output import PostgresOutputSink
from einvoice.jobs import ExportDrain
from einvoice.tests.scale.conftest import ScaleDatabase, ScaleFactory
from einvoice.types import TERMINAL_STATES, ExportCursor

pytestmark = pytest.mark.scale

BATCH = 1_000
DRAIN_FRACTION = 0.6
FINAL_DRAIN_CHUNK = 20_000


OWED_INDEXES = {"idx_items_owed_new", "idx_items_owed_review"}


@pytest.fixture
def scale(scale_db: ScaleFactory) -> ScaleDatabase:
    return scale_db()


def _nodes(plan: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    yield plan
    for child in plan.get("Plans", ()):
        yield from _nodes(child)


def _explain(
    db: ScaleDatabase, sql: LiteralString, params: Mapping[str, object], *, analyze: bool
) -> Mapping[str, Any]:
    options = "ANALYZE, BUFFERS, FORMAT JSON" if analyze else "FORMAT JSON"
    with db.pool.connection() as conn:
        row = conn.execute(f"EXPLAIN ({options}) {sql}", params).fetchone()
        conn.rollback()
    assert row is not None
    plan: Mapping[str, Any] = row[0][0]["Plan"]
    return plan


def _read_plan(db: ScaleDatabase, cursor: ExportCursor | None) -> Mapping[str, Any]:
    if cursor is None:
        return _explain(db, _UNEXPORTED_SQL, {"limit": BATCH}, analyze=True)
    return _explain(
        db,
        _UNEXPORTED_AFTER_SQL,
        {"limit": BATCH, "after_at": cursor[0], "after_id": cursor[1]},
        analyze=True,
    )


def _buffers(plan: Mapping[str, Any]) -> int:
    return int(plan["Shared Hit Blocks"]) + int(plan["Shared Read Blocks"])


def _removed_by_filter(plan: Mapping[str, Any]) -> int:
    return sum(int(node.get("Rows Removed by Filter", 0)) for node in _nodes(plan))


def _branches(plan: Mapping[str, Any]) -> tuple[Mapping[str, Any] | None, Mapping[str, Any]]:
    appends = [node for node in _nodes(plan) if node["Node Type"] == "Append"]
    if not appends:
        return None, plan
    review, new = appends[0]["Plans"]
    return review, new


def _owed(db: ScaleDatabase) -> int:
    with db.pool.connection() as conn:
        row = conn.execute(
            """
            SELECT count(*) FROM invoice_items
             WHERE finalized_at IS NOT NULL
               AND state = ANY(%s::item_state[])
               AND (exported_at IS NULL OR reviewed_at > exported_at)
            """,
            ([state.value for state in TERMINAL_STATES],),
        ).fetchone()
    assert row is not None
    return int(row[0])


def _seq_scans_on_items(plan: Mapping[str, Any]) -> list[str]:
    return [
        str(node.get("Alias", node.get("Relation Name")))
        for node in _nodes(plan)
        if node["Node Type"] == "Seq Scan" and node.get("Relation Name") == "invoice_items"
    ]


def _indexes(plan: Mapping[str, Any]) -> set[str]:
    return {str(node["Index Name"]) for node in _nodes(plan) if "Index Name" in node}


def _assert_has_unexported_reads_the_owed_indexes(db: ScaleDatabase, when: str) -> None:
    plan = _explain(db, _HAS_UNEXPORTED_SQL, {}, analyze=True)
    assert _seq_scans_on_items(plan) == [], f"has_unexported seq-scans invoice_items {when}"
    assert _indexes(plan) == OWED_INDEXES, (
        f"has_unexported reads {sorted(_indexes(plan))} {when}, not exactly the owed indexes"
    )
    removed = _removed_by_filter(plan)
    assert removed == 0, (
        f"has_unexported removed {removed:,} rows by filter {when}, touching "
        f"{_buffers(plan):,} shared buffers to walk past rows nothing is owed"
    )


def _without_autovacuum(db: ScaleDatabase) -> None:
    with db.pool.connection() as conn:
        conn.execute("ALTER TABLE invoice_items SET (autovacuum_enabled = off)")


def test_export_batch_cost_is_flat(scale: ScaleDatabase) -> None:
    _without_autovacuum(scale)
    store = PostgresItemStore(scale.pool)
    sink = PostgresOutputSink(scale.pool)
    drain = ExportDrain()
    owed = _owed(scale)
    batches = math.ceil(owed * DRAIN_FRACTION / BATCH)
    sampled = {1: "first", batches // 2: "middle", batches: "last"}
    plans: dict[str, Mapping[str, Any]] = {}

    for number in range(1, batches + 1):
        if number in sampled:
            plans[sampled[number]] = _read_plan(scale, drain.cursor)
        report = drain.run(store, sink, limit=BATCH)
        assert report.marked == BATCH, f"batch {number} of {batches} marked {report.marked}"

    for name, plan in plans.items():
        removed = _removed_by_filter(_branches(plan)[1])
        assert removed < BATCH, (
            f"the {name} export read removed {removed:,} never-exported rows by filter, at "
            f"least a whole batch of {BATCH:,}: it walks past rows it is not owed rather than "
            f"reading an index that holds only owed ones"
        )
    first = _buffers(_branches(plans["first"])[1])
    for name in ("middle", "last"):
        later = _buffers(_branches(plans[name])[1])
        assert later <= 2 * first, (
            f"the {name} export read's never-exported branch touched {later:,} shared buffers "
            f"against the first's {first:,}: it re-walks index entries of rows already exported"
        )

    _assert_has_unexported_reads_the_owed_indexes(scale, "part way through a drain")


def _review_branch_removed(db: ScaleDatabase, cursor: ExportCursor | None) -> tuple[int, int]:
    review, _ = _branches(_read_plan(db, cursor))
    assert review is not None
    return int(review.get("Actual Rows", 0)), _removed_by_filter(review)


def test_the_review_branch_reads_only_owed_reviews(scale: ScaleDatabase) -> None:
    store = PostgresItemStore(scale.pool)
    sink = PostgresOutputSink(scale.pool)
    drain = ExportDrain()

    offered, removed = _review_branch_removed(scale, None)
    assert offered == BATCH, f"the review branch offered {offered:,} owed reviews, not a batch"
    assert removed == 0, (
        f"the export read's review branch removed {removed:,} rows by filter while reviews "
        f"were still owed"
    )

    while drain.cursor is None:
        assert drain.run(store, sink, limit=BATCH).offered == BATCH
    offered, removed = _review_branch_removed(scale, drain.cursor)
    assert offered == 0
    assert removed == 0, (
        f"the export read's review branch removed {removed:,} rows by filter: it walks "
        f"reviews already exported rather than reading idx_items_owed_review"
    )


def test_has_unexported_is_cheap_when_nothing_is_owed(scale: ScaleDatabase) -> None:
    store = PostgresItemStore(scale.pool)
    sink = PostgresOutputSink(scale.pool)
    drain = ExportDrain()
    while drain.run(store, sink, limit=FINAL_DRAIN_CHUNK).offered:
        pass
    assert _owed(scale) == 0
    assert store.has_unexported() is False

    _assert_has_unexported_reads_the_owed_indexes(scale, "after a drain")

    with scale.pool.connection() as conn:
        conn.autocommit = True
        conn.execute("VACUUM ANALYZE invoice_items")
        conn.autocommit = False
    _assert_has_unexported_reads_the_owed_indexes(scale, "once the drain is vacuumed")
