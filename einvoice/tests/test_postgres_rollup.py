from __future__ import annotations

import dataclasses
import re
import shutil
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, LiteralString

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg_pool import ConnectionPool

from einvoice.adapters.postgres.connection import pool
from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.adapters.postgres.metrics import PostgresMetricsStore
from einvoice.adapters.postgres.migrate import MIGRATIONS_DIR, apply_migrations
from einvoice.adapters.postgres.rollup import (
    backfill_escalated,
    fold_metric_deltas,
    unset_escalated,
)
from einvoice.conformance._fixtures import _item, _now, _result
from einvoice.metrics import CONFIDENCE_BINS, HOURLY_HORIZON
from einvoice.tests.test_postgres_migrate import _fresh_database
from einvoice.types import ABSTAINED, ClassificationResult, Item, ItemState, Prediction

pytestmark = pytest.mark.postgres

Rows = dict[tuple[datetime, tuple[str | None, ...]], tuple[int, float, datetime | None]]

METRICS = ("items", "finalized", "versions", "predictions")

_DIRECT: dict[str, LiteralString] = {
    "items": """
        SELECT date_trunc('hour', arrived_at, 'UTC') AS hour,
               ARRAY[
                   CASE state
                       WHEN 'PROCESSING' THEN 'PENDING'
                       WHEN 'TIER3_PROCESSING' THEN 'AWAITING_TIER3'
                       ELSE state::text
                   END,
                   final_source,
                   threshold_band_id
               ] AS key,
               count(*) AS items, 0.0::float8 AS total, NULL::timestamptz AS last_seen
          FROM invoice_items
         GROUP BY 1, 2
    """,
    "finalized": """
        SELECT date_trunc('hour', finalized_at, 'UTC') AS hour,
               ARRAY[final_source, final_category, reviewed_category] AS key,
               count(*) AS items, 0.0::float8 AS total, NULL::timestamptz AS last_seen
          FROM invoice_items
         WHERE finalized_at IS NOT NULL
         GROUP BY 1, 2
    """,
    "versions": """
        SELECT date_trunc('hour', finalized_at, 'UTC') AS hour,
               ARRAY[v.component, v.version] AS key,
               count(*) AS items, 0.0::float8 AS total, max(finalized_at) AS last_seen
          FROM invoice_items
         CROSS JOIN LATERAL (VALUES
                ('tier1', tier1_model_version),
                ('tier2', tier2_model_version),
                ('tier3', tier3_model_version),
                ('intake_rule', intake_rules_version)
              ) AS v(component, version)
         WHERE v.version IS NOT NULL AND finalized_at IS NOT NULL
         GROUP BY 1, 2
    """,
    "predictions": """
        SELECT date_trunc('hour', p.produced_at, 'UTC') AS hour,
               ARRAY[
                   p.tier,
                   CASE WHEN t.top IS NOT NULL THEN
                       (LEAST(GREATEST(floor(t.top * %(bins)s)::int, 0), %(bins)s - 1))::text
                   END,
                   COALESCE(p.escalated, i.final_source IS DISTINCT FROM p.tier)::text
               ] AS key,
               count(*) AS items, COALESCE(sum(t.top), 0.0) AS total,
               NULL::timestamptz AS last_seen
          FROM predictions_log p
          LEFT JOIN invoice_items i ON i.id = p.item_id
         CROSS JOIN LATERAL (
                SELECT max((e->>'confidence')::float8) AS top
                  FROM jsonb_array_elements(p.predictions) AS e
                 WHERE e->>'category' <> %(abstained)s
              ) AS t
         GROUP BY 1, 2
    """,
}


def _rows(conn: psycopg.Connection[Any], sql: LiteralString, params: dict[str, Any]) -> Rows:
    return {
        (row[0], tuple(row[1])): (row[2], row[3], row[4])
        for row in conn.execute(sql, params).fetchall()
    }


def _count(conn: psycopg.Connection[Any], sql: LiteralString) -> int:
    [(count,)] = conn.execute(sql).fetchall()
    return int(count)


def _window(
    conn: psycopg.Connection[Any],
    metric: str,
    since: datetime | None = None,
    until: datetime | None = None,
) -> Rows:
    return _rows(
        conn,
        "SELECT hour, key, items, total, last_seen FROM metric_window(%(m)s, %(s)s, %(u)s)",
        {"m": metric, "s": since, "u": until},
    )


def _direct(conn: psycopg.Connection[Any], metric: str) -> Rows:
    return _rows(conn, _DIRECT[metric], {"bins": CONFIDENCE_BINS, "abstained": ABSTAINED})


def _assert_matches(db: ConnectionPool, *, last_seen_rises: bool = False) -> None:
    with db.connection() as conn:
        for metric in METRICS:
            rolled, direct = _window(conn, metric), _direct(conn, metric)
            assert rolled.keys() == direct.keys(), metric
            for key, (items, total, seen) in direct.items():
                got_items, got_total, got_seen = rolled[key]
                assert got_items == items, (metric, key)
                assert got_total == pytest.approx(total), (metric, key)
                if last_seen_rises and seen is not None:
                    assert got_seen is not None and got_seen >= seen, (metric, key)
                else:
                    assert got_seen == seen, (metric, key)


def _checked(db: ConnectionPool, *, last_seen_rises: bool = False) -> None:
    _assert_matches(db, last_seen_rises=last_seen_rises)
    fold_metric_deltas(db)
    _assert_matches(db, last_seen_rises=last_seen_rises)


def _tier3_result(
    item: Item, category: str = "alimentos", confidence: float = 0.7
) -> ClassificationResult:
    return dataclasses.replace(
        _result(item, source="tier3", category=category),
        tier_predictions={"tier3": [Prediction(category, confidence)]},
        model_versions={"tier1": "stub-1", "tier3": "stub-3"},
    )


def _escalated(item: Item) -> ClassificationResult:
    return dataclasses.replace(
        _result(item, state=ItemState.AWAITING_TIER3, category=None, source=None),
        tier_predictions={"tier1": [Prediction("alimentos", 0.42)]},
        model_versions={"tier1": "stub-1"},
    )


def _low_confidence(store: PostgresItemStore) -> Item:
    claimed = store.claim_pending(1)[0]
    store.record_result(
        dataclasses.replace(
            _result(claimed, state=ItemState.LOW_CONFIDENCE, category=None, source=None),
            tier_predictions={"tier1": [Prediction("alimentos", 0.31)]},
            model_versions={"tier1": "stub-1"},
        )
    )
    return claimed


def test_items_rollup_follows_every_transition(clean_db: ConnectionPool) -> None:
    store = PostgresItemStore(clean_db)
    items = [_item(invoice_id=f"INV-{n}", value=str(100 * (n + 1))) for n in range(5)]

    store.insert_items(items)
    _checked(clean_db)

    claimed = store.claim_pending(2)
    _assert_matches(clean_db)
    store.record_result(_result(claimed[0]))
    store.record_result(_escalated(claimed[1]))
    _checked(clean_db)

    [awaiting] = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])
    store.record_result(_tier3_result(awaiting))
    _checked(clean_db)

    low = _low_confidence(store)
    assert store.record_review(
        low.invoice_id, low.line_no, category="bebidas", by="analyst", at=_now()
    )
    _checked(clean_db)

    [stuck] = store.claim_pending(1)
    assert store.requeue(stuck, max_retries=3) is ItemState.PENDING
    _checked(clean_db)

    store.mark_exported(
        [(i.invoice_id, i.line_no) for i in items], at=_now() + timedelta(minutes=1)
    )
    _assert_matches(clean_db)
    outcome = store.purge(_now() + timedelta(days=1))
    assert outcome.deleted == 3
    _checked(clean_db, last_seen_rises=True)

    with clean_db.connection() as conn:
        left = _count(conn, "SELECT count(*) FROM invoice_items")
        counted = sum(items for items, _, _ in _window(conn, "items").values())
    assert counted == left == 2


def test_predictions_rollup_bins_and_escalation(clean_db: ConnectionPool) -> None:
    store = PostgresItemStore(clean_db)
    passed_on, decided, abstained = (_item(invoice_id=f"INV-{n}") for n in range(3))
    store.insert_items([passed_on, decided, abstained])

    first, second, third = store.claim_pending(3)
    store.record_result(_escalated(first))
    store.record_result(
        dataclasses.replace(
            _result(second), tier_predictions={"tier1": [Prediction("alimentos", 0.999)]}
        )
    )
    store.record_result(
        dataclasses.replace(
            _result(third, state=ItemState.LOW_CONFIDENCE, category=None, source=None),
            tier_predictions={"tier1": [Prediction(ABSTAINED, 0.8)]},
        )
    )
    [awaiting] = store.claim_pending(1, states=[ItemState.AWAITING_TIER3])
    store.record_result(_tier3_result(awaiting, confidence=1.0))

    _checked(clean_db)
    with clean_db.connection() as conn:
        found = {key[1]: items for key, (items, _, _) in _window(conn, "predictions").items()}
    assert found == {
        ("tier1", "4", "true"): 1,
        ("tier1", "9", "false"): 1,
        ("tier1", None, "true"): 1,
        ("tier3", "9", "false"): 1,
    }


def test_versions_last_seen_only_rises(clean_db: ConnectionPool) -> None:
    store = PostgresItemStore(clean_db)
    early, late = _item(invoice_id="INV-early"), _item(invoice_id="INV-late")
    store.insert_items([early, late])
    for claimed in store.claim_pending(2):
        store.record_result(_result(claimed))
    hour = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(hours=3)
    with clean_db.connection() as conn:
        conn.execute(
            "UPDATE invoice_items SET finalized_at = %s WHERE invoice_id = %s",
            (hour + timedelta(minutes=10), early.invoice_id),
        )
        conn.execute(
            "UPDATE invoice_items SET finalized_at = %s WHERE invoice_id = %s",
            (hour + timedelta(minutes=50), late.invoice_id),
        )
        conn.commit()
    _checked(clean_db)

    with clean_db.connection() as conn:
        conn.execute("DELETE FROM invoice_items WHERE invoice_id = %s", (late.invoice_id,))
        conn.commit()
        _assert_matches(clean_db, last_seen_rises=True)
        fold_metric_deltas(clean_db)
        [(items, _, last_seen)] = [
            value
            for (_, key), value in _window(conn, "versions").items()
            if key == ("tier1", "stub-1")
        ]
    assert items == 1
    assert last_seen == hour + timedelta(minutes=50)


def test_fold_moves_deltas_without_changing_any_figure(clean_db: ConnectionPool) -> None:
    store = PostgresItemStore(clean_db)
    items = [_item(invoice_id=f"INV-{n}") for n in range(6)]
    store.insert_items(items)
    claimed = store.claim_pending(3)
    store.record_result(_result(claimed[0]))
    store.record_result(_escalated(claimed[1]))
    fold_metric_deltas(clean_db)
    store.record_result(_result(claimed[2]))
    for more in store.claim_pending(2):
        store.record_result(_escalated(more))
    store.mark_exported([(items[0].invoice_id, items[0].line_no)], at=_now())

    with clean_db.connection() as conn:
        windows = [(None, None), (_now() - timedelta(minutes=30), None), (None, _now())]
        before = {(m, w): _window(conn, m, *w) for m in METRICS for w in windows}
        pending = _count(conn, "SELECT count(*) FROM metric_deltas")
    assert pending > 0

    assert fold_metric_deltas(clean_db) == pending

    with clean_db.connection() as conn:
        after = {(m, w): _window(conn, m, *w) for m in METRICS for w in windows}
        left = _count(conn, "SELECT count(*) FROM metric_deltas")
    assert after == before
    assert left == 0
    assert fold_metric_deltas(clean_db) == 0


def test_a_purge_back_to_nothing_leaves_no_rollup_rows(clean_db: ConnectionPool) -> None:
    store = PostgresItemStore(clean_db)
    items = [_item(invoice_id=f"INV-{n}") for n in range(3)]
    store.insert_items(items)
    for claimed in store.claim_pending(3):
        store.record_result(_result(claimed))
    store.mark_exported([(i.invoice_id, i.line_no) for i in items], at=_now())
    fold_metric_deltas(clean_db)

    store.purge(_now() + timedelta(days=1))
    fold_metric_deltas(clean_db)

    with clean_db.connection() as conn:
        rows = conn.execute("SELECT metric, key, items FROM metric_rollup").fetchall()
    assert rows == []


def test_a_truncate_takes_back_its_table_s_metrics(clean_db: ConnectionPool) -> None:
    store = PostgresItemStore(clean_db)
    store.insert_items([_item(invoice_id=f"INV-{n}") for n in range(4)])
    for claimed in store.claim_pending(2):
        store.record_result(_result(claimed))
    fold_metric_deltas(clean_db)
    [more] = store.claim_pending(1)
    store.record_result(_escalated(more))

    with clean_db.connection() as conn:
        conn.execute("TRUNCATE predictions_log")
        conn.commit()
        left = {row[0] for row in conn.execute("SELECT metric FROM metric_rollup").fetchall()}
        left |= {row[0] for row in conn.execute("SELECT metric FROM metric_deltas").fetchall()}
    assert left == {"items", "finalized", "versions"}
    _checked(clean_db)
    [last] = store.claim_pending(1)
    store.record_result(_escalated(last))

    with clean_db.connection() as conn:
        conn.execute("TRUNCATE invoice_items CASCADE")
        conn.commit()
        rows = _count(conn, "SELECT count(*) FROM metric_rollup")
        rows += _count(conn, "SELECT count(*) FROM metric_deltas")
    assert rows == 0
    _checked(clean_db)


def test_buckets_and_windows_are_utc_whatever_the_session_time_zone(
    clean_db: ConnectionPool, postgres_dsn: str
) -> None:
    today = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    hour = today - timedelta(days=1) + timedelta(hours=9)
    old_day = today - timedelta(days=40)
    kolkata = pool(make_conninfo(postgres_dsn, options="-c TimeZone=Asia/Kolkata"), max_size=1)
    try:
        with kolkata.connection() as conn:
            _stamped(conn, hour + timedelta(minutes=45), 0)
            _stamped(conn, old_day + timedelta(hours=20), 1)
            conn.execute(
                """
                INSERT INTO predictions_log (item_id, tier, predictions, produced_at)
                SELECT id, 'tier1', '[{"category": "alimentos", "confidence": 0.9}]', arrived_at
                  FROM invoice_items
                """
            )
            conn.execute(
                "INSERT INTO metric_rollup (metric, hour, key, items) "
                "VALUES ('items', %s, ARRAY['DONE', 'tier1', 'aged'], 1)",
                (old_day + timedelta(hours=20),),
            )
            conn.commit()

        for folded in (False, True):
            if folded:
                fold_metric_deltas(kolkata)
            with kolkata.connection() as local, clean_db.connection() as utc:
                for metric in ("items", "finalized", "predictions"):
                    seen = _window(local, metric)
                    assert {h for h, _ in seen} == {hour, old_day}, (metric, folded)
                    assert seen == _window(utc, metric), (metric, folded)
                    since = _window(local, metric, hour + timedelta(minutes=50))
                    assert {h for h, _ in since} == {hour}, (metric, folded)
                    old = _window(local, metric, old_day + timedelta(hours=23), today)
                    assert {h for h, _ in old} == {hour, old_day}, (metric, folded)
                stored = {
                    row[0]
                    for row in utc.execute(
                        "SELECT hour FROM metric_rollup UNION SELECT hour FROM metric_deltas"
                    ).fetchall()
                }
                assert stored and all(h.minute == 0 for h in stored), (stored, folded)
                if folded:
                    aged = {h for h in stored if h < today - timedelta(days=30)}
                    assert aged == {old_day}, aged
    finally:
        kolkata.close()


def _stamped(conn: psycopg.Connection[Any], at: datetime, n: int) -> None:
    conn.execute(
        """
        INSERT INTO invoice_items (
            invoice_id, line_no, description, normalized_description, is_numeric_only,
            state, arrived_at, final_category, final_source, finalized_at, tier1_model_version
        ) VALUES (%s, 1, 'aceite', 'aceite', false, 'DONE', %s, 'alimentos', 'tier1', %s, 'stub-1')
        """,
        (f"OLD-{n}", at, at + timedelta(minutes=1)),
    )


def test_the_database_s_hourly_horizon_is_the_python_one(clean_db: ConnectionPool) -> None:
    with clean_db.connection() as conn:
        [(horizon,)] = conn.execute("SELECT metric_hourly_horizon()").fetchall()

    assert horizon == HOURLY_HORIZON


def test_compaction_turns_old_hours_into_days_and_keeps_day_aligned_totals(
    clean_db: ConnectionPool,
) -> None:
    today = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    old_day = today - timedelta(days=40)
    recent = today - timedelta(days=2)
    with clean_db.connection() as conn:
        for n, at in enumerate(
            [
                old_day + timedelta(hours=3, minutes=5),
                old_day + timedelta(hours=17, minutes=40),
                old_day + timedelta(days=1, hours=2),
                recent + timedelta(hours=5),
            ]
        ):
            _stamped(conn, at, n)
        conn.execute(
            """
            INSERT INTO metric_rollup (metric, hour, key, items, total, last_seen)
            VALUES ('items', %(h)s, ARRAY['DONE', 'tier1', NULL], 2, 0, NULL),
                   ('items', %(h)s + interval '6 hours', ARRAY['DONE', 'tier1', NULL], 3, 0, NULL),
                   ('versions', %(h)s + interval '1 hour', ARRAY['tier1', 'stub-0'], 1, 0, %(seen)s)
            """,
            {"h": old_day + timedelta(hours=1), "seen": old_day + timedelta(hours=2)},
        )
        conn.commit()

        aligned = [(old_day, old_day + timedelta(days=1)), (old_day, today), (None, None)]

        def totals() -> dict[tuple[str, tuple[datetime | None, datetime | None]], int]:
            return {
                (m, w): sum(v[0] for v in _window(conn, m, *w).values())
                for m in METRICS
                for w in aligned
            }

        before = totals()
        fold_metric_deltas(clean_db)
        assert totals() == before

        hours = [
            row[0]
            for row in conn.execute(
                "SELECT hour FROM metric_rollup WHERE hour < %s", (today - timedelta(days=30),)
            ).fetchall()
        ]
        assert hours
        assert all(h == h.replace(hour=0, minute=0) for h in hours)
        old = _window(conn, "items", old_day, old_day + timedelta(days=1))
        assert {h for h, _ in old} == {old_day}
        assert sum(v[0] for v in old.values()) == 7
        [(_, versions_seen)] = [
            (v[0], v[2])
            for (h, key), v in _window(conn, "versions").items()
            if key == ("tier1", "stub-0")
        ]
        assert versions_seen == old_day + timedelta(hours=2)
        recent_hours = {h for h, _ in _window(conn, "items", recent, today)}
        assert recent_hours == {recent + timedelta(hours=5)}

        snapshot = conn.execute(
            "SELECT metric, hour, key, items, total, last_seen FROM metric_rollup ORDER BY 1, 2, 3"
        ).fetchall()
        fold_metric_deltas(clean_db)
        again = conn.execute(
            "SELECT metric, hour, key, items, total, last_seen FROM metric_rollup ORDER BY 1, 2, 3"
        ).fetchall()
    assert again == snapshot


def test_a_decrement_for_an_hour_that_aged_past_the_horizon_leaves_no_empty_row(
    clean_db: ConnectionPool,
) -> None:
    today = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    aged = today - timedelta(days=31) + timedelta(hours=5)
    with clean_db.connection() as conn:
        conn.execute(
            "INSERT INTO metric_rollup (metric, hour, key, items) "
            "VALUES ('items', %s, ARRAY['FAILED', NULL, 'low'], 1)",
            (aged,),
        )
        conn.execute(
            "INSERT INTO metric_deltas (metric, hour, key, items) "
            "VALUES ('items', %s, ARRAY['FAILED', NULL, 'low'], -1)",
            (aged,),
        )
        conn.commit()

    fold_metric_deltas(clean_db)

    with clean_db.connection() as conn:
        rows = conn.execute("SELECT metric, hour, key, items FROM metric_rollup").fetchall()
    assert rows == []


def test_a_window_starts_on_the_hour_and_past_the_horizon_on_the_day(
    clean_db: ConnectionPool,
) -> None:
    today = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    hour = today - timedelta(days=1) + timedelta(hours=9)
    old_day = today - timedelta(days=45)
    with clean_db.connection() as conn:
        _stamped(conn, hour + timedelta(minutes=10), 0)
        _stamped(conn, old_day + timedelta(hours=2), 1)
        conn.commit()
        for fold in (False, True):
            if fold:
                fold_metric_deltas(clean_db)
            mid_hour = _window(conn, "items", hour + timedelta(minutes=30))
            assert sum(v[0] for v in mid_hour.values()) == 1
            assert {h for h, _ in mid_hour} == {hour}
            after_hour = _window(conn, "items", hour + timedelta(hours=1))
            assert after_hour == {}
            until_mid_hour = _window(conn, "items", hour - timedelta(hours=1), hour)
            assert until_mid_hour == {}
            mid_day = _window(conn, "items", old_day + timedelta(hours=20), today)
            assert sum(v[0] for v in mid_day.values()) == 2
            assert {h for h, _ in mid_day} == {old_day, hour}


KEY_COLUMNS: dict[str, LiteralString] = {
    "arrived_at": "now() - interval '3 hours'",
    "state": "'FAILED'",
    "final_source": "'tier2'",
    "threshold_band_id": "'high'",
    "finalized_at": "now() - interval '5 hours'",
    "final_category": "'bebidas'",
    "reviewed_category": "'bebidas'",
    "tier1_model_version": "'stub-1b'",
    "tier2_model_version": "'stub-2b'",
    "tier3_model_version": "'stub-3b'",
    "intake_rules_version": "'rules-2'",
}


def test_every_column_a_key_reads_is_in_the_update_trigger_s_when(
    clean_db: ConnectionPool,
) -> None:
    with clean_db.connection() as conn:
        [(source,)] = conn.execute(
            "SELECT prosrc FROM pg_proc WHERE proname = 'metric_item_keys'"
        ).fetchall()
        [(trigger,)] = conn.execute(
            "SELECT pg_get_triggerdef(oid) FROM pg_trigger "
            "WHERE tgname = 'invoice_items_metrics_update'"
        ).fetchall()
    read = set(re.findall(r"\bi\.(\w+)", source))
    compared = set(re.findall(r"\bold\.(\w+)", trigger, flags=re.IGNORECASE))

    assert read == set(KEY_COLUMNS)
    assert compared == read


@pytest.mark.parametrize("column", sorted(KEY_COLUMNS))
def test_an_update_of_one_key_column_alone_moves_the_rollup(
    clean_db: ConnectionPool, column: str
) -> None:
    store = PostgresItemStore(clean_db)
    store.insert_items([_item()])
    [claimed] = store.claim_pending(1)
    store.record_result(_result(claimed))
    fold_metric_deltas(clean_db)

    with clean_db.connection() as conn:
        conn.execute(
            sql.SQL("UPDATE invoice_items SET {} = {}").format(
                sql.Identifier(column), sql.SQL(KEY_COLUMNS[column])
            )
        )
        conn.commit()

    _checked(clean_db)


def test_an_update_writes_only_the_keys_it_moved(clean_db: ConnectionPool) -> None:
    store = PostgresItemStore(clean_db)
    item = _item()
    store.insert_items([item])
    [claimed] = store.claim_pending(1)
    store.record_result(_result(claimed))
    fold_metric_deltas(clean_db)

    with clean_db.connection() as conn:
        conn.execute("SET LOCAL track_functions = 'pl'")
        conn.execute("UPDATE invoice_items SET exported_at = now()")
        calls = _count(
            conn,
            "SELECT COALESCE(pg_stat_get_xact_function_calls('metric_item_row_deltas'::regproc), 0)",
        )
        conn.commit()
        after_export = _count(conn, "SELECT count(*) FROM metric_deltas")
        conn.execute("UPDATE invoice_items SET state = 'FAILED'")
        conn.commit()
        moved = sorted(
            (row[0], row[1])
            for row in conn.execute("SELECT metric, items FROM metric_deltas").fetchall()
        )

    assert calls == 0
    assert after_export == 0
    assert moved == [("items", -1), ("items", 1)]


def _row_trigger_calls(conn: psycopg.Connection[Any], statement: LiteralString) -> int:
    conn.execute("SET LOCAL track_functions = 'pl'")
    conn.execute(statement)
    calls = _count(
        conn,
        "SELECT COALESCE(pg_stat_get_xact_function_calls('metric_item_row_deltas'::regproc), 0)",
    )
    conn.commit()
    return calls


def _counted_states(conn: psycopg.Connection[Any]) -> dict[str | None, int]:
    found: dict[str | None, int] = {}
    for (_, key), (items, _, _) in _window(conn, "items").items():
        found[key[0]] = found.get(key[0], 0) + items
    return found


def test_a_claim_and_a_requeue_never_call_the_row_trigger(clean_db: ConnectionPool) -> None:
    store = PostgresItemStore(clean_db)
    store.insert_items([_item(invoice_id=f"INV-{n}") for n in range(20)])

    with clean_db.connection() as conn:
        claimed = _row_trigger_calls(
            conn,
            "UPDATE invoice_items SET state = 'PROCESSING', processing_started_at = now()",
        )
        requeued = _row_trigger_calls(
            conn,
            "UPDATE invoice_items SET state = 'PENDING', processing_started_at = NULL, "
            "retry_count = retry_count + 1",
        )

    assert (claimed, requeued) == (0, 0)


def test_a_claimed_item_is_still_counted_in_its_queue(clean_db: ConnectionPool) -> None:
    store = PostgresItemStore(clean_db)
    store.insert_items([_item(invoice_id=f"INV-{n}") for n in range(5)])

    assert len(store.claim_pending(3)) == 3

    with clean_db.connection() as conn:
        assert _counted_states(conn) == {"PENDING": 5}
    _checked(clean_db)


def test_a_result_moves_the_count_from_the_queue_to_its_state(clean_db: ConnectionPool) -> None:
    store = PostgresItemStore(clean_db)
    store.insert_items([_item(invoice_id=f"INV-{n}") for n in range(5)])
    claimed = store.claim_pending(3)

    for item in claimed:
        store.record_result(_result(item))

    with clean_db.connection() as conn:
        assert _counted_states(conn) == {"PENDING": 2, "DONE": 3}
    _checked(clean_db)


def test_a_batch_of_results_leaves_every_rollup_equal_to_a_direct_count(
    clean_db: ConnectionPool,
) -> None:
    store = PostgresItemStore(clean_db)
    store.insert_items([_item(invoice_id=f"INV-{n}", value=str(100 * (n + 1))) for n in range(6)])
    claimed = store.claim_pending(5)
    unseen = _item(invoice_id="INV-unseen")

    store.record_results(
        [
            _result(claimed[0]),
            _escalated(claimed[1]),
            _escalated(claimed[2]),
            dataclasses.replace(
                _result(claimed[3], state=ItemState.LOW_CONFIDENCE, category=None, source=None),
                tier_predictions={"tier1": [Prediction(ABSTAINED, 0.8)]},
            ),
            _result(claimed[4], source="tier2", category="bebidas", tier2="bebidas"),
            _result(unseen, category="carnes"),
        ]
    )
    _checked(clean_db)

    awaiting = store.claim_pending(2, states=[ItemState.AWAITING_TIER3])
    store.record_results([_tier3_result(item) for item in awaiting])
    _checked(clean_db)

    with clean_db.connection() as conn:
        assert _counted_states(conn) == {"PENDING": 1, "DONE": 5, "LOW_CONFIDENCE": 1}


def test_a_batch_of_items_is_inserted_by_one_statement(clean_db: ConnectionPool) -> None:
    store = PostgresItemStore(clean_db)

    assert store.insert_items([_item(invoice_id=f"INV-{n}") for n in range(50)]) == 50

    with clean_db.connection() as conn:
        deltas = [
            row[0]
            for row in conn.execute(
                "SELECT items FROM metric_deltas WHERE metric = 'items'"
            ).fetchall()
        ]
    assert deltas == [50]


def test_results_are_written_before_their_predictions(clean_db: ConnectionPool) -> None:
    store = PostgresItemStore(clean_db)
    item = _item()
    store.insert_items([item])
    [claimed] = store.claim_pending(1)

    store.record_result(_result(claimed))

    with clean_db.connection() as conn:
        rows = conn.execute("SELECT tier, escalated FROM predictions_log").fetchall()
    assert rows == [("tier1", False)]


def _negative_counts(metrics: PostgresMetricsStore) -> list[object]:
    return [row for row in metrics.states() if row.items < 0] + [
        row for row in metrics.band_outcomes() if row.items < 0
    ]


def _write_claim_and_export(store: PostgresItemStore, prefix: str) -> None:
    for n in range(0, 60, 3):
        store.insert_items([_item(invoice_id=f"{prefix}-{n + k}") for k in range(3)])
        claimed = store.claim_pending(3)
        for m, item in enumerate(claimed):
            store.record_result(_escalated(item) if m == 0 else _result(item))
        store.mark_exported([(item.invoice_id, item.line_no) for item in claimed[1:]], at=_now())


def _fold_until(db: ConnectionPool, writers: list[Future[None]]) -> None:
    while True:
        fold_metric_deltas(db)
        if all(writer.done() for writer in writers):
            return


def _negatives_until(metrics: PostgresMetricsStore, writers: list[Future[None]]) -> list[object]:
    seen: list[object] = []
    while True:
        seen += _negative_counts(metrics)
        if all(writer.done() for writer in writers):
            return seen


def test_two_connections_write_export_and_fold_while_reads_stay_whole(
    clean_db: ConnectionPool,
) -> None:
    store = PostgresItemStore(clean_db)
    metrics = PostgresMetricsStore(clean_db)

    with ThreadPoolExecutor(max_workers=6) as threads:
        writers = [threads.submit(_write_claim_and_export, store, p) for p in ("A", "B")]
        folders = [threads.submit(_fold_until, clean_db, writers) for _ in range(2)]
        readers = [threads.submit(_negatives_until, metrics, writers) for _ in range(2)]
        for future in writers + folders:
            future.result()
        negative = [row for reader in readers for row in reader.result()]

    assert negative == []
    _checked(clean_db)
    with clean_db.connection() as conn:
        counted = sum(v[0] for v in _window(conn, "items").values())
        exported = _count(conn, "SELECT count(*) FROM invoice_items WHERE exported_at IS NOT NULL")
    assert counted == 120
    assert exported == 80


def test_a_claim_between_the_rollup_and_the_live_count_never_reads_negative(
    clean_db: ConnectionPool,
) -> None:
    store = PostgresItemStore(clean_db)
    claims: list[int] = []

    class ClaimingBetweenReads(PostgresMetricsStore):
        def _query(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            rows = super()._query(sql, params)
            if not claims:
                store.insert_items([_item(invoice_id=f"RACE-{n}") for n in range(3)])
                claims.append(len(store.claim_pending(3)))
            return rows

    metrics = ClaimingBetweenReads(clean_db)

    assert metrics.states() == []
    assert claims == [3]
    assert [(row.state, row.items) for row in metrics.states()] == [("PROCESSING", 3)]


@contextmanager
def _predating(postgres_dsn: str, tmp_path: Path) -> Iterator[tuple[str, ConnectionPool]]:
    earlier = tmp_path / "earlier"
    earlier.mkdir()
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        if path.name < "012":
            shutil.copy(path, earlier / path.name)

    with _fresh_database(postgres_dsn) as dsn:
        with psycopg.connect(dsn) as conn:
            apply_migrations(conn, directory=earlier)
        db = pool(dsn, max_size=2)
        try:
            with db.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO invoice_items (
                        invoice_id, line_no, description, normalized_description,
                        is_numeric_only, state, final_source, final_category,
                        tier1_model_version, finalized_at, arrived_at, threshold_band_id,
                        exported_at
                    )
                    SELECT 'INV-' || g, 1, 'aceite', 'aceite', false,
                           CASE WHEN g % 2 = 0 THEN 'DONE' ELSE 'AWAITING_TIER3' END::item_state,
                           CASE WHEN g % 2 = 0 THEN 'tier1' END,
                           CASE WHEN g % 2 = 0 THEN 'alimentos' END,
                           'stub-1', now() - g * interval '1 day',
                           now() - g * interval '1 day', 'low', now()
                      FROM generate_series(1, 40) AS g
                    """
                )
                conn.execute(
                    """
                    INSERT INTO predictions_log (item_id, tier, predictions, produced_at)
                    SELECT id, 'tier1',
                           jsonb_build_array(jsonb_build_object(
                               'category', 'alimentos', 'confidence', 0.05 * line_no + 0.3)),
                           finalized_at
                      FROM invoice_items
                    """
                )
                conn.commit()
            with psycopg.connect(dsn) as conn:
                assert apply_migrations(conn)[0] == "012_metric_rollups.sql"
            yield dsn, db
        finally:
            db.close()


def _stored_escalated(db: ConnectionPool) -> dict[str, list[bool | None]]:
    with db.connection() as conn:
        rows = conn.execute(
            """
            SELECT i.state::text, array_agg(DISTINCT p.escalated)
              FROM predictions_log p JOIN invoice_items i ON i.id = p.item_id
             GROUP BY 1
            """
        ).fetchall()
    return {state: list(values) for state, values in rows}


def test_the_backfill_counts_the_rows_that_predate_it(postgres_dsn: str, tmp_path: Path) -> None:
    with _predating(postgres_dsn, tmp_path) as (_, db):
        with db.connection() as conn:
            pending = _count(conn, "SELECT count(*) FROM metric_deltas")

        assert _stored_escalated(db) == {"DONE": [None], "AWAITING_TIER3": [None]}
        assert pending == 0
        _assert_matches_by_day(db)


def test_backfill_escalated_stores_the_formula_and_moves_no_metric(
    postgres_dsn: str, tmp_path: Path
) -> None:
    with _predating(postgres_dsn, tmp_path) as (_, db):
        first = [chunk.stored for chunk in backfill_escalated(db, unset_escalated(db), chunk=7)]
        again = [chunk.stored for chunk in backfill_escalated(db, unset_escalated(db), chunk=7)]
        with db.connection() as conn:
            pending = _count(conn, "SELECT count(*) FROM metric_deltas")

        assert sum(first) == 40
        assert len(first) == 6
        assert again == []
        assert _stored_escalated(db) == {"DONE": [False], "AWAITING_TIER3": [True]}
        assert pending == 0
        _assert_matches_by_day(db)


def test_purging_an_item_whose_escalated_is_not_yet_stored_takes_back_what_was_counted(
    postgres_dsn: str, tmp_path: Path
) -> None:
    with _predating(postgres_dsn, tmp_path) as (_, db):
        store = PostgresItemStore(db)
        later = datetime.now(UTC) + timedelta(days=1)

        purged = store.purge(later, states=[ItemState.DONE])
        with db.connection() as conn:
            unkeyed = _count(
                conn,
                "SELECT count(*) FROM metric_deltas"
                " WHERE metric = 'predictions' AND key[3] IS NULL",
            )

        assert purged.deleted == 20
        assert unkeyed == 0
        _assert_matches_by_day(db)
        fold_metric_deltas(db)
        _assert_matches_by_day(db)


def test_a_plain_delete_of_items_stores_their_escalated_before_the_cascade(
    postgres_dsn: str, tmp_path: Path
) -> None:
    with _predating(postgres_dsn, tmp_path) as (_, db), db.connection() as conn:
        conn.execute("DELETE FROM invoice_items")
        conn.commit()
        assert _window(conn, "predictions") == {}
        assert _count(conn, "SELECT count(*) FROM predictions_log") == 0


def test_a_final_source_that_moves_before_the_backfill_keeps_what_was_counted(
    postgres_dsn: str, tmp_path: Path
) -> None:
    with _predating(postgres_dsn, tmp_path) as (_, db):
        with db.connection() as conn:
            conn.execute("UPDATE invoice_items SET final_source = 'tier2' WHERE state = 'DONE'")
            conn.commit()
        list(backfill_escalated(db, unset_escalated(db), chunk=1000))

        assert _stored_escalated(db) == {"DONE": [False], "AWAITING_TIER3": [True]}
        with db.connection() as conn:
            conn.execute("DELETE FROM invoice_items")
            conn.commit()
            assert _window(conn, "predictions") == {}
        fold_metric_deltas(db)
        with db.connection() as conn:
            assert (
                _count(conn, "SELECT count(*) FROM metric_rollup WHERE metric = 'predictions'") == 0
            )


def _assert_matches_by_day(db: ConnectionPool) -> None:
    with db.connection() as conn:
        for metric in METRICS:
            rolled: dict[tuple[str | None, ...], list[float]] = {}
            for (_, key), (items, total, _) in _window(conn, metric).items():
                got = rolled.setdefault(key, [0.0, 0.0])
                got[0] += items
                got[1] += total
            direct: dict[tuple[str | None, ...], list[float]] = {}
            for (_, key), (items, total, _) in _direct(conn, metric).items():
                got = direct.setdefault(key, [0.0, 0.0])
                got[0] += items
                got[1] += total
            assert rolled.keys() == direct.keys(), metric
            for key, (counted, summed) in direct.items():
                assert rolled[key][0] == counted, (metric, key)
                assert rolled[key][1] == pytest.approx(summed), (metric, key)


def test_the_readonly_role_can_read_the_rollup(clean_db: ConnectionPool) -> None:
    with clean_db.connection() as conn:
        try:
            conn.execute("SET ROLE einvoice_readonly")
            conn.execute("SELECT * FROM metric_window('items', NULL, NULL)").fetchall()
            conn.execute("SELECT count(*) FROM metric_rollup").fetchone()
            conn.execute("SELECT count(*) FROM metric_deltas").fetchone()
        finally:
            conn.rollback()
            conn.execute("RESET ROLE")
            conn.commit()
