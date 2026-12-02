import re
import subprocess
import sys
import threading
from dataclasses import replace
from datetime import UTC, timedelta
from itertools import pairwise

import psycopg
import pytest

from einvoice import ports
from einvoice.adapters.postgres.cache import PostgresCache
from einvoice.adapters.postgres.commands import PostgresCommandLog
from einvoice.adapters.postgres.connection import pool as make_pool
from einvoice.adapters.postgres.items import (
    _HAS_UNEXPORTED_SQL,
    _UNEXPORTED_AFTER_SQL,
    _UNEXPORTED_SQL,
    PostgresItemStore,
)
from einvoice.adapters.postgres.locks import PostgresLockService
from einvoice.adapters.postgres.metrics import PostgresMetricsStore
from einvoice.adapters.postgres.output import PostgresOutputSink
from einvoice.adapters.postgres.reference import PostgresAuditLog, PostgresReferenceStore
from einvoice.adapters.postgres.retention import PostgresRetentionLog
from einvoice.adapters.postgres.spend import PostgresSpendStore
from einvoice.conformance import (
    AuditLogContract,
    CacheContract,
    CommandLogContract,
    ItemStoreContract,
    LockServiceContract,
    MetricsStoreContract,
    OutputSinkContract,
    ReferenceStoreContract,
    RetentionLogContract,
    SpendStoreContract,
)
from einvoice.conformance.contracts import _item, _items, _later, _now, _result
from einvoice.types import ClassificationResult, Item, ItemState, Review

pytestmark = pytest.mark.postgres


class TestPostgresItemStore(ItemStoreContract):
    @pytest.fixture(autouse=True)
    def _store(self, clean_db):
        self._pool = clean_db

    def make_store(self):
        return PostgresItemStore(self._pool)

    def backdate_claim(self, store, item, by):
        with self._pool.connection() as conn:
            conn.execute(
                "UPDATE invoice_items SET processing_started_at = processing_started_at - %s "
                "WHERE invoice_id = %s AND line_no = %s",
                (by, item.invoice_id, item.line_no),
            )


def test_the_store_satisfies_its_port(clean_db):
    assert isinstance(PostgresItemStore(clean_db), ports.ItemStore)


def _normalized_description(pool, invoice_id: str) -> str:
    with pool.connection() as conn:
        return conn.execute(
            "SELECT normalized_description FROM invoice_items WHERE invoice_id = %s",
            (invoice_id,),
        ).fetchone()[0]


def test_the_configured_normalization_reaches_the_stored_description(clean_db):
    from einvoice.normalize import AGGRESSIVE, CONSERVATIVE, normalize

    description = "Café  CON  Leche 500ML"
    assert normalize(description, AGGRESSIVE) != normalize(description, CONSERVATIVE)

    store = PostgresItemStore(clean_db, normalization=AGGRESSIVE)
    store.insert_items([Item(invoice_id="INV-N", line_no=1, description=description)])

    assert _normalized_description(clean_db, "INV-N") == normalize(description, AGGRESSIVE)


def test_a_result_recorded_for_an_unknown_item_uses_the_same_normalization(clean_db):
    from einvoice.normalize import AGGRESSIVE, normalize

    description = "Café  CON  Leche 500ML"
    store = PostgresItemStore(clean_db, normalization=AGGRESSIVE)
    item = Item(invoice_id="INV-R", line_no=1, description=description)
    store.record_result(
        ClassificationResult(
            item=item,
            state=ItemState.DONE,
            final_category="alimentos",
            final_confidence=0.9,
            final_source="tier1",
        )
    )

    assert _normalized_description(clean_db, "INV-R") == normalize(description, AGGRESSIVE)


def _plan_index_nodes(plan: object) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    stack: list[object] = [plan]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if node.get("Relation Name") == "invoice_items" and "Index Name" in node:
                found.append(node)
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return found


def test_export_read_uses_the_owed_indexes(clean_db):
    total, unexported, re_exported, settled_reviews, escalated = 4000, 40, 10, 400, 400
    with clean_db.connection() as conn:
        conn.execute(
            """
            INSERT INTO invoice_items (
                invoice_id, line_no, description, normalized_description,
                is_numeric_only, state, finalized_at, exported_at, reviewed_at
            )
            SELECT
                'BULK-' || g, 1, 'bulk item', 'bulk item', false,
                CASE WHEN g > %(total)s - %(escalated)s
                    THEN 'AWAITING_TIER3'::item_state ELSE 'DONE'::item_state END,
                now() - interval '1 hour' + g * interval '1 millisecond',
                CASE
                    WHEN g <= %(unexported)s OR g > %(total)s - %(escalated)s THEN NULL
                    WHEN g <= %(unexported)s + %(re_exported)s
                        THEN now() - interval '30 minutes'
                    ELSE now()
                END,
                CASE
                    WHEN g > %(unexported)s
                         AND g <= %(unexported)s + %(re_exported)s + %(settled_reviews)s
                        THEN now() - interval '10 minutes'
                END
            FROM generate_series(1, %(total)s) AS g
            """,
            {
                "total": total,
                "unexported": unexported,
                "re_exported": re_exported,
                "settled_reviews": settled_reviews,
                "escalated": escalated,
            },
        )
        conn.execute("ANALYZE invoice_items")
        conn.commit()

    store = PostgresItemStore(clean_db)
    first = store.unexported(20)
    assert len(first.results) == 20
    assert first.cursor is not None

    statements = {
        "unexported": (_UNEXPORTED_SQL, {"limit": 100}),
        "unexported after": (
            _UNEXPORTED_AFTER_SQL,
            {"limit": 100, "after_at": first.cursor[0], "after_id": first.cursor[1]},
        ),
        "has_unexported": (_HAS_UNEXPORTED_SQL, None),
    }
    nodes = {}
    with clean_db.connection() as conn:
        conn.execute("SET enable_seqscan = off")
        try:
            for name, (sql, params) in statements.items():
                [[plan]] = conn.execute(f"EXPLAIN (FORMAT JSON) {sql}", params).fetchall()
                nodes[name] = _plan_index_nodes(plan)
        finally:
            conn.rollback()
            conn.execute("RESET enable_seqscan")

    used = {name: {node["Index Name"] for node in found} for name, found in nodes.items()}
    owed = {"idx_items_owed_new", "idx_items_owed_review"}
    assert used == dict.fromkeys(statements, owed)

    [keyset] = [n for n in nodes["unexported after"] if n["Index Name"] == "idx_items_owed_new"]
    assert "ROW(finalized_at, id) >" in keyset.get("Index Cond", "")
    assert "ROW(finalized_at, id)" not in keyset.get("Filter", "")


def test_a_cursor_walks_rows_sharing_one_finalized_at_exactly_once(clean_db):
    tied = 7
    with clean_db.connection() as conn:
        conn.execute(
            """
            INSERT INTO invoice_items (
                invoice_id, line_no, description, normalized_description,
                is_numeric_only, state, finalized_at
            )
            SELECT 'TIE-' || g, 1, 'tied item', 'tied item', false,
                   'DONE'::item_state, timestamptz '2026-12-01 12:00:00+00'
            FROM generate_series(1, %(tied)s) AS g
            """,
            {"tied": tied},
        )
        conn.commit()

    store = PostgresItemStore(clean_db)
    seen = []
    after = None
    for _ in range(tied):
        batch = store.unexported(3, after=after)
        if not batch.results:
            break
        seen.extend(r.item.invoice_id for r in batch.results)
        after = batch.cursor
    assert sorted(seen) == sorted(f"TIE-{g}" for g in range(1, tied + 1))


class TestPostgresReferenceStore(ReferenceStoreContract):
    @pytest.fixture(autouse=True)
    def _store(self, clean_db):
        self._pool = clean_db

    def make_store(self):
        return PostgresReferenceStore(self._pool)


def test_the_reference_store_satisfies_its_port(clean_db):
    assert isinstance(PostgresReferenceStore(clean_db), ports.ReferenceStore)


class TestPostgresAuditLog(AuditLogContract):
    @pytest.fixture(autouse=True)
    def _log(self, clean_db):
        self._pool = clean_db

    def make_log(self):
        return PostgresAuditLog(self._pool)


def test_the_audit_log_satisfies_its_port(clean_db):
    assert isinstance(PostgresAuditLog(clean_db), ports.AuditLog)


class TestPostgresCommandLog(CommandLogContract):
    @pytest.fixture(autouse=True)
    def _log(self, clean_db):
        self._pool = clean_db

    def make_log(self):
        return PostgresCommandLog(self._pool)


def test_the_command_log_satisfies_its_port(clean_db):
    assert isinstance(PostgresCommandLog(clean_db), ports.CommandLog)


class TestPostgresRetentionLog(RetentionLogContract):
    @pytest.fixture(autouse=True)
    def _log(self, clean_db):
        self._pool = clean_db

    def make_log(self):
        return PostgresRetentionLog(self._pool)


def test_the_retention_log_satisfies_its_port(clean_db):
    assert isinstance(PostgresRetentionLog(clean_db), ports.RetentionLog)


class TestPostgresSpendStore(SpendStoreContract):
    @pytest.fixture(autouse=True)
    def _spend(self, clean_db, postgres_dsn):
        self._pool = clean_db
        self._second = make_pool(postgres_dsn)
        yield
        self._second.close()

    def make_store(self, now):
        return PostgresSpendStore(self._pool, now=now)

    def another_handle(self, store, now):
        return PostgresSpendStore(self._second, now=now)


def test_the_spend_store_satisfies_its_port(clean_db):
    assert isinstance(PostgresSpendStore(clean_db), ports.SpendStore)


class TestPostgresCache(CacheContract):
    @pytest.fixture(autouse=True)
    def _cache(self, clean_db):
        self._pool = clean_db

    def make_cache(self):
        return PostgresCache(self._pool)


def test_the_cache_satisfies_its_port(clean_db):
    assert isinstance(PostgresCache(clean_db), ports.Cache)


class TestPostgresLockService(LockServiceContract):
    @pytest.fixture(autouse=True)
    def _locks(self, clean_db):
        self._pool = clean_db

    def make_locks(self):
        return PostgresLockService(self._pool)


def test_lock_keys_are_stable_across_processes():
    from einvoice.adapters.postgres.locks import lock_key

    source = (
        "from einvoice.adapters.postgres.locks import lock_key; print(lock_key('taxonomy-promote'))"
    )
    runs = {
        subprocess.run(
            [sys.executable, "-c", source], capture_output=True, text=True, check=True
        ).stdout.strip()
        for _ in range(2)
    }

    assert runs == {str(lock_key("taxonomy-promote"))}


def test_a_lock_key_fits_in_a_postgres_bigint():
    from einvoice.adapters.postgres.locks import lock_key

    for name in ("taxonomy-promote", "", "a" * 500, "ñ-áccents"):
        assert -(2**63) <= lock_key(name) < 2**63


def test_a_released_lock_returns_its_connection_with_autocommit_off(postgres_dsn):
    dedicated = make_pool(postgres_dsn, min_size=2, max_size=2)
    locks = PostgresLockService(dedicated)

    def autocommit_states():
        with dedicated.connection() as c1, dedicated.connection() as c2:
            return {c1.autocommit, c2.autocommit}

    def lock_timeouts():
        with dedicated.connection() as c1, dedicated.connection() as c2:
            return {
                c1.execute("SHOW lock_timeout").fetchone()[0],
                c2.execute("SHOW lock_timeout").fetchone()[0],
            }

    try:
        with locks.acquire_exclusive("autocommit-check"):
            pass

        assert autocommit_states() == {False}, "an uncontended release left autocommit on"
        assert lock_timeouts() == {"0"}, "an uncontended release left lock_timeout set"

        for contended_timeout in (0, 0.1):
            holding = threading.Event()
            release_holder = threading.Event()

            def holder(holding=holding, release_holder=release_holder):
                with locks.acquire_exclusive("autocommit-check"):
                    holding.set()
                    release_holder.wait(2.0)

            thread = threading.Thread(target=holder)
            thread.start()
            assert holding.wait(2.0), "holder never acquired the lock"

            with (
                pytest.raises(TimeoutError),
                locks.acquire_exclusive("autocommit-check", timeout=contended_timeout),
            ):
                pass  # pragma: no cover - contention must prevent reaching this

            release_holder.set()
            thread.join(2.0)
            assert not thread.is_alive(), "holder did not finish after being released"

            assert autocommit_states() == {False}, (
                f"a connection returned from a timeout={contended_timeout} contention "
                "was left in autocommit mode"
            )
            assert lock_timeouts() == {"0"}, (
                f"a connection returned from a timeout={contended_timeout} contention "
                "was left with lock_timeout set"
            )
    finally:
        dedicated.close()


class TestPostgresMetricsStore(MetricsStoreContract):
    @pytest.fixture(autouse=True)
    def _store(self, clean_db):
        self._pool = clean_db

    def make_store(self):
        return (
            PostgresMetricsStore(self._pool),
            PostgresItemStore(self._pool),
            PostgresAuditLog(self._pool),
        )

    def backdate_predictions(self, store, item, by):
        with self._pool.connection() as conn:
            conn.execute(
                "UPDATE predictions_log p SET produced_at = p.produced_at - %s "
                "FROM invoice_items i "
                "WHERE i.id = p.item_id AND i.invoice_id = %s AND i.line_no = %s",
                (by, item.invoice_id, item.line_no),
            )

    def make_spend_metrics(self, now):
        return PostgresMetricsStore(self._pool, now=now), PostgresSpendStore(self._pool, now=now)


def test_the_metrics_store_satisfies_its_port(clean_db):
    assert isinstance(PostgresMetricsStore(clean_db), ports.MetricsStore)


def test_the_metrics_numbers_match_a_hand_counted_dataset(clean_db):
    store = PostgresItemStore(clean_db)
    metrics = PostgresMetricsStore(clean_db)
    store.insert_items(_items(10))
    claimed = store.claim_pending(10)

    for item in claimed[:5]:
        store.record_result(_result(item, state=ItemState.DONE, source="cache", band="low"))
    for item in claimed[5:7]:
        store.record_result(_result(item, state=ItemState.DONE, source="tier1", band="low"))
    store.record_result(_result(claimed[7], state=ItemState.DONE, source="tier2", band="standard"))
    store.record_result(
        _result(
            claimed[8],
            state=ItemState.AWAITING_TIER3,
            category=None,
            source=None,
            band="critical",
            tier1_declined=True,
        )
    )
    store.record_result(
        _result(claimed[9], state=ItemState.FAILED, category=None, source=None, band="standard")
    )

    funnel = {row.source: row for row in metrics.funnel()}
    assert set(funnel) == {"cache", "tier1", "tier2"}
    assert funnel["cache"].items == 5
    assert funnel["tier1"].items == 2
    assert funnel["tier2"].items == 1
    assert funnel["cache"].share == pytest.approx(5 / 8)
    assert [row.source for row in metrics.funnel()] == ["cache", "tier1", "tier2"]

    assert {row.state: row.items for row in metrics.states()} == {
        "DONE": 8,
        "AWAITING_TIER3": 1,
        "FAILED": 1,
    }

    escalation = {t.tier: t for t in metrics.tier_escalation()}
    assert escalation["tier1"].reached == 5
    assert escalation["tier1"].escalated == 3, "deferred, failed, and passed on to tier 2"
    assert escalation["tier1"].rate == pytest.approx(0.6)
    assert escalation["tier2"].reached == 1
    assert escalation["tier2"].escalated == 0
    assert "tier3" not in escalation, "no item reached tier 3"

    assert {(b.band_id, b.state): b.items for b in metrics.band_outcomes()} == {
        ("critical", "AWAITING_TIER3"): 1,
        ("low", "DONE"): 7,
        ("standard", "DONE"): 1,
        ("standard", "FAILED"): 1,
    }


def test_the_readonly_role_cannot_write(clean_db):
    with clean_db.connection() as conn:
        try:
            conn.execute("SET ROLE einvoice_readonly")
            conn.execute("SELECT count(*) FROM invoice_items").fetchone()
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(
                    "INSERT INTO invoice_items (invoice_id, line_no, description, "
                    "normalized_description, is_numeric_only) "
                    "VALUES ('X', 1, 'x', 'x', false)"
                )
        finally:
            conn.rollback()
            conn.execute("RESET ROLE")


def test_the_readonly_role_reaches_a_table_created_after_the_grant(clean_db):
    with clean_db.connection() as conn:
        try:
            conn.execute("CREATE TABLE a_later_migrations_table (id INT)")
            conn.execute("SET ROLE einvoice_readonly")
            assert conn.execute("SELECT count(*) FROM a_later_migrations_table").fetchone()[0] == 0
        finally:
            conn.rollback()


class TestPostgresOutputSink(OutputSinkContract):
    @pytest.fixture(autouse=True)
    def _pool(self, clean_db):
        self._db = clean_db

    def make_sink(self):
        sink = PostgresOutputSink(self._db)

        def read_back():
            with self._db.connection() as conn:
                return {
                    (row[0], row[1]): row[2]
                    for row in conn.execute(
                        "SELECT invoice_id, line_no, final_category FROM classified_items_output"
                    ).fetchall()
                }

        return sink, read_back


@pytest.mark.postgres
def test_a_reviewed_result_publishes_the_human_answer_and_what_it_replaced(clean_db):
    sink = PostgresOutputSink(clean_db)
    result = replace(
        _result(_item("INV-1"), state=ItemState.REVIEWED, category="alimentos"),
        finalized_at=_now(),
    )
    reviewed = replace(
        result,
        review=Review(category="bebidas", by="analyst@example.org", at=_later(), note=None),
    )
    sink.write([reviewed])

    with clean_db.connection() as conn:
        row = conn.execute(
            "SELECT final_category, final_confidence, final_source, "
            "superseded_category, superseded_confidence, reviewed_by "
            "FROM classified_items_output"
        ).fetchone()

    assert row[0] == "bebidas"
    assert row[1] is None
    assert row[2] == "review"
    assert row[3] == "alimentos"
    assert row[4] == pytest.approx(0.9)
    assert row[5] == "analyst@example.org"


def _out_of_scope_result():
    return replace(
        _result(_item("INV-1"), state=ItemState.OUT_OF_SCOPE, category=None, source="intake_rule"),
        model_versions={"intake_rule": "v2"},
        out_of_scope_reason="not_goods_or_services",
        intake_rule="early-payment-discount-template",
        finalized_at=_now(),
    )


_OUT_OF_SCOPE_COLUMNS = (
    "SELECT state::text, final_category, final_source, out_of_scope_reason,"
    " superseded_out_of_scope_reason, intake_rules_version, intake_rule FROM classified_items_output"
)


@pytest.mark.postgres
def test_an_out_of_scope_result_publishes_its_reason_and_the_rule_that_matched(clean_db):
    PostgresOutputSink(clean_db).write([_out_of_scope_result()])

    with clean_db.connection() as conn:
        row = conn.execute(_OUT_OF_SCOPE_COLUMNS).fetchone()

    assert row == (
        "OUT_OF_SCOPE",
        None,
        "intake_rule",
        "not_goods_or_services",
        None,
        "v2",
        "early-payment-discount-template",
    )


@pytest.mark.postgres
def test_a_reviewed_out_of_scope_result_moves_its_reason_sideways(clean_db):
    reviewed = replace(
        _out_of_scope_result(),
        state=ItemState.REVIEWED,
        review=Review(category="bebidas", by="analyst@example.org", at=_later(), note=None),
    )
    PostgresOutputSink(clean_db).write([reviewed])

    with clean_db.connection() as conn:
        row = conn.execute(_OUT_OF_SCOPE_COLUMNS).fetchone()

    assert row == (
        "REVIEWED",
        "bebidas",
        "review",
        None,
        "not_goods_or_services",
        "v2",
        "early-payment-discount-template",
    )


@pytest.mark.postgres
def test_a_reviewer_out_of_scope_decision_publishes_its_reason_and_what_it_replaced(clean_db):
    ruled_out = replace(
        _result(_item("INV-1"), state=ItemState.OUT_OF_SCOPE, category="alimentos"),
        finalized_at=_now(),
        review=Review(
            category=None,
            by="analyst@example.org",
            at=_later(),
            note=None,
            out_of_scope_reason="not_goods_or_services",
        ),
    )
    PostgresOutputSink(clean_db).write([ruled_out])

    with clean_db.connection() as conn:
        row = conn.execute(
            "SELECT state::text, final_category, final_confidence, final_source, out_of_scope_reason,"
            " superseded_out_of_scope_reason, superseded_category, superseded_confidence, reviewed_by"
            " FROM classified_items_output"
        ).fetchone()

    assert row[:7] == (
        "OUT_OF_SCOPE",
        None,
        None,
        "review",
        "not_goods_or_services",
        None,
        "alimentos",
    )
    assert row[7] == pytest.approx(0.9)
    assert row[8] == "analyst@example.org"


@pytest.mark.postgres
def test_a_failing_row_leaves_the_whole_batch_unwritten(clean_db):
    sink = PostgresOutputSink(clean_db)
    good = replace(_result(_item("INV-1"), state=ItemState.DONE), finalized_at=_now())
    bad = replace(good, item=_item("INV-2"), taxonomy_version=None)
    with pytest.raises(psycopg.errors.NotNullViolation):
        sink.write([good, bad])
    with clean_db.connection() as conn:
        assert conn.execute("SELECT count(*) FROM classified_items_output").fetchone()[0] == 0


@pytest.mark.postgres
def test_throughput_buckets_in_utc_even_in_a_half_hour_session_time_zone(clean_db, postgres_dsn):
    from psycopg.conninfo import conninfo_to_dict, make_conninfo
    from psycopg_pool import ConnectionPool

    from einvoice.metrics import utc_hour

    store = PostgresItemStore(clean_db)
    store.insert_items(_items(1))
    [item] = store.claim_pending(1)
    store.record_result(_result(item, source="tier1"))
    finalized_at = store.get_result(item.invoice_id, item.line_no).finalized_at

    dsn = make_conninfo(**{**conninfo_to_dict(postgres_dsn), "options": "-c TimeZone=Asia/Kolkata"})
    with ConnectionPool(dsn, open=True) as local:
        [point] = PostgresMetricsStore(local).throughput()

    assert point.hour == utc_hour(finalized_at)
    assert point.hour.utcoffset() == timedelta(0)


@pytest.mark.postgres
@pytest.mark.parametrize(
    "sql, params, index",
    [
        ("_REVIEWS_SQL", "since", "idx_items_reviewed"),
    ],
)
def test_a_dashboard_panel_reads_its_window_through_an_index(clean_db, sql, params, index):
    from datetime import datetime

    from einvoice.adapters.postgres import metrics as pg_metrics
    from einvoice.metrics import WEEK

    with clean_db.connection() as conn:
        conn.execute(
            """
            INSERT INTO invoice_items (
                invoice_id, line_no, description, normalized_description, is_numeric_only,
                state, final_category, final_source, tier1_model_version, finalized_at,
                reviewed_at, reviewed_category
            )
            SELECT 'BULK-' || g, 1, 'bulk item', 'bulk item', false, 'DONE'::item_state,
                   'alimentos', 'tier1', 'stub-1',
                   CASE WHEN g <= 20 THEN now() ELSE now() - interval '90 days' END,
                   CASE WHEN g % 50 = 0 THEN now() - interval '90 days' END,
                   CASE WHEN g % 50 = 0 THEN 'bebidas' END
              FROM generate_series(1, 20000) AS g
            """
        )
        conn.execute("ANALYZE invoice_items")
        conn.commit()

    now = datetime.now(UTC)
    values = {
        "since": {"since": now - timedelta(hours=1)},
        "weeks": {"now": now, "week": now - WEEK, "fortnight": now - 2 * WEEK},
        "window": {"start": now - WEEK, "end": now},
    }[params]
    with clean_db.connection() as conn:
        plan = "\n".join(
            str(row[0])
            for row in conn.execute(f"EXPLAIN {getattr(pg_metrics, sql)}", values).fetchall()
        )
        conn.rollback()

    assert index in plan, plan
    assert "Seq Scan on invoice_items" not in plan, plan


@pytest.mark.postgres
def test_the_tier3_outcomes_query_reads_its_window_of_audit_entries_through_an_index(clean_db):
    from datetime import datetime

    from einvoice.adapters.postgres import metrics as pg_metrics

    with clean_db.connection() as conn:
        conn.execute(
            """
            INSERT INTO audit_entries (kind, payload, occurred_at)
            SELECT CASE WHEN g % 2 = 0 THEN 'tier3_run' ELSE 'classify_run' END,
                   '{"processed": 2, "by_state": {"DONE": 2}}'::jsonb,
                   CASE WHEN g <= 20 THEN now() ELSE now() - interval '90 days' END
              FROM generate_series(1, 20000) AS g
            """
        )
        conn.execute("ANALYZE audit_entries")
        conn.commit()

    values = {"since": datetime.now(UTC) - timedelta(hours=1)}
    with clean_db.connection() as conn:
        plan = "\n".join(
            str(row[0])
            for row in conn.execute(f"EXPLAIN {pg_metrics._TIER3_OUTCOMES_SQL}", values).fetchall()
        )
        conn.rollback()

    assert "idx_audit_entries_time" in plan, plan
    assert "Seq Scan on audit_entries" not in plan, plan


@pytest.mark.postgres
@pytest.mark.parametrize(
    "sql",
    [
        "_FUNNEL_SQL",
        "_ITEM_COUNTS_SQL",
        "_TIER_ESCALATION_SQL",
        "_CONFIDENCE_BINS_SQL",
        "_THROUGHPUT_SQL",
        "_CATEGORY_WEEKS_SQL",
        "_CATEGORY_COUNTS_SQL",
        "_MODEL_VERSIONS_SQL",
    ],
)
def test_a_rollup_read_reads_its_window_of_the_rollup_by_metric_and_hour(clean_db, sql):
    from datetime import datetime

    from einvoice.adapters.postgres import metrics as pg_metrics
    from einvoice.metrics import TIER_ORDER, WEEK

    with clean_db.connection() as conn:
        conn.execute(
            """
            INSERT INTO metric_rollup (metric, hour, key, items)
            SELECT m, date_trunc('hour', now() - g * interval '1 hour', 'UTC'),
                   ARRAY['DONE', 'tier1', 'band-' || k], 1
              FROM unnest(ARRAY['items', 'finalized', 'versions', 'predictions']) AS m,
                   generate_series(1, 720) AS g, generate_series(1, 20) AS k
            """
        )
        conn.execute("ANALYZE metric_rollup")
        conn.commit()

    now = datetime.now(UTC)
    values = {
        "since": now - timedelta(hours=24),
        "until": now,
        "start": now - WEEK,
        "end": now,
        "now": now,
        "week": now - WEEK,
        "fortnight": now - 2 * WEEK,
        "tiers": list(TIER_ORDER),
    }
    with clean_db.connection() as conn:
        plan = "\n".join(
            str(row[0])
            for row in conn.execute(f"EXPLAIN {getattr(pg_metrics, sql)}", values).fetchall()
        )
        conn.rollback()

    lines = plan.splitlines()
    conditions = [
        line for above, line in pairwise(lines) if "Index Cond" in line and "metric_rollup" in above
    ]
    assert "metric_rollup_pkey" in plan, plan
    assert conditions and all("metric =" in c and "hour >=" in c for c in conditions), plan
    assert "Seq Scan on metric_rollup" not in plan, plan


def _scan_rows(plan: list[str], index: str) -> list[int]:
    found = []
    for line in plan:
        match = re.search(r"actual time=\S+ rows=(\d+)", line)
        if index in line and match:
            found.append(int(match.group(1)))
    return found


@pytest.mark.postgres
@pytest.mark.parametrize(
    ("window", "snapshots"),
    [(timedelta(hours=24), 24 * 60), (timedelta(days=7), 7 * 24 * 60), (timedelta(days=30), None)],
)
def test_a_bounded_backlog_trend_reads_only_its_window_of_snapshots(clean_db, window, snapshots):
    from datetime import datetime

    from einvoice.adapters.postgres import metrics as pg_metrics
    from einvoice.metrics import BACKLOG_ORIGIN, backlog_step

    with clean_db.connection() as conn:
        conn.execute(
            """
            INSERT INTO audit_entries (kind, payload, occurred_at)
            SELECT 'backlog_snapshot', jsonb_build_object('awaiting_tier3', g),
                   now() - g * interval '1 minute'
              FROM generate_series(1, 120 * 24 * 60) AS g
            """
        )
        conn.execute(
            """
            INSERT INTO audit_entries (kind, payload, occurred_at)
            SELECT 'classify_run', '{"processed": 2}'::jsonb, now() - g * interval '1 minute'
              FROM generate_series(1, 120 * 24 * 60) AS g
            """
        )
        conn.execute("ANALYZE audit_entries")
        conn.commit()

    now = datetime.now(UTC)
    since = now - window
    step = backlog_step(since, now)
    sql = pg_metrics._BACKLOG_SQL if step is None else pg_metrics._THINNED_BACKLOG_SQL
    values = {"since": since, "step": step, "origin": BACKLOG_ORIGIN}
    with clean_db.connection() as conn:
        plan = [
            str(row[0])
            for row in conn.execute(f"EXPLAIN (ANALYZE, BUFFERS) {sql}", values).fetchall()
        ]
        conn.rollback()

    text = "\n".join(plan)
    assert "Seq Scan on audit_entries" not in text, text
    read = _scan_rows(plan, "idx_audit_entries_")
    assert read, text
    assert sum(read) <= 2 * (int(window / timedelta(minutes=1)) + 1), text
    if snapshots is not None:
        assert max(read) >= snapshots - 1, text
