from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from einvoice.adapters.postgres.items import _PURGE_CANDIDATES_SQL, PostgresItemStore
from einvoice.adapters.postgres.retention import _LANDING_CANDIDATES_SQL, PostgresRetention
from einvoice.conformance.contracts import _item, _later, _now, _result
from einvoice.types import TERMINAL_STATES

pytestmark = pytest.mark.postgres


def test_the_landing_clock_is_the_delivery_time_not_the_consumption_time(clean_db):
    retention = PostgresRetention(clean_db)
    with clean_db.connection() as conn:
        conn.execute(
            """
            INSERT INTO invoice_landing (invoice_id, line_no, description, loaded_at, ingested_at)
            VALUES ('INV-1', 1, 'x', now() - interval '400 days', now() - interval '1 minute')
            """
        )
        conn.commit()

    deleted = retention.purge_landing(datetime.now(UTC) - timedelta(days=30))

    assert deleted == 1


def test_an_unconsumed_landing_row_is_never_purged_however_old(clean_db):
    retention = PostgresRetention(clean_db)
    with clean_db.connection() as conn:
        conn.execute(
            """
            INSERT INTO invoice_landing (invoice_id, line_no, description, loaded_at)
            VALUES ('INV-1', 1, 'x', now() - interval '400 days')
            """
        )
        conn.commit()

    deleted = retention.purge_landing(datetime.now(UTC) + timedelta(days=1))

    assert deleted == 0


def test_a_published_row_survives_while_its_item_still_owes_a_sink(clean_db):
    store = PostgresItemStore(clean_db)
    retention = PostgresRetention(clean_db)
    item = _item()
    store.insert_items([item])
    claimed = store.claim_pending(1)[0]
    store.record_result(_result(claimed))

    with clean_db.connection() as conn:
        conn.execute(
            """
            INSERT INTO classified_items_output (
                invoice_id, line_no, final_category, final_confidence, final_source,
                state, taxonomy_version, threshold_policy_version, threshold_band_id,
                finalized_at
            ) VALUES (%s, %s, 'alimentos', 0.9, 'tier1', 'DONE', 'v1', 'v1', 'standard',
                      now() - interval '400 days')
            """,
            (item.invoice_id, item.line_no),
        )
        conn.commit()

    deleted = retention.purge_output(datetime.now(UTC) + timedelta(days=1))

    assert deleted == 0


def test_purging_an_item_removes_its_predictions(clean_db):
    store = PostgresItemStore(clean_db)
    item = _item()
    store.insert_items([item])
    claimed = store.claim_pending(1)[0]
    store.record_result(_result(claimed))
    store.mark_exported([(item.invoice_id, item.line_no)], at=_later())

    outcome = store.purge(_now() + timedelta(days=1))

    assert outcome.deleted == 1
    with clean_db.connection() as conn:
        count = conn.execute("SELECT count(*) FROM predictions_log").fetchone()[0]
    assert count == 0


def test_the_retention_scan_uses_its_index(clean_db):
    total, purgeable, owed = 3000, 30, 20
    with clean_db.connection() as conn:
        conn.execute(
            """
            INSERT INTO invoice_items (
                invoice_id, line_no, description, normalized_description,
                is_numeric_only, state, finalized_at, exported_at
            )
            SELECT
                'RET-' || g, 1, 'bulk item', 'bulk item', false,
                'DONE'::item_state,
                CASE
                    WHEN g <= %(old)s THEN now() - interval '400 days'
                    ELSE now() - interval '1 hour'
                END,
                CASE
                    WHEN g <= %(purgeable)s THEN now()
                    WHEN g <= %(old)s THEN NULL
                    ELSE now()
                END
            FROM generate_series(1, %(total)s) AS g
            """,
            {"total": total, "purgeable": purgeable, "old": purgeable + owed},
        )
        conn.execute("ANALYZE invoice_items")
        conn.commit()

    terminal = [str(state) for state in TERMINAL_STATES]
    cutoff = datetime.now(UTC) - timedelta(days=30)
    with clean_db.connection() as conn:
        conn.execute("SET enable_seqscan = off")
        try:
            plan = "\n".join(
                str(row)
                for row in conn.execute(
                    f"EXPLAIN {_PURGE_CANDIDATES_SQL}",
                    (terminal, cutoff, 100),
                ).fetchall()
            )
        finally:
            conn.rollback()
            conn.execute("RESET enable_seqscan")

    assert "idx_items_retention" in plan


def test_the_landing_retention_scan_uses_its_index(clean_db):
    total, purgeable = 3000, 30
    with clean_db.connection() as conn:
        conn.execute(
            """
            INSERT INTO invoice_landing (invoice_id, line_no, description, loaded_at, ingested_at)
            SELECT
                'BULK-' || g, 1, 'bulk item',
                CASE
                    WHEN g <= %(purgeable)s THEN now() - interval '400 days'
                    ELSE now() - interval '1 hour'
                END,
                CASE
                    WHEN g <= %(purgeable)s THEN now() - interval '399 days'
                    ELSE now()
                END
            FROM generate_series(1, %(total)s) AS g
            """,
            {"total": total, "purgeable": purgeable},
        )
        conn.execute("ANALYZE invoice_landing")
        conn.commit()

    cutoff = datetime.now(UTC) - timedelta(days=30)
    with clean_db.connection() as conn:
        conn.execute("SET enable_seqscan = off")
        try:
            plan = "\n".join(
                str(row)
                for row in conn.execute(
                    f"EXPLAIN {_LANDING_CANDIDATES_SQL}",
                    (cutoff, 100),
                ).fetchall()
            )
        finally:
            conn.rollback()
            conn.execute("RESET enable_seqscan")

    assert "idx_landing_consumed" in plan
