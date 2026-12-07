import threading
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import pytest

from einvoice import ports
from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.adapters.postgres.landing import InvoiceLandingDataSource
from einvoice.classifiers import StubClassifier
from einvoice.jobs import ingest_once
from einvoice.normalize import CONSERVATIVE
from einvoice.types import ClassificationResult, Item, ItemState
from taxonomy.schema import load_taxonomy
from thresholds.schema import Band, ThresholdPolicy

pytestmark = pytest.mark.postgres


def _land(pool, rows) -> None:
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO invoice_landing (invoice_id, line_no, description, line_value)"
                " VALUES (%s, %s, %s, %s)",
                [(inv, line, desc, Decimal(value)) for inv, line, desc, value in rows],
            )
        conn.commit()


def _stub(tier: int, confidence=(0.95, 1.0)) -> StubClassifier:
    return StubClassifier(
        name=f"tier{tier}",
        version=f"stub-tier{tier}-1",
        taxonomy_version="v1",
        categories=[c.id for c in load_taxonomy("profiles/example/taxonomy/v1.yaml").categories],
        confidence_range=confidence,
        seed=0,
    )


def _policy() -> ThresholdPolicy:
    return ThresholdPolicy(
        version="v1",
        currency="XTS",
        unknown_value_band="high",
        bands=[
            Band("low", Decimal("0"), Decimal("5000"), 0.55, 0.45, 0.40),
            Band("high", Decimal("5000"), None, 0.90, 0.85, 0.80),
        ],
    )


def test_ingest_moves_landing_rows_into_items(clean_db):
    _land(clean_db, [("INV-1", 1, "aceite", "120.00"), ("INV-2", 1, "cemento", "85000.00")])
    store = PostgresItemStore(clean_db)

    report = ingest_once(clean_db, store)

    assert (report.claimed, report.inserted) == (2, 2)
    assert len(store.claim_pending(10)) == 2


def test_a_consumed_landing_row_is_not_ingested_twice(clean_db):
    _land(clean_db, [("INV-1", 1, "aceite", "120.00")])
    store = PostgresItemStore(clean_db)

    ingest_once(clean_db, store)
    second = ingest_once(clean_db, store)

    assert (second.claimed, second.inserted) == (0, 0)


def test_a_row_committed_late_is_still_ingested(clean_db):
    store = PostgresItemStore(clean_db)
    with clean_db.connection() as slow:
        slow.autocommit = False
        slow.execute(
            "INSERT INTO invoice_landing (invoice_id, line_no, description) VALUES ('INV-EARLY', 1, 'aceite')"
        )
        _land(clean_db, [("INV-LATE", 1, "cemento", "500.00")])
        assert ingest_once(clean_db, store).inserted == 1
        slow.commit()

    assert ingest_once(clean_db, store).inserted == 1
    assert {i.invoice_id for i in store.claim_pending(10)} == {"INV-EARLY", "INV-LATE"}


def test_a_duplicate_delivery_collapses(clean_db):
    _land(clean_db, [("INV-1", 1, "aceite", "120.00")])
    store = PostgresItemStore(clean_db)
    ingest_once(clean_db, store)
    _land(clean_db, [("INV-1", 1, "aceite", "120.00")])

    report = ingest_once(clean_db, store)

    assert (report.claimed, report.inserted, report.duplicates) == (1, 0, 1)


def test_concurrent_ingest_workers_do_not_double_insert(clean_db):
    _land(clean_db, [(f"INV-{i}", 1, "aceite", "10.00") for i in range(50)])
    store = PostgresItemStore(clean_db)

    with ThreadPoolExecutor(max_workers=4) as pool:
        reports = [
            f.result() for f in [pool.submit(ingest_once, clean_db, store) for _ in range(4)]
        ]

    assert sum(r.inserted for r in reports) == 50
    assert sum(r.duplicates for r in reports) == 0


def test_ingest_skips_a_locked_row_instead_of_blocking_on_it(clean_db):
    _land(clean_db, [(f"INV-{i}", 1, "aceite", "10.00") for i in range(5)])
    store = PostgresItemStore(clean_db)

    with clean_db.connection() as holder:
        holder.autocommit = False
        holder.execute(
            "SELECT landing_id FROM invoice_landing ORDER BY landing_id LIMIT 1 FOR UPDATE"
        ).fetchone()

        result = {}

        def run():
            result["report"] = ingest_once(clean_db, store)

        thread = threading.Thread(target=run)
        thread.start()
        thread.join(2.0)
        finished_while_locked = not thread.is_alive()

        holder.rollback()
        thread.join(2.0)

    assert finished_while_locked, "ingest_once blocked on a row SKIP LOCKED should have skipped"
    assert result["report"].inserted == 4

    assert ingest_once(clean_db, store).inserted == 1


def test_a_failed_insert_leaves_the_landing_row_unconsumed(clean_db):
    _land(clean_db, [("INV-1", 1, "aceite", "120.00")])

    class _Failing(PostgresItemStore):
        def insert_items(self, items):
            super().insert_items(items)
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        ingest_once(clean_db, _Failing(clean_db))

    with clean_db.connection() as conn:
        unconsumed = conn.execute(
            "SELECT count(*) FROM invoice_landing WHERE ingested_at IS NULL"
        ).fetchone()[0]
    assert unconsumed == 1

    store = PostgresItemStore(clean_db)
    assert store.claim_pending(10) == [], "the insert must not survive the outer failure"


def test_invoice_landing_data_source_satisfies_the_data_source_port(clean_db):
    assert isinstance(InvoiceLandingDataSource(clean_db), ports.DataSource)


def test_invoice_landing_data_source_claims_rows_exactly_once(clean_db):
    _land(clean_db, [("INV-1", 1, "aceite", "120.00"), ("INV-2", 1, "cemento", "85000.00")])

    first = list(InvoiceLandingDataSource(clean_db).fetch())
    second = list(InvoiceLandingDataSource(clean_db).fetch())

    assert {i.invoice_id for i in first} == {"INV-1", "INV-2"}
    assert second == []


def _result_for(item):

    return ClassificationResult(
        item=item,
        state=ItemState.DONE,
        final_category="alimentos",
        final_confidence=0.9,
        final_source="tier1",
        tier_predictions={},
        model_versions={},
        taxonomy_version="v1",
    )


def test_the_store_normalizes_with_the_configuration_it_was_given(clean_db):
    from einvoice.normalize import AGGRESSIVE

    store = PostgresItemStore(clean_db, normalization=AGGRESSIVE)
    store.insert_items([Item(invoice_id="INV-1", line_no=1, description="ACEITE 500 ML")])

    with clean_db.connection() as conn:
        (normalized,) = conn.execute("SELECT normalized_description FROM invoice_items").fetchone()

    assert normalized == AGGRESSIVE.apply("ACEITE 500 ML")
    assert normalized != CONSERVATIVE.apply("ACEITE 500 ML")


def test_a_result_recorded_for_an_unseen_item_uses_the_same_configuration(clean_db):
    from einvoice.normalize import AGGRESSIVE

    store = PostgresItemStore(clean_db, normalization=AGGRESSIVE)
    store.record_result(
        _result_for(Item(invoice_id="INV-9", line_no=1, description="ACEITE 500 ML"))
    )

    with clean_db.connection() as conn:
        (normalized,) = conn.execute(
            "SELECT normalized_description FROM invoice_items WHERE invoice_id = 'INV-9'"
        ).fetchone()

    assert normalized == AGGRESSIVE.apply("ACEITE 500 ML")


def _state_and_finalized_at(pool, invoice_id: str):
    with pool.connection() as conn:
        return conn.execute(
            "SELECT state, finalized_at FROM invoice_items WHERE invoice_id = %s",
            (invoice_id,),
        ).fetchone()


def _db_now(pool):
    with pool.connection() as conn:
        return conn.execute("SELECT now()").fetchone()[0]


def test_finalized_at_keeps_the_first_decisions_timestamp(clean_db):
    store = PostgresItemStore(clean_db)
    item = Item(invoice_id="INV-1", line_no=1, description="ACEITE DE OLIVA")
    store.insert_items([item])

    store.record_result(
        ClassificationResult(
            item=item,
            state=ItemState.AWAITING_TIER3,
            final_category=None,
            final_confidence=None,
            final_source=None,
            taxonomy_version="v1",
        )
    )
    _, deferred_at = _state_and_finalized_at(clean_db, "INV-1")

    assert _db_now(clean_db) > deferred_at

    store.record_result(
        ClassificationResult(
            item=item,
            state=ItemState.DONE,
            final_category="alimentos",
            final_confidence=0.95,
            final_source="tier3",
            taxonomy_version="v1",
        )
    )

    state, completed_at = _state_and_finalized_at(clean_db, "INV-1")
    assert state == ItemState.DONE
    assert completed_at == deferred_at


def test_has_unconsumed_follows_the_landing_table(clean_db):
    source = InvoiceLandingDataSource(clean_db)
    assert source.has_unconsumed() is False

    _land(clean_db, [("INV-1", 1, "aceite", "120.00")])
    assert source.has_unconsumed() is True

    ingest_once(clean_db, PostgresItemStore(clean_db))
    assert source.has_unconsumed() is False
