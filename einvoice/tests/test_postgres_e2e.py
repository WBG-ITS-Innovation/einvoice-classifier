from datetime import timedelta

import pytest

from einvoice.adapters.postgres.cache import PostgresCache
from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.adapters.postgres.output import PostgresOutputSink
from einvoice.adapters.postgres.reference import PostgresAuditLog
from einvoice.cascade import build_item_classifier
from einvoice.jobs import classify_once, export_once, ingest_once, run_janitor
from einvoice.tests.test_postgres_ingest import _land, _policy, _stub
from einvoice.tiers import default_tiers
from einvoice.types import ItemState

pytestmark = pytest.mark.postgres


def test_landed_rows_become_classified_results(clean_db):
    _land(
        clean_db,
        [
            ("INV-1", 1, "ACEITE DE OLIVA 500ML", "120.00"),
            ("INV-2", 1, "CEMENTO GRIS", "850000.00"),
            ("INV-3", 1, "12345", "50.00"),
        ],
    )
    store, cache = PostgresItemStore(clean_db), PostgresCache(clean_db)
    classifier = build_item_classifier(
        cache=cache,
        policy=_policy(),
        taxonomy_version="v1",
        tiers=default_tiers(_stub(1), _stub(2)),
    )

    ingest_once(clean_db, store)
    report = classify_once(store, cache, classifier, limit=10)

    assert report.processed == 3
    numeric = store.get_result("INV-3", 1)
    assert numeric.state is ItemState.UNCLASSIFIABLE_NUMERIC
    assert store.get_result("INV-1", 1).thresholds.band_id is not None

    sink = PostgresOutputSink(clean_db)
    first_export = export_once(store, sink, limit=10)
    assert first_export.offered == 3
    with clean_db.connection() as conn:
        assert conn.execute("SELECT count(*) FROM classified_items_output").fetchone()[0] == 3

    second_export = export_once(store, sink, limit=10)
    assert second_export.offered == 0
    with clean_db.connection() as conn:
        assert conn.execute("SELECT count(*) FROM classified_items_output").fetchone()[0] == 3


def test_a_second_classify_pass_has_nothing_to_do(clean_db):
    _land(clean_db, [("INV-1", 1, "ACEITE DE OLIVA 500ML", "120.00")])
    store, cache = PostgresItemStore(clean_db), PostgresCache(clean_db)
    classifier = build_item_classifier(
        cache=cache,
        policy=_policy(),
        taxonomy_version="v1",
        tiers=default_tiers(_stub(1), _stub(2)),
    )
    ingest_once(clean_db, store)
    classify_once(store, cache, classifier, limit=10)
    first_pass_predictions = len(store.predictions("INV-1", 1))

    assert classify_once(store, cache, classifier, limit=10).processed == 0
    assert len(store.predictions("INV-1", 1)) == first_pass_predictions, (
        "a no-op pass must not append predictions"
    )


def test_the_janitor_requeues_a_stalled_claim_and_audits_the_run(clean_db):
    _land(clean_db, [("INV-1", 1, "aceite", "120.00")])
    store, audit = PostgresItemStore(clean_db), PostgresAuditLog(clean_db)
    ingest_once(clean_db, store)
    store.claim_pending(1)

    report = run_janitor(
        store,
        audit,
        tier12_after=timedelta(seconds=-1),
        tier3_after=timedelta(minutes=30),
        max_retries=3,
    )

    assert report.requeued == 1
    assert len(store.claim_pending(1)) == 1
    assert [e["kind"] for e in audit.entries("janitor_run")] == ["janitor_run"]


def test_the_janitor_leaves_a_recent_tier3_claim_alone(clean_db):
    _land(clean_db, [("INV-1", 1, "aceite", "120.00")])
    store, audit = PostgresItemStore(clean_db), PostgresAuditLog(clean_db)
    ingest_once(clean_db, store)
    item = store.claim_pending(1)[0]
    store.transition(item, to=ItemState.AWAITING_TIER3, expected=ItemState.PROCESSING)
    store.claim_pending(1, states=[ItemState.AWAITING_TIER3])

    report = run_janitor(
        store,
        audit,
        tier12_after=timedelta(seconds=-1),
        tier3_after=timedelta(minutes=30),
        max_retries=3,
    )

    assert report.requeued == 0
    assert store.claim_pending(1) == [], "the tier-3 claim must still be held"


def test_the_janitor_requeues_a_genuinely_stalled_tier3_claim(clean_db):
    _land(clean_db, [("INV-1", 1, "aceite", "120.00")])
    store, audit = PostgresItemStore(clean_db), PostgresAuditLog(clean_db)
    ingest_once(clean_db, store)
    item = store.claim_pending(1)[0]
    store.transition(item, to=ItemState.AWAITING_TIER3, expected=ItemState.PROCESSING)
    store.claim_pending(1, states=[ItemState.AWAITING_TIER3])

    report = run_janitor(
        store,
        audit,
        tier12_after=timedelta(minutes=30),
        tier3_after=timedelta(seconds=-1),
        max_retries=3,
    )

    assert report.requeued == 1
    reclaimed = store.claim_pending(1)
    assert [i.invoice_id for i in reclaimed] == ["INV-1"]


def test_postgres_sink_writes_a_batch_in_one_statement(clean_db):
    store = PostgresItemStore(clean_db)
    _land(clean_db, [(f"INV-{n}", 1, "ACEITE DE OLIVA 500ML", "120.00") for n in range(5)])
    cache = PostgresCache(clean_db)
    classifier = build_item_classifier(
        cache=cache,
        policy=_policy(),
        taxonomy_version="v1",
        tiers=default_tiers(_stub(1), _stub(2)),
    )
    ingest_once(clean_db, store)
    classify_once(store, cache, classifier, limit=10)
    results = list(store.unexported(10).results)
    assert len(results) == 5

    statements = []

    class Recording:
        def __init__(self, inner):
            self.inner = inner

        def execute(self, query, params=None, **kwargs):
            statements.append(str(query))
            return self.inner.execute(query, params, **kwargs)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    class RecordingPool:
        def connection(self, *args, **kwargs):
            from contextlib import contextmanager

            @contextmanager
            def wrapped():
                with clean_db.connection(*args, **kwargs) as conn:
                    yield Recording(conn)

            return wrapped()

    sink = PostgresOutputSink(RecordingPool())
    assert sink.write(results).written == 5
    assert [s for s in statements if "INSERT INTO classified_items_output" in s].__len__() == 1
    with clean_db.connection() as conn:
        assert conn.execute("SELECT count(*) FROM classified_items_output").fetchone()[0] == 5


def test_postgres_sink_writes_nothing_for_an_empty_batch(clean_db):
    assert PostgresOutputSink(clean_db).write([]).written == 0
    with clean_db.connection() as conn:
        assert conn.execute("SELECT count(*) FROM classified_items_output").fetchone()[0] == 0
