from __future__ import annotations

import dataclasses
from datetime import timedelta
from decimal import Decimal
from typing import Any

import psycopg
import pytest
from psycopg_pool import ConnectionPool

from einvoice.adapters.memory import InMemoryAuditLog
from einvoice.adapters.postgres.cache import PostgresCache
from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.cascade import ItemClassifier, build_item_classifier
from einvoice.classifiers import ScriptedClassifier
from einvoice.conformance._fixtures import _items, _result
from einvoice.conformance.cache import _NORM, _cached
from einvoice.jobs import classify_once, run_janitor, tier3_once
from einvoice.tiers import TierSpec, default_tiers
from einvoice.types import ClassificationResult, Item, ItemState, Prediction
from thresholds.schema import Band, ThresholdPolicy

pytestmark = pytest.mark.postgres

_POISON = "rejected\x00by jsonb"

_POLICY = ThresholdPolicy(
    version="v1",
    currency="XTS",
    unknown_value_band="high",
    bands=[Band("high", Decimal("0"), None, 0.90, 0.85, 0.80)],
)


def _states(pool: ConnectionPool) -> dict[str, str]:
    with pool.connection() as conn:
        rows = conn.execute("SELECT invoice_id, state::text FROM invoice_items").fetchall()
    return dict(rows)


def _logged(pool: ConnectionPool) -> int:
    with pool.connection() as conn:
        [(count,)] = conn.execute("SELECT count(*) FROM predictions_log").fetchall()
    return int(count)


def test_a_batch_that_fails_after_its_items_are_written_leaves_none_of_them(
    clean_db: ConnectionPool,
) -> None:
    store = PostgresItemStore(clean_db)
    store.insert_items(_items(3))
    claimed = store.claim_pending(3)
    poisoned = dataclasses.replace(
        _result(claimed[2]), tier_predictions={"tier1": [Prediction(_POISON, 0.9)]}
    )

    with pytest.raises(psycopg.Error, match="unsupported Unicode escape sequence"):
        store.record_results([_result(claimed[0]), _result(claimed[1]), poisoned])

    assert set(_states(clean_db).values()) == {"PROCESSING"}
    assert _logged(clean_db) == 0
    assert all(store.get_result(i.invoice_id, i.line_no) is None for i in claimed)


def _scripted(name: str, poisoned: str) -> ScriptedClassifier:
    return ScriptedClassifier(
        name=name,
        version=f"scripted-{name}",
        taxonomy_version="v1",
        mapping={
            f"aceite {n}": [
                Prediction(_POISON, 0.3)
                if f"aceite {n}" == poisoned
                else Prediction("aceites", 0.95)
            ]
            for n in range(4)
        },
    )


def _poisoning_classifier(cache: PostgresCache, poisoned: str) -> ItemClassifier:
    return build_item_classifier(
        cache=cache,
        policy=_POLICY,
        taxonomy_version="v1",
        tiers=default_tiers(_scripted("tier1", poisoned)),
    )


def _requeued(store: PostgresItemStore) -> int:
    return run_janitor(
        store,
        InMemoryAuditLog(),
        tier12_after=timedelta(seconds=-1),
        tier3_after=timedelta(seconds=-1),
        max_retries=3,
    ).requeued


def _four_items(store: PostgresItemStore) -> None:
    store.insert_items(
        [Item(invoice_id=f"INV-{n}", line_no=1, description=f"aceite {n}") for n in range(4)]
    )


def test_a_chunk_whose_write_fails_leaves_only_the_bad_row_for_the_janitor(
    clean_db: ConnectionPool,
) -> None:
    store = PostgresItemStore(clean_db)
    cache = PostgresCache(clean_db)
    _four_items(store)

    with pytest.raises(psycopg.Error, match="unsupported Unicode escape sequence"):
        classify_once(store, cache, _poisoning_classifier(cache, "aceite 3"), limit=4)

    assert _states(clean_db) == {
        "INV-0": "DONE",
        "INV-1": "DONE",
        "INV-2": "DONE",
        "INV-3": "PROCESSING",
    }
    assert _requeued(store) == 1
    assert [i.invoice_id for i in store.claim_pending(10)] == ["INV-3"]


def test_a_tier3_chunk_whose_write_fails_leaves_only_the_bad_row_for_the_janitor(
    clean_db: ConnectionPool,
) -> None:
    store = PostgresItemStore(clean_db)
    cache = PostgresCache(clean_db)
    _four_items(store)
    store.record_results(
        [
            dataclasses.replace(
                _result(item, state=ItemState.AWAITING_TIER3, category=None, source=None),
                tier_predictions={"tier1": [Prediction("aceites", 0.4)]},
            )
            for item in store.claim_pending(4)
        ]
    )
    tier3 = build_item_classifier(
        cache=cache,
        policy=_POLICY,
        taxonomy_version="v1",
        tiers=(
            TierSpec(name="tier3", classifier=_scripted("tier3", "aceite 3"), threshold="tau3"),
        ),
    )

    with pytest.raises(psycopg.Error, match="unsupported Unicode escape sequence"):
        tier3_once(store, cache, tier3, limit=4)

    assert _states(clean_db) == {
        "INV-0": "DONE",
        "INV-1": "DONE",
        "INV-2": "DONE",
        "INV-3": "TIER3_PROCESSING",
    }
    assert _requeued(store) == 1


def test_lookup_many_counts_a_hit_on_each_entry_it_returns(clean_db: ConnectionPool) -> None:
    cache = PostgresCache(clean_db)
    cache.put_many([("aceite", _cached()), ("arroz", _cached("cereales"))], normalization=_NORM)

    cache.lookup_many(["aceite", "aceite", "nunca visto"], normalization=_NORM)
    cache.lookup("aceite", normalization=_NORM)

    with clean_db.connection() as conn:
        hits: dict[str, int] = dict(
            conn.execute(
                "SELECT normalized_description, hit_count FROM classification_cache"
            ).fetchall()
        )
    assert hits == {"aceite": 2, "arroz": 0}


def _written(pool: ConnectionPool, invoice_id: str) -> tuple[Any, ...]:
    with pool.connection() as conn:
        row = conn.execute(
            """
            SELECT i.state::text, i.final_source, i.final_category,
                   array_agg((p.tier, p.attempt, p.escalated)::text ORDER BY p.tier)
              FROM invoice_items i JOIN predictions_log p ON p.item_id = i.id
             WHERE i.invoice_id = %s
             GROUP BY 1, 2, 3
            """,
            (invoice_id,),
        ).fetchone()
    assert row is not None
    return row


def test_an_item_twice_in_a_batch_is_written_as_two_records_in_order_would_write_it(
    clean_db: ConnectionPool,
) -> None:
    store = PostgresItemStore(clean_db)
    store.insert_items(_items(2))
    one_by_one, batched = store.claim_pending(2)

    def deferred_then_done(item: Item) -> list[ClassificationResult]:
        return [
            dataclasses.replace(
                _result(item, state=ItemState.AWAITING_TIER3, category=None, source=None),
                tier_predictions={"tier1": [Prediction("aceites", 0.4)]},
            ),
            _result(item, category="bebidas"),
        ]

    for result in deferred_then_done(one_by_one):
        store.record_result(result)
    store.record_results(deferred_then_done(batched))

    expected = _written(clean_db, one_by_one.invoice_id)
    assert expected == ("DONE", "tier1", "bebidas", ["(tier1,1,t)"])
    assert _written(clean_db, batched.invoice_id) == expected
