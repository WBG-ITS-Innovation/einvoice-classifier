from __future__ import annotations

import json
import threading
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest

from einvoice import jobs
from einvoice.adapters.memory import InMemoryAuditLog, InMemoryItemStore, InMemorySpendStore
from einvoice.cache import InMemoryCache
from einvoice.cascade import CacheCounters, build_item_classifier
from einvoice.classifiers import ScriptedClassifier, StubClassifier
from einvoice.llm.prompt import ARTICLES_MARKER
from einvoice.llm.provider import LlmReply, ProviderUnavailable, ScriptedProvider
from einvoice.llm.spend import Prices, Usage, store_budget, utc_period, worst_case
from einvoice.llm.tier import LlmTier3Classifier
from einvoice.tiers import TierSpec
from einvoice.types import Item, ItemState, Prediction
from taxonomy.schema import Category, Taxonomy
from thresholds.schema import load_policy


def _tier3_classifier(*, confidence, cache):
    stub = StubClassifier(
        name="stub-tier3",
        version="stub-tier3-1",
        taxonomy_version="v1",
        categories=["animales_vivos", "material_textil"],
        confidence_range=confidence,
        seed=3,
    )
    return build_item_classifier(
        cache=cache,
        taxonomy_version="v1",
        policy=load_policy("profiles/example/thresholds/v1.yaml"),
        tiers=(
            TierSpec(name="tier3", classifier=stub, threshold="tau3", receives_candidates=True),
        ),
    )


def _awaiting(store, refs):
    store.insert_items(
        [
            Item(
                invoice_id=invoice_id,
                line_no=1,
                description=description,
                line_value=value,
                currency="XTS",
            )
            for invoice_id, description, value in refs
        ]
    )
    declining = [
        StubClassifier(
            name=f"stub-tier{n}",
            version=f"stub-tier{n}-1",
            taxonomy_version="v1",
            categories=["animales_vivos", "material_textil"],
            confidence_range=(0.0, 0.05),
            seed=n,
        )
        for n in (1, 2)
    ]
    cache = InMemoryCache()
    classifier = build_item_classifier(
        cache=cache,
        taxonomy_version="v1",
        policy=load_policy("profiles/example/thresholds/v1.yaml"),
        tiers=(
            TierSpec(name="tier1", classifier=declining[0], threshold="tau1"),
            TierSpec(name="tier2", classifier=declining[1], threshold="tau2"),
        ),
    )
    jobs.classify_once(store, cache, classifier, limit=len(refs))
    assert all(r.state is ItemState.AWAITING_TIER3 for r in store.all_records())


def test_the_pass_claims_the_highest_value_item_first():
    store = InMemoryItemStore()
    _awaiting(
        store,
        [
            ("INV-low", "articulo barato", Decimal("10")),
            ("INV-high", "articulo caro", Decimal("5000000")),
            ("INV-mid", "articulo medio", Decimal("50000")),
        ],
    )
    cache = InMemoryCache()

    jobs.tier3_once(
        store, cache, _tier3_classifier(confidence=(0.9, 1.0), cache=cache), limit=1, batch_size=1
    )

    finished = [r for r in store.all_records() if r.state is not ItemState.AWAITING_TIER3]
    assert [r.item.invoice_id for r in finished] == ["INV-high"]


def test_a_second_pass_reports_its_own_cache_figures_rather_than_the_running_total():
    store = InMemoryItemStore()
    _awaiting(
        store,
        [
            ("INV-1", "primer articulo", Decimal("100")),
            ("INV-2", "segundo articulo", Decimal("200")),
        ],
    )
    cache = InMemoryCache()
    classifier = _tier3_classifier(confidence=(0.9, 1.0), cache=cache)

    first = jobs.tier3_once(store, cache, classifier, limit=1, batch_size=1)
    second = jobs.tier3_once(store, cache, classifier, limit=1, batch_size=1)

    assert first.cache["lookups"] == 1
    assert second.cache["lookups"] == 1, "the second pass reported a running total"


def test_an_item_under_tau3_becomes_low_confidence_rather_than_being_deferred():
    store = InMemoryItemStore()
    _awaiting(store, [("INV-1", "algo dificil", Decimal("100"))])
    cache = InMemoryCache()

    report = jobs.tier3_once(
        store, cache, _tier3_classifier(confidence=(0.0, 0.05), cache=cache), limit=10
    )

    assert report.by_state == {str(ItemState.LOW_CONFIDENCE): 1}


def test_the_pass_drains_the_backlog_across_several_batches():
    store = InMemoryItemStore()
    _awaiting(store, [(f"INV-{i}", f"articulo {i}", Decimal("100")) for i in range(7)])
    cache = InMemoryCache()

    report = jobs.tier3_once(
        store,
        cache,
        _tier3_classifier(confidence=(0.9, 1.0), cache=cache),
        limit=100,
        batch_size=3,
    )

    assert report.processed == 7
    assert report.batches == 3
    assert report.exit_reason == "drained"


def test_the_pass_stops_at_its_limit_and_says_so():
    store = InMemoryItemStore()
    _awaiting(store, [(f"INV-{i}", f"articulo {i}", Decimal("100")) for i in range(7)])
    cache = InMemoryCache()

    report = jobs.tier3_once(
        store,
        cache,
        _tier3_classifier(confidence=(0.9, 1.0), cache=cache),
        limit=4,
        batch_size=3,
    )

    assert report.processed == 4
    assert report.exit_reason == "limit"


def test_a_spent_deadline_stops_the_pass_and_says_so():
    store = InMemoryItemStore()
    _awaiting(store, [(f"INV-{i}", f"articulo {i}", Decimal("100")) for i in range(5)])
    cache = InMemoryCache()

    report = jobs.tier3_once(
        store,
        cache,
        _tier3_classifier(confidence=(0.9, 1.0), cache=cache),
        limit=100,
        batch_size=1,
        deadline=0.0,
    )

    assert report.processed == 0
    assert report.exit_reason == "deadline"


def test_the_pass_audits_itself_even_when_it_found_nothing():
    store = InMemoryItemStore()
    cache = InMemoryCache()
    audit = InMemoryAuditLog()

    jobs.tier3_once(
        store, cache, _tier3_classifier(confidence=(0.9, 1.0), cache=cache), limit=10, audit=audit
    )

    kinds = [entry["kind"] for entry in audit.entries()]
    assert kinds == ["tier3_run"]


def test_the_audit_entry_carries_the_exit_reason():
    store = InMemoryItemStore()
    cache = InMemoryCache()
    audit = InMemoryAuditLog()

    jobs.tier3_once(
        store, cache, _tier3_classifier(confidence=(0.9, 1.0), cache=cache), limit=10, audit=audit
    )

    assert next(iter(audit.entries()))["exit_reason"] == "drained"


def test_classify_once_forwards_its_order_by_to_the_store():
    from types import SimpleNamespace

    seen = {}

    class _Store:
        def claim_pending(self, limit, *, states=(), order_by=None):
            seen["order_by"] = order_by
            return []

    classifier = SimpleNamespace(
        cache=SimpleNamespace(counters=CacheCounters()),
        classify_chunks=lambda items: iter(()),
    )

    jobs.classify_once(_Store(), InMemoryCache(), classifier, limit=1, order_by="line_value DESC")

    assert seen["order_by"] == "line_value DESC"


LLM_TAXONOMY = Taxonomy(
    "v1",
    [
        Category("animales_vivos", "Animales vivos", "", None, 1),
        Category("material_textil", "Material textil", "", None, 2),
    ],
)
CODE = {"animales_vivos": 1, "material_textil": 2}


def _llm_pass(store, provider, spend=None):
    tier = LlmTier3Classifier(
        provider,
        LLM_TAXONOMY,
        excerpts=None,
        rule=None,
        lines_per_request=50,
        concurrency=1,
        budget=store_budget(
            spend if spend is not None else InMemorySpendStore(),
            cap_usd=100.0,
            clock=lambda: datetime.now(UTC),
        ),
        prices=Prices(1.0, 5.0, 0.1, 1.25),
        effort="off",
    )
    cache = InMemoryCache()
    classifier = build_item_classifier(
        cache=cache,
        taxonomy_version="v1",
        policy=load_policy("profiles/example/thresholds/v1.yaml"),
        tiers=(
            TierSpec(name="tier3", classifier=tier, threshold="tau3", receives_candidates=True),
        ),
    )
    return cache, classifier


def _stored_tier1(store):
    return {
        r.item.description: next(p for p in r.predictions if p["tier"] == "tier1")["predictions"]
        for r in store.all_records()
    }


def _agreeing(store):
    tier1 = _stored_tier1(store)

    def reply(system, user):
        texts = [
            line.split(". ", 1)[1]
            for line in user.partition(ARTICLES_MARKER)[2].strip().splitlines()
        ]
        answers = [
            {"item": i, "code": CODE[tier1[text][0].category]}
            for i, text in enumerate(texts, start=1)
        ]
        return LlmReply(json.dumps({"answers": answers}), Usage(100, 10), "end_turn")

    return reply


def test_a_tier3_run_gives_the_llm_tier_one_s_stored_predictions():
    store = InMemoryItemStore()
    _awaiting(
        store,
        [
            ("INV-1", "primer articulo", Decimal("100")),
            ("INV-2", "segundo articulo", Decimal("100")),
        ],
    )
    tier1 = _stored_tier1(store)
    provider = ScriptedProvider(_agreeing(store))
    recorded = []
    record = store.record_results
    store.record_results = lambda results: (recorded.extend(results), record(results))[1]
    cache, classifier = _llm_pass(store, provider)

    jobs.tier3_once(store, cache, classifier, limit=10)

    assert len(provider.calls) == 1
    for result in recorded:
        expected = tier1[result.item.description][0]
        assert result.tier_predictions["tier3"] == [
            type(expected)(expected.category, expected.confidence)
        ]
        assert expected.confidence > 0.0, "agreement with no tier 1 would score 0.0"


def test_a_tier3_run_writes_no_duplicate_tier1_predictions():
    store = InMemoryItemStore()
    _awaiting(store, [("INV-1", "primer articulo", Decimal("100"))])
    recorded = []
    record = store.record_results
    store.record_results = lambda results: (recorded.extend(results), record(results))[1]
    cache, classifier = _llm_pass(store, ScriptedProvider(_agreeing(store)))

    jobs.tier3_once(store, cache, classifier, limit=10)

    [result] = recorded
    assert set(result.tier_predictions) == {"tier3"}
    tiers = [p["tier"] for p in store.predictions("INV-1", 1)]
    assert sorted(tiers) == ["tier1", "tier2", "tier3"]


def _outage(system, user):
    return ProviderUnavailable("the Foundry deployment answered 503 after 9 attempts")


def test_unavailable_returns_the_chunk_to_awaiting_tier3_without_a_retry():
    store = InMemoryItemStore()
    _awaiting(store, [(f"INV-{i}", f"articulo {i}", Decimal("100")) for i in range(3)])
    provider = ScriptedProvider(_outage)
    audit = InMemoryAuditLog()
    cache, classifier = _llm_pass(store, provider)

    report = jobs.tier3_once(store, cache, classifier, limit=10, audit=audit)

    assert len(provider.calls) == 1
    assert report.exit_reason == "unavailable"
    assert report.processed == 0
    assert report.progressed is False
    assert [(r.state, r.retry_count) for r in store.all_records()] == [
        (ItemState.AWAITING_TIER3, 0)
    ] * 3
    [entry] = audit.entries()
    assert entry["exit_reason"] == "unavailable"
    assert entry["unavailable"] == "the Foundry deployment answered 503 after 9 attempts"


def test_an_outage_mid_pass_keeps_what_was_answered_and_stops_claiming():
    store = InMemoryItemStore()
    _awaiting(store, [(f"INV-{i}", f"articulo {i}", Decimal(1000 - i)) for i in range(3)])
    agreeing = _agreeing(store)
    replies = iter([agreeing, _outage, agreeing])
    provider = ScriptedProvider(lambda system, user: next(replies)(system, user))
    cache, classifier = _llm_pass(store, provider)

    report = jobs.tier3_once(store, cache, classifier, limit=10, batch_size=1)

    assert report.processed == 1
    assert report.batches == 2
    assert report.exit_reason == "unavailable"
    assert report.progressed is False
    assert {r.item.invoice_id: r.state for r in store.all_records()} == {
        "INV-0": ItemState.LOW_CONFIDENCE,
        "INV-1": ItemState.AWAITING_TIER3,
        "INV-2": ItemState.AWAITING_TIER3,
    }


def test_a_pass_that_answered_something_made_progress():
    assert jobs.Tier3RunReport(processed=2).progressed is True
    assert jobs.Tier3RunReport(processed=0).progressed is False


def _deferred_with_tier1(store, refs, description, tier1):
    store.insert_items(
        [
            Item(
                invoice_id=invoice_id,
                line_no=1,
                description=description,
                line_value=Decimal("100"),
                currency="XTS",
            )
            for invoice_id in refs
        ]
    )
    cache = InMemoryCache()
    classifier = build_item_classifier(
        cache=cache,
        taxonomy_version="v1",
        policy=load_policy("profiles/example/thresholds/v1.yaml"),
        tiers=(
            TierSpec(
                name="tier1",
                classifier=ScriptedClassifier("tier1", "tier1-v7", "v1", {description: [tier1]}),
                threshold="tau1",
            ),
            TierSpec(
                name="tier2",
                classifier=ScriptedClassifier("tier2", "tier2-v3", "v1", {}),
                threshold="tau2",
            ),
        ),
    )
    jobs.classify_once(store, cache, classifier, limit=len(refs))
    assert all(r.state is ItemState.AWAITING_TIER3 for r in store.all_records())


def test_a_second_carrier_of_a_description_is_served_the_llm_tiers_cached_answer():
    store = InMemoryItemStore()
    _deferred_with_tier1(
        store, ["INV-1", "INV-2"], "tornillo inventado", Prediction("material_textil", 0.5)
    )
    provider = ScriptedProvider(_agreeing(store))
    cache, classifier = _llm_pass(store, provider)

    first = jobs.tier3_once(store, cache, classifier, limit=1, batch_size=1)
    second = jobs.tier3_once(store, cache, classifier, limit=1, batch_size=1)

    assert first.by_state == {str(ItemState.DONE): 1}
    assert second.cache["admitted"] == 1, second.cache
    assert len(provider.calls) == 1
    assert {r.state for r in store.all_records()} == {ItemState.DONE}


def _asked_and_answering(asked):
    def reply(system, user):
        texts = [
            line.split(". ", 1)[1]
            for line in user.partition(ARTICLES_MARKER)[2].strip().splitlines()
        ]
        asked.extend(texts)
        answers = [{"item": i, "code": CODE["material_textil"]} for i in range(1, len(texts) + 1)]
        return LlmReply(json.dumps({"answers": answers}), Usage(100, 10), "end_turn")

    return reply


def test_the_llm_tier_is_asked_the_raw_description_and_serves_its_normalized_key_from_cache():
    store = InMemoryItemStore()
    store.insert_items(
        [
            Item(
                invoice_id=invoice_id,
                line_no=1,
                description=description,
                line_value=Decimal(value),
                currency="XTS",
            )
            for invoice_id, description, value in (
                ("INV-1", "TORNILLO Inventado 5LB", "200"),
                ("INV-2", "tornillo INVENTADO 5lb", "100"),
            )
        ]
    )
    stage_cache = InMemoryCache()
    stage = build_item_classifier(
        cache=stage_cache,
        taxonomy_version="v1",
        policy=load_policy("profiles/example/thresholds/v1.yaml"),
        tiers=(
            TierSpec(
                name="tier1",
                classifier=ScriptedClassifier(
                    "tier1",
                    "tier1-v7",
                    "v1",
                    {"tornillo inventado 5lb": [Prediction("material_textil", 0.5)]},
                ),
                threshold="tau1",
            ),
        ),
    )
    jobs.classify_once(store, stage_cache, stage, limit=2)
    assert all(r.state is ItemState.AWAITING_TIER3 for r in store.all_records())
    asked: list[str] = []
    provider = ScriptedProvider(_asked_and_answering(asked))
    cache, classifier = _llm_pass(store, provider)

    jobs.tier3_once(store, cache, classifier, limit=1, batch_size=1)
    second = jobs.tier3_once(store, cache, classifier, limit=1, batch_size=1)

    assert asked == ["TORNILLO Inventado 5LB"]
    assert len(provider.calls) == 1
    assert second.cache["admitted"] == 1, second.cache
    assert {r.state for r in store.all_records()} == {ItemState.DONE}


def test_a_tier3_result_keeps_the_tier1_version_its_confidence_came_from():
    store = InMemoryItemStore()
    _deferred_with_tier1(store, ["INV-1"], "tornillo inventado", Prediction("material_textil", 0.5))
    cache, classifier = _llm_pass(store, ScriptedProvider(_agreeing(store)))
    recorded = []
    record = store.record_results
    store.record_results = lambda results: (recorded.extend(results), record(results))[1]

    jobs.tier3_once(store, cache, classifier, limit=10)

    [result] = recorded
    assert result.model_versions["tier1"] == "tier1-v7"
    assert result.model_versions["tier2"] == "tier2-v3"
    assert result.model_versions["tier3"].startswith("llm-scripted-")
    assert (
        cache.lookup(
            "tornillo inventado", normalization=classifier.cache.normalization
        ).model_versions["tier1"]
        == "tier1-v7"
    )


def test_an_unexpected_provider_error_leaves_the_chunk_awaiting_tier3_after_one_call():
    store = InMemoryItemStore()
    _awaiting(store, [(f"INV-{i}", f"articulo {i}", Decimal("100")) for i in range(3)])
    provider = ScriptedProvider(lambda system, user: RuntimeError("an unexpected body"))
    spend = InMemorySpendStore()
    cache, classifier = _llm_pass(store, provider, spend)

    report = jobs.tier3_once(store, cache, classifier, limit=10)

    assert len(provider.calls) == 1, "the cascade re-asked every line of a failed request"
    assert report.exit_reason == "unavailable"
    assert "RuntimeError" in report.unavailable
    assert [(r.state, r.retry_count) for r in store.all_records()] == [
        (ItemState.AWAITING_TIER3, 0)
    ] * 3
    [call] = provider.calls
    reserved = worst_case(
        Prices(1.0, 5.0, 0.1, 1.25), system=call.system, user=call.user, max_tokens=call.max_tokens
    )
    assert spend.spent(utc_period(datetime.now(UTC))) == reserved


def _disagreeing(system, user):
    texts = [
        line.split(". ", 1)[1] for line in user.partition(ARTICLES_MARKER)[2].strip().splitlines()
    ]
    answers = [{"item": i, "code": CODE["animales_vivos"]} for i in range(1, len(texts) + 1)]
    return LlmReply(json.dumps({"answers": answers}), Usage(100, 10), "end_turn")


def test_two_carriers_of_a_description_the_cache_cannot_hold_cost_one_call():
    store = InMemoryItemStore()
    _deferred_with_tier1(
        store, ["INV-1", "INV-2"], "tornillo inventado", Prediction("material_textil", 0.5)
    )
    provider = ScriptedProvider(_disagreeing)
    cache, classifier = _llm_pass(store, provider)

    jobs.tier3_once(store, cache, classifier, limit=1, batch_size=1)
    jobs.tier3_once(store, cache, classifier, limit=1, batch_size=1)

    assert len(provider.calls) == 1
    assert {r.state for r in store.all_records()} == {ItemState.LOW_CONFIDENCE}
    assert len(cache) == 0


def test_a_peers_janitor_does_not_requeue_a_tier3_pass_still_answering():
    start = datetime(2026, 11, 13, 12, 0, tzinfo=UTC)
    jumped = start + timedelta(minutes=40)
    clock = [start]
    refreshed_after_the_jump = threading.Event()
    store = InMemoryItemStore(now=lambda: clock[0])
    _awaiting(store, [("INV-1", "articulo largo", Decimal("100"))])
    refresh = store.refresh_claims

    def refresh_and_say_so(items):
        read = clock[0]
        moved = refresh(items)
        if read >= jumped:
            refreshed_after_the_jump.set()
        return moved

    store.refresh_claims = refresh_and_say_so
    peer: list = []

    def slow_answer(system, user):
        clock[0] = jumped
        refreshed_after_the_jump.wait(5)
        peer.append(
            jobs.run_janitor(
                store,
                InMemoryAuditLog(),
                tier12_after=timedelta(minutes=5),
                tier3_after=timedelta(minutes=30),
                max_retries=3,
            )
        )
        return _disagreeing(system, user)

    cache, classifier = _llm_pass(store, ScriptedProvider(slow_answer))

    report = jobs.tier3_once(store, cache, classifier, limit=10, claim_refresh_seconds=0.01)

    assert peer[0].requeued == 0, "a peer's janitor requeued a claim the pass still held"
    assert report.processed == 1
    [record] = store.all_records()
    assert (record.state, record.retry_count) == (ItemState.LOW_CONFIDENCE, 0)


def test_the_claim_refresher_stops_with_the_pass():
    store = InMemoryItemStore()
    _awaiting(store, [("INV-1", "articulo", Decimal("100"))])
    calls: list = []
    answered = threading.Event()

    def after_a_refresh(system, user):
        answered.wait(5)
        return _disagreeing(system, user)

    store.refresh_claims = lambda items: (calls.append(list(items)), answered.set(), len(items))[2]
    cache, classifier = _llm_pass(store, ScriptedProvider(after_a_refresh))

    jobs.tier3_once(store, cache, classifier, limit=10, claim_refresh_seconds=0.01)
    settled = len(calls)
    threading.Event().wait(0.1)

    assert settled >= 1, "the pass never refreshed its claims"
    assert len(calls) == settled


@pytest.mark.parametrize("every", [0.0, -1.0])
def test_a_refresh_interval_that_is_not_positive_runs_no_refresher(every):
    store = InMemoryItemStore()
    _awaiting(store, [("INV-1", "articulo", Decimal("100"))])
    calls: list = []
    store.refresh_claims = lambda items: calls.append(1) or len(items)
    cache, classifier = _llm_pass(store, ScriptedProvider(_disagreeing))

    jobs.tier3_once(store, cache, classifier, limit=10, claim_refresh_seconds=every)

    assert calls == []


def test_the_report_counts_every_line_of_a_batch_by_state():
    store = InMemoryItemStore()
    _awaiting(store, [(f"INV-{i}", f"articulo {i}", Decimal("100")) for i in range(3)])
    cache, classifier = _llm_pass(store, ScriptedProvider(_disagreeing))

    report = jobs.tier3_once(store, cache, classifier, limit=10)

    assert report.processed == 3
    assert report.by_state == {str(ItemState.LOW_CONFIDENCE): 3}


def test_an_empty_claim_reports_nothing_processed():
    store = InMemoryItemStore()
    _awaiting(store, [("INV-1", "articulo", Decimal("100"))])
    cache, classifier = _llm_pass(store, ScriptedProvider(_disagreeing))
    answering_nothing = SimpleNamespace(
        cache=classifier.cache, classify_chunks=lambda items, **kwargs: iter(())
    )

    report = jobs.tier3_once(store, cache, answering_nothing, limit=1)

    assert report.by_state == {}


def test_the_worker_refreshes_its_claims_well_inside_the_janitors_tier3_timeout():
    from einvoice import cli

    assert cli._claim_refresh_seconds(1800.0) == jobs.CLAIM_REFRESH_SECONDS
    assert cli._claim_refresh_seconds(120.0) == 30.0
