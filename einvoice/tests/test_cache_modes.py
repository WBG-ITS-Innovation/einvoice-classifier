from datetime import UTC, datetime
from decimal import Decimal

import pytest

from einvoice.cache import CachedResult, InMemoryCache
from einvoice.cascade import (
    Attempt,
    CacheCounters,
    CacheLayer,
    CacheMode,
    ClassifyContext,
    build_item_classifier,
)
from einvoice.classifiers import ScriptedClassifier
from einvoice.normalize import DEFAULT_NORMALIZATION as _DEFAULT_NORMALIZATION
from einvoice.normalize import behaviour_fingerprint as _behaviour_fingerprint
from einvoice.tiers import default_tiers
from einvoice.types import Item, ItemState, Prediction
from thresholds.schema import Band, ThresholdPolicy

_NORM = _behaviour_fingerprint(_DEFAULT_NORMALIZATION)


def _policy():
    return ThresholdPolicy(
        version="v1",
        currency="XTS",
        unknown_value_band="high",
        bands=[
            Band("low", Decimal("0"), Decimal("5000"), 0.55, 0.45, 0.40),
            Band("high", Decimal("5000"), None, 0.90, 0.85, 0.80),
        ],
    )


def _item(description="aceite", value="100"):
    return Item(
        invoice_id="INV-1",
        line_no=1,
        description=description,
        line_value=Decimal(value),
        currency="XTS",
        context={},
    )


def _tier1(category="alimentos", confidence=0.80):
    return ScriptedClassifier(
        name="tier1",
        version="tier1-1",
        taxonomy_version="v1",
        mapping={"aceite": [Prediction(category, confidence)]},
    )


def _build_with_mode(cache, mode):
    return build_item_classifier(
        cache=cache,
        taxonomy_version="v1",
        policy=_policy(),
        cache_mode=mode,
        tiers=default_tiers(
            _tier1(),
            ScriptedClassifier("tier2", "tier2-1", "v1", {}),
        ),
    )


def _seed(cache):
    cache.put(
        "aceite",
        CachedResult(
            category="servicios",
            confidence=0.95,
            source_tier="tier1",
            model_versions={"tier1": "older-model"},
            taxonomy_version="v1",
        ),
        normalization=_NORM,
    )


def test_read_write_is_the_default_and_both_halves_are_live():
    cache = InMemoryCache()
    classifier = build_item_classifier(
        cache=cache,
        taxonomy_version="v1",
        policy=_policy(),
        tiers=default_tiers(_tier1(), ScriptedClassifier("tier2", "tier2-1", "v1", {})),
    )

    first = classifier.classify(_item())
    second = classifier.classify(_item())

    assert first.final_source == "tier1"
    assert second.final_source == "cache"


def test_off_neither_serves_a_hit_nor_stores_one():
    cache = InMemoryCache()
    _seed(cache)

    result = _build_with_mode(cache, CacheMode.OFF).classify(_item())

    assert result.final_source == "tier1"
    assert result.final_category == "alimentos"
    assert cache.lookup("aceite", normalization=_NORM).category == "servicios"
    assert len(cache) == 1


def test_read_only_serves_a_hit_but_stores_nothing_new():
    cache = InMemoryCache()
    classifier = _build_with_mode(cache, CacheMode.READ_ONLY)

    fresh = classifier.classify(_item())

    assert fresh.final_source == "tier1"
    assert len(cache) == 0

    _seed(cache)
    served = classifier.classify(_item())

    assert served.final_source == "cache"
    assert served.final_category == "servicios"


def test_write_only_ignores_a_stored_hit_and_refills_it():
    cache = InMemoryCache()
    _seed(cache)

    result = _build_with_mode(cache, CacheMode.WRITE_ONLY).classify(_item())

    assert result.final_source == "tier1"
    entry = cache.lookup("aceite", normalization=_NORM)
    assert entry.category == "alimentos"
    assert entry.model_versions == {"tier1": "tier1-1"}


@pytest.mark.parametrize("mode", list(CacheMode))
def test_the_numeric_short_circuit_is_unaffected_by_the_mode(mode):
    result = _build_with_mode(InMemoryCache(), mode).classify(_item(description="12345"))

    assert result.state is ItemState.UNCLASSIFIABLE_NUMERIC


@pytest.mark.parametrize(
    "mode,reads,writes",
    [
        (CacheMode.READ_WRITE, True, True),
        (CacheMode.READ_ONLY, True, False),
        (CacheMode.WRITE_ONLY, False, True),
        (CacheMode.OFF, False, False),
    ],
)
def test_each_mode_names_its_two_decisions(mode, reads, writes):
    assert (mode.reads, mode.writes) == (reads, writes)
    assert len(CacheMode) == 4, "a new mode needs its own reads/writes row here"


def test_write_reports_what_it_decided_and_stamps_the_injected_clock():
    fixed = datetime(2026, 8, 17, 12, 0, tzinfo=UTC)
    cache = InMemoryCache()
    classifier = build_item_classifier(
        cache=cache,
        taxonomy_version="v1",
        policy=_policy(),
        tiers=default_tiers(_tier1(), ScriptedClassifier("tier2", "tier2-1", "v1", {})),
    )
    layer = CacheLayer(cache, now=lambda: fixed, normalization=_NORM)
    ctx = ClassifyContext(
        item=_item(),
        thresholds=classifier.resolve_thresholds(_item()),
        normalized="aceite",
        taxonomy_version="v1",
    )
    attempt = Attempt(ctx=ctx)

    assert layer.write(attempt, attempt.exhausted(deferred=False)) is False
    assert len(cache) == 0

    accepted = attempt.accepted(
        tier="tier1",
        prediction=Prediction("alimentos", 0.80),
        cacheable=True,
        context={},
        consumes_context_keys=(),
    )

    assert layer.write(attempt, accepted) is True
    assert cache.lookup("aceite", normalization=_NORM).cached_at == fixed


def _ctx(item=None, *, normalized="aceite"):
    item = item or _item()
    classifier = build_item_classifier(
        cache=InMemoryCache(),
        taxonomy_version="v1",
        policy=_policy(),
        tiers=default_tiers(_tier1(), ScriptedClassifier("tier2", "tier2-1", "v1", {})),
    )
    return ClassifyContext(
        item=item,
        thresholds=classifier.resolve_thresholds(item),
        normalized=normalized,
        taxonomy_version="v1",
    )


def test_the_cache_layer_counts_why_a_lookup_did_not_serve():
    cache = InMemoryCache()
    layer = CacheLayer(cache, normalization=_NORM)
    ctx = _ctx(_item(value="900000"))
    cache.put(
        "aceite",
        CachedResult(
            category="alimentos",
            confidence=0.60,
            source_tier="tier1",
            taxonomy_version="v1",
            model_versions={},
        ),
        normalization=_NORM,
    )

    assert layer.read(ctx) is None
    assert layer.counters.lookups == 1
    assert layer.counters.hits == 1
    assert layer.counters.admitted == 0
    assert layer.counters.rejected_weak == 1
    assert layer.counters.rejected_context == 0


def test_the_cache_layer_counts_a_context_rejection_apart_from_a_weak_one():
    cache = InMemoryCache()
    layer = CacheLayer(cache, normalization=_NORM)
    ctx = _ctx(_item())
    cache.put(
        "aceite",
        CachedResult(
            category="alimentos",
            confidence=0.99,
            source_tier="tier1",
            context_fingerprint="produced-elsewhere",
            context_keys=("region",),
            taxonomy_version="v1",
            model_versions={},
        ),
        normalization=_NORM,
    )

    assert layer.read(ctx) is None
    assert layer.counters.hits == 1
    assert layer.counters.rejected_context == 1
    assert layer.counters.rejected_weak == 0


def test_the_cache_layer_counts_an_admitted_entry():
    cache = InMemoryCache()
    layer = CacheLayer(cache, normalization=_NORM)
    _seed(cache)

    assert layer.read(_ctx()) is not None
    assert layer.counters.lookups == 1
    assert layer.counters.hits == 1
    assert layer.counters.admitted == 1
    assert layer.counters.rejected_weak == 0
    assert layer.counters.rejected_context == 0


def test_the_cache_layer_counts_a_miss_apart_from_a_rejection():
    layer = CacheLayer(InMemoryCache(), normalization=_NORM)

    assert layer.read(_ctx(normalized="nada")) is None
    assert layer.counters.lookups == 1
    assert layer.counters.hits == 0
    assert layer.counters.rejected_weak == 0


def test_a_cache_with_reads_disabled_reports_no_lookups():
    layer = CacheLayer(InMemoryCache(), mode=CacheMode.WRITE_ONLY, normalization=_NORM)

    assert layer.read(_ctx()) is None
    assert layer.counters.lookups == 0


def test_the_counters_carry_every_field_into_their_payload():
    counters = CacheCounters(lookups=7, hits=5, admitted=3, rejected_weak=1, rejected_context=1)

    assert counters.as_payload() == {
        "lookups": 7,
        "hits": 5,
        "admitted": 3,
        "rejected_weak": 1,
        "rejected_context": 1,
    }
