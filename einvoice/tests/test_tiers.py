import inspect
from decimal import Decimal

import pytest

from einvoice import tiers
from einvoice.cache import InMemoryCache
from einvoice.cascade import ItemClassifier, build_item_classifier
from einvoice.classifiers import ScriptedClassifier
from einvoice.normalize import DEFAULT_NORMALIZATION as _DEFAULT_NORMALIZATION
from einvoice.normalize import behaviour_fingerprint as _behaviour_fingerprint
from einvoice.tiers import TierSpec, default_tiers
from einvoice.types import ABSTAINED, Item, ItemState, Prediction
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


def _clf(name, mapping):
    return ScriptedClassifier(name, f"{name}-1", "v1", mapping)


def _item(description="aceite", value="100"):
    return Item(
        invoice_id="INV-1",
        line_no=1,
        description=description,
        line_value=Decimal(value),
        currency="XTS",
    )


def test_tier_spec_rejects_an_unknown_threshold_name():
    with pytest.raises(ValueError, match="unknown threshold"):
        TierSpec(name="tier9", classifier=_clf("x", {}), threshold="tau9")


@pytest.mark.parametrize("name", ["tau1", "tau2", "tau3"])
def test_tier_spec_accepts_each_known_threshold(name):
    assert TierSpec(name="t", classifier=_clf("x", {}), threshold=name).threshold == name


def test_tier_spec_threshold_is_a_name_not_a_callable():
    spec = TierSpec(name="tier2", classifier=_clf("x", {}), threshold="tau2")

    assert isinstance(spec.threshold, str)
    assert "tau2" in repr(spec)


def test_tier_spec_resolves_its_floor_from_the_thresholds():
    spec = TierSpec(name="tier2", classifier=_clf("x", {}), threshold="tau2")
    thresholds = build_item_classifier(
        cache=InMemoryCache(),
        taxonomy_version="v1",
        policy=_policy(),
        tiers=default_tiers(_clf("a", {}), _clf("b", {})),
    ).resolve_thresholds(_item())

    assert spec.floor(thresholds) == thresholds.tau2


def test_default_tiers_omits_tier3_when_absent():
    specs = default_tiers(_clf("a", {}), _clf("b", {}))

    assert [s.name for s in specs] == ["tier1", "tier2"]


def test_default_tiers_marks_tier3_as_receiving_candidates():
    specs = default_tiers(_clf("a", {}), _clf("b", {}), _clf("c", {}))

    assert specs[2].receives_candidates is True
    assert specs[0].receives_candidates is False


@pytest.mark.parametrize("winner", ["tier1", "tier2", "tier3", "tier4"])
def test_an_acceptance_from_any_tier_is_written_to_the_cache(winner):
    cache = InMemoryCache()
    hit = {"aceite": [Prediction("alimentos", 0.99)]}
    miss = {}
    names = ["tier1", "tier2", "tier3", "tier4"]
    thresholds = ["tau1", "tau2", "tau3", "tau3"]
    specs = [
        TierSpec(
            name=name,
            classifier=_clf(name, hit if name == winner else miss),
            threshold=threshold,
        )
        for name, threshold in zip(names, thresholds)
    ]

    classifier = build_item_classifier(
        cache=cache, taxonomy_version="v1", policy=_policy(), tiers=specs
    )
    result = classifier.classify(_item())

    assert result.final_source == winner
    assert cache.lookup("aceite", normalization=_NORM).category == "alimentos"


def test_a_non_cacheable_tier_is_not_written_to_the_cache():
    cache = InMemoryCache()
    spec = TierSpec(
        name="tier1",
        classifier=_clf("t1", {"aceite": [Prediction("alimentos", 0.99)]}),
        threshold="tau1",
        cacheable=False,
    )
    classifier = build_item_classifier(
        cache=cache, taxonomy_version="v1", policy=_policy(), tiers=[spec]
    )

    result = classifier.classify(_item())

    assert result.state is ItemState.DONE
    assert len(cache) == 0


def test_builder_requires_a_policy_or_a_resolver():
    with pytest.raises(ValueError, match=r"policy=|resolve_thresholds="):
        build_item_classifier(cache=InMemoryCache(), taxonomy_version="v1", tiers=[])


def test_builder_rejects_an_empty_tier_list():
    with pytest.raises(ValueError, match="tiers must not be empty"):
        build_item_classifier(
            cache=InMemoryCache(), taxonomy_version="v1", policy=_policy(), tiers=[]
        )


def test_an_injected_resolver_replaces_the_amount_based_default():
    sentinel_calls = []

    def resolver(item):
        sentinel_calls.append(item)
        return build_item_classifier(
            cache=InMemoryCache(),
            taxonomy_version="v1",
            policy=_policy(),
            tiers=default_tiers(_clf("a", {}), _clf("b", {})),
        ).resolve_thresholds(item)

    classifier = build_item_classifier(
        cache=InMemoryCache(),
        taxonomy_version="v1",
        resolve_thresholds=resolver,
        tiers=default_tiers(_clf("a", {}), _clf("b", {})),
    )
    classifier.classify(_item())

    assert len(sentinel_calls) == 1


def test_classifier_is_reusable_across_items():
    classifier = build_item_classifier(
        cache=InMemoryCache(),
        taxonomy_version="v1",
        policy=_policy(),
        tiers=default_tiers(
            _clf("t1", {"aceite": [Prediction("alimentos", 0.99)]}), _clf("t2", {})
        ),
    )

    first = classifier.classify(_item())
    second = classifier.classify(_item(description="aceite"))

    assert first.final_source == "tier1"
    assert second.final_source == "cache"


def test_deferral_is_inferred_when_no_tier_uses_tau3():
    classifier = build_item_classifier(
        cache=InMemoryCache(),
        taxonomy_version="v1",
        policy=_policy(),
        tiers=default_tiers(_clf("t1", {}), _clf("t2", {})),
    )

    assert classifier.classify(_item()).state is ItemState.AWAITING_TIER3


def test_deferral_can_be_overridden_explicitly():
    classifier = build_item_classifier(
        cache=InMemoryCache(),
        taxonomy_version="v1",
        policy=_policy(),
        tiers=default_tiers(_clf("t1", {}), _clf("t2", {})),
        defer_when_exhausted=False,
    )

    assert classifier.classify(_item()).state is ItemState.LOW_CONFIDENCE


def test_classify_is_a_delegation_rather_than_a_second_implementation():
    source = inspect.getsource(ItemClassifier.classify)

    assert len(source.strip().splitlines()) <= 10
    assert "classify_many" in source


def test_the_cascade_builds_no_results_inline():
    for owner, name in (
        (ItemClassifier, "classify"),
        (ItemClassifier, "classify_many"),
        (ItemClassifier, "_classify_chunk"),
        (ItemClassifier, "_run_round"),
        (tiers, "run_tiers"),
        (tiers, "_run_tier"),
    ):
        source = inspect.getsource(getattr(owner, name))

        assert "ClassificationResult(" not in source, (
            f"{name} builds a result inline; `Attempt` is where results are made"
        )


class _RecordingClassifier:
    taxonomy_version = "v1"
    consumes_context_keys = ()

    def __init__(self, name, mapping, *, batching=True):
        self.name = name
        self.version = f"{name}-1"
        self.supports_batching = batching
        self.batches = []
        self._mapping = dict(mapping)

    def classify(self, text, context):
        return list(self._mapping.get(text, []))

    def classify_batch(self, items):
        self.batches.append([text for text, _ in items])
        return [self.classify(text, context) for text, context in items]


def _items(*descriptions, value="100"):
    return [
        Item(
            invoice_id="INV-1",
            line_no=number,
            description=description,
            line_value=Decimal(value),
            currency="XTS",
        )
        for number, description in enumerate(descriptions, start=1)
    ]


def _batched(tier1, tier2=None, **kwargs):
    return build_item_classifier(
        cache=InMemoryCache(),
        taxonomy_version="v1",
        policy=_policy(),
        tiers=default_tiers(tier1, tier2 or _clf("tier2", {})),
        **kwargs,
    )


def test_a_tier_is_asked_once_for_a_whole_chunk():
    tier1 = _RecordingClassifier("tier1", {"a": [Prediction("alimentos", 0.99)]})

    list(_batched(tier1).classify_many(_items("a", "b", "c")))

    assert tier1.batches == [["a", "b", "c"]]


def test_a_later_tier_is_asked_only_about_what_the_earlier_ones_left():
    tier1 = _RecordingClassifier("tier1", {"a": [Prediction("alimentos", 0.99)]})
    tier2 = _RecordingClassifier("tier2", {"b": [Prediction("alimentos", 0.99)]})

    list(_batched(tier1, tier2).classify_many(_items("a", "b", "c")))

    assert tier1.batches == [["a", "b", "c"]]
    assert tier2.batches == [["b", "c"]]


def test_a_tier_nobody_reaches_is_not_asked_at_all():
    accepted = [Prediction("alimentos", 0.99)]
    tier1 = _RecordingClassifier("tier1", {"a": accepted, "b": accepted})
    tier2 = _RecordingClassifier("tier2", {})

    list(_batched(tier1, tier2).classify_many(_items("a", "b")))

    assert tier2.batches == []


def test_a_tier_that_declares_it_does_not_batch_is_asked_one_item_at_a_time():
    tier1 = _RecordingClassifier("tier1", {}, batching=False)

    list(_batched(tier1).classify_many(_items("a", "b", "c")))

    assert tier1.batches == [["a"], ["b"], ["c"]]


class _PoisonedClassifier:
    name = "poison"
    version = "poison-1"
    taxonomy_version = "v1"
    supports_batching = True
    consumes_context_keys = ()

    def __init__(self, bad):
        self._bad = bad
        self.calls = 0

    def classify(self, text, context):
        if text == self._bad:
            raise RuntimeError("row exploded")
        return [Prediction("alimentos", 0.99)]

    def classify_batch(self, items):
        self.calls += 1
        return [self.classify(text, context) for text, context in items]


def test_one_bad_row_fails_alone_and_the_rest_of_its_chunk_is_answered():
    tier1 = _PoisonedClassifier("b")

    results = list(_batched(tier1).classify_many(_items("a", "b", "c")))

    assert [r.state for r in results] == [ItemState.DONE, ItemState.FAILED, ItemState.DONE]
    assert "row exploded" in results[1].error
    assert tier1.calls == 4


class _ShortAnsweringClassifier:
    name = "short"
    version = "short-1"
    taxonomy_version = "v1"
    supports_batching = True
    consumes_context_keys = ()

    def classify_batch(self, items):
        return [[Prediction("alimentos", 0.99)] for text, _ in items if not text.startswith("skip")]

    def classify(self, text, context):
        return self.classify_batch([(text, {})])[0]


def test_a_short_answer_fails_the_skipped_item_rather_than_shifting_the_rest():
    results = list(_batched(_ShortAnsweringClassifier()).classify_many(_items("a", "skip-me", "c")))

    assert [r.state for r in results] == [ItemState.DONE, ItemState.FAILED, ItemState.DONE]
    assert "answered 0 of 1 items" in results[1].error
    assert results[0].final_category == "alimentos"
    assert results[2].final_category == "alimentos"


class _UnavailableClassifier:
    name = "unavailable"
    version = "unavailable-1"
    taxonomy_version = "v1"
    supports_batching = True
    consumes_context_keys = ()

    def __init__(self):
        self.calls = 0

    def classify(self, text, context):
        return self.classify_batch([(text, context)])[0]

    def classify_batch(self, items):
        self.calls += 1
        raise tiers.TierUnavailable("the deployment answered 503")


@pytest.mark.parametrize("descriptions", [("a",), ("a", "b", "c")])
def test_an_unavailable_tier_escapes_the_cascade_after_one_call(descriptions):
    tier1 = _UnavailableClassifier()
    results = []

    with pytest.raises(tiers.TierUnavailable, match="answered 503"):
        results.extend(_batched(tier1).classify_many(_items(*descriptions)))

    assert tier1.calls == 1
    assert not [r for r in results if r.state is ItemState.FAILED]


def test_prior_predictions_reach_a_tier_that_receives_candidates():
    seen = []

    class _Tier3(_RecordingClassifier):
        def classify_batch(self, items):
            seen.extend(context[tiers.TIER1_CANDIDATES_KEY] for _, context in items)
            return super().classify_batch(items)

    tier3 = _Tier3("tier3", {"a": [Prediction("alimentos", 0.99)]})
    clf = build_item_classifier(
        cache=InMemoryCache(),
        taxonomy_version="v1",
        policy=_policy(),
        tiers=(
            TierSpec(name="tier3", classifier=tier3, threshold="tau3", receives_candidates=True),
        ),
    )
    item = _item("a")
    stored = [Prediction("alimentos", 0.42)]

    [result] = clf.classify_many([item], prior={(item.invoice_id, item.line_no): {"tier1": stored}})

    assert seen == [stored]
    assert result.state is ItemState.DONE
    assert set(result.tier_predictions) == {"tier3"}, "a seeded tier is not recorded again"


def test_a_seeded_tier_that_runs_again_is_recorded():
    tier1 = _RecordingClassifier("tier1", {"a": [Prediction("alimentos", 0.99)]})
    item = _item("a")

    [result] = _batched(tier1).classify_many(
        [item], prior={(item.invoice_id, item.line_no): {"tier1": [Prediction("bebidas", 0.1)]}}
    )

    assert result.tier_predictions["tier1"] == [Prediction("alimentos", 0.99)]


def test_an_abstention_is_never_admitted_even_where_tau3_is_zero():
    zero = ThresholdPolicy(
        version="v0",
        currency="XTS",
        unknown_value_band="any",
        bands=[Band("any", Decimal("0"), None, 0.0, 0.0, 0.0)],
    )
    cache = InMemoryCache()
    abstaining = _clf("t3", {"aceite": [Prediction(ABSTAINED, 0.0)]})
    classifier = build_item_classifier(
        cache=cache,
        taxonomy_version="v1",
        policy=zero,
        tiers=(TierSpec(name="tier3", classifier=abstaining, threshold="tau3"),),
    )

    [result] = classifier.classify_many([_item()])

    assert result.state is ItemState.LOW_CONFIDENCE
    assert result.final_category is None
    assert result.tier_predictions["tier3"] == [Prediction(ABSTAINED, 0.0)]
    assert len(cache) == 0
