from dataclasses import replace
from decimal import Decimal

import pytest

from einvoice.adapters.postgres.cache import PostgresCache
from einvoice.cache import CachedResult, InMemoryCache
from einvoice.cascade import CacheMode, build_item_classifier
from einvoice.classifiers import ScriptedClassifier, StubClassifier
from einvoice.intake import IntakeMatch, parse_intake_rules
from einvoice.normalize import DEFAULT_NORMALIZATION
from einvoice.normalize import DEFAULT_NORMALIZATION as _DEFAULT_NORMALIZATION
from einvoice.normalize import behaviour_fingerprint as _behaviour_fingerprint
from einvoice.normalize import normalize as normalize_text
from einvoice.ports import StoreUnavailable
from einvoice.tiers import TIER1_CANDIDATES_KEY, TIER2_CANDIDATES_KEY, default_tiers
from einvoice.types import Item, ItemState, Prediction
from taxonomy.schema import Category, Taxonomy
from thresholds.routing import resolve_thresholds
from thresholds.schema import Band, ThresholdPolicy

_NORM = _behaviour_fingerprint(_DEFAULT_NORMALIZATION)

CATEGORIES = ["alimentos", "material_mineral", "servicios", "joyeria"]


def _band(band_id, lo, hi, t1, t2, t3):
    return Band(
        band_id=band_id,
        min_value=Decimal(str(lo)),
        max_value=None if hi is None else Decimal(str(hi)),
        tau1=t1,
        tau2=t2,
        tau3=t3,
    )


def _policy():
    return ThresholdPolicy(
        version="v1",
        currency="XTS",
        unknown_value_band="critical",
        bands=[
            _band("low", 0, 5000, 0.55, 0.45, 0.40),
            _band("critical", 5000, None, 0.90, 0.85, 0.80),
        ],
    )


def _item(description="aceite de oliva", value="100", **overrides):
    defaults = {
        "invoice_id": "INV-1",
        "line_no": 1,
        "description": description,
        "line_value": None if value is None else Decimal(value),
        "currency": "XTS",
        "context": {},
    }
    return Item(**{**defaults, **overrides})


def _scripted(name, mapping, consumes=()):
    return ScriptedClassifier(
        name=name,
        version=f"{name}-1",
        taxonomy_version="v1",
        mapping=mapping,
        consumes_context_keys=consumes,
    )


def _build(tier1, tier2=None, tier3=None, cache=None, policy=None, **kwargs):
    return build_item_classifier(
        cache=cache if cache is not None else InMemoryCache(),
        taxonomy_version="v1",
        policy=policy or _policy(),
        tiers=default_tiers(tier1, tier2 or _scripted("tier2", {}), tier3),
        **kwargs,
    )


def _run(item, tier1, tier2=None, tier3=None, cache=None, policy=None):
    return _build(tier1, tier2, tier3, cache, policy).classify(item)


def test_thresholds_are_resolved_from_line_value():
    result = _run(_item(value="100"), _scripted("tier1", {}))

    assert result.thresholds.band_id == "low"


def test_unknown_value_resolves_to_the_strictest_band():
    result = _run(_item(value=None), _scripted("tier1", {}))

    assert result.thresholds.band_id == "critical"


@pytest.mark.parametrize("description", ["12345", "", "   ", "1.234,56"])
def test_numeric_only_items_short_circuit(description):
    cache = InMemoryCache()
    tier1 = _scripted("tier1", {description: [Prediction("alimentos", 0.99)]})

    result = _run(_item(description=description), tier1, cache=cache)

    assert result.state is ItemState.UNCLASSIFIABLE_NUMERIC
    assert result.final_category is None
    assert result.tier_predictions == {}
    assert len(cache) == 0


COMMISSION = "Comision Afiliados 000001234567890 Fecha:2026/03/11"
COMMISSION_AGAIN = "COMISION  afiliados 000001234567890 Fecha:2026/03/11"
TRN_ACH = "Trn_ACH  Afiliados 000001234567891 Fecha:2025/06/17"


FAMILY_MATCH = {"comision": r"^comision\b", "trn_ach": r"^trn.?ach\b"}


def _family(name, category="servicios"):
    return {"name": name, "match": FAMILY_MATCH[name], "category": category}


def _rules(**families):
    families = families or {"comision": "servicios", "trn_ach": "servicios"}
    return parse_intake_rules(
        {
            "version": "v1",
            "taxonomy_version": "v1",
            "patterns": [_family(name, category) for name, category in families.items()],
        },
        taxonomy=Taxonomy(
            version="v1",
            categories=[Category(id=c, name=c, description=c) for c in CATEGORIES],
        ),
    )


class _MatchEverything:
    lineage = "everything-1"

    def __init__(self):
        self.seen = []

    def match(self, raw_description):
        self.seen.append(raw_description)
        return IntakeMatch("comision", "servicios")


class _ExplodingTier:
    name = "tier1"
    version = "tier1-1"
    taxonomy_version = "v1"
    supports_batching = True
    consumes_context_keys = ()

    def classify(self, text, context):
        raise AssertionError(f"a tier was asked about {text!r}")

    def classify_batch(self, texts, contexts):
        raise AssertionError(f"a tier was asked about {list(texts)!r}")


def test_a_rule_match_is_answered_without_the_cache_or_any_tier():
    cache = InMemoryCache()
    key = normalize_text(COMMISSION, DEFAULT_NORMALIZATION)
    cache.put(
        key,
        CachedResult(category="joyeria", confidence=0.99, source_tier="tier1"),
        normalization=_NORM,
    )
    rules = _rules()
    clf = _build(_ExplodingTier(), tier2=_ExplodingTier(), cache=cache, intake_rules=rules)

    result = clf.classify(_item(description=COMMISSION, value="800000"))

    assert result.state is ItemState.DONE
    assert result.final_source == "intake_rule"
    assert result.final_category == "servicios"
    assert result.final_confidence == 1.0
    assert result.model_versions == {"intake_rule": rules.lineage}
    assert result.tier_predictions == {}
    assert result.thresholds.band_id == "critical"
    assert clf.cache.counters.lookups == 0
    assert len(cache) == 1 and cache.lookup(key, normalization=_NORM).category == "joyeria"


def test_a_rule_match_writes_nothing_to_the_cache():
    cache = InMemoryCache()

    _build(_ExplodingTier(), cache=cache, intake_rules=_rules()).classify(
        _item(description=COMMISSION)
    )

    assert len(cache) == 0


def test_the_numeric_short_circuit_still_comes_first():
    rules = _MatchEverything()

    result = _build(_ExplodingTier(), intake_rules=rules).classify(_item(description="12345"))

    assert result.state is ItemState.UNCLASSIFIABLE_NUMERIC
    assert rules.seen == []


def test_rules_are_matched_on_the_raw_description():
    rules = _MatchEverything()

    _build(_ExplodingTier(), intake_rules=rules).classify(
        _item(description="  Comisión   Afiliados  ")
    )

    assert rules.seen == ["  Comisión   Afiliados  "]


def test_a_description_no_rule_names_goes_on_to_the_cache_and_tiers():
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.80)]})

    result = _build(tier1, intake_rules=_rules()).classify(_item())

    assert result.final_source == "tier1"
    assert result.model_versions == {"tier1": "tier1-1"}


def _out_of_scope_rules():
    return parse_intake_rules(
        {
            "version": "v1",
            "taxonomy_version": "v1",
            "patterns": [
                _family("comision"),
                {"name": "oils", "match": r"^aceite", "out_of_scope": "not_goods_or_services"},
            ],
        },
        taxonomy=Taxonomy(
            version="v1",
            categories=[Category(id=c, name=c, description=c) for c in CATEGORIES],
        ),
    )


def test_an_out_of_scope_intake_match_ends_the_item_before_the_cache_and_tiers():
    cache = InMemoryCache()
    key = normalize_text("aceite de oliva", DEFAULT_NORMALIZATION)
    cache.put(
        key,
        CachedResult(category="alimentos", confidence=0.99, source_tier="tier1"),
        normalization=_NORM,
    )
    rules = _out_of_scope_rules()
    clf = _build(_ExplodingTier(), tier2=_ExplodingTier(), cache=cache, intake_rules=rules)

    result = clf.classify(_item())

    assert result.state is ItemState.OUT_OF_SCOPE
    assert result.final_source == "intake_rule"
    assert result.final_category is None
    assert result.final_confidence is None
    assert result.out_of_scope_reason == "not_goods_or_services"
    assert result.intake_rule == "oils"
    assert result.model_versions == {"intake_rule": rules.lineage}
    assert result.tier_predictions == {}
    assert clf.cache.counters.lookups == 0
    assert len(cache) == 1


@pytest.mark.parametrize("mode", [m for m in CacheMode if m.writes])
def test_an_out_of_scope_match_writes_nothing_to_the_cache(mode):
    cache = InMemoryCache()

    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.99)]})

    _build(tier1, cache=cache, cache_mode=mode, intake_rules=_out_of_scope_rules()).classify(
        _item()
    )

    assert len(cache) == 0


def test_a_numeric_line_an_out_of_scope_pattern_would_match_stays_numeric():
    rules = parse_intake_rules(
        {
            "version": "v1",
            "taxonomy_version": "v1",
            "patterns": [
                _family("comision"),
                {"name": "digits", "match": r"^\d+$", "out_of_scope": "insufficient_information"},
            ],
        },
        taxonomy=Taxonomy(
            version="v1",
            categories=[Category(id=c, name=c, description=c) for c in CATEGORIES],
        ),
    )

    result = _build(_ExplodingTier(), intake_rules=rules).classify(_item(description="12345"))

    assert result.state is ItemState.UNCLASSIFIABLE_NUMERIC
    assert result.out_of_scope_reason is None


def test_a_category_rule_match_records_the_rule_that_matched():
    result = _build(_ExplodingTier(), intake_rules=_rules()).classify(_item(description=COMMISSION))

    assert result.intake_rule == "comision"
    assert result.out_of_scope_reason is None


def test_with_no_rules_configured_a_template_is_classified_as_before():
    key = normalize_text(COMMISSION, DEFAULT_NORMALIZATION)
    tier1 = _scripted("tier1", {key: [Prediction("alimentos", 0.80)]})

    result = _build(tier1).classify(_item(description=COMMISSION))

    assert result.final_source == "tier1"
    assert result.final_category == "alimentos"


def test_tier1_accepts_when_it_clears_tau1():
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.80)]})

    result = _run(_item(), tier1)

    assert result.state is ItemState.DONE
    assert result.final_source == "tier1"
    assert result.final_category == "alimentos"
    assert result.model_versions == {"tier1": "tier1-1"}


def test_escalates_to_tier2_when_tier1_is_short():
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.30)]})
    tier2 = _scripted("tier2", {"aceite de oliva": [Prediction("joyeria", 0.60)]})

    result = _run(_item(), tier1, tier2=tier2)

    assert result.final_source == "tier2"
    assert result.final_category == "joyeria"
    assert set(result.tier_predictions) == {"tier1", "tier2"}


def test_escalates_to_tier3_when_tier2_is_short():
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.10)]})
    tier2 = _scripted("tier2", {"aceite de oliva": [Prediction("joyeria", 0.20)]})
    tier3 = _scripted("tier3", {"aceite de oliva": [Prediction("servicios", 0.70)]})

    result = _run(_item(), tier1, tier2=tier2, tier3=tier3)

    assert result.final_source == "tier3"
    assert result.state is ItemState.DONE
    assert set(result.tier_predictions) == {"tier1", "tier2", "tier3"}


def test_low_confidence_when_every_tier_falls_short():
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.10)]})
    tier2 = _scripted("tier2", {"aceite de oliva": [Prediction("joyeria", 0.10)]})
    tier3 = _scripted("tier3", {"aceite de oliva": [Prediction("servicios", 0.10)]})

    result = _run(_item(), tier1, tier2=tier2, tier3=tier3)

    assert result.state is ItemState.LOW_CONFIDENCE
    assert result.final_category is None


def test_absent_tier3_defers_rather_than_failing():
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.10)]})

    result = _run(_item(), tier1, tier3=None)

    assert result.state is ItemState.AWAITING_TIER3
    assert result.final_category is None


def test_a_declining_tier_escalates():
    tier2 = _scripted("tier2", {"aceite de oliva": [Prediction("joyeria", 0.99)]})

    result = _run(_item(), _scripted("tier1", {}), tier2=tier2)

    assert result.final_source == "tier2"


def test_an_accepted_result_is_cached():
    cache = InMemoryCache()
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.80)]})

    _run(_item(), tier1, cache=cache)

    entry = cache.lookup("aceite de oliva", normalization=_NORM)
    assert entry.category == "alimentos"
    assert entry.source_tier == "tier1"
    assert entry.context_fingerprint is None


def test_low_confidence_results_are_never_cached():
    cache = InMemoryCache()
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.10)]})
    tier2 = _scripted("tier2", {"aceite de oliva": [Prediction("joyeria", 0.10)]})
    tier3 = _scripted("tier3", {"aceite de oliva": [Prediction("servicios", 0.10)]})

    _run(_item(), tier1, tier2=tier2, tier3=tier3, cache=cache)

    assert len(cache) == 0


def test_an_entry_written_under_another_normalization_is_not_served():
    from einvoice.normalize import AGGRESSIVE, CONSERVATIVE

    cache = InMemoryCache()
    first = _scripted("tier1", {"aceite oliva": [Prediction("alimentos", 0.80)]})
    second = _scripted("tier1", {"aceite oliva": [Prediction("joyeria", 0.80)]})
    item = _item(description="ACEITE OLIVA")
    assert CONSERVATIVE.apply(item.description) == AGGRESSIVE.apply(item.description)

    _build(first, cache=cache, normalization=CONSERVATIVE).classify(item)
    result = _build(second, cache=cache, normalization=AGGRESSIVE).classify(item)

    assert result.final_source == "tier1"
    assert result.final_category == "joyeria"
    assert len(cache) == 2


def test_a_second_identical_item_is_served_from_cache():
    cache = InMemoryCache()
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.80)]})

    _run(_item(), tier1, cache=cache)
    second = _run(_item(), tier1, cache=cache)

    assert second.final_source == "cache"
    assert second.state is ItemState.DONE
    assert second.final_category == "alimentos"


def test_a_cache_hit_preserves_the_original_lineage():
    cache = InMemoryCache()
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.80)]})

    _run(_item(), tier1, cache=cache)
    second = _run(_item(), tier1, cache=cache)

    assert second.model_versions == {"tier1": "tier1-1"}


def test_a_cache_hit_names_the_tier_that_wrote_its_entry():
    cache = InMemoryCache()
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.10)]})
    tier2 = _scripted("tier2", {"aceite de oliva": [Prediction("alimentos", 0.90)]})

    first = _run(_item(), tier1, tier2=tier2, cache=cache)
    second = _run(_item(), tier1, tier2=tier2, cache=cache)

    assert (first.final_source, first.cache_source_tier) == ("tier2", None)
    assert (second.final_source, second.cache_source_tier) == ("cache", "tier2")


@pytest.mark.parametrize("description", ["  ACEITE   de Oliva ", "12345", "aceite de oliva"])
def test_every_result_carries_the_text_the_cascade_keyed_on(description):
    cache = InMemoryCache()
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.80)]})
    _run(_item(), tier1, cache=cache)

    result = _run(_item(description=description), tier1, cache=cache)

    assert result.normalized == normalize_text(description, DEFAULT_NORMALIZATION)


def test_normalization_is_applied_before_the_cache_key():
    cache = InMemoryCache()
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.80)]})

    _run(_item(description="  ACEITE   DE   OLIVA  "), tier1, cache=cache)

    assert cache.lookup("aceite de oliva", normalization=_NORM) is not None


def test_a_weak_cached_answer_is_refused_for_a_high_value_item():
    cache = InMemoryCache()
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.62)]})
    tier2 = _scripted("tier2", {"aceite de oliva": [Prediction("joyeria", 0.95)]})

    cheap = _run(_item(value="100"), tier1, tier2=tier2, cache=cache)
    assert cheap.final_source == "tier1"
    assert cache.lookup("aceite de oliva", normalization=_NORM).confidence == 0.62

    expensive = _run(_item(value="800000"), tier1, tier2=tier2, cache=cache)

    assert expensive.thresholds.band_id == "critical"
    assert expensive.final_source == "tier2"
    assert expensive.final_category == "joyeria"
    upgraded = cache.lookup("aceite de oliva", normalization=_NORM)
    assert upgraded.confidence == 0.95
    assert upgraded.source_tier == "tier2"


def test_the_upgraded_entry_then_serves_the_cheap_item_too():
    cache = InMemoryCache()
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.62)]})
    tier2 = _scripted("tier2", {"aceite de oliva": [Prediction("joyeria", 0.95)]})

    _run(_item(value="100"), tier1, tier2=tier2, cache=cache)
    _run(_item(value="800000"), tier1, tier2=tier2, cache=cache)
    again = _run(_item(value="100"), tier1, tier2=tier2, cache=cache)

    assert again.final_source == "cache"
    assert again.final_category == "joyeria"


def test_a_context_dependent_answer_is_refused_for_different_context():
    cache = InMemoryCache()
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.10)]})
    tier2 = _scripted("tier2", {"aceite de oliva": [Prediction("joyeria", 0.10)]})
    tier3 = _scripted(
        "tier3",
        {"aceite de oliva": [Prediction("servicios", 0.95)]},
        consumes=("seller_activity_code",),
    )

    first = _run(
        _item(context={"seller_activity_code": "4711"}),
        tier1,
        tier2=tier2,
        tier3=tier3,
        cache=cache,
    )
    assert first.final_source == "tier3"
    assert cache.lookup("aceite de oliva", normalization=_NORM).context_fingerprint is not None

    second = _run(
        _item(context={"seller_activity_code": "5610"}),
        tier1,
        tier2=tier2,
        tier3=tier3,
        cache=cache,
    )

    assert second.final_source == "tier3"


def test_a_context_dependent_answer_is_reused_for_identical_context():
    cache = InMemoryCache()
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.10)]})
    tier2 = _scripted("tier2", {"aceite de oliva": [Prediction("joyeria", 0.10)]})
    tier3 = _scripted(
        "tier3",
        {"aceite de oliva": [Prediction("servicios", 0.95)]},
        consumes=("seller_activity_code",),
    )
    context = {"seller_activity_code": "4711"}

    _run(_item(context=dict(context)), tier1, tier2=tier2, tier3=tier3, cache=cache)
    second = _run(_item(context=dict(context)), tier1, tier2=tier2, tier3=tier3, cache=cache)

    assert second.final_source == "cache"


class _CandidateRecordingTier3:
    name = "tier3"
    version = "tier3-1"
    taxonomy_version = "v1"
    supports_batching = True
    consumes_context_keys = ()

    def __init__(self):
        self.seen_context = None

    def classify(self, text, context):
        self.seen_context = dict(context)
        return [Prediction("servicios", 0.99)]

    def classify_batch(self, items):
        return [self.classify(t, c) for t, c in items]


def test_tier3_receives_the_earlier_tiers_candidates():
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.10)]})
    tier2 = _scripted("tier2", {"aceite de oliva": [Prediction("joyeria", 0.20)]})
    tier3 = _CandidateRecordingTier3()

    _run(_item(), tier1, tier2=tier2, tier3=tier3)

    assert tier3.seen_context[TIER1_CANDIDATES_KEY] == [Prediction("alimentos", 0.10)]
    assert tier3.seen_context[TIER2_CANDIDATES_KEY] == [Prediction("joyeria", 0.20)]


def test_candidate_injection_does_not_mutate_the_items_context():
    item = _item(context={"seller_activity_code": "4711"})
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.10)]})
    tier2 = _scripted("tier2", {"aceite de oliva": [Prediction("joyeria", 0.20)]})

    _run(item, tier1, tier2=tier2, tier3=_CandidateRecordingTier3())

    assert item.context == {"seller_activity_code": "4711"}


class _ExplodingTier1:
    name = "boom"
    version = "boom-1"
    taxonomy_version = "v1"
    supports_batching = False
    consumes_context_keys = ()

    def classify(self, text, context):
        raise RuntimeError("model exploded")

    def classify_batch(self, items):
        raise RuntimeError("model exploded")


def test_a_classifier_exception_yields_failed_rather_than_propagating():
    result = _run(_item(), _ExplodingTier1())

    assert result.state is ItemState.FAILED
    assert "model exploded" in result.error
    assert result.final_category is None


def test_a_failed_item_is_not_cached():
    cache = InMemoryCache()

    _run(_item(), _ExplodingTier1(), cache=cache)

    assert len(cache) == 0


def test_a_failed_item_still_reports_the_thresholds_it_was_held_to():
    result = _run(_item(value="100"), _ExplodingTier1())

    assert result.thresholds.band_id == "low"


def test_stub_classifiers_drive_the_cascade_deterministically():
    tier1 = StubClassifier("t1", "t1-1", "v1", CATEGORIES, confidence_range=(0.9, 1.0))
    cache = InMemoryCache()

    first = _run(_item(), tier1, cache=cache)
    second = _run(_item(invoice_id="INV-2"), tier1, cache=InMemoryCache())

    assert first.final_source == "tier1"
    assert first.final_category == second.final_category


def test_a_declining_stub_tier1_forces_escalation():
    tier1 = StubClassifier("t1", "t1-1", "v1", CATEGORIES, confidence_range=(0.0, 0.4))
    tier2 = StubClassifier("t2", "t2-1", "v1", CATEGORIES, confidence_range=(0.9, 1.0))

    result = _run(_item(), tier1, tier2=tier2)

    assert result.final_source == "tier2"


def _mixed_tiers():
    tier1 = _scripted(
        "tier1",
        {
            "aceite de oliva": [Prediction("alimentos", 0.62)],
            "arroz": [Prediction("alimentos", 0.99)],
            "servicio de consultoria": [Prediction("servicios", 0.10)],
        },
    )
    tier2 = _scripted(
        "tier2",
        {
            "aceite de oliva": [Prediction("joyeria", 0.95)],
            "servicio de consultoria": [Prediction("servicios", 0.20)],
        },
    )
    return tier1, tier2


def _mixed_corpus():
    return [
        _item(description="aceite de oliva", value="100"),
        _item(description="arroz", value="100"),
        _item(description="12345", value="100"),
        _item(description="aceite de oliva", value="800000"),
        _item(description="servicio de consultoria", value="100"),
        _item(description="ACEITE   DE   OLIVA", value="100"),
        _item(description="arroz", value="800000"),
        _item(description="sin prediccion", value="100"),
        _item(description=COMMISSION, value="100"),
        _item(description=COMMISSION_AGAIN, value="800000"),
        _item(description=TRN_ACH, value="100"),
        _item(description=COMMISSION, value="100"),
    ]


def _cache_state(cache, results):
    keys = {normalize_text(r.item.description, DEFAULT_NORMALIZATION) for r in results}
    return {
        key: (None if entry is None else replace(entry, cached_at=None))
        for key, entry in ((key, cache.lookup(key, normalization=_NORM)) for key in keys)
    }


@pytest.mark.parametrize("with_rules", [False, True], ids=["no-rules", "rules"])
@pytest.mark.parametrize("chunk_size", [2, 3, 7, 1000])
def test_a_chunk_answers_every_item_the_way_one_at_a_time_does(chunk_size, with_rules):
    items = _mixed_corpus()
    rules = _rules() if with_rules else None
    tier1, tier2 = _mixed_tiers()
    one_cache = InMemoryCache()
    singly = _build(tier1, tier2=tier2, cache=one_cache, chunk_size=1, intake_rules=rules)
    expected = list(singly.classify_many(items))

    tier1, tier2 = _mixed_tiers()
    many_cache = InMemoryCache()
    batched = _build(
        tier1, tier2=tier2, cache=many_cache, chunk_size=chunk_size, intake_rules=rules
    )
    actual = list(batched.classify_many(items))

    assert actual == expected
    assert _cache_state(many_cache, actual) == _cache_state(one_cache, expected)
    assert len(many_cache) == len(one_cache)
    assert batched.cache.counters.as_payload() == singly.cache.counters.as_payload()


def test_the_corpus_that_property_runs_on_reaches_every_outcome():
    tier1, tier2 = _mixed_tiers()
    results = list(_build(tier1, tier2=tier2, intake_rules=_rules()).classify_many(_mixed_corpus()))

    assert {r.final_source for r in results} == {
        "tier1",
        "tier2",
        "cache",
        "numeric_fallback",
        "intake_rule",
        None,
    }
    assert {r.state for r in results} == {
        ItemState.DONE,
        ItemState.UNCLASSIFIABLE_NUMERIC,
        ItemState.AWAITING_TIER3,
    }


def test_a_repeat_inside_one_chunk_is_served_the_first_occurrences_entry():
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.80)]})

    first, second = _build(tier1).classify_many([_item(), _item(line_no=2)])

    assert first.final_source == "tier1"
    assert second.final_source == "cache"
    assert second.model_versions == {"tier1": "tier1-1"}


def test_a_repeat_inside_one_chunk_whose_band_refuses_the_entry_upgrades_it():
    cache = InMemoryCache()
    tier1, tier2 = _mixed_tiers()
    items = [
        _item(value="100"),
        _item(value="800000", line_no=2),
        _item(value="100", line_no=3),
    ]

    cheap, expensive, again = _build(tier1, tier2=tier2, cache=cache).classify_many(items)

    assert cheap.final_source == "tier1"
    assert expensive.final_source == "tier2"
    assert again.final_source == "cache"
    assert again.final_category == "joyeria"
    assert cache.lookup("aceite de oliva", normalization=_NORM).confidence == 0.95


def test_a_chunk_boundary_is_not_a_cache_boundary():
    tier1 = _scripted("tier1", {"aceite de oliva": [Prediction("alimentos", 0.80)]})

    results = list(_build(tier1, chunk_size=1).classify_many([_item(), _item(line_no=2)]))

    assert [r.final_source for r in results] == ["tier1", "cache"]


def test_classify_many_takes_no_more_than_a_chunk_before_answering():
    taken = []

    def source():
        for number in range(10):
            taken.append(number)
            yield _item(description=f"item {number}", line_no=number)

    tier1 = _scripted("tier1", {})
    results = _build(tier1, chunk_size=3).classify_many(source())

    next(iter(results))

    assert taken == [0, 1, 2]


def test_chunk_size_must_be_positive():
    with pytest.raises(ValueError, match="chunk_size must be at least 1"):
        _build(_scripted("tier1", {}), chunk_size=0)


def test_a_prelude_that_raises_fails_one_item_of_a_chunk():
    def resolve(item):
        if item.description == "veneno":
            raise RuntimeError("no band for this")
        return resolve_thresholds(_policy(), item.line_value, item.currency)

    classifier = build_item_classifier(
        cache=InMemoryCache(),
        taxonomy_version="v1",
        resolve_thresholds=resolve,
        tiers=default_tiers(_scripted("tier1", {"arroz": [Prediction("alimentos", 0.99)]})),
    )

    results = list(
        classifier.classify_many(
            [
                _item(description="arroz"),
                _item(description="veneno", line_no=2),
                _item(description="arroz", line_no=3),
            ]
        )
    )

    assert [r.state for r in results] == [ItemState.DONE, ItemState.FAILED, ItemState.DONE]
    assert "no band for this" in results[1].error
    assert results[1].thresholds is None
    assert results[2].final_source == "cache"


class _CountingCache(InMemoryCache):
    def __init__(self, poisoned: str | None = None, fail_on: str = "") -> None:
        super().__init__()
        self.calls: list[tuple[str, int]] = []
        self._poisoned = poisoned
        self._fail_on = fail_on

    def lookup(self, normalized_description, *, normalization):
        self.calls.append(("lookup", 1))
        return super().lookup(normalized_description, normalization=normalization)

    def lookup_many(self, normalized_descriptions, *, normalization):
        self.calls.append(("lookup_many", len(normalized_descriptions)))
        if self._fail_on == "lookup" and self._poisoned in normalized_descriptions:
            raise RuntimeError("the store refused this description")
        return {
            key: entry
            for key in normalized_descriptions
            if (entry := super().lookup(key, normalization=normalization)) is not None
        }

    def put_many(self, entries, *, normalization):
        self.calls.append(("put_many", len(entries)))
        if self._fail_on == "put" and any(key == self._poisoned for key, _ in entries):
            raise RuntimeError("the store refused this description")
        super().put_many(entries, normalization=normalization)


def test_a_round_reads_the_cache_once_and_writes_it_once():
    cache = _CountingCache()
    tier1 = _scripted(
        "tier1",
        {
            "aceite de oliva": [Prediction("alimentos", 0.80)],
            "arroz": [Prediction("alimentos", 0.80)],
            "cemento": [Prediction("material_mineral", 0.80)],
        },
    )
    items = [
        _item(description="aceite de oliva"),
        _item(description="arroz", line_no=2),
        _item(description="aceite de oliva", line_no=3),
        _item(description="cemento", line_no=4),
    ]

    results = list(_build(tier1, cache=cache).classify_many(items))

    assert [r.final_source for r in results] == ["tier1", "tier1", "cache", "tier1"]
    assert cache.calls == [("lookup_many", 3), ("put_many", 3), ("lookup_many", 1)]


@pytest.mark.parametrize("fail_on", ["lookup", "put"])
def test_a_cache_call_that_fails_for_one_description_fails_only_that_item(fail_on):
    cache = _CountingCache(poisoned="arroz", fail_on=fail_on)
    tier1 = _scripted(
        "tier1",
        {
            "aceite de oliva": [Prediction("alimentos", 0.80)],
            "arroz": [Prediction("alimentos", 0.80)],
            "cemento": [Prediction("material_mineral", 0.80)],
        },
    )
    items = [
        _item(description="aceite de oliva"),
        _item(description="arroz", line_no=2),
        _item(description="cemento", line_no=3),
    ]

    classifier = _build(tier1, cache=cache)
    results = list(classifier.classify_many(items))

    assert [r.state for r in results] == [ItemState.DONE, ItemState.FAILED, ItemState.DONE]
    assert classifier.cache.counters.lookups == 3
    assert results[1].error == "RuntimeError: the store refused this description"
    assert cache.lookup("cemento", normalization=_NORM) is not None


def test_a_cache_that_cannot_be_reached_stops_the_chunk_rather_than_failing_each_item(
    unreachable_pool,
):
    cache = PostgresCache(unreachable_pool)
    lookups = []
    lookup_many = cache.lookup_many

    def counted(descriptions, *, normalization):
        lookups.append(len(descriptions))
        return lookup_many(descriptions, normalization=normalization)

    cache.lookup_many = counted
    items = [_item(description=d, line_no=n) for n, d in enumerate(["arroz", "cemento", "sal"])]

    with pytest.raises(StoreUnavailable):
        list(_build(_scripted("tier1", {}), cache=cache).classify_many(items))

    assert lookups == [3]


class _UnreachableOnWrite(_CountingCache):
    def put_many(self, entries, *, normalization):
        self.calls.append(("put_many", len(entries)))
        raise StoreUnavailable("the store cannot be reached")


def test_a_cache_write_to_a_store_that_cannot_be_reached_is_not_retried_per_item():
    cache = _UnreachableOnWrite()
    tier1 = _scripted(
        "tier1",
        {"arroz": [Prediction("alimentos", 0.80)], "sal": [Prediction("alimentos", 0.80)]},
    )
    items = [_item(description="arroz"), _item(description="sal", line_no=2)]

    with pytest.raises(StoreUnavailable):
        list(_build(tier1, cache=cache).classify_many(items))

    assert [call for call in cache.calls if call[0] == "put_many"] == [("put_many", 2)]
