import subprocess
import sys

import pytest

from einvoice.classifiers import ScriptedClassifier, StubClassifier
from einvoice.types import Prediction

CATEGORIES = ["alimentos", "material_mineral", "servicios_de_construccion", "joyeria"]


def _stub(**overrides):
    defaults = {
        "name": "stub-tier1",
        "version": "stub-1",
        "taxonomy_version": "v1",
        "categories": CATEGORIES,
    }
    return StubClassifier(**{**defaults, **overrides})


def test_stub_exposes_the_classifier_metadata():
    stub = _stub()

    assert stub.name == "stub-tier1"
    assert stub.version == "stub-1"
    assert stub.taxonomy_version == "v1"
    assert stub.supports_batching is True
    assert stub.consumes_context_keys == ()


def test_stub_returns_top_k_predictions_sorted_by_confidence_descending():
    stub = _stub(top_k=3)

    predictions = stub.classify("aceite de oliva", {})

    assert len(predictions) == 3
    assert all(isinstance(p, Prediction) for p in predictions)
    confidences = [p.confidence for p in predictions]
    assert confidences == sorted(confidences, reverse=True)


def test_stub_only_returns_categories_from_the_taxonomy():
    stub = _stub()

    for text in ["aceite", "cemento", "anillo de oro"]:
        for prediction in stub.classify(text, {}):
            assert prediction.category in CATEGORIES


def test_stub_predictions_are_distinct_categories():
    stub = _stub(top_k=4)

    categories = [p.category for p in stub.classify("aceite de oliva", {})]

    assert len(categories) == len(set(categories))


def test_top_k_is_capped_at_the_number_of_categories():
    stub = _stub(top_k=99)

    assert len(stub.classify("aceite", {})) == len(CATEGORIES)


def test_stub_is_deterministic_within_a_process():
    stub = _stub()

    assert stub.classify("aceite de oliva", {}) == stub.classify("aceite de oliva", {})


def test_stub_is_deterministic_across_processes():
    code = (
        "from einvoice.classifiers import StubClassifier;"
        f"s=StubClassifier('n','v','v1',{CATEGORIES!r});"
        "print(s.classify('aceite de oliva', {})[0])"
    )
    runs = {
        subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        ).stdout.strip()
        for _ in range(2)
    }

    assert len(runs) == 1


def test_different_texts_generally_get_different_categories():
    stub = _stub()

    top = {stub.classify(t, {})[0].category for t in ("aceite", "cemento", "oro", "pan")}

    assert len(top) > 1


def test_confidence_range_bounds_every_prediction():
    stub = _stub(confidence_range=(0.90, 1.0))

    for text in ("aceite", "cemento", "oro", "pan", "arroz"):
        for prediction in stub.classify(text, {}):
            assert 0.90 <= prediction.confidence <= 1.0


def test_confidence_range_can_force_universal_escalation():
    stub = _stub(confidence_range=(0.0, 0.5))

    for text in ("aceite", "cemento", "oro", "pan", "arroz"):
        assert stub.classify(text, {})[0].confidence <= 0.5


def test_seed_changes_the_assignment():
    a = _stub(seed=1).classify("aceite de oliva", {})
    b = _stub(seed=2).classify("aceite de oliva", {})

    assert a != b


def test_context_is_ignored_when_no_keys_are_declared():
    stub = _stub()

    with_context = stub.classify("aceite", {"seller_activity_code": "4711"})
    without = stub.classify("aceite", {})

    assert with_context == without


def test_declared_context_keys_change_the_answer():
    stub = _stub(consumes_context_keys=("seller_activity_code",))

    a = stub.classify("aceite", {"seller_activity_code": "4711"})
    b = stub.classify("aceite", {"seller_activity_code": "5610"})

    assert a != b


def test_undeclared_context_keys_do_not_change_the_answer():
    stub = _stub(consumes_context_keys=("seller_activity_code",))

    a = stub.classify("aceite", {"seller_activity_code": "4711", "noise": "x"})
    b = stub.classify("aceite", {"seller_activity_code": "4711", "noise": "y"})

    assert a == b


def test_classify_batch_matches_repeated_single_calls():
    stub = _stub()
    items = [("aceite", {}), ("cemento", {})]

    assert stub.classify_batch(items) == [stub.classify(t, c) for t, c in items]


def test_empty_categories_is_rejected_at_construction():
    with pytest.raises(ValueError, match="at least one category"):
        _stub(categories=[])


@pytest.mark.parametrize("bad", [(-0.1, 0.5), (0.5, 1.1), (0.8, 0.2)])
def test_invalid_confidence_range_is_rejected(bad):
    with pytest.raises(ValueError, match="confidence_range"):
        _stub(confidence_range=bad)


def test_scripted_classifier_returns_exactly_what_it_was_given():
    scripted = ScriptedClassifier(
        name="scripted",
        version="s-1",
        taxonomy_version="v1",
        mapping={"aceite": [Prediction("alimentos", 0.42)]},
    )

    assert scripted.classify("aceite", {}) == [Prediction("alimentos", 0.42)]


def test_scripted_classifier_declines_on_an_unmapped_text():
    scripted = ScriptedClassifier(name="scripted", version="s-1", taxonomy_version="v1", mapping={})

    assert scripted.classify("anything", {}) == []
