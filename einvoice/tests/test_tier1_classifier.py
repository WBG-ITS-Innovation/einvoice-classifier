import pytest

pytest.importorskip("sklearn")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from einvoice.bundles import BundleError
from einvoice.normalize import CONSERVATIVE
from einvoice.tier1 import Tier1BundleClassifier, load_tier1
from preprocessor.tier1_cleaning import clean_text
from taxonomy.schema import load_taxonomy
from training.tier1.bundle import build_bundle

CORPUS = [
    ("cerdos ovejas ganado vacuno vivo", 1),
    ("ovejas vivas de granja", 1),
    ("ganado vacuno vivo en pie", 1),
    ("hilo de algodon tela de lino", 5),
    ("tela de algodon por metro", 5),
    ("hilo de poliester industrial", 5),
]


@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory):
    texts = [clean_text(t) for t, _ in CORPUS]
    codes = [c for _, c in CORPUS]
    encoder = LabelEncoder().fit(codes)
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=64, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", OneVsRestClassifier(LogisticRegression(solver="liblinear"))),
        ]
    )
    pipeline.fit(texts, encoder.transform(codes))
    return build_bundle(
        pipeline=pipeline,
        label_encoder=encoder,
        taxonomy=load_taxonomy("profiles/example/taxonomy/v1.yaml"),
        raw_samples=["Ovejas vivas de granja", "Tela de algodón por metro", "  "],
        out_root=tmp_path_factory.mktemp("models") / "tier1",
        metrics={},
        training={},
        divergence={},
    )


@pytest.fixture(scope="module")
def classifier(bundle_dir):
    return load_tier1(bundle_dir, taxonomy_version="v1")


def test_it_answers_with_taxonomy_ids(classifier):
    predictions = classifier.classify(CONSERVATIVE.apply("Ovejas vivas de granja"), {})

    assert predictions
    assert predictions[0].category == "animales_vivos"


def test_predictions_come_back_sorted_by_confidence(classifier):
    predictions = classifier.classify(CONSERVATIVE.apply("Hilo de algodón"), {})

    confidences = [p.confidence for p in predictions]
    assert confidences == sorted(confidences, reverse=True)


def test_it_never_returns_more_than_top_k(bundle_dir):
    one = load_tier1(bundle_dir, taxonomy_version="v1", top_k=1)

    assert len(one.classify("ovejas", {})) == 1


def test_it_declines_when_cleaning_leaves_nothing(classifier):
    assert classifier.classify("...", {}) == []
    assert classifier.classify("", {}) == []


def test_it_declares_no_context_keys(classifier):
    assert classifier.consumes_context_keys == ()


def test_it_does_not_mutate_the_context_it_is_given(classifier):
    context = {"seller_activity_code": "4711"}
    classifier.classify("ovejas vivas", context)

    assert context == {"seller_activity_code": "4711"}


def test_batching_agrees_with_one_at_a_time(classifier):
    texts = ["ovejas vivas", "   ", "tela de algodon"]
    batched = classifier.classify_batch([(t, {}) for t in texts])

    assert batched == [classifier.classify(t, {}) for t in texts]
    assert batched[1] == []
    assert batched[0] and batched[2]
    assert batched[0][0].category != batched[2][0].category


def test_an_answer_does_not_depend_on_the_rest_of_its_batch(classifier):
    texts = ["ovejas vivas", "tela de algodon", "harina de trigo", "tornillo de acero", "   "]
    alone = {t: classifier.classify(t, {}) for t in texts}

    for batch in (texts, texts[::-1], texts[1:] + texts[:1], texts * 3):
        answers = classifier.classify_batch([(t, {}) for t in batch])
        assert answers == [alone[t] for t in batch]


def test_it_reports_the_bundles_version_and_taxonomy(classifier, bundle_dir):
    assert classifier.version == bundle_dir.name
    assert classifier.taxonomy_version == "v1"
    assert classifier.name == "tier1.lr-ovr"


def test_it_declares_batching(classifier):
    assert classifier.supports_batching is True


def test_loading_refuses_a_bundle_built_for_another_taxonomy(bundle_dir):
    with pytest.raises(BundleError, match="taxonomy"):
        load_tier1(bundle_dir, taxonomy_version="v2")


def test_loading_refuses_a_bundle_built_under_another_normalization(bundle_dir):
    from einvoice.normalize import AGGRESSIVE, CONSERVATIVE

    load_tier1(bundle_dir, normalization=CONSERVATIVE)
    with pytest.raises(BundleError, match="normalization"):
        load_tier1(bundle_dir, normalization=AGGRESSIVE)


def test_loading_refuses_when_the_cleaning_has_changed(bundle_dir, monkeypatch):
    monkeypatch.setattr("einvoice.tier1.cleaning_fingerprints", lambda: {"x": "c" * 64})

    with pytest.raises(BundleError, match="cleaning"):
        load_tier1(bundle_dir, taxonomy_version="v1")


def test_loading_refuses_tampered_weights(bundle_dir, tmp_path):
    import shutil

    copy = tmp_path / bundle_dir.name
    shutil.copytree(bundle_dir, copy)
    (copy / "pipeline.joblib").write_bytes(b"not a model")

    with pytest.raises(BundleError, match=r"pipeline.joblib"):
        load_tier1(copy, taxonomy_version="v1")


def test_loading_replays_the_parity_fixture(bundle_dir, monkeypatch):
    seen = {}
    original = Tier1BundleClassifier.classify_batch

    def spy(self, items):
        seen["called"] = True
        return original(self, items)

    monkeypatch.setattr(Tier1BundleClassifier, "classify_batch", spy)
    load_tier1(bundle_dir, taxonomy_version="v1")

    assert seen.get("called"), "parity was not replayed on load"


def test_parity_can_be_skipped_for_a_deliberate_inspection(bundle_dir, tmp_path):
    import json
    import shutil

    copy = tmp_path / "skipped"
    shutil.copytree(bundle_dir, copy)
    rows = [json.loads(line) for line in (copy / "parity.jsonl").read_text().splitlines()]
    rows[0]["category"] = "material_textil"
    (copy / "parity.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )

    with pytest.raises(BundleError, match="parity"):
        load_tier1(copy, taxonomy_version="v1")
    assert load_tier1(copy, taxonomy_version="v1", verify_parity=False) is not None
