import json
from typing import ClassVar

import numpy
import pytest

from einvoice.indexes import (
    EMBEDDINGS_NAME,
    EXAMPLES_NAME,
    INDEX_MANIFEST_NAME,
    INDEX_PARITY_NAME,
    INDEX_SCHEMA,
    SCORE_RULE,
    IndexBundleError,
    read_index,
)
from einvoice.tier2 import ENCODE_BATCH, Tier2IndexClassifier

DIMENSION = 3


class FakeEncoder:
    VECTORS: ClassVar[dict[str, list[float]]] = {
        "arroz blanco": [1.0, 0.0, 0.0],
        "arroz integral": [0.98, 0.199, 0.0],
        "papel bond": [0.0, 1.0, 0.0],
        "papel carta": [0.0, 0.98, 0.199],
        "tornillo": [0.0, 0.0, 1.0],
    }

    def encode_queries(self, texts):
        return self._encode(texts)

    def encode_passages(self, texts):
        return self._encode(texts)

    def encode(self, texts):
        return self._encode(texts)

    def _encode(self, texts):
        rows = []
        for text in texts:
            vector = numpy.asarray(self.VECTORS.get(text, [0.0, 0.0, 0.0]), dtype=numpy.float32)
            norm = numpy.linalg.norm(vector)
            rows.append(vector / norm if norm else vector)
        return numpy.asarray(rows, dtype=numpy.float32)


class RecordingEncoder:
    def __init__(self, inner):
        self._inner = inner
        self.query_call_sizes: list[int] = []

    def encode_queries(self, texts):
        self.query_call_sizes.append(len(texts))
        return self._inner.encode_queries(texts)

    def encode_passages(self, texts):
        return self._inner.encode_passages(texts)

    def encode(self, texts):
        return self._inner.encode(texts)


class RecordingVectors:
    def __init__(self, vectors):
        self._vectors = vectors
        self.similarity_shapes: list[tuple[int, ...]] = []

    @property
    def shape(self):
        return self._vectors.shape

    @property
    def T(self):
        return _RecordedTranspose(self._vectors.T, self.similarity_shapes)


class _RecordedTranspose:
    __array_ufunc__ = None

    def __init__(self, transposed, sink):
        self._transposed = transposed
        self._sink = sink

    def __rmatmul__(self, queries):
        similarities = queries @ self._transposed
        self._sink.append(similarities.shape)
        return similarities


EXAMPLES = [
    ("arroz blanco", "alimentos"),
    ("arroz integral", "alimentos"),
    ("papel bond", "papeleria"),
    ("papel carta", "papeleria"),
    ("tornillo", "ferreteria"),
]


def _build(tmp_path, *, top_n=3, calibration=None, parity=(), encoder=None):
    root = tmp_path / "index"
    root.mkdir(parents=True, exist_ok=True)
    encoder = encoder if encoder is not None else FakeEncoder()
    vectors = encoder.encode_passages([text for text, _ in EXAMPLES])
    numpy.save(root / EMBEDDINGS_NAME, vectors)
    (root / EXAMPLES_NAME).write_text(
        "".join(
            json.dumps({"normalized": text, "category": category, "source": "corpus"}) + "\n"
            for text, category in EXAMPLES
        ),
        encoding="utf-8",
    )
    (root / INDEX_PARITY_NAME).write_text(
        "".join(json.dumps(row) + "\n" for row in parity), encoding="utf-8"
    )
    payload = {
        "schema": INDEX_SCHEMA,
        "name": "tier2.fake",
        "version": "tier2-fake-5-20260910-0badc0de",
        "taxonomy_version": "v1",
        "embedding_model_id": "fake/encoder",
        "embedding_digest": "d" * 64,
        "dimension": DIMENSION,
        "input_normalization": "conservative",
        "normalization_fingerprint": "n" * 64,
        "example_count": len(EXAMPLES),
        "categories": sorted({c for _, c in EXAMPLES}),
        "unreachable_category_ids": [],
        "top_n": top_n,
        "min_similarity": 0.0,
        "score_rule": SCORE_RULE,
        "calibration": calibration,
        "artifacts": {},
        "libraries": {},
        "training": {},
        "metrics": {},
        "parity_count": len(parity),
        "confidence_tolerance": 1e-6,
    }
    (root / INDEX_MANIFEST_NAME).write_text(json.dumps(payload), encoding="utf-8")
    index = read_index(root)
    return Tier2IndexClassifier(index, encoder, index.load_vectors(), index.load_examples())


def test_the_adapter_reports_the_manifests_identity(tmp_path):
    classifier = _build(tmp_path)

    assert classifier.name == "tier2.fake"
    assert classifier.version == "tier2-fake-5-20260910-0badc0de"
    assert classifier.taxonomy_version == "v1"
    assert classifier.supports_batching is True


def test_the_adapter_reads_no_context(tmp_path):
    assert _build(tmp_path).consumes_context_keys == ()


def test_an_exact_match_answers_its_own_category_first(tmp_path):
    classifier = _build(tmp_path)

    predictions = classifier.classify("arroz blanco", {})

    assert predictions[0].category == "alimentos"


def test_predictions_come_back_sorted_by_confidence(tmp_path):
    classifier = _build(tmp_path)

    confidences = [p.confidence for p in classifier.classify("arroz blanco", {})]

    assert confidences == sorted(confidences, reverse=True)


def test_a_categorys_score_is_its_share_of_the_retrieved_similarity(tmp_path):
    classifier = _build(tmp_path, top_n=3)

    predictions = classifier.classify("papel carta", {})
    total = sum(p.confidence for p in predictions)

    assert sum(1 for p in predictions if 0.0 < p.confidence < 1.0) >= 2
    assert predictions[0].category == "papeleria"
    assert total == pytest.approx(1.0, abs=1e-5)


class UnanimousEncoder(FakeEncoder):
    VECTORS: ClassVar[dict[str, list[float]]] = {
        "consulta": [1.0, 0.0, 0.0],
        "arroz blanco": [0.18, 0.9836661, 0.0],
        "arroz integral": [0.07, 0.99754703, 0.0],
        "papel bond": [0.0, 1.0, 0.0],
        "papel carta": [0.0, 0.0, 1.0],
        "tornillo": [0.0, 0.70710678, 0.70710678],
    }


def test_a_category_holding_every_neighbour_scores_exactly_one(tmp_path):
    classifier = _build(tmp_path, top_n=3, encoder=UnanimousEncoder())

    predictions = classifier.classify("consulta", {})

    assert predictions[0].category == "alimentos"
    assert predictions[0].confidence == 1.0


def test_a_query_matching_nothing_declines_rather_than_guessing(tmp_path):
    classifier = _build(tmp_path)

    assert classifier.classify("", {}) == []


def test_a_smaller_neighbourhood_concentrates_the_score(tmp_path):
    wide = _build(tmp_path / "wide", top_n=5).classify("papel carta", {})
    narrow = _build(tmp_path / "narrow", top_n=1).classify("papel carta", {})

    assert narrow[0].confidence > wide[0].confidence
    assert narrow[0].confidence == pytest.approx(1.0)


def test_a_batch_answers_the_same_as_one_call_at_a_time(tmp_path):
    classifier = _build(tmp_path)
    texts = ["arroz blanco", "papel bond", "tornillo"]

    batched = classifier.classify_batch([(t, {}) for t in texts])
    singly = [classifier.classify(t, {}) for t in texts]

    assert batched == singly


def test_the_classifier_does_not_mutate_the_context_it_is_given(tmp_path):
    classifier = _build(tmp_path)
    context = {"seller_activity_code": "472"}

    classifier.classify("arroz blanco", context)

    assert context == {"seller_activity_code": "472"}


def test_a_calibrator_moves_the_confidence_without_reordering(tmp_path):
    raw = _build(tmp_path / "raw").classify("arroz blanco", {})
    calibrated = _build(
        tmp_path / "cal",
        calibration={"method": "isotonic", "x": [0.0, 1.0], "y": [0.0, 0.5]},
    ).classify("arroz blanco", {})

    assert [p.category for p in raw] == [p.category for p in calibrated]
    assert calibrated[0].confidence < raw[0].confidence


def test_parity_passes_against_the_classifier_that_recorded_it(tmp_path):
    plain = _build(tmp_path / "plain")
    top = plain.classify("arroz blanco", {})[0]
    rows = [{"normalized": "arroz blanco", "category": top.category, "confidence": top.confidence}]

    classifier = _build(tmp_path / "with-parity", parity=rows)
    read_index(tmp_path / "with-parity" / "index").verify_parity(classifier)


def test_parity_fails_when_the_recorded_answer_no_longer_holds(tmp_path):
    rows = [{"normalized": "arroz blanco", "category": "ferreteria", "confidence": 1.0}]
    classifier = _build(tmp_path, parity=rows)

    with pytest.raises(IndexBundleError, match="parity:"):
        read_index(tmp_path / "index").verify_parity(classifier)


def test_example_count_reports_how_many_examples_the_index_holds(tmp_path):
    classifier = _build(tmp_path)

    assert classifier.example_count == len(EXAMPLES)


def test_classify_batch_never_asks_the_encoder_for_more_than_encode_batch_queries_at_once(
    tmp_path,
):
    recorder = RecordingEncoder(FakeEncoder())
    classifier = _build(tmp_path, encoder=recorder)
    texts = ["arroz blanco"] * (ENCODE_BATCH + 50)

    classifier.classify_batch([(t, {}) for t in texts])

    assert recorder.query_call_sizes, "encode_queries was never called"
    assert all(size <= ENCODE_BATCH for size in recorder.query_call_sizes)
    assert len(recorder.query_call_sizes) > 1


def test_a_batch_under_the_encode_chunk_answers_the_same_as_classifying_one_at_a_time(
    tmp_path,
):
    classifier = _build(tmp_path)
    texts = ["arroz blanco", "papel bond", "tornillo", "", "papel carta"]

    batched = classifier.classify_batch([(t, {}) for t in texts])
    singly = [classifier.classify(t, {}) for t in texts]

    assert batched == singly


def test_a_batch_larger_than_the_encode_chunk_answers_the_same_as_one_unchunked_call(
    tmp_path,
):
    classifier = _build(tmp_path)
    texts = ["arroz blanco", "papel bond", "tornillo", "arroz integral", "papel carta"] * (
        (ENCODE_BATCH // 5) + 1
    )
    assert len(texts) > ENCODE_BATCH

    chunked = classifier.classify_batch([(t, {}) for t in texts])

    unchunked_queries = classifier._encoder.encode_queries(texts)
    expected = [classifier._score(row) for row in unchunked_queries @ classifier._vectors.T]

    assert chunked == expected


def test_the_similarity_matrix_is_bounded_by_the_chunk_and_not_by_the_batch(tmp_path):
    classifier = _build(tmp_path)
    recorder = RecordingVectors(classifier._vectors)
    classifier._vectors = recorder
    texts = ["arroz blanco"] * (ENCODE_BATCH + 50)

    classifier.classify_batch([(t, {}) for t in texts])

    assert recorder.similarity_shapes, "no similarity matrix was ever formed"
    assert all(shape[0] <= ENCODE_BATCH for shape in recorder.similarity_shapes)
    assert len(recorder.similarity_shapes) > 1
