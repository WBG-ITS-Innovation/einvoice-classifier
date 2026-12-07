from __future__ import annotations

import json

import numpy
import pytest

from einvoice.tier3 import CLASSIFY_BATCH, Tier3Classifier
from einvoice.tier3_models import (
    SCORE_RULE,
    TIER3_MANIFEST_NAME,
    TIER3_SCHEMA,
    read_tier3_model,
)

LABELS = ["animales_vivos", "material_textil", "material_mineral"]


class _Head:
    def __init__(self, rows: dict[str, list[float]], *, label_count: int = len(LABELS)):
        self._rows = rows
        self.label_count = label_count
        self.calls: list[int] = []

    def logits(self, texts):
        self.calls.append(len(texts))
        return numpy.asarray(
            [self._rows.get(text, [0.0] * self.label_count) for text in texts],
            dtype=numpy.float32,
        )


def _model(tmp_path, *, calibration=None):
    root = tmp_path / "model"
    root.mkdir(parents=True, exist_ok=True)
    (root / TIER3_MANIFEST_NAME).write_text(
        json.dumps(
            {
                "schema": TIER3_SCHEMA,
                "name": "tier3.model",
                "version": "tier3-model-3-20260914-aaaaaaaa",
                "taxonomy_version": "v1",
                "base_model_id": "distilbert-base-multilingual-cased",
                "labels": LABELS,
                "unreachable_category_ids": [],
                "max_seq_length": 128,
                "pad_id": 0,
                "pad_token": "[PAD]",
                "opset": 17,
                "input_normalization": "conservative",
                "normalization_fingerprint": "fingerprint-a",
                "score_rule": SCORE_RULE,
                "calibration": calibration,
                "artifacts": {},
                "libraries": {},
                "training": {},
                "metrics": {},
                "parity_count": 0,
                "confidence_tolerance": 1e-4,
            }
        ),
        encoding="utf-8",
    )
    return read_tier3_model(root)


def test_the_highest_logit_becomes_the_top_prediction(tmp_path):
    head = _Head({"toros de lidia": [4.0, 1.0, 0.5]})
    classifier = Tier3Classifier(_model(tmp_path), head)

    predictions = classifier.classify("toros de lidia", {})

    assert predictions[0].category == "animales_vivos"


def test_predictions_are_ranked_by_confidence_descending(tmp_path):
    head = _Head({"tela": [0.5, 4.0, 2.0]})
    classifier = Tier3Classifier(_model(tmp_path), head)

    predictions = classifier.classify("tela", {})

    assert [p.category for p in predictions] == [
        "material_textil",
        "material_mineral",
        "animales_vivos",
    ]
    assert predictions[0].confidence > predictions[1].confidence > predictions[2].confidence


def test_the_confidences_of_all_labels_sum_to_one_without_a_calibrator(tmp_path):
    head = _Head({"tela": [0.5, 4.0, 2.0]})
    classifier = Tier3Classifier(_model(tmp_path), head, top_k=len(LABELS))

    total = sum(p.confidence for p in classifier.classify("tela", {}))

    assert total == pytest.approx(1.0, abs=1e-12)


def test_top_k_bounds_how_many_categories_come_back(tmp_path):
    head = _Head({"tela": [0.5, 4.0, 2.0]})
    classifier = Tier3Classifier(_model(tmp_path), head, top_k=2)

    assert len(classifier.classify("tela", {})) == 2


def test_a_calibrator_replaces_the_raw_share(tmp_path):
    head = _Head({"toros": [10.0, 0.0, 0.0]})
    model = _model(tmp_path, calibration={"method": "isotonic", "x": [0.0, 1.0], "y": [0.0, 0.5]})
    classifier = Tier3Classifier(model, head)

    top = classifier.classify("toros", {})[0]

    assert top.confidence == pytest.approx(0.5, abs=1e-3)


def test_empty_text_declines_rather_than_guessing(tmp_path):
    head = _Head({})
    classifier = Tier3Classifier(_model(tmp_path), head)

    assert classifier.classify("   ", {}) == []


def test_a_batch_returns_one_answer_list_per_input_in_order(tmp_path):
    head = _Head({"toros": [4.0, 0.0, 0.0], "tela": [0.0, 4.0, 0.0]})
    classifier = Tier3Classifier(_model(tmp_path), head)

    answers = classifier.classify_batch([("toros", {}), ("", {}), ("tela", {})])

    assert len(answers) == 3
    assert answers[0][0].category == "animales_vivos"
    assert answers[1] == []
    assert answers[2][0].category == "material_textil"


def test_classify_agrees_with_classify_batch_for_the_same_input(tmp_path):
    head = _Head({"tela": [0.5, 4.0, 2.0]})
    classifier = Tier3Classifier(_model(tmp_path), head)

    assert classifier.classify("tela", {}) == classifier.classify_batch([("tela", {})])[0]


def test_the_head_is_called_in_chunks_bounded_by_classify_batch(tmp_path):
    head = _Head({})
    classifier = Tier3Classifier(_model(tmp_path), head)

    classifier.classify_batch([(f"item {i}", {}) for i in range(CLASSIFY_BATCH * 2 + 5)])

    assert max(head.calls) <= CLASSIFY_BATCH


def test_the_classifier_reads_no_context_keys(tmp_path):
    classifier = Tier3Classifier(_model(tmp_path), _Head({}))

    assert classifier.consumes_context_keys == ()


def test_context_is_not_mutated(tmp_path):
    classifier = Tier3Classifier(_model(tmp_path), _Head({"toros": [4.0, 0.0, 0.0]}))
    context = {"seller_activity_code": "A1"}

    classifier.classify("toros", context)

    assert context == {"seller_activity_code": "A1"}


def test_version_and_taxonomy_version_come_from_the_manifest(tmp_path):
    classifier = Tier3Classifier(_model(tmp_path), _Head({}))

    assert classifier.version == "tier3-model-3-20260914-aaaaaaaa"
    assert classifier.taxonomy_version == "v1"


def test_a_head_whose_label_count_disagrees_with_the_manifest_is_refused(tmp_path):
    from einvoice.tier3_models import Tier3ModelError

    with pytest.raises(Tier3ModelError, match="labels"):
        Tier3Classifier(_model(tmp_path), _Head({}, label_count=2))
