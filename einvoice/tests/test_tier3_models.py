from __future__ import annotations

import json

import pytest

from einvoice.tier3_models import (
    HOLDOUT_NAME,
    MODEL_NAME,
    SCORE_RULE,
    TIER3_MANIFEST_NAME,
    TIER3_PARITY_NAME,
    TIER3_SCHEMA,
    TOKENIZER_NAME,
    Tier3ModelError,
    read_tier3_model,
)


def _payload(**overrides) -> dict:
    payload = {
        "schema": TIER3_SCHEMA,
        "name": "tier3.model",
        "version": "tier3-model-2-20260914-abcdef12",
        "taxonomy_version": "v1",
        "base_model_id": "distilbert-base-multilingual-cased",
        "labels": ["animales_vivos", "material_textil"],
        "unreachable_category_ids": ["terrenos_edificios_estructuras_y_vias"],
        "max_seq_length": 128,
        "pad_id": 0,
        "pad_token": "[PAD]",
        "opset": 17,
        "input_normalization": "conservative",
        "normalization_fingerprint": "fingerprint-a",
        "score_rule": SCORE_RULE,
        "calibration": None,
        "artifacts": {},
        "libraries": {"onnxruntime": "1.29.0"},
        "training": {"corpus_count": 10},
        "metrics": {},
        "parity_count": 0,
        "confidence_tolerance": 1e-4,
    }
    payload.update(overrides)
    return payload


def _write(root, **overrides):
    root.mkdir(parents=True, exist_ok=True)
    (root / TIER3_MANIFEST_NAME).write_text(json.dumps(_payload(**overrides)), encoding="utf-8")
    return root


def test_a_directory_with_no_manifest_is_not_a_tier3_model(tmp_path):
    with pytest.raises(Tier3ModelError, match="is not a tier-3 model"):
        read_tier3_model(tmp_path)


def test_a_manifest_from_a_future_schema_is_refused(tmp_path):
    _write(tmp_path / "m", schema="einvoice.tier3-model/99")

    with pytest.raises(Tier3ModelError, match="this reader speaks"):
        read_tier3_model(tmp_path / "m")


def test_a_manifest_naming_another_scoring_rule_is_refused(tmp_path):
    _write(tmp_path / "m", score_rule="sigmoid/1")

    with pytest.raises(Tier3ModelError, match="softmax/1"):
        read_tier3_model(tmp_path / "m")


def test_a_missing_field_names_itself(tmp_path):
    payload = _payload()
    del payload["labels"]
    (tmp_path / TIER3_MANIFEST_NAME).write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(Tier3ModelError, match="'labels'"):
        read_tier3_model(tmp_path)


def test_an_empty_label_list_is_refused(tmp_path):
    _write(tmp_path / "m", labels=[])

    with pytest.raises(Tier3ModelError, match="no labels"):
        read_tier3_model(tmp_path / "m")


def test_a_repeated_label_is_refused(tmp_path):
    _write(tmp_path / "m", labels=["animales_vivos", "animales_vivos"])

    with pytest.raises(Tier3ModelError, match="repeats"):
        read_tier3_model(tmp_path / "m")


def test_a_non_positive_max_seq_length_is_refused(tmp_path):
    _write(tmp_path / "m", max_seq_length=0)

    with pytest.raises(Tier3ModelError, match="max_seq_length"):
        read_tier3_model(tmp_path / "m")


def test_calibration_knots_must_be_strictly_increasing(tmp_path):
    _write(tmp_path / "m", calibration={"method": "isotonic", "x": [0.5, 0.5], "y": [0.1, 0.9]})

    with pytest.raises(Tier3ModelError, match="strictly increasing"):
        read_tier3_model(tmp_path / "m")


def test_calibration_knot_lists_must_be_the_same_length(tmp_path):
    _write(tmp_path / "m", calibration={"method": "isotonic", "x": [0.1, 0.2], "y": [0.5]})

    with pytest.raises(Tier3ModelError, match="knots"):
        read_tier3_model(tmp_path / "m")


def test_a_manifest_round_trips_through_to_dict(tmp_path):
    model = read_tier3_model(_write(tmp_path / "m"))

    assert model.manifest.to_dict() == _payload()


def test_verify_artifacts_names_a_file_that_is_missing(tmp_path):
    root = _write(tmp_path / "m", artifacts={MODEL_NAME: "0" * 64})

    with pytest.raises(Tier3ModelError, match=MODEL_NAME):
        read_tier3_model(root).verify_artifacts()


def test_verify_artifacts_names_a_file_whose_digest_moved(tmp_path):
    root = tmp_path / "m"
    _write(root, artifacts={TOKENIZER_NAME: "0" * 64})
    (root / TOKENIZER_NAME).write_text("{}", encoding="utf-8")

    with pytest.raises(Tier3ModelError, match="does not match the manifest"):
        read_tier3_model(root).verify_artifacts()


def test_a_taxonomy_the_model_does_not_label_into_is_refused(tmp_path):
    model = read_tier3_model(_write(tmp_path / "m"))

    with pytest.raises(Tier3ModelError, match="v2"):
        model.verify_taxonomy("v2")


def test_a_normalization_the_model_was_not_fitted_under_is_refused(tmp_path):
    model = read_tier3_model(_write(tmp_path / "m"))

    with pytest.raises(Tier3ModelError, match="normalization has changed"):
        model.verify_normalization({"conservative": "fingerprint-b"})


class _Answers:
    def __init__(self, answers):
        self._answers = answers

    def classify_batch(self, items):
        return self._answers


def test_parity_accepts_a_classifier_that_still_answers_what_was_recorded(tmp_path):
    from einvoice.types import Prediction

    root = tmp_path / "m"
    _write(root, parity_count=1)
    (root / TIER3_PARITY_NAME).write_text(
        json.dumps({"normalized": "toros", "category": "animales_vivos", "confidence": 0.75})
        + "\n",
        encoding="utf-8",
    )

    read_tier3_model(root).verify_parity(
        _Answers([[Prediction(category="animales_vivos", confidence=0.75)]])
    )


def test_parity_refuses_a_changed_category(tmp_path):
    from einvoice.types import Prediction

    root = tmp_path / "m"
    _write(root, parity_count=1)
    (root / TIER3_PARITY_NAME).write_text(
        json.dumps({"normalized": "toros", "category": "animales_vivos", "confidence": 0.75})
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(Tier3ModelError, match="answered 'material_textil'"):
        read_tier3_model(root).verify_parity(
            _Answers([[Prediction(category="material_textil", confidence=0.75)]])
        )


def test_parity_refuses_a_confidence_outside_the_tolerance(tmp_path):
    from einvoice.types import Prediction

    root = tmp_path / "m"
    _write(root, parity_count=1)
    (root / TIER3_PARITY_NAME).write_text(
        json.dumps({"normalized": "toros", "category": "animales_vivos", "confidence": 0.75})
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(Tier3ModelError, match=r"within 0.0001"):
        read_tier3_model(root).verify_parity(
            _Answers([[Prediction(category="animales_vivos", confidence=0.80)]])
        )


def test_parity_accepts_a_confidence_inside_the_tolerance(tmp_path):
    from einvoice.types import Prediction

    root = tmp_path / "m"
    _write(root, parity_count=1)
    (root / TIER3_PARITY_NAME).write_text(
        json.dumps({"normalized": "toros", "category": "animales_vivos", "confidence": 0.75})
        + "\n",
        encoding="utf-8",
    )

    read_tier3_model(root).verify_parity(
        _Answers([[Prediction(category="animales_vivos", confidence=0.7500004)]])
    )


def test_holdout_rows_reads_the_trainers_held_back_slice(tmp_path):
    root = _write(tmp_path / "m")
    (root / HOLDOUT_NAME).write_text(
        json.dumps({"normalized": "toros", "category": "animales_vivos"}) + "\n",
        encoding="utf-8",
    )

    assert read_tier3_model(root).holdout_rows() == [
        {"normalized": "toros", "category": "animales_vivos"}
    ]


def test_holdout_rows_names_the_file_when_it_is_missing(tmp_path):
    model = read_tier3_model(_write(tmp_path / "m"))

    with pytest.raises(Tier3ModelError, match=HOLDOUT_NAME):
        model.holdout_rows()


def test_parity_refuses_a_row_count_that_disagrees_with_the_manifest(tmp_path):
    root = tmp_path / "m"
    _write(root, parity_count=2)
    (root / TIER3_PARITY_NAME).write_text(
        json.dumps({"normalized": "toros", "category": "animales_vivos", "confidence": 0.75})
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(Tier3ModelError, match="holds 1 rows"):
        read_tier3_model(root).parity_rows()


def test_a_non_numeric_field_is_refused(tmp_path):
    _write(tmp_path / "m", opset="seventeen")

    with pytest.raises(
        Tier3ModelError, match="manifest holds a non-numeric field: invalid literal"
    ):
        read_tier3_model(tmp_path / "m")


def test_a_string_label_field_is_refused(tmp_path):
    _write(tmp_path / "m", labels="animales_vivos")

    with pytest.raises(
        Tier3ModelError, match=r"^manifest holds a malformed field: labels must be a list$"
    ):
        read_tier3_model(tmp_path / "m")


def test_a_string_unreachable_category_ids_field_is_refused(tmp_path):
    _write(tmp_path / "m", unreachable_category_ids="animales_vivos")

    with pytest.raises(
        Tier3ModelError,
        match=r"^manifest holds a malformed field: unreachable_category_ids must be a list$",
    ):
        read_tier3_model(tmp_path / "m")


def test_an_artifacts_field_that_is_not_a_mapping_is_refused(tmp_path):
    _write(tmp_path / "m", artifacts=["model.onnx"])

    with pytest.raises(Tier3ModelError, match=r"^manifest holds a malformed field: "):
        read_tier3_model(tmp_path / "m")
