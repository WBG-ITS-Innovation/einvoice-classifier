import json
from pathlib import Path

import numpy
import pytest

from einvoice.indexes import (
    EMBEDDINGS_NAME,
    EXAMPLES_NAME,
    INDEX_MANIFEST_NAME,
    INDEX_SCHEMA,
    SCORE_RULE,
    IndexBundleError,
    read_index,
)

DIMENSION = 4


def _payload(**overrides) -> dict:
    payload = {
        "schema": INDEX_SCHEMA,
        "name": "tier2.minilm",
        "version": "tier2-minilm-2-20260910-abcdef12",
        "taxonomy_version": "v1",
        "embedding_model_id": "tiny/probe-encoder",
        "embedding_digest": "d" * 64,
        "dimension": DIMENSION,
        "input_normalization": "conservative",
        "normalization_fingerprint": "n" * 64,
        "example_count": 2,
        "categories": ["alimentos", "papeleria"],
        "unreachable_category_ids": [],
        "top_n": 25,
        "min_similarity": 0.0,
        "score_rule": SCORE_RULE,
        "calibration": None,
        "artifacts": {},
        "libraries": {"onnxruntime": "1.29.0"},
        "training": {},
        "metrics": {},
        "parity_count": 0,
        "confidence_tolerance": 1e-6,
    }
    payload.update(overrides)
    return payload


def _write(root: Path, payload: dict) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / INDEX_MANIFEST_NAME).write_text(json.dumps(payload), encoding="utf-8")
    return root


def test_a_directory_with_no_manifest_is_not_an_index(tmp_path):
    with pytest.raises(IndexBundleError, match="is not a tier-2 index"):
        read_index(tmp_path)


def test_a_manifest_from_a_later_schema_is_refused(tmp_path):
    _write(tmp_path, _payload(schema="einvoice.tier2-index/99"))
    with pytest.raises(IndexBundleError, match="unknown tier-2 index schema"):
        read_index(tmp_path)


def test_an_index_with_no_examples_is_refused(tmp_path):
    _write(tmp_path, _payload(example_count=0, categories=[]))
    with pytest.raises(IndexBundleError, match="no examples"):
        read_index(tmp_path)


def test_an_unknown_score_rule_is_refused(tmp_path):
    _write(tmp_path, _payload(score_rule="cosine_max/1"))
    with pytest.raises(IndexBundleError, match="score_rule"):
        read_index(tmp_path)


def test_a_non_positive_top_n_is_refused(tmp_path):
    _write(tmp_path, _payload(top_n=0))
    with pytest.raises(IndexBundleError, match="top_n"):
        read_index(tmp_path)


def test_a_normalization_that_changed_since_the_build_is_refused(tmp_path):
    index = read_index(_write(tmp_path, _payload()))
    with pytest.raises(IndexBundleError, match="normalization has changed"):
        index.verify_normalization({"conservative": "f" * 64})


def test_a_taxonomy_version_the_index_does_not_label_into_is_refused(tmp_path):
    index = read_index(_write(tmp_path, _payload()))
    with pytest.raises(IndexBundleError, match="labels into taxonomy"):
        index.verify_taxonomy("v2")


def test_an_embedding_model_the_index_was_not_built_against_is_refused(tmp_path):
    index = read_index(_write(tmp_path, _payload()))

    class Other:
        def digest(self):
            return "e" * 64

        class manifest:
            model_id = "other/model"
            dimension = DIMENSION

    with pytest.raises(IndexBundleError, match="built against"):
        index.verify_embedding_model(Other())


def test_an_embedding_model_of_a_different_dimension_is_refused(tmp_path):
    index = read_index(_write(tmp_path, _payload()))

    class Wider:
        def digest(self):
            return "d" * 64

        class manifest:
            model_id = "tiny/probe-encoder"
            dimension = DIMENSION + 1

    with pytest.raises(IndexBundleError, match="dimension"):
        index.verify_embedding_model(Wider())


def test_vectors_whose_shape_disagrees_with_the_manifest_are_refused(tmp_path):
    root = _write(tmp_path, _payload())
    numpy.save(root / EMBEDDINGS_NAME, numpy.zeros((3, DIMENSION), dtype=numpy.float32))
    (root / EXAMPLES_NAME).write_text(
        "".join(
            json.dumps({"category": "alimentos", "normalized": f"t{i}"}) + "\n" for i in range(2)
        ),
        encoding="utf-8",
    )

    with pytest.raises(IndexBundleError, match="holds 3 vectors"):
        read_index(root).load_vectors()


def test_examples_that_do_not_match_the_vector_count_are_refused(tmp_path):
    root = _write(tmp_path, _payload())
    numpy.save(root / EMBEDDINGS_NAME, numpy.zeros((2, DIMENSION), dtype=numpy.float32))
    (root / EXAMPLES_NAME).write_text(
        json.dumps({"category": "alimentos", "normalized": "t0"}) + "\n", encoding="utf-8"
    )

    with pytest.raises(IndexBundleError, match="holds 1 example"):
        read_index(root).load_examples()


def test_a_calibration_with_unequal_knot_arrays_is_refused(tmp_path):
    _write(tmp_path, _payload(calibration={"method": "isotonic", "x": [0.0, 1.0], "y": [0.0]}))
    with pytest.raises(IndexBundleError, match="calibration"):
        read_index(tmp_path)


def test_a_calibration_whose_knots_are_not_increasing_is_refused(tmp_path):
    _write(tmp_path, _payload(calibration={"method": "isotonic", "x": [1.0, 0.0], "y": [0.0, 1.0]}))
    with pytest.raises(IndexBundleError, match="increasing"):
        read_index(tmp_path)


def test_a_malformed_jsonl_line_in_examples_is_refused(tmp_path):
    root = _write(tmp_path, _payload())
    numpy.save(root / EMBEDDINGS_NAME, numpy.zeros((1, DIMENSION), dtype=numpy.float32))
    (root / EXAMPLES_NAME).write_text(
        json.dumps({"category": "alimentos", "normalized": "t0"})
        + "\n"
        + '{"category": "papeleria", "normalized": "t1"'
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(IndexBundleError, match="is not valid JSON"):
        read_index(root).load_examples()


def test_a_string_categories_field_is_refused(tmp_path):
    _write(tmp_path, _payload(categories="alimentos"))
    with pytest.raises(IndexBundleError, match="malformed"):
        read_index(tmp_path)


def test_a_declared_index_artifact_that_is_absent_is_refused(tmp_path):
    root = _write(tmp_path, _payload(artifacts={EMBEDDINGS_NAME: "0" * 64}))
    index = read_index(root)

    with pytest.raises(IndexBundleError, match=f"{EMBEDDINGS_NAME} is missing"):
        index.verify_artifacts()


def test_a_declared_index_artifact_that_changed_is_refused(tmp_path):
    root = _write(tmp_path, _payload(artifacts={EMBEDDINGS_NAME: "0" * 64}))
    (root / EMBEDDINGS_NAME).write_bytes(b"not the bytes the manifest hashed")
    index = read_index(root)

    with pytest.raises(IndexBundleError, match="does not match the manifest"):
        index.verify_artifacts()


def test_a_missing_field_names_the_first_one_missing(tmp_path):
    payload = _payload()
    del payload["top_n"]
    del payload["dimension"]
    _write(tmp_path, payload)
    with pytest.raises(IndexBundleError, match=r"^manifest is missing 'dimension'$"):
        read_index(tmp_path)


def test_a_non_numeric_field_is_refused(tmp_path):
    _write(tmp_path, _payload(top_n="many"))
    with pytest.raises(
        IndexBundleError, match="manifest holds a non-numeric field: invalid literal"
    ):
        read_index(tmp_path)


def test_a_string_unreachable_category_ids_field_is_refused(tmp_path):
    _write(tmp_path, _payload(unreachable_category_ids="alimentos"))
    with pytest.raises(
        IndexBundleError,
        match=r"^manifest holds a malformed field: unreachable_category_ids must be a list$",
    ):
        read_index(tmp_path)


def test_a_non_positive_dimension_is_refused(tmp_path):
    _write(tmp_path, _payload(dimension=0))
    with pytest.raises(IndexBundleError, match=r"^manifest dimension must be positive, got 0$"):
        read_index(tmp_path)
