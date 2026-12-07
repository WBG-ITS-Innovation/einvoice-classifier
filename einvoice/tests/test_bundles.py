import hashlib
import json
from pathlib import Path

import pytest

from einvoice.bundles import SCHEMA, BundleError, read_bundle

GOOD_MANIFEST = {
    "schema": SCHEMA,
    "name": "tier1.lr-ovr",
    "version": "lr-ovr-8-20260830-deadbeef",
    "taxonomy_version": "v1",
    "cleaning_id": "clean-text-v1",
    "cleaning_fingerprint": "a" * 64,
    "input_normalization": "conservative",
    "normalization_fingerprint": "c" * 64,
    "classes": ["animales_vivos", "material_textil"],
    "source_codes": [1, 5],
    "unreachable_category_ids": ["terrenos_edificios_estructuras_y_vias"],
    "artifacts": {},
    "libraries": {"scikit-learn": "1.9.0"},
    "hyperparameters": {"max_features": 8},
    "training": {"rows_trained": 10},
    "metrics": {"accuracy": 0.5},
    "divergence": {"rate": 0.000386},
    "parity_count": 1,
    "confidence_tolerance": 1e-06,
}


def _write(root: Path, *, manifest=None, weights=b"weights", parity=None):
    root.mkdir(parents=True, exist_ok=True)
    payload = json.loads(json.dumps(manifest if manifest is not None else GOOD_MANIFEST))
    (root / "pipeline.joblib").write_bytes(weights)
    payload.setdefault("artifacts", {})
    if payload["artifacts"] == {}:
        payload["artifacts"] = {"pipeline.joblib": hashlib.sha256(weights).hexdigest()}
    rows = (
        parity
        if parity is not None
        else [
            {
                "description": "Arroz",
                "normalized": "arroz",
                "category": "animales_vivos",
                "confidence": 0.75,
            }
        ]
    )
    (root / "parity.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    (root / "manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return root


def test_it_reads_a_well_formed_bundle(tmp_path):
    bundle = read_bundle(_write(tmp_path / "b"))

    assert bundle.manifest.version == "lr-ovr-8-20260830-deadbeef"
    assert bundle.manifest.classes == ("animales_vivos", "material_textil")
    assert bundle.manifest.source_codes == (1, 5)


def test_it_refuses_a_directory_that_is_not_a_bundle(tmp_path):
    (tmp_path / "empty").mkdir()

    with pytest.raises(BundleError, match=r"manifest.json"):
        read_bundle(tmp_path / "empty")


def test_it_refuses_an_unknown_schema(tmp_path):
    manifest = {**GOOD_MANIFEST, "schema": "einvoice.tier1-bundle/99"}

    with pytest.raises(BundleError, match="schema"):
        read_bundle(_write(tmp_path / "b", manifest=manifest))


def test_it_refuses_classes_and_source_codes_of_different_lengths(tmp_path):
    manifest = {**GOOD_MANIFEST, "source_codes": [1]}

    with pytest.raises(BundleError, match="source_codes"):
        read_bundle(_write(tmp_path / "b", manifest=manifest))


def test_verify_artifacts_refuses_altered_weights(tmp_path):
    bundle = read_bundle(_write(tmp_path / "b"))
    (bundle.root / "pipeline.joblib").write_bytes(b"tampered")

    with pytest.raises(BundleError, match=r"pipeline.joblib"):
        bundle.verify_artifacts()


def test_verify_artifacts_refuses_a_missing_file(tmp_path):
    bundle = read_bundle(_write(tmp_path / "b"))
    (bundle.root / "pipeline.joblib").unlink()

    with pytest.raises(BundleError, match="missing"):
        bundle.verify_artifacts()


def test_verify_cleaning_refuses_a_different_transformation(tmp_path):
    bundle = read_bundle(_write(tmp_path / "b"))

    with pytest.raises(BundleError, match="cleaning"):
        bundle.verify_cleaning({"x": "b" * 64})


def test_verify_normalization_accepts_a_matching_fingerprint(tmp_path):
    bundle = read_bundle(_write(tmp_path / "b"))

    bundle.verify_normalization({"conservative": "c" * 64})


def test_verify_normalization_accepts_the_fingerprint_a_former_name_recorded(tmp_path):
    bundle = read_bundle(_write(tmp_path / "b"))

    bundle.verify_normalization({"renamed": "e" * 64, "conservative": "c" * 64})


def test_verify_normalization_refuses_a_different_fingerprint(tmp_path):
    bundle = read_bundle(_write(tmp_path / "b"))

    with pytest.raises(BundleError, match="normalization has changed"):
        bundle.verify_normalization({"conservative": "d" * 64})


def test_verify_normalization_refuses_a_normalization_of_another_name(tmp_path):
    bundle = read_bundle(_write(tmp_path / "b"))

    with pytest.raises(BundleError, match="the run normalizes with 'aggressive'"):
        bundle.verify_normalization({"aggressive": "c" * 64})


def test_verify_taxonomy_refuses_a_different_version(tmp_path):
    bundle = read_bundle(_write(tmp_path / "b"))

    with pytest.raises(BundleError, match="taxonomy"):
        bundle.verify_taxonomy("v2")


def test_verify_parity_accepts_a_classifier_that_still_agrees(tmp_path):
    bundle = read_bundle(_write(tmp_path / "b"))

    bundle.verify_parity(_Fake({"arroz": ("animales_vivos", 0.75)}))


def test_verify_parity_refuses_a_changed_category(tmp_path):
    bundle = read_bundle(_write(tmp_path / "b"))

    with pytest.raises(BundleError, match="parity"):
        bundle.verify_parity(_Fake({"arroz": ("material_textil", 0.75)}))


def test_verify_parity_refuses_a_confidence_outside_the_tolerance(tmp_path):
    bundle = read_bundle(_write(tmp_path / "b"))

    with pytest.raises(BundleError, match="parity"):
        bundle.verify_parity(_Fake({"arroz": ("animales_vivos", 0.76)}))


def test_verify_parity_accepts_a_confidence_inside_the_tolerance(tmp_path):
    bundle = read_bundle(_write(tmp_path / "b"))

    bundle.verify_parity(_Fake({"arroz": ("animales_vivos", 0.75 + 5e-07)}))


def test_a_parity_row_with_no_category_expects_a_decline(tmp_path):
    rows = [{"description": "  ", "normalized": "", "category": None, "confidence": None}]
    bundle = read_bundle(_write(tmp_path / "b", parity=rows))

    bundle.verify_parity(_Fake({}))
    with pytest.raises(BundleError, match="parity"):
        bundle.verify_parity(_Fake({"": ("animales_vivos", 0.9)}))


def test_it_refuses_a_manifest_with_a_missing_required_key(tmp_path):
    manifest = {**GOOD_MANIFEST}
    del manifest["version"]

    with pytest.raises(BundleError, match="missing"):
        read_bundle(_write(tmp_path / "b", manifest=manifest))


def test_it_refuses_empty_classes(tmp_path):
    manifest = {**GOOD_MANIFEST, "classes": [], "source_codes": []}

    with pytest.raises(BundleError, match="classes"):
        read_bundle(_write(tmp_path / "b", manifest=manifest))


def test_it_refuses_when_parity_row_count_does_not_match_manifest(tmp_path):
    bundle = read_bundle(
        _write(
            tmp_path / "b",
            parity=[
                {
                    "description": "A",
                    "normalized": "a",
                    "category": "animales_vivos",
                    "confidence": 0.9,
                },
                {
                    "description": "B",
                    "normalized": "b",
                    "category": "material_textil",
                    "confidence": 0.8,
                },
            ],
        )
    )

    with pytest.raises(BundleError, match="parity"):
        bundle.parity_rows()


def test_it_refuses_when_parity_jsonl_is_missing(tmp_path):
    bundle = read_bundle(_write(tmp_path / "b"))
    (bundle.root / "parity.jsonl").unlink()

    with pytest.raises(BundleError, match="parity"):
        bundle.parity_rows()


def test_it_refuses_malformed_manifest_json(tmp_path):
    root = tmp_path / "b"
    root.mkdir(parents=True, exist_ok=True)
    (root / "pipeline.joblib").write_bytes(b"weights")
    (root / "parity.jsonl").write_text("{}", encoding="utf-8")
    (root / "manifest.json").write_text('{"invalid json"', encoding="utf-8")

    with pytest.raises(BundleError, match="JSON"):
        read_bundle(root)


def test_verify_parity_refuses_when_model_declines_on_a_row_with_a_category(tmp_path):
    rows = [
        {
            "description": "Arroz",
            "normalized": "arroz",
            "category": "animales_vivos",
            "confidence": 0.75,
        }
    ]
    bundle = read_bundle(_write(tmp_path / "b", parity=rows))

    with pytest.raises(BundleError, match="parity"):
        bundle.verify_parity(_Fake({}))


def test_it_refuses_non_numeric_source_codes(tmp_path):
    manifest = {**GOOD_MANIFEST, "source_codes": ["not_a_number"]}

    with pytest.raises(BundleError, match="source_codes"):
        read_bundle(_write(tmp_path / "b", manifest=manifest))


def test_it_refuses_source_codes_of_the_wrong_shape_entirely(tmp_path):
    manifest = {**GOOD_MANIFEST, "source_codes": 5}

    with pytest.raises(BundleError, match="source_codes"):
        read_bundle(_write(tmp_path / "b", manifest=manifest))


def test_it_refuses_non_integer_parity_count(tmp_path):
    manifest = {**GOOD_MANIFEST, "parity_count": "not_a_number"}

    with pytest.raises(BundleError, match="parity_count"):
        read_bundle(_write(tmp_path / "b", manifest=manifest))


def test_it_refuses_non_float_confidence_tolerance(tmp_path):
    manifest = {**GOOD_MANIFEST, "confidence_tolerance": "not_a_number"}

    with pytest.raises(BundleError, match="confidence_tolerance"):
        read_bundle(_write(tmp_path / "b", manifest=manifest))


def test_verify_parity_refuses_when_classifier_returns_fewer_answers_than_inputs(tmp_path):
    rows = [
        {
            "description": "Arroz",
            "normalized": "arroz",
            "category": "animales_vivos",
            "confidence": 0.75,
        },
        {
            "description": "Maiz",
            "normalized": "maiz",
            "category": "material_textil",
            "confidence": 0.8,
        },
    ]
    bundle = read_bundle(
        _write(tmp_path / "b", parity=rows, manifest={**GOOD_MANIFEST, "parity_count": 2})
    )

    with pytest.raises(BundleError, match="parity"):
        bundle.verify_parity(_FakeTruncating({"arroz": ("animales_vivos", 0.75)}))


def _top_level_imports(relative_path: str) -> set[str]:
    import ast

    source = (Path(__file__).resolve().parents[2] / relative_path).read_text(encoding="utf-8")
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    return imported


def test_the_reader_imports_nothing_from_training():
    imported = _top_level_imports("einvoice/bundles.py")

    assert "training" not in imported
    assert "classifier" not in imported
    assert "sklearn" not in imported


def test_the_tier1_adapter_imports_nothing_from_training():
    imported = _top_level_imports("einvoice/tier1.py")

    assert "training" not in imported
    assert "classifier" not in imported


class _Fake:
    def __init__(self, answers):
        self._answers = answers

    def classify_batch(self, items):
        from einvoice.types import Prediction

        out = []
        for text, _ in items:
            answer = self._answers.get(text)
            out.append([Prediction(category=answer[0], confidence=answer[1])] if answer else [])
        return out


class _FakeTruncating:
    def __init__(self, answers):
        self._answers = answers

    def classify_batch(self, items):
        from einvoice.types import Prediction

        out = []
        for text, _ in items:
            answer = self._answers.get(text)
            if answer:
                out.append([Prediction(category=answer[0], confidence=answer[1])])
        return out
