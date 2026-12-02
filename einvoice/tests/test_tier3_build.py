from __future__ import annotations

import dataclasses
import json
from datetime import date

import numpy
import pytest

from einvoice.normalize import behaviour_fingerprint, get_normalization
from einvoice.tier3 import Tier3Classifier
from einvoice.tier3_build import Tier3BuildError, build_tier3_model
from einvoice.tier3_models import TIER3_PARITY_NAME, read_tier3_model
from taxonomy.schema import Category, Taxonomy

LABELS = ["animales_vivos", "material_textil"]


def _taxonomy():
    return Taxonomy(
        version="v1",
        categories=[
            Category(id="animales_vivos", name="A", description="A", source_code=1),
            Category(id="material_textil", name="B", description="B", source_code=5),
            Category(id="material_mineral", name="C", description="C", source_code=4),
        ],
    )


def _slice_rows(normalization, n, offset=0):
    rows = []
    for i in range(n):
        idx = i + offset
        if i % 2 == 0:
            rows.append(
                {
                    "normalized": normalization.apply(f"animal numero {idx}"),
                    "category": "animales_vivos",
                }
            )
        else:
            rows.append(
                {
                    "normalized": normalization.apply(f"tela numero {idx}"),
                    "category": "material_textil",
                }
            )
    return rows


def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def _export(
    tmp_path,
    *,
    labels=LABELS,
    normalization_name="conservative",
    normalization_fingerprint_value=None,
    calibration_rows=None,
    holdout_rows=None,
    calibration_fraction=0.1,
    holdout_fraction=0.1,
    seed=0,
    remainder_count=200,
):
    root = tmp_path / "export"
    root.mkdir(parents=True, exist_ok=True)
    (root / "model.onnx").write_bytes(b"not a real graph")
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")

    normalization = get_normalization(normalization_name)
    if normalization_fingerprint_value is None:
        normalization_fingerprint_value = behaviour_fingerprint(normalization)

    if calibration_rows is None:
        calibration_rows = _slice_rows(normalization, 30)
    if holdout_rows is None:
        holdout_rows = _slice_rows(normalization, 10, offset=1000)

    _write_jsonl(root / "calibration.jsonl", calibration_rows)
    _write_jsonl(root / "holdout.jsonl", holdout_rows)

    export = {
        "base_model_id": "distilbert-base-multilingual-cased",
        "labels": list(labels),
        "max_seq_length": 128,
        "pad_id": 0,
        "pad_token": "[PAD]",
        "opset": 17,
        "taxonomy_version": "v1",
        "normalization": normalization_name,
        "normalization_fingerprint": normalization_fingerprint_value,
        "split": {
            "calibration_fraction": calibration_fraction,
            "holdout_fraction": holdout_fraction,
            "seed": seed,
            "counts": {
                "remainder": remainder_count,
                "calibration": len(calibration_rows),
                "holdout": len(holdout_rows),
            },
        },
        "rows": remainder_count + len(calibration_rows) + len(holdout_rows),
        "epochs": 3,
        "libraries": {"torch": "2.13.0"},
        "torch_onnx_divergence": 1e-7,
    }
    (root / "export.json").write_text(json.dumps(export, ensure_ascii=False), encoding="utf-8")
    return root


class _Head:
    label_count = len(LABELS)

    def logits(self, texts):
        rows = []
        for i, text in enumerate(texts):
            animal = 3.0 if "animal" in text else 0.0
            textile = 3.0 if "tela" in text else 0.0
            rows.append([animal + (i % 5) * 0.1, textile + (i % 3) * 0.1])
        return numpy.asarray(rows, dtype=numpy.float32)


def _build(tmp_path):
    return build_tier3_model(
        _export(tmp_path),
        out_dir=tmp_path / "artifact",
        taxonomy=_taxonomy(),
        normalization=get_normalization("conservative"),
        head_factory=lambda model, threads=None: _Head(),
        build_date=date(2026, 9, 14),
    )


def test_a_build_writes_a_readable_artifact(tmp_path):
    model = _build(tmp_path)

    reread = read_tier3_model(model.root)
    assert reread.manifest.labels == tuple(LABELS)
    assert reread.manifest.normalization_fingerprint == behaviour_fingerprint(
        get_normalization("conservative")
    )


def test_the_graph_and_tokenizer_are_copied_in_and_hashed(tmp_path):
    model = _build(tmp_path)

    assert (model.root / "model.onnx").exists()
    assert (model.root / "tokenizer.json").exists()
    model.verify_artifacts()


def test_an_export_trained_under_another_normalization_is_refused(tmp_path):
    with pytest.raises(Tier3BuildError, match="must not be served under another"):
        build_tier3_model(
            _export(tmp_path, normalization_fingerprint_value="not-a-real-fingerprint"),
            out_dir=tmp_path / "artifact",
            taxonomy=_taxonomy(),
            normalization=get_normalization("conservative"),
            head_factory=lambda model, threads=None: _Head(),
        )


def test_unreachable_categories_are_computed_from_the_taxonomy(tmp_path):
    model = _build(tmp_path)

    assert model.manifest.unreachable_category_ids == ("material_mineral",)


def test_a_calibrator_is_fitted_and_lands_on_the_manifest(tmp_path):
    model = _build(tmp_path)

    assert model.manifest.calibration is not None
    assert model.manifest.calibration["method"] == "isotonic"


def test_parity_is_recorded_against_the_calibrated_classifier(tmp_path):
    model = _build(tmp_path)
    rows = [
        json.loads(line)
        for line in (model.root / TIER3_PARITY_NAME).read_text(encoding="utf-8").splitlines()
    ]
    uncalibrated = dataclasses.replace(
        model, manifest=dataclasses.replace(model.manifest, calibration=None)
    )
    raw = Tier3Classifier(uncalibrated, _Head()).classify_batch(
        [(row["normalized"], {}) for row in rows]
    )

    assert rows, "the build recorded no parity rows"
    assert all(answer[0].confidence < 1.0 for answer in raw)
    assert all(row["confidence"] == 1.0 for row in rows)


@pytest.mark.parametrize("with_holdout", [True, False], ids=["holdout", "no-holdout"])
def test_parity_is_drawn_from_the_holdout_and_from_calibration_only_without_one(
    tmp_path, with_holdout
):
    normalization = get_normalization("conservative")
    holdout = _slice_rows(normalization, 10, offset=1000) if with_holdout else []
    model = build_tier3_model(
        _export(tmp_path, holdout_rows=holdout),
        out_dir=tmp_path / "artifact",
        taxonomy=_taxonomy(),
        normalization=normalization,
        head_factory=lambda model, threads=None: _Head(),
        build_date=date(2026, 9, 14),
    )
    texts = [
        json.loads(line)["normalized"]
        for line in (model.root / TIER3_PARITY_NAME).read_text(encoding="utf-8").splitlines()
    ]

    source = holdout or _slice_rows(normalization, 30)
    assert texts == [row["normalized"] for row in source]
    assert model.manifest.parity_count == len(source)


def test_a_freshly_built_artifact_verifies_its_own_parity(tmp_path):
    model = _build(tmp_path)
    reread = read_tier3_model(model.root)

    reread.verify_parity(Tier3Classifier(reread, _Head()))


def test_the_version_differs_only_when_the_calibration_map_differs():
    from einvoice.tier3_build import _version

    inputs = {
        "name": "tier3.model",
        "model_digest": "m" * 64,
        "tokenizer_digest": "t" * 64,
        "labels": ("animales_vivos", "material_textil"),
        "pad_id": 0,
        "pad_token": "[PAD]",
        "normalization_fingerprint_value": "n" * 64,
        "taxonomy_version": "v1",
        "calibration_fraction": 0.1,
        "holdout_fraction": 0.1,
        "seed": 0,
        "max_seq_length": 128,
        "build_date": date(2026, 9, 14),
    }
    knots = {"method": "isotonic", "x": [0.0, 1.0], "y": [0.0, 0.5]}

    uncalibrated = _version(calibration=None, **inputs)
    calibrated = _version(calibration=knots, **inputs)
    reproduced = _version(calibration=None, **inputs)
    different_tokenizer = _version(calibration=None, **{**inputs, "tokenizer_digest": "z" * 64})

    assert uncalibrated != calibrated
    assert uncalibrated == reproduced
    assert different_tokenizer != uncalibrated


def test_the_version_is_stable_for_identical_inputs(tmp_path):
    a = _build(tmp_path / "a")
    b = _build(tmp_path / "b")

    assert a.manifest.version == b.manifest.version


def test_a_non_empty_output_directory_is_refused(tmp_path):
    out = tmp_path / "artifact"
    out.mkdir(parents=True)
    (out / "leftover.txt").write_text("x", encoding="utf-8")

    with pytest.raises(Tier3BuildError, match="not empty"):
        build_tier3_model(
            _export(tmp_path),
            out_dir=out,
            taxonomy=_taxonomy(),
            normalization=get_normalization("conservative"),
            head_factory=lambda model, threads=None: _Head(),
        )


def test_an_export_whose_labels_the_taxonomy_does_not_carry_is_refused(tmp_path):
    with pytest.raises(Tier3BuildError, match="not_a_category"):
        build_tier3_model(
            _export(tmp_path, labels=["animales_vivos", "not_a_category"]),
            out_dir=tmp_path / "artifact",
            taxonomy=_taxonomy(),
            normalization=get_normalization("conservative"),
            head_factory=lambda model, threads=None: _Head(),
        )


def test_an_export_directory_with_no_export_record_is_refused(tmp_path):
    root = tmp_path / "export"
    root.mkdir(parents=True)

    with pytest.raises(Tier3BuildError, match="does not exist"):
        build_tier3_model(
            root,
            out_dir=tmp_path / "artifact",
            taxonomy=_taxonomy(),
            normalization=get_normalization("conservative"),
            head_factory=lambda model, threads=None: _Head(),
        )


def test_a_malformed_export_record_is_refused(tmp_path):
    root = _export(tmp_path)
    (root / "export.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(Tier3BuildError, match="not valid JSON"):
        build_tier3_model(
            root,
            out_dir=tmp_path / "artifact",
            taxonomy=_taxonomy(),
            normalization=get_normalization("conservative"),
            head_factory=lambda model, threads=None: _Head(),
        )


def test_an_export_record_missing_a_required_key_is_refused(tmp_path):
    root = _export(tmp_path)
    export = json.loads((root / "export.json").read_text(encoding="utf-8"))
    del export["pad_id"]
    (root / "export.json").write_text(json.dumps(export), encoding="utf-8")

    with pytest.raises(Tier3BuildError, match="pad_id"):
        build_tier3_model(
            root,
            out_dir=tmp_path / "artifact",
            taxonomy=_taxonomy(),
            normalization=get_normalization("conservative"),
            head_factory=lambda model, threads=None: _Head(),
        )


def test_a_missing_model_graph_is_refused(tmp_path):
    root = _export(tmp_path)
    (root / "model.onnx").unlink()

    with pytest.raises(Tier3BuildError, match=r"model.onnx"):
        build_tier3_model(
            root,
            out_dir=tmp_path / "artifact",
            taxonomy=_taxonomy(),
            normalization=get_normalization("conservative"),
            head_factory=lambda model, threads=None: _Head(),
        )


def test_a_calibration_row_count_that_disagrees_with_the_record_is_refused(tmp_path):
    normalization = get_normalization("conservative")
    root = _export(tmp_path, calibration_rows=_slice_rows(normalization, 30))
    _write_jsonl(root / "calibration.jsonl", _slice_rows(normalization, 5))

    with pytest.raises(Tier3BuildError, match=r"calibration.jsonl"):
        build_tier3_model(
            root,
            out_dir=tmp_path / "artifact",
            taxonomy=_taxonomy(),
            normalization=normalization,
            head_factory=lambda model, threads=None: _Head(),
        )


def test_a_nonzero_calibration_fraction_with_an_empty_calibration_file_is_refused(tmp_path):
    root = _export(tmp_path, calibration_rows=[], calibration_fraction=0.1)

    with pytest.raises(Tier3BuildError, match="calibration_fraction"):
        build_tier3_model(
            root,
            out_dir=tmp_path / "artifact",
            taxonomy=_taxonomy(),
            normalization=get_normalization("conservative"),
            head_factory=lambda model, threads=None: _Head(),
        )


def test_an_export_with_no_calibration_and_no_holdout_rows_is_refused_a_default_parity_build(
    tmp_path,
):
    root = _export(tmp_path, calibration_rows=[], holdout_rows=[], calibration_fraction=0.0)

    with pytest.raises(Tier3BuildError, match="nothing to record a parity fixture from"):
        build_tier3_model(
            root,
            out_dir=tmp_path / "artifact",
            taxonomy=_taxonomy(),
            normalization=get_normalization("conservative"),
            head_factory=lambda model, threads=None: _Head(),
        )


def test_an_explicit_parity_count_of_zero_stays_legal_with_no_slices(tmp_path):
    root = _export(tmp_path, calibration_rows=[], holdout_rows=[], calibration_fraction=0.0)

    model = build_tier3_model(
        root,
        out_dir=tmp_path / "artifact",
        taxonomy=_taxonomy(),
        normalization=get_normalization("conservative"),
        head_factory=lambda model, threads=None: _Head(),
        parity_count=0,
    )

    assert model.manifest.parity_count == 0
    assert model.manifest.calibration is None


def _read_export(root):
    return json.loads((root / "export.json").read_text(encoding="utf-8"))


def _write_export(root, export):
    (root / "export.json").write_text(json.dumps(export), encoding="utf-8")


def _null_pad_id(root):
    export = _read_export(root)
    export["pad_id"] = None
    _write_export(root, export)


def _string_max_seq_length(root):
    export = _read_export(root)
    export["max_seq_length"] = "abc"
    _write_export(root, export)


def _string_calibration_fraction(root):
    export = _read_export(root)
    export["split"]["calibration_fraction"] = "abc"
    _write_export(root, export)


def _null_calibration_count(root):
    export = _read_export(root)
    export["split"]["counts"]["calibration"] = None
    _write_export(root, export)


def _string_opset(root):
    export = _read_export(root)
    export["opset"] = "abc"
    _write_export(root, export)


def _truncate_calibration_file(root):
    path = root / "calibration.jsonl"
    text = path.read_text(encoding="utf-8")
    path.write_text(text[:20], encoding="utf-8")


def _drop_normalized_from_first_calibration_row(root):
    path = root / "calibration.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    del first["normalized"]
    lines[0] = json.dumps(first)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _non_utf8_export_record(root):
    path = root / "export.json"
    path.write_bytes(path.read_bytes()[:-1] + b"\xff")


@pytest.mark.parametrize(
    "corrupt,match",
    [
        pytest.param(_null_pad_id, "pad_id", id="pad_id_null"),
        pytest.param(_string_max_seq_length, "max_seq_length", id="max_seq_length_string"),
        pytest.param(
            _string_calibration_fraction,
            "calibration_fraction",
            id="calibration_fraction_string",
        ),
        pytest.param(_null_calibration_count, "counts.calibration", id="counts_calibration_null"),
        pytest.param(_string_opset, "opset", id="opset_string"),
        pytest.param(_truncate_calibration_file, "line", id="calibration_jsonl_truncated"),
        pytest.param(
            _drop_normalized_from_first_calibration_row,
            "normalized",
            id="calibration_row_missing_normalized",
        ),
        pytest.param(_non_utf8_export_record, "UTF-8", id="export_json_not_utf8"),
    ],
)
def test_a_malformed_export_field_is_refused_with_a_named_message(tmp_path, corrupt, match):
    root = _export(tmp_path)
    corrupt(root)

    with pytest.raises(Tier3BuildError, match=match):
        build_tier3_model(
            root,
            out_dir=tmp_path / "artifact",
            taxonomy=_taxonomy(),
            normalization=get_normalization("conservative"),
            head_factory=lambda model, threads=None: _Head(),
        )


class _ConstantHead:
    label_count = len(LABELS)

    def logits(self, texts):
        return numpy.asarray([[1.0, 0.0] for _ in texts], dtype=numpy.float32)


def test_a_refused_build_leaves_no_partial_artifact_behind(tmp_path):
    out = tmp_path / "artifact"
    with pytest.raises(Tier3BuildError, match="no calibrator could be fitted"):
        build_tier3_model(
            _export(tmp_path),
            out_dir=out,
            taxonomy=_taxonomy(),
            normalization=get_normalization("conservative"),
            head_factory=lambda model, threads=None: _ConstantHead(),
        )

    for name in ("model.onnx", "tokenizer.json", "holdout.jsonl", "parity.jsonl", "manifest.json"):
        assert not (out / name).exists(), f"{name} survived a refused build"


class _RaisingHead:
    label_count = len(LABELS)

    def logits(self, texts):
        raise RuntimeError("the graph blew up")


def test_a_build_whose_head_raises_leaves_no_partial_artifact_behind(tmp_path):
    out = tmp_path / "artifact"
    with pytest.raises(RuntimeError, match="the graph blew up"):
        build_tier3_model(
            _export(tmp_path),
            out_dir=out,
            taxonomy=_taxonomy(),
            normalization=get_normalization("conservative"),
            head_factory=lambda model, threads=None: _RaisingHead(),
        )

    for name in ("model.onnx", "tokenizer.json", "holdout.jsonl", "parity.jsonl", "manifest.json"):
        assert not (out / name).exists(), f"{name} survived a build whose head raised"


def test_a_head_factory_that_fails_is_reported_as_a_build_error(tmp_path):
    out = tmp_path / "artifact"

    def _broken_head_factory(model, threads=None):
        raise OSError("graph corrupt")

    with pytest.raises(Tier3BuildError, match="graph corrupt"):
        build_tier3_model(
            _export(tmp_path),
            out_dir=out,
            taxonomy=_taxonomy(),
            normalization=get_normalization("conservative"),
            head_factory=_broken_head_factory,
        )

    for name in ("model.onnx", "tokenizer.json", "holdout.jsonl", "parity.jsonl", "manifest.json"):
        assert not (out / name).exists(), f"{name} survived a broken head_factory"


def test_the_manifest_records_how_the_export_was_split(tmp_path):
    root = _export(tmp_path)
    record = json.loads((root / "export.json").read_text(encoding="utf-8"))
    record["split"].update({"by": "group", "min_tokens": 1})
    (root / "export.json").write_text(json.dumps(record), encoding="utf-8")

    model = build_tier3_model(
        root,
        out_dir=tmp_path / "artifact",
        taxonomy=_taxonomy(),
        normalization=get_normalization("conservative"),
        head_factory=lambda model, threads=None: _Head(),
        build_date=date(2026, 9, 14),
    )

    assert model.manifest.training["split_by"] == "group"
    assert model.manifest.training["min_tokens"] == 1


def test_an_export_from_before_the_split_was_recorded_reads_as_split_by_content(tmp_path):
    model = _build(tmp_path)

    assert model.manifest.training["split_by"] == "content"
    assert model.manifest.training["min_tokens"] is None


def _edit_export(change):
    def corrupt(root):
        export = _read_export(root)
        change(export)
        _write_export(root, export)

    return corrupt


def _drop_last_holdout_row(root):
    path = root / "holdout.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    "corrupt,match",
    [
        pytest.param(
            lambda root: _write_export(root, ["not", "an", "object"]),
            r"export\.json does not hold a JSON object$",
            id="record_not_an_object",
        ),
        pytest.param(
            _edit_export(lambda e: e.update(split=[])),
            r"export\.json's 'split' is not a mapping$",
            id="split_not_a_mapping",
        ),
        pytest.param(
            _edit_export(lambda e: e["split"].pop("seed")),
            r"export\.json's 'split' is missing 'seed'$",
            id="split_missing_seed",
        ),
        pytest.param(
            _edit_export(lambda e: e["split"].update(counts=3)),
            r"export\.json's 'split\.counts' is not a mapping$",
            id="counts_not_a_mapping",
        ),
        pytest.param(
            _edit_export(lambda e: e["split"]["counts"].pop("holdout")),
            r"export\.json's 'split\.counts' is missing 'holdout'$",
            id="counts_missing_holdout",
        ),
        pytest.param(
            _edit_export(lambda e: e.update(labels=[])),
            r"export\.json's 'labels' must be a non-empty list$",
            id="labels_empty",
        ),
        pytest.param(
            _edit_export(lambda e: e.update(labels="animales_vivos")),
            r"export\.json's 'labels' must be a non-empty list$",
            id="labels_not_a_list",
        ),
        pytest.param(
            _edit_export(lambda e: e.update(labels=["animales_vivos", 5])),
            r"export\.json's 'labels' must all be strings, got 5$",
            id="label_not_a_string",
        ),
        pytest.param(
            _drop_last_holdout_row,
            r"^holdout\.jsonl holds 9 rows, the export records 10$",
            id="holdout_count_disagrees",
        ),
    ],
)
def test_a_malformed_export_shape_is_refused_with_its_own_message(tmp_path, corrupt, match):
    root = _export(tmp_path)
    corrupt(root)

    with pytest.raises(Tier3BuildError, match=match):
        build_tier3_model(
            root,
            out_dir=tmp_path / "artifact",
            taxonomy=_taxonomy(),
            normalization=get_normalization("conservative"),
            head_factory=lambda model, threads=None: _Head(),
        )


def test_a_blank_calibration_row_is_drawn_but_not_scored(tmp_path):
    normalization = get_normalization("conservative")
    rows = [*_slice_rows(normalization, 30), {"normalized": "   ", "category": "animales_vivos"}]

    with pytest.raises(
        Tier3BuildError,
        match=(
            r"^a nonzero calibration_fraction=0\.1 drew 31 calibration rows, 30 of them "
            r"scored, but no calibrator could be fitted from them$"
        ),
    ):
        build_tier3_model(
            _export(tmp_path, calibration_rows=rows),
            out_dir=tmp_path / "artifact",
            taxonomy=_taxonomy(),
            normalization=normalization,
            head_factory=lambda model, threads=None: _ConstantHead(),
        )
