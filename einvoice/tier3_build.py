from __future__ import annotations

import hashlib
import json
import platform
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy

from einvoice.calibration import fit_isotonic
from einvoice.embeddings import sha256_file
from einvoice.normalize import NormalizationConfig, recorded_fingerprints
from einvoice.normalize import behaviour_fingerprint as normalization_fingerprint
from einvoice.splits import dedupe_by_content, stride_sample
from einvoice.tier3 import Tier3Classifier
from einvoice.tier3_models import (
    CALIBRATION_NAME,
    EXPORT_RECORD_NAME,
    HOLDOUT_NAME,
    MODEL_NAME,
    SCORE_RULE,
    TIER3_MANIFEST_NAME,
    TIER3_PARITY_NAME,
    TIER3_SCHEMA,
    TOKENIZER_NAME,
    OnnxSequenceClassifier,
    Tier3Manifest,
    Tier3Model,
    read_tier3_model,
)

DEFAULT_PARITY_COUNT = 200

DEFAULT_CONFIDENCE_TOLERANCE = 1e-4

_REQUIRED_EXPORT_KEYS = (
    "base_model_id",
    "labels",
    "max_seq_length",
    "pad_id",
    "pad_token",
    "opset",
    "normalization",
    "normalization_fingerprint",
    "split",
)
_REQUIRED_SPLIT_KEYS = ("calibration_fraction", "holdout_fraction", "seed", "counts")
_REQUIRED_SPLIT_COUNT_KEYS = ("remainder", "calibration", "holdout")
_REQUIRED_EXPORT_FILES = (MODEL_NAME, TOKENIZER_NAME, CALIBRATION_NAME, HOLDOUT_NAME)


class Tier3BuildError(Exception): ...


def _libraries() -> dict[str, str]:
    import onnxruntime
    import tokenizers

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "onnxruntime": onnxruntime.__version__,
        "tokenizers": tokenizers.__version__,
    }


def _require_int(value, *, record_path: Path, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise Tier3BuildError(f"{record_path}'s {field!r} must be an integer, got {value!r}")
    return value


def _require_str(value, *, record_path: Path, field: str) -> str:
    if not isinstance(value, str):
        raise Tier3BuildError(f"{record_path}'s {field!r} must be a string, got {value!r}")
    return value


def _require_fraction(value, *, record_path: Path, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Tier3BuildError(f"{record_path}'s {field!r} must be a number, got {value!r}")
    if not (0 <= value < 1):
        raise Tier3BuildError(f"{record_path}'s {field!r} must be within [0, 1), got {value!r}")
    return float(value)


def _read_jsonl(path: Path) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise Tier3BuildError(f"{path} is not valid UTF-8: {e}") from None
    rows = []
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise Tier3BuildError(f"{path} line {number} is not valid JSON: {e}") from None
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("normalized"), str)
            or not isinstance(row.get("category"), str)
        ):
            raise Tier3BuildError(
                f"{path} line {number} must be an object carrying a string "
                f"'normalized' and a string 'category', got {row!r}"
            )
        rows.append(row)
    return rows


def _read_record(export_dir: Path, record_path: Path) -> dict:
    if not record_path.exists():
        raise Tier3BuildError(f"{record_path} does not exist: {export_dir} is not a tier-3 export")
    try:
        text = record_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise Tier3BuildError(f"{record_path} is not valid UTF-8: {e}") from None
    try:
        export = json.loads(text)
    except json.JSONDecodeError as e:
        raise Tier3BuildError(f"{record_path} is not valid JSON: {e}") from None
    if not isinstance(export, dict):
        raise Tier3BuildError(f"{record_path} does not hold a JSON object")
    return export


def _require_keys(mapping: dict, keys: Sequence[str], *, record_path: Path, where: str) -> None:
    for key in keys:
        if key not in mapping:
            raise Tier3BuildError(f"{record_path}{where} is missing {key!r}")


def _require_mapping(value, *, record_path: Path, field: str) -> dict:
    if not isinstance(value, dict):
        raise Tier3BuildError(f"{record_path}'s {field!r} is not a mapping")
    return value


def _check_shape(export: dict, record_path: Path) -> None:
    _require_keys(export, _REQUIRED_EXPORT_KEYS, record_path=record_path, where="")
    split = _require_mapping(export["split"], record_path=record_path, field="split")
    _require_keys(split, _REQUIRED_SPLIT_KEYS, record_path=record_path, where="'s 'split'")
    counts = _require_mapping(split["counts"], record_path=record_path, field="split.counts")
    _require_keys(
        counts, _REQUIRED_SPLIT_COUNT_KEYS, record_path=record_path, where="'s 'split.counts'"
    )


def _check_field_types(export: dict, record_path: Path) -> None:
    split = export["split"]
    for field in ("base_model_id", "pad_token", "normalization", "normalization_fingerprint"):
        _require_str(export[field], record_path=record_path, field=field)
    for field in ("max_seq_length", "pad_id", "opset"):
        _require_int(export[field], record_path=record_path, field=field)
    _require_int(split["seed"], record_path=record_path, field="split.seed")
    for count_key in _REQUIRED_SPLIT_COUNT_KEYS:
        _require_int(
            split["counts"][count_key], record_path=record_path, field=f"split.counts.{count_key}"
        )
    for field in ("calibration_fraction", "holdout_fraction"):
        _require_fraction(split[field], record_path=record_path, field=f"split.{field}")

    if not isinstance(export["labels"], list) or not export["labels"]:
        raise Tier3BuildError(f"{record_path}'s 'labels' must be a non-empty list")
    for label in export["labels"]:
        if not isinstance(label, str):
            raise Tier3BuildError(f"{record_path}'s 'labels' must all be strings, got {label!r}")


def _check_against_build(
    export: dict, export_dir: Path, *, taxonomy, normalization: NormalizationConfig
) -> None:
    for filename in _REQUIRED_EXPORT_FILES:
        if not (export_dir / filename).exists():
            raise Tier3BuildError(f"{export_dir / filename} does not exist")

    known_categories = {category.id for category in taxonomy.categories}
    for label in export["labels"]:
        if label not in known_categories:
            raise Tier3BuildError(
                f"the export names label {label!r}, which taxonomy {taxonomy.version} "
                f"does not carry as a category id"
            )

    expected_fingerprint = normalization_fingerprint(normalization)
    if export["normalization_fingerprint"] not in recorded_fingerprints(normalization).values():
        raise Tier3BuildError(
            f"the export was trained under normalization {export['normalization']!r} "
            f"(fingerprint {export['normalization_fingerprint'][:12]}), this build "
            f"computes {normalization.name!r} (fingerprint {expected_fingerprint[:12]}): "
            f"a model fitted under one normalization must not be served under another"
        )


def _check_slices(export: dict, calibration_rows: list[dict], holdout_rows: list[dict]) -> None:
    split = export["split"]
    counts = split["counts"]
    if len(calibration_rows) != counts["calibration"]:
        raise Tier3BuildError(
            f"{CALIBRATION_NAME} holds {len(calibration_rows)} rows, the export "
            f"records {counts['calibration']}"
        )
    if len(holdout_rows) != counts["holdout"]:
        raise Tier3BuildError(
            f"{HOLDOUT_NAME} holds {len(holdout_rows)} rows, the export records {counts['holdout']}"
        )
    if split["calibration_fraction"] > 0 and not calibration_rows:
        raise Tier3BuildError(
            f"the export records a nonzero calibration_fraction="
            f"{split['calibration_fraction']} but {CALIBRATION_NAME} carries no rows"
        )


def _validate_export(
    export_dir: Path, *, taxonomy, normalization: NormalizationConfig
) -> tuple[dict, list[dict], list[dict]]:
    record_path = export_dir / EXPORT_RECORD_NAME
    export = _read_record(export_dir, record_path)
    _check_shape(export, record_path)
    _check_field_types(export, record_path)
    _check_against_build(export, export_dir, taxonomy=taxonomy, normalization=normalization)

    calibration_rows = _read_jsonl(export_dir / CALIBRATION_NAME)
    holdout_rows = _read_jsonl(export_dir / HOLDOUT_NAME)
    _check_slices(export, calibration_rows, holdout_rows)

    return export, calibration_rows, holdout_rows


def _version(
    *,
    name: str,
    model_digest: str,
    tokenizer_digest: str,
    labels: Sequence[str],
    pad_id: int,
    pad_token: str,
    normalization_fingerprint_value: str,
    taxonomy_version: str,
    calibration_fraction: float,
    holdout_fraction: float,
    seed: int,
    max_seq_length: int,
    calibration: dict | None,
    build_date: date,
) -> str:
    digest = hashlib.sha256()
    digest.update(TIER3_SCHEMA.encode("utf-8"))
    digest.update(model_digest.encode("utf-8"))
    digest.update(tokenizer_digest.encode("utf-8"))
    for label in labels:
        digest.update(b"\x1e")
        digest.update(label.encode("utf-8"))
    digest.update(normalization_fingerprint_value.encode("utf-8"))
    digest.update(taxonomy_version.encode("utf-8"))
    digest.update(
        json.dumps(
            {
                "pad_id": pad_id,
                "pad_token": pad_token,
                "calibration_fraction": calibration_fraction,
                "holdout_fraction": holdout_fraction,
                "seed": seed,
                "score_rule": SCORE_RULE,
                "max_seq_length": max_seq_length,
            },
            sort_keys=True,
        ).encode("utf-8")
    )
    if calibration is None:
        digest.update(b"no-calibration")
    else:
        digest.update(
            json.dumps(
                {"method": calibration["method"], "x": calibration["x"], "y": calibration["y"]},
                sort_keys=True,
            ).encode("utf-8")
        )
    digest.update(build_date.isoformat().encode("utf-8"))
    short = digest.hexdigest()[:8]
    return f"{name.replace('.', '-')}-{len(labels)}-{build_date:%Y%m%d}-{short}"


def _remove_written_files(out_dir: Path) -> None:
    for filename in (
        MODEL_NAME,
        TOKENIZER_NAME,
        HOLDOUT_NAME,
        TIER3_PARITY_NAME,
        TIER3_MANIFEST_NAME,
    ):
        path = out_dir / filename
        if path.exists():
            path.unlink()


@dataclass(frozen=True)
class _Tier3Build:
    out_dir: Path
    name: str
    taxonomy: Any
    normalization: NormalizationConfig
    fingerprint: str
    export: dict
    labels: list[str]
    model_digest: str
    tokenizer_digest: str
    calibration_count: int
    holdout_count: int
    build_date: date

    @property
    def split(self) -> dict:
        return self.export["split"]

    def version(self, calibration: dict | None) -> str:
        return _version(
            name=self.name,
            model_digest=self.model_digest,
            tokenizer_digest=self.tokenizer_digest,
            labels=self.labels,
            pad_id=int(self.export["pad_id"]),
            pad_token=str(self.export["pad_token"]),
            normalization_fingerprint_value=self.fingerprint,
            taxonomy_version=self.taxonomy.version,
            calibration_fraction=float(self.split["calibration_fraction"]),
            holdout_fraction=float(self.split["holdout_fraction"]),
            seed=int(self.split["seed"]),
            max_seq_length=int(self.export["max_seq_length"]),
            calibration=calibration,
            build_date=self.build_date,
        )

    def write_manifest(self, version: str, calibration: dict | None, parity_rows: int) -> None:
        out_dir, export, split = self.out_dir, self.export, self.split
        counts = split["counts"]
        label_set = set(self.labels)
        artifacts = {
            MODEL_NAME: self.model_digest,
            TOKENIZER_NAME: self.tokenizer_digest,
            HOLDOUT_NAME: sha256_file(out_dir / HOLDOUT_NAME),
        }
        parity_path = out_dir / TIER3_PARITY_NAME
        if parity_path.exists():
            artifacts[TIER3_PARITY_NAME] = sha256_file(parity_path)
        manifest = Tier3Manifest(
            schema=TIER3_SCHEMA,
            name=self.name,
            version=version,
            taxonomy_version=self.taxonomy.version,
            base_model_id=str(export["base_model_id"]),
            labels=tuple(self.labels),
            unreachable_category_ids=tuple(
                sorted(c.id for c in self.taxonomy.categories if c.id not in label_set)
            ),
            max_seq_length=int(export["max_seq_length"]),
            pad_id=int(export["pad_id"]),
            pad_token=str(export["pad_token"]),
            opset=int(export["opset"]),
            input_normalization=self.normalization.name,
            normalization_fingerprint=self.fingerprint,
            score_rule=SCORE_RULE,
            calibration=calibration,
            artifacts=artifacts,
            libraries=_libraries(),
            training={
                "corpus_count": (
                    int(counts["remainder"]) + int(counts["calibration"]) + int(counts["holdout"])
                ),
                "trained_count": int(counts["remainder"]),
                "calibration_count": self.calibration_count,
                "holdout_count": self.holdout_count,
                "seed": int(split["seed"]),
                "split_by": split.get("by", "content"),
                "min_tokens": split.get("min_tokens"),
                "build_date": self.build_date.isoformat(),
                "export_rows": export.get("rows"),
                "export_epochs": export.get("epochs"),
                "export_libraries": export.get("libraries", {}),
                "torch_onnx_divergence": export.get("torch_onnx_divergence"),
            },
            metrics={},
            parity_count=parity_rows,
            confidence_tolerance=DEFAULT_CONFIDENCE_TOLERANCE,
        )
        (out_dir / TIER3_MANIFEST_NAME).write_text(
            json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def _refuse_a_used_directory(out_dir: Path) -> None:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise Tier3BuildError(
            f"{out_dir} is not empty; build into a new directory so a partial "
            f"build cannot be mistaken for a complete one"
        )


def _fit_calibration(
    classifier: Tier3Classifier, calibration_rows: list[dict], calibration_fraction: float
) -> dict | None:
    if not calibration_rows:
        return None
    answers = classifier.classify_batch([(row["normalized"], {}) for row in calibration_rows])
    scores: list[float] = []
    correct: list[bool] = []
    for answer, row in zip(answers, calibration_rows):
        if not answer:
            continue
        scores.append(answer[0].confidence)
        correct.append(answer[0].category == row["category"])
    calibration = fit_isotonic(scores, correct)
    if calibration_fraction > 0 and calibration is None:
        raise Tier3BuildError(
            f"a nonzero calibration_fraction={calibration_fraction} drew "
            f"{len(calibration_rows)} calibration rows, {len(scores)} of them "
            f"scored, but no calibrator could be fitted from them"
        )
    return calibration


def _write_parity(
    out_dir: Path, calibrated: Tier3Classifier, candidates: list[dict], parity_count: int
) -> int:
    sampled = stride_sample(dedupe_by_content(candidates), parity_count)
    parity_texts = [row["normalized"] for row in sampled]
    parity_answers = calibrated.classify_batch([(text, {}) for text in parity_texts])
    (out_dir / TIER3_PARITY_NAME).write_text(
        "".join(
            json.dumps(
                {
                    "normalized": text,
                    "category": answer[0].category if answer else None,
                    "confidence": answer[0].confidence if answer else 0.0,
                },
                ensure_ascii=False,
            )
            + "\n"
            for text, answer in zip(parity_texts, parity_answers)
        ),
        encoding="utf-8",
    )
    return len(parity_texts)


def _build_into(
    build: _Tier3Build,
    *,
    calibration_rows: list[dict],
    holdout_rows: list[dict],
    parity_count: int,
    threads: int | None,
    head_factory,
) -> Tier3Model:
    out_dir = build.out_dir
    build.write_manifest(build.version(None), None, 0)
    model = read_tier3_model(out_dir)
    try:
        head = head_factory(model, threads=threads)
    except Exception as e:
        raise Tier3BuildError(f"the export's graph could not be loaded: {e}") from e
    calibration = _fit_calibration(
        Tier3Classifier(model, head),
        calibration_rows,
        float(build.split["calibration_fraction"]),
    )

    version = build.version(calibration)
    build.write_manifest(version, calibration, 0)
    calibrated = Tier3Classifier(read_tier3_model(out_dir), head)

    parity_rows = _write_parity(out_dir, calibrated, holdout_rows or calibration_rows, parity_count)
    build.write_manifest(version, calibration, parity_rows)
    return read_tier3_model(out_dir)


def build_tier3_model(
    export_dir: Path | str,
    *,
    out_dir: Path | str,
    taxonomy,
    normalization: NormalizationConfig,
    name: str = "tier3.model",
    parity_count: int = DEFAULT_PARITY_COUNT,
    build_date: date | None = None,
    threads: int | None = None,
    head_factory=None,
) -> Tier3Model:
    export_dir = Path(export_dir)
    out_dir = Path(out_dir)
    _refuse_a_used_directory(out_dir)
    build_date = build_date or datetime.now(UTC).date()
    if head_factory is None:
        head_factory = OnnxSequenceClassifier

    export, calibration_rows, holdout_rows = _validate_export(
        export_dir, taxonomy=taxonomy, normalization=normalization
    )
    if not calibration_rows and not holdout_rows and parity_count > 0:
        raise Tier3BuildError(
            "the export carries no calibration rows and no holdout rows, so "
            "there is nothing to record a parity fixture from; pass "
            "parity_count=0 to build without one"
        )
    labels = [str(label) for label in export["labels"]]
    fingerprint = normalization_fingerprint(normalization)

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(export_dir / MODEL_NAME, out_dir / MODEL_NAME)
        shutil.copyfile(export_dir / TOKENIZER_NAME, out_dir / TOKENIZER_NAME)
        (out_dir / HOLDOUT_NAME).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in holdout_rows),
            encoding="utf-8",
        )
        build = _Tier3Build(
            out_dir=out_dir,
            name=name,
            taxonomy=taxonomy,
            normalization=normalization,
            fingerprint=fingerprint,
            export=export,
            labels=labels,
            model_digest=sha256_file(out_dir / MODEL_NAME),
            tokenizer_digest=sha256_file(out_dir / TOKENIZER_NAME),
            calibration_count=len(calibration_rows),
            holdout_count=len(holdout_rows),
            build_date=build_date,
        )
        return _build_into(
            build,
            calibration_rows=calibration_rows,
            holdout_rows=holdout_rows,
            parity_count=parity_count,
            threads=threads,
            head_factory=head_factory,
        )
    except BaseException:
        _remove_written_files(out_dir)
        raise


__all__ = [
    "DEFAULT_CONFIDENCE_TOLERANCE",
    "DEFAULT_PARITY_COUNT",
    "Tier3BuildError",
    "build_tier3_model",
]
