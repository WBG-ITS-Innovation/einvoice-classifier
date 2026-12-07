from __future__ import annotations

import itertools
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy

TIER3_SCHEMA = "einvoice.tier3-model/1"

TIER3_MANIFEST_NAME = "manifest.json"
MODEL_NAME = "model.onnx"
TOKENIZER_NAME = "tokenizer.json"
EXPORT_RECORD_NAME = "export.json"
CALIBRATION_NAME = "calibration.jsonl"
HOLDOUT_NAME = "holdout.jsonl"
TIER3_PARITY_NAME = "parity.jsonl"

SCORE_RULE = "softmax/1"

_FIELDS = (
    "schema",
    "name",
    "version",
    "taxonomy_version",
    "base_model_id",
    "labels",
    "unreachable_category_ids",
    "max_seq_length",
    "pad_id",
    "pad_token",
    "opset",
    "input_normalization",
    "normalization_fingerprint",
    "score_rule",
    "calibration",
    "artifacts",
    "libraries",
    "training",
    "metrics",
    "parity_count",
    "confidence_tolerance",
)


class Tier3ModelError(Exception): ...


def _validate_calibration(calibration: Any) -> dict | None:
    if calibration is None:
        return None
    if not isinstance(calibration, dict):
        raise Tier3ModelError(f"manifest calibration is not a mapping: {calibration!r}")
    try:
        x = [float(v) for v in calibration["x"]]
        y = [float(v) for v in calibration["y"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise Tier3ModelError(f"manifest calibration is malformed: {exc}") from None
    if len(x) != len(y) or not x:
        raise Tier3ModelError(f"manifest calibration has {len(x)} x knots and {len(y)} y knots")
    if any(b <= a for a, b in itertools.pairwise(x)):
        raise Tier3ModelError("manifest calibration x knots must be strictly increasing")
    return {"method": calibration.get("method", "isotonic"), "x": x, "y": y}


def _check_header(payload: dict) -> None:
    missing = [name for name in _FIELDS if name not in payload]
    if missing:
        raise Tier3ModelError(f"manifest is missing {missing[0]!r}")

    if payload["schema"] != TIER3_SCHEMA:
        raise Tier3ModelError(
            f"unknown tier-3 model schema {payload['schema']!r}; this reader "
            f"speaks {TIER3_SCHEMA!r}"
        )
    if payload["score_rule"] != SCORE_RULE:
        raise Tier3ModelError(
            f"manifest names score_rule {payload['score_rule']!r}; this runtime "
            f"implements {SCORE_RULE!r}"
        )


def _numbers(payload: dict) -> tuple[int, int, int, int, float]:
    try:
        return (
            int(payload["max_seq_length"]),
            int(payload["pad_id"]),
            int(payload["opset"]),
            int(payload["parity_count"]),
            float(payload["confidence_tolerance"]),
        )
    except (TypeError, ValueError) as exc:
        raise Tier3ModelError(f"manifest holds a non-numeric field: {exc}") from None


def _collections(
    payload: dict,
) -> tuple[tuple[str, ...], tuple[str, ...], dict, dict, dict, dict]:
    try:
        if not isinstance(payload["labels"], list):
            raise TypeError("labels must be a list")
        labels = tuple(str(label) for label in payload["labels"])
        if not isinstance(payload["unreachable_category_ids"], list):
            raise TypeError("unreachable_category_ids must be a list")
        unreachable = tuple(payload["unreachable_category_ids"])
        return (
            labels,
            unreachable,
            dict(payload["artifacts"]),
            dict(payload["libraries"]),
            dict(payload["training"]),
            dict(payload["metrics"]),
        )
    except (TypeError, ValueError) as exc:
        raise Tier3ModelError(f"manifest holds a malformed field: {exc}") from None


def _check_labels(labels: tuple[str, ...], max_seq_length: int) -> None:
    if not labels:
        raise Tier3ModelError("manifest declares no labels")
    if len(set(labels)) != len(labels):
        repeated = sorted({label for label in labels if labels.count(label) > 1})
        raise Tier3ModelError(f"manifest repeats a label across logit columns: {repeated}")
    if max_seq_length <= 0:
        raise Tier3ModelError(f"manifest max_seq_length must be positive, got {max_seq_length}")


@dataclass(frozen=True)
class Tier3Manifest:
    schema: str
    name: str
    version: str
    taxonomy_version: str
    base_model_id: str
    labels: tuple[str, ...]
    unreachable_category_ids: tuple[str, ...]
    max_seq_length: int
    pad_id: int
    pad_token: str
    opset: int
    input_normalization: str
    normalization_fingerprint: str
    score_rule: str
    calibration: dict | None
    artifacts: dict[str, str]
    libraries: dict[str, str]
    training: dict
    metrics: dict
    parity_count: int
    confidence_tolerance: float

    @classmethod
    def from_dict(cls, payload: dict) -> Tier3Manifest:
        _check_header(payload)
        max_seq_length, pad_id, opset, parity_count, confidence_tolerance = _numbers(payload)
        labels, unreachable, artifacts, libraries, training, metrics = _collections(payload)
        _check_labels(labels, max_seq_length)

        return cls(
            schema=payload["schema"],
            name=str(payload["name"]),
            version=str(payload["version"]),
            taxonomy_version=str(payload["taxonomy_version"]),
            base_model_id=str(payload["base_model_id"]),
            labels=labels,
            unreachable_category_ids=unreachable,
            max_seq_length=max_seq_length,
            pad_id=pad_id,
            pad_token=str(payload["pad_token"]),
            opset=opset,
            input_normalization=str(payload["input_normalization"]),
            normalization_fingerprint=str(payload["normalization_fingerprint"]),
            score_rule=payload["score_rule"],
            calibration=_validate_calibration(payload["calibration"]),
            artifacts=artifacts,
            libraries=libraries,
            training=training,
            metrics=metrics,
            parity_count=parity_count,
            confidence_tolerance=confidence_tolerance,
        )

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "name": self.name,
            "version": self.version,
            "taxonomy_version": self.taxonomy_version,
            "base_model_id": self.base_model_id,
            "labels": list(self.labels),
            "unreachable_category_ids": list(self.unreachable_category_ids),
            "max_seq_length": self.max_seq_length,
            "pad_id": self.pad_id,
            "pad_token": self.pad_token,
            "opset": self.opset,
            "input_normalization": self.input_normalization,
            "normalization_fingerprint": self.normalization_fingerprint,
            "score_rule": self.score_rule,
            "calibration": self.calibration,
            "artifacts": dict(self.artifacts),
            "libraries": dict(self.libraries),
            "training": dict(self.training),
            "metrics": dict(self.metrics),
            "parity_count": self.parity_count,
            "confidence_tolerance": self.confidence_tolerance,
        }


@dataclass(frozen=True)
class Tier3Model:
    root: Path
    manifest: Tier3Manifest

    def verify_artifacts(self) -> None:
        from einvoice.embeddings import sha256_file

        for name, expected in self.manifest.artifacts.items():
            path = self.root / name
            if not path.exists():
                raise Tier3ModelError(f"{name} is missing from {self.root}")
            actual = sha256_file(path)
            if actual != expected:
                raise Tier3ModelError(
                    f"{name} does not match the manifest: expected {expected}, got {actual}"
                )

    def verify_taxonomy(self, taxonomy_version: str) -> None:
        if taxonomy_version != self.manifest.taxonomy_version:
            raise Tier3ModelError(
                f"this model labels into taxonomy {self.manifest.taxonomy_version}, "
                f"the run is configured for {taxonomy_version}"
            )

    def verify_normalization(self, recorded: Mapping[str, str]) -> None:
        fingerprint = recorded.get(self.manifest.input_normalization, next(iter(recorded.values())))
        if fingerprint != self.manifest.normalization_fingerprint:
            raise Tier3ModelError(
                f"the normalization has changed since this model was fitted "
                f"({self.manifest.input_normalization}): it was trained on "
                f"{self.manifest.normalization_fingerprint}, this process computes "
                f"{fingerprint}"
            )

    def holdout_rows(self) -> list[dict]:
        path = self.root / HOLDOUT_NAME
        if not path.exists():
            raise Tier3ModelError(f"{HOLDOUT_NAME} is missing from {self.root}")
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def parity_rows(self) -> list[dict]:
        path = self.root / TIER3_PARITY_NAME
        if not path.exists():
            raise Tier3ModelError(f"{TIER3_PARITY_NAME} is missing from {self.root}")
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(rows) != self.manifest.parity_count:
            raise Tier3ModelError(
                f"{TIER3_PARITY_NAME} holds {len(rows)} rows, the manifest declares "
                f"{self.manifest.parity_count}"
            )
        return rows

    def verify_parity(self, classifier) -> None:
        if self.manifest.parity_count == 0:
            return
        rows = self.parity_rows()
        answers = classifier.classify_batch([(row["normalized"], {}) for row in rows])
        tolerance = self.manifest.confidence_tolerance

        if len(answers) != len(rows):
            raise Tier3ModelError(
                f"parity: classifier returned {len(answers)} answers for {len(rows)} inputs"
            )
        for row, predictions in zip(rows, answers):
            expected = row["category"]
            if expected is None:
                if predictions:
                    raise Tier3ModelError(
                        f"parity: {row['normalized']!r} should decline, got "
                        f"{predictions[0].category!r}"
                    )
                continue
            if not predictions:
                raise Tier3ModelError(
                    f"parity: {row['normalized']!r} declined, expected {expected!r}"
                )
            top = predictions[0]
            if top.category != expected:
                raise Tier3ModelError(
                    f"parity: {row['normalized']!r} answered {top.category!r}, "
                    f"expected {expected!r}"
                )
            if abs(top.confidence - row["confidence"]) > tolerance:
                raise Tier3ModelError(
                    f"parity: {row['normalized']!r} answered {top.confidence!r}, "
                    f"expected {row['confidence']!r} within {tolerance}"
                )


def read_tier3_model(root: Path | str) -> Tier3Model:
    root = Path(root)
    manifest_path = root / TIER3_MANIFEST_NAME
    if not manifest_path.exists():
        raise Tier3ModelError(f"{manifest_path} does not exist: {root} is not a tier-3 model")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise Tier3ModelError(f"{manifest_path} is not valid JSON: {exc}") from None
    return Tier3Model(root=root, manifest=Tier3Manifest.from_dict(payload))


class OnnxSequenceClassifier:
    def __init__(self, model: Tier3Model, *, threads: int | None = None):
        import onnxruntime
        from tokenizers import Tokenizer

        self._manifest = model.manifest
        self._tokenizer = Tokenizer.from_file(str(model.root / TOKENIZER_NAME))
        self._tokenizer.enable_truncation(max_length=self._manifest.max_seq_length)
        self._tokenizer.enable_padding(
            pad_id=self._manifest.pad_id, pad_token=self._manifest.pad_token, length=None
        )

        options = onnxruntime.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            str(model.root / MODEL_NAME),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {i.name for i in self._session.get_inputs()}

    @property
    def label_count(self) -> int:
        return len(self._manifest.labels)

    def logits(self, texts: Sequence[str]) -> numpy.ndarray:
        if not texts:
            return numpy.zeros((0, self.label_count), dtype=numpy.float32)

        encodings = self._tokenizer.encode_batch(list(texts))
        input_ids = numpy.asarray([e.ids for e in encodings], dtype=numpy.int64)
        attention_mask = numpy.asarray([e.attention_mask for e in encodings], dtype=numpy.int64)

        feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = numpy.zeros_like(input_ids)

        scores = self._session.run(None, feeds)[0]
        if scores.ndim != 2 or scores.shape[1] != self.label_count:
            raise Tier3ModelError(
                f"the graph returned logits of shape {scores.shape}, the manifest "
                f"declares {self.label_count} labels"
            )
        return numpy.ascontiguousarray(scores, dtype=numpy.float32)


__all__ = [
    "CALIBRATION_NAME",
    "EXPORT_RECORD_NAME",
    "HOLDOUT_NAME",
    "MODEL_NAME",
    "SCORE_RULE",
    "TIER3_MANIFEST_NAME",
    "TIER3_PARITY_NAME",
    "TIER3_SCHEMA",
    "TOKENIZER_NAME",
    "OnnxSequenceClassifier",
    "Tier3Manifest",
    "Tier3Model",
    "Tier3ModelError",
    "read_tier3_model",
]
