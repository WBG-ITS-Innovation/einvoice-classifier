from __future__ import annotations

import itertools
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy

INDEX_SCHEMA = "einvoice.tier2-index/1"

INDEX_MANIFEST_NAME = "manifest.json"
EMBEDDINGS_NAME = "embeddings.npy"
EXAMPLES_NAME = "examples.jsonl"
HOLDOUT_NAME = "holdout.jsonl"
INDEX_PARITY_NAME = "parity.jsonl"

SCORE_RULE = "similarity_share/1"

DEFAULT_TOP_N = 25

_FIELDS = (
    "schema",
    "name",
    "version",
    "taxonomy_version",
    "embedding_model_id",
    "embedding_digest",
    "dimension",
    "input_normalization",
    "normalization_fingerprint",
    "example_count",
    "categories",
    "unreachable_category_ids",
    "top_n",
    "min_similarity",
    "score_rule",
    "calibration",
    "artifacts",
    "libraries",
    "training",
    "metrics",
    "parity_count",
    "confidence_tolerance",
)


class IndexBundleError(Exception): ...


def _validate_calibration(calibration: Any) -> dict | None:
    if calibration is None:
        return None
    if not isinstance(calibration, dict):
        raise IndexBundleError(f"manifest calibration is not a mapping: {calibration!r}")
    try:
        x = [float(v) for v in calibration["x"]]
        y = [float(v) for v in calibration["y"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise IndexBundleError(f"manifest calibration is malformed: {exc}") from None
    if len(x) != len(y) or not x:
        raise IndexBundleError(f"manifest calibration has {len(x)} x knots and {len(y)} y knots")
    if any(b <= a for a, b in itertools.pairwise(x)):
        raise IndexBundleError("manifest calibration x knots must be strictly increasing")
    return {"method": calibration.get("method", "isotonic"), "x": x, "y": y}


def _check_header(payload: dict) -> None:
    missing = [name for name in _FIELDS if name not in payload]
    if missing:
        raise IndexBundleError(f"manifest is missing {missing[0]!r}")

    if payload["schema"] != INDEX_SCHEMA:
        raise IndexBundleError(
            f"unknown tier-2 index schema {payload['schema']!r}; this reader "
            f"speaks {INDEX_SCHEMA!r}"
        )
    if payload["score_rule"] != SCORE_RULE:
        raise IndexBundleError(
            f"manifest names score_rule {payload['score_rule']!r}; this runtime "
            f"implements {SCORE_RULE!r}"
        )


def _numbers(payload: dict) -> tuple[int, int, int, float, int, float]:
    try:
        return (
            int(payload["dimension"]),
            int(payload["example_count"]),
            int(payload["top_n"]),
            float(payload["min_similarity"]),
            int(payload["parity_count"]),
            float(payload["confidence_tolerance"]),
        )
    except (TypeError, ValueError) as exc:
        raise IndexBundleError(f"manifest holds a non-numeric field: {exc}") from None


def _collections(
    payload: dict,
) -> tuple[tuple[str, ...], tuple[str, ...], dict, dict, dict, dict]:
    try:
        if not isinstance(payload["categories"], list):
            raise TypeError("categories must be a list")
        categories = tuple(payload["categories"])
        if not isinstance(payload["unreachable_category_ids"], list):
            raise TypeError("unreachable_category_ids must be a list")
        unreachable_category_ids = tuple(payload["unreachable_category_ids"])
        return (
            categories,
            unreachable_category_ids,
            dict(payload["artifacts"]),
            dict(payload["libraries"]),
            dict(payload["training"]),
            dict(payload["metrics"]),
        )
    except (TypeError, ValueError) as exc:
        raise IndexBundleError(f"manifest holds a malformed field: {exc}") from None


def _check_sizes(*, example_count: int, dimension: int, top_n: int) -> None:
    if example_count <= 0:
        raise IndexBundleError("manifest declares no examples")
    if dimension <= 0:
        raise IndexBundleError(f"manifest dimension must be positive, got {dimension}")
    if top_n <= 0:
        raise IndexBundleError(f"manifest top_n must be positive, got {top_n}")


@dataclass(frozen=True)
class IndexManifest:
    schema: str
    name: str
    version: str
    taxonomy_version: str
    embedding_model_id: str
    embedding_digest: str
    dimension: int
    input_normalization: str
    normalization_fingerprint: str
    example_count: int
    categories: tuple[str, ...]
    unreachable_category_ids: tuple[str, ...]
    top_n: int
    min_similarity: float
    score_rule: str
    calibration: dict | None
    artifacts: dict[str, str]
    libraries: dict[str, str]
    training: dict
    metrics: dict
    parity_count: int
    confidence_tolerance: float

    @classmethod
    def from_dict(cls, payload: dict) -> IndexManifest:
        _check_header(payload)
        dimension, example_count, top_n, min_similarity, parity_count, confidence_tolerance = (
            _numbers(payload)
        )
        categories, unreachable_category_ids, artifacts, libraries, training, metrics = (
            _collections(payload)
        )
        _check_sizes(example_count=example_count, dimension=dimension, top_n=top_n)

        return cls(
            schema=payload["schema"],
            name=str(payload["name"]),
            version=str(payload["version"]),
            taxonomy_version=str(payload["taxonomy_version"]),
            embedding_model_id=str(payload["embedding_model_id"]),
            embedding_digest=str(payload["embedding_digest"]),
            dimension=dimension,
            input_normalization=str(payload["input_normalization"]),
            normalization_fingerprint=str(payload["normalization_fingerprint"]),
            example_count=example_count,
            categories=categories,
            unreachable_category_ids=unreachable_category_ids,
            top_n=top_n,
            min_similarity=min_similarity,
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
            "embedding_model_id": self.embedding_model_id,
            "embedding_digest": self.embedding_digest,
            "dimension": self.dimension,
            "input_normalization": self.input_normalization,
            "normalization_fingerprint": self.normalization_fingerprint,
            "example_count": self.example_count,
            "categories": list(self.categories),
            "unreachable_category_ids": list(self.unreachable_category_ids),
            "top_n": self.top_n,
            "min_similarity": self.min_similarity,
            "score_rule": self.score_rule,
            "calibration": self.calibration,
            "artifacts": dict(self.artifacts),
            "libraries": dict(self.libraries),
            "training": dict(self.training),
            "metrics": dict(self.metrics),
            "parity_count": self.parity_count,
            "confidence_tolerance": self.confidence_tolerance,
        }


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise IndexBundleError(f"{path.name} is missing from {path.parent}")
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise IndexBundleError(f"{path.name} line {i} is not valid JSON: {exc}") from None
    return rows


@dataclass(frozen=True)
class Index:
    root: Path
    manifest: IndexManifest

    def verify_artifacts(self) -> None:
        from einvoice.embeddings import sha256_file

        for name, expected in self.manifest.artifacts.items():
            path = self.root / name
            if not path.exists():
                raise IndexBundleError(f"{name} is missing from {self.root}")
            actual = sha256_file(path)
            if actual != expected:
                raise IndexBundleError(
                    f"{name} does not match the manifest: expected {expected}, got {actual}"
                )

    def verify_normalization(self, recorded: Mapping[str, str]) -> None:
        fingerprint = recorded.get(self.manifest.input_normalization, next(iter(recorded.values())))
        if fingerprint != self.manifest.normalization_fingerprint:
            raise IndexBundleError(
                f"the normalization has changed since this index was built "
                f"({self.manifest.input_normalization}): the vectors were encoded from "
                f"{self.manifest.normalization_fingerprint}, this process computes {fingerprint}"
            )

    def verify_taxonomy(self, taxonomy_version: str) -> None:
        if taxonomy_version != self.manifest.taxonomy_version:
            raise IndexBundleError(
                f"this index labels into taxonomy {self.manifest.taxonomy_version}, "
                f"the run is configured for {taxonomy_version}"
            )

    def verify_embedding_model(self, model) -> None:
        if model.manifest.dimension != self.manifest.dimension:
            raise IndexBundleError(
                f"this index holds {self.manifest.dimension}-dimensional vectors, "
                f"the embedding model produces {model.manifest.dimension}"
            )
        if model.digest() != self.manifest.embedding_digest:
            raise IndexBundleError(
                f"this index was built against embedding model "
                f"{self.manifest.embedding_model_id} ({self.manifest.embedding_digest[:12]}), "
                f"the run is configured with {model.manifest.model_id} ({model.digest()[:12]})"
            )

    def load_vectors(self) -> numpy.ndarray:
        path = self.root / EMBEDDINGS_NAME
        if not path.exists():
            raise IndexBundleError(f"{EMBEDDINGS_NAME} is missing from {self.root}")
        vectors = numpy.load(path)
        if vectors.ndim != 2 or vectors.shape[1] != self.manifest.dimension:
            raise IndexBundleError(
                f"{EMBEDDINGS_NAME} has shape {vectors.shape}, the manifest declares "
                f"{self.manifest.example_count} vectors of {self.manifest.dimension}"
            )
        if vectors.shape[0] != self.manifest.example_count:
            raise IndexBundleError(
                f"{EMBEDDINGS_NAME} holds {vectors.shape[0]} vectors, the manifest "
                f"declares {self.manifest.example_count}"
            )
        return numpy.ascontiguousarray(vectors, dtype=numpy.float32)

    def load_examples(self) -> list[dict]:
        rows = _read_jsonl(self.root / EXAMPLES_NAME)
        if len(rows) != self.manifest.example_count:
            raise IndexBundleError(
                f"{EXAMPLES_NAME} holds {len(rows)} examples, the manifest declares "
                f"{self.manifest.example_count}"
            )
        return rows

    def holdout_rows(self) -> list[dict]:
        return _read_jsonl(self.root / HOLDOUT_NAME)

    def parity_rows(self) -> list[dict]:
        rows = _read_jsonl(self.root / INDEX_PARITY_NAME)
        if len(rows) != self.manifest.parity_count:
            raise IndexBundleError(
                f"{INDEX_PARITY_NAME} holds {len(rows)} rows, the manifest declares "
                f"{self.manifest.parity_count}"
            )
        return rows

    def verify_parity(self, classifier) -> None:
        rows = self.parity_rows()
        if not rows:
            return
        answers = classifier.classify_batch([(row["normalized"], {}) for row in rows])
        tolerance = self.manifest.confidence_tolerance

        if len(answers) != len(rows):
            raise IndexBundleError(
                f"parity: classifier returned {len(answers)} answers for {len(rows)} inputs"
            )
        for row, predictions in zip(rows, answers):
            expected = row["category"]
            if expected is None:
                if predictions:
                    raise IndexBundleError(
                        f"parity: {row['normalized']!r} should decline, got "
                        f"{predictions[0].category!r}"
                    )
                continue
            if not predictions:
                raise IndexBundleError(
                    f"parity: {row['normalized']!r} declined, expected {expected!r}"
                )
            top = predictions[0]
            if top.category != expected:
                raise IndexBundleError(
                    f"parity: {row['normalized']!r} answered {top.category!r}, "
                    f"expected {expected!r}"
                )
            if abs(top.confidence - row["confidence"]) > tolerance:
                raise IndexBundleError(
                    f"parity: {row['normalized']!r} answered {top.confidence!r}, "
                    f"expected {row['confidence']!r} within {tolerance}"
                )


def read_index(root: Path | str) -> Index:
    root = Path(root)
    manifest_path = root / INDEX_MANIFEST_NAME
    if not manifest_path.exists():
        raise IndexBundleError(f"{manifest_path} does not exist: {root} is not a tier-2 index")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise IndexBundleError(f"{manifest_path} is not valid JSON: {exc}") from None
    return Index(root=root, manifest=IndexManifest.from_dict(payload))


__all__ = [
    "DEFAULT_TOP_N",
    "EMBEDDINGS_NAME",
    "EXAMPLES_NAME",
    "HOLDOUT_NAME",
    "INDEX_MANIFEST_NAME",
    "INDEX_PARITY_NAME",
    "INDEX_SCHEMA",
    "SCORE_RULE",
    "Index",
    "IndexBundleError",
    "IndexManifest",
    "read_index",
]
