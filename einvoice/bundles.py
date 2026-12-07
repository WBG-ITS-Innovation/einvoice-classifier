from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = "einvoice.tier1-bundle/1"

MANIFEST_NAME = "manifest.json"
PARITY_NAME = "parity.jsonl"
WEIGHTS_NAME = "pipeline.joblib"


class BundleError(Exception): ...


@dataclass(frozen=True)
class BundleManifest:
    schema: str
    name: str
    version: str
    taxonomy_version: str
    cleaning_id: str
    cleaning_fingerprint: str
    input_normalization: str
    normalization_fingerprint: str
    classes: tuple[str, ...]
    source_codes: tuple[int, ...]
    unreachable_category_ids: tuple[str, ...]
    artifacts: dict[str, str]
    libraries: dict[str, str]
    hyperparameters: dict[str, Any]
    training: dict[str, Any]
    metrics: dict[str, Any]
    divergence: dict[str, Any]
    parity_count: int
    confidence_tolerance: float

    @classmethod
    def from_dict(cls, payload: dict) -> BundleManifest:
        try:
            _ = (
                payload["schema"],
                payload["name"],
                payload["version"],
                payload["taxonomy_version"],
                payload["cleaning_id"],
                payload["cleaning_fingerprint"],
                payload["input_normalization"],
                payload["normalization_fingerprint"],
                payload["classes"],
                payload["source_codes"],
                payload["unreachable_category_ids"],
                payload["artifacts"],
                payload["libraries"],
                payload["hyperparameters"],
                payload["training"],
                payload["metrics"],
                payload["divergence"],
                payload["parity_count"],
                payload["confidence_tolerance"],
            )
        except KeyError as exc:
            raise BundleError(f"manifest is missing {exc.args[0]!r}") from None

        try:
            source_codes = tuple(int(c) for c in payload["source_codes"])
        except (TypeError, ValueError):
            raise BundleError(
                f"manifest source_codes contains non-integer values: {payload['source_codes']!r}"
            ) from None

        try:
            parity_count = int(payload["parity_count"])
        except (TypeError, ValueError):
            raise BundleError(
                f"manifest parity_count is not an integer: {payload['parity_count']!r}"
            ) from None

        try:
            confidence_tolerance = float(payload["confidence_tolerance"])
        except (TypeError, ValueError):
            raise BundleError(
                f"manifest confidence_tolerance is not a number: {payload['confidence_tolerance']!r}"
            ) from None

        try:
            classes = tuple(payload["classes"])
        except (TypeError, ValueError):
            raise BundleError(
                f"manifest classes is not a sequence: {payload['classes']!r}"
            ) from None

        try:
            artifacts = dict(payload["artifacts"])
        except (TypeError, ValueError):
            raise BundleError(
                f"manifest artifacts is not a mapping: {payload['artifacts']!r}"
            ) from None

        manifest = cls(
            schema=payload["schema"],
            name=payload["name"],
            version=payload["version"],
            taxonomy_version=payload["taxonomy_version"],
            cleaning_id=payload["cleaning_id"],
            cleaning_fingerprint=payload["cleaning_fingerprint"],
            input_normalization=payload["input_normalization"],
            normalization_fingerprint=payload["normalization_fingerprint"],
            classes=classes,
            source_codes=source_codes,
            unreachable_category_ids=tuple(payload["unreachable_category_ids"]),
            artifacts=artifacts,
            libraries=dict(payload["libraries"]),
            hyperparameters=dict(payload["hyperparameters"]),
            training=dict(payload["training"]),
            metrics=dict(payload["metrics"]),
            divergence=dict(payload["divergence"]),
            parity_count=parity_count,
            confidence_tolerance=confidence_tolerance,
        )

        if manifest.schema != SCHEMA:
            raise BundleError(
                f"unknown bundle schema {manifest.schema!r}; this reader speaks {SCHEMA!r}"
            )
        if len(manifest.classes) != len(manifest.source_codes):
            raise BundleError(
                f"classes and source_codes are parallel arrays but hold "
                f"{len(manifest.classes)} and {len(manifest.source_codes)} entries"
            )
        if not manifest.classes:
            raise BundleError("manifest declares no classes")
        return manifest

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "name": self.name,
            "version": self.version,
            "taxonomy_version": self.taxonomy_version,
            "cleaning_id": self.cleaning_id,
            "cleaning_fingerprint": self.cleaning_fingerprint,
            "input_normalization": self.input_normalization,
            "normalization_fingerprint": self.normalization_fingerprint,
            "classes": list(self.classes),
            "source_codes": list(self.source_codes),
            "unreachable_category_ids": list(self.unreachable_category_ids),
            "artifacts": dict(self.artifacts),
            "libraries": dict(self.libraries),
            "hyperparameters": dict(self.hyperparameters),
            "training": dict(self.training),
            "metrics": dict(self.metrics),
            "divergence": dict(self.divergence),
            "parity_count": self.parity_count,
            "confidence_tolerance": self.confidence_tolerance,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Bundle:
    root: Path
    manifest: BundleManifest

    def verify_artifacts(self) -> None:
        for name, expected in self.manifest.artifacts.items():
            path = self.root / name
            if not path.exists():
                raise BundleError(f"{name} is missing from {self.root}")
            actual = sha256_file(path)
            if actual != expected:
                raise BundleError(
                    f"{name} does not match the manifest: expected {expected}, got {actual}"
                )

    def verify_cleaning(self, recorded: Mapping[str, str]) -> None:
        fingerprint = recorded.get(self.manifest.cleaning_id, next(iter(recorded.values())))
        if fingerprint != self.manifest.cleaning_fingerprint:
            raise BundleError(
                f"the cleaning has changed since this bundle was built "
                f"({self.manifest.cleaning_id}): the weights were fitted to "
                f"{self.manifest.cleaning_fingerprint}, this process computes {fingerprint}"
            )

    def verify_normalization(self, recorded: Mapping[str, str]) -> None:
        name = self.manifest.input_normalization
        if name not in recorded:
            raise BundleError(
                f"this bundle was fitted under normalization {name!r}, "
                f"and the run normalizes with {next(iter(recorded))!r}"
            )
        if recorded[name] != self.manifest.normalization_fingerprint:
            raise BundleError(
                f"the normalization has changed since this bundle was built "
                f"({name}): the weights were fitted to "
                f"{self.manifest.normalization_fingerprint}, this process computes {recorded[name]}"
            )

    def verify_taxonomy(self, taxonomy_version: str) -> None:
        if taxonomy_version != self.manifest.taxonomy_version:
            raise BundleError(
                f"this bundle labels into taxonomy {self.manifest.taxonomy_version}, "
                f"the run is configured for {taxonomy_version}"
            )

    def parity_rows(self) -> list[dict]:
        path = self.root / PARITY_NAME
        if not path.exists():
            raise BundleError(f"{PARITY_NAME} is missing from {self.root}")
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(rows) != self.manifest.parity_count:
            raise BundleError(
                f"{PARITY_NAME} holds {len(rows)} rows, the manifest declares "
                f"{self.manifest.parity_count}"
            )
        return rows

    def verify_parity(self, classifier) -> None:
        rows = self.parity_rows()
        answers = classifier.classify_batch([(row["normalized"], {}) for row in rows])
        tolerance = self.manifest.confidence_tolerance

        if len(answers) != len(rows):
            raise BundleError(
                f"parity: classifier returned {len(answers)} answers for {len(rows)} inputs"
            )

        for row, predictions in zip(rows, answers):
            expected = row["category"]
            if expected is None:
                if predictions:
                    raise BundleError(
                        f"parity: {row['description']!r} should decline, got "
                        f"{predictions[0].category!r}"
                    )
                continue
            if not predictions:
                raise BundleError(f"parity: {row['description']!r} declined, expected {expected!r}")
            top = predictions[0]
            if top.category != expected:
                raise BundleError(
                    f"parity: {row['description']!r} answered {top.category!r}, "
                    f"expected {expected!r}"
                )
            if abs(top.confidence - row["confidence"]) > tolerance:
                raise BundleError(
                    f"parity: {row['description']!r} answered {top.confidence!r}, "
                    f"expected {row['confidence']!r} within {tolerance}"
                )


def read_bundle(root: Path | str) -> Bundle:
    root = Path(root)
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.exists():
        raise BundleError(f"{manifest_path} does not exist: {root} is not a model bundle")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BundleError(f"{manifest_path} is not valid JSON: {exc}") from None
    return Bundle(root=root, manifest=BundleManifest.from_dict(payload))


__all__ = [
    "MANIFEST_NAME",
    "PARITY_NAME",
    "SCHEMA",
    "WEIGHTS_NAME",
    "Bundle",
    "BundleError",
    "BundleManifest",
    "read_bundle",
    "sha256_file",
]
