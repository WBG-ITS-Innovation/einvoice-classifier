from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy

from einvoice.normalize import NormalizationConfig, recorded_fingerprints
from einvoice.tier3_models import (
    OnnxSequenceClassifier,
    Tier3Model,
    Tier3ModelError,
    read_tier3_model,
)
from einvoice.types import Prediction

DEFAULT_TOP_K = 5

CLASSIFY_BATCH = 64


class Tier3Classifier:
    def __init__(self, model: Tier3Model, head, *, top_k: int = DEFAULT_TOP_K):
        manifest = model.manifest
        if head.label_count != len(manifest.labels):
            raise Tier3ModelError(
                f"the graph produces {head.label_count} logit columns, the manifest "
                f"names {len(manifest.labels)} labels"
            )
        self._manifest = manifest
        self._head = head
        self._labels = manifest.labels
        self._top_k = min(top_k, len(manifest.labels))

        calibration = manifest.calibration
        self._calibration_x = (
            numpy.asarray(calibration["x"], dtype=numpy.float64) if calibration else None
        )
        self._calibration_y = (
            numpy.asarray(calibration["y"], dtype=numpy.float64) if calibration else None
        )

    @property
    def name(self) -> str:
        return self._manifest.name

    @property
    def version(self) -> str:
        return self._manifest.version

    @property
    def taxonomy_version(self) -> str:
        return self._manifest.taxonomy_version

    @property
    def supports_batching(self) -> bool:
        return True

    @property
    def consumes_context_keys(self) -> tuple[str, ...]:
        return ()

    @property
    def label_count(self) -> int:
        return len(self._labels)

    def classify(self, text: str, context: Mapping) -> list[Prediction]:
        return self.classify_batch([(text, context)])[0]

    def classify_batch(self, items: Sequence[tuple[str, Mapping]]) -> list[list[Prediction]]:
        texts = [text for text, _ in items]
        answers: list[list[Prediction]] = [[] for _ in texts]
        wanted = [i for i, text in enumerate(texts) if text.strip()]
        if not wanted:
            return answers

        for start in range(0, len(wanted), CLASSIFY_BATCH):
            slots = wanted[start : start + CLASSIFY_BATCH]
            scores = self._head.logits([texts[i] for i in slots])
            for slot, row in zip(slots, scores):
                answers[slot] = self._score(row)
        return answers

    def _score(self, logits: numpy.ndarray) -> list[Prediction]:
        shifted = logits.astype(numpy.float64)
        shifted -= shifted.max()
        weights = numpy.exp(shifted)
        shares = weights / weights.sum()

        ranked = numpy.argsort(-shares, kind="stable")[: self._top_k]
        return [
            Prediction(category=self._labels[j], confidence=self._calibrate(float(shares[j])))
            for j in ranked
        ]

    def _calibrate(self, share: float) -> float:
        if self._calibration_x is None:
            return share
        return float(numpy.interp(share, self._calibration_x, self._calibration_y))


def load_tier3(
    model_path: Path | str,
    *,
    taxonomy_version: str | None = None,
    normalization: NormalizationConfig | None = None,
    threads: int | None = None,
    top_k: int = DEFAULT_TOP_K,
    verify_parity: bool = True,
) -> Tier3Classifier:
    model = read_tier3_model(model_path)
    model.verify_artifacts()
    if taxonomy_version is not None:
        model.verify_taxonomy(taxonomy_version)
    if normalization is not None:
        model.verify_normalization(recorded_fingerprints(normalization))

    head = OnnxSequenceClassifier(model, threads=threads)
    classifier = Tier3Classifier(model, head, top_k=top_k)
    if verify_parity:
        model.verify_parity(classifier)
    return classifier


__all__ = ["CLASSIFY_BATCH", "DEFAULT_TOP_K", "Tier3Classifier", "load_tier3"]
