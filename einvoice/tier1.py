from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import joblib
import numpy

from einvoice.bundles import WEIGHTS_NAME, Bundle, read_bundle
from einvoice.normalize import NormalizationConfig, recorded_fingerprints
from einvoice.types import Prediction
from preprocessor.tier1_cleaning import clean_text
from preprocessor.tier1_cleaning import recorded_fingerprints as cleaning_fingerprints

DEFAULT_TOP_K = 5


class Tier1BundleClassifier:
    def __init__(self, bundle: Bundle, pipeline, *, top_k: int = DEFAULT_TOP_K):
        self._bundle = bundle
        self._pipeline = pipeline
        self._categories = bundle.manifest.classes
        self._top_k = min(top_k, len(self._categories))

    @property
    def name(self) -> str:
        return self._bundle.manifest.name

    @property
    def version(self) -> str:
        return self._bundle.manifest.version

    @property
    def taxonomy_version(self) -> str:
        return self._bundle.manifest.taxonomy_version

    @property
    def input_normalization(self) -> str:
        return self._bundle.manifest.input_normalization

    @property
    def supports_batching(self) -> bool:
        return True

    @property
    def consumes_context_keys(self) -> tuple[str, ...]:
        return ()

    def classify(self, text: str, context: Mapping) -> list[Prediction]:
        return self.classify_batch([(text, context)])[0]

    def classify_batch(self, items: Sequence[tuple[str, Mapping]]) -> list[list[Prediction]]:
        cleaned = [clean_text(text) for text, _ in items]
        answers: list[list[Prediction]] = [[] for _ in cleaned]
        wanted = [index for index, text in enumerate(cleaned) if text]
        if not wanted:
            return answers

        probabilities = self._pipeline.predict_proba([cleaned[i] for i in wanted])
        for slot, row in zip(wanted, probabilities):
            ranked = numpy.argsort(-row, kind="stable")[: self._top_k]
            answers[slot] = [
                Prediction(category=self._categories[j], confidence=float(row[j])) for j in ranked
            ]
        return answers


def load_tier1(
    path: Path | str,
    *,
    taxonomy_version: str | None = None,
    normalization: NormalizationConfig | None = None,
    top_k: int = DEFAULT_TOP_K,
    verify_parity: bool = True,
) -> Tier1BundleClassifier:
    bundle = read_bundle(path)
    bundle.verify_artifacts()
    bundle.verify_cleaning(cleaning_fingerprints())
    if taxonomy_version is not None:
        bundle.verify_taxonomy(taxonomy_version)
    if normalization is not None:
        bundle.verify_normalization(recorded_fingerprints(normalization))

    pipeline = joblib.load(bundle.root / WEIGHTS_NAME)
    classifier = Tier1BundleClassifier(bundle, pipeline, top_k=top_k)
    if verify_parity:
        bundle.verify_parity(classifier)
    return classifier


__all__ = ["Tier1BundleClassifier", "load_tier1"]
