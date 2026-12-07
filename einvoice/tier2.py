from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy

from einvoice.embeddings import OnnxTextEncoder, PassageProbes, read_embedding_model
from einvoice.indexes import Index, read_index
from einvoice.normalize import NormalizationConfig, recorded_fingerprints
from einvoice.types import Prediction

DEFAULT_TOP_K = 5

ENCODE_BATCH = 256


class Tier2IndexClassifier:
    def __init__(
        self,
        index: Index,
        encoder,
        vectors: numpy.ndarray,
        examples: Sequence[Mapping],
        *,
        top_k: int = DEFAULT_TOP_K,
    ):
        self._index = index
        self._encoder = encoder
        self._vectors = vectors
        self._top_n = min(index.manifest.top_n, vectors.shape[0])
        self._top_k = top_k
        self._min_similarity = index.manifest.min_similarity

        categories = sorted({row["category"] for row in examples})
        self._category_index = {name: i for i, name in enumerate(categories)}
        self._categories = tuple(categories)
        self._labels = numpy.asarray(
            [self._category_index[row["category"]] for row in examples], dtype=numpy.int64
        )

        calibration = index.manifest.calibration
        self._calibration_x = (
            numpy.asarray(calibration["x"], dtype=numpy.float64) if calibration else None
        )
        self._calibration_y = (
            numpy.asarray(calibration["y"], dtype=numpy.float64) if calibration else None
        )

    @property
    def name(self) -> str:
        return self._index.manifest.name

    @property
    def version(self) -> str:
        return self._index.manifest.version

    @property
    def taxonomy_version(self) -> str:
        return self._index.manifest.taxonomy_version

    @property
    def supports_batching(self) -> bool:
        return True

    @property
    def consumes_context_keys(self) -> tuple[str, ...]:
        return ()

    @property
    def example_count(self) -> int:
        return self._vectors.shape[0]

    def classify(self, text: str, context: Mapping) -> list[Prediction]:
        return self.classify_batch([(text, context)])[0]

    def classify_batch(self, items: Sequence[tuple[str, Mapping]]) -> list[list[Prediction]]:
        texts = [text for text, _ in items]
        answers: list[list[Prediction]] = [[] for _ in texts]
        wanted = [i for i, text in enumerate(texts) if text.strip()]
        if not wanted:
            return answers

        for start in range(0, len(wanted), ENCODE_BATCH):
            slots = wanted[start : start + ENCODE_BATCH]
            queries = numpy.ascontiguousarray(
                self._encoder.encode_queries([texts[i] for i in slots]),
                dtype=numpy.float32,
            )
            similarities = queries @ self._vectors.T
            for slot, row in zip(slots, similarities):
                answers[slot] = self._score(row)
        return answers

    def _score(self, similarities: numpy.ndarray) -> list[Prediction]:
        take = min(self._top_n, similarities.shape[0])
        candidates = numpy.argpartition(-similarities, take - 1)[:take]
        weights = numpy.clip(similarities[candidates] - self._min_similarity, 0.0, None)
        scores = numpy.zeros(len(self._categories), dtype=numpy.float64)
        numpy.add.at(scores, self._labels[candidates], weights)
        total = float(scores.sum())
        if total <= 0.0:
            return []
        scores /= total

        ranked = numpy.argsort(-scores, kind="stable")[: self._top_k]
        return [
            Prediction(
                category=self._categories[j],
                confidence=self._calibrate(float(scores[j])),
            )
            for j in ranked
            if scores[j] > 0.0
        ]

    def _calibrate(self, score: float) -> float:
        if self._calibration_x is None:
            return score
        return float(numpy.interp(score, self._calibration_x, self._calibration_y))


def load_tier2(
    index_path: Path | str,
    embedding_model_path: Path | str,
    *,
    taxonomy_version: str | None = None,
    normalization: NormalizationConfig | None = None,
    threads: int | None = None,
    top_k: int = DEFAULT_TOP_K,
    verify_parity: bool = True,
) -> Tier2IndexClassifier:
    index = read_index(index_path)
    index.verify_artifacts()
    if taxonomy_version is not None:
        index.verify_taxonomy(taxonomy_version)
    if normalization is not None:
        index.verify_normalization(recorded_fingerprints(normalization))

    model = read_embedding_model(embedding_model_path)
    model.verify_artifacts()
    index.verify_embedding_model(model)

    encoder = OnnxTextEncoder(model, threads=threads)
    model.verify_probes(PassageProbes(encoder))

    classifier = Tier2IndexClassifier(
        index, encoder, index.load_vectors(), index.load_examples(), top_k=top_k
    )
    if verify_parity:
        index.verify_parity(classifier)
    return classifier


__all__ = ["DEFAULT_TOP_K", "Tier2IndexClassifier", "load_tier2"]
