from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

from einvoice.types import Prediction


class StubClassifier:
    def __init__(
        self,
        name: str,
        version: str,
        taxonomy_version: str,
        categories: Sequence[str],
        *,
        confidence_range: tuple[float, float] = (0.0, 1.0),
        seed: int = 0,
        top_k: int = 5,
        consumes_context_keys: tuple[str, ...] = (),
    ):
        if not categories:
            raise ValueError("StubClassifier needs at least one category")
        low, high = confidence_range
        if not (0.0 <= low <= high <= 1.0):
            raise ValueError(
                f"confidence_range must satisfy 0 <= low <= high <= 1; got {confidence_range}"
            )

        self._name = name
        self._version = version
        self._taxonomy_version = taxonomy_version
        self._categories = list(categories)
        self._low = low
        self._high = high
        self._seed = seed
        self._top_k = min(top_k, len(self._categories))
        self._consumes = tuple(consumes_context_keys)

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return self._version

    @property
    def taxonomy_version(self) -> str:
        return self._taxonomy_version

    @property
    def supports_batching(self) -> bool:
        return True

    @property
    def consumes_context_keys(self) -> tuple[str, ...]:
        return self._consumes

    def _digest(self, text: str, context: Mapping) -> bytes:
        h = hashlib.blake2b(digest_size=32)
        h.update(str(self._seed).encode("utf-8"))
        h.update(b"\x1f")
        h.update(text.encode("utf-8"))
        for key in sorted(self._consumes):
            h.update(b"\x1e")
            h.update(key.encode("utf-8"))
            h.update(b"\x1f")
            h.update(str(context.get(key, "")).encode("utf-8"))
        return h.digest()

    def classify(self, text: str, context: Mapping) -> list[Prediction]:
        digest = self._digest(text, context)

        offset = int.from_bytes(digest[:4], "big") % len(self._categories)
        ordered = self._categories[offset:] + self._categories[:offset]

        span = self._high - self._low
        top = self._low + span * (int.from_bytes(digest[4:8], "big") / 0xFFFFFFFF)

        predictions = []
        for rank in range(self._top_k):
            confidence = max(self._low, top - rank * (span / max(self._top_k, 1)) * 0.5)
            predictions.append(Prediction(category=ordered[rank], confidence=round(confidence, 6)))
        return predictions

    def classify_batch(self, items: Sequence[tuple[str, Mapping]]) -> list[list[Prediction]]:
        return [self.classify(text, context) for text, context in items]


class ScriptedClassifier:
    def __init__(
        self,
        name: str,
        version: str,
        taxonomy_version: str,
        mapping: Mapping[str, list[Prediction]],
        consumes_context_keys: tuple[str, ...] = (),
    ):
        self._name = name
        self._version = version
        self._taxonomy_version = taxonomy_version
        self._mapping = dict(mapping)
        self._consumes = tuple(consumes_context_keys)

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return self._version

    @property
    def taxonomy_version(self) -> str:
        return self._taxonomy_version

    @property
    def supports_batching(self) -> bool:
        return True

    @property
    def consumes_context_keys(self) -> tuple[str, ...]:
        return self._consumes

    def classify(self, text: str, context: Mapping) -> list[Prediction]:
        return list(self._mapping.get(text, []))

    def classify_batch(self, items: Sequence[tuple[str, Mapping]]) -> list[list[Prediction]]:
        return [self.classify(text, context) for text, context in items]
