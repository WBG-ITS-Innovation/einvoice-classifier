from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from preprocessor.steps import (
    collapse_whitespace,
    lowercase,
    nfc_normalize,
    sort_tokens,
    strip_accents,
    strip_dates,
    strip_punctuation,
    strip_quantities,
    strip_sku_patterns,
    strip_stopwords,
    strip_units_adjacent,
)

StepFn = Callable[[str], str]


@dataclass
class Pipeline:
    steps: list[StepFn] = field(default_factory=list)
    fallback_on_empty: bool = False

    def apply(self, text: str) -> str:
        original = text
        for step in self.steps:
            text = step(text)
        if self.fallback_on_empty and not text.strip():
            fallback = strip_accents(lowercase(nfc_normalize(original)))
            return collapse_whitespace(fallback)
        return text

    def apply_incremental(self, text: str) -> list[dict[str, str]]:
        results = [{"step": "input", "result": text}]
        for step in self.steps:
            text = step(text)
            results.append({"step": step.__name__, "result": text})
        return results


def cache_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            nfc_normalize,
            lowercase,
            strip_accents,
            strip_dates,
            strip_quantities,
            strip_units_adjacent,
            strip_sku_patterns,
            strip_punctuation,
            collapse_whitespace,
            strip_stopwords,
            sort_tokens,
        ],
        fallback_on_empty=True,
    )


def classifier_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            nfc_normalize,
            lowercase,
            collapse_whitespace,
        ]
    )


def normalize_for_cache(text: str) -> str:
    return cache_pipeline().apply(text)


def normalize_for_classifier(text: str) -> str:
    return classifier_pipeline().apply(text)
