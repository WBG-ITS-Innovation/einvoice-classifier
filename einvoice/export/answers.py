from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from einvoice.context import fingerprint
from einvoice.ports import Classifier
from einvoice.tiers import TierUnavailable
from einvoice.types import Prediction

Answer = list[Prediction] | BaseException
AnswerKey = tuple[str, str | None]


class AnswerMissing(TierUnavailable): ...


def answer_key(classifier: Classifier, text: str, context: Mapping[str, Any]) -> AnswerKey:
    return text, fingerprint(context, classifier.consumes_context_keys)


class _Standing:
    def __init__(self, classifier: Classifier) -> None:
        self._classifier = classifier

    @property
    def name(self) -> str:
        return self._classifier.name

    @property
    def version(self) -> str:
        return self._classifier.version

    @property
    def taxonomy_version(self) -> str:
        return self._classifier.taxonomy_version

    @property
    def supports_batching(self) -> bool:
        return self._classifier.supports_batching

    @property
    def consumes_context_keys(self) -> tuple[str, ...]:
        return tuple(self._classifier.consumes_context_keys)

    def classify(self, text: str, context: Mapping[str, Any]) -> list[Prediction]:
        return self.classify_batch([(text, context)])[0]

    def classify_batch(
        self, items: Sequence[tuple[str, Mapping[str, Any]]]
    ) -> list[list[Prediction]]:
        raise NotImplementedError


class Answered(_Standing):
    def __init__(self, classifier: Classifier, answers: Mapping[AnswerKey, Answer]) -> None:
        super().__init__(classifier)
        self._answers = answers

    def classify_batch(
        self, items: Sequence[tuple[str, Mapping[str, Any]]]
    ) -> list[list[Prediction]]:
        found = []
        for text, context in items:
            answer = self._answers.get(answer_key(self, text, context))
            if answer is None:
                raise AnswerMissing(f"{self.name} has no prescored answer for {text!r}")
            if isinstance(answer, BaseException):
                raise answer
            found.append(list(answer))
        return found


class Abstaining(_Standing):
    def classify_batch(
        self, items: Sequence[tuple[str, Mapping[str, Any]]]
    ) -> list[list[Prediction]]:
        return [[] for _ in items]


class Asked(Abstaining):
    def __init__(self, classifier: Classifier) -> None:
        super().__init__(classifier)
        self.asked: dict[AnswerKey, tuple[str, Mapping[str, Any]]] = {}

    def classify_batch(
        self, items: Sequence[tuple[str, Mapping[str, Any]]]
    ) -> list[list[Prediction]]:
        for text, context in items:
            self.asked.setdefault(answer_key(self, text, context), (text, context))
        return super().classify_batch(items)
