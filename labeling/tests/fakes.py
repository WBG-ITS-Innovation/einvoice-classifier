from __future__ import annotations

from collections.abc import Sequence

from labeling.ports import LabelAnswer, LabellerError, LabelRequest


class ScriptedLabeller:
    name = "scripted"

    def __init__(self, answers: dict[str, str], *, fail_on: str | None = None):
        self._answers = answers
        self._fail_on = fail_on
        self.batches: list[list[str]] = []

    def label_batch(self, requests: Sequence[LabelRequest]) -> list[LabelAnswer]:
        texts = [request.text for request in requests]
        self.batches.append(texts)
        if self._fail_on is not None and self._fail_on in texts:
            raise LabellerError(f"scripted failure on {self._fail_on!r}")
        return [
            LabelAnswer(category=self._answers[text])
            if text in self._answers
            else LabelAnswer(category=None, abstained=True)
            for text in texts
        ]


class ShortAnsweringLabeller:
    name = "short"

    def __init__(self, drop: str):
        self._drop = drop

    def label_batch(self, requests: Sequence[LabelRequest]) -> list[LabelAnswer]:
        return [
            LabelAnswer(category="alimentos") for request in requests if request.text != self._drop
        ]
