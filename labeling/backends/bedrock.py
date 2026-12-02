from __future__ import annotations

from collections.abc import Mapping, Sequence

from labeling.aws_bedrock import BedrockCallError, converse
from labeling.ports import LabelAnswer, LabellerError, LabelRequest
from labeling.prompt import ARTICLES_MARKER, build_prompt, parse_answers
from taxonomy.schema import Taxonomy


class BedrockLabeller:
    def __init__(
        self,
        model_id: str,
        taxonomy: Taxonomy,
        client,
        *,
        descriptions: Mapping[str, str] | None = None,
    ):
        self._model_id = model_id
        self._taxonomy = taxonomy
        self._client = client
        self._descriptions = descriptions

    @property
    def name(self) -> str:
        return f"bedrock:{self._model_id}"

    def label_batch(self, requests_: Sequence[LabelRequest]) -> list[LabelAnswer]:
        answers: list[LabelAnswer] = []
        for request in requests_:
            prompt = build_prompt(self._taxonomy, [request], descriptions=self._descriptions)
            system, marker, rest = prompt.partition(ARTICLES_MARKER)
            if not marker:
                raise ValueError(f"built prompt has no {ARTICLES_MARKER!r} marker to split on")
            try:
                raw = converse(self._client, self._model_id, system, marker + rest)
            except BedrockCallError as error:
                raise LabellerError(str(error)) from error
            answers.extend(parse_answers(raw, self._taxonomy, expected=1))
        return answers
