from __future__ import annotations

from collections.abc import Mapping, Sequence

from einvoice.llm import prompt as _runtime
from einvoice.llm.prompt import (  # noqa: F401 - re-exported: labelling modules import these names from here
    ABSTAIN_CODE,
    ABSTAIN_LABEL,
    ARTICLES_MARKER,
    CATEGORIES_HEADER,
    AnswerError,
)
from labeling.ports import LabelAnswer, LabellerError, LabelRequest
from taxonomy.schema import Taxonomy


def build_prompt(
    taxonomy: Taxonomy,
    requests: Sequence[LabelRequest],
    *,
    descriptions: Mapping[str, str] | None = None,
    rule: str | None = None,
) -> str:
    return _runtime.build_prompt(
        taxonomy,
        [request.text for request in requests],
        excerpts=descriptions,
        rule=rule,
        examples=[request.examples for request in requests],
    )


def parse_codes(raw: str, expected: int) -> list[int]:
    try:
        return _runtime.parse_codes(raw, expected)
    except AnswerError as exc:
        raise LabellerError(str(exc)) from exc


def parse_answers(raw: str, taxonomy: Taxonomy, expected: int) -> list[LabelAnswer]:
    by_code = {
        category.source_code: category.id
        for category in taxonomy.categories
        if category.source_code is not None
    }
    answers = []
    for code in parse_codes(raw, expected):
        if code == ABSTAIN_CODE:
            answers.append(LabelAnswer(category=None, abstained=True))
            continue
        if code not in by_code:
            raise LabellerError(f"answer names no category with source_code {code}")
        answers.append(LabelAnswer(category=by_code[code]))
    return answers
