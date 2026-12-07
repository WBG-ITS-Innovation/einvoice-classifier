from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import overload

import yaml

from taxonomy.schema import Taxonomy

ABSTAIN_CODE = 0
ABSTAIN_LABEL = "NINGUNA - la linea no es un bien ni un servicio"

ARTICLES_MARKER = "ARTICULOS:"
CATEGORIES_HEADER = "CATEGORIAS:"

_INSTRUCTIONS = """\
Clasifica cada ARTICULO en exactamente una CATEGORIA.
Responde solo un objeto JSON con la forma {{"answers": [{{"item": <numero de articulo>, "code": <codigo de categoria>}}, ...]}},
un elemento por articulo, en orden, sin texto adicional.
Si un articulo no es un bien ni un servicio (un descuento, un numero de referencia), responde code {abstain}.
"""


class AnswerError(ValueError): ...


@dataclass(frozen=True)
class PromptParts:
    system: str
    user: str


def _one_line(text: str) -> str:
    if text.splitlines() == [text]:
        return text
    return " ".join(part.strip() for part in text.splitlines() if part.strip())


def build_prompt(
    taxonomy: Taxonomy,
    texts: Sequence[str],
    *,
    excerpts: Mapping[str, str] | None = None,
    rule: str | None = None,
    examples: Sequence[Sequence[tuple[str, str]]] | None = None,
) -> str:
    missing = [c.id for c in taxonomy.categories if c.source_code is None]
    if missing:
        raise ValueError(
            f"every category needs a source_code to be named in an answer; "
            f"{len(missing)} have none, first {missing[0]!r}"
        )
    reserved = [c.id for c in taxonomy.categories if c.source_code == ABSTAIN_CODE]
    if reserved:
        raise ValueError(
            f"source_code {ABSTAIN_CODE} is reserved for abstaining; "
            f"{reserved[0]!r} uses it, so no answer could ever name that category"
        )
    seen: dict[int, str] = {}
    for category in taxonomy.categories:
        clash = seen.get(category.source_code)
        if clash is not None:
            raise ValueError(
                f"source_code {category.source_code} is used by both {clash!r} "
                f"and {category.id!r}; an answer naming it would be ambiguous"
            )
        seen[category.source_code] = category.id
    excerpts = excerpts or {}
    per_text = examples if examples is not None else [()] * len(texts)
    lines = [_INSTRUCTIONS.format(abstain=ABSTAIN_CODE)]
    if rule:
        lines.append(rule + "\n")
    lines.append(CATEGORIES_HEADER)
    lines.append(f"{ABSTAIN_CODE}: {ABSTAIN_LABEL}")
    for category in taxonomy.categories:
        extra = excerpts.get(category.id)
        if extra:
            lines.append(f"{category.source_code}: {category.name} - {extra}")
        else:
            lines.append(f"{category.source_code}: {category.name}")
    lines.append("")
    lines.append(ARTICLES_MARKER)
    for index, (text, shown) in enumerate(zip(texts, per_text), start=1):
        lines.append(f"{index}. {_one_line(text)}")
        for description, category_id in shown:
            lines.append(f"     similar: {_one_line(description)} -> {category_id}")
    return "\n".join(lines)


def split_prompt(prompt: str) -> PromptParts:
    system, marker, rest = prompt.partition(ARTICLES_MARKER)
    return PromptParts(system=system, user=marker + rest)


def _integer(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _code(value: object) -> int | None:
    if isinstance(value, str) and value.isascii() and value.isdigit():
        return int(value)
    return _integer(value)


def parse_codes(raw: str, expected: int) -> list[int]:
    try:
        document = json.loads(raw)
    except ValueError:
        document = None
    if not isinstance(document, dict):
        raise AnswerError("labeller reply is not a JSON object")
    items = document.get("answers")
    if not isinstance(items, list):
        raise AnswerError("labeller reply's 'answers' is not a list")
    codes: dict[int, int] = {}
    for entry in items:
        item = _integer(entry.get("item")) if isinstance(entry, dict) else None
        code = _code(entry.get("code")) if isinstance(entry, dict) else None
        if item is None or code is None:
            raise AnswerError(
                f"labeller answer {entry!r} is not an object with integer item and code"
            )
        if not 1 <= item <= expected:
            raise AnswerError(f"answer names item {item}, but {expected} items were asked")
        if item in codes:
            raise AnswerError(
                f"answer names item {item} twice; a duplicate is not a result "
                f"that can be attributed to one item"
            )
        codes[item] = code
    if len(codes) != expected:
        raise AnswerError(
            f"labeller answered {len(codes)} of {expected} items; it must "
            f"answer every item it is given"
        )
    return [codes[index] for index in range(1, expected + 1)]


def strip_fence(text: str) -> tuple[str, bool]:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped, False
    lines = stripped.splitlines()
    body = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
    return "\n".join(body).strip(), True


def load_descriptions(path: Path | str) -> dict[str, str]:
    target = Path(path)
    if not target.is_file():
        raise ValueError(f"descriptions file {target} does not exist")
    with open(target, encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    rows = document.get("descriptions") if isinstance(document, dict) else None
    if not isinstance(rows, list):
        raise ValueError(f"{target} has no 'descriptions' list")
    result: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict) or "id" not in row or "description" not in row:
            raise ValueError(f"{target} has a row without 'id' and 'description': {row!r}")
        if row.get("status") != "provisional":
            raise ValueError(
                f"{target} row {row['id']!r} has status {row.get('status')!r}, "
                f"only provisional descriptions can be loaded"
            )
        result[row["id"]] = row["description"]
    return result


@overload
def read_rule(rule_path: Path | str) -> str: ...


@overload
def read_rule(rule_path: None) -> None: ...


def read_rule(rule_path: Path | str | None) -> str | None:
    if rule_path is None:
        return None
    text = Path(rule_path).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"rule file {rule_path} is empty")
    return text
