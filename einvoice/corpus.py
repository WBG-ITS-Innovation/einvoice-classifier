from __future__ import annotations

import csv
import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from preprocessor.tier1_cleaning import clean_text
from taxonomy.schema import Taxonomy

LABEL_KINDS = ("id", "source_code")

MIN_TOKENS = 3


@dataclass(frozen=True)
class PreparationCounts:
    read: int
    conflicting: int
    short: int
    duplicate: int
    kept: int


class CorpusError(Exception): ...


@dataclass(frozen=True)
class LabeledExample:
    description: str
    category: str
    source: str = "corpus"
    example_id: str | None = None
    group: str | None = None


def _rows(path: Path) -> Iterable[dict]:
    if path.suffix.lower() == ".jsonl":
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
        return
    with open(path, encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def _resolver(taxonomy: Taxonomy, label_kind: str):
    if label_kind not in LABEL_KINDS:
        raise ValueError(f"label_kind must be one of {list(LABEL_KINDS)}, got {label_kind!r}")
    if label_kind == "id":
        known = {category.id for category in taxonomy.categories}
        return lambda label: label if label in known else None
    by_code = {
        str(category.source_code): category.id
        for category in taxonomy.categories
        if category.source_code is not None
    }
    return lambda label: by_code.get(label)


def read_labeled_corpus(
    path: Path | str,
    *,
    taxonomy: Taxonomy,
    description_column: str = "description",
    category_column: str = "category",
    label_kind: str = "id",
    source: str = "corpus",
    uncategorised: list[str] | None = None,
) -> list[LabeledExample]:
    path = Path(path)
    resolve = _resolver(taxonomy, label_kind)

    by_category: dict[str, list[LabeledExample]] = {}
    order: list[str] = []
    for number, row in enumerate(_rows(path), start=1):
        if description_column not in row or category_column not in row:
            raise CorpusError(
                f"{path} row {number} has columns {sorted(row)}; expected "
                f"{description_column!r} and {category_column!r}"
            )
        description = (row[description_column] or "").strip()
        if not description:
            continue
        label = str(row[category_column] or "").strip()
        if not label and uncategorised is not None:
            uncategorised.append(description)
            continue
        category = resolve(label)
        if category is None:
            raise CorpusError(
                f"{path} row {number} carries label {label!r}, which taxonomy "
                f"{taxonomy.version} does not carry as a category {label_kind}"
            )
        row_source = str(row.get("source") or "").strip() or source
        group = row.get("group")
        if category not in by_category:
            by_category[category] = []
            order.append(category)
        by_category[category].append(
            LabeledExample(
                description=description,
                category=category,
                source=row_source,
                group=None if group in (None, "") else str(group),
            )
        )

    return [example for category in order for example in by_category[category]]


def prepare_examples(
    examples: Sequence[LabeledExample],
    *,
    min_tokens: int = MIN_TOKENS,
) -> tuple[list[LabeledExample], PreparationCounts]:
    if min_tokens < 1:
        raise ValueError(f"min_tokens must be at least 1, got {min_tokens}")
    cleaned = [(clean_text(example.description), example) for example in examples]

    categories_per_text: dict[str, set[str]] = {}
    for text, example in cleaned:
        categories_per_text.setdefault(text, set()).add(example.category)

    kept: list[LabeledExample] = []
    seen: set[tuple[str, str]] = set()
    conflicting = short = duplicate = 0
    for text, example in cleaned:
        if len(categories_per_text[text]) > 1:
            conflicting += 1
            continue
        if len(text.split()) < min_tokens:
            short += 1
            continue
        key = (text, example.category)
        if key in seen:
            duplicate += 1
            continue
        seen.add(key)
        kept.append(example)

    return kept, PreparationCounts(
        read=len(examples),
        conflicting=conflicting,
        short=short,
        duplicate=duplicate,
        kept=len(kept),
    )


def cap_per_category(
    examples: Sequence[LabeledExample], max_per_category: int, *, seed: int = 0
) -> list[LabeledExample]:
    buckets: dict[str, list[LabeledExample]] = {}
    order: list[str] = []
    for example in examples:
        if example.category not in buckets:
            buckets[example.category] = []
            order.append(example.category)
        buckets[example.category].append(example)

    rng = random.Random(seed)
    kept: list[LabeledExample] = []
    for category in order:
        bucket = buckets[category]
        if len(bucket) <= max_per_category:
            kept.extend(bucket)
        else:
            kept.extend(rng.sample(bucket, max_per_category))
    return kept


__all__ = [
    "LABEL_KINDS",
    "MIN_TOKENS",
    "CorpusError",
    "LabeledExample",
    "PreparationCounts",
    "cap_per_category",
    "prepare_examples",
    "read_labeled_corpus",
]
