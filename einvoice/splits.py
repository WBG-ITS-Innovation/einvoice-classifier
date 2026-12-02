from __future__ import annotations

import random
from collections.abc import Callable, Sequence

from einvoice.corpus import LabeledExample
from einvoice.normalize import NormalizationConfig


class SplitError(Exception): ...


def content_key(normalization: NormalizationConfig, example: LabeledExample) -> tuple[str, str]:
    return (example.category, normalization.apply(example.description))


def split_by_content(
    examples: Sequence[LabeledExample],
    *,
    normalization: NormalizationConfig,
    fractions: dict[str, float],
    seed: int,
) -> dict[str, list[LabeledExample]]:
    return _split(
        examples,
        unit=lambda example: content_key(normalization, example),
        fractions=fractions,
        seed=seed,
    )


def split_by_group(
    examples: Sequence[LabeledExample],
    *,
    fractions: dict[str, float],
    seed: int,
) -> dict[str, list[LabeledExample]]:
    ungrouped = sum(1 for example in examples if example.group is None)
    if ungrouped:
        raise SplitError(
            f"{ungrouped} of {len(examples)} examples carry no group, so a split by "
            f"group cannot keep their near-copies on one side"
        )
    first_category: dict[str, str] = {}
    for example in examples:
        first_category.setdefault(example.group, example.category)
    return _split(
        examples,
        unit=lambda example: (first_category[example.group], example.group),
        fractions=fractions,
        seed=seed,
    )


def _split(
    examples: Sequence[LabeledExample],
    *,
    unit: Callable[[LabeledExample], tuple[str, str]],
    fractions: dict[str, float],
    seed: int,
) -> dict[str, list[LabeledExample]]:
    total_fraction = sum(fractions.values())
    if total_fraction >= 1.0:
        raise SplitError(f"fractions must leave a remainder, they sum to {total_fraction}")

    groups, by_category = _group(examples, unit)

    names = list(fractions)
    parts: dict[str, list[LabeledExample]] = {name: [] for name in names}
    parts["remainder"] = []

    rng = random.Random(seed)
    for category in sorted(by_category):
        pending = list(by_category[category])
        rng.shuffle(pending)
        total_rows = sum(len(groups[key]) for key in pending)

        for name in names:
            drawn_keys = _draw(pending, groups, total_rows * fractions[name])
            for key in drawn_keys:
                parts[name].extend(groups[key])
            taken = set(drawn_keys)
            pending = [key for key in pending if key not in taken]
        for key in pending:
            parts["remainder"].extend(groups[key])

    return parts


def _group(
    examples: Sequence[LabeledExample],
    unit: Callable[[LabeledExample], tuple[str, str]],
) -> tuple[dict[tuple[str, str], list[LabeledExample]], dict[str, list[tuple[str, str]]]]:
    groups: dict[tuple[str, str], list[LabeledExample]] = {}
    by_category: dict[str, list[tuple[str, str]]] = {}
    for example in examples:
        key = unit(example)
        if key not in groups:
            groups[key] = []
            by_category.setdefault(key[0], []).append(key)
        groups[key].append(example)
    return groups, by_category


def _draw(
    pending: list[tuple[str, str]],
    groups: dict[tuple[str, str], list[LabeledExample]],
    target: float,
) -> list[tuple[str, str]]:
    drawn_rows = 0
    drawn_keys: list[tuple[str, str]] = []
    for key in pending:
        if drawn_rows >= target:
            break
        if len(pending) - len(drawn_keys) <= 1:
            break
        candidate_rows = len(groups[key])
        overshoot = (drawn_rows + candidate_rows) - target
        undershoot = target - drawn_rows
        if overshoot > undershoot:
            continue
        drawn_keys.append(key)
        drawn_rows += candidate_rows
    return drawn_keys


def dedupe_by_content(rows: Sequence[dict]) -> list[dict]:
    seen: set[tuple[str, str]] = set()
    deduped = []
    for row in rows:
        key = (row["normalized"], row["category"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return deduped


def stride_sample(rows: Sequence[dict], count: int) -> list[dict]:
    if count <= 0:
        return []
    if len(rows) <= count:
        return list(rows)
    step = len(rows) / count
    return [rows[int(i * step)] for i in range(count)]


__all__ = [
    "SplitError",
    "content_key",
    "dedupe_by_content",
    "split_by_content",
    "split_by_group",
    "stride_sample",
]
