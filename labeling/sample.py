from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence

import numpy

from labeling.keys import KeyedItem


def partition(
    items: Sequence[KeyedItem], head_size: int
) -> tuple[list[KeyedItem], list[KeyedItem]]:
    ordered = sorted(items, key=lambda i: (-i.raw_count, i.key))
    return ordered[:head_size], ordered[head_size:]


def coverage(subset: Sequence[KeyedItem], universe: Sequence[KeyedItem]) -> float:
    total = sum(i.raw_count for i in universe)
    if total == 0:
        return 0.0
    return sum(i.raw_count for i in subset) / total


def stratified(
    items: Sequence[KeyedItem],
    groups: numpy.ndarray,
    size: int,
    seed: int,
) -> list[KeyedItem]:
    if len(groups) != len(items):
        raise ValueError(
            f"need one group per item, got {len(groups)} groups for {len(items)} items"
        )
    rng = random.Random(seed)
    members: dict[int, list[KeyedItem]] = defaultdict(list)
    for item, group in zip(items, groups):
        members[int(group)].append(item)
    for bucket in members.values():
        rng.shuffle(bucket)

    order = sorted(members)
    rng.shuffle(order)
    picked: list[KeyedItem] = []
    depth = 0
    while len(picked) < size:
        took_any = False
        for group in order:
            bucket = members[group]
            if depth < len(bucket):
                picked.append(bucket[depth])
                took_any = True
                if len(picked) == size:
                    return picked
        if not took_any:
            break
        depth += 1
    return picked
