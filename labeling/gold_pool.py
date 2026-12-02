from __future__ import annotations

import numpy

from labeling.keys import KeyedItem
from labeling.sample import stratified


def withhold_gold_pool(
    tail: list[KeyedItem], groups: numpy.ndarray, size: int, seed: int
) -> tuple[list[KeyedItem], list[KeyedItem], numpy.ndarray]:
    if size <= 0:
        raise ValueError(f"gold pool size must be positive, got {size}")
    gold_pool = stratified(tail, groups, size, seed)
    gold_keys = {item.key for item in gold_pool}
    gold_group_ids = {int(g) for item, g in zip(tail, groups) if item.key in gold_keys}

    remaining_items: list[KeyedItem] = []
    remaining_groups: list[int] = []
    for item, group in zip(tail, groups):
        if int(group) not in gold_group_ids:
            remaining_items.append(item)
            remaining_groups.append(int(group))
    return gold_pool, remaining_items, numpy.asarray(remaining_groups, dtype=numpy.int64)
