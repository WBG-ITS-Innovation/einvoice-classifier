from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy

from labeling.keys import KeyedItem
from labeling.sample import stratified


def _require_grouped(keys: Iterable[str], groups: Mapping[str, int]) -> None:
    missing = sorted(key for key in keys if key not in groups)
    if missing:
        raise ValueError(f"{len(missing)} keys have no group, first {missing[0]!r}")


def _group_of(items: Sequence[KeyedItem], groups: Mapping[str, int]) -> numpy.ndarray:
    _require_grouped((item.key for item in items), groups)
    return numpy.asarray([groups[item.key] for item in items], dtype=numpy.int64)


def withhold(
    items: Sequence[KeyedItem], groups: Mapping[str, int], withheld_keys: set[str]
) -> list[KeyedItem]:
    _require_grouped((item.key for item in items), groups)
    _require_grouped(withheld_keys, groups)
    withheld_groups = {groups[key] for key in withheld_keys}
    return [
        item
        for item in items
        if item.key not in withheld_keys and groups[item.key] not in withheld_groups
    ]


def nested_slices(
    items: Sequence[KeyedItem], groups: Mapping[str, int], sizes: Sequence[int], seed: int
) -> list[list[KeyedItem]]:
    if any(size <= 0 for size in sizes):
        raise ValueError(f"every size must be positive, got {list(sizes)}")
    order = stratified(items, _group_of(items, groups), max(sizes), seed)
    if len(order) < max(sizes):
        raise ValueError(f"only {len(order)} items available, {max(sizes)} asked for")
    return [order[:size] for size in sizes]


def check_group_disjoint(a_keys: set[str], b_keys: set[str], groups: Mapping[str, int]) -> None:
    _require_grouped(a_keys, groups)
    _require_grouped(b_keys, groups)
    shared_keys = a_keys & b_keys
    if shared_keys:
        raise ValueError(f"key {sorted(shared_keys)[0]!r} is in both slices")
    a_groups = {groups[k] for k in a_keys}
    for key in sorted(b_keys):
        if groups[key] in a_groups:
            raise ValueError(f"key {key!r} shares group {groups[key]} with the other slice")


def nearest(
    query: numpy.ndarray, against: numpy.ndarray, chunk: int = 256
) -> tuple[numpy.ndarray, numpy.ndarray]:
    if against.shape[0] == 0:
        raise ValueError("nothing to compare against")
    index = numpy.empty(query.shape[0], dtype=numpy.int64)
    similarity = numpy.empty(query.shape[0], dtype=numpy.float32)
    for start in range(0, query.shape[0], chunk):
        block = query[start : start + chunk] @ against.T
        best = block.argmax(axis=1)
        index[start : start + chunk] = best
        similarity[start : start + chunk] = block[numpy.arange(block.shape[0]), best]
    return index, similarity
