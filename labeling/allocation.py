from __future__ import annotations

import heapq
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Allocation:
    size: int
    floor: int
    counts: dict[str, int]
    available: dict[str, int]
    quotas: dict[str, int]

    def inclusion_probability(self, stratum: str) -> float:
        quota = self.quotas[stratum]
        return quota / self.available[stratum] if quota else 0.0

    def to_json(self) -> dict:
        return {
            "size": self.size,
            "floor": self.floor,
            "strata": {
                s: {
                    "count": self.counts.get(s, 0),
                    "available": self.available[s],
                    "quota": self.quotas[s],
                    "inclusion_probability": self.inclusion_probability(s),
                }
                for s in sorted(self.quotas)
            },
        }


def _priority(count: int, extra: int, stratum: str) -> tuple:
    if count > 0:
        return (0, -Fraction(count, 2 * extra + 1), extra, stratum)
    return (1, 0, extra, stratum)


def allocate(
    counts: Mapping[str, int], available: Mapping[str, int], size: int, floor: int
) -> Allocation:
    if floor < 0:
        raise ValueError(f"floor must not be negative, got {floor}")
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")
    unknown = sorted(s for s, n in available.items() if n and s not in counts)
    if unknown:
        raise ValueError(f"stratum {unknown[0]!r} has keys but no count in the composition")
    base = {s: min(n, floor) for s, n in available.items()}
    reserved = sum(base.values())
    if size < reserved:
        raise ValueError(
            f"size {size} is below the {reserved} slots a floor of {floor} reserves; lower --floor or raise the size"
        )
    total = sum(available.values())
    if size > total:
        raise ValueError(f"size {size} exceeds the {total} keys available across all strata")
    quotas = dict(base)
    heap = [
        _priority(counts.get(s, 0), 0, s) for s in sorted(available) if quotas[s] < available[s]
    ]
    heapq.heapify(heap)
    for _ in range(size - reserved):
        *_rest, stratum = heapq.heappop(heap)
        quotas[stratum] += 1
        if quotas[stratum] < available[stratum]:
            heapq.heappush(
                heap, _priority(counts.get(stratum, 0), quotas[stratum] - base[stratum], stratum)
            )
    return Allocation(
        size=size, floor=floor, counts=dict(counts), available=dict(available), quotas=quotas
    )
