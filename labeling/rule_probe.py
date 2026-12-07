from __future__ import annotations

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass

from labeling.keys import KeyedItem
from labeling.routing import Outcome, Routed


@dataclass(frozen=True)
class ProbeResult:
    pattern: str
    keys: int
    raw_rows: int
    key_share: float
    raw_share: float
    sample: list[KeyedItem]


def probe_pattern(
    rows: Sequence[tuple[KeyedItem, Routed]],
    pattern: str,
    *,
    heaviest: int = 15,
    random_draw: int = 20,
    seed: int = 0,
) -> ProbeResult:
    regex = re.compile(pattern)
    passing = [item for item, routed in rows if routed.outcome == Outcome.PASS_THROUGH]
    matched = [item for item in passing if regex.search(item.key)]
    total_keys, total_raw = len(passing), sum(i.raw_count for i in passing)
    by_weight = sorted(matched, key=lambda i: (-i.raw_count, i.key))
    sample = by_weight[:heaviest]
    rest = by_weight[heaviest:]
    sample += random.Random(seed).sample(rest, min(random_draw, len(rest)))
    return ProbeResult(
        pattern=pattern,
        keys=len(matched),
        raw_rows=sum(i.raw_count for i in matched),
        key_share=len(matched) / total_keys if total_keys else 0.0,
        raw_share=sum(i.raw_count for i in matched) / total_raw if total_raw else 0.0,
        sample=sample,
    )


def sample_rule(
    rows: Sequence[tuple[KeyedItem, Routed]],
    rule: str,
    *,
    heaviest: int = 15,
    random_draw: int = 85,
    seed: int = 0,
) -> ProbeResult:
    matched = [item for item, routed in rows if routed.rule == rule]
    total_keys, total_raw = len(rows), sum(item.raw_count for item, _ in rows)
    by_weight = sorted(matched, key=lambda i: (-i.raw_count, i.key))
    rest = by_weight[heaviest:]
    sample = by_weight[:heaviest] + random.Random(seed).sample(rest, min(random_draw, len(rest)))
    raw = sum(i.raw_count for i in matched)
    return ProbeResult(
        pattern=rule,
        keys=len(matched),
        raw_rows=raw,
        key_share=len(matched) / total_keys if total_keys else 0.0,
        raw_share=raw / total_raw if total_raw else 0.0,
        sample=sample,
    )
