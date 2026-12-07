from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from einvoice.types import Item
from preprocessor.canonical import iter_items

CORPUS = "corpus"
GOLD = "gold"


@dataclass(frozen=True)
class GoldLabel:
    category: str | None
    out_of_scope_reason: str | None
    half: str | None


@dataclass(frozen=True)
class Record:
    number: int
    item: Item
    gold: GoldLabel | None = None


@dataclass(frozen=True)
class Sample:
    fraction: float
    seed: int

    def __post_init__(self) -> None:
        if not 0 < self.fraction <= 1:
            raise ValueError(f"a sample fraction must be in (0, 1], got {self.fraction}")


@dataclass
class ReadCounts:
    read: int = 0
    sampled_out: int = 0
    blank_skipped: int = 0

    def as_payload(self) -> dict[str, int]:
        return {
            "read": self.read,
            "sampled_out": self.sampled_out,
            "blank_skipped": self.blank_skipped,
        }


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def _item(number: int, description: str) -> Item:
    return Item(invoice_id=f"{number:08d}", line_no=1, description=description)


def corpus_records(
    path: str | Path,
    counts: ReadCounts,
    *,
    sample: Sample | None = None,
    limit: int | None = None,
) -> Iterator[Record]:
    fraction = sample.fraction if sample is not None else 1.0
    draw = random.Random(sample.seed) if sample is not None else None  # noqa: S311 - a reproducible sample, not a secret
    for record in iter_items(path, limit=limit):
        counts.read += 1
        if draw is not None and fraction < 1 and draw.random() >= fraction:
            counts.sampled_out += 1
            continue
        if not record.strip():
            counts.blank_skipped += 1
            continue
        yield Record(number=counts.read, item=_item(counts.read, record))


def read_gold_halves(path: str | Path | None) -> dict[str, str]:
    if path is None:
        return {}
    with open(path, encoding="utf-8") as handle:
        return dict(json.load(handle)["side"])


def gold_records(
    path: str | Path,
    counts: ReadCounts,
    *,
    halves: dict[str, str],
    limit: int | None = None,
) -> Iterator[Record]:
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if limit is not None and counts.read >= limit:
                return
            if not line.strip():
                continue
            row = json.loads(line)
            counts.read += 1
            description = str(row["description"])
            if not description.strip():
                counts.blank_skipped += 1
                continue
            yield Record(
                number=counts.read,
                item=_item(counts.read, description),
                gold=GoldLabel(
                    category=row.get("category"),
                    out_of_scope_reason=row.get("reason"),
                    half=halves.get(row.get("key", "")) if halves else None,
                ),
            )


def count_records(kind: str, path: str | Path, limit: int | None) -> int:
    counts = ReadCounts()
    if kind == CORPUS:
        for _ in iter_items(path, limit=limit):
            counts.read += 1
    else:
        for _ in gold_records(path, counts, halves={}, limit=limit):
            pass
    return counts.read
