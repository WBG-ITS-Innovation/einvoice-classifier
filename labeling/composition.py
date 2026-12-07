from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from labeling.io import _atomic_write
from taxonomy.schema import Taxonomy


@dataclass(frozen=True)
class Composition:
    counts: dict[str, int]
    source: str
    rows: int
    taxonomy_version: str


def composition_from_codes(codes: Sequence[int], taxonomy: Taxonomy, *, source: str) -> Composition:
    if len(codes) == 0:
        raise ValueError("no rows to compose")
    by_code = {c.source_code: c.id for c in taxonomy.categories if c.source_code is not None}
    counts = {c.id: 0 for c in taxonomy.categories}
    for code in codes:
        category = by_code.get(int(code))
        if category is None:
            raise ValueError(f"source_code {int(code)} is not in taxonomy {taxonomy.version}")
        counts[category] += 1
    return Composition(
        counts=counts, source=source, rows=len(codes), taxonomy_version=taxonomy.version
    )


def write_composition(path: Path | str, composition: Composition) -> None:
    document = {
        "source": composition.source,
        "rows": composition.rows,
        "taxonomy_version": composition.taxonomy_version,
        "counts": composition.counts,
    }
    with _atomic_write(path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(document, indent=2, ensure_ascii=False, sort_keys=False) + "\n")


def read_composition(path: Path | str) -> Composition:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    counts = {str(k): int(v) for k, v in document["counts"].items()}
    total = sum(counts.values())
    if total != document["rows"]:
        raise ValueError(f"{path}: counts sum to {total} but rows says {document['rows']}")
    return Composition(
        counts=counts,
        source=document["source"],
        rows=int(document["rows"]),
        taxonomy_version=document["taxonomy_version"],
    )
