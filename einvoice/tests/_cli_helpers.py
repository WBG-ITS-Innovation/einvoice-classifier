from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from einvoice.classifiers import StubClassifier
from einvoice.normalize import DEFAULT_NORMALIZATION, behaviour_fingerprint

TAXONOMY = "profiles/example/taxonomy/v1.yaml"


POLICY = "profiles/example/thresholds/v1.yaml"


def _write_csv(
    path: Path | str, rows: Iterable[Mapping[str, Any]], fieldnames: Sequence[str]
) -> str:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


_NORM = behaviour_fingerprint(DEFAULT_NORMALIZATION)


def _stub_tier3(confidence: tuple[float, float] = (0.9, 1.0)) -> StubClassifier:
    from einvoice.classifiers import StubClassifier
    from taxonomy.schema import load_taxonomy

    taxonomy = load_taxonomy("profiles/example/taxonomy/v1.yaml")
    return StubClassifier(
        name="stub-tier3",
        version="stub-tier3-1",
        taxonomy_version=taxonomy.version,
        categories=[c.id for c in taxonomy.categories],
        confidence_range=confidence,
        seed=3,
    )
