from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from labeling.io import _write_jsonl
from taxonomy.schema import Taxonomy

EXISTING_SOURCES = frozenset({"manual_label", "synthetic", "hitl_review", "expert_audit"})

RULE_LABEL_SOURCE = "rule_label"

LLM_LABEL_SOURCE = "llm_label"


@dataclass(frozen=True)
class Labeled:
    key: str
    description: str
    category: str | None
    source: str
    out_of_scope: bool = False
    reason: str | None = None
    group: int | None = None

    def __post_init__(self):
        if self.out_of_scope and self.category is not None:
            raise ValueError(f"{self.key!r} is out of scope and may not carry a category")
        if not self.out_of_scope and self.category is None:
            raise ValueError(f"{self.key!r} needs a category or must be out of scope")
        if not self.description.strip():
            raise ValueError(
                f"{self.key!r} has a blank description; the corpus reader drops "
                f"such a row silently, so a written count would overstate what "
                f"landed"
            )
        if not self.source.strip():
            raise ValueError(f"{self.key!r} has a blank source; every row needs provenance")
        if self.source in EXISTING_SOURCES:
            raise ValueError(
                f"{self.key!r} carries source {self.source!r}, one of "
                f"reviewed_examples's existing values {sorted(EXISTING_SOURCES)}; "
                f"this corpus writes {RULE_LABEL_SOURCE!r} or {LLM_LABEL_SOURCE!r} "
                f"instead, so a rule- or model-labelled row is never mistaken for "
                f"one of those - 'synthetic' most of all, which means an "
                f"LLM-*generated* example and would make a future reader discard "
                f"this real invoice text as fabricated"
            )


def write_corpus(
    path: Path | str, rows: Iterable[Labeled], *, taxonomy: Taxonomy | None = None
) -> int:
    known = None if taxonomy is None else {c.id for c in taxonomy.categories}
    rows = list(rows)
    for row in rows:
        if row.out_of_scope:
            raise ValueError(
                f"{row.key!r} is an out-of-scope row and does not belong in "
                f"the corpus; write it with write_out_of_scope"
            )
        if known is not None and row.category not in known:
            raise ValueError(f"{row.key!r} names {row.category!r}, not in the taxonomy")

    return _write_jsonl(
        path,
        (
            {
                "description": row.description,
                "category": row.category,
                "source": row.source,
                "key": row.key,
                **({"group": row.group} if row.group is not None else {}),
            }
            for row in rows
        ),
    )


def write_out_of_scope(path: Path | str, rows: Iterable[Labeled]) -> int:
    rows = list(rows)
    for row in rows:
        if not row.out_of_scope:
            raise ValueError(
                f"{row.key!r} is not out of scope and may not be written here; "
                f"write it with write_corpus"
            )
    return _write_jsonl(
        path,
        (
            {
                "key": row.key,
                "description": row.description,
                "reason": row.reason,
                "source": row.source,
            }
            for row in rows
        ),
    )
