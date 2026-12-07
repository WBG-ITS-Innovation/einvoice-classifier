from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from psycopg_pool import ConnectionPool

from einvoice.adapters.postgres.connection import transaction
from einvoice.types import INTAKE_RULE_SOURCE, ClassificationResult, ItemState, WriteReceipt

_COLUMNS = (
    ("invoice_id", "text"),
    ("line_no", "int"),
    ("final_category", "text"),
    ("final_confidence", "double precision"),
    ("final_source", "text"),
    ("state", "item_state"),
    ("taxonomy_version", "text"),
    ("threshold_policy_version", "text"),
    ("threshold_band_id", "text"),
    ("finalized_at", "timestamptz"),
    ("reviewed_at", "timestamptz"),
    ("reviewed_by", "text"),
    ("superseded_category", "text"),
    ("superseded_confidence", "double precision"),
    ("out_of_scope_reason", "text"),
    ("superseded_out_of_scope_reason", "text"),
    ("intake_rules_version", "text"),
    ("intake_rule", "text"),
)

_NAMES = ", ".join(name for name, _ in _COLUMNS)
_ARRAYS = ", ".join(f"%s::{kind}[]" for _, kind in _COLUMNS)
_ASSIGNMENTS = ",\n    ".join(f"{name} = EXCLUDED.{name}" for name, _ in _COLUMNS[2:])
_UPSERT = f"""
INSERT INTO classified_items_output ({_NAMES})
SELECT * FROM unnest({_ARRAYS})
ON CONFLICT (invoice_id, line_no) DO UPDATE SET
    {_ASSIGNMENTS}
"""  # noqa: S608 - interpolates only this module's own column constants


@dataclass(frozen=True)
class PostgresOutputSink:
    pool: ConnectionPool

    def write(self, results: Iterable[ClassificationResult]) -> WriteReceipt:
        rows = [_row(result) for result in results]
        if not rows:
            return WriteReceipt(written=0, sink="postgres")
        columns = [list(column) for column in zip(*rows, strict=True)]
        with transaction(self.pool) as conn:
            conn.execute(_UPSERT, columns)
        return WriteReceipt(written=len(rows), sink="postgres")

    def supports_partial_results(self) -> bool:
        return True


def _row(result: ClassificationResult) -> tuple:
    thresholds = result.thresholds
    review = result.review
    ruled_out = review is not None and review.out_of_scope_reason is not None
    if ruled_out:
        state, out_of_scope_reason = ItemState.OUT_OF_SCOPE, review.out_of_scope_reason
    elif review is not None:
        state, out_of_scope_reason = ItemState.REVIEWED, None
    else:
        state, out_of_scope_reason = result.state, result.out_of_scope_reason
    return (
        result.item.invoice_id,
        result.item.line_no,
        review.category if review else result.final_category,
        None if review else result.final_confidence,
        "review" if review else result.final_source,
        state.value,
        result.taxonomy_version,
        thresholds.policy_version if thresholds else "",
        thresholds.band_id if thresholds else "",
        result.finalized_at,
        review.at if review else None,
        review.by if review else None,
        result.final_category if review else None,
        result.final_confidence if review else None,
        out_of_scope_reason,
        result.out_of_scope_reason if review else None,
        (result.model_versions or {}).get(INTAKE_RULE_SOURCE),
        result.intake_rule,
    )
