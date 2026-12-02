from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from psycopg.rows import dict_row

from einvoice.adapters.postgres.connection import in_transaction
from einvoice.adapters.postgres.items._base import _ItemStoreBase
from einvoice.adapters.postgres.rows import row_to_item
from einvoice.types import HeldBatch, HeldItem, Prediction, Resettlement
from thresholds.schema import Thresholds

if TYPE_CHECKING:
    from psycopg import Connection

_HELD_SQL = """
    SELECT i.id, i.invoice_id, i.line_no, i.description, i.line_value, i.currency,
           i.context, i.arrived_at, i.threshold_policy_version, i.threshold_band_id,
           i.threshold_tau1, i.threshold_tau2, i.threshold_tau3
      FROM invoice_items i
     WHERE i.state = 'LOW_CONFIDENCE' AND i.reviewed_at IS NULL
       {after}
     ORDER BY i.id
     LIMIT %(limit)s
"""

_HELD_FIRST_SQL = _HELD_SQL.format(after="")

_HELD_AFTER_SQL = _HELD_SQL.format(after="AND i.id > %(after)s::uuid")

_LATEST_BY_TIER_SQL = """
    SELECT item_id, tier, predictions, model_version FROM (
        SELECT p.item_id, p.tier, p.predictions, p.model_version, p.attempt,
               max(p.attempt) OVER (PARTITION BY p.item_id, p.tier) AS latest
          FROM predictions_log p
         WHERE p.item_id = ANY(%s::uuid[])
    ) logged
     WHERE attempt = latest
"""

_RESETTLE_SQL = """
    UPDATE invoice_items i SET
        state = 'DONE',
        final_category = c.category,
        final_confidence = c.confidence,
        final_source = c.source,
        threshold_policy_version = c.policy_version,
        threshold_band_id = c.band_id,
        threshold_tau1 = c.tau1,
        threshold_tau2 = c.tau2,
        threshold_tau3 = c.tau3,
        finalized_at = now(),
        exported_at = NULL
    FROM unnest(
        %s::text[], %s::int[], %s::text[], %s::float8[], %s::text[],
        %s::text[], %s::text[], %s::float8[], %s::float8[], %s::float8[]
    ) AS c(invoice_id, line_no, category, confidence, source,
           policy_version, band_id, tau1, tau2, tau3)
    WHERE i.invoice_id = c.invoice_id AND i.line_no = c.line_no
      AND i.state = 'LOW_CONFIDENCE' AND i.reviewed_at IS NULL
    RETURNING i.id, i.invoice_id, i.line_no
"""

_RESCORE_ESCALATION_SQL = """
    UPDATE predictions_log p
       SET escalated = metric_escalated(i.final_source, p.tier)
      FROM invoice_items i
     WHERE i.id = p.item_id AND p.item_id = ANY(%s::uuid[])
       AND p.escalated IS DISTINCT FROM metric_escalated(i.final_source, p.tier)
"""


def _thresholds(row: dict[str, Any]) -> Thresholds | None:
    if row["threshold_policy_version"] is None:
        return None
    return Thresholds(
        row["threshold_tau1"],
        row["threshold_tau2"],
        row["threshold_tau3"],
        row["threshold_band_id"],
        row["threshold_policy_version"],
    )


class _ReapplyMixin(_ItemStoreBase):
    def held_low_confidence(self, limit: int, *, after: str | None = None) -> HeldBatch:
        if limit <= 0:
            return HeldBatch(items=[])
        params: dict[str, object] = {"limit": limit}
        sql = _HELD_FIRST_SQL
        if after is not None:
            sql = _HELD_AFTER_SQL
            params["after"] = after
        with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(sql, params).fetchall()
            if not rows:
                return HeldBatch(items=[])
            logged = conn.execute(_LATEST_BY_TIER_SQL, ([row["id"] for row in rows],)).fetchall()
        predictions: dict[Any, dict[str, list[Prediction]]] = {}
        versions: dict[Any, dict[str, str]] = {}
        for item_id, tier, preds, version in logged:
            predictions.setdefault(item_id, {})[tier] = [
                Prediction(p["category"], p["confidence"]) for p in preds
            ]
            if version is not None:
                versions.setdefault(item_id, {})[tier] = version
        return HeldBatch(
            items=[
                HeldItem(
                    item=row_to_item(row),
                    thresholds=_thresholds(row),
                    tier_predictions=predictions.get(row["id"], {}),
                    model_versions=versions.get(row["id"], {}),
                )
                for row in rows
            ],
            cursor=str(rows[-1]["id"]),
        )

    def resettle(self, changes: Sequence[Resettlement]) -> list[tuple[str, int]]:
        if not changes:
            return []
        ordered = sorted(changes, key=lambda c: (c.invoice_id, c.line_no))
        params = (
            [c.invoice_id for c in ordered],
            [c.line_no for c in ordered],
            [c.category for c in ordered],
            [c.confidence for c in ordered],
            [c.source for c in ordered],
            [c.thresholds.policy_version for c in ordered],
            [c.thresholds.band_id for c in ordered],
            [c.thresholds.tau1 for c in ordered],
            [c.thresholds.tau2 for c in ordered],
            [c.thresholds.tau3 for c in ordered],
        )

        def settle(conn: Connection[Any]) -> list[tuple[str, int]]:
            moved = conn.execute(_RESETTLE_SQL, params).fetchall()
            if moved:
                conn.execute(_RESCORE_ESCALATION_SQL, ([row[0] for row in moved],))
            return [(invoice_id, line_no) for _, invoice_id, line_no in moved]

        return in_transaction(self._pool, settle)
