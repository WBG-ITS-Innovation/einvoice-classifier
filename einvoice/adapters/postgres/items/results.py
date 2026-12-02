from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from einvoice.adapters.postgres.connection import in_transaction, transaction
from einvoice.adapters.postgres.items._base import _ItemStoreBase, _row_to_result
from einvoice.normalize import is_numeric_only, normalize
from einvoice.types import (
    INTAKE_RULE_SOURCE,
    ClassificationResult,
    Item,
    Prediction,
    check_out_of_scope,
)

if TYPE_CHECKING:
    from psycopg import Connection


_RECORD_ITEMS_SQL = """
    UPDATE invoice_items i SET
        state = r.state::item_state, final_category = r.final_category,
        final_confidence = r.final_confidence, final_source = r.final_source,
        tier1_model_version = r.tier1_model_version,
        tier2_model_version = r.tier2_model_version,
        tier3_model_version = r.tier3_model_version,
        taxonomy_version = r.taxonomy_version,
        threshold_policy_version = r.policy_version, threshold_band_id = r.band_id,
        threshold_tau1 = r.tau1, threshold_tau2 = r.tau2, threshold_tau3 = r.tau3,
        error_message = r.error,
        intake_rules_version = r.intake_rules_version, intake_rule = r.intake_rule,
        out_of_scope_reason = r.out_of_scope_reason,
        processing_started_at = NULL,
        finalized_at = COALESCE(i.finalized_at, now())
    FROM unnest(
        %s::text[], %s::int[], %s::text[], %s::text[], %s::float8[], %s::text[],
        %s::text[], %s::text[], %s::text[], %s::text[],
        %s::text[], %s::text[], %s::float8[], %s::float8[], %s::float8[],
        %s::text[], %s::text[], %s::text[], %s::text[]
    ) AS r(invoice_id, line_no, state, final_category, final_confidence, final_source,
           tier1_model_version, tier2_model_version, tier3_model_version, taxonomy_version,
           policy_version, band_id, tau1, tau2, tau3,
           error, intake_rules_version, intake_rule, out_of_scope_reason)
    WHERE i.invoice_id = r.invoice_id AND i.line_no = r.line_no
    RETURNING i.invoice_id, i.line_no, i.id, i.retry_count
"""

_RECORD_PREDICTIONS_SQL = """
    INSERT INTO predictions_log (
        item_id, tier, attempt, model_version, taxonomy_version,
        threshold_policy_version, threshold_band_id, predictions
    )
    SELECT p.item_id, p.tier, p.attempt, p.model_version, p.taxonomy_version,
           p.policy_version, p.band_id, p.predictions
      FROM unnest(
          %s::uuid[], %s::text[], %s::int[], %s::text[], %s::text[],
          %s::text[], %s::text[], %s::jsonb[]
      ) WITH ORDINALITY AS p(item_id, tier, attempt, model_version, taxonomy_version,
                             policy_version, band_id, predictions, ord)
     ORDER BY p.ord
    ON CONFLICT (item_id, tier, attempt) DO NOTHING
"""


def _segments(results: Sequence[ClassificationResult]) -> list[list[ClassificationResult]]:
    segments: list[list[ClassificationResult]] = []
    seen: set[tuple[str, int]] = set()
    for result in results:
        key = (result.item.invoice_id, result.item.line_no)
        if not segments or key in seen:
            segments.append([])
            seen = set()
        segments[-1].append(result)
        seen.add(key)
    return [
        sorted(segment, key=lambda r: (r.item.invoice_id, r.item.line_no)) for segment in segments
    ]


def _item_columns(result: ClassificationResult) -> tuple[Any, ...]:
    t = result.thresholds
    versions = result.model_versions or {}
    return (
        result.item.invoice_id,
        result.item.line_no,
        result.state.value,
        result.final_category,
        result.final_confidence,
        result.final_source,
        versions.get("tier1"),
        versions.get("tier2"),
        versions.get("tier3"),
        result.taxonomy_version,
        t.policy_version if t else None,
        t.band_id if t else None,
        t.tau1 if t else None,
        t.tau2 if t else None,
        t.tau3 if t else None,
        result.error,
        versions.get(INTAKE_RULE_SOURCE),
        result.intake_rule,
        result.out_of_scope_reason,
    )


def _prediction_columns(
    result: ClassificationResult, item_id: Any, attempt: int
) -> list[tuple[Any, ...]]:
    t = result.thresholds
    versions = result.model_versions or {}
    return [
        (
            item_id,
            tier,
            attempt,
            versions.get(tier),
            result.taxonomy_version,
            t.policy_version if t else None,
            t.band_id if t else None,
            Jsonb([{"category": p.category, "confidence": p.confidence} for p in predictions]),
        )
        for tier, predictions in (result.tier_predictions or {}).items()
    ]


class _ResultsMixin(_ItemStoreBase):
    def record_result(self, result: ClassificationResult) -> None:
        self.record_results([result])

    def record_results(self, results: Sequence[ClassificationResult]) -> None:
        if not results:
            return
        for result in results:
            check_out_of_scope(result)
        segments = _segments(results)

        def record(conn: Connection[Any]) -> None:
            for segment in segments:
                self._record_segment(conn, segment)

        in_transaction(self._pool, record)

    def _record_segment(
        self, conn: Connection[Any], results: Sequence[ClassificationResult]
    ) -> None:
        rows = [_item_columns(result) for result in results]
        updated = {
            (invoice_id, line_no): (item_id, retry_count)
            for invoice_id, line_no, item_id, retry_count in conn.execute(
                _RECORD_ITEMS_SQL, [list(column) for column in zip(*rows, strict=True)]
            ).fetchall()
        }
        predictions: list[tuple[Any, ...]] = []
        for result in results:
            key = (result.item.invoice_id, result.item.line_no)
            found = updated.get(key)
            if found is None:
                found = self._insert_for_result(conn, result)
            item_id, retry_count = found
            predictions.extend(_prediction_columns(result, item_id, retry_count + 1))
        if predictions:
            conn.execute(
                _RECORD_PREDICTIONS_SQL, [list(column) for column in zip(*predictions, strict=True)]
            )

    def _insert_for_result(
        self, conn: Connection[Any], result: ClassificationResult
    ) -> tuple[str, int]:
        item = result.item
        t = result.thresholds
        versions = result.model_versions or {}
        normalized = normalize(item.description, self._normalization)
        return conn.execute(  # type: ignore[return-value]
            """
            INSERT INTO invoice_items (
                invoice_id, line_no, description, normalized_description,
                is_numeric_only, line_value, currency, context, state,
                final_category, final_confidence, final_source,
                tier1_model_version, tier2_model_version, tier3_model_version,
                taxonomy_version,
                threshold_policy_version, threshold_band_id,
                threshold_tau1, threshold_tau2, threshold_tau3,
                error_message, intake_rules_version, intake_rule, out_of_scope_reason,
                finalized_at
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s,
                %s, %s, %s,
                %s,
                %s, %s,
                %s, %s, %s,
                %s, %s, %s, %s, now()
            )
            ON CONFLICT (invoice_id, line_no) DO UPDATE SET
                state = EXCLUDED.state,
                final_category = EXCLUDED.final_category,
                final_confidence = EXCLUDED.final_confidence,
                final_source = EXCLUDED.final_source,
                tier1_model_version = EXCLUDED.tier1_model_version,
                tier2_model_version = EXCLUDED.tier2_model_version,
                tier3_model_version = EXCLUDED.tier3_model_version,
                taxonomy_version = EXCLUDED.taxonomy_version,
                threshold_policy_version = EXCLUDED.threshold_policy_version,
                threshold_band_id = EXCLUDED.threshold_band_id,
                threshold_tau1 = EXCLUDED.threshold_tau1,
                threshold_tau2 = EXCLUDED.threshold_tau2,
                threshold_tau3 = EXCLUDED.threshold_tau3,
                error_message = EXCLUDED.error_message,
                intake_rules_version = EXCLUDED.intake_rules_version,
                intake_rule = EXCLUDED.intake_rule,
                out_of_scope_reason = EXCLUDED.out_of_scope_reason,
                finalized_at = COALESCE(invoice_items.finalized_at, EXCLUDED.finalized_at)
            RETURNING id, retry_count
            """,
            (
                item.invoice_id,
                item.line_no,
                item.description,
                normalized,
                is_numeric_only(normalized),
                item.line_value,
                item.currency,
                Jsonb(item.context or {}),
                result.state.value,
                result.final_category,
                result.final_confidence,
                result.final_source,
                versions.get("tier1"),
                versions.get("tier2"),
                versions.get("tier3"),
                result.taxonomy_version,
                t.policy_version if t else None,
                t.band_id if t else None,
                t.tau1 if t else None,
                t.tau2 if t else None,
                t.tau3 if t else None,
                result.error,
                versions.get(INTAKE_RULE_SOURCE),
                result.intake_rule,
                result.out_of_scope_reason,
            ),
        ).fetchone()

    def append_predictions(
        self,
        item: Item,
        tier: str,
        predictions: Sequence[Prediction],
        *,
        attempt: int = 1,
    ) -> None:
        with transaction(self._pool) as conn:
            found = conn.execute(
                "SELECT id FROM invoice_items WHERE invoice_id = %s AND line_no = %s",
                (item.invoice_id, item.line_no),
            ).fetchone()
            if found is None:
                return
            conn.execute(
                """
                INSERT INTO predictions_log (item_id, tier, attempt, predictions)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (item_id, tier, attempt) DO NOTHING
                """,
                (
                    found[0],
                    tier,
                    attempt,
                    Jsonb(
                        [{"category": p.category, "confidence": p.confidence} for p in predictions]
                    ),
                ),
            )

    def get_result(self, invoice_id: str, line_no: int) -> ClassificationResult | None:
        with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            row = cur.execute(
                "SELECT * FROM invoice_items WHERE invoice_id = %s AND line_no = %s",
                (invoice_id, line_no),
            ).fetchone()
        if row is None:
            return None
        if row["finalized_at"] is None:
            return None

        result = _row_to_result(row)

        with self._pool.connection() as conn:
            pred_rows = conn.execute(
                """
                SELECT tier, predictions FROM (
                    SELECT tier, predictions, attempt,
                           MAX(attempt) OVER () AS latest_attempt
                    FROM predictions_log
                    WHERE item_id = %s
                ) latest
                WHERE attempt = latest_attempt
                """,
                (row["id"],),
            ).fetchall()
        tier_predictions = {
            tier: [Prediction(p["category"], p["confidence"]) for p in preds]
            for tier, preds in pred_rows
        }

        return dataclasses.replace(result, tier_predictions=tier_predictions)

    def predictions(self, invoice_id: str, line_no: int) -> list[Mapping[str, Any]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT p.tier, p.attempt, p.predictions, p.produced_at
                FROM predictions_log p
                JOIN invoice_items i ON i.id = p.item_id
                WHERE i.invoice_id = %s AND i.line_no = %s
                ORDER BY p.produced_at, p.id
                """,
                (invoice_id, line_no),
            ).fetchall()
        return [
            {
                "tier": tier,
                "attempt": attempt,
                "predictions": [Prediction(p["category"], p["confidence"]) for p in preds],
                "recorded_at": recorded_at,
            }
            for tier, attempt, preds, recorded_at in rows
        ]

    def tier_predictions(
        self, items: Sequence[Item]
    ) -> dict[tuple[str, int], dict[str, list[Prediction]]]:
        if not items:
            return {}
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT invoice_id, line_no, tier, predictions FROM (
                    SELECT i.invoice_id, i.line_no, p.tier, p.predictions, p.attempt,
                           MAX(p.attempt) OVER (PARTITION BY p.item_id) AS latest_attempt
                    FROM (
                        SELECT unnest(%s::text[]) AS invoice_id, unnest(%s::int[]) AS line_no
                    ) AS refs
                    JOIN invoice_items i
                      ON i.invoice_id = refs.invoice_id AND i.line_no = refs.line_no
                    JOIN predictions_log p ON p.item_id = i.id
                ) logged
                WHERE attempt = latest_attempt
                """,
                ([item.invoice_id for item in items], [item.line_no for item in items]),
            ).fetchall()
        answer: dict[tuple[str, int], dict[str, list[Prediction]]] = {}
        for invoice_id, line_no, tier, preds in rows:
            answer.setdefault((invoice_id, line_no), {})[tier] = [
                Prediction(p["category"], p["confidence"]) for p in preds
            ]
        return answer

    def tier_model_versions(self, items: Sequence[Item]) -> dict[tuple[str, int], dict[str, str]]:
        if not items:
            return {}
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT invoice_id, line_no, tier, model_version FROM (
                    SELECT i.invoice_id, i.line_no, p.tier, p.model_version, p.attempt,
                           MAX(p.attempt) OVER (PARTITION BY p.item_id) AS latest_attempt
                    FROM (
                        SELECT unnest(%s::text[]) AS invoice_id, unnest(%s::int[]) AS line_no
                    ) AS refs
                    JOIN invoice_items i
                      ON i.invoice_id = refs.invoice_id AND i.line_no = refs.line_no
                    JOIN predictions_log p ON p.item_id = i.id
                ) logged
                WHERE attempt = latest_attempt AND model_version IS NOT NULL
                """,
                ([item.invoice_id for item in items], [item.line_no for item in items]),
            ).fetchall()
        answer: dict[tuple[str, int], dict[str, str]] = {}
        for invoice_id, line_no, tier, version in rows:
            answer.setdefault((invoice_id, line_no), {})[tier] = version
        return answer
