from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from datetime import datetime

from psycopg.rows import dict_row

from einvoice.adapters.postgres.connection import transaction
from einvoice.adapters.postgres.items._base import _row_to_result
from einvoice.adapters.postgres.items._sql import (
    _CATEGORY_REVIEW_SQL,
    _OUT_OF_SCOPE_REVIEW_SQL,
    _PENDING_REVIEW_SQL,
)
from einvoice.adapters.postgres.items.results import _ResultsMixin
from einvoice.types import (
    REVIEWABLE_STATES,
    RULABLE_OUT_OF_SCOPE_STATES,
    ClassificationResult,
    check_one_decision,
)


class _ReviewMixin(_ResultsMixin):
    def record_review(
        self,
        invoice_id: str,
        line_no: int,
        *,
        category: str | None = None,
        out_of_scope_reason: str | None = None,
        by: str,
        at: datetime,
        note: str | None = None,
    ) -> bool:
        check_one_decision(category, out_of_scope_reason)
        decision: str | None
        if category is not None:
            sql, decision, accepted_from = _CATEGORY_REVIEW_SQL, category, REVIEWABLE_STATES
        else:
            sql, decision, accepted_from = (
                _OUT_OF_SCOPE_REVIEW_SQL,
                out_of_scope_reason,
                RULABLE_OUT_OF_SCOPE_STATES,
            )
        with transaction(self._pool) as conn:
            cursor = conn.execute(
                sql,
                (decision, by, at, note, invoice_id, line_no, [s.value for s in accepted_from]),
            )
            return cursor.rowcount == 1

    def review_queue(
        self, limit: int, *, bands: Sequence[str] | None = None
    ) -> Sequence[ClassificationResult]:
        with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=dict_row) as cur,
        ):
            rows = cur.execute(
                """
                SELECT * FROM invoice_items
                 WHERE state = 'LOW_CONFIDENCE'
                   AND (%s::text[] IS NULL OR threshold_band_id = ANY(%s::text[]))
                 ORDER BY line_value DESC NULLS FIRST, invoice_id, line_no
                 LIMIT %s
                """,
                (
                    None if bands is None else list(bands),
                    None if bands is None else list(bands),
                    limit,
                ),
            ).fetchall()
        queued = [_row_to_result(row) for row in rows]
        predictions = self.tier_predictions([r.item for r in queued])
        return [
            dataclasses.replace(
                r, tier_predictions=predictions.get((r.item.invoice_id, r.item.line_no), {})
            )
            for r in queued
        ]

    def pending_reviews(self, limit: int) -> Sequence[ClassificationResult]:
        with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(
                f"""
                    SELECT * FROM invoice_items i
                     WHERE {_PENDING_REVIEW_SQL}
                     ORDER BY i.reviewed_at
                     LIMIT %s
                    """,  # noqa: S608 - interpolates module SQL constants and ItemState values; every value is a bound parameter
                (limit,),
            ).fetchall()
        return [_row_to_result(row) for row in rows]

    def has_pending_reviews(self) -> bool:
        return self._exists(
            f"SELECT EXISTS (SELECT 1 FROM invoice_items i WHERE {_PENDING_REVIEW_SQL})"  # noqa: S608 - interpolates module SQL constants and ItemState values; every value is a bound parameter
        )

    def record_examples(
        self, results: Sequence[ClassificationResult], *, source: str, taxonomy_version: str
    ) -> int:
        rows = [
            (
                result.review.category,
                taxonomy_version,
                source,
                result.review.by,
                result.review.at,
                result.review.note,
                result.item.invoice_id,
                result.item.line_no,
            )
            for result in results
            if result.review is not None and result.review.category is not None
        ]
        if not rows:
            return 0
        with transaction(self._pool) as conn, conn.cursor() as cur:
            cur.executemany(
                """
                    INSERT INTO reviewed_examples (
                        item_id, normalized_description, final_category,
                        taxonomy_version, source, reviewer, reviewed_at, notes
                    )
                    SELECT i.id, i.normalized_description, %s, %s, %s, %s, %s, %s
                    FROM invoice_items i
                    WHERE i.invoice_id = %s AND i.line_no = %s
                    ON CONFLICT (item_id) WHERE item_id IS NOT NULL DO NOTHING
                    """,
                rows,
            )
            return cur.rowcount

    def example_count(self) -> int:
        with self._pool.connection() as conn:
            return conn.execute("SELECT count(*) FROM reviewed_examples").fetchone()[0]  # type: ignore[index, no-any-return]

    def example_categories(self) -> list[str]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT final_category FROM reviewed_examples ORDER BY id"
            ).fetchall()
        return [row[0] for row in rows]

    def example_taxonomy_versions(self) -> list[str]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT taxonomy_version FROM reviewed_examples ORDER BY id"
            ).fetchall()
        return [row[0] for row in rows]
