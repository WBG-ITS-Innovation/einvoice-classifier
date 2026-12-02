from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Self

from einvoice.adapters.postgres.rows import row_to_item
from einvoice.normalize import DEFAULT_NORMALIZATION, NormalizationConfig
from einvoice.ports import StoreCapabilities
from einvoice.types import INTAKE_RULE_SOURCE, ClassificationResult, ItemState, Review
from thresholds.schema import Thresholds

if TYPE_CHECKING:
    from psycopg import Connection
    from psycopg_pool import ConnectionPool

POSTGRES_CAPABILITIES = StoreCapabilities(
    atomic_multi_entity_write=True,
    ordered_claim=True,
    analytical_queries=True,
)


def _row_to_result(row: Mapping[str, Any]) -> ClassificationResult:
    policy_version = row["threshold_policy_version"]
    thresholds = (
        Thresholds(
            row["threshold_tau1"],
            row["threshold_tau2"],
            row["threshold_tau3"],
            row["threshold_band_id"],
            policy_version,
        )
        if policy_version is not None
        else None
    )
    model_versions = {
        tier: row[f"{tier}_model_version"]
        for tier in ("tier1", "tier2", "tier3")
        if row[f"{tier}_model_version"] is not None
    }
    if row["intake_rules_version"] is not None:
        model_versions[INTAKE_RULE_SOURCE] = row["intake_rules_version"]
    ruled_out = _ruled_out_of_scope(row)
    review = (
        Review(
            category=row["reviewed_category"],
            by=row["reviewed_by"],
            at=row["reviewed_at"],
            note=row["reviewer_note"],
            out_of_scope_reason=row["out_of_scope_reason"] if ruled_out else None,
        )
        if row["reviewed_at"] is not None
        else None
    )
    return ClassificationResult(
        item=row_to_item(row),
        state=ItemState(row["state"]),
        final_category=row["final_category"],
        final_confidence=row["final_confidence"],
        final_source=row["final_source"],
        model_versions=model_versions,
        taxonomy_version=row["taxonomy_version"],
        thresholds=thresholds,
        review=review,
        finalized_at=row["finalized_at"],
        error=row["error_message"],
        out_of_scope_reason=None if ruled_out else row["out_of_scope_reason"],
        intake_rule=row["intake_rule"],
    )


def _ruled_out_of_scope(row: Mapping[str, Any]) -> bool:
    return (
        row["reviewed_at"] is not None
        and row["reviewed_category"] is None
        and row["state"] == ItemState.OUT_OF_SCOPE.value
        and row["out_of_scope_reason"] is not None
    )


class _BoundConnection:
    def __init__(self, conn: Connection[Any]) -> None:
        self._conn = conn

    @contextmanager
    def connection(self) -> Iterator[Connection[Any]]:
        yield self._conn


class _ItemStoreBase:
    def __init__(
        self, pool: ConnectionPool, *, normalization: NormalizationConfig = DEFAULT_NORMALIZATION
    ) -> None:
        self._pool = pool
        self._normalization = normalization

    @property
    def capabilities(self) -> StoreCapabilities:
        return POSTGRES_CAPABILITIES

    def on(self, conn: Connection[Any]) -> Self:
        bound = copy.copy(self)
        bound._pool = _BoundConnection(conn)  # type: ignore[assignment]
        return bound

    def _exists(self, sql: str, params: Sequence[Any] = ()) -> bool:
        found: bool
        with self._pool.connection() as conn:
            (found,) = conn.execute(sql, params).fetchone()  # type: ignore[misc]
        return found
