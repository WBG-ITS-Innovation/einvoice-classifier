from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from einvoice.adapters.postgres.connection import in_transaction, transaction
from einvoice.cache import CachedResult
from einvoice.ports import CacheFilter

if TYPE_CHECKING:
    from psycopg import Connection
    from psycopg_pool import ConnectionPool

_COLUMNS = (
    "category, confidence, source_tier, context_fingerprint, context_keys, "
    "model_versions, taxonomy_version, cached_at"
)


_LOOKUP_MANY_SQL = f"""
    WITH wanted AS (
        SELECT normalization, normalized_description
          FROM classification_cache
         WHERE normalization = %s AND normalized_description = ANY(%s::text[])
         ORDER BY normalized_description
           FOR UPDATE
    )
    UPDATE classification_cache c
       SET hit_count = c.hit_count + 1, last_hit_at = now()
      FROM wanted w
     WHERE c.normalization = w.normalization
       AND c.normalized_description = w.normalized_description
    RETURNING c.normalized_description, {", ".join("c." + n.strip() for n in _COLUMNS.split(","))}
"""  # noqa: S608 - interpolates a module column list; every value is a bound parameter

_PUT_MANY_SQL = """
    INSERT INTO classification_cache (
        normalization, normalized_description, category, confidence,
        source_tier, context_fingerprint, context_keys, model_versions,
        taxonomy_version, cached_at
    )
    SELECT %s, e.normalized_description, e.category, e.confidence, e.source_tier,
           e.context_fingerprint,
           ARRAY(SELECT jsonb_array_elements_text(e.context_keys)),
           e.model_versions, e.taxonomy_version, COALESCE(e.cached_at, now())
      FROM unnest(
          %s::text[], %s::text[], %s::float8[], %s::text[], %s::text[],
          %s::jsonb[], %s::jsonb[], %s::text[], %s::timestamptz[]
      ) AS e(normalized_description, category, confidence, source_tier, context_fingerprint,
             context_keys, model_versions, taxonomy_version, cached_at)
     ORDER BY e.normalized_description
    ON CONFLICT (normalization, normalized_description) DO UPDATE SET
        category = EXCLUDED.category,
        confidence = EXCLUDED.confidence,
        source_tier = EXCLUDED.source_tier,
        context_fingerprint = EXCLUDED.context_fingerprint,
        context_keys = EXCLUDED.context_keys,
        model_versions = EXCLUDED.model_versions,
        taxonomy_version = EXCLUDED.taxonomy_version,
        cached_at = EXCLUDED.cached_at
"""


def _to_result(row: Mapping) -> CachedResult:
    return CachedResult(
        category=row["category"],
        confidence=row["confidence"],
        source_tier=row["source_tier"],
        context_fingerprint=row["context_fingerprint"],
        context_keys=tuple(row["context_keys"] or ()),
        model_versions=dict(row["model_versions"] or {}),
        taxonomy_version=row["taxonomy_version"],
        cached_at=row["cached_at"],
    )


class PostgresCache:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def lookup(self, normalized_description: str, *, normalization: str) -> CachedResult | None:
        with transaction(self._pool) as conn, conn.cursor(row_factory=dict_row) as cur:
            row = cur.execute(
                f"""
                    UPDATE classification_cache
                    SET hit_count = hit_count + 1, last_hit_at = now()
                    WHERE normalization = %s AND normalized_description = %s
                    RETURNING {_COLUMNS}
                    """,  # noqa: S608 - joins fixed clause strings; every value is a bound parameter
                (normalization, normalized_description),
            ).fetchone()
        return _to_result(row) if row is not None else None

    def put(self, normalized_description: str, result: CachedResult, *, normalization: str) -> None:
        with transaction(self._pool) as conn:
            conn.execute(
                """
                INSERT INTO classification_cache (
                    normalization, normalized_description, category, confidence,
                    source_tier, context_fingerprint, context_keys, model_versions,
                    taxonomy_version, cached_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, COALESCE(%s, now()))
                ON CONFLICT (normalization, normalized_description) DO UPDATE SET
                    category = EXCLUDED.category,
                    confidence = EXCLUDED.confidence,
                    source_tier = EXCLUDED.source_tier,
                    context_fingerprint = EXCLUDED.context_fingerprint,
                    context_keys = EXCLUDED.context_keys,
                    model_versions = EXCLUDED.model_versions,
                    taxonomy_version = EXCLUDED.taxonomy_version,
                    cached_at = EXCLUDED.cached_at
                """,
                (
                    normalization,
                    normalized_description,
                    result.category,
                    result.confidence,
                    result.source_tier,
                    result.context_fingerprint,
                    list(result.context_keys),
                    Jsonb(dict(result.model_versions or {})),
                    result.taxonomy_version,
                    result.cached_at,
                ),
            )

    def lookup_many(
        self, normalized_descriptions: Sequence[str], *, normalization: str
    ) -> dict[str, CachedResult]:
        wanted = sorted(set(normalized_descriptions))
        if not wanted:
            return {}

        def read(conn: Connection[Any]) -> list[dict[str, Any]]:
            with conn.cursor(row_factory=dict_row) as cur:
                return cur.execute(_LOOKUP_MANY_SQL, (normalization, wanted)).fetchall()

        return {
            row["normalized_description"]: _to_result(row)
            for row in in_transaction(self._pool, read)
        }

    def put_many(self, entries: Sequence[tuple[str, CachedResult]], *, normalization: str) -> None:
        latest = dict(entries)
        if not latest:
            return
        results = list(latest.values())
        params = (
            normalization,
            list(latest),
            [r.category for r in results],
            [r.confidence for r in results],
            [r.source_tier for r in results],
            [r.context_fingerprint for r in results],
            [Jsonb(list(r.context_keys)) for r in results],
            [Jsonb(dict(r.model_versions or {})) for r in results],
            [r.taxonomy_version for r in results],
            [r.cached_at for r in results],
        )
        in_transaction(self._pool, lambda conn: conn.execute(_PUT_MANY_SQL, params))

    def invalidate(self, filter: CacheFilter | None = None) -> int:
        if filter is None:
            with transaction(self._pool) as conn:
                cur = conn.execute("DELETE FROM classification_cache")
                return cur.rowcount

        clauses = []
        params: list = []
        if filter.taxonomy_version is not None:
            clauses.append("taxonomy_version = %s")
            params.append(filter.taxonomy_version)
        if filter.source_tier is not None:
            clauses.append("source_tier = %s")
            params.append(filter.source_tier)
        if filter.cached_before is not None:
            clauses.append("cached_at < %s")
            params.append(filter.cached_before)
        if filter.keys is not None:
            clauses.append("normalized_description = ANY(%s)")
            params.append(list(filter.keys))

        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with transaction(self._pool) as conn:
            cur = conn.execute(
                f"DELETE FROM classification_cache{where}",  # noqa: S608 - joins fixed clause strings; every value is a bound parameter
                params,
            )
            return cur.rowcount
