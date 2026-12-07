from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from datetime import datetime
from typing import TYPE_CHECKING

import psycopg
from psycopg.types.json import Jsonb

from einvoice.adapters.postgres.connection import transaction
from einvoice.adapters.postgres.items import POSTGRES_CAPABILITIES
from einvoice.ports import (
    InvalidPolicy,
    InvalidTaxonomy,
    StoreCapabilities,
    UnknownVersion,
    VersionExists,
)
from taxonomy.schema import Category, Taxonomy
from taxonomy.schema import validate_taxonomy as default_validate_taxonomy
from thresholds.schema import Band, ThresholdPolicy
from thresholds.schema import validate_policy as default_validate_policy

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool


def _record_change(conn, kind: str, version: str, action: str, actor: str | None) -> None:
    conn.execute(
        "INSERT INTO reference_changes (kind, version, action, actor) VALUES (%s, %s, %s, %s)",
        (kind, version, action, actor),
    )


def _read_taxonomy(conn, version: str) -> Taxonomy:
    rows = conn.execute(
        """
        SELECT category_id, parent_id, name, description, source_code
        FROM taxonomy_categories WHERE version = %s
        """,
        (version,),
    ).fetchall()
    categories = [
        Category(
            id=category_id,
            name=name,
            description=description,
            parent_id=parent_id,
            source_code=source_code,
        )
        for category_id, parent_id, name, description, source_code in rows
    ]
    return Taxonomy(version=version, categories=categories)


def _read_threshold_policy(conn, version: str) -> ThresholdPolicy:
    currency, unknown_value_band, description = conn.execute(
        "SELECT currency, unknown_value_band, description FROM threshold_policies WHERE version = %s",
        (version,),
    ).fetchone()
    band_rows = conn.execute(
        """
        SELECT band_id, min_value, max_value, tau1, tau2, tau3, notes
        FROM threshold_bands WHERE policy_version = %s
        ORDER BY min_value
        """,
        (version,),
    ).fetchall()
    bands = [
        Band(
            band_id=band_id,
            min_value=min_value,
            max_value=max_value,
            tau1=tau1,
            tau2=tau2,
            tau3=tau3,
            notes=notes,
        )
        for band_id, min_value, max_value, tau1, tau2, tau3, notes in band_rows
    ]
    return ThresholdPolicy(
        version=version,
        currency=currency,
        unknown_value_band=unknown_value_band,
        bands=bands,
        description=description,
    )


class PostgresReferenceStore:
    def __init__(
        self,
        pool: ConnectionPool,
        *,
        validate_policy: Callable[[ThresholdPolicy], list[str]] = default_validate_policy,
        validate_taxonomy: Callable[[Taxonomy], list[str]] = default_validate_taxonomy,
    ) -> None:
        self._pool = pool
        self._validate_policy = validate_policy
        self._validate_taxonomy = validate_taxonomy

    @property
    def capabilities(self) -> StoreCapabilities:
        return POSTGRES_CAPABILITIES

    def load_taxonomy(self, taxonomy: Taxonomy, *, actor: str | None = None) -> None:
        errors = self._validate_taxonomy(taxonomy)
        if errors:
            raise InvalidTaxonomy(taxonomy.version, errors)

        with transaction(self._pool) as conn:
            try:
                conn.execute(
                    "INSERT INTO taxonomy_versions (version, category_count) VALUES (%s, %s)",
                    (taxonomy.version, len(taxonomy.categories)),
                )
            except psycopg.errors.UniqueViolation as e:
                raise VersionExists(
                    f"taxonomy version {taxonomy.version!r} already loaded; "
                    "past predictions reference it, so its contents must not change"
                ) from e
            if taxonomy.categories:
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO taxonomy_categories
                            (version, category_id, parent_id, name, description, source_code)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        [
                            (
                                taxonomy.version,
                                c.id,
                                c.parent_id,
                                c.name,
                                c.description,
                                c.source_code,
                            )
                            for c in taxonomy.categories
                        ],
                    )
            _record_change(conn, "taxonomy", taxonomy.version, "load", actor)

    def load_threshold_policy(self, policy: ThresholdPolicy, *, actor: str | None = None) -> None:
        errors = self._validate_policy(policy)
        if errors:
            raise InvalidPolicy(policy.version, errors)

        with transaction(self._pool) as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO threshold_policies (version, currency, unknown_value_band, description)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (
                        policy.version,
                        policy.currency,
                        policy.unknown_value_band,
                        policy.description,
                    ),
                )
            except psycopg.errors.UniqueViolation as e:
                raise VersionExists(
                    f"policy version {policy.version!r} already loaded; "
                    "past predictions reference it, so its contents must not change"
                ) from e
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO threshold_bands
                        (policy_version, band_id, min_value, max_value, tau1, tau2, tau3, notes)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            policy.version,
                            b.band_id,
                            b.min_value,
                            b.max_value,
                            b.tau1,
                            b.tau2,
                            b.tau3,
                            b.notes,
                        )
                        for b in policy.bands
                    ],
                )
            _record_change(conn, "threshold_policy", policy.version, "load", actor)

    def current_taxonomy(self) -> Taxonomy | None:
        with self._pool.connection() as conn:
            row = conn.execute("SELECT version FROM taxonomy_versions WHERE is_current").fetchone()
            if row is None:
                return None
            return _read_taxonomy(conn, row[0])

    def current_threshold_policy(self) -> ThresholdPolicy | None:
        with self._pool.connection() as conn:
            row = conn.execute("SELECT version FROM threshold_policies WHERE is_current").fetchone()
            if row is None:
                return None
            return _read_threshold_policy(conn, row[0])

    def promote_taxonomy(self, version: str, *, actor: str | None = None) -> None:
        with transaction(self._pool) as conn:
            found = conn.execute(
                "SELECT 1 FROM taxonomy_versions WHERE version = %s", (version,)
            ).fetchone()
            if found is None:
                raise UnknownVersion(f"unknown taxonomy version {version!r}")
            conn.execute(
                "UPDATE taxonomy_versions SET is_current = FALSE WHERE is_current AND version <> %s",
                (version,),
            )
            conn.execute(
                "UPDATE taxonomy_versions SET is_current = TRUE WHERE version = %s",
                (version,),
            )
            _record_change(conn, "taxonomy", version, "promote", actor)

    def promote_threshold_policy(self, version: str, *, actor: str | None = None) -> None:
        with transaction(self._pool) as conn:
            found = conn.execute(
                "SELECT 1 FROM threshold_policies WHERE version = %s", (version,)
            ).fetchone()
            if found is None:
                raise UnknownVersion(f"unknown policy version {version!r}")
            conn.execute(
                "UPDATE threshold_policies SET is_current = FALSE WHERE is_current AND version <> %s",
                (version,),
            )
            conn.execute(
                "UPDATE threshold_policies SET is_current = TRUE WHERE version = %s",
                (version,),
            )
            _record_change(conn, "threshold_policy", version, "promote", actor)

    def changes(self) -> Iterator[Mapping]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT kind, version, action, actor, occurred_at, notes
                FROM reference_changes ORDER BY id
                """
            ).fetchall()
        return iter(
            [
                {
                    "kind": kind,
                    "version": version,
                    "action": action,
                    "actor": actor,
                    "occurred_at": occurred_at,
                    "notes": notes,
                }
                for kind, version, action, actor, occurred_at, notes in rows
            ]
        )


class PostgresAuditLog:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    @property
    def capabilities(self) -> StoreCapabilities:
        return POSTGRES_CAPABILITIES

    def record(self, kind: str, payload: Mapping) -> None:
        with transaction(self._pool) as conn:
            conn.execute(
                "INSERT INTO audit_entries (kind, payload) VALUES (%s, %s)",
                (kind, Jsonb(dict(payload))),
            )

    def entries(self, kind: str | None = None) -> Iterator[Mapping]:
        with self._pool.connection() as conn:
            if kind is None:
                rows = conn.execute(
                    "SELECT kind, payload, occurred_at FROM audit_entries ORDER BY id"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT kind, payload, occurred_at FROM audit_entries WHERE kind = %s ORDER BY id",
                    (kind,),
                ).fetchall()
        return iter(
            [
                {"kind": entry_kind, "recorded_at": occurred_at, **payload}
                for entry_kind, payload, occurred_at in rows
            ]
        )

    def purge(self, before: datetime, *, limit: int | None = None, dry_run: bool = False) -> int:
        if limit is not None and limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        with transaction(self._pool) as conn:
            if dry_run:
                return conn.execute(  # type: ignore[index]
                    """
                    SELECT count(*) FROM (
                        SELECT id FROM audit_entries WHERE occurred_at < %s
                         ORDER BY occurred_at LIMIT %s
                    ) doomed
                    """,
                    (before, limit),
                ).fetchone()[0]
            return conn.execute(
                """
                DELETE FROM audit_entries WHERE id IN (
                    SELECT id FROM audit_entries WHERE occurred_at < %s
                     ORDER BY occurred_at LIMIT %s
                )
                """,
                (before, limit),
            ).rowcount
