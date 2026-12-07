from __future__ import annotations

import argparse
import statistics
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from einvoice.adapters.postgres.connection import pool
from einvoice.adapters.postgres.migrate import apply_migrations
from einvoice.adapters.postgres.rollup import fold_metric_deltas
from taxonomy.schema import load_taxonomy

SCALE_ROWS_ENV_VAR = "EINVOICE_SCALE_ROWS"
DEFAULT_SCALE_ROWS = 2_000_000
EXAMPLE_TAXONOMY = Path(__file__).resolve().parents[3] / "profiles/example/taxonomy/v1.yaml"

TIER1_VERSION = "tier1-sgd-2026-11-14"
TIER2_VERSION = "tier2-e5-small-2026-11-20"
TIER3_VERSION = "tier3-llm-2026-11-24"
SPAN_DAYS = 42

METRIC_TRIGGERS = {
    "invoice_items": (
        "invoice_items_metrics_insert",
        "invoice_items_metrics_update",
        "invoice_items_metrics_delete",
    ),
    "predictions_log": (
        "predictions_log_escalated",
        "predictions_log_metrics_insert",
        "predictions_log_metrics_update",
        "predictions_log_metrics_delete",
    ),
}

_ITEMS_SQL = """
INSERT INTO invoice_items (
    invoice_id, line_no, description, normalized_description, is_numeric_only,
    line_value, currency, state, arrived_at,
    final_category, final_confidence, final_source,
    tier1_model_version, tier2_model_version, tier3_model_version, taxonomy_version,
    threshold_policy_version, threshold_band_id, threshold_tau1, threshold_tau2, threshold_tau3,
    reviewed_category, reviewed_by, reviewed_at,
    finalized_at, exported_at,
    intake_rules_version, intake_rule, out_of_scope_reason
)
SELECT
    'INV-' || lpad((g / 4)::text, 9, '0'), g %% 4 + 1,
    s.description, lower(s.description), s.state = 'UNCLASSIFIABLE_NUMERIC',
    s.line_value, 'XTS', s.state::item_state, s.arrived_at,
    CASE WHEN s.state IN ('DONE', 'REVIEWED') THEN s.category END,
    CASE WHEN s.state = 'DONE' THEN 0.50 + (hashint8extended(g, 5) & 63) %% 50 / 100.0 END,
    CASE
        WHEN s.state = 'REVIEWED' THEN 'review'
        WHEN s.state = 'OUT_OF_SCOPE' THEN 'intake_rule'
        WHEN s.state = 'DONE' THEN s.source
    END,
    CASE WHEN s.state IN ('DONE', 'AWAITING_TIER3', 'REVIEWED') THEN %(tier1)s END,
    CASE WHEN s.state = 'DONE' AND s.source IN ('tier2', 'tier3') THEN %(tier2)s END,
    CASE WHEN s.state = 'DONE' AND s.source = 'tier3' THEN %(tier3)s END,
    'v1', 'v1', s.band,
    CASE s.band WHEN 'low' THEN 0.55 WHEN 'standard' THEN 0.70 WHEN 'high' THEN 0.85 ELSE 0.90 END,
    CASE s.band WHEN 'low' THEN 0.45 WHEN 'standard' THEN 0.60 WHEN 'high' THEN 0.75 ELSE 0.82 END,
    CASE s.band WHEN 'low' THEN 0.40 WHEN 'standard' THEN 0.50 WHEN 'high' THEN 0.65 ELSE 0.75 END,
    CASE WHEN s.state = 'REVIEWED' THEN s.category END,
    CASE WHEN s.state = 'REVIEWED' THEN 'analyst-' || (g %% 3 + 1) END,
    CASE WHEN s.state = 'REVIEWED'
         THEN LEAST(s.finalized_at + interval '1 day', %(loaded)s::timestamptz) END,
    s.finalized_at,
    CASE WHEN s.state = 'REVIEWED' THEN s.finalized_at + interval '10 minutes' END,
    CASE WHEN s.state = 'OUT_OF_SCOPE' THEN 'v1' END,
    CASE WHEN s.state = 'OUT_OF_SCOPE' THEN 'petty-cash' END,
    CASE WHEN s.state = 'OUT_OF_SCOPE' THEN 'not_goods_or_services' END
FROM generate_series(%(first)s::bigint, %(last)s::bigint) AS g
CROSS JOIN LATERAL (
    SELECT
        k.state,
        CASE
            WHEN k.state = 'UNCLASSIFIABLE_NUMERIC' THEN lpad((g * 7 %% 1000000)::text, 8, '0')
            WHEN k.state = 'OUT_OF_SCOPE' THEN 'Reembolso de caja chica ' || (g %% 97)
            ELSE 'Producto de prueba ' || (g * 7 %% %(distinct)s)
        END AS description,
        v.line_value,
        CASE
            WHEN v.line_value IS NULL THEN 'standard'
            WHEN v.line_value < 5000 THEN 'low'
            WHEN v.line_value < 100000 THEN 'standard'
            WHEN v.line_value < 1000000 THEN 'high'
            ELSE 'critical'
        END AS band,
        (%(categories)s::text[])[1 + h.category %% cardinality(%(categories)s::text[])]
            AS category,
        CASE
            WHEN h.source < 85 THEN 'cache'
            WHEN h.source < 97 THEN 'tier1'
            WHEN h.source < 99 THEN 'tier2'
            ELSE 'tier3'
        END AS source,
        t.arrived_at,
        t.arrived_at + (1 + g %% 300) * interval '1 second' AS finalized_at
    FROM (
        SELECT
            (hashint8extended(g, 2) & 2147483647) %% 100 AS source,
            (hashint8extended(g, 3) & 2147483647) %% 100 AS value,
            hashint8extended(g, 4) & 2147483647 AS category
    ) h,
    (
        SELECT CASE
            WHEN g * 7919 %% 1000 < 1 THEN 'REVIEWED'
            WHEN g * 7919 %% 1000 < 11 THEN 'OUT_OF_SCOPE'
            WHEN g * 7919 %% 1000 < 131 THEN 'UNCLASSIFIABLE_NUMERIC'
            WHEN g * 7919 %% 1000 < 451 THEN 'AWAITING_TIER3'
            ELSE 'DONE'
        END AS state
    ) k,
    LATERAL (
        SELECT CASE
            WHEN h.value < 5 THEN NULL
            WHEN h.value < 62 THEN (h.category %% 500000) / 100.0
            WHEN h.value < 91 THEN 5000 + (h.category %% 9500000) / 100.0
            WHEN h.value < 99 THEN 100000 + (h.category %% 90000000) / 100.0
            ELSE 1000000 + (h.category %% 400000000) / 100.0
        END::numeric(18, 2) AS line_value
    ) v,
    (
        SELECT %(start)s::timestamptz
             + g::double precision / %(span_rows)s
             * interval '1 day' * %(span_days)s AS arrived_at
    ) t
) s
"""

_PREDICTIONS_SQL = """
INSERT INTO predictions_log (
    item_id, tier, attempt, model_version, taxonomy_version,
    threshold_policy_version, threshold_band_id, predictions, produced_at
)
SELECT
    i.id, 'tier1', 1, i.tier1_model_version, i.taxonomy_version,
    i.threshold_policy_version, i.threshold_band_id,
    jsonb_build_array(
        jsonb_build_object('category', c.top, 'confidence', c.confidence),
        jsonb_build_object('category', c.second, 'confidence', round((1 - c.confidence) * 0.6, 4)),
        jsonb_build_object('category', c.third, 'confidence', round((1 - c.confidence) * 0.3, 4))
    ),
    i.finalized_at - interval '1 second'
FROM invoice_items i
CROSS JOIN LATERAL (
    SELECT
        COALESCE(i.final_category, (%(categories)s::text[])[1 + abs(hashtext(i.invoice_id))
            %% cardinality(%(categories)s::text[])]) AS top,
        (%(categories)s::text[])[1 + abs(hashtext(i.invoice_id || 'b'))
            %% cardinality(%(categories)s::text[])] AS second,
        (%(categories)s::text[])[1 + abs(hashtext(i.invoice_id || 'c'))
            %% cardinality(%(categories)s::text[])] AS third,
        round(CASE WHEN i.state = 'AWAITING_TIER3'
                   THEN 0.20 + (abs(hashtext(i.invoice_id)) %% 30) / 100.0
                   ELSE COALESCE(i.final_confidence, 0.6) END::numeric, 4) AS confidence
) c
WHERE i.final_source = 'tier1' OR i.state = 'AWAITING_TIER3'
"""

_PENDING_SQL = """
INSERT INTO invoice_items (
    invoice_id, line_no, description, normalized_description, is_numeric_only,
    line_value, currency, arrived_at
)
SELECT
    'PEND-' || lpad((g / 4)::text, 9, '0'), g %% 4 + 1,
    'Producto de prueba ' || (g * 7 %% %(distinct)s),
    'producto de prueba ' || (g * 7 %% %(distinct)s),
    false, (g * 37 %% 500000) / 100.0, 'XTS',
    now() - interval '1 hour' + g * interval '1 millisecond'
FROM generate_series(1::bigint, %(count)s::bigint) AS g
"""

_LANDING_SQL = """
INSERT INTO invoice_landing (invoice_id, line_no, description, line_value, currency, loaded_at)
SELECT
    'LAND-' || lpad((g / 4)::text, 9, '0'), g %% 4 + 1,
    'Producto de prueba ' || (g * 7 %% %(distinct)s),
    (g * 37 %% 500000) / 100.0, 'XTS',
    now() - interval '1 hour' + g * interval '1 millisecond'
FROM generate_series(1::bigint, %(count)s::bigint) AS g
"""

_CHUNK_ROWS = 250_000


@dataclass(frozen=True)
class ScaleShape:
    rows: int
    predictions: bool = False

    @property
    def distinct(self) -> int:
        return max(self.rows // 7, 1)


def database_dsn(dsn: str, name: str) -> str:
    return make_conninfo(dsn, dbname=name)


def database_name(dsn: str) -> str:
    return str(conninfo_to_dict(dsn)["dbname"])


@contextmanager
def _admin(dsn: str) -> Iterator[psycopg.Connection[Any]]:
    with psycopg.connect(dsn, autocommit=True) as conn:
        yield conn


def create_database(dsn: str, name: str, *, template: str | None = None) -> str:
    statement = sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name))
    if template is not None:
        statement = sql.SQL("CREATE DATABASE {} TEMPLATE {} STRATEGY FILE_COPY").format(
            sql.Identifier(name), sql.Identifier(template)
        )
    with _admin(dsn) as conn:
        conn.execute(statement)
    return database_dsn(dsn, name)


def drop_database(dsn: str, name: str) -> None:
    with _admin(dsn) as conn:
        conn.execute(
            sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
        )


def unique_name(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _categories() -> list[str]:
    return [category.id for category in load_taxonomy(str(EXAMPLE_TAXONOMY)).categories]


def migrate(dsn: str) -> list[str]:
    with psycopg.connect(dsn) as conn:
        return apply_migrations(conn)


def load_items(dsn: str, shape: ScaleShape) -> None:
    categories = _categories()
    with psycopg.connect(dsn) as conn:
        clock = conn.execute(
            "SELECT now() - make_interval(days => %s) - interval '1 hour', now() - interval '20 minutes'",
            (SPAN_DAYS,),
        ).fetchone()
        assert clock is not None
        start, loaded = clock
        for first in range(0, shape.rows, _CHUNK_ROWS):
            last = min(first + _CHUNK_ROWS, shape.rows) - 1
            conn.execute(
                _ITEMS_SQL,
                {
                    "first": first,
                    "last": last,
                    "start": start,
                    "loaded": loaded,
                    "span_rows": shape.rows,
                    "span_days": SPAN_DAYS,
                    "distinct": shape.distinct,
                    "categories": categories,
                    "tier1": TIER1_VERSION,
                    "tier2": TIER2_VERSION,
                    "tier3": TIER3_VERSION,
                },
            )
            conn.commit()
        if shape.predictions:
            conn.execute(_PREDICTIONS_SQL, {"categories": categories})
            conn.commit()
    analyze(dsn)


def leave_pending(dsn: str, count: int, *, distinct: int) -> None:
    with psycopg.connect(dsn) as conn:
        conn.execute(_PENDING_SQL, {"count": count, "distinct": max(distinct, 1)})
    analyze(dsn)


def land(dsn: str, count: int, *, distinct: int) -> None:
    with psycopg.connect(dsn) as conn:
        conn.execute(_LANDING_SQL, {"count": count, "distinct": max(distinct, 1)})
    analyze(dsn)


def analyze(dsn: str) -> None:
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("VACUUM ANALYZE")


def fold(dsn: str) -> int:
    created = pool(dsn, max_size=1)
    try:
        return fold_metric_deltas(created)
    finally:
        created.close()


def set_metric_triggers(dsn: str, *, enabled: bool) -> None:
    action = sql.SQL("ENABLE" if enabled else "DISABLE")
    with psycopg.connect(dsn) as conn:
        for table in METRIC_TRIGGERS:
            for trigger in METRIC_TRIGGERS[table]:
                conn.execute(
                    sql.SQL("ALTER TABLE {} {} TRIGGER {}").format(
                        sql.Identifier(table), action, sql.Identifier(trigger)
                    )
                )


def pending_deltas(dsn: str) -> tuple[int, int]:
    with psycopg.connect(dsn) as conn:
        row = conn.execute(
            "SELECT count(*), pg_total_relation_size('metric_deltas') FROM metric_deltas"
        ).fetchone()
    assert row is not None
    return int(row[0]), int(row[1])


def add_trigger_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--runs", type=int, default=1, help="clones measured per trigger setting")
    parser.add_argument(
        "--warmup", type=int, default=0, help="runs taken first and left out of the summary"
    )
    parser.add_argument(
        "--triggers",
        choices=("on", "off", "both"),
        default="on",
        help="metric triggers enabled, disabled, or both, alternating off then on each run",
    )


def trigger_runs(args: argparse.Namespace) -> Iterator[tuple[int, bool]]:
    settings = {"on": (True,), "off": (False,), "both": (False, True)}[args.triggers]
    for run in range(1 - args.warmup, args.runs + 1):
        for enabled in settings:
            yield run, enabled


def summary_table(rates: dict[tuple[str, str], list[float]]) -> str:
    lines = [
        "| job | triggers | runs | median items/s | min | max |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (job, label), values in rates.items():
        lines.append(
            f"| {job} | {label} | {len(values)} | {statistics.median(values):,.0f} | "
            f"{min(values):,.0f} | {max(values):,.0f} |"
        )
    return "\n".join(lines)


def build(dsn: str, name: str, shape: ScaleShape) -> str:
    created = create_database(dsn, name)
    migrate(created)
    load_items(created, shape)
    fold(created)
    return created
