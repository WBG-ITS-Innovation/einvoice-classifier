from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import LiteralString

import psycopg

from einvoice.adapters.postgres.connection import pool
from einvoice.adapters.postgres.migrate import MIGRATIONS_DIR, apply_migrations
from einvoice.adapters.postgres.rollup import backfill_escalated, unset_escalated
from einvoice.tests.scale import load
from einvoice.tests.scale.bench_pipeline import measure

ROLLUP_MIGRATION = "012_metric_rollups.sql"

_BACKFILL_PARTS: dict[str, LiteralString] = {
    "item backfill": """
        INSERT INTO metric_rollup (metric, hour, key, items, last_seen)
        SELECT k.metric, metric_bucket(k.hour), k.key, count(*), max(k.seen)
          FROM invoice_items i CROSS JOIN LATERAL metric_item_keys(i) AS k
         GROUP BY 1, 2, 3
    """,
    "prediction backfill": """
        INSERT INTO metric_rollup (metric, hour, key, items, total)
        SELECT k.metric, metric_bucket(k.hour), k.key, count(*), COALESCE(sum(k.top), 0)
          FROM predictions_log p
          LEFT JOIN invoice_items i ON i.id = p.item_id
         CROSS JOIN LATERAL metric_prediction_keys(p, metric_escalated(i.final_source, p.tier)) AS k
         GROUP BY 1, 2, 3
    """,
}


def _timed_sql(dsn: str, sql: LiteralString, *, before: LiteralString) -> float:
    with psycopg.connect(dsn) as conn:
        conn.execute(before)
        started = time.perf_counter()
        conn.execute(sql)
        elapsed = time.perf_counter() - started
        conn.rollback()
    return elapsed


def _earlier_migrations(into: Path) -> Path:
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        if path.name < ROLLUP_MIGRATION:
            shutil.copy(path, into / path.name)
    return into


def _backfilled(dsn: str, chunk: int) -> str:
    db = pool(dsn, max_size=2)
    try:
        started = time.perf_counter()
        stored = sum(
            part.stored for part in backfill_escalated(db, unset_escalated(db), chunk=chunk)
        )
        elapsed = time.perf_counter() - started
        pending, _ = load.pending_deltas(dsn)
    finally:
        db.close()
    return f"{stored:,} rows in {elapsed:,.1f} s, {pending:,} metric deltas written"


def _rollup_rows(dsn: str) -> list[tuple[str, int]]:
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            "SELECT metric, count(*) FROM metric_rollup GROUP BY 1 ORDER BY 1"
        ).fetchall()
    return [(str(metric), int(count)) for metric, count in rows]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Load a scale database with predictions under the migrations before 012, time 012's "
            "backfill, count the rollup it leaves, then classify a minute of work at "
            "--classify-rate and time the fold of its deltas. Needs EINVOICE_TEST_DSN."
        )
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=int(os.environ.get(load.SCALE_ROWS_ENV_VAR, load.DEFAULT_SCALE_ROWS)),
    )
    parser.add_argument("--chunk", type=int, default=50_000, help="backfill-escalated chunk")
    parser.add_argument("--classify-rate", type=float, default=279.0, help="items/s classify runs")
    args = parser.parse_args(argv)

    dsn = os.environ["EINVOICE_TEST_DSN"]
    name = load.unique_name("einvoice_scale")
    shape = load.ScaleShape(rows=args.rows, predictions=True)
    try:
        database = load.create_database(dsn, name)
        with tempfile.TemporaryDirectory() as earlier, psycopg.connect(database) as conn:
            apply_migrations(conn, directory=_earlier_migrations(Path(earlier)))
        load.load_items(database, shape)
        started = time.perf_counter()
        with psycopg.connect(database) as conn:
            applied = apply_migrations(conn)
        migrated = time.perf_counter() - started
        assert applied == [ROLLUP_MIGRATION], applied
        print(f"migration {ROLLUP_MIGRATION} on {args.rows:,} items: {migrated:,.1f} s")
        print(f"escalated backfill, chunk {args.chunk:,}: {_backfilled(database, args.chunk)}")
        for part, sql in _BACKFILL_PARTS.items():
            seconds = _timed_sql(
                database,
                sql,
                before="ALTER TABLE invoice_items DISABLE TRIGGER USER; "
                "ALTER TABLE predictions_log DISABLE TRIGGER USER; DELETE FROM metric_rollup",
            )
            print(f"  of which {part}: {seconds:,.1f} s")
        print("| metric | rollup rows |\n|---|---:|")
        for metric, count in _rollup_rows(database):
            print(f"| {metric} | {count:,} |")

        load.analyze(database)
        minute = round(args.classify_rate * 60)
        load.land(database, minute, distinct=max(minute // 8, 1))
        results = measure(database, chunk=1000)
        deltas, size = load.pending_deltas(database)
        started = time.perf_counter()
        moved = load.fold(database)
        folded = time.perf_counter() - started
        for job, (items, seconds) in results.items():
            print(f"{job}: {items:,} items in {seconds:,.1f} s")
        print(
            f"a minute of work ({minute:,} items): {deltas:,} deltas ({size / 1e6:,.1f} MB), "
            f"fold moved {moved:,} in {folded:,.2f} s"
        )
        print("| metric | rollup rows after |\n|---|---:|")
        for metric, count in _rollup_rows(database):
            print(f"| {metric} | {count:,} |")
    finally:
        load.drop_database(dsn, name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
