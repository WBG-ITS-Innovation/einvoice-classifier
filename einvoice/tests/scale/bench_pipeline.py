from __future__ import annotations

import argparse
import os
import time
from collections.abc import Callable, Sequence

from einvoice.adapters.postgres.cache import PostgresCache
from einvoice.adapters.postgres.connection import pool
from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.cascade import build_item_classifier
from einvoice.classifiers import StubClassifier
from einvoice.jobs import classify_once, ingest_once
from einvoice.tests.scale import load
from einvoice.tiers import default_tiers
from taxonomy.schema import load_taxonomy
from thresholds.schema import load_policy

EXAMPLE_POLICY = load.EXAMPLE_TAXONOMY.parents[1] / "thresholds/v1.yaml"


def _timed(step: Callable[[], int]) -> tuple[int, float]:
    done = 0
    started = time.perf_counter()
    while moved := step():
        done += moved
    return done, time.perf_counter() - started


def measure(
    dsn: str, *, chunk: int, jobs: Sequence[str] = ("ingest", "classify")
) -> dict[str, tuple[int, float]]:
    taxonomy = load_taxonomy(str(load.EXAMPLE_TAXONOMY))
    categories = [category.id for category in taxonomy.categories]
    created = pool(dsn, max_size=2)
    try:
        store = PostgresItemStore(created)
        cache = PostgresCache(created)
        tier1 = StubClassifier(
            name="stub-tier1",
            version="stub-tier1-1",
            taxonomy_version=taxonomy.version,
            categories=categories,
            confidence_range=(0.0, 1.0),
        )
        classifier = build_item_classifier(
            cache=cache,
            taxonomy_version=taxonomy.version,
            policy=load_policy(EXAMPLE_POLICY),
            tiers=default_tiers(tier1),
        )
        steps: dict[str, Callable[[], int]] = {
            "ingest": lambda: ingest_once(created, store, batch_size=chunk).claimed,
            "classify": lambda: classify_once(store, cache, classifier, limit=chunk).processed,
        }
        return {job: _timed(steps[job]) for job in jobs}
    finally:
        created.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Land items on a freshly loaded scale database, then time ingest and classify (stub "
            "tier 1, no model) draining them. Needs EINVOICE_TEST_DSN."
        )
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=int(os.environ.get(load.SCALE_ROWS_ENV_VAR, load.DEFAULT_SCALE_ROWS)),
    )
    parser.add_argument("--landing", type=int, default=200_000, help="rows landed, then drained")
    parser.add_argument("--chunk", type=int, default=1000, help="the worker's --limit")
    parser.add_argument(
        "--jobs",
        nargs="+",
        choices=("ingest", "classify"),
        default=["ingest", "classify"],
        help="classify drains what ingest inserted, so it needs ingest",
    )
    load.add_trigger_flags(parser)
    args = parser.parse_args(argv)

    dsn = os.environ["EINVOICE_TEST_DSN"]
    template = load.unique_name("einvoice_scale_template")
    rates: dict[tuple[str, str], list[float]] = {}
    print("| run | triggers | job | items | seconds | items/s | deltas | deltas MB | fold s |")
    print("|---:|---|---|---:|---:|---:|---:|---:|---:|")
    try:
        database = load.build(dsn, template, load.ScaleShape(rows=args.rows))
        load.land(database, args.landing, distinct=args.landing // 8)
        for run, enabled in load.trigger_runs(args):
            name = load.unique_name("einvoice_scale")
            clone = load.create_database(dsn, name, template=template)
            try:
                load.set_metric_triggers(clone, enabled=enabled)
                results = measure(clone, chunk=args.chunk, jobs=args.jobs)
                deltas, size = load.pending_deltas(clone)
                started = time.perf_counter()
                load.fold(clone)
                folded = time.perf_counter() - started
            finally:
                load.drop_database(dsn, name)
            label = "on" if enabled else "off"
            for job, (items, seconds) in results.items():
                if run > 0:
                    rates.setdefault((job, label), []).append(items / seconds)
                print(
                    f"| {run} | {label} | {job} | {items:,} | {seconds:,.1f} | "
                    f"{items / seconds:,.0f} | {deltas:,} | {size / 1e6:,.1f} | {folded:,.2f} |",
                    flush=True,
                )
    finally:
        load.drop_database(dsn, template)
    print(load.summary_table(rates))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
