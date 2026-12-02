from __future__ import annotations

import argparse
import importlib.util
import os
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dashboard.reads import WINDOWS, read_window
from einvoice.adapters.postgres.connection import pool
from einvoice.adapters.postgres.metrics import PostgresMetricsStore
from einvoice.drift import DriftSettings, read_drift
from einvoice.tests.scale import load


class _Timed:
    def __init__(self, metrics: Any) -> None:
        self._metrics = metrics
        self.seconds: dict[str, float] = defaultdict(float)

    def __getattr__(self, name: str) -> Any:
        method = getattr(self._metrics, name)
        if not callable(method):
            return method

        def timed(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                return method(*args, **kwargs)
            finally:
                self.seconds[name] += time.perf_counter() - started

        return timed


def _store_class(path: str | None) -> Callable[..., Any]:
    if path is None:
        return PostgresMetricsStore
    spec = importlib.util.spec_from_file_location("bench_dashboard_metrics", Path(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PostgresMetricsStore  # type: ignore[no-any-return]


def measure(dsn: str, store_class: Callable[..., Any], runs: int) -> dict[str, list[float]]:
    created = pool(dsn, max_size=2)
    totals: dict[str, list[float]] = defaultdict(list)
    try:
        for _ in range(runs):
            now = datetime.now(UTC)
            for window in WINDOWS:
                timed = _Timed(store_class(created))
                read_window(timed, window, now)
                totals[f"_read({window})"].append(sum(timed.seconds.values()))
                for name, seconds in timed.seconds.items():
                    totals[f"  {window}: {name}"].append(seconds)
            timed = _Timed(store_class(created))
            read_drift(timed, now, DriftSettings())
            totals["read_drift"].append(sum(timed.seconds.values()))
            for name, seconds in timed.seconds.items():
                totals[f"  drift: {name}"].append(seconds)
    finally:
        created.close()
    return totals


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Time every MetricsStore read the dashboard makes, per window and for the drift "
            "signals, against a freshly loaded scale database. Needs EINVOICE_TEST_DSN. "
            "--metrics-module times another PostgresMetricsStore, such as an earlier "
            "commit's einvoice/adapters/postgres/metrics.py written out with git show."
        )
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=int(os.environ.get(load.SCALE_ROWS_ENV_VAR, load.DEFAULT_SCALE_ROWS)),
    )
    parser.add_argument("--runs", type=int, default=3, help="timed passes; the median is shown")
    parser.add_argument("--metrics-module", help="a file defining PostgresMetricsStore")
    parser.add_argument("--keep", action="store_true", help="leave the database for another run")
    parser.add_argument("--database", help="time a database an earlier --keep left, unchanged")
    args = parser.parse_args(argv)

    dsn = os.environ["EINVOICE_TEST_DSN"]
    name = args.database or load.unique_name("einvoice_scale_dashboard")
    keep = args.keep or args.database is not None
    try:
        if args.database is None:
            built = load.build(dsn, name, load.ScaleShape(rows=args.rows, predictions=True))
        else:
            built = load.database_dsn(dsn, name)
        measure(built, _store_class(args.metrics_module), 1)
        totals = measure(built, _store_class(args.metrics_module), args.runs)
    finally:
        if not keep:
            load.drop_database(dsn, name)
    print(f"| read ({args.rows:,} rows, median of {args.runs}) | seconds |")
    print("|---|---:|")
    for label, values in totals.items():
        print(f"| {label} | {statistics.median(values):.3f} |")
    if keep:
        print(f"kept {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
