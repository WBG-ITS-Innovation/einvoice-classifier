from __future__ import annotations

import argparse
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from einvoice.adapters.postgres.connection import pool
from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.adapters.postgres.output import PostgresOutputSink
from einvoice.tests.scale import load


@dataclass(frozen=True)
class Batch:
    items: int
    seconds: float


@dataclass(frozen=True)
class DrainProfile:
    chunk: int
    mode: str
    batches: tuple[Batch, ...]

    @property
    def items(self) -> int:
        return sum(batch.items for batch in self.batches)

    def rate(self, start: float, end: float) -> float:
        low, high = self.items * start, self.items * end
        items = seconds = 0.0
        seen = 0
        for batch in self.batches:
            if low <= seen < high or (seen < low < seen + batch.items):
                items += batch.items
                seconds += batch.seconds
            seen += batch.items
        return items / seconds if seconds else 0.0


def _exporter(mode: str, chunk: int) -> Callable[[PostgresItemStore, PostgresOutputSink], int]:
    from einvoice import jobs

    if mode == "once":
        return lambda store, sink: jobs.export_once(store, sink, limit=chunk).marked
    drain = jobs.ExportDrain()
    return lambda store, sink: drain.run(store, sink, limit=chunk).marked


def drain(dsn: str, *, chunk: int, mode: str, target: int) -> DrainProfile:
    created = pool(dsn, max_size=2)
    try:
        store, sink = PostgresItemStore(created), PostgresOutputSink(created)
        export = _exporter(mode, chunk)
        batches: list[Batch] = []
        exported = 0
        while exported < target:
            started = time.perf_counter()
            marked = export(store, sink)
            if not marked:
                break
            batches.append(Batch(items=marked, seconds=time.perf_counter() - started))
            exported += marked
    finally:
        created.close()
    return DrainProfile(chunk=chunk, mode=mode, batches=tuple(batches))


def table(profiles: Sequence[DrainProfile]) -> str:
    lines = [
        "| mode | chunk | items | first 10% items/s | middle 10% items/s | last 10% items/s | overall items/s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p in profiles:
        overall = p.items / sum(b.seconds for b in p.batches)
        lines.append(
            f"| {p.mode} | {p.chunk:,} | {p.items:,} | {p.rate(0.0, 0.1):,.0f} | "
            f"{p.rate(0.45, 0.55):,.0f} | {p.rate(0.9, 1.0):,.0f} | {overall:,.0f} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Drain the export queue of a freshly loaded scale database and report items/s over "
            "the first, middle and last tenth of the drain. Needs EINVOICE_TEST_DSN."
        )
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=int(os.environ.get(load.SCALE_ROWS_ENV_VAR, load.DEFAULT_SCALE_ROWS)),
    )
    parser.add_argument("--chunk", type=int, action="append", help="repeatable; default 1000")
    parser.add_argument("--mode", choices=("drain", "once"), default="drain")
    parser.add_argument("--target", type=int, default=1_000_000, help="items to export per drain")
    load.add_trigger_flags(parser)
    args = parser.parse_args(argv)

    dsn = os.environ["EINVOICE_TEST_DSN"]
    template = load.unique_name("einvoice_scale_template")
    profiles = []
    rates: dict[tuple[str, str], list[float]] = {}
    try:
        load.build(dsn, template, load.ScaleShape(rows=args.rows))
        for run, enabled in load.trigger_runs(args):
            label = "on" if enabled else "off"
            for chunk in args.chunk or [1000]:
                name = load.unique_name("einvoice_scale")
                clone = load.create_database(dsn, name, template=template)
                try:
                    load.set_metric_triggers(clone, enabled=enabled)
                    profile = drain(clone, chunk=chunk, mode=args.mode, target=args.target)
                finally:
                    load.drop_database(dsn, name)
                profiles.append(profile)
                overall = profile.items / sum(b.seconds for b in profile.batches)
                if run > 0:
                    rates.setdefault((f"export {chunk:,}", label), []).append(overall)
                print(
                    f"run {run} triggers {label}: " + table([profile]).splitlines()[-1], flush=True
                )
    finally:
        load.drop_database(dsn, template)
    print(table(profiles))
    print(load.summary_table(rates))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
