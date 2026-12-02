from __future__ import annotations

import argparse

from einvoice.cli.common import _env_default
from einvoice.cli.parser.shared import (
    _positive_float,
    _positive_int,
    _time_of_day,
    add_cascade_flags,
    add_dsn,
    add_lock_timeout,
)


def _add_migrate(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    migrate_parser = sub.add_parser(
        "migrate",
        help="apply the Postgres schema",
    )
    add_dsn(migrate_parser)
    add_lock_timeout(migrate_parser, what="a competing migration to finish")


def _add_ingest(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    ingest_parser = sub.add_parser(
        "ingest",
        help="move unconsumed invoice_landing rows into the item store, exactly once",
    )
    add_dsn(ingest_parser)
    ingest_parser.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="maximum landing rows claimed in one pass",
    )
    ingest_parser.add_argument(
        "--normalization",
        default=_env_default("EINVOICE_NORMALIZATION"),
        help="cache-key normalization written to normalized_description; must "
        "match what the classify job keys its cache with",
    )


def _add_classify(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    classify_parser = sub.add_parser(
        "classify",
        help="claim pending items from the item store and run them through the cascade",
    )
    add_dsn(classify_parser)
    classify_parser.add_argument("--taxonomy", default=_env_default("EINVOICE_TAXONOMY"))
    classify_parser.add_argument("--policy", default=_env_default("EINVOICE_POLICY"))
    classify_parser.add_argument(
        "--limit", type=int, default=1000, help="maximum items claimed in one pass"
    )
    classify_parser.add_argument(
        "--normalization",
        default=_env_default("EINVOICE_NORMALIZATION"),
        help="cache-key normalization; a change starts the cache cold for the new one",
    )
    add_cascade_flags(classify_parser)
    add_lock_timeout(classify_parser, what="a taxonomy promotion to finish")


def _add_janitor(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    janitor_parser = sub.add_parser(
        "janitor",
        help="requeue claims a worker abandoned without finishing, and audit the run",
    )
    add_dsn(janitor_parser)
    janitor_parser.add_argument(
        "--tier12-after-seconds",
        type=float,
        default=300.0,
        help="a tier-1/2 claim older than this is stalled",
    )
    janitor_parser.add_argument(
        "--tier3-after-seconds",
        type=float,
        default=1800.0,
        help="a tier-3 claim older than this is stalled; higher than tier-1/2 "
        "because a tier-3 chunk takes far longer than a tier-1 or tier-2 one",
    )
    janitor_parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="a stalled item is failed rather than requeued once this many retries are spent",
    )


def _add_worker(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    worker_parser = sub.add_parser(
        "worker",
        help="run every job in one process, in priority order, woken when rows land",
    )
    add_dsn(worker_parser)
    worker_parser.add_argument("--taxonomy", default=_env_default("EINVOICE_TAXONOMY"))
    worker_parser.add_argument("--policy", default=_env_default("EINVOICE_POLICY"))
    worker_parser.add_argument(
        "--limit",
        type=_positive_int,
        default="1000",
        help="items one ingest, classify or harvest chunk takes",
    )
    worker_parser.add_argument(
        "--normalization",
        default=_env_default("EINVOICE_NORMALIZATION"),
        help="cache-key normalization; a change starts the cache cold for the new one",
    )
    add_cascade_flags(worker_parser)
    add_lock_timeout(worker_parser, what="a taxonomy promotion to finish")
    worker_parser.add_argument(
        "--poll-seconds",
        type=_positive_float,
        default=_env_default("EINVOICE_WORKER_POLL_SECONDS"),
        help="idle sleep before looking for work without a wake",
    )
    worker_parser.add_argument(
        "--tier3-chunk",
        type=_positive_int,
        default=_env_default("EINVOICE_WORKER_TIER3_CHUNK"),
        help="items one tier-3 chunk claims before the higher-priority queues get another look",
    )
    worker_parser.add_argument(
        "--output-chunk",
        type=_positive_int,
        default=_env_default("EINVOICE_WORKER_OUTPUT_CHUNK"),
        help="items one output chunk exports before the other queues get another look",
    )
    worker_parser.add_argument(
        "--janitor-every",
        type=_positive_float,
        default=_env_default("EINVOICE_WORKER_JANITOR_EVERY"),
        help="seconds between janitor passes",
    )
    worker_parser.add_argument(
        "--metrics-fold-every",
        type=_positive_float,
        default=_env_default("EINVOICE_WORKER_METRICS_FOLD_EVERY"),
        help="seconds between folds of the dashboard's metric deltas into its rollup",
    )
    worker_parser.add_argument(
        "--snapshot-every",
        type=_positive_float,
        default=_env_default("EINVOICE_WORKER_SNAPSHOT_EVERY"),
        help="seconds between snapshots of the tier-3 backlog for the dashboard's trend",
    )
    worker_parser.add_argument(
        "--purge-at",
        type=_time_of_day,
        default=_env_default("EINVOICE_WORKER_PURGE_AT"),
        help="local time of day (HH:MM) for the daily purge",
    )
    worker_parser.add_argument(
        "--heartbeat",
        default="/tmp/einvoice-worker-heartbeat",  # noqa: S108 - the container's own healthcheck file
        help="file touched once per loop iteration, which the container healthcheck reads",
    )
    worker_parser.add_argument(
        "--tier12-after-seconds",
        type=float,
        default=300.0,
        help="a tier-1/2 claim older than this is stalled",
    )
    worker_parser.add_argument(
        "--tier3-after-seconds",
        type=float,
        default=1800.0,
        help="a tier-3 claim older than this is stalled",
    )
    worker_parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="a stalled item is failed once this many retries are spent",
    )
    worker_parser.add_argument(
        "--once",
        action="store_true",
        help="run until every queue is empty and no chore is due, then exit",
    )


def _add_output(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    output_parser = sub.add_parser(
        "output",
        help="hand finished items to a downstream sink and mark them delivered",
    )
    add_dsn(output_parser)
    output_parser.add_argument(
        "--sink",
        default=None,
        metavar="TARGET",
        help="'postgres' - the only sink this job writes to. `FileOutputSink` "
        "and `MultiSink` are built and conformance-tested but not offered "
        "here: the job writes in batches, and a sink that rewrites its whole "
        "contents on every call would keep only the last one.",
    )
    output_parser.add_argument(
        "--limit", type=int, default=1000, help="maximum items delivered in one pass"
    )


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    _add_migrate(sub)
    _add_ingest(sub)
    _add_classify(sub)
    _add_janitor(sub)
    _add_worker(sub)
    _add_output(sub)
