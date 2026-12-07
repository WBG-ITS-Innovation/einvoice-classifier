from __future__ import annotations

import argparse

from einvoice import jobs, retention
from einvoice.cli.parser.shared import _aware_datetime, _positive_int, add_dsn, add_lock_timeout
from thresholds.routing import REVIEW_TIER, TIER1, TIER2, TIER3


def register_report(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    report_parser = sub.add_parser(
        "report",
        help="print what the pipeline did over a window: the funnel, states, "
        "tier escalation, band outcomes, cache admission and the tier-3 backlog",
    )
    add_dsn(report_parser)
    report_parser.add_argument(
        "--since-hours",
        type=int,
        default=None,
        help="only count events in the last N hours; omit for all of history",
    )


def _add_purge(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    purge_parser = sub.add_parser(
        "purge",
        help="delete rows past their retention window, across the configured targets",
    )
    add_dsn(purge_parser)
    purge_parser.add_argument(
        "--target",
        choices=retention.TARGETS,
        default=None,
        help="restrict the run to one target; omit for every target. Limited "
        "to the vocabulary in retention.TARGETS so no caller text reaches SQL",
    )
    purge_parser.add_argument(
        "--chunk",
        type=_positive_int,
        default=jobs.DEFAULT_PURGE_CHUNK,
        help="rows deleted per transaction; a chunk is a lock hold on invoice_items",
    )
    purge_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="report what would be deleted, without deleting or writing a purge_runs record",
    )


def _add_cache(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    cache_parser = sub.add_parser("cache", help="manage the classification cache")
    cache_sub = cache_parser.add_subparsers(dest="subcommand", required=True)

    cache_invalidate = cache_sub.add_parser(
        "invalidate", help="remove cache entries an operator has scoped"
    )
    add_dsn(cache_invalidate)
    cache_invalidate.add_argument(
        "--reason",
        required=True,
        help="why the entries are being removed; "
        "recorded on the audit entry, which is the value worth having",
    )
    cache_invalidate.add_argument(
        "--all",
        action="store_true",
        help="remove every entry; refused together with any narrowing flag",
    )
    cache_invalidate.add_argument("--taxonomy-version", default=None)
    cache_invalidate.add_argument(
        "--source-tier", default=None, choices=[TIER1, TIER2, TIER3, REVIEW_TIER]
    )
    cache_invalidate.add_argument(
        "--cached-before", default=None, type=_aware_datetime, metavar="ISO8601"
    )
    cache_invalidate.add_argument(
        "--key",
        dest="keys",
        action="append",
        default=None,
        metavar="NORMALIZED",
        help="a normalized description to remove; repeatable. Taken verbatim - "
        "re-normalizing an already-normalized key is not guaranteed idempotent",
    )
    add_lock_timeout(cache_invalidate, what="a classify batch to drain")


def _add_metrics(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    metrics_parser = sub.add_parser("metrics", help="maintain the dashboard's metric rollup")
    metrics_sub = metrics_parser.add_subparsers(dest="subcommand", required=True)
    metrics_fold = metrics_sub.add_parser(
        "fold",
        help="fold the metric deltas written since the last fold into the rollup, once; "
        "the worker does this every minute, so run it after classify, tier3 run or output "
        "by hand without one, or while an image older than migration 012 runs",
    )
    add_dsn(metrics_fold)
    backfill = metrics_sub.add_parser(
        "backfill-escalated",
        help="store predictions_log.escalated on the rows that predate migration 012, in "
        "short transactions by id range, alongside a running worker; until it finishes, "
        "purge keeps the items those rows belong to. Safe to rerun",
    )
    add_dsn(backfill)
    backfill.add_argument(
        "--chunk",
        type=_positive_int,
        default=50_000,
        help="prediction ids per transaction",
    )


def register_maintenance(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    _add_purge(sub)
    _add_cache(sub)
    _add_metrics(sub)
