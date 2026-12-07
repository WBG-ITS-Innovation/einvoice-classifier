from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from einvoice import config, jobs, retention
from einvoice.adapters.postgres.cache import PostgresCache
from einvoice.adapters.postgres.commands import PostgresCommandLog
from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.adapters.postgres.locks import PostgresLockService
from einvoice.adapters.postgres.metrics import PostgresMetricsStore
from einvoice.adapters.postgres.reference import PostgresAuditLog
from einvoice.adapters.postgres.retention import PostgresRetention, PostgresRetentionLog
from einvoice.adapters.postgres.rollup import (
    backfill_escalated,
    fold_metric_deltas,
    unset_escalated,
)
from einvoice.cli.common import _connect, _lock_refusal, _refuse
from einvoice.drift import BASELINE_WEEKS, DriftSettings, drift_signals, resolve_drift
from einvoice.drift import label as drift_label
from einvoice.drift import reading as drift_reading
from einvoice.drift import status as drift_status
from einvoice.llm.spend import monthly_cap_from, utc_period
from einvoice.ports import CacheFilter

if TYPE_CHECKING:
    from einvoice.metrics import CacheAdmission
    from einvoice.ports import MetricsStore

BACKLOG_POINTS_SHOWN = 10


def _print_section[R](
    heading: str, fetch: Callable[[], Sequence[R]], empty: str, line: Callable[[R], str]
) -> None:
    print(heading)
    rows = fetch()
    if not rows:
        print(f"  {empty}")
    for row in rows:
        print(line(row))


def _print_cache(admission: CacheAdmission) -> None:
    print("\ncache")
    if admission.lookups == 0:
        print("  no cache lookups recorded")
        return
    print(
        f"  lookups {admission.lookups}, hits {admission.hits}, "
        f"admitted {admission.admitted} ({admission.admission_rate:.1%})"
    )
    print(
        f"  rejected: {admission.rejected_weak} too weak for the band, "
        f"{admission.rejected_context} on context"
    )


def _print_spend(metrics: MetricsStore, at: datetime, spend_cap_usd: float | None) -> None:
    period = utc_period(at)
    spend = metrics.llm_spend(period)
    if spend is None:
        return
    spend = spend.with_cap(spend_cap_usd)
    print("\ntier 3 spend (this UTC month, whatever the window)")
    line = f"  {period}: spent {spend.spent_usd:.2f} USD, reserved {spend.reserved_usd:.2f} USD"
    if spend.cap_usd is None:
        print(f"{line}, cap not set here (EINVOICE_TIER3_LLM_MONTHLY_CAP_USD)")
    else:
        print(f"{line}, cap {spend.cap_usd:.2f} USD, {spend.remaining_usd:.2f} USD left")


def _print_drift(metrics: MetricsStore, at: datetime, settings: DriftSettings) -> None:
    print(
        f"\ndrift (the last 7 days against the {BASELINE_WEEKS} weeks before, whatever the window)"
    )
    for found in drift_signals(metrics, at, settings):
        print(
            f"  {drift_label(found):<20} {drift_status(found):<13} {drift_reading(found, settings)}"
        )


def render_report(
    metrics: MetricsStore,
    *,
    since: datetime | None,
    now: datetime | None = None,
    drift_settings: DriftSettings | None = None,
    spend_cap_usd: float | None = None,
) -> int:
    funnel = metrics.funnel(since)
    _print_section(
        "by final source (share of items that reached one)",
        lambda: funnel,
        "no finished items in the window",
        lambda row: f"  {row.source:<24} {row.items:>8}  {row.share:>6.1%}",
    )
    _print_section(
        "\nby state",
        lambda: metrics.states(since),
        "no items in the window",
        lambda row: f"  {row.state:<24} {row.items:>8}",
    )
    _print_section(
        "\ntier escalation",
        lambda: metrics.tier_escalation(since),
        "no tier predictions recorded",
        lambda row: f"  {row.tier:<24} {row.escalated:>8} of {row.reached:<8} {row.rate:>6.1%}",
    )
    _print_section(
        "\nby threshold band",
        lambda: metrics.band_outcomes(since),
        "no banded items in the window",
        lambda row: f"  {row.band_id:<12} {row.state:<24} {row.items:>8}",
    )
    _print_cache(metrics.cache_admission(since))
    _print_section(
        "\ntier 3 backlog",
        lambda: metrics.backlog_trend(since)[-BACKLOG_POINTS_SHOWN:],
        "no backlog snapshots recorded",
        lambda point: f"  {point.at:%Y-%m-%d %H:%M}  {point.awaiting_tier3:>8}",
    )
    _print_spend(metrics, now or datetime.now(UTC), spend_cap_usd)
    _print_drift(metrics, now or datetime.now(UTC), drift_settings or DriftSettings())
    return 0


def report_command(args: argparse.Namespace) -> int:
    if args.since_hours is not None and args.since_hours < 0:
        raise SystemExit("--since-hours must not be negative")
    since = (
        datetime.now(UTC) - timedelta(hours=args.since_hours)
        if args.since_hours is not None
        else None
    )
    try:
        settings = resolve_drift()
        spend_cap = monthly_cap_from()
    except ValueError as refusal:
        _refuse(refusal)
    with _connect(args.dsn) as p:
        return render_report(
            PostgresMetricsStore(p), since=since, drift_settings=settings, spend_cap_usd=spend_cap
        )


_PURGE_CHUNK_BOUND_ALARM = (
    "An adapter may be reporting deletions it did not make. This is not an "
    "ordinary failure - do not retry until the target's state has been "
    "investigated. Any other targets that finished earlier in this run were "
    "still recorded."
)


def _render_purge_report(report: jobs.PurgeReport) -> None:
    width = max(len(target) for target in retention.TARGETS)
    label = "would delete" if report.dry_run else "deleted"
    print(f"purge {report.run_id}" + (" (dry run)" if report.dry_run else ""))
    attempted = {t.target: t for t in report.targets}
    for target in retention.TARGETS:
        row = attempted.get(target)
        if row is None:
            print(f"  {target:<{width}} not attempted")
            continue
        retained = str(row.retained) if retention.item_state(target) is not None else "-"
        print(
            f"  {target:<{width}} {label} {row.deleted:>8}  retained {retained:>6}  "
            f"chunks {row.chunks:>4}"
        )
    print(f"total {label}: {report.deleted}")


def purge_command(args: argparse.Namespace) -> int:
    try:
        policy = retention.resolve_retention()
    except ValueError as refusal:
        _refuse(refusal)

    errors = retention.validate_retention(policy)
    if errors:
        raise SystemExit("invalid retention policy:\n" + "\n".join(errors))

    with _connect(args.dsn) as p:
        try:
            report = jobs.purge_once(
                PostgresItemStore(p),
                PostgresAuditLog(p),
                PostgresCommandLog(p),
                PostgresRetentionLog(p),
                policy=policy,
                tables=PostgresRetention(p),
                targets=[args.target] if args.target else (),
                chunk=args.chunk,
                dry_run=args.dry_run,
            )
        except jobs.PurgeChunkBoundExceeded as exc:
            raise SystemExit(f"purge integrity alarm: {exc}. {_PURGE_CHUNK_BOUND_ALARM}") from None

    _render_purge_report(report)
    return 0 if report.recorded else 1


def _cache_filter(args: argparse.Namespace) -> CacheFilter:
    narrowing = any(
        [
            args.taxonomy_version is not None,
            args.source_tier is not None,
            args.cached_before is not None,
            args.keys is not None,
        ]
    )
    if not args.all and not narrowing:
        raise SystemExit(
            "cache invalidate needs at least one of --cached-before, --key, "
            "--source-tier, --taxonomy-version, or --all to remove every entry"
        )
    if args.all and narrowing:
        raise SystemExit(
            "cache invalidate --all cannot be combined with --taxonomy-version, "
            "--source-tier, --cached-before, or --key"
        )
    return CacheFilter(
        taxonomy_version=args.taxonomy_version,
        source_tier=args.source_tier,
        cached_before=args.cached_before,
        keys=tuple(args.keys) if args.keys is not None else None,
    )


def cache_invalidate_command(args: argparse.Namespace) -> int:
    filter = _cache_filter(args)

    with _connect(args.dsn, max_size=2) as p:
        try:
            report = jobs.invalidate_cache_once(
                PostgresCache(p),
                PostgresLockService(p),
                PostgresAuditLog(p),
                filter=filter,
                actor=config.get("EINVOICE_ACTOR"),
                reason=args.reason,
                lock_timeout=args.lock_timeout,
            )
        except TimeoutError:
            _lock_refusal(
                jobs.TAXONOMY_LOCK,
                args.lock_timeout,
                "a classify batch is still in flight and holds it as a shared lock",
            )

    print(f"invalidated {report.removed} cache entries ({report.filter_summary})")
    return 0


def metrics_fold_command(args: argparse.Namespace) -> int:
    with _connect(args.dsn) as p:
        moved = fold_metric_deltas(p)
    print(f"folded {moved} metric delta rows into the rollup")
    return 0


def metrics_backfill_escalated_command(args: argparse.Namespace) -> int:
    with _connect(args.dsn) as p:
        unset = unset_escalated(p)
        print(f"{unset.count} prediction rows have no stored escalated")
        stored = chunks = 0
        for chunk in backfill_escalated(p, unset, chunk=args.chunk):
            stored += chunk.stored
            chunks += 1
            print(f"ids {chunk.first_id}-{chunk.last_id}: stored {chunk.stored}, {stored} so far")
        left = unset_escalated(p).count
    print(f"stored escalated on {stored} rows in {chunks} chunks; {left} left unset")
    return 0
