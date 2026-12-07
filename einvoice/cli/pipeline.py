from __future__ import annotations

import argparse
import signal
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from einvoice import config, jobs, retention
from einvoice.adapters.postgres.cache import PostgresCache
from einvoice.adapters.postgres.commands import PostgresCommandLog
from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.adapters.postgres.landing import InvoiceLandingDataSource
from einvoice.adapters.postgres.locks import PostgresLockService
from einvoice.adapters.postgres.metrics import PostgresMetricsStore
from einvoice.adapters.postgres.migrate import apply_migrations
from einvoice.adapters.postgres.notify import PostgresWaker
from einvoice.adapters.postgres.output import PostgresOutputSink
from einvoice.adapters.postgres.reference import PostgresAuditLog, PostgresReferenceStore
from einvoice.adapters.postgres.retention import PostgresRetention, PostgresRetentionLog
from einvoice.adapters.postgres.rollup import fold_metric_deltas
from einvoice.bootstrap import ensure_reference_data
from einvoice.cascade import CacheMode, build_item_classifier
from einvoice.cli.audit import _recorded_arguments, _resolved_trigger
from einvoice.cli.common import (
    _build_tiers,
    _connect,
    _intake_rules,
    _llm_plan,
    _llm_pool_size,
    _llm_tier,
    _lock_refusal,
    _normalization,
    _print_intake,
    _print_tiers,
    _refuse,
    _refuse_the_llm_tier,
    _spend_store,
    _tier2_selection,
    _tier3_selection,
)
from einvoice.cli.ops import _PURGE_CHUNK_BOUND_ALARM, _render_purge_report
from einvoice.command_audit import audited_call
from einvoice.jobs import classify_once, export_once, ingest_once, run_janitor, tier3_once
from einvoice.tiers import TierSpec, default_tiers
from einvoice.types import ItemState
from einvoice.worker import Chore, DueRule, Job, Worker, daily_at, every
from taxonomy.schema import load_taxonomy
from thresholds.schema import load_policy, validate_policy

if TYPE_CHECKING:
    from types import FrameType

    from psycopg_pool import ConnectionPool

    from einvoice.bootstrap import ReferenceBootstrap
    from einvoice.cascade import ItemClassifier
    from thresholds.schema import ThresholdPolicy


def _claim_refresh_seconds(tier3_after_seconds: float) -> float:
    return min(jobs.CLAIM_REFRESH_SECONDS, tier3_after_seconds / 4)


def _apply_migrations_locked(p: ConnectionPool, lock_timeout: float) -> list[str]:
    try:
        with (
            PostgresLockService(p).acquire_exclusive(jobs.SCHEMA_LOCK, timeout=lock_timeout),
            p.connection() as conn,
        ):
            return apply_migrations(conn)
    except TimeoutError:
        _lock_refusal(jobs.SCHEMA_LOCK, lock_timeout, "another migration holds it")


def migrate(args: argparse.Namespace) -> int:
    with _connect(args.dsn, max_size=2) as p:
        applied = _apply_migrations_locked(p, args.lock_timeout)

    if applied:
        for filename in applied:
            print(filename)
    else:
        print("schema already current")
    return 0


def ingest(args: argparse.Namespace) -> int:
    normalization = _normalization(args.normalization)
    with _connect(args.dsn) as p:
        store = PostgresItemStore(p, normalization=normalization)
        report = ingest_once(p, store, batch_size=args.batch_size)

    print(f"claimed {report.claimed}, inserted {report.inserted}, duplicates {report.duplicates}")
    return 0


def classify(args: argparse.Namespace) -> int:
    _tier2_selection(args)
    _tier3_selection(args)
    if args.tier3_llm:
        _refuse_the_llm_tier("classify", "pass --no-tier3 and let the worker drain tier 3")
    taxonomy = load_taxonomy(args.taxonomy)

    policy = load_policy(args.policy)
    errors = validate_policy(policy)
    if errors:
        raise SystemExit("invalid threshold policy:\n" + "\n".join(errors))

    normalization = _normalization(args.normalization)
    tier1, tier2, tier3 = _build_tiers(args, taxonomy, normalization)
    intake_rules = _intake_rules(args, taxonomy)

    with _connect(args.dsn, max_size=2) as p:
        store = PostgresItemStore(p, normalization=normalization)
        cache = PostgresCache(p)
        audit = PostgresAuditLog(p)
        metrics = PostgresMetricsStore(p)

        classifier = build_item_classifier(
            cache=cache,
            taxonomy_version=taxonomy.version,
            policy=policy,
            normalization=normalization,
            cache_mode=CacheMode(args.cache_mode),
            strict_unknown_value=args.strict_unknown_value,
            tiers=default_tiers(tier1, tier2, tier3),
            intake_rules=intake_rules,
        )

        try:
            with PostgresLockService(p).acquire_shared(
                jobs.TAXONOMY_LOCK, timeout=args.lock_timeout
            ):
                report = classify_once(
                    store,
                    cache,
                    classifier,
                    limit=args.limit,
                    audit=audit,
                    metrics=metrics,
                    remaining_state=ItemState.AWAITING_TIER3,
                )
        except TimeoutError:
            _lock_refusal(jobs.TAXONOMY_LOCK, args.lock_timeout, "a taxonomy promotion holds it")

    _print_tiers(tier1, tier2, tier3)
    _print_intake(intake_rules)
    print(f"processed {report.processed}")
    for state, count in sorted(report.by_state.items()):
        print(f"  {state:<24} {count}")
    if report.remaining is not None:
        print(f"awaiting tier 3: {report.remaining}")
    return 0


def janitor(args: argparse.Namespace) -> int:
    with _connect(args.dsn) as p:
        store = PostgresItemStore(p)
        audit = PostgresAuditLog(p)
        report = run_janitor(
            store,
            audit,
            tier12_after=timedelta(seconds=args.tier12_after_seconds),
            tier3_after=timedelta(seconds=args.tier3_after_seconds),
            max_retries=args.max_retries,
        )

    print(f"requeued {report.requeued}, failed {report.failed}")
    return 0


def _stop_on_signal(stop: threading.Event) -> dict[signal.Signals, Any]:
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}

    def handler(signum: int, frame: FrameType | None) -> None:
        print(
            f"stopping after the chunk in flight ({signal.Signals(signum).name})", file=sys.stderr
        )
        stop.set()

    for sig in previous:
        signal.signal(sig, handler)
    return previous


def _restore_signals(previous: dict[signal.Signals, Any]) -> None:
    for sig, handler in previous.items():
        signal.signal(sig, handler)


class _OnceWaker:
    def __init__(self, stop: threading.Event) -> None:
        self._stop = stop

    def wait(self, timeout: float) -> bool:
        self._stop.set()
        return False

    def close(self) -> None:
        pass


def _guarded_purge(
    run_purge: Callable[[], jobs.PurgeReport], render: Callable[[jobs.PurgeReport], None]
) -> tuple[Callable[[], jobs.PurgeReport], list[str]]:
    tripped: list[str] = []

    def pass_() -> jobs.PurgeReport:
        if tripped:
            raise RuntimeError(tripped[0])
        try:
            report = run_purge()
        except jobs.PurgeChunkBoundExceeded as exc:
            message = f"purge integrity alarm: {exc}. {_PURGE_CHUNK_BOUND_ALARM}"
            print(message, file=sys.stderr)
            tripped.append(message)
            raise
        render(report)
        if not report.recorded:
            message = (
                "purge integrity alarm: purge finished but its purge_runs "
                "record was not written. The rows it deleted were the only "
                "evidence of what happened, and a retry cannot recover it."
            )
            print(message, file=sys.stderr)
            tripped.append(message)
            raise RuntimeError(message)
        return report

    return pass_, tripped


def _due_unless_tripped(due: DueRule, tripped: list[str]) -> DueRule:
    def wrapped(last: datetime | None, now: datetime) -> bool:
        return False if tripped else due(last, now)

    return wrapped


def _validated_worker_policies(path: str) -> tuple[ThresholdPolicy, retention.RetentionPolicy]:
    policy = load_policy(path)
    errors = validate_policy(policy)
    if errors:
        raise SystemExit("invalid threshold policy:\n" + "\n".join(errors))

    try:
        retention_policy = retention.resolve_retention()
    except ValueError as refusal:
        _refuse(refusal)
    errors = retention.validate_retention(retention_policy)
    if errors:
        raise SystemExit("invalid retention policy:\n" + "\n".join(errors))
    return policy, retention_policy


def _print_bootstrap(boot: ReferenceBootstrap) -> None:
    if boot.taxonomy_version:
        print(f"promoted taxonomy {boot.taxonomy_version} (nothing was current)")
    if boot.policy_version:
        print(f"promoted threshold policy {boot.policy_version} (nothing was current)")


@dataclass(frozen=True)
class _WorkerParts:
    args: argparse.Namespace
    pool: ConnectionPool
    reference: PostgresReferenceStore
    store: PostgresItemStore
    cache: PostgresCache
    audit: PostgresAuditLog
    metrics: PostgresMetricsStore
    locks: PostgresLockService
    log: PostgresCommandLog
    heartbeat: Callable[[], None]


def _worker_audited(
    parts: _WorkerParts, *, actor: str | None, image_tag: str | None, dsn: str | None
) -> Callable[[str, Callable[[], object]], object]:
    def audited(name: str, fn: Callable[[], object]) -> object:
        return audited_call(
            parts.log,
            name,
            arguments=_recorded_arguments(parts.args),
            actor=actor,
            trigger="worker",
            image_tag=image_tag,
            dsn=dsn,
            fn=fn,
        )

    return audited


def _tier12_jobs(
    parts: _WorkerParts, classifier12: ItemClassifier, landing: InvoiceLandingDataSource
) -> list[Job[Any]]:
    args, store = parts.args, parts.store

    def classify_chunk() -> jobs.ClassifyReport:
        with parts.locks.acquire_shared(jobs.TAXONOMY_LOCK, timeout=args.lock_timeout):
            return classify_once(
                store,
                parts.cache,
                classifier12,
                limit=args.limit,
                audit=parts.audit,
                metrics=parts.metrics,
                remaining_state=ItemState.AWAITING_TIER3,
            )

    drain = jobs.ExportDrain()

    def output_chunk() -> jobs.ExportReport:
        return drain.run(
            store, _build_sink(None, parts.pool), limit=args.output_chunk, audit=parts.audit
        )

    return [
        Job(
            "ingest",
            landing.has_unconsumed,
            lambda: ingest_once(parts.pool, store, batch_size=args.limit),
            lambda report: report.claimed > 0,
        ),
        Job(
            "classify",
            store.has_pending,
            classify_chunk,
            lambda report: report.processed > 0,
        ),
        Job("output", store.has_unexported, output_chunk, lambda report: report.marked > 0),
    ]


def _tier3_job(parts: _WorkerParts, classifier3: ItemClassifier) -> Job[Any]:
    args = parts.args

    def tier3_chunk() -> jobs.Tier3RunReport:
        with parts.locks.acquire_shared(jobs.TAXONOMY_LOCK, timeout=args.lock_timeout):
            return tier3_once(
                parts.store,
                parts.cache,
                classifier3,
                limit=args.tier3_chunk,
                batch_size=args.tier3_chunk,
                audit=parts.audit,
                metrics=parts.metrics,
                heartbeat=parts.heartbeat,
                claim_refresh_seconds=_claim_refresh_seconds(args.tier3_after_seconds),
            )

    return Job(
        "tier3 run",
        parts.store.has_awaiting_tier3,
        tier3_chunk,
        lambda report: report.progressed,
    )


def _harvest_job(parts: _WorkerParts) -> Job[Any]:
    def harvest_chunk() -> jobs.HarvestReport:
        current = parts.reference.current_taxonomy()
        if current is None:
            raise SystemExit("no taxonomy is active; promote one before harvesting")
        return jobs.harvest_reviews_once(
            parts.store, current, limit=parts.args.limit, audit=parts.audit
        )

    return Job(
        "review harvest",
        parts.store.has_pending_reviews,
        harvest_chunk,
        lambda report: report.recorded > 0,
    )


def _worker_chores(parts: _WorkerParts, retention_policy: retention.RetentionPolicy) -> list[Chore]:
    args, store = parts.args, parts.store

    def janitor_pass() -> jobs.JanitorReport:
        return run_janitor(
            store,
            parts.audit,
            tier12_after=timedelta(seconds=args.tier12_after_seconds),
            tier3_after=timedelta(seconds=args.tier3_after_seconds),
            max_retries=args.max_retries,
        )

    def backlog_snapshot() -> None:
        jobs.snapshot_backlog(parts.metrics, parts.audit)

    purge_pass, purge_alarm = _guarded_purge(
        lambda: jobs.purge_once(
            store,
            parts.audit,
            parts.log,
            PostgresRetentionLog(parts.pool),
            policy=retention_policy,
            tables=PostgresRetention(parts.pool),
        ),
        _render_purge_report,
    )

    def metrics_fold() -> None:
        fold_metric_deltas(parts.pool)

    purge_slot = datetime.strptime(args.purge_at, "%H:%M").time()  # noqa: DTZ007 - only the wall-clock time is kept
    return [
        Chore("janitor", janitor_pass, every(args.janitor_every), lock="worker-janitor"),
        Chore(
            "metrics fold",
            metrics_fold,
            every(args.metrics_fold_every),
            lock="worker-metrics-fold",
            audited=False,
        ),
        Chore(
            "backlog snapshot",
            backlog_snapshot,
            every(args.snapshot_every),
            lock="worker-backlog-snapshot",
            audited=False,
        ),
        Chore(
            "purge",
            purge_pass,
            _due_unless_tripped(daily_at(purge_slot), purge_alarm),
            lock="worker-purge",
        ),
    ]


def worker_command(args: argparse.Namespace) -> int:
    _tier2_selection(args)
    _tier3_selection(args)
    taxonomy = load_taxonomy(args.taxonomy)
    policy, retention_policy = _validated_worker_policies(args.policy)

    normalization = _normalization(args.normalization)
    tier1, tier2, tier3 = _build_tiers(args, taxonomy, normalization)
    intake_rules = _intake_rules(args, taxonomy)
    llm_plan = _llm_plan() if args.tier3_llm else None
    if llm_plan is None:
        _print_tiers(tier1, tier2, tier3 if args.tier3_model else None)
        _print_intake(intake_rules)

    actor = config.get("EINVOICE_ACTOR")
    image_tag = config.get("EINVOICE_IMAGE_TAG")
    dsn = args.dsn or config.get("EINVOICE_DSN")
    trigger = _resolved_trigger()
    stop = threading.Event()
    previous_signals = _stop_on_signal(stop)

    try:
        with _connect(args.dsn, max_size=_llm_pool_size(llm_plan, 5)) as p:
            if llm_plan is not None:
                tier3 = _llm_tier(llm_plan, taxonomy, _spend_store(p))
                _print_tiers(tier1, tier2, tier3)
                _print_intake(intake_rules)
            for filename in _apply_migrations_locked(p, args.lock_timeout):
                print(f"applied {filename}")

            heartbeat_path = Path(args.heartbeat)
            reference = PostgresReferenceStore(p)
            _print_bootstrap(
                ensure_reference_data(reference, taxonomy=taxonomy, policy=policy, actor=actor)  # type: ignore[arg-type]
            )

            parts = _WorkerParts(
                args=args,
                pool=p,
                reference=reference,
                store=PostgresItemStore(p, normalization=normalization),
                cache=PostgresCache(p),
                audit=PostgresAuditLog(p),
                metrics=PostgresMetricsStore(p),
                locks=PostgresLockService(p),
                log=PostgresCommandLog(p),
                heartbeat=heartbeat_path.touch,
            )
            landing = InvoiceLandingDataSource(p)

            def classifier_for(tiers: Sequence[TierSpec]) -> ItemClassifier:
                return build_item_classifier(
                    cache=parts.cache,
                    taxonomy_version=taxonomy.version,
                    policy=policy,
                    normalization=normalization,
                    cache_mode=CacheMode(args.cache_mode),
                    strict_unknown_value=args.strict_unknown_value,
                    tiers=tiers,
                    intake_rules=intake_rules,
                )

            job_list = _tier12_jobs(
                parts, classifier_for(default_tiers(tier1, tier2, None)), landing
            )
            if args.tier3_model or llm_plan is not None:
                tier3_spec = TierSpec(
                    name="tier3",
                    classifier=tier3,  # type: ignore[arg-type]
                    threshold="tau3",
                    receives_candidates=True,
                )
                job_list.append(_tier3_job(parts, classifier_for((tier3_spec,))))
            job_list.append(_harvest_job(parts))

            chores = _worker_chores(parts, retention_policy)
            waker = _OnceWaker(stop) if args.once else PostgresWaker(dsn)
            loop = Worker(
                jobs=job_list,
                chores=chores,
                waker=waker,
                locks=parts.locks,
                last_finished=lambda name: parts.log.last_finished(name, trigger="worker"),
                audited=_worker_audited(parts, actor=actor, image_tag=image_tag, dsn=dsn),
                heartbeat=parts.heartbeat,
                poll_seconds=args.poll_seconds,
            )
            try:
                return audited_call(
                    parts.log,
                    "worker",
                    arguments=_recorded_arguments(args),
                    actor=actor,
                    trigger=trigger,
                    image_tag=image_tag,
                    dsn=dsn,
                    fn=lambda: loop.run(stop),
                )
            finally:
                waker.close()
    finally:
        _restore_signals(previous_signals)


def _build_sink(target: str | None, db_pool: ConnectionPool) -> PostgresOutputSink:
    target = target or "postgres"
    if target != "postgres":
        raise SystemExit(f"unknown sink {target!r}; expected 'postgres'")
    return PostgresOutputSink(db_pool)


def output_command(args: argparse.Namespace) -> int:
    with _connect(args.dsn) as p:
        try:
            report = export_once(
                PostgresItemStore(p),
                _build_sink(args.sink, p),
                limit=args.limit,
                audit=PostgresAuditLog(p),
            )
        except ValueError as refusal:
            _refuse(refusal)
    print(f"offered {report.offered}, written {report.written}, marked {report.marked}")
    return 0
