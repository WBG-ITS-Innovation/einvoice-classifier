from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from einvoice import config, jobs
from einvoice.adapters.postgres.cache import PostgresCache
from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.adapters.postgres.locks import PostgresLockService
from einvoice.adapters.postgres.reference import PostgresAuditLog, PostgresReferenceStore
from einvoice.cli.common import _connect, _lock_refusal, _refuse
from einvoice.ports import StoreError
from taxonomy.schema import load_taxonomy
from thresholds.schema import load_policy, validate_policy

if TYPE_CHECKING:
    from einvoice.setup import Prompter


def config_show(args: argparse.Namespace) -> int:
    print(config.render(config.resolve()))
    return 0


def taxonomy_load_command(args: argparse.Namespace) -> int:
    taxonomy = load_taxonomy(args.file)

    with _connect(args.dsn) as p:
        try:
            PostgresReferenceStore(p).load_taxonomy(taxonomy, actor=config.get("EINVOICE_ACTOR"))
        except StoreError as e:
            _refuse(e)

    print(f"loaded taxonomy {taxonomy.version} ({len(taxonomy.categories)} categories)")
    return 0


def taxonomy_promote_command(args: argparse.Namespace) -> int:
    with _connect(args.dsn, max_size=2) as p:
        try:
            report = jobs.promote_taxonomy_once(
                PostgresReferenceStore(p),
                PostgresLockService(p),
                PostgresCache(p),
                PostgresAuditLog(p),
                version=args.version,
                actor=config.get("EINVOICE_ACTOR"),
                invalidate_cache=not args.no_cache_invalidation,
                lock_timeout=args.lock_timeout,
            )
        except TimeoutError:
            _lock_refusal(
                jobs.TAXONOMY_LOCK,
                args.lock_timeout,
                "a classify batch is still in flight and holds it as a shared lock",
            )
        except StoreError as e:
            _refuse(e)

    if args.no_cache_invalidation:
        print(f"promoted taxonomy {report.version}; cache left intact")
    else:
        print(
            f"promoted taxonomy {report.version}; "
            f"cache entries removed: {report.cache_entries_removed}"
        )
    return 0


def policy_load_command(args: argparse.Namespace) -> int:
    policy = load_policy(args.file)

    with _connect(args.dsn) as p:
        try:
            PostgresReferenceStore(p).load_threshold_policy(
                policy, actor=config.get("EINVOICE_ACTOR")
            )
        except StoreError as e:
            _refuse(e)

    print(f"loaded threshold policy {policy.version} ({len(policy.bands)} bands)")
    return 0


def policy_promote_command(args: argparse.Namespace) -> int:
    with _connect(args.dsn, max_size=2) as p:
        try:
            jobs.promote_threshold_policy_once(
                PostgresReferenceStore(p),
                PostgresLockService(p),
                version=args.version,
                actor=config.get("EINVOICE_ACTOR"),
                lock_timeout=args.lock_timeout,
            )
        except TimeoutError:
            _lock_refusal(
                jobs.THRESHOLD_POLICY_LOCK,
                args.lock_timeout,
                "another promotion holds it",
            )
        except StoreError as e:
            _refuse(e)

    print(f"promoted threshold policy {args.version}")
    return 0


def _model_versions(pairs: list[str]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for pair in pairs:
        tier, sep, version = pair.partition("=")
        if not sep or not version or tier not in jobs.reapply.TIER_THRESHOLD:
            raise SystemExit(
                f"--model-version takes TIER=VERSION with TIER one of "
                f"{sorted(jobs.reapply.TIER_THRESHOLD)}; got {pair!r}"
            )
        if tier in versions:
            raise SystemExit(f"--model-version names {tier} twice")
        versions[tier] = version
    return versions


def _reapply_progress(report: jobs.ReapplyReport) -> None:
    if report.batches % 50 == 0:
        print(
            f"  ... {report.scanned:,} scanned, {report.qualified:,} qualify, "
            f"{report.moved:,} moved; cursor {report.cursor}",
            file=sys.stderr,
        )


def _print_reapply(report: jobs.ReapplyReport) -> None:
    mode = "applied" if report.applied else "dry run, nothing written"
    print(f"threshold policy {report.policy_version} over unreviewed LOW_CONFIDENCE items ({mode})")
    for version, count in sorted(report.from_policy.items()):
        print(f"  held under {version}: {count:,}")
    print(f"  {'band':<16} {'LOW_CONFIDENCE ->':<22} {'items':>12}")
    for (band, outcome), count in sorted(report.by_band.items()):
        label = "LOW_CONFIDENCE" if outcome == jobs.reapply.STAYS else outcome
        print(f"  {band:<16} {label:<22} {count:>12,}")
    print(f"scanned {report.scanned:,}; qualify {report.qualified:,}", end="")
    if report.applied:
        print(f"; moved {report.moved:,}; moved on before the write {report.raced:,}")
    else:
        print("; rerun with --apply to move them")
    if report.exit_reason == "limit" and report.cursor is not None:
        print(f"stopped at --limit; resume with --after {report.cursor}")


def policy_reapply_command(args: argparse.Namespace) -> int:
    policy = load_policy(args.policy)
    errors = validate_policy(policy)
    if errors:
        raise SystemExit("invalid threshold policy:\n" + "\n".join(errors))
    versions = _model_versions(args.model_version)

    with _connect(args.dsn, max_size=2) as p:
        report = jobs.reapply_policy(
            PostgresItemStore(p),
            policy,
            apply=args.apply,
            batch_size=args.batch,
            limit=args.limit,
            after=args.after,
            strict_unknown_value=args.strict_unknown_value,
            model_versions=versions,
            audit=PostgresAuditLog(p) if args.apply else None,
            progress=_reapply_progress,
        )
    _print_reapply(report)
    return 0


def setup_command(args: argparse.Namespace) -> int:
    from einvoice.setup import (
        AnswersPrompter,
        SetupError,
        TerminalPrompter,
        load_answers,
        run_setup,
    )
    from profiles.pack import INSTALL_ROOT

    env_path = Path(args.env_file) if args.env_file else INSTALL_ROOT / ".env"
    try:
        if args.answers:
            prompter: Prompter = AnswersPrompter(load_answers(Path(args.answers)))
        else:
            prompter = TerminalPrompter()
        return run_setup(prompter, root=INSTALL_ROOT, env_path=env_path, assume_yes=args.yes)
    except SetupError as refusal:
        raise SystemExit(f"setup: {refusal}") from None
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("\nsetup stopped; nothing was written") from None
