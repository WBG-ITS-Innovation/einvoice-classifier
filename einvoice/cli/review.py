from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from einvoice import config, jobs
from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.adapters.postgres.reference import PostgresAuditLog, PostgresReferenceStore
from einvoice.cli.common import _connect
from einvoice.types import REVIEWER_OUT_OF_SCOPE_REASONS

if TYPE_CHECKING:
    from einvoice.ports import ReferenceStore
    from taxonomy.schema import Taxonomy


def review_submit_command(args: argparse.Namespace) -> int:
    if (args.category is None) == (args.out_of_scope is None):
        raise SystemExit("give exactly one of --category and --out-of-scope")
    if args.out_of_scope is not None and args.out_of_scope not in REVIEWER_OUT_OF_SCOPE_REASONS:
        raise SystemExit(
            f"{args.out_of_scope!r} is not an out-of-scope reason a reviewer can give; "
            f"use one of {', '.join(REVIEWER_OUT_OF_SCOPE_REASONS)}"
        )
    actor = _reviewer()

    with _connect(args.dsn) as p:
        if args.category is not None:
            _check_review_category(PostgresReferenceStore(p), args.category)
        recorded = PostgresItemStore(p).record_review(
            args.invoice_id,
            args.line_no,
            category=args.category,
            out_of_scope_reason=args.out_of_scope,
            by=actor,
            at=datetime.now(UTC),
            note=args.note,
        )
        if not recorded:
            awaiting = (
                "only a LOW_CONFIDENCE or OUT_OF_SCOPE item can be reviewed"
                if args.category is not None
                else "only a LOW_CONFIDENCE item can be ruled out of scope"
            )
            raise SystemExit(f"{args.invoice_id}/{args.line_no} is not awaiting review; {awaiting}")
    decision = args.category if args.category is not None else f"out of scope ({args.out_of_scope})"
    print(f"reviewed {args.invoice_id}/{args.line_no} as {decision}")
    return 0


def _reviewer() -> str:
    if config.source_of("EINVOICE_ACTOR") == "default":
        raise SystemExit("EINVOICE_ACTOR must name who is reviewing")
    return config.get("EINVOICE_ACTOR")  # type: ignore[return-value]


def _review_taxonomy(reference: ReferenceStore) -> Taxonomy:
    taxonomy = reference.current_taxonomy()
    if taxonomy is None:
        raise SystemExit("no taxonomy is active; promote one before reviewing")
    return taxonomy


def _check_review_category(reference: ReferenceStore, category: str) -> None:
    taxonomy = _review_taxonomy(reference)
    if category not in taxonomy.by_id():
        raise SystemExit(
            f"{category!r} is not in taxonomy {taxonomy.version}; a "
            "category that exists in no taxonomy would be copied into "
            "reviewed_examples and trained on"
        )


def review_export_command(args: argparse.Namespace) -> int:
    if Path(args.out).suffix.lower() != ".xlsx":
        raise SystemExit(f"{args.out}: a review sheet is written as .xlsx")
    with _connect(args.dsn) as p:
        taxonomy = _review_taxonomy(PostgresReferenceStore(p))
        try:
            written = jobs.export_reviews(
                PostgresItemStore(p), taxonomy, args.out, limit=args.limit, bands=args.band
            )
        except (ValueError, OSError) as exc:
            raise SystemExit(str(exc)) from None
    print(f"exported {written} lines awaiting review to {args.out}")
    return 0


def review_import_command(args: argparse.Namespace) -> int:
    actor = _reviewer()
    with _connect(args.dsn) as p:
        taxonomy = _review_taxonomy(PostgresReferenceStore(p))
        try:
            report = jobs.import_reviews(
                PostgresItemStore(p), taxonomy, args.file, by=actor, at=datetime.now(UTC)
            )
        except (ValueError, OSError) as exc:
            raise SystemExit(str(exc)) from None
    print(f"recorded {report.recorded}, refused {len(report.refused)}")
    for ref, reason in report.refused:
        print(f"{ref}: {reason}")
    return 1 if report.refused else 0


def review_harvest_command(args: argparse.Namespace) -> int:
    with _connect(args.dsn) as p:
        taxonomy = PostgresReferenceStore(p).current_taxonomy()
        if taxonomy is None:
            raise SystemExit("no taxonomy is active; promote one before harvesting")
        report = jobs.harvest_reviews_once(
            PostgresItemStore(p),
            taxonomy,
            limit=args.limit,
            audit=PostgresAuditLog(p),
        )
    print(f"offered {report.offered}, recorded {report.recorded}, rejected {report.rejected}")
    return 0
