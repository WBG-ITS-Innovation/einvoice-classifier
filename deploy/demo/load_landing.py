#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys

from psycopg.types.json import Jsonb

from einvoice.adapters.postgres.connection import ConnectionFailed, pool
from einvoice.sources import FileDataSource

INSERT = (
    "INSERT INTO invoice_landing"
    " (invoice_id, line_no, description, line_value, currency, context)"
    " VALUES (%s, %s, %s, %s, %s, %s)"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Land a CSV or JSONL file of invoice lines in invoice_landing.",
    )
    parser.add_argument("--input", required=True, help="CSV or JSONL file to land")
    parser.add_argument("--dsn", help="Postgres DSN; falls back to EINVOICE_DSN")
    parser.add_argument("--limit", type=int, help="stop after this many rows")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="rows per executemany call; the whole file still lands in one "
        "transaction, unlike `einvoice ingest --batch-size`, which bounds "
        "the transaction as well",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="parse and count, writing nothing",
    )
    parser.add_argument("--invoice-id-column", default="invoice_id")
    parser.add_argument("--line-no-column", default="line_no")
    parser.add_argument("--description-column", default="description")
    parser.add_argument("--value-column", default="line_value")
    parser.add_argument("--currency-column", default="currency")
    parser.add_argument(
        "--invoice-id-prefix",
        default="",
        help="prepend to every invoice id, so the same file lands under fresh keys",
    )
    return parser


def _source(args) -> FileDataSource:
    return FileDataSource(
        path=args.input,
        column_map={
            "invoice_id": args.invoice_id_column,
            "line_no": args.line_no_column,
            "description": args.description_column,
            "line_value": args.value_column,
            "currency": args.currency_column,
        },
        limit=args.limit,
    )


def _row(item, prefix: str) -> tuple:
    return (
        f"{prefix}{item.invoice_id}",
        item.line_no,
        item.description,
        item.line_value,
        item.currency,
        Jsonb(item.context),
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source = _source(args)

    if args.dry_run:
        count = sum(1 for _ in source.fetch())
        print(f"dry run: {count} rows parsed from {args.input}, nothing written")
        return 0

    try:
        connections = pool(args.dsn, min_size=1, max_size=1)
    except (ValueError, ConnectionFailed) as e:
        raise SystemExit(str(e)) from None

    landed = 0
    try:
        with connections.connection() as conn:
            batch: list[tuple] = []
            with conn.cursor() as cur:
                for item in source.fetch():
                    batch.append(_row(item, args.invoice_id_prefix))
                    if len(batch) >= args.batch_size:
                        cur.executemany(INSERT, batch)
                        landed += len(batch)
                        batch = []
                if batch:
                    cur.executemany(INSERT, batch)
                    landed += len(batch)
    finally:
        connections.close()

    print(f"landed {landed} rows from {args.input}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
