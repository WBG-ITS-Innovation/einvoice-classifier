from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import psycopg

from einvoice import config
from einvoice.adapters.postgres.commands import PostgresCommandLog
from einvoice.adapters.postgres.connection import ConnectionFailed, pool
from einvoice.command_audit import audited_call
from einvoice.ports import TRIGGERS

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool


def command_name(args: argparse.Namespace) -> str:
    parts = [args.command, getattr(args, "subcommand", None)]
    return " ".join(part for part in parts if part)


UNAUDITED_COMMANDS = frozenset({"config show", "setup", "worker"})


AUDIT_PROBE_TIMEOUT_SECONDS = 10.0


def _resolved_trigger() -> str:
    trigger = config.get("EINVOICE_TRIGGER")
    if trigger not in TRIGGERS:
        raise SystemExit(f"EINVOICE_TRIGGER must be one of {sorted(TRIGGERS)}, got {trigger!r}")
    return trigger


def _recorded_arguments(args: argparse.Namespace) -> dict[str, Any]:
    return config.redacted_arguments(
        {k: v for k, v in vars(args).items() if k not in {"command", "subcommand"}}
    )


def _command_log(
    dsn: str,
) -> tuple[PostgresCommandLog, ConnectionPool] | tuple[None, None]:
    audit_pool: ConnectionPool | None = None
    try:
        audit_pool = pool(dsn, min_size=1, max_size=1)
        with audit_pool.connection(timeout=AUDIT_PROBE_TIMEOUT_SECONDS) as conn:
            (present,) = conn.execute("SELECT to_regclass('command_runs') IS NOT NULL").fetchone()  # type: ignore[misc]
    except (psycopg.Error, ConnectionFailed) as e:
        if audit_pool is not None:
            audit_pool.close()
        print(
            f"warning: command auditing skipped, could not reach the database: {e}",
            file=sys.stderr,
        )
        return None, None
    if not present:
        audit_pool.close()
        print(
            "note: command auditing starts after the next `migrate` creates command_runs",
            file=sys.stderr,
        )
        return None, None
    return PostgresCommandLog(audit_pool), audit_pool


def run_audited(args: argparse.Namespace, handler: Callable[[argparse.Namespace], int]) -> int:
    name = command_name(args)
    dsn = getattr(args, "dsn", None) or config.get("EINVOICE_DSN")
    if name in UNAUDITED_COMMANDS or not dsn:
        return handler(args)

    trigger = _resolved_trigger()
    log, audit_pool = _command_log(dsn)
    if log is None:
        return handler(args)

    try:
        return audited_call(
            log,
            name,
            arguments=_recorded_arguments(args),
            actor=config.get("EINVOICE_ACTOR"),
            trigger=trigger,
            image_tag=config.get("EINVOICE_IMAGE_TAG"),
            dsn=dsn,
            fn=lambda: handler(args),
        )
    finally:
        audit_pool.close()  # type: ignore[union-attr]
