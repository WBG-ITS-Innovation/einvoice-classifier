from __future__ import annotations

import sys
from collections.abc import Callable

import psycopg

from einvoice import config


def exit_status(exit: SystemExit) -> int:
    if exit.code is None:
        return 0
    return exit.code if isinstance(exit.code, int) else 1


def exit_message(exit: SystemExit) -> str | None:
    return None if exit.code is None or isinstance(exit.code, int) else str(exit.code)


def finish_quietly(log, handle, *, exit_status: int, error_message: str | None = None) -> None:
    try:
        log.finish(handle, exit_status=exit_status, error_message=error_message)
    except Exception as e:  # noqa: BLE001 - the audit path never costs a command its own outcome
        print(f"warning: could not record the command outcome: {e}", file=sys.stderr)


def start_quietly(log, name, *, arguments, actor, trigger, image_tag):
    try:
        return log.start(
            name, arguments=arguments, actor=actor, trigger=trigger, image_tag=image_tag
        )
    except psycopg.Error as e:
        print(
            f"warning: command auditing skipped, could not open an audit row: {e}",
            file=sys.stderr,
        )
        return None


def audited_call[T](
    log, name, *, arguments, actor, trigger, image_tag, dsn, fn: Callable[[], T]
) -> T:
    handle = start_quietly(
        log, name, arguments=arguments, actor=actor, trigger=trigger, image_tag=image_tag
    )
    if handle is None:
        return fn()
    try:
        result = fn()
    except SystemExit as e:
        original_message = exit_message(e)
        message = None if original_message is None else config.redact_secrets(dsn, original_message)
        finish_quietly(log, handle, exit_status=exit_status(e), error_message=message)
        if message == original_message:
            raise
        raise SystemExit(message) from None
    except BaseException as e:
        message = config.redact_secrets(dsn, f"{type(e).__name__}: {e}")
        finish_quietly(log, handle, exit_status=1, error_message=message)
        raise
    finish_quietly(log, handle, exit_status=result if isinstance(result, int) else 0)
    return result
