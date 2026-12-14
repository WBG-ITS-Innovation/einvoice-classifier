from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg.conninfo import conninfo_to_dict
from psycopg_pool import ConnectionPool, PoolTimeout

from einvoice.config import redact, redact_secrets
from einvoice.ports import StoreUnavailable

DSN_ENV_VAR = "EINVOICE_DSN"

PREFLIGHT_TIMEOUT_SECONDS = 5.0

DEADLOCK_RETRIES = 3

_CONNECTION_SQLSTATE_CLASSES = ("08", "57P")


UNPARSEABLE_DSN = (
    "the database connection string could not be parsed: check its quoting, and "
    "percent-encode any space or reserved character in a URL's password"
)


class ConnectionFailed(RuntimeError): ...


def resolve_dsn(explicit: str | None = None) -> str:
    dsn = explicit or os.environ.get(DSN_ENV_VAR)
    if not dsn:
        raise ValueError(f"no database configured: pass a dsn or set {DSN_ENV_VAR}")
    return dsn


def connection_params(dsn: str, *, timeout: float = PREFLIGHT_TIMEOUT_SECONDS) -> dict[str, Any]:
    try:
        params = conninfo_to_dict(dsn)
    except psycopg.Error:
        raise ConnectionFailed(UNPARSEABLE_DSN) from None
    params.setdefault("connect_timeout", int(timeout))
    return params


def preflight(dsn: str, *, timeout: float = PREFLIGHT_TIMEOUT_SECONDS) -> None:
    params = connection_params(dsn, timeout=timeout)
    try:
        psycopg.connect(**params).close()
    except psycopg.Error as e:
        raise ConnectionFailed(
            redact_secrets(dsn, f"cannot connect to {redact('EINVOICE_DSN', dsn)}: {e}")
        ) from None


def pool(dsn: str | None = None, *, min_size: int = 1, max_size: int = 8) -> ConnectionPool:
    resolved = resolve_dsn(dsn)
    preflight(resolved)
    return ConnectionPool(resolved, min_size=min_size, max_size=max_size, open=True)


@contextmanager
def transaction(pool: ConnectionPool) -> Iterator[psycopg.Connection[Any]]:
    with pool.connection() as conn, conn.transaction():
        yield conn


def is_outage(exc: BaseException) -> bool:
    if isinstance(exc, PoolTimeout):
        return True
    if not isinstance(exc, psycopg.OperationalError):
        return False
    return exc.sqlstate is None or exc.sqlstate.startswith(_CONNECTION_SQLSTATE_CLASSES)


def in_transaction[T](pool: ConnectionPool, work: Callable[[psycopg.Connection[Any]], T]) -> T:
    for attempt in range(1, DEADLOCK_RETRIES + 1):
        try:
            with transaction(pool) as conn:
                return work(conn)
        except psycopg.errors.DeadlockDetected:
            if attempt == DEADLOCK_RETRIES:
                raise
        except psycopg.OperationalError as exc:
            if is_outage(exc):
                raise StoreUnavailable(f"the database cannot be reached: {exc}") from exc
            raise
    raise AssertionError("unreachable")
