import socket
import time
from urllib.parse import urlsplit, urlunsplit

import psycopg
import psycopg_pool
import pytest

from einvoice import cli
from einvoice.adapters.postgres.connection import (
    DEADLOCK_RETRIES,
    UNPARSEABLE_DSN,
    ConnectionFailed,
    in_transaction,
    pool,
    preflight,
)
from einvoice.adapters.postgres.notify import PostgresWaker
from einvoice.cli import audit as cli_audit
from einvoice.cli import common as cli_common
from einvoice.config import redact
from einvoice.ports import StoreUnavailable

POOL_TIMEOUT_PHRASE = "couldn't get a connection"


def _closed_port_dsn() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return f"postgresql://u:pw@127.0.0.1:{port}/x"


def _with_wrong_password(dsn: str) -> str:
    parts = urlsplit(dsn)
    port = f":{parts.port}" if parts.port else ""
    netloc = f"{parts.username}:not-the-right-password@{parts.hostname}{port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def test_a_refused_connection_names_the_cause_rather_than_timing_out():
    dsn = _closed_port_dsn()

    start = time.monotonic()
    with pytest.raises(ConnectionFailed) as exc:
        preflight(dsn)
    elapsed = time.monotonic() - start

    assert elapsed < 5
    assert redact("EINVOICE_DSN", dsn) in str(exc.value)
    assert POOL_TIMEOUT_PHRASE not in str(exc.value)


def test_the_preflight_never_shows_the_password(monkeypatch):
    dsn = "postgresql://u:hunter2@127.0.0.1:5/x"

    def _raise(**kwargs):
        raise psycopg.OperationalError(f"connection failed: {dsn}")

    monkeypatch.setattr(psycopg, "connect", _raise)

    with pytest.raises(ConnectionFailed) as exc:
        preflight(dsn)

    assert "hunter2" not in str(exc.value)


@pytest.mark.parametrize(
    "dsn",
    [
        "postgresql://u:S3cret Pw@127.0.0.1:5/x",
        "host=127.0.0.1 port=5 user=u password=S3cret Pw dbname=x",
        "host=127.0.0.1 port=5 user=u password='S3cret dbname=x",
    ],
)
def test_an_unparseable_dsn_is_refused_without_quoting_it(dsn):
    with pytest.raises(ConnectionFailed, match="could not be parsed") as preflighted:
        preflight(dsn)
    with pytest.raises(ConnectionFailed, match="could not be parsed") as listened:
        PostgresWaker(dsn)

    assert str(preflighted.value) == str(listened.value) == UNPARSEABLE_DSN


def test_the_listener_never_logs_the_password(capsys):
    dsn = _closed_port_dsn().replace("u:pw@", "u:p%40ss%20word@")

    waker = PostgresWaker(dsn)
    waker.close()

    logged = capsys.readouterr().err
    assert "listen connection lost" in logged
    assert "p%40ss" not in logged
    assert "p@ss" not in logged


def test_a_connection_failure_exits_with_the_databases_own_message(monkeypatch, capsys):
    monkeypatch.setenv("EINVOICE_DSN", "postgresql://u:pw@127.0.0.1:1/x")

    def _raise(*args, **kwargs):
        raise ConnectionFailed("cannot connect to postgresql://u:***@127.0.0.1:1/x: refused")

    monkeypatch.setattr(cli_audit, "pool", _raise)
    monkeypatch.setattr(cli_common, "pool", _raise)

    with pytest.raises(SystemExit, match="cannot connect to"):
        cli.main(["report"])

    err = capsys.readouterr().err
    assert "command auditing skipped" in err
    assert "Traceback" not in err


@pytest.mark.postgres
def test_a_wrong_password_is_reported_as_a_refusal_not_a_timeout(postgres_dsn):
    wrong = _with_wrong_password(postgres_dsn)

    start = time.monotonic()
    with pytest.raises(ConnectionFailed) as exc:
        pool(wrong)
    elapsed = time.monotonic() - start

    assert elapsed < 5
    assert POOL_TIMEOUT_PHRASE not in str(exc.value)


class _UnreachablePool:
    def __init__(self, error: Exception) -> None:
        self.error = error
        self.attempts = 0

    def connection(self):
        self.attempts += 1
        raise self.error


@pytest.mark.parametrize(
    "error",
    [
        psycopg.errors.AdminShutdown("terminating connection due to administrator command"),
        psycopg.OperationalError("server closed the connection unexpectedly"),
        psycopg_pool.PoolTimeout("couldn't get a connection after 30.00 sec"),
    ],
)
def test_a_connection_level_failure_is_raised_as_the_store_being_unavailable(error):
    unreachable = _UnreachablePool(error)

    with pytest.raises(StoreUnavailable) as exc:
        in_transaction(unreachable, lambda conn: None)

    assert exc.value.__cause__ is error
    assert unreachable.attempts == 1


@pytest.mark.parametrize(
    "error",
    [
        psycopg.errors.UntranslatableCharacter("unsupported Unicode escape sequence"),
        psycopg.errors.QueryCanceled("canceling statement due to statement timeout"),
        psycopg.errors.LockNotAvailable("could not obtain lock"),
    ],
)
def test_a_failure_of_the_statement_rather_than_the_connection_is_left_as_it_is(error):
    with pytest.raises(type(error)):
        in_transaction(_UnreachablePool(error), lambda conn: None)


def test_a_deadlock_is_retried_and_then_raised_as_itself():
    deadlocked = _UnreachablePool(psycopg.errors.DeadlockDetected("deadlock detected"))

    with pytest.raises(psycopg.errors.DeadlockDetected):
        in_transaction(deadlocked, lambda conn: None)

    assert deadlocked.attempts == DEADLOCK_RETRIES
