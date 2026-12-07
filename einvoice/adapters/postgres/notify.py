from __future__ import annotations

import sys
import time

import psycopg
from psycopg.conninfo import conninfo_to_dict

from einvoice.adapters.postgres.connection import PREFLIGHT_TIMEOUT_SECONDS, resolve_dsn
from einvoice.config import scrub_secret

CHANNEL = "einvoice_landing"

RECONNECT_BACKOFF_SECONDS = (1.0, 2.0, 5.0, 15.0, 30.0)

COALESCE_WINDOW_SECONDS = 0.05


class PostgresWaker:
    def __init__(self, dsn: str | None = None):
        self._dsn = resolve_dsn(dsn)
        self._conn: psycopg.Connection | None = None
        self._failures = 0
        self._retry_at = 0.0
        try:
            self._listen()
        except psycopg.Error as exc:
            self._drop(exc)

    def wait(self, timeout: float) -> bool:
        timeout = max(0.0, timeout)
        deadline = time.monotonic() + timeout
        if self._conn is None and not self._reconnect():
            time.sleep(max(0.0, deadline - time.monotonic()))
            return False

        remaining = max(0.0, deadline - time.monotonic())
        try:
            woken = False
            for _ in self._conn.notifies(timeout=remaining, stop_after=1):
                woken = True
        except psycopg.Error as exc:
            self._drop(exc)
            time.sleep(max(0.0, deadline - time.monotonic()))
            return False

        if woken:
            try:
                for _ in self._conn.notifies(timeout=COALESCE_WINDOW_SECONDS):
                    pass
            except psycopg.Error as exc:
                self._drop(exc)
        return woken

    def close(self) -> None:
        conn, self._conn = self._conn, None
        if conn is not None:
            conn.close()

    def _listen(self) -> None:
        params = conninfo_to_dict(self._dsn)
        params.setdefault("connect_timeout", int(PREFLIGHT_TIMEOUT_SECONDS))
        conn = psycopg.connect(**params, autocommit=True)
        try:
            conn.execute(f"LISTEN {CHANNEL}")
        except Exception:
            conn.close()
            raise
        self._conn = conn
        self._failures = 0

    def _reconnect(self) -> bool:
        if time.monotonic() < self._retry_at:
            return False
        try:
            self._listen()
            return True
        except psycopg.Error as exc:
            self._drop(exc)
            return False

    def _drop(self, exc: Exception) -> None:
        self.close()
        step = min(self._failures, len(RECONNECT_BACKOFF_SECONDS) - 1)
        backoff = RECONNECT_BACKOFF_SECONDS[step]
        self._failures += 1
        self._retry_at = time.monotonic() + backoff
        print(
            f"warning: listen connection lost, retrying in {backoff:.0f}s: "
            f"{scrub_secret(self._dsn, str(exc))}",
            file=sys.stderr,
        )
