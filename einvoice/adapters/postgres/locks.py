from __future__ import annotations

import hashlib
from contextlib import contextmanager
from typing import TYPE_CHECKING

import psycopg

from einvoice.adapters.postgres.items import POSTGRES_CAPABILITIES
from einvoice.ports import StoreCapabilities

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool


def lock_key(name: str) -> int:
    digest = hashlib.blake2b(name.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=True)


def _lock_timeout_ms(timeout: float) -> str:
    return str(max(1, round(timeout * 1000)))


class PostgresLockService:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    @property
    def capabilities(self) -> StoreCapabilities:
        return POSTGRES_CAPABILITIES

    @contextmanager
    def acquire_exclusive(self, name: str, *, timeout: float | None = None):
        with self._held(
            name,
            kind="exclusive",
            acquire="pg_advisory_lock",
            try_acquire="pg_try_advisory_lock",
            release="pg_advisory_unlock",
            timeout=timeout,
        ):
            yield

    @contextmanager
    def acquire_shared(self, name: str, *, timeout: float | None = None):
        with self._held(
            name,
            kind="shared",
            acquire="pg_advisory_lock_shared",
            try_acquire="pg_try_advisory_lock_shared",
            release="pg_advisory_unlock_shared",
            timeout=timeout,
        ):
            yield

    @contextmanager
    def _held(
        self,
        name: str,
        *,
        kind: str,
        acquire: str,
        try_acquire: str,
        release: str,
        timeout: float | None,
    ):
        key = lock_key(name)
        with self._pool.connection() as conn:
            conn.autocommit = True
            try:
                if timeout == 0:
                    (acquired,) = conn.execute(f"SELECT {try_acquire}(%s)", (key,)).fetchone()  # type: ignore[misc]
                    if not acquired:
                        raise TimeoutError(f"could not acquire {kind} lock {name!r}")
                else:
                    conn.execute(
                        "SELECT set_config('lock_timeout', %s, false)",
                        ("0" if timeout is None else _lock_timeout_ms(timeout),),
                    )
                    try:
                        conn.execute(f"SELECT {acquire}(%s)", (key,))
                    except psycopg.errors.LockNotAvailable as e:
                        raise TimeoutError(f"could not acquire {kind} lock {name!r}") from e
                try:
                    yield
                finally:
                    conn.execute(f"SELECT {release}(%s)", (key,))
            finally:
                conn.execute("RESET lock_timeout")
                conn.autocommit = False
