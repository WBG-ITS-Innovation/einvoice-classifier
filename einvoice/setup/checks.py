from __future__ import annotations

import os
import secrets
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from einvoice.setup.common import PGDATA_VOLUME


@dataclass(frozen=True)
class HostResources:
    memory_bytes: int
    cpus: int
    source: str


@dataclass(frozen=True)
class ReaderStatus:
    server: str
    standby: bool


def inspect_reader(dsn: str) -> ReaderStatus:
    import psycopg

    with psycopg.connect(dsn, connect_timeout=5) as conn:
        row = conn.execute(
            "SELECT current_setting('server_version'), pg_is_in_recovery()"
        ).fetchone()
    if row is None:
        raise RuntimeError("the server returned no row for its version")
    return ReaderStatus(f"PostgreSQL {row[0]}", bool(row[1]))


@dataclass(frozen=True)
class Checks:
    load_model: Callable[..., str]
    connect: Callable[[str], str]
    volume_exists: Callable[[], bool | None]
    new_password: Callable[[], str] = lambda: secrets.token_urlsafe(24)
    host_resources: Callable[[], HostResources | None] = lambda: None
    inspect_reader: Callable[[str], ReaderStatus] = inspect_reader


def load_model(
    tier: str, path: Path, *, embedding: Path | None, taxonomy_version: str, normalization: str
) -> str:
    from einvoice.normalize import get_normalization

    norm = get_normalization(normalization)
    if tier == "tier1":
        from einvoice.tier1 import load_tier1

        return load_tier1(path, taxonomy_version=taxonomy_version, normalization=norm).version
    if tier == "tier2":
        from einvoice.tier2 import load_tier2

        return load_tier2(
            path,
            embedding,  # type: ignore[arg-type]
            taxonomy_version=taxonomy_version,
            normalization=norm,
        ).version
    from einvoice.tier3 import load_tier3

    return load_tier3(path, taxonomy_version=taxonomy_version, normalization=norm).version


def connect(dsn: str) -> str:
    import psycopg

    with psycopg.connect(dsn, connect_timeout=5) as conn:
        (version,) = conn.execute("SHOW server_version").fetchone()  # type: ignore[misc]
    return f"PostgreSQL {version}"


def volume_exists() -> bool | None:
    if shutil.which("docker") is None:
        return None
    try:
        result = subprocess.run(  # noqa: S603 - a fixed argv, no shell
            ["docker", "volume", "inspect", PGDATA_VOLUME],  # noqa: S607 - docker from PATH, found by shutil.which above
            capture_output=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.returncode == 0


def _docker_engine() -> HostResources | None:
    if shutil.which("docker") is None:
        return None
    try:
        result = subprocess.run(
            ["docker", "info", "--format", "{{.MemTotal}} {{.NCPU}}"],  # noqa: S607 - docker from PATH, found by shutil.which above
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    fields = result.stdout.split()
    if result.returncode != 0 or len(fields) != 2 or not all(f.isdigit() for f in fields):
        return None
    return HostResources(int(fields[0]), int(fields[1]), "the Docker engine")


def _this_machine() -> HostResources | None:
    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None
    cpus = os.cpu_count()
    if memory <= 0 or not cpus:
        return None
    return HostResources(memory, cpus, "this machine")


def host_resources() -> HostResources | None:
    return _docker_engine() or _this_machine()


REAL_CHECKS = Checks(
    load_model=load_model,
    connect=connect,
    volume_exists=volume_exists,
    host_resources=host_resources,
    inspect_reader=inspect_reader,
)
