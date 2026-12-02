from __future__ import annotations

from dataclasses import dataclass

MIB = 1024 * 1024
GIB = 1024 * MIB
SHARED_HOST_LIMIT = 16 * GIB
STACK_RESERVE = 8 * GIB
MID_HOST_MEMORY = 16 * GIB
MID_HOST_CPUS = 8


@dataclass(frozen=True)
class PostgresSetting:
    variable: str
    parameter: str
    default: str


SETTINGS: tuple[PostgresSetting, ...] = (
    PostgresSetting("EINVOICE_PG_SHARED_BUFFERS", "shared_buffers", "2GB"),
    PostgresSetting("EINVOICE_PG_EFFECTIVE_CACHE_SIZE", "effective_cache_size", "6GB"),
    PostgresSetting("EINVOICE_PG_WORK_MEM", "work_mem", "32MB"),
    PostgresSetting("EINVOICE_PG_MAINTENANCE_WORK_MEM", "maintenance_work_mem", "512MB"),
    PostgresSetting("EINVOICE_PG_MAX_WAL_SIZE", "max_wal_size", "8GB"),
    PostgresSetting("EINVOICE_PG_MIN_WAL_SIZE", "min_wal_size", "1GB"),
    PostgresSetting("EINVOICE_PG_CHECKPOINT_TIMEOUT", "checkpoint_timeout", "15min"),
    PostgresSetting(
        "EINVOICE_PG_CHECKPOINT_COMPLETION_TARGET", "checkpoint_completion_target", "0.9"
    ),
    PostgresSetting("EINVOICE_PG_WAL_COMPRESSION", "wal_compression", "lz4"),
    PostgresSetting("EINVOICE_PG_RANDOM_PAGE_COST", "random_page_cost", "1.1"),
    PostgresSetting("EINVOICE_PG_MAX_WORKER_PROCESSES", "max_worker_processes", "8"),
    PostgresSetting("EINVOICE_PG_MAX_PARALLEL_WORKERS", "max_parallel_workers", "8"),
    PostgresSetting(
        "EINVOICE_PG_MAX_PARALLEL_WORKERS_PER_GATHER", "max_parallel_workers_per_gather", "4"
    ),
    PostgresSetting(
        "EINVOICE_PG_MAX_PARALLEL_MAINTENANCE_WORKERS", "max_parallel_maintenance_workers", "4"
    ),
)

FIXED_PARAMETERS: tuple[tuple[str, str], ...] = (
    ("shared_preload_libraries", "pg_stat_statements"),
    ("track_io_timing", "on"),
)

VARIABLES = tuple(setting.variable for setting in SETTINGS)


def postgres_memory(memory_bytes: int) -> int:
    if memory_bytes <= SHARED_HOST_LIMIT:
        return memory_bytes // 2
    return memory_bytes - STACK_RESERVE


def _size(value: int, *, step: int, floor: int, ceiling: int) -> str:
    megabytes = max(floor, min(ceiling, value)) // MIB
    megabytes -= megabytes % (step // MIB)
    if megabytes % 1024 == 0:
        return f"{megabytes // 1024}GB"
    return f"{megabytes}MB"


def postgres_settings(memory_bytes: int, cpus: int) -> dict[str, str]:
    if memory_bytes <= 0 or cpus <= 0:
        raise ValueError(f"memory and CPUs must be positive, got {memory_bytes} and {cpus}")
    memory = postgres_memory(memory_bytes)
    parallel = min(4, cpus // 2)
    return {
        "EINVOICE_PG_SHARED_BUFFERS": _size(
            memory // 4, step=64 * MIB, floor=128 * MIB, ceiling=16 * GIB
        ),
        "EINVOICE_PG_EFFECTIVE_CACHE_SIZE": _size(
            memory * 3 // 4, step=64 * MIB, floor=256 * MIB, ceiling=memory_bytes
        ),
        "EINVOICE_PG_WORK_MEM": _size(memory // 256, step=4 * MIB, floor=4 * MIB, ceiling=64 * MIB),
        "EINVOICE_PG_MAINTENANCE_WORK_MEM": _size(
            memory // 16, step=64 * MIB, floor=64 * MIB, ceiling=2 * GIB
        ),
        "EINVOICE_PG_MAX_WAL_SIZE": "8GB",
        "EINVOICE_PG_MIN_WAL_SIZE": "1GB",
        "EINVOICE_PG_CHECKPOINT_TIMEOUT": "15min",
        "EINVOICE_PG_CHECKPOINT_COMPLETION_TARGET": "0.9",
        "EINVOICE_PG_WAL_COMPRESSION": "lz4",
        "EINVOICE_PG_RANDOM_PAGE_COST": "1.1",
        "EINVOICE_PG_MAX_WORKER_PROCESSES": str(max(8, cpus)),
        "EINVOICE_PG_MAX_PARALLEL_WORKERS": str(cpus),
        "EINVOICE_PG_MAX_PARALLEL_WORKERS_PER_GATHER": str(parallel),
        "EINVOICE_PG_MAX_PARALLEL_MAINTENANCE_WORKERS": str(parallel),
    }
