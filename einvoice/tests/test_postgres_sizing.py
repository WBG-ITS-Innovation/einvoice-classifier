import pytest

from einvoice.setup.postgres_sizing import (
    GIB,
    MID_HOST_CPUS,
    MID_HOST_MEMORY,
    SETTINGS,
    VARIABLES,
    postgres_memory,
    postgres_settings,
)

DOCKER_DESKTOP_VM = 8_319_172_608


def test_the_compose_defaults_are_the_proposal_for_a_mid_host() -> None:
    proposed = postgres_settings(MID_HOST_MEMORY, MID_HOST_CPUS)

    assert proposed == {setting.variable: setting.default for setting in SETTINGS}
    assert proposed["EINVOICE_PG_SHARED_BUFFERS"] == "2GB"


def test_a_shared_host_gives_postgres_half_and_a_large_one_all_but_the_stacks_reserve() -> None:
    assert postgres_memory(8 * GIB) == 4 * GIB
    assert postgres_memory(16 * GIB) == 8 * GIB
    assert postgres_memory(64 * GIB) == 56 * GIB


def test_the_proposal_fits_the_replay_machines_docker_vm() -> None:
    proposed = postgres_settings(DOCKER_DESKTOP_VM, 12)

    assert proposed["EINVOICE_PG_SHARED_BUFFERS"] == "960MB"
    assert proposed["EINVOICE_PG_EFFECTIVE_CACHE_SIZE"] == "2944MB"
    assert proposed["EINVOICE_PG_WORK_MEM"] == "12MB"
    assert proposed["EINVOICE_PG_MAINTENANCE_WORK_MEM"] == "192MB"
    assert proposed["EINVOICE_PG_MAX_PARALLEL_WORKERS"] == "12"
    assert proposed["EINVOICE_PG_MAX_WORKER_PROCESSES"] == "12"


def test_a_small_host_stays_at_the_floors() -> None:
    proposed = postgres_settings(1 * GIB, 1)

    assert proposed["EINVOICE_PG_SHARED_BUFFERS"] == "128MB"
    assert proposed["EINVOICE_PG_WORK_MEM"] == "4MB"
    assert proposed["EINVOICE_PG_MAINTENANCE_WORK_MEM"] == "64MB"
    assert proposed["EINVOICE_PG_MAX_PARALLEL_WORKERS_PER_GATHER"] == "0"
    assert proposed["EINVOICE_PG_MAX_WORKER_PROCESSES"] == "8"


def test_a_large_host_stops_at_the_ceilings() -> None:
    proposed = postgres_settings(256 * GIB, 64)

    assert proposed["EINVOICE_PG_SHARED_BUFFERS"] == "16GB"
    assert proposed["EINVOICE_PG_WORK_MEM"] == "64MB"
    assert proposed["EINVOICE_PG_MAINTENANCE_WORK_MEM"] == "2GB"
    assert proposed["EINVOICE_PG_MAX_PARALLEL_WORKERS_PER_GATHER"] == "4"


@pytest.mark.parametrize("memory, cpus", [(MID_HOST_MEMORY, 8), (DOCKER_DESKTOP_VM, 12), (GIB, 1)])
def test_the_proposal_sets_every_variable_and_postgres_can_read_each_size(
    memory: int, cpus: int
) -> None:
    proposed = postgres_settings(memory, cpus)

    assert tuple(proposed) == VARIABLES
    for name in ("SHARED_BUFFERS", "EFFECTIVE_CACHE_SIZE", "WORK_MEM", "MAINTENANCE_WORK_MEM"):
        value = proposed[f"EINVOICE_PG_{name}"]
        assert value.endswith(("MB", "GB")) and value[:-2].isdigit(), value


@pytest.mark.parametrize("memory, cpus", [(0, 4), (GIB, 0), (-1, 4)])
def test_a_host_with_nothing_to_size_is_refused(memory: int, cpus: int) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        postgres_settings(memory, cpus)
