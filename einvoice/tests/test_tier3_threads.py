import argparse
import os
from pathlib import Path

import pytest

from einvoice import config
from einvoice.cli.common import _build_tiers
from einvoice.normalize import get_normalization
from taxonomy.schema import load_taxonomy

TAXONOMY = "profiles/example/taxonomy/v1.yaml"


def test_unset_tier3_threads_is_the_default_capped_by_the_cpus(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    absent = tmp_path / "cpu.max"
    monkeypatch.setattr(os, "process_cpu_count", lambda: 12)
    assert config.tier3_threads({}, cpu_max=absent) == config.TIER3_DEFAULT_THREADS
    monkeypatch.setattr(os, "process_cpu_count", lambda: 1)
    assert config.tier3_threads({}, cpu_max=absent) == 1
    monkeypatch.setattr(os, "process_cpu_count", lambda: None)
    assert config.tier3_threads({}, cpu_max=absent) == 1


@pytest.mark.parametrize(
    "cpu_max, expected",
    [
        ("max 100000\n", 12),
        ("400000 100000\n", 4),
        ("150000 100000\n", 2),
        ("50000 100000\n", 1),
        ("2400000 100000\n", 12),
        ("not a quota\n", 12),
        ("400000 0\n", 12),
        ("", 12),
    ],
)
def test_the_cpus_are_capped_by_the_containers_cgroup_quota(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cpu_max: str, expected: int
) -> None:
    quota = tmp_path / "cpu.max"
    quota.write_text(cpu_max)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 12)

    assert config.available_cpus(quota) == expected


def test_a_quota_of_four_cpus_caps_tier3_below_its_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    quota = tmp_path / "cpu.max"
    quota.write_text("400000 100000\n")
    monkeypatch.setattr(os, "process_cpu_count", lambda: 12)

    assert config.tier3_threads({}, cpu_max=quota) == 4


def test_a_set_tier3_threads_wins_and_zero_lets_onnxruntime_choose() -> None:
    assert config.tier3_threads({"EINVOICE_TIER3_THREADS": "6"}) == 6
    assert config.tier3_threads({"EINVOICE_TIER3_THREADS": "0"}) is None


def test_tier3_threads_do_not_follow_the_embedding_threads() -> None:
    assert config.tier3_threads({"EINVOICE_EMBEDDING_THREADS": "1"}) == min(
        config.TIER3_DEFAULT_THREADS, config.available_cpus()
    )


@pytest.mark.parametrize(
    "value, message",
    [("four", "must be a whole number of threads, got 'four'"), ("-2", "must not be negative")],
)
def test_a_thread_count_that_is_not_one_is_refused(value: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        config.tier3_threads({"EINVOICE_TIER3_THREADS": value})


def test_the_tiers_take_their_own_thread_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: dict[str, int | None] = {}

    def tier2(*args: object, threads: int | None = None, **kwargs: object) -> object:
        loaded["tier2"] = threads
        return object()

    def tier3(*args: object, threads: int | None = None, **kwargs: object) -> object:
        loaded["tier3"] = threads
        return object()

    monkeypatch.setattr("einvoice.tier2.load_tier2", tier2)
    monkeypatch.setattr("einvoice.tier3.load_tier3", tier3)
    monkeypatch.setenv("EINVOICE_EMBEDDING_THREADS", "2")
    monkeypatch.setenv("EINVOICE_TIER3_THREADS", "3")
    args = argparse.Namespace(
        seed=0,
        tier1_model=None,
        tier1_confidence=(0.0, 1.0),
        tier2_index="index",
        embedding_model="embedding",
        no_tier2=False,
        tier2_confidence=(0.0, 1.0),
        tier3_model="model",
        no_tier3=False,
        tier3_llm=False,
        tier3_confidence=(0.0, 1.0),
    )

    _build_tiers(args, load_taxonomy(TAXONOMY), get_normalization("conservative"))

    assert loaded == {"tier2": 2, "tier3": 3}
