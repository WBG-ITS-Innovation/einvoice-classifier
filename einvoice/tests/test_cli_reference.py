from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

import pytest

from einvoice import jobs
from einvoice.adapters.postgres.cache import PostgresCache
from einvoice.adapters.postgres.locks import PostgresLockService
from einvoice.adapters.postgres.reference import PostgresAuditLog, PostgresReferenceStore
from einvoice.cache import CachedResult
from einvoice.cli import main
from einvoice.tests._cli_helpers import _NORM, TAXONOMY

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool


def test_the_tier1_model_setting_is_documented() -> None:
    from einvoice import config

    assert "EINVOICE_TIER1_MODEL" in config.BY_NAME
    assert config.BY_NAME["EINVOICE_TIER1_MODEL"].default is None
    assert not config.BY_NAME["EINVOICE_TIER1_MODEL"].secret


def test_config_show_lists_the_tier1_model(capsys: pytest.CaptureFixture[str]) -> None:
    from einvoice.cli import main

    main(["config", "show"])

    assert "EINVOICE_TIER1_MODEL" in capsys.readouterr().out


def test_the_intake_rules_setting_is_documented_and_off_by_default() -> None:
    from einvoice import config

    assert config.BY_NAME["EINVOICE_INTAKE_RULES"].default is None
    assert not config.BY_NAME["EINVOICE_INTAKE_RULES"].secret


def test_config_show_lists_the_intake_rules(capsys: pytest.CaptureFixture[str]) -> None:
    main(["config", "show"])

    assert "EINVOICE_INTAKE_RULES" in capsys.readouterr().out


def test_config_show_prints_every_setting(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("EINVOICE_DSN", "postgresql://u:pw@db.internal:5432/einvoice")

    assert main(["config", "show"]) == 0

    out = capsys.readouterr().out
    assert "EINVOICE_DSN" in out
    assert "EINVOICE_NORMALIZATION" in out
    assert "EINVOICE_CACHE_MODE" in out


def test_config_show_hides_the_password_but_names_the_database(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("EINVOICE_DSN", "postgresql://u:pw@db.internal:5432/einvoice")

    main(["config", "show"])

    out = capsys.readouterr().out
    assert "pw" not in out
    assert "db.internal:5432/einvoice" in out


def test_config_show_needs_no_database(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["config", "show"]) == 0
    assert "(unset)" in capsys.readouterr().out


def test_config_with_no_subcommand_is_refused() -> None:
    with pytest.raises(SystemExit):
        main(["config"])


def test_config_show_never_touches_the_database(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("EINVOICE_DSN", "postgresql://u:pw@127.0.0.1:1/x?connect_timeout=1")

    assert main(["config", "show"]) == 0
    assert "127.0.0.1:1/x" in capsys.readouterr().out


POLICY = "profiles/example/thresholds/v1.yaml"


@pytest.mark.postgres
class TestReferenceDataCommands:
    @pytest.fixture(autouse=True)
    def _db(
        self, clean_db: ConnectionPool, postgres_dsn: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._pool = clean_db
        self._dsn = postgres_dsn
        monkeypatch.setenv("EINVOICE_DSN", postgres_dsn)
        monkeypatch.setenv("EINVOICE_ACTOR", "ana")

    def _store(self) -> PostgresReferenceStore:
        return PostgresReferenceStore(self._pool)

    def _warm_cache(self) -> None:
        PostgresCache(self._pool).put(
            "aceite",
            CachedResult(
                category="alimentos",
                confidence=0.95,
                source_tier="tier1",
                model_versions={"tier1": "stub-1"},
                taxonomy_version="v1",
                context_keys=(),
                context_fingerprint=None,
            ),
            normalization=_NORM,
        )

    def _cache_size(self) -> int:
        with self._pool.connection() as conn:
            return conn.execute("SELECT count(*) FROM classification_cache").fetchone()[0]  # type: ignore[index, no-any-return]

    def test_load_stores_a_version_without_promoting_it(self) -> None:
        assert main(["taxonomy", "load", "--file", TAXONOMY]) == 0

        assert self._store().current_taxonomy() is None

    def test_promote_makes_a_loaded_version_current(self) -> None:
        main(["taxonomy", "load", "--file", TAXONOMY])

        assert main(["taxonomy", "promote", "--version", "v1"]) == 0

        assert self._store().current_taxonomy().version == "v1"

    def test_loading_a_version_twice_is_refused_with_a_clean_message(self) -> None:
        main(["taxonomy", "load", "--file", TAXONOMY])

        with pytest.raises(SystemExit, match="already loaded"):
            main(["taxonomy", "load", "--file", TAXONOMY])

    def test_promoting_an_unloaded_version_is_refused_with_a_clean_message(self) -> None:
        with pytest.raises(SystemExit, match="unknown taxonomy version"):
            main(["taxonomy", "promote", "--version", "v9"])

    def test_the_promotion_is_attributed_to_the_actor(self) -> None:
        main(["taxonomy", "load", "--file", TAXONOMY])
        main(["taxonomy", "promote", "--version", "v1"])

        promotions = [c for c in self._store().changes() if c["action"] == "promote"]
        assert promotions[0]["actor"] == "ana"

    def test_taxonomy_promotion_invalidates_the_cache_in_full(self) -> None:
        main(["taxonomy", "load", "--file", TAXONOMY])
        self._warm_cache()

        main(["taxonomy", "promote", "--version", "v1"])

        assert self._cache_size() == 0

    def test_taxonomy_promotion_records_the_invalidation(self) -> None:
        main(["taxonomy", "load", "--file", TAXONOMY])
        self._warm_cache()

        main(["taxonomy", "promote", "--version", "v1"])

        (entry,) = list(PostgresAuditLog(self._pool).entries("cache_invalidation"))
        assert entry["rows_removed"] == 1
        assert entry["actor"] == "ana"
        assert "v1" in entry["reason"]
        assert entry["filter_summary"] == "all entries"

    def test_taxonomy_promotion_can_skip_the_invalidation(self) -> None:
        main(["taxonomy", "load", "--file", TAXONOMY])
        self._warm_cache()

        main(["taxonomy", "promote", "--version", "v1", "--no-cache-invalidation"])

        assert self._cache_size() == 1

    def test_threshold_policy_promotion_never_invalidates_the_cache(self) -> None:
        main(["threshold-policy", "load", "--file", POLICY])
        self._warm_cache()

        main(["threshold-policy", "promote", "--version", "v1"])

        assert self._cache_size() == 1

    def test_threshold_policy_promotion_makes_a_version_current(self) -> None:
        main(["threshold-policy", "load", "--file", POLICY])
        main(["threshold-policy", "promote", "--version", "v1"])

        assert self._store().current_threshold_policy().version == "v1"

    def test_promotion_refuses_rather_than_waiting_forever_when_the_lock_is_held(self) -> None:
        main(["taxonomy", "load", "--file", TAXONOMY])
        holder = PostgresLockService(self._pool)

        with (
            holder.acquire_shared(jobs.TAXONOMY_LOCK),
            pytest.raises(SystemExit, match="taxonomy"),
        ):
            main(["taxonomy", "promote", "--version", "v1", "--lock-timeout", "0"])

        assert self._store().current_taxonomy() is None

    def test_promotion_waits_for_an_in_flight_batch_to_drain(self) -> None:
        main(["taxonomy", "load", "--file", TAXONOMY])
        holder = PostgresLockService(self._pool)
        released = threading.Event()

        def hold_briefly() -> None:
            with holder.acquire_shared(jobs.TAXONOMY_LOCK):
                time.sleep(0.5)
            released.set()

        thread = threading.Thread(target=hold_briefly)
        thread.start()
        try:
            assert main(["taxonomy", "promote", "--version", "v1", "--lock-timeout", "10"]) == 0
        finally:
            thread.join(5.0)

        assert released.is_set(), "promotion completed before the holder released"
        assert self._store().current_taxonomy().version == "v1"

    def test_a_failed_promotion_leaves_a_cold_cache_rather_than_a_stale_one(self) -> None:
        self._warm_cache()

        with pytest.raises(SystemExit, match="unknown taxonomy version"):
            main(["taxonomy", "promote", "--version", "v9"])

        assert self._cache_size() == 0
        assert self._store().current_taxonomy() is None
