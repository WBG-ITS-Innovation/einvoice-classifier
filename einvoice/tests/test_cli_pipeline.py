from __future__ import annotations

import contextlib
import json
import signal
import threading
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from einvoice import cli, jobs
from einvoice.adapters.postgres.commands import PostgresCommandLog
from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.adapters.postgres.locks import PostgresLockService
from einvoice.adapters.postgres.metrics import PostgresMetricsStore
from einvoice.adapters.postgres.reference import PostgresAuditLog, PostgresReferenceStore
from einvoice.adapters.postgres.spend import PostgresSpendStore
from einvoice.cli import audit as cli_audit
from einvoice.cli import common as cli_common
from einvoice.cli import main
from einvoice.cli import pipeline as cli_pipeline
from einvoice.conformance.contracts import _result
from einvoice.llm.prompt import ARTICLES_MARKER
from einvoice.llm.provider import LlmReply, ProviderUnavailable, ScriptedProvider
from einvoice.llm.spend import Usage, utc_period
from einvoice.tests._cli_helpers import POLICY, TAXONOMY, _stub_tier3
from einvoice.types import Item, ItemState
from taxonomy.schema import Taxonomy, load_taxonomy

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool


def test_migrate_reports_a_clean_message_when_no_database_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EINVOICE_DSN", raising=False)

    with pytest.raises(SystemExit, match="no database configured"):
        main(["migrate"])


def test_ingest_reports_a_clean_message_when_no_database_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EINVOICE_DSN", raising=False)

    with pytest.raises(SystemExit, match="no database configured"):
        main(["ingest"])


def test_classify_reports_a_clean_message_when_no_database_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EINVOICE_DSN", raising=False)

    with pytest.raises(SystemExit, match="no database configured"):
        main(["classify", "--taxonomy", TAXONOMY, "--policy", POLICY])


def test_janitor_reports_a_clean_message_when_no_database_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EINVOICE_DSN", raising=False)

    with pytest.raises(SystemExit, match="no database configured"):
        main(["janitor"])


def test_output_rejects_an_unknown_sink(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cli_pipeline, "_connect", lambda dsn, **kw: contextlib.nullcontext(object())
    )
    monkeypatch.setattr(cli_audit, "_command_log", lambda dsn: (None, None))

    with pytest.raises(SystemExit, match=r"expected 'postgres'"):
        main(["output", "--dsn", "postgresql://unused", "--sink", "bogus"])


def test_output_rejects_the_file_sink(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cli_pipeline, "_connect", lambda dsn, **kw: contextlib.nullcontext(object())
    )
    monkeypatch.setattr(cli_audit, "_command_log", lambda dsn: (None, None))

    with pytest.raises(SystemExit, match=r"expected 'postgres'"):
        main(["output", "--dsn", "postgresql://unused", "--sink", "file:/tmp/x.csv"])


def test_worker_refuses_an_invalid_threshold_policy_before_touching_a_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EINVOICE_DSN", raising=False)
    policy = tmp_path / "policy.yaml"
    policy.write_text(
        Path(POLICY).read_text(encoding="utf-8").replace("tau1: 0.55", "tau1: 1.55", 1),
        encoding="utf-8",
    )

    with pytest.raises(
        SystemExit,
        match=r"^invalid threshold policy:\nband 'low': tau1 \(1\.55\) must be within \[0, 1\]$",
    ):
        main(["worker", "--no-tier3", "--policy", str(policy)])


def test_worker_refuses_an_unreadable_retention_window_before_touching_a_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EINVOICE_DSN", raising=False)
    monkeypatch.setenv("EINVOICE_RETENTION_LANDING_DAYS", "soon")

    with pytest.raises(
        SystemExit,
        match=r"^invalid retention configuration:\n"
        r"EINVOICE_RETENTION_LANDING_DAYS must be a whole number of days, got 'soon'$",
    ):
        main(["worker", "--no-tier3"])


def test_worker_refuses_an_inconsistent_retention_policy_before_touching_a_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EINVOICE_DSN", raising=False)
    monkeypatch.setenv("EINVOICE_RETENTION_OUTPUT_DAYS", "1")

    with pytest.raises(
        SystemExit,
        match=r"^invalid retention policy:\nclassified_items_output must be retained at least as "
        r"long as the longest item window",
    ):
        main(["worker", "--no-tier3"])


def test_a_chunk_bound_alarm_disables_every_later_guarded_purge_call(
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls = []

    def run_purge() -> jobs.PurgeReport:
        calls.append(1)
        raise jobs.PurgeChunkBoundExceeded(
            "purge target 'invoice_landing' did not drain within 3 chunks of 2"
        )

    pass_, tripped = cli._guarded_purge(run_purge, lambda report: None)

    with pytest.raises(jobs.PurgeChunkBoundExceeded):
        pass_()
    assert "purge integrity alarm" in capsys.readouterr().err
    assert tripped

    with pytest.raises(RuntimeError):
        pass_()
    assert len(calls) == 1, "a disabled guard must not call run_purge again"


def test_an_unrecorded_purge_disables_every_later_guarded_purge_call(
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls = []
    report = jobs.PurgeReport(run_id="r1", dry_run=False, targets=(), recorded=False)

    def run_purge() -> jobs.PurgeReport:
        calls.append(1)
        return report

    pass_, tripped = cli._guarded_purge(run_purge, lambda r: None)

    with pytest.raises(RuntimeError):
        pass_()
    assert "purge integrity alarm" in capsys.readouterr().err
    assert tripped

    with pytest.raises(RuntimeError):
        pass_()
    assert len(calls) == 1, "a disabled guard must not call run_purge again"


@pytest.mark.postgres
class TestIngestNormalization:
    @pytest.fixture(autouse=True)
    def _db(
        self, clean_db: ConnectionPool, postgres_dsn: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._pool = clean_db
        monkeypatch.setenv("EINVOICE_DSN", postgres_dsn)

    def _land(self, description: str) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO invoice_landing (invoice_id, line_no, description, line_value, currency)
                VALUES ('INV-1', 1, %s, 100, 'XTS')
                """,
                (description,),
            )
            conn.commit()

    def _normalized(self) -> str:
        with self._pool.connection() as conn:
            return conn.execute("SELECT normalized_description FROM invoice_items").fetchone()[0]  # type: ignore[index, no-any-return]

    def test_ingest_defaults_to_the_conservative_normalization(self) -> None:
        from einvoice.normalize import CONSERVATIVE

        self._land("ACEITE 500 ML")
        main(["ingest"])

        assert self._normalized() == CONSERVATIVE.apply("ACEITE 500 ML")

    def test_ingest_honours_the_normalization_flag(self) -> None:
        from einvoice.normalize import AGGRESSIVE

        self._land("ACEITE 500 ML")
        main(["ingest", "--normalization", "aggressive"])

        assert self._normalized() == AGGRESSIVE.apply("ACEITE 500 ML")

    def test_ingest_honours_the_normalization_environment_variable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from einvoice.normalize import AGGRESSIVE

        monkeypatch.setenv("EINVOICE_NORMALIZATION", "aggressive")
        self._land("ACEITE 500 ML")
        main(["ingest"])

        assert self._normalized() == AGGRESSIVE.apply("ACEITE 500 ML")

    def test_ingest_rejects_an_unknown_normalization(self) -> None:
        with pytest.raises(SystemExit, match=r"unknown normalization .bogus."):
            main(["ingest", "--normalization", "bogus"])


@pytest.mark.postgres
class TestCommandConcurrency:
    @pytest.fixture(autouse=True)
    def _db(
        self, clean_db: ConnectionPool, postgres_dsn: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._pool = clean_db
        monkeypatch.setenv("EINVOICE_DSN", postgres_dsn)

    def _land_one(self) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO invoice_landing (invoice_id, line_no, description, line_value, currency)
                VALUES ('INV-1', 1, 'ACEITE DE OLIVA', 100, 'XTS')
                """
            )
            conn.commit()

    def test_classify_refuses_while_a_promotion_holds_the_exclusive_lock(self) -> None:
        holder = PostgresLockService(self._pool)

        with (
            holder.acquire_exclusive(jobs.TAXONOMY_LOCK),
            pytest.raises(SystemExit, match="taxonomy"),
        ):
            main(["classify", "--lock-timeout", "0"])

    def test_two_classify_batches_do_not_exclude_each_other(self) -> None:
        holder = PostgresLockService(self._pool)

        with holder.acquire_shared(jobs.TAXONOMY_LOCK):
            assert main(["classify", "--lock-timeout", "0"]) == 0

    def test_tier3_run_refuses_while_a_promotion_holds_the_exclusive_lock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("einvoice.tier3.load_tier3", lambda *a, **k: _stub_tier3())
        holder = PostgresLockService(self._pool)

        with (
            holder.acquire_exclusive(jobs.TAXONOMY_LOCK),
            pytest.raises(SystemExit, match="taxonomy"),
        ):
            main(["tier3", "run", "--tier3-model", "unused", "--lock-timeout", "0"])

    def test_tier3_run_and_a_classify_batch_do_not_exclude_each_other(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("einvoice.tier3.load_tier3", lambda *a, **k: _stub_tier3())
        holder = PostgresLockService(self._pool)

        with holder.acquire_shared(jobs.TAXONOMY_LOCK):
            assert main(["tier3", "run", "--tier3-model", "unused", "--lock-timeout", "0"]) == 0

    def test_a_classify_batch_still_has_a_connection_to_work_with(self) -> None:
        self._land_one()
        main(["ingest"])

        assert main(["classify"]) == 0

        with self._pool.connection() as conn:
            (state,) = conn.execute("SELECT state FROM invoice_items").fetchone()  # type: ignore[misc]
        assert state != "PENDING"

    def test_migrate_refuses_while_another_migration_holds_the_lock(self) -> None:
        holder = PostgresLockService(self._pool)

        with (
            holder.acquire_exclusive(jobs.SCHEMA_LOCK),
            pytest.raises(SystemExit, match="schema-migration"),
        ):
            main(["migrate", "--lock-timeout", "0"])


@pytest.mark.postgres
class TestWorkerCommand:
    @pytest.fixture(autouse=True)
    def _db(
        self,
        clean_db: ConnectionPool,
        postgres_dsn: str,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        self.pool = clean_db
        self.heartbeat = tmp_path / "heartbeat"
        monkeypatch.setenv("EINVOICE_DSN", postgres_dsn)
        monkeypatch.setenv("EINVOICE_ACTOR", "worker-test")

    def _land(self, rows: Iterable[tuple[str, int | None]]) -> None:
        with self.pool.connection() as conn:
            for invoice_id, value in rows:
                conn.execute(
                    "INSERT INTO invoice_landing (invoice_id, line_no, description, line_value, currency) "
                    "VALUES (%s, 1, 'ACEITE DE OLIVA', %s, 'XTS')",
                    (invoice_id, value),
                )
            conn.commit()

    def _once(self, *extra: str) -> int:
        return main(
            [
                "worker",
                "--once",
                "--heartbeat",
                str(self.heartbeat),
                "--tier1-confidence",
                "0.0,0.05",
                "--tier2-confidence",
                "0.0,0.05",
                *extra,
            ]
        )

    def test_one_pass_takes_a_landed_row_to_published(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._land([("INV-1", 100)])
        monkeypatch.setattr("einvoice.tier3.load_tier3", lambda *a, **k: _stub_tier3())

        assert self._once("--tier3-model", "unused") == 0

        store = PostgresItemStore(self.pool)
        result = store.get_result("INV-1", 1)
        assert result.state is ItemState.DONE
        assert store.unexported(1).results == []

        runs = {(r["command"], r["trigger"]) for r in PostgresCommandLog(self.pool).runs()}
        assert {
            ("ingest", "worker"),
            ("classify", "worker"),
            ("tier3 run", "worker"),
            ("output", "worker"),
        } <= runs
        [own] = list(PostgresCommandLog(self.pool).runs("worker"))
        assert own["exit_status"] == 0
        assert self.heartbeat.exists()

    def test_the_first_start_promotes_the_bundled_reference_data(self) -> None:
        assert self._once("--no-tier3") == 0
        reference = PostgresReferenceStore(self.pool)
        assert reference.current_taxonomy().version == "v1"
        assert reference.current_threshold_policy().version == "v1"

    def test_a_second_start_leaves_a_current_version_alone(self) -> None:
        reference = PostgresReferenceStore(self.pool)
        from taxonomy.schema import load_taxonomy

        taxonomy = load_taxonomy("profiles/example/taxonomy/v1.yaml")
        older = Taxonomy(version="v0", categories=taxonomy.categories)
        reference.load_taxonomy(older, actor="ana")
        reference.promote_taxonomy("v0", actor="ana")

        assert self._once("--no-tier3") == 0
        assert reference.current_taxonomy().version == "v0"

    def test_a_start_with_both_versions_current_promotes_and_prints_nothing(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert self._once("--no-tier3") == 0
        first = capsys.readouterr().out
        assert "promoted taxonomy v1 (nothing was current)\n" in first
        assert "promoted threshold policy v1 (nothing was current)\n" in first

        assert self._once("--no-tier3") == 0

        assert "promoted" not in capsys.readouterr().out

    def test_each_migration_the_start_applies_is_printed(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(
            cli_pipeline,
            "_apply_migrations_locked",
            lambda pool, timeout: ["0001_first.sql", "0002_second.sql"],
        )

        assert self._once("--no-tier3") == 0

        assert "applied 0001_first.sql\napplied 0002_second.sql\n" in capsys.readouterr().out

    def test_one_pass_harvests_a_pending_review(self) -> None:
        from datetime import datetime

        store = PostgresItemStore(self.pool)
        store.insert_items([Item(invoice_id="INV-1", line_no=1, description="cafe molido")])
        [item] = store.claim_pending(1)
        store.record_result(_result(item, state=ItemState.LOW_CONFIDENCE))
        assert store.record_review("INV-1", 1, category="alimentos", by="ana", at=datetime.now(UTC))

        assert self._once("--no-tier3") == 0

        assert not store.has_pending_reviews()
        [run] = list(PostgresCommandLog(self.pool).runs("review harvest"))
        assert (run["trigger"], run["exit_status"]) == ("worker", 0)

    def test_without_a_tier3_model_deferred_items_wait(self) -> None:
        self._land([("INV-1", 100)])
        assert self._once("--no-tier3") == 0
        assert PostgresItemStore(self.pool).get_result("INV-1", 1).state is ItemState.AWAITING_TIER3
        assert "tier3 run" not in {r["command"] for r in PostgresCommandLog(self.pool).runs()}

    def test_an_unconfigured_tier3_is_not_drained_by_the_placeholder(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("EINVOICE_TIER3_MODEL", raising=False)
        self._land([("INV-1", 100)])

        assert self._once() == 0

        assert PostgresItemStore(self.pool).get_result("INV-1", 1).state is ItemState.AWAITING_TIER3
        assert "tier3 run" not in {r["command"] for r in PostgresCommandLog(self.pool).runs()}

    def test_a_promotion_in_flight_makes_the_pass_wait_not_fail(self) -> None:
        self._land([("INV-1", 100)])
        holder = PostgresLockService(self.pool)
        release = threading.Event()

        def hold() -> None:
            with holder.acquire_exclusive(jobs.TAXONOMY_LOCK):
                release.wait(5)

        thread = threading.Thread(target=hold)
        thread.start()
        time.sleep(0.5)
        threading.Timer(1.0, release.set).start()
        try:
            assert self._once("--no-tier3", "--lock-timeout", "10") == 0
        finally:
            release.set()
            thread.join()
        assert PostgresItemStore(self.pool).get_result("INV-1", 1).state is ItemState.AWAITING_TIER3

    def test_signal_handlers_are_restored_once_the_loop_exits(self) -> None:
        before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}

        assert self._once("--no-tier3") == 0

        after = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        assert after == before

    def test_a_purge_integrity_alarm_is_recorded_as_a_failure_not_a_warning(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def boom(*args: object, **kwargs: object) -> None:
            raise jobs.PurgeChunkBoundExceeded(
                "purge target 'invoice_landing' did not drain within 3 chunks of 2"
            )

        monkeypatch.setattr(jobs, "purge_once", boom)

        assert self._once("--no-tier3") == 1

        assert "purge integrity alarm" in capsys.readouterr().err
        [run] = list(PostgresCommandLog(self.pool).runs("purge"))
        assert run["exit_status"] != 0

    def test_the_harvest_chore_guards_against_a_none_current_taxonomy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from datetime import datetime

        store = PostgresItemStore(self.pool)
        store.insert_items([Item(invoice_id="INV-1", line_no=1, description="cafe molido")])
        [item] = store.claim_pending(1)
        store.record_result(_result(item, state=ItemState.LOW_CONFIDENCE))
        assert store.record_review("INV-1", 1, category="alimentos", by="ana", at=datetime.now(UTC))
        assert store.has_pending_reviews()

        monkeypatch.setattr(PostgresReferenceStore, "current_taxonomy", lambda self: None)

        with pytest.raises(SystemExit, match="no taxonomy is active"):
            self._once("--no-tier3")


INTAKE_RULES = "profiles/example/intake_rules/v1.yaml"


TEMPLATE = "Cargo por servicio mensual 000001234567890 Fecha:2026/03/11"


@pytest.mark.postgres
class TestIntakeRulesCommands:
    @pytest.fixture(autouse=True)
    def _db(
        self,
        clean_db: ConnectionPool,
        postgres_dsn: str,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        self.pool = clean_db
        self.heartbeat = tmp_path / "heartbeat"
        monkeypatch.setenv("EINVOICE_DSN", postgres_dsn)
        monkeypatch.setenv("EINVOICE_ACTOR", "intake-test")
        monkeypatch.delenv("EINVOICE_INTAKE_RULES", raising=False)

    def _land(self) -> None:
        with self.pool.connection() as conn:
            for invoice_id, description in (("INV-1", TEMPLATE), ("INV-2", "ACEITE DE OLIVA")):
                conn.execute(
                    "INSERT INTO invoice_landing (invoice_id, line_no, description, line_value, currency) "
                    "VALUES (%s, 1, %s, 100, 'XTS')",
                    (invoice_id, description),
                )
            conn.commit()

    def _assert_the_template_was_labelled_by_rule(self) -> None:
        store = PostgresItemStore(self.pool)
        template = store.get_result("INV-1", 1)
        assert template.state is ItemState.DONE
        assert template.final_source == "intake_rule"
        assert template.final_category == "servicios_financieros_y_de_seguros"
        assert template.final_confidence == 1.0
        assert store.predictions("INV-1", 1) == []
        assert store.get_result("INV-2", 1).final_source != "intake_rule"
        with self.pool.connection() as conn:
            assert conn.execute("SELECT count(*) FROM classification_cache").fetchone()[0] <= 1  # type: ignore[index]
        funnel = {row.source: row.items for row in PostgresMetricsStore(self.pool).funnel()}
        assert funnel["intake_rule"] == 1

    def test_classify_labels_a_template_by_rule(self) -> None:
        self._land()
        main(["ingest"])

        assert main(["classify", "--no-tier3", "--intake-rules", INTAKE_RULES]) == 0

        self._assert_the_template_was_labelled_by_rule()

    def test_the_worker_labels_a_template_by_rule(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("EINVOICE_INTAKE_RULES", INTAKE_RULES)
        self._land()

        assert main(["worker", "--once", "--heartbeat", str(self.heartbeat), "--no-tier3"]) == 0

        self._assert_the_template_was_labelled_by_rule()

    def test_classify_without_rules_sends_a_template_to_the_tiers(self) -> None:
        self._land()
        main(["ingest"])

        assert main(["classify", "--no-tier3"]) == 0

        assert PostgresItemStore(self.pool).get_result("INV-1", 1).final_source != "intake_rule"


LLM_SETTINGS = {
    "EINVOICE_TIER3_LLM_PROVIDER": "foundry",
    "EINVOICE_TIER3_LLM_ENDPOINT": "https://example.invalid/anthropic/",
    "EINVOICE_TIER3_LLM_API_KEY": "not-a-real-key",
    "EINVOICE_TIER3_LLM_PRICES": "1,5,0.1,1.25",
    "EINVOICE_TIER3_LLM_MONTHLY_CAP_USD": "10",
}


class _Spun(BaseException): ...


@pytest.mark.postgres
class TestLlmTier3Worker:
    @pytest.fixture(autouse=True)
    def _db(
        self,
        clean_db: ConnectionPool,
        postgres_dsn: str,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        self.pool = clean_db
        self.heartbeat = tmp_path / "heartbeat"
        monkeypatch.setenv("EINVOICE_DSN", postgres_dsn)
        monkeypatch.setenv("EINVOICE_ACTOR", "worker-test")
        monkeypatch.delenv("EINVOICE_TIER3_MODEL", raising=False)
        for name, value in LLM_SETTINGS.items():
            monkeypatch.setenv(name, value)
        with self.pool.connection() as conn:
            conn.execute(
                "INSERT INTO invoice_landing (invoice_id, line_no, description, line_value, currency) "
                "VALUES ('INV-1', 1, 'TORNILLO INVENTADO DE PRUEBA', 100, 'XTS')"
            )
            conn.commit()

    def _provide(
        self, monkeypatch: pytest.MonkeyPatch, replies: Callable[[str, str], LlmReply | Exception]
    ) -> ScriptedProvider:
        provider = ScriptedProvider(replies, name="foundry", model="claude-test-model")
        monkeypatch.setattr(cli_common, "_llm_provider", lambda resolved: provider)
        return provider

    def _once(self, *extra: str) -> int:
        return main(
            [
                "worker",
                "--once",
                "--heartbeat",
                str(self.heartbeat),
                "--tier1-confidence",
                "0.0,0.05",
                "--tier2-confidence",
                "0.0,0.05",
                *extra,
            ]
        )

    def test_the_worker_drains_awaiting_tier3_through_the_llm_tier(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = PostgresItemStore(self.pool)
        codes = {
            c.id: c.source_code
            for c in load_taxonomy("profiles/example/taxonomy/v1.yaml").categories
        }

        def agree_with_tier1(system: str, user: str) -> LlmReply:
            [tier1] = [
                p["predictions"] for p in store.predictions("INV-1", 1) if p["tier"] == "tier1"
            ]
            lines = user.partition(ARTICLES_MARKER)[2].strip().splitlines()
            answers = [
                {"item": i, "code": codes[tier1[0].category]} for i in range(1, len(lines) + 1)
            ]
            return LlmReply(json.dumps({"answers": answers}), Usage(1000, 50), "end_turn")

        provider = self._provide(monkeypatch, agree_with_tier1)

        assert self._once() == 0

        assert len(provider.calls) == 1
        result = store.get_result("INV-1", 1)
        assert result.state is not ItemState.AWAITING_TIER3
        tier1 = result.tier_predictions["tier1"][0]
        assert result.tier_predictions["tier3"][0].confidence == tier1.confidence > 0.0
        assert [p["tier"] for p in store.predictions("INV-1", 1)].count("tier1") == 1
        assert result.model_versions["tier3"].startswith("llm-foundry-claude-test-model-")
        spent = PostgresSpendStore(self.pool).spent(utc_period(datetime.now(UTC)))
        assert spent > 0

    def test_an_unavailable_llm_tier_leaves_the_backlog_and_lets_the_worker_sleep(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = []

        def outage(system: str, user: str) -> LlmReply | Exception:
            calls.append(1)
            if len(calls) > 10:
                raise _Spun(f"the tier was asked {len(calls)} times without the loop going idle")
            return ProviderUnavailable("the Foundry deployment answered 503 after 9 attempts")

        self._provide(monkeypatch, outage)

        assert self._once() == 0

        store = PostgresItemStore(self.pool)
        assert store.get_result("INV-1", 1).state is ItemState.AWAITING_TIER3
        entries = list(PostgresAuditLog(self.pool).entries("tier3_run"))
        assert len(entries) == len(calls) <= 3
        assert {e["exit_reason"] for e in entries} == {"unavailable"}
        assert {e["unavailable"] for e in entries} == {
            "the Foundry deployment answered 503 after 9 attempts"
        }
        assert store.find_stuck(timedelta(seconds=-1)) == []

    def test_tier3_run_reports_an_outage_and_exits_non_zero(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["ingest"]) == 0
        assert (
            main(
                [
                    "classify",
                    "--no-tier3",
                    "--tier1-confidence",
                    "0.0,0.05",
                    "--tier2-confidence",
                    "0.0,0.05",
                ]
            )
            == 0
        )
        self._provide(
            monkeypatch, lambda system, user: ProviderUnavailable("throttled past retries")
        )

        assert main(["tier3", "run"]) == 1

        assert "tier 3 unavailable: throttled past retries" in capsys.readouterr().err
        assert PostgresItemStore(self.pool).get_result("INV-1", 1).state is ItemState.AWAITING_TIER3
