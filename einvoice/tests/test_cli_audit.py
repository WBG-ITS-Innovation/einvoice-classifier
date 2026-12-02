from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg
import pytest

from einvoice import cli
from einvoice import config as config_module
from einvoice.adapters.postgres.commands import PostgresCommandLog
from einvoice.cli import audit as cli_audit
from einvoice.cli import main

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool


class _FailingFinishLog:
    def start(
        self,
        command: str,
        *,
        arguments: object,
        actor: str | None,
        trigger: str,
        image_tag: str | None = None,
    ) -> str:
        return "1"

    def finish(self, handle: str, *, exit_status: int, error_message: str | None = None) -> None:
        raise RuntimeError("connection dropped")


class _NoopPool:
    def close(self) -> None:
        pass


def _run_audited_with_failing_finish(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[argparse.Namespace], int]
) -> int:
    monkeypatch.setenv("EINVOICE_DSN", "postgresql://u:pw@127.0.0.1:1/x")
    monkeypatch.setattr(cli_audit, "_command_log", lambda dsn: (_FailingFinishLog(), _NoopPool()))
    args = argparse.Namespace(command="classify", dsn=None)
    return cli.run_audited(args, handler)


def test_a_failed_audit_write_does_not_replace_the_command_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def handler(args: argparse.Namespace) -> int:
        raise SystemExit("invalid threshold policy")

    with pytest.raises(SystemExit, match="invalid threshold policy"):
        _run_audited_with_failing_finish(monkeypatch, handler)

    assert "connection dropped" in capsys.readouterr().err


def test_a_failed_audit_write_does_not_turn_success_into_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def handler(args: argparse.Namespace) -> int:
        return 0

    status = _run_audited_with_failing_finish(monkeypatch, handler)

    assert status == 0
    assert "connection dropped" in capsys.readouterr().err


class _FailingStartLog:
    def start(
        self,
        command: str,
        *,
        arguments: object,
        actor: str | None,
        trigger: str,
        image_tag: str | None = None,
    ) -> str:
        raise psycopg.OperationalError("connection dropped")

    def finish(self, handle: str, *, exit_status: int, error_message: str | None = None) -> None:
        raise AssertionError("finish must not be called: start never produced a handle")


def test_a_failed_audit_start_still_runs_the_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("EINVOICE_DSN", "postgresql://u:pw@127.0.0.1:1/x")
    monkeypatch.setattr(cli_audit, "_command_log", lambda dsn: (_FailingStartLog(), _NoopPool()))
    args = argparse.Namespace(command="classify", dsn=None)

    status = cli.run_audited(args, lambda args: 0)

    assert status == 0
    assert "connection dropped" in capsys.readouterr().err


class _RecordingLog:
    def __init__(self) -> None:
        self.error_message: Any = "unset"

    def start(
        self,
        command: str,
        *,
        arguments: object,
        actor: str | None,
        trigger: str,
        image_tag: str | None = None,
    ) -> str:
        return "1"

    def finish(self, handle: str, *, exit_status: int, error_message: str | None = None) -> None:
        self.error_message = error_message


def test_an_exception_message_is_scrubbed_of_the_dsn_password_before_recording(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn = "postgresql://u:s3cret@127.0.0.1:1/x"
    monkeypatch.setenv("EINVOICE_DSN", dsn)
    log = _RecordingLog()
    monkeypatch.setattr(cli_audit, "_command_log", lambda dsn: (log, _NoopPool()))
    args = argparse.Namespace(command="classify", dsn=None)

    def handler(args: argparse.Namespace) -> int:
        raise RuntimeError(f"could not connect to {dsn}")

    with pytest.raises(RuntimeError):
        cli.run_audited(args, handler)

    assert "s3cret" not in log.error_message
    assert "***" in log.error_message


@pytest.mark.postgres
class TestCommandAuditing:
    @pytest.fixture(autouse=True)
    def _db(
        self, clean_db: ConnectionPool, postgres_dsn: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._pool = clean_db
        self._dsn = postgres_dsn
        monkeypatch.setenv("EINVOICE_DSN", postgres_dsn)

    def _runs(self) -> list[Mapping[str, Any]]:
        return list(PostgresCommandLog(self._pool).runs())

    def test_a_command_is_recorded_with_its_outcome(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("EINVOICE_ACTOR", "ana")
        monkeypatch.setenv("EINVOICE_IMAGE_TAG", "einvoice:1.2.3")

        assert main(["janitor"]) == 0

        (run,) = self._runs()
        assert run["command"] == "janitor"
        assert run["actor"] == "ana"
        assert run["trigger"] == "human"
        assert run["image_tag"] == "einvoice:1.2.3"
        assert run["exit_status"] == 0
        assert run["finished_at"] is not None
        assert run["error_message"] is None

    def test_a_scheduled_run_is_distinguishable_from_a_human_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EINVOICE_TRIGGER", "scheduler")

        main(["janitor"])

        assert self._runs()[0]["trigger"] == "scheduler"

    def test_an_unrecognised_trigger_is_refused_before_anything_runs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EINVOICE_TRIGGER", "cron")

        with pytest.raises(SystemExit, match="EINVOICE_TRIGGER"):
            main(["janitor"])

        assert self._runs() == []

    def test_the_recorded_arguments_carry_no_password(self) -> None:
        main(["janitor", "--dsn", self._dsn, "--max-retries", "5"])

        (run,) = self._runs()
        assert run["arguments"]["max_retries"] == 5
        assert run["arguments"]["dsn"] == config_module.redact("EINVOICE_DSN", self._dsn)
        assert ":***@" in run["arguments"]["dsn"]

    def test_a_refusal_records_a_non_zero_exit_and_its_message(self, tmp_path: Path) -> None:
        bad_policy = tmp_path / "policy.yaml"
        bad_policy.write_text(
            "version: bad\ncurrency: XTS\nunknown_value_band: nope\nbands: []\n",
            encoding="utf-8",
        )

        with pytest.raises(SystemExit):
            main(["classify", "--policy", str(bad_policy)])

        (run,) = self._runs()
        assert run["command"] == "classify"
        assert run["exit_status"] == 1
        assert "invalid threshold policy" in run["error_message"]

    def test_an_unexpected_exception_records_the_run_and_re_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            main(["classify", "--taxonomy", "no/such/taxonomy.yaml"])

        (run,) = self._runs()
        assert run["exit_status"] == 1
        assert run["error_message"].startswith("FileNotFoundError")

    def test_the_recorded_arguments_survive_a_json_round_trip(self) -> None:
        main(["janitor", "--tier12-after-seconds", "60"])

        assert self._runs()[0]["arguments"]["tier12_after_seconds"] == 60.0

    def test_the_first_migrate_against_an_empty_database_is_not_audited(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with self._pool.connection() as conn:
            conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
            conn.commit()

        assert main(["migrate"]) == 0
        assert self._runs() == []
        assert "command_runs" in capsys.readouterr().err

        assert main(["migrate"]) == 0
        (run,) = self._runs()
        assert run["command"] == "migrate"
        assert run["exit_status"] == 0
