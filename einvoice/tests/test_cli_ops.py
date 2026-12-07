from __future__ import annotations

import contextlib
import dataclasses
import threading
import time
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from einvoice import cli, jobs
from einvoice.adapters.postgres.cache import PostgresCache
from einvoice.adapters.postgres.commands import PostgresCommandLog
from einvoice.adapters.postgres.locks import PostgresLockService
from einvoice.adapters.postgres.reference import PostgresAuditLog
from einvoice.cache import CachedResult
from einvoice.cli import audit as cli_audit
from einvoice.cli import main, render_report
from einvoice.cli import ops as cli_ops
from einvoice.metrics import (
    BacklogPoint,
    BandOutcome,
    CacheAdmission,
    FunnelRow,
    LlmSpend,
    StateCount,
    TierEscalation,
)
from einvoice.tests._cli_helpers import _NORM, TAXONOMY

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool


class _StubMetrics:
    def __init__(
        self,
        *,
        funnel: Iterable[FunnelRow],
        states: Iterable[StateCount],
        tier_escalation: Iterable[TierEscalation],
        band_outcomes: Iterable[BandOutcome],
        cache_admission: CacheAdmission | None,
        backlog_trend: Iterable[BacklogPoint],
        category_counts: Iterable[Any],
        confidence_bins: Iterable[Any],
        drift_escalation: Iterable[TierEscalation],
        llm_spend: LlmSpend | None,
    ) -> None:
        self._funnel = funnel
        self._states = states
        self._tier_escalation = tier_escalation
        self._band_outcomes = band_outcomes
        self._cache_admission = cache_admission
        self._backlog_trend = backlog_trend
        self._category_counts = category_counts
        self._confidence_bins = confidence_bins
        self._drift_escalation = drift_escalation
        self._llm_spend = llm_spend
        self.since_seen: list[datetime | None] = []
        self.drift_windows: list[tuple[datetime | None, datetime]] = []
        self.spend_periods: list[str] = []

    def _record(self, since: datetime | None) -> None:
        self.since_seen.append(since)

    def funnel(self, since: datetime | None = None) -> list[FunnelRow]:
        self._record(since)
        return list(self._funnel)

    def states(self, since: datetime | None = None) -> list[StateCount]:
        self._record(since)
        return list(self._states)

    def tier_escalation(
        self, since: datetime | None = None, until: datetime | None = None
    ) -> list[TierEscalation]:
        if until is not None:
            self.drift_windows.append((since, until))
            return list(self._drift_escalation)
        self._record(since)
        return list(self._tier_escalation)

    def category_counts(self, start: datetime, end: datetime) -> list[Any]:
        self.drift_windows.append((start, end))
        return list(self._category_counts)

    def confidence_bins(self, start: datetime, end: datetime) -> list[Any]:
        self.drift_windows.append((start, end))
        return list(self._confidence_bins)

    def band_outcomes(self, since: datetime | None = None) -> list[BandOutcome]:
        self._record(since)
        return list(self._band_outcomes)

    def cache_admission(self, since: datetime | None = None) -> CacheAdmission:
        self._record(since)
        if self._cache_admission is None:
            return CacheAdmission(
                lookups=0, hits=0, admitted=0, rejected_weak=0, rejected_context=0
            )
        return self._cache_admission

    def backlog_trend(self, since: datetime | None = None) -> list[BacklogPoint]:
        self._record(since)
        return list(self._backlog_trend)

    def llm_spend(self, period: str) -> LlmSpend | None:
        self.spend_periods.append(period)
        return self._llm_spend


def _stub_metrics(
    *,
    funnel: Iterable[FunnelRow] = (),
    states: Iterable[StateCount] = (),
    tier_escalation: Iterable[TierEscalation] = (),
    band_outcomes: Iterable[BandOutcome] = (),
    cache_admission: CacheAdmission | None = None,
    backlog_trend: Iterable[BacklogPoint] = (),
    category_counts: Iterable[Any] = (),
    confidence_bins: Iterable[Any] = (),
    drift_escalation: Iterable[TierEscalation] = (),
    llm_spend: LlmSpend | None = None,
) -> Any:
    return _StubMetrics(
        funnel=funnel,
        states=states,
        tier_escalation=tier_escalation,
        band_outcomes=band_outcomes,
        cache_admission=cache_admission,
        backlog_trend=backlog_trend,
        category_counts=category_counts,
        confidence_bins=confidence_bins,
        drift_escalation=drift_escalation,
        llm_spend=llm_spend,
    )


def _populated_metrics(**overrides: Any) -> Any:
    defaults: dict[str, Any] = {
        "funnel": [
            FunnelRow(source="cache", items=8, share=0.8),
            FunnelRow(source="tier1", items=2, share=0.2),
        ],
        "states": [StateCount(state="DONE", items=10)],
        "tier_escalation": [TierEscalation(tier="tier1", reached=2, escalated=1)],
        "band_outcomes": [BandOutcome(band_id="low", state="DONE", items=10)],
        "cache_admission": CacheAdmission(
            lookups=10, hits=9, admitted=8, rejected_weak=1, rejected_context=0
        ),
        "backlog_trend": [
            BacklogPoint(at=datetime(2026, 8, 24, 9, 30, tzinfo=UTC), awaiting_tier3=4)
        ],
    }
    defaults.update(overrides)
    return _stub_metrics(**defaults)


def _offline(monkeypatch: pytest.MonkeyPatch, metrics: Any = None) -> None:
    monkeypatch.setattr(cli_audit, "_command_log", lambda dsn: (None, None))
    if metrics is not None:
        monkeypatch.setattr(cli_ops, "_connect", lambda dsn, **kw: contextlib.nullcontext(None))
        monkeypatch.setattr(cli_ops, "PostgresMetricsStore", lambda pool: metrics)


def test_report_renders_every_section_it_can_answer(capsys: pytest.CaptureFixture[str]) -> None:
    metrics = _populated_metrics(backlog_trend=[])

    assert render_report(metrics, since=None) == 0

    out = capsys.readouterr().out
    assert "cache" in out and "80.0%" in out
    assert "tier1" in out and "50.0%" in out
    assert "no backlog snapshots recorded" in out


def test_report_shows_this_month_s_spend_against_the_cap(
    capsys: pytest.CaptureFixture[str],
) -> None:
    metrics = _stub_metrics(llm_spend=LlmSpend(spent_usd=12.5, reserved_usd=2.5))
    now = datetime(2026, 11, 13, 12, 0, tzinfo=UTC)

    assert render_report(metrics, since=None, now=now, spend_cap_usd=50.0) == 0

    out = capsys.readouterr().out
    assert metrics.spend_periods == ["2026-11"]
    assert "tier 3 spend" in out
    assert "2026-11" in out
    assert "spent 12.50 USD" in out
    assert "reserved 2.50 USD" in out
    assert "cap 50.00 USD" in out
    assert "35.00 USD left" in out


def test_report_says_so_when_the_spend_has_no_cap_to_compare_to(
    capsys: pytest.CaptureFixture[str],
) -> None:
    metrics = _stub_metrics(llm_spend=LlmSpend(spent_usd=1.0, reserved_usd=0.0))

    assert render_report(metrics, since=None) == 0

    out = capsys.readouterr().out
    assert "spent 1.00 USD" in out
    assert "cap not set" in out


def test_report_omits_spend_when_no_llm_tier_ran(capsys: pytest.CaptureFixture[str]) -> None:
    metrics = _stub_metrics(llm_spend=None)

    assert render_report(metrics, since=None, spend_cap_usd=50.0) == 0

    assert "spend" not in capsys.readouterr().out


def test_report_command_fills_the_spend_cap_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    metrics = _stub_metrics(llm_spend=LlmSpend(spent_usd=3.0, reserved_usd=0.0))
    _offline(monkeypatch, metrics)
    monkeypatch.setenv("EINVOICE_TIER3_LLM_MONTHLY_CAP_USD", "10")

    assert main(["report", "--dsn", "postgresql://x/y"]) == 0

    assert "cap 10.00 USD" in capsys.readouterr().out


def test_report_command_refuses_a_spend_cap_that_is_not_positive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _offline(monkeypatch, _stub_metrics())
    monkeypatch.setenv("EINVOICE_TIER3_LLM_MONTHLY_CAP_USD", "-4")

    with pytest.raises(
        SystemExit, match=r"EINVOICE_TIER3_LLM_MONTHLY_CAP_USD .* must be a positive amount"
    ):
        main(["report", "--dsn", "postgresql://x/y"])


def test_report_names_every_empty_section_rather_than_printing_nothing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty = _stub_metrics()

    assert render_report(empty, since=None) == 0

    out = capsys.readouterr().out
    for line in (
        "no finished items in the window",
        "no items in the window",
        "no tier predictions recorded",
        "no banded items in the window",
        "no cache lookups recorded",
        "no backlog snapshots recorded",
    ):
        assert line in out


def test_report_declines_to_print_an_admission_rate_with_no_lookups(
    capsys: pytest.CaptureFixture[str],
) -> None:
    metrics = _populated_metrics(
        cache_admission=CacheAdmission(
            lookups=0, hits=0, admitted=0, rejected_weak=0, rejected_context=0
        )
    )

    assert render_report(metrics, since=None) == 0

    cache_section = capsys.readouterr().out.split("\ncache\n")[1].split("\n\n")[0]
    assert "no cache lookups recorded" in cache_section
    assert "%" not in cache_section


def test_report_says_what_the_funnel_shares_are_a_share_of(
    capsys: pytest.CaptureFixture[str],
) -> None:
    metrics = _populated_metrics(
        funnel=[FunnelRow(source="numeric_fallback", items=2, share=1.0)],
        states=[
            StateCount(state="AWAITING_TIER3", items=10),
            StateCount(state="UNCLASSIFIABLE_NUMERIC", items=2),
        ],
    )

    assert render_report(metrics, since=None) == 0

    heading = capsys.readouterr().out.splitlines()[0]
    assert "share of items that reached one" in heading


def test_report_shows_cache_hits_beside_admissions(capsys: pytest.CaptureFixture[str]) -> None:
    metrics = _populated_metrics(
        cache_admission=CacheAdmission(
            lookups=5, hits=0, admitted=0, rejected_weak=0, rejected_context=0
        )
    )

    assert render_report(metrics, since=None) == 0

    cache_section = capsys.readouterr().out.split("\ncache\n")[1].split("\n\n")[0]
    assert "lookups 5" in cache_section
    assert "hits 0" in cache_section


def test_report_shows_only_the_most_recent_backlog_points(
    capsys: pytest.CaptureFixture[str],
) -> None:
    trend = [
        BacklogPoint(at=datetime(2026, 8, 24, hour, 0, tzinfo=UTC), awaiting_tier3=hour)
        for hour in range(14)
    ]
    metrics = _populated_metrics(backlog_trend=trend)

    assert render_report(metrics, since=None) == 0

    out = capsys.readouterr().out
    assert "2026-08-24 00:00" not in out
    assert "2026-08-24 03:00" not in out
    assert "2026-08-24 04:00" in out
    assert "2026-08-24 13:00" in out


def test_report_resolves_an_aware_window_from_since_hours(monkeypatch: pytest.MonkeyPatch) -> None:
    metrics = _stub_metrics()
    _offline(monkeypatch, metrics)

    assert main(["report", "--dsn", "postgresql://unused", "--since-hours", "6"]) == 0

    windows = set(metrics.since_seen)
    assert len(windows) == 1
    since = windows.pop()
    assert since.tzinfo is not None
    elapsed = datetime.now(UTC) - since
    assert timedelta(hours=5, minutes=59) < elapsed < timedelta(hours=6, minutes=1)


def test_report_covers_all_of_history_when_no_window_is_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = _stub_metrics()
    _offline(monkeypatch, metrics)

    assert main(["report", "--dsn", "postgresql://unused"]) == 0

    assert set(metrics.since_seen) == {None}


def test_report_rejects_a_negative_window(monkeypatch: pytest.MonkeyPatch) -> None:
    _offline(monkeypatch)

    with pytest.raises(SystemExit, match="--since-hours must not be negative"):
        main(["report", "--dsn", "postgresql://unused", "--since-hours", "-1"])


def test_report_reports_a_clean_message_when_no_database_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EINVOICE_DSN", raising=False)

    with pytest.raises(SystemExit, match="no database configured"):
        main(["report"])


def test_report_is_audited_like_every_other_database_command() -> None:
    assert "report" in cli.HANDLERS
    assert "report" not in cli.UNAUDITED_COMMANDS


def test_report_shows_each_drift_signal_against_its_own_window(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from einvoice.drift import DriftSettings
    from einvoice.metrics import CategoryCount, ConfidenceBin

    now = datetime(2026, 11, 2, 12, tzinfo=UTC)
    metrics = _stub_metrics(
        category_counts=[CategoryCount("alimentos", 10)],
        confidence_bins=[ConfidenceBin("tier1", 8, 10, 8.5)],
        drift_escalation=[TierEscalation("tier1", 10, 3)],
    )

    assert (
        render_report(metrics, since=None, now=now, drift_settings=DriftSettings(min_items=1)) == 0
    )

    out = capsys.readouterr().out
    assert "drift (the last 7 days against the 4 weeks before, whatever the window)" in out
    assert "Category mix" in out and "divergence 0.000 (fires at 0.050)" in out
    assert "Tier 1 confidence" in out and "mean 0.850 against 0.850" in out
    assert "Tier 1 escalation" in out and "rate 30.0% against 30.0%" in out
    assert "fired" not in out
    assert {end for _, end in metrics.drift_windows} == {now, now - timedelta(days=7)}


def test_report_says_a_drift_signal_was_not_measured_below_the_floor(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from einvoice.metrics import CategoryCount

    metrics = _stub_metrics(category_counts=[CategoryCount("alimentos", 12)])

    assert render_report(metrics, since=None) == 0

    out = capsys.readouterr().out
    assert "not measured" in out
    assert "needs 5,000 items in each window; has 12 this week and 12 before" in out


def test_report_refuses_a_drift_setting_out_of_range_before_connecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EINVOICE_DRIFT_MIN_ITEMS", "0")
    monkeypatch.setattr(cli_audit, "_command_log", lambda dsn: (None, None))
    monkeypatch.setattr(cli_ops, "_connect", lambda dsn, **kw: pytest.fail("connected"))

    with pytest.raises(SystemExit, match="EINVOICE_DRIFT_MIN_ITEMS must be at least 1"):
        main(["report", "--dsn", "postgresql://unused"])


def test_purge_refuses_a_misconfigured_window_before_connecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EINVOICE_RETENTION_DONE_DAYS", "not-a-number")
    monkeypatch.setattr(cli_audit, "_command_log", lambda dsn: (None, None))
    monkeypatch.setattr(
        cli_ops,
        "_connect",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("purge must not connect")),
    )

    with pytest.raises(
        SystemExit, match=r"EINVOICE_RETENTION_DONE_DAYS must be a whole number of days"
    ):
        main(["purge", "--dsn", "postgresql://127.0.0.1:1/unreachable"])


def test_purge_refuses_a_non_positive_window_before_connecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EINVOICE_RETENTION_AUDIT_DAYS", "0")
    monkeypatch.setattr(cli_audit, "_command_log", lambda dsn: (None, None))
    monkeypatch.setattr(
        cli_ops,
        "_connect",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("purge must not connect")),
    )

    with pytest.raises(
        SystemExit, match=r"EINVOICE_RETENTION_AUDIT_DAYS must be greater than zero"
    ):
        main(["purge", "--dsn", "postgresql://127.0.0.1:1/unreachable"])


def test_purge_refuses_an_inconsistent_cross_target_policy_before_connecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EINVOICE_RETENTION_OUTPUT_DAYS", "1")
    monkeypatch.setenv("EINVOICE_RETENTION_DONE_DAYS", "90")
    monkeypatch.setattr(cli_audit, "_command_log", lambda dsn: (None, None))
    monkeypatch.setattr(
        cli_ops,
        "_connect",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("purge must not connect")),
    )

    with pytest.raises(
        SystemExit,
        match=r"classified_items_output must be retained at least as long as",
    ):
        main(["purge", "--dsn", "postgresql://127.0.0.1:1/unreachable"])


def test_purge_reports_a_chunk_bound_alarm_distinctly(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise(*args: object, **kwargs: object) -> None:
        raise jobs.PurgeChunkBoundExceeded(
            "purge target 'audit_entries' did not drain within 3 chunks of 2"
        )

    monkeypatch.setattr(jobs, "purge_once", _raise)
    monkeypatch.setattr(cli_ops, "_connect", lambda dsn, **kw: contextlib.nullcontext(object()))
    monkeypatch.setattr(cli_audit, "_command_log", lambda dsn: (None, None))

    with pytest.raises(SystemExit, match=r"purge integrity alarm"):
        main(["purge", "--dsn", "postgresql://unused"])


def test_purge_output_distinguishes_unattempted_targets_and_inapplicable_retained(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from datetime import datetime, timedelta

    fake_report = jobs.PurgeReport(
        run_id="fake-run",
        dry_run=False,
        targets=(
            jobs.PurgeTargetReport(
                target="audit_entries",
                retention=timedelta(days=365),
                cutoff=datetime.now(UTC),
                deleted=3,
                retained=0,
                chunks=1,
            ),
        ),
    )
    monkeypatch.setattr(jobs, "purge_once", lambda *a, **kw: fake_report)
    monkeypatch.setattr(cli_ops, "_connect", lambda dsn, **kw: contextlib.nullcontext(object()))
    monkeypatch.setattr(cli_audit, "_command_log", lambda dsn: (None, None))

    status = main(["purge", "--dsn", "postgresql://unused", "--target", "audit_entries"])

    out = capsys.readouterr().out
    assert status == 0
    assert "audit_entries" in out
    assert "retained      -" in out, "a bare-count target has no retained concept"
    lines = {line.strip() for line in out.splitlines()}
    assert any(line.startswith("invoice_landing") and "not attempted" in line for line in lines), (
        "a target the run never touched must be named, not printed as zero"
    )
    assert not any(line.startswith("invoice_landing") and " 0" in line for line in lines), (
        "an unattempted target must not read like a target that deleted nothing"
    )


def test_purge_chunk_zero_is_a_clean_refusal_not_a_traceback() -> None:
    with pytest.raises(SystemExit):
        main(["purge", "--dsn", "postgresql://unused", "--chunk", "0"])


def test_cache_invalidate_refuses_when_given_neither_a_filter_nor_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli_audit, "_command_log", lambda dsn: (None, None))
    monkeypatch.setattr(
        cli_ops,
        "_connect",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("cache invalidate must not connect")),
    )

    with pytest.raises(
        SystemExit,
        match=r"needs at least one of --cached-before, --key, --source-tier, "
        r"--taxonomy-version, or --all",
    ):
        main(
            [
                "cache",
                "invalidate",
                "--reason",
                "cleanup",
                "--dsn",
                "postgresql://127.0.0.1:1/unreachable",
            ]
        )


def test_cache_invalidate_refuses_all_combined_with_a_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli_audit, "_command_log", lambda dsn: (None, None))
    monkeypatch.setattr(
        cli_ops,
        "_connect",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("cache invalidate must not connect")),
    )

    with pytest.raises(SystemExit, match=r"--all cannot be combined with"):
        main(
            [
                "cache",
                "invalidate",
                "--reason",
                "cleanup",
                "--all",
                "--source-tier",
                "tier1",
                "--dsn",
                "postgresql://127.0.0.1:1/unreachable",
            ]
        )


def test_every_cache_filter_field_is_reachable_from_a_flag() -> None:
    from einvoice.ports import CacheFilter

    args = cli.build_parser().parse_args(
        [
            "cache",
            "invalidate",
            "--reason",
            "cleanup",
            "--taxonomy-version",
            "v2",
            "--source-tier",
            "tier1",
            "--cached-before",
            "2026-01-01T00:00:00+00:00",
            "--key",
            "aceite de oliva",
        ]
    )

    filter = cli._cache_filter(args)

    assert isinstance(filter, CacheFilter)
    for f in dataclasses.fields(CacheFilter):
        assert getattr(filter, f.name) is not None, f"{f.name} is not reachable from a flag"


def test_a_naive_cached_before_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(
            [
                "cache",
                "invalidate",
                "--reason",
                "cleanup",
                "--cached-before",
                "2026-01-01T00:00:00",
            ]
        )

    assert exc.value.code == 2
    assert "timezone-aware" in capsys.readouterr().err


def test_an_unknown_source_tier_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(
            [
                "cache",
                "invalidate",
                "--reason",
                "cleanup",
                "--source-tier",
                "tier9",
            ]
        )

    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.postgres
class TestCacheInvalidateCommand:
    @pytest.fixture(autouse=True)
    def _db(
        self, clean_db: ConnectionPool, postgres_dsn: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._pool = clean_db
        monkeypatch.setenv("EINVOICE_DSN", postgres_dsn)
        monkeypatch.setenv("EINVOICE_ACTOR", "ana")

    def _put(self, key: str, *, source_tier: str = "tier1", taxonomy_version: str = "v1") -> None:
        PostgresCache(self._pool).put(
            key,
            CachedResult(
                category="alimentos",
                confidence=0.95,
                source_tier=source_tier,
                model_versions={source_tier: "stub-1"},
                taxonomy_version=taxonomy_version,
                context_keys=(),
                context_fingerprint=None,
            ),
            normalization=_NORM,
        )

    def _cache_size(self) -> int:
        with self._pool.connection() as conn:
            return conn.execute("SELECT count(*) FROM classification_cache").fetchone()[0]  # type: ignore[index, no-any-return]

    def test_invalidate_all_empties_the_cache(self) -> None:
        self._put("aceite de oliva")
        self._put("cemento gris")

        assert main(["cache", "invalidate", "--reason", "cleanup", "--all"]) == 0

        assert self._cache_size() == 0

    def test_invalidate_by_source_tier_leaves_the_other_tiers(self) -> None:
        self._put("aceite de oliva", source_tier="tier1")
        self._put("cemento gris", source_tier="tier2")

        assert (
            main(
                [
                    "cache",
                    "invalidate",
                    "--reason",
                    "cleanup",
                    "--source-tier",
                    "tier1",
                ]
            )
            == 0
        )

        assert self._cache_size() == 1
        with self._pool.connection() as conn:
            (remaining,) = conn.execute("SELECT source_tier FROM classification_cache").fetchone()  # type: ignore[misc]
        assert remaining == "tier2"

    def test_an_operator_invalidation_and_a_promotion_write_the_same_audit_shape(self) -> None:
        main(["taxonomy", "load", "--file", TAXONOMY])
        self._put("aceite de oliva")
        main(["taxonomy", "promote", "--version", "v1"])
        [promotion_entry] = list(PostgresAuditLog(self._pool).entries("cache_invalidation"))

        self._put("cemento gris")
        main(["cache", "invalidate", "--reason", "cleanup", "--all"])
        operator_entry = list(PostgresAuditLog(self._pool).entries("cache_invalidation"))[-1]

        assert set(operator_entry) == set(promotion_entry)

    def test_the_command_refuses_while_a_classify_batch_holds_the_shared_lock(self) -> None:
        self._put("aceite de oliva")
        holder = PostgresLockService(self._pool)

        with (
            holder.acquire_shared(jobs.TAXONOMY_LOCK),
            pytest.raises(SystemExit, match="taxonomy"),
        ):
            main(
                [
                    "cache",
                    "invalidate",
                    "--reason",
                    "cleanup",
                    "--all",
                    "--lock-timeout",
                    "0",
                ]
            )

        assert self._cache_size() == 1

    def test_the_command_waits_for_an_in_flight_batch_to_drain(self) -> None:
        self._put("aceite de oliva")
        holder = PostgresLockService(self._pool)
        released = threading.Event()

        def hold_briefly() -> None:
            with holder.acquire_shared(jobs.TAXONOMY_LOCK):
                time.sleep(0.5)
            released.set()

        thread = threading.Thread(target=hold_briefly)
        thread.start()
        try:
            assert (
                main(
                    [
                        "cache",
                        "invalidate",
                        "--reason",
                        "cleanup",
                        "--all",
                        "--lock-timeout",
                        "10",
                    ]
                )
                == 0
            )
        finally:
            thread.join(5.0)

        assert released.is_set(), "invalidation completed before the holder released"
        assert self._cache_size() == 0

    def test_a_cached_before_argument_survives_the_audit_record(self) -> None:
        self._put("aceite de oliva")

        assert (
            main(
                [
                    "cache",
                    "invalidate",
                    "--reason",
                    "cleanup",
                    "--cached-before",
                    "2030-01-01T00:00:00+00:00",
                ]
            )
            == 0
        )

        [run] = PostgresCommandLog(self._pool).runs("cache invalidate")
        assert run["exit_status"] == 0
        assert isinstance(run["arguments"]["cached_before"], str)


@pytest.mark.postgres
class TestPurgeCommand:
    @pytest.fixture(autouse=True)
    def _db(
        self, clean_db: ConnectionPool, postgres_dsn: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.pool = clean_db
        monkeypatch.setenv("EINVOICE_DSN", postgres_dsn)

    def test_it_writes_a_command_run(self) -> None:
        assert main(["purge", "--target", "command_runs"]) == 0

        runs = list(PostgresCommandLog(self.pool).runs("purge"))
        assert len(runs) == 1
        assert runs[0]["exit_status"] == 0
        assert runs[0]["finished_at"] is not None

    def test_it_exits_1_when_the_retention_log_write_fails(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        class _BrokenRetentionLog:
            def __init__(self, pool: object) -> None:
                pass

            def record(self, entries: object) -> None:
                raise RuntimeError("retention log unreachable")

        monkeypatch.setattr(cli_ops, "PostgresRetentionLog", _BrokenRetentionLog)

        status = main(["purge", "--target", "command_runs"])

        assert status == 1
        assert "retention log unreachable" in capsys.readouterr().err
        [run] = PostgresCommandLog(self.pool).runs("purge")
        assert run["exit_status"] == 1


@pytest.mark.postgres
def test_metrics_fold_folds_the_deltas_once_and_is_audited(
    clean_db: ConnectionPool,
    postgres_dsn: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from einvoice.adapters.postgres.items import PostgresItemStore
    from einvoice.conformance._fixtures import _item

    monkeypatch.setenv("EINVOICE_DSN", postgres_dsn)
    PostgresItemStore(clean_db).insert_items([_item(invoice_id=f"INV-{n}") for n in range(3)])
    with clean_db.connection() as conn:
        [(waiting,)] = conn.execute("SELECT count(*) FROM metric_deltas").fetchall()

    assert main(["metrics", "fold"]) == 0

    assert capsys.readouterr().out == f"folded {waiting} metric delta rows into the rollup\n"
    with clean_db.connection() as conn:
        [(left,)] = conn.execute("SELECT count(*) FROM metric_deltas").fetchall()
        [(counted,)] = conn.execute(
            "SELECT sum(items) FROM metric_rollup WHERE metric = 'items'"
        ).fetchall()
    assert (waiting, left, counted) == (1, 0, 3)
    [run] = PostgresCommandLog(clean_db).runs("metrics fold")
    assert run["exit_status"] == 0


@pytest.mark.postgres
def test_metrics_backfill_escalated_stores_every_row_in_chunks_and_is_audited(
    postgres_dsn: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from einvoice.tests.test_postgres_rollup import _predating

    with _predating(postgres_dsn, tmp_path) as (dsn, db):
        monkeypatch.setenv("EINVOICE_DSN", dsn)

        assert main(["metrics", "backfill-escalated", "--chunk", "15"]) == 0
        first = capsys.readouterr().out.splitlines()
        assert main(["metrics", "backfill-escalated"]) == 0
        again = capsys.readouterr().out.splitlines()

        assert first[0] == "40 prediction rows have no stored escalated"
        assert len(first) == 5
        assert first[-1] == "stored escalated on 40 rows in 3 chunks; 0 left unset"
        assert again == [
            "0 prediction rows have no stored escalated",
            "stored escalated on 0 rows in 0 chunks; 0 left unset",
        ]
        runs = list(PostgresCommandLog(db).runs("metrics backfill-escalated"))
        assert [run["exit_status"] for run in runs] == [0, 0]
