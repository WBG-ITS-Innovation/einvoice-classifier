from __future__ import annotations

from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from streamlit.runtime.forward_msg_queue import ForwardMsgQueue
from streamlit.testing.v1 import AppTest

import einvoice.metrics
from einvoice.adapters.memory import InMemoryAuditLog, InMemoryItemStore, InMemoryMetricsStore
from einvoice.adapters.postgres import connection, metrics

APP = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"
REFRESH = "EINVOICE_DASHBOARD_REFRESH_SECONDS"


class _Unreadable:
    def __getattr__(self, name: str) -> Any:
        raise RuntimeError("the pipeline database is down")


@pytest.fixture
def timers(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[float]]:
    st.cache_data.clear()
    st.cache_resource.clear()
    found: list[float] = []
    enqueue = ForwardMsgQueue.enqueue

    def recording(self: ForwardMsgQueue, msg: Any) -> None:
        if msg.HasField("auto_rerun"):
            found.append(msg.auto_rerun.interval)
        enqueue(self, msg)

    monkeypatch.setattr(ForwardMsgQueue, "enqueue", recording)
    monkeypatch.setattr(connection, "pool", lambda **_: None)
    monkeypatch.delenv(REFRESH, raising=False)
    yield found
    st.cache_data.clear()
    st.cache_resource.clear()


def _serving(monkeypatch: pytest.MonkeyPatch, store: object) -> AppTest:
    monkeypatch.setattr(metrics, "PostgresMetricsStore", lambda _pool: store)
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.run()
    return app


def _readable() -> InMemoryMetricsStore:
    return InMemoryMetricsStore(InMemoryItemStore(), InMemoryAuditLog())


def _captions(app: AppTest) -> str:
    return "\n".join(c.value for c in [*app.caption, *app.sidebar.caption])


def test_the_page_refreshes_itself_after_a_read_error(
    monkeypatch: pytest.MonkeyPatch, timers: list[float]
) -> None:
    app = _serving(monkeypatch, _Unreadable())

    assert [e.value for e in app.error] == [
        "Cannot read the pipeline database: the pipeline database is down"
    ]
    assert timers == [60.0]


def test_the_page_refreshes_itself_after_a_read(
    monkeypatch: pytest.MonkeyPatch, timers: list[float]
) -> None:
    monkeypatch.setenv(REFRESH, "15")

    app = _serving(monkeypatch, _readable())

    assert not app.exception
    assert timers == [15.0]


@pytest.mark.parametrize(
    ("raw", "refusal"),
    [
        ("soon", f"{REFRESH} must be a number of seconds, got 'soon'"),
        ("0", f"{REFRESH} must be greater than 0, got '0'"),
        ("-5", f"{REFRESH} must be greater than 0, got '-5'"),
    ],
)
def test_an_invalid_refresh_interval_is_refused_and_the_default_kept(
    monkeypatch: pytest.MonkeyPatch, timers: list[float], raw: str, refusal: str
) -> None:
    monkeypatch.setenv(REFRESH, raw)

    app = _serving(monkeypatch, _readable())

    assert [e.value for e in app.sidebar.error] == [refusal]
    assert timers == [60.0]


def test_the_help_text_says_how_escalation_and_windows_are_counted(
    monkeypatch: pytest.MonkeyPatch, timers: list[float]
) -> None:
    monkeypatch.setattr(einvoice.metrics, "HOURLY_HORIZON", timedelta(days=45))

    app = _serving(monkeypatch, _readable())

    captions = _captions(app)
    assert "Escalation is counted where the tier decided" in captions
    assert "Counted windows start on the UTC hour" in captions
    assert "on the UTC day for anything more than 45 days old" in captions


PRIMARY = "postgresql://einvoice:primary-secret@postgres:5432/einvoice"
REPLICA = "postgresql://dashboard:replica-secret@replica:5432/einvoice"


class _Refused:
    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(f"connection to {REPLICA} failed: the database system is starting up")


@pytest.mark.parametrize(
    ("dashboard", "expected"), [(REPLICA, REPLICA), (None, PRIMARY), ("", PRIMARY)]
)
def test_the_dashboard_reads_its_own_dsn_and_falls_back_to_the_pipelines(
    monkeypatch: pytest.MonkeyPatch, timers: list[float], dashboard: str | None, expected: str
) -> None:
    opened: list[str | None] = []

    def recording(dsn: str | None = None, **_: object) -> None:
        opened.append(dsn)

    monkeypatch.setattr(connection, "pool", recording)
    monkeypatch.setenv("EINVOICE_DSN", PRIMARY)
    if dashboard is None:
        monkeypatch.delenv("EINVOICE_DASHBOARD_DSN", raising=False)
    else:
        monkeypatch.setenv("EINVOICE_DASHBOARD_DSN", dashboard)

    app = _serving(monkeypatch, _readable())

    assert not app.exception
    assert opened == [expected]


def test_a_read_error_hides_the_dashboard_dsns_password(
    monkeypatch: pytest.MonkeyPatch, timers: list[float]
) -> None:
    monkeypatch.setenv("EINVOICE_DSN", PRIMARY)
    monkeypatch.setenv("EINVOICE_DASHBOARD_DSN", REPLICA)

    app = _serving(monkeypatch, _Refused())

    shown = "\n".join(e.value for e in app.error)
    assert "Cannot read the pipeline database" in shown
    assert "replica:5432" in shown
    assert "replica-secret" not in shown
