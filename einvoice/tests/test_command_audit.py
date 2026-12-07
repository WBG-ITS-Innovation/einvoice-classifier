import pytest

from einvoice.adapters.memory import InMemoryCommandLog
from einvoice.command_audit import audited_call

DSN = "postgresql://u:secret@db/x"


def _call(log, fn):
    return audited_call(
        log,
        "classify",
        arguments={"limit": 5},
        actor="w",
        trigger="worker",
        image_tag="einvoice:t",
        dsn=DSN,
        fn=fn,
    )


def test_a_clean_return_closes_the_row_with_zero():
    log = InMemoryCommandLog()
    assert _call(log, lambda: "report") == "report"
    [run] = list(log.runs())
    assert run["exit_status"] == 0
    assert run["trigger"] == "worker"
    assert run["arguments"] == {"limit": 5}


def test_an_int_return_is_the_exit_status():
    log = InMemoryCommandLog()
    assert _call(log, lambda: 1) == 1
    [run] = list(log.runs())
    assert run["exit_status"] == 1


def test_an_exception_is_recorded_scrubbed_and_reraised():
    log = InMemoryCommandLog()

    def fn():
        raise RuntimeError(f"cannot reach {DSN}")

    with pytest.raises(RuntimeError):
        _call(log, fn)
    [run] = list(log.runs())
    assert run["exit_status"] == 1
    assert "secret" not in run["error_message"]
    assert run["error_message"].startswith("RuntimeError: ")


def test_a_system_exit_keeps_its_status_and_message():
    log = InMemoryCommandLog()

    def fn():
        raise SystemExit("invalid threshold policy")

    with pytest.raises(SystemExit, match="invalid threshold policy"):
        _call(log, fn)
    [run] = list(log.runs())
    assert run["exit_status"] == 1
    assert run["error_message"] == "invalid threshold policy"
