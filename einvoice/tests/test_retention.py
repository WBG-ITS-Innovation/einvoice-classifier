from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from einvoice import config
from einvoice.retention import (
    INDEFINITE,
    TARGETS,
    WINDOW_SETTING,
    resolve_retention,
    validate_retention,
)


def test_the_defaults_resolve_to_the_documented_windows():
    policy = resolve_retention(env={})
    assert policy.windows["invoice_items:DONE"] == timedelta(days=90)
    assert policy.windows["invoice_items:FAILED"] == timedelta(days=365)
    assert policy.windows["invoice_landing"] == timedelta(days=30)
    assert set(policy.windows) == set(TARGETS)


def test_a_non_integer_window_is_refused_by_name():
    with pytest.raises(ValueError, match="EINVOICE_RETENTION_DONE_DAYS"):
        resolve_retention(env={"EINVOICE_RETENTION_DONE_DAYS": "ninety"})


def test_every_bad_setting_is_named_at_once():
    with pytest.raises(ValueError) as refusal:
        resolve_retention(
            env={
                "EINVOICE_RETENTION_DONE_DAYS": "ninety",
                "EINVOICE_RETENTION_FAILED_DAYS": "-1",
                "EINVOICE_RETENTION_AUDIT_DAYS": "0",
            }
        )
    message = str(refusal.value)
    assert "EINVOICE_RETENTION_DONE_DAYS" in message
    assert "EINVOICE_RETENTION_FAILED_DAYS" in message
    assert "EINVOICE_RETENTION_AUDIT_DAYS" in message


def test_a_zero_day_window_is_refused():
    with pytest.raises(ValueError, match="EINVOICE_RETENTION_COMMANDS_DAYS"):
        resolve_retention(env={"EINVOICE_RETENTION_COMMANDS_DAYS": "0"})


def test_an_output_window_shorter_than_an_item_window_is_refused():
    policy = resolve_retention(env={"EINVOICE_RETENTION_OUTPUT_DAYS": "30"})
    errors = validate_retention(policy)
    assert any("classified_items_output" in e for e in errors)


def test_an_output_window_equal_to_the_longest_item_window_is_accepted():
    policy = resolve_retention(env={"EINVOICE_RETENTION_OUTPUT_DAYS": "365"})
    assert validate_retention(policy) == []


def test_every_target_has_a_declared_setting():
    assert set(WINDOW_SETTING) == set(TARGETS)
    for name in WINDOW_SETTING.values():
        assert name in config.BY_NAME


def test_cutoff_is_measured_back_from_the_instant_it_is_given():
    now = datetime(2026, 8, 28, 12, 0, tzinfo=UTC)
    policy = resolve_retention(env={})
    assert policy.cutoff("invoice_items:DONE", now) == now - timedelta(days=90)


def test_an_indefinite_table_has_no_window_and_cannot_be_asked_for_one():
    assert "classification_cache" in INDEFINITE
    assert "reviewed_examples" in INDEFINITE
    assert not set(INDEFINITE) & set(TARGETS)
    with pytest.raises(KeyError):
        resolve_retention(env={}).cutoff("classification_cache", datetime.now(UTC))
