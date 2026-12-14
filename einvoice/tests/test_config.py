import json
import re
from datetime import UTC, datetime
from pathlib import Path

from einvoice import config
from einvoice.config import redact_secrets
from einvoice.setup.postgres_sizing import SETTINGS as POSTGRES_SETTINGS
from einvoice.setup.postgres_sizing import VARIABLES as POSTGRES_VARIABLES


def test_a_set_variable_wins_over_its_default():
    assert (
        config.get("EINVOICE_NORMALIZATION", {"EINVOICE_NORMALIZATION": "aggressive"})
        == "aggressive"
    )


def test_an_unset_variable_falls_back_to_its_default():
    assert config.get("EINVOICE_NORMALIZATION", {}) == "conservative"


def test_an_empty_variable_is_treated_as_unset():
    assert config.get("EINVOICE_NORMALIZATION", {"EINVOICE_NORMALIZATION": ""}) == "conservative"


def test_a_variable_with_no_default_resolves_to_none():
    assert config.get("EINVOICE_IMAGE_TAG", {}) is None


def test_resolution_reports_where_each_value_came_from():
    resolved = {r.setting.name: r for r in config.resolve({"EINVOICE_ACTOR": "ana"})}

    assert (resolved["EINVOICE_ACTOR"].value, resolved["EINVOICE_ACTOR"].source) == (
        "ana",
        "environment",
    )
    assert resolved["EINVOICE_NORMALIZATION"].source == "default"
    assert resolved["EINVOICE_IMAGE_TAG"].source == "unset"


def test_a_dsn_keeps_its_host_and_database_but_loses_its_password():
    shown = config.redact("EINVOICE_DSN", "postgresql://einvoice:s3cret@db.internal:5432/einvoice")

    assert shown == "postgresql://einvoice:***@db.internal:5432/einvoice"
    assert "s3cret" not in shown


def test_a_dsn_with_no_password_is_shown_as_is():
    dsn = "postgresql://db.internal:5432/einvoice"

    assert config.redact("EINVOICE_DSN", dsn) == dsn


def test_a_secret_that_is_not_a_url_is_hidden_entirely():
    assert config.redact("EINVOICE_DSN", "s3cret") == "***"


def test_a_password_containing_an_at_sign_is_fully_redacted():
    shown = config.redact("EINVOICE_DSN", "postgresql://einvoice:my@pass@db.internal:5432/einvoice")

    assert shown == "postgresql://einvoice:***@db.internal:5432/einvoice"
    assert "pass" not in shown


def test_an_email_style_username_does_not_defeat_redaction():
    shown = config.redact("EINVOICE_DSN", "postgresql://user@corp.com:pw@host:5432/db")

    assert shown == "postgresql://user@corp.com:***@host:5432/db"


def test_a_password_containing_a_colon_is_fully_redacted():
    shown = config.redact("EINVOICE_DSN", "postgresql+psycopg://u:p:w@h/d")

    assert shown == "postgresql+psycopg://u:***@h/d"


def test_redaction_preserves_connection_options():
    shown = config.redact(
        "EINVOICE_DSN", "postgresql://u:pw@h:5432/d?connect_timeout=1&sslmode=require"
    )

    assert shown == "postgresql://u:***@h:5432/d?connect_timeout=1&sslmode=require"


def test_a_password_containing_a_slash_is_not_shown():
    shown = config.redact("EINVOICE_DSN", "postgresql://user:pa/ss@host:5432/db")

    assert shown == "***"
    assert "pa/ss" not in shown


def test_a_password_containing_a_query_or_fragment_character_is_not_shown():
    for dsn in (
        "postgresql://user:pa?ss@host:5432/db",
        "postgresql://user:pa#ss@host:5432/db",
    ):
        assert config.redact("EINVOICE_DSN", dsn) == "***", dsn


def test_a_url_shaped_password_is_not_shown():
    shown = config.redact("EINVOICE_DSN", "postgresql://user:https://evil.com/x@host:5432/db")

    assert shown == "***"
    assert "evil.com" not in shown


def test_an_unlocatable_password_is_hidden_rather_than_shown():
    for dsn in (
        "postgresql://einvoice:P@ssw0rd/2024@db.internal:5432/einvoice",
        "postgresql://user:x@y/z@host:5432/db",
        "postgresql://user:a@b?c@host:5432/db",
        "postgresql://user:a@b#c@host:5432/db",
        "postgresql://host/db@name",
    ):
        assert config.redact("EINVOICE_DSN", dsn) == "***", dsn


def test_a_dsn_embedded_in_a_connection_option_is_not_shown():
    shown = config.redact(
        "EINVOICE_DSN", "postgresql://u:pw@h/d?target=postgresql://o:otherpass@h2/d2"
    )

    assert shown == "***"
    assert "otherpass" not in shown


def test_a_non_secret_setting_is_not_redacted():
    assert config.redact("EINVOICE_NORMALIZATION", "aggressive") == "aggressive"


def test_rendering_shows_the_redacted_value_and_the_source():
    text = config.render(config.resolve({"EINVOICE_DSN": "postgresql://u:pw@h:5432/d"}))

    assert "postgresql://u:***@h:5432/d" in text
    assert "pw@" not in text
    assert "[environment]" in text
    assert "(unset)" in text


def test_arguments_lose_a_dsn_before_they_reach_an_audit_record():
    safe = config.redacted_arguments({"dsn": "postgresql://u:pw@h:5432/d", "limit": 10})

    assert safe == {"dsn": "postgresql://u:***@h:5432/d", "limit": 10}


def test_arguments_render_tuples_as_lists():
    assert config.redacted_arguments({"tier1_confidence": (0.0, 0.5)}) == {
        "tier1_confidence": [0.0, 0.5]
    }


def test_arguments_render_nested_tuples_as_lists():
    safe = config.redacted_arguments({"bands": [(0, 5), (5, None)]})

    assert safe == {"bands": [[0, 5], [5, None]]}


def test_an_absent_dsn_argument_stays_absent_rather_than_becoming_stars():
    assert config.redacted_arguments({"dsn": None}) == {"dsn": None}


def test_redact_secrets_blanks_a_password_appearing_in_free_form_text():
    dsn = "postgresql://u:s3cret@h:5432/d"
    text = f"could not connect to {dsn}"

    scrubbed = redact_secrets(dsn, text)

    assert "s3cret" not in scrubbed
    assert scrubbed == "could not connect to postgresql://u:***@h:5432/d"


def test_redact_secrets_leaves_text_with_no_password_unchanged():
    assert redact_secrets("postgresql://h:5432/d", "some message") == "some message"


def test_redact_secrets_leaves_text_unchanged_when_there_is_no_dsn():
    assert redact_secrets(None, "some message") == "some message"


def test_redact_secrets_leaves_text_unchanged_when_it_is_empty():
    assert redact_secrets("postgresql://u:pw@h:5432/d", "") == ""


def test_redact_secrets_does_not_corrupt_a_password_that_is_also_an_ordinary_word():
    dsn = "postgresql://einvoice:einvoice@localhost:55432/einvoice_test"
    text = (
        "could not resolve module einvoice.adapters.postgres.connection "
        "while connecting to einvoice_test"
    )

    assert redact_secrets(dsn, text) == text


def test_redact_secrets_redacts_a_full_dsn_embedded_in_text():
    dsn = "postgresql://einvoice:einvoice@localhost:55432/einvoice_test"
    text = f"could not connect: {dsn}"

    scrubbed = redact_secrets(dsn, text)

    assert scrubbed == "could not connect: postgresql://einvoice:***@localhost:55432/einvoice_test"


def test_redact_secrets_redacts_a_bare_userinfo_occurrence():
    dsn = "postgresql://einvoice:einvoice@localhost:55432/einvoice_test"
    text = "invalid userinfo :einvoice@localhost"

    assert redact_secrets(dsn, text) == "invalid userinfo :***@localhost"


def test_redact_secrets_redacts_a_password_keyword_field():
    dsn = "postgresql://einvoice:einvoice@localhost:55432/einvoice_test"
    text = "password=einvoice dbname=einvoice_test"

    assert redact_secrets(dsn, text) == "password=*** dbname=einvoice_test"


def test_redact_secrets_blanks_a_password_libpq_quotes_back():
    dsn = "postgresql://u:S3cret Pw@h:5432/d"
    text = 'unexpected spaces found in "S3cret Pw", use percent-encoded spaces (%20) instead'

    assert redact_secrets(dsn, text) == (
        'unexpected spaces found in "***", use percent-encoded spaces (%20) instead'
    )


def test_redact_secrets_blanks_a_percent_encoded_password_in_its_decoded_form():
    dsn = "postgresql://u:p%40ss@h:5432/d"

    assert redact_secrets(dsn, 'refused "p@ss" for :p@ss@h') == 'refused "***" for :***@h'


def test_redact_secrets_blanks_a_quoted_password_keyword_field_whole():
    dsn = "host=h user=u password='two words' dbname=d"
    text = "options: password='two words' dbname=d"

    assert redact_secrets(dsn, text) == "options: password=*** dbname=d"


def test_redact_secrets_blanks_a_fragment_of_an_unparseable_dsn_libpq_quotes_back():
    dsn = "host=h user=u password=S3cret Pw dbname=d"
    text = 'missing "=" after "Pw" in connection info string'

    assert redact_secrets(dsn, text) == 'missing "=" after "***" in connection info string'


def test_redact_secrets_leaves_quoted_words_alone_when_the_dsn_parses():
    dsn = "postgresql://einvoice:einvoice@localhost:55432/einvoice_test"
    text = 'relation "einvoice_test" does not exist'

    assert redact_secrets(dsn, text) == text


COMPOSE_ONLY_VARIABLES = frozenset(
    {
        "EINVOICE_DASHBOARD_TAG",
        "EINVOICE_FIXTURES_DIR",
        "EINVOICE_WORKER_CPUS",
        "EINVOICE_WORKER_MEMORY",
        *POSTGRES_VARIABLES,
    }
)


def test_the_env_template_documents_exactly_the_declared_settings():
    text = Path(".env.example").read_text(encoding="utf-8")
    documented = {
        name
        for name in re.findall(r"^(?:#\s*)?([A-Z0-9_]+)=", text, flags=re.MULTILINE)
        if name.startswith("EINVOICE_")
    }
    declared = {s.name for s in config.SETTINGS}

    assert COMPOSE_ONLY_VARIABLES.isdisjoint(declared), (
        "a variable exempted as compose-only is also a declared setting"
    )
    assert documented - COMPOSE_ONLY_VARIABLES == declared


def test_the_env_template_shows_each_postgres_size_commented_out_at_its_default():
    text = Path(".env.example").read_text(encoding="utf-8")

    for setting in POSTGRES_SETTINGS:
        assert f"\n# {setting.variable}={setting.default}\n" in text, setting.variable


def test_every_setting_documents_itself():
    for setting in config.SETTINGS:
        assert setting.description.strip(), f"{setting.name} has no description"


def test_a_datetime_argument_is_recorded_as_a_string():
    at = datetime(2026, 1, 1, tzinfo=UTC)
    safe = config.redacted_arguments({"cached_before": at})
    assert safe["cached_before"] == at.isoformat()
    json.dumps(safe)


def test_a_datetime_nested_in_a_list_is_recorded_as_a_string():
    at = datetime(2026, 1, 1, tzinfo=UTC)
    safe = config.redacted_arguments({"timestamps": [at, "other"]})
    assert safe["timestamps"] == [at.isoformat(), "other"]
    json.dumps(safe)


def test_config_show_redacts_the_api_key(monkeypatch, capsys):
    from einvoice.cli import main

    monkeypatch.setenv("EINVOICE_TIER3_LLM_API_KEY", "fake-foundry-key-0123456789")
    monkeypatch.setenv(
        "EINVOICE_TIER3_LLM_ENDPOINT", "https://example-resource.services.ai.azure.com/anthropic/"
    )

    assert main(["config", "show"]) == 0

    out = capsys.readouterr().out
    assert "fake-foundry-key" not in out
    assert re.search(
        r"^EINVOICE_TIER3_LLM_API_KEY\s+\*\*\*\s+\[environment\]$", out, flags=re.MULTILINE
    )
    assert "https://example-resource.services.ai.azure.com/anthropic/" in out


def test_the_llm_settings_carry_their_defaults():
    assert config.get("EINVOICE_TIER3_LLM_MODEL", {}) == "claude-haiku-5-5"
    assert config.get("EINVOICE_TIER3_LLM_CONCURRENCY", {}) == "4"
    assert config.get("EINVOICE_TIER3_LLM_LINES_PER_REQUEST", {}) == "50"
    assert config.get("EINVOICE_TIER3_LLM_EFFORT", {}) == "low"
    assert config.get("EINVOICE_TIER3_LLM_TIMEOUT_SECONDS", {}) == "120"
    for name in ("PROVIDER", "ENDPOINT", "API_KEY", "PRICES", "MONTHLY_CAP_USD"):
        assert config.get(f"EINVOICE_TIER3_LLM_{name}", {}) is None
