from __future__ import annotations

import re

CONTAINER_MODELS = "/models"
COMPOSE_DB_HOST = "postgres"
PLACEHOLDER_PASSWORD = "CHANGE_ME"  # noqa: S105 - the template's placeholder, which the wizard replaces
PGDATA_VOLUME = "einvoice_pgdata"
DEFAULT_NORMALIZATION = "conservative"
NONE = "none"
SKIP = "skip"
YES_NO = ("yes", "no")
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
HOST_GATEWAY = "host.docker.internal"
DSN_NAMES = frozenset({"EINVOICE_DSN", "EINVOICE_DASHBOARD_DSN"})
SECRET_NAMES = DSN_NAMES | {"EINVOICE_TIER3_LLM_API_KEY", "POSTGRES_PASSWORD"}
TIER_VARIABLES = {
    "tier1": "EINVOICE_TIER1_MODEL",
    "tier2": "EINVOICE_TIER2_INDEX",
    "tier3": "EINVOICE_TIER3_MODEL",
}
LLM_PREFIX = "EINVOICE_TIER3_LLM_"
LLM_FIELDS = (
    ("ENDPOINT", "Foundry endpoint, ending in /anthropic/"),
    ("MODEL", "Model the tier asks"),
    ("CONCURRENCY", "Requests in flight at once"),
    ("LINES_PER_REQUEST", "Lines asked about in one request"),
    ("EFFORT", "Thinking effort: off, low, medium or high"),
    ("TIMEOUT_SECONDS", "Seconds one request may take"),
    ("PRICES", "USD per million tokens as IN,OUT,CACHE_READ,CACHE_WRITE, from the price sheet"),
    ("MONTHLY_CAP_USD", "USD the tier may spend in one UTC month"),
)
KEYS = frozenset(
    {
        "database",
        "database_location",
        "postgres_password",
        "dsn",
        "database_unreachable",
        "postgres_sizing",
        "dashboard_dsn",
        "dashboard_unreachable",
        "country_pack",
        "threshold_policy",
        "tier1_model",
        "tier2_index",
        "embedding_model",
        "tier3",
        "tier3_model",
        "llm_api_key",
        "intake_rules",
        "write",
        *(f"llm_{suffix.lower()}" for suffix, _ in LLM_FIELDS),
    }
)
POLICY_BUNDLE = re.compile(r"tier-1 bundle ([A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*)")
ASSIGNMENT = re.compile(r"^(#\s*)?([A-Z][A-Z0-9_]*)=(.*)$")
NEEDS_QUOTES = re.compile(r"[\s#$\"`\\]")
INLINE_COMMENT = re.compile(r"\s+#.*$")
DOUBLE_QUOTED_ESCAPE = re.compile(r"\\(.)")
ESCAPES = {"n": "\n", "t": "\t", "r": "\r"}
QUOTED_TOKEN = re.compile(r'"[^"]*"')


class SetupError(Exception):
    pass
