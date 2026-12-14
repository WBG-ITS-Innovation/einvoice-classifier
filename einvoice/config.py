from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit, urlunsplit

from profiles.pack import DEFAULT_PACK, PACK_ENV_VAR, current_pack

TIER3_DEFAULT_THREADS = 8

CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")


@dataclass(frozen=True)
class Setting:
    name: str
    description: str
    default: str | None = None
    secret: bool = False
    pack_file: str | None = None


SETTINGS: tuple[Setting, ...] = (
    Setting(
        "EINVOICE_DSN",
        "Postgres connection string for the pipeline database",
        secret=True,
    ),
    Setting(
        "EINVOICE_DASHBOARD_DSN",
        "Postgres connection string the dashboard reads, such as a read replica's; "
        "unset reads EINVOICE_DSN",
        secret=True,
    ),
    Setting(
        "EINVOICE_ACTOR",
        "Who a command is attributed to in the command audit; the wrapper sets it",
        default="unknown",
    ),
    Setting(
        "EINVOICE_TRIGGER",
        "What started this command: 'scheduler', 'human' or 'worker'",
        default="human",
    ),
    Setting(
        "EINVOICE_IMAGE_TAG",
        "Which build ran, recorded with every command",
    ),
    Setting(
        PACK_ENV_VAR,
        "Directory of the country pack: the taxonomy, threshold policy, intake rules and "
        "text-repair vocabulary for one tax authority, named by its pack.yaml",
        default=DEFAULT_PACK,
    ),
    Setting(
        "EINVOICE_TAXONOMY",
        "Path to the taxonomy YAML the cascade labels against; unset uses the country pack's",
        pack_file="taxonomy",
    ),
    Setting(
        "EINVOICE_POLICY",
        "Path to the threshold policy YAML; unset uses the country pack's",
        pack_file="thresholds",
    ),
    Setting(
        "EINVOICE_TIER1_MODEL",
        "Path to the tier-1 model bundle directory; unset runs the placeholder classifier",
    ),
    Setting(
        "EINVOICE_TIER2_INDEX",
        "Path to the tier-2 index directory; unset runs the placeholder classifier",
    ),
    Setting(
        "EINVOICE_TIER3_MODEL",
        "Path to the tier-3 model directory; unset runs the placeholder classifier",
    ),
    Setting(
        "EINVOICE_TIER3_LLM_PROVIDER",
        "Which LLM backend serves tier 3 ('foundry'); unset runs no LLM tier, and set together "
        "with EINVOICE_TIER3_MODEL it refuses the start",
    ),
    Setting(
        "EINVOICE_TIER3_LLM_ENDPOINT",
        "Base URL of the Microsoft Foundry deployment, ending in /anthropic/",
    ),
    Setting(
        "EINVOICE_TIER3_LLM_MODEL",
        "Model the LLM tier asks; part of the tier's version, so a change is a tier-3 swap",
        default="claude-haiku-5-5",
    ),
    Setting(
        "EINVOICE_TIER3_LLM_API_KEY",
        "API key of the Foundry deployment",
        secret=True,
    ),
    Setting(
        "EINVOICE_TIER3_LLM_CONCURRENCY",
        "Requests the LLM tier keeps in flight at once",
        default="4",
    ),
    Setting(
        "EINVOICE_TIER3_LLM_LINES_PER_REQUEST",
        "Lines the LLM tier asks about in one request",
        default="50",
    ),
    Setting(
        "EINVOICE_TIER3_LLM_EFFORT",
        "Thinking effort per request: off, low, medium or high",
        default="low",
    ),
    Setting(
        "EINVOICE_TIER3_LLM_TIMEOUT_SECONDS",
        "Seconds one LLM request may take before it is retried; with the retries and their "
        "back-off it must fit inside a spend reservation's 30-minute life",
        default="120",
    ),
    Setting(
        "EINVOICE_TIER3_LLM_PRICES",
        "USD per million tokens as IN,OUT,CACHE_READ,CACHE_WRITE, from the deployment's price sheet",
    ),
    Setting(
        "EINVOICE_TIER3_LLM_MONTHLY_CAP_USD",
        "USD the LLM tier may spend in one UTC month, across every replica",
    ),
    Setting(
        "EINVOICE_INTAKE_RULES",
        "Path to the intake rules file labelling template families before the cache; "
        "unset runs no rules",
    ),
    Setting(
        "EINVOICE_EMBEDDING_MODEL",
        "Path to the sentence-embedding artifact directory the tier-2 index was built against",
    ),
    Setting(
        "EINVOICE_EMBEDDING_THREADS",
        "Threads tier 2's embedding runtime may use; unset lets onnxruntime choose",
    ),
    Setting(
        "EINVOICE_TIER3_THREADS",
        f"Threads the tier-3 model's runtime may use; unset uses {TIER3_DEFAULT_THREADS} or the "
        f"CPUs this process may run on or its container's CPU quota allows, whichever is fewest, "
        f"and 0 lets onnxruntime choose",
    ),
    Setting(
        "EINVOICE_NORMALIZATION",
        "Cache-key normalization name; a change starts the cache cold for the new one",
        default="conservative",
    ),
    Setting(
        "EINVOICE_CACHE_MODE",
        "Which halves of the cache are live: read_write, read_only, write_only, off",
        default="read_write",
    ),
    Setting(
        "EINVOICE_RETENTION_LANDING_DAYS",
        "Days an invoice_landing row is kept before purge",
        default="30",
    ),
    Setting(
        "EINVOICE_RETENTION_DONE_DAYS",
        "Days a DONE item is kept before purge",
        default="90",
    ),
    Setting(
        "EINVOICE_RETENTION_UNCLASSIFIABLE_NUMERIC_DAYS",
        "Days an UNCLASSIFIABLE_NUMERIC item is kept before purge",
        default="90",
    ),
    Setting(
        "EINVOICE_DRIFT_CATEGORY_DIVERGENCE",
        "Jensen-Shannon divergence (base 2) of the last week's categories from the four weeks before it at which the category drift signal fires",
        default="0.05",
    ),
    Setting(
        "EINVOICE_DRIFT_CONFIDENCE_DROP",
        "Drop in a tier's mean top confidence, the last week against the four weeks before it, at which the confidence drift signal fires",
        default="0.05",
    ),
    Setting(
        "EINVOICE_DRIFT_ESCALATION_RISE",
        "Rise in the tier-1 escalation rate, the last week against the four weeks before it, at which the escalation drift signal fires",
        default="0.05",
    ),
    Setting(
        "EINVOICE_DRIFT_MIN_ITEMS",
        "Items each window needs before a drift signal is measured at all",
        default="5000",
    ),
    Setting(
        "EINVOICE_DASHBOARD_REFRESH_SECONDS",
        "Seconds the dashboard keeps a reading before reading again, and re-renders an open page",
        default="60",
    ),
    Setting(
        "EINVOICE_RETENTION_OUT_OF_SCOPE_DAYS",
        "Days an OUT_OF_SCOPE item is kept before purge",
        default="90",
    ),
    Setting(
        "EINVOICE_RETENTION_LOW_CONFIDENCE_DAYS",
        "Days a LOW_CONFIDENCE item is kept before purge",
        default="365",
    ),
    Setting(
        "EINVOICE_RETENTION_FAILED_DAYS",
        "Days a FAILED item is kept before purge",
        default="365",
    ),
    Setting(
        "EINVOICE_RETENTION_REVIEWED_DAYS",
        "Days a REVIEWED item is kept before purge",
        default="365",
    ),
    Setting(
        "EINVOICE_RETENTION_OUTPUT_DAYS",
        "Days a classified_items_output row is kept before purge",
        default="365",
    ),
    Setting(
        "EINVOICE_RETENTION_AUDIT_DAYS",
        "Days an audit_entries row is kept before purge",
        default="365",
    ),
    Setting(
        "EINVOICE_RETENTION_COMMANDS_DAYS",
        "Days a command_runs row is kept before purge",
        default="365",
    ),
    Setting(
        "EINVOICE_WORKER_POLL_SECONDS",
        "Seconds the worker sleeps when idle before looking for work without a wake",
        default="300",
    ),
    Setting(
        "EINVOICE_WORKER_JANITOR_EVERY",
        "Seconds between the worker's janitor passes",
        default="3600",
    ),
    Setting(
        "EINVOICE_WORKER_METRICS_FOLD_EVERY",
        "Seconds between the worker's folds of the dashboard's metric deltas into its rollup",
        default="60",
    ),
    Setting(
        "EINVOICE_WORKER_SNAPSHOT_EVERY",
        "Seconds between the worker's snapshots of the tier-3 backlog for the dashboard's trend",
        default="60",
    ),
    Setting(
        "EINVOICE_WORKER_PURGE_AT",
        "Local time of day (HH:MM) the worker runs purge once daily",
        default="03:30",
    ),
    Setting(
        "EINVOICE_WORKER_TIER3_CHUNK",
        "Items one tier-3 chunk claims before the worker re-checks the higher-priority queues",
        default="200",
    ),
    Setting(
        "EINVOICE_WORKER_OUTPUT_CHUNK",
        "Items one output chunk exports before the worker re-checks the other queues",
        default="5000",
    ),
)

BY_NAME: dict[str, Setting] = {s.name: s for s in SETTINGS}

SECRET_ARGUMENTS = frozenset({"dsn"})


@dataclass(frozen=True)
class ResolvedSetting:
    setting: Setting
    value: str | None
    source: str

    @property
    def display(self) -> str:
        if self.value is None:
            return "(unset)"
        return redact(self.setting.name, self.value)


def _from_pack(setting: Setting, environ: Mapping[str, str]) -> str | None:
    if setting.pack_file is None:
        return None
    path = getattr(current_pack(environ), setting.pack_file)
    return None if path is None else str(path)


def get(name: str, env: Mapping[str, str] | None = None) -> str | None:
    setting = BY_NAME[name]
    environ = os.environ if env is None else env
    return environ.get(name) or setting.default or _from_pack(setting, environ)


def thread_count(name: str, env: Mapping[str, str] | None = None) -> int | None:
    value = get(name, env)
    if value is None:
        return None
    try:
        count = int(value)
    except ValueError:
        raise ValueError(f"{name} must be a whole number of threads, got {value!r}") from None
    if count < 0:
        raise ValueError(f"{name} must not be negative, got {count}")
    return count


def available_cpus(cpu_max: Path = CGROUP_CPU_MAX) -> int:
    cpus = os.process_cpu_count() or 1
    try:
        quota, period = cpu_max.read_text(encoding="utf-8").split()
        return max(1, min(cpus, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError, ZeroDivisionError):
        return cpus


def tier3_threads(
    env: Mapping[str, str] | None = None, *, cpu_max: Path = CGROUP_CPU_MAX
) -> int | None:
    configured = thread_count("EINVOICE_TIER3_THREADS", env)
    if configured is not None:
        return configured or None
    return min(TIER3_DEFAULT_THREADS, available_cpus(cpu_max))


def dashboard_dsn(env: Mapping[str, str] | None = None) -> str | None:
    environ = os.environ if env is None else env
    return environ.get("EINVOICE_DASHBOARD_DSN") or environ.get("EINVOICE_DSN") or None


def source_of(name: str, env: Mapping[str, str] | None = None) -> str:
    for resolved in resolve(env):
        if resolved.setting.name == name:
            return resolved.source
    raise KeyError(name)


def resolve(env: Mapping[str, str] | None = None) -> list[ResolvedSetting]:
    environ = os.environ if env is None else env
    resolved = []
    for setting in SETTINGS:
        if environ.get(setting.name):
            resolved.append(ResolvedSetting(setting, environ[setting.name], "environment"))
        elif setting.default is not None:
            resolved.append(ResolvedSetting(setting, setting.default, "default"))
        elif (from_pack := _from_pack(setting, environ)) is not None:
            resolved.append(ResolvedSetting(setting, from_pack, "country pack"))
        else:
            resolved.append(ResolvedSetting(setting, None, "unset"))
    return resolved


def redact(name: str, value: str) -> str:
    setting = BY_NAME.get(name)
    if setting is None or not setting.secret:
        return value
    try:
        parts = urlsplit(value)
        password = parts.password
    except ValueError:
        return "***"
    if not parts.scheme or not parts.netloc:
        return "***"
    if "@" in parts.path + parts.query + parts.fragment:
        return "***"
    if password is None:
        return value
    userinfo, at, hostinfo = parts.netloc.rpartition("@")
    user = userinfo.partition(":")[0]
    netloc = f"{user}:***{at}{hostinfo}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


PASSWORD_FIELD = re.compile(r"password\s*=\s*(?:'(?:[^'\\]|\\.)*'|[^\s&]+)")

QUOTED = re.compile(r'"([^"]*)"')


def redact_secrets(dsn: str | None, text: str) -> str:
    if not dsn or not text:
        return text
    try:
        password = urlsplit(dsn).password
    except ValueError:
        password = None

    scrubbed = text.replace(dsn, redact("EINVOICE_DSN", dsn))
    for form in {password, unquote(password)} if password else ():
        scrubbed = scrubbed.replace(f":{form}@", ":***@").replace(f'"{form}"', '"***"')
    scrubbed = PASSWORD_FIELD.sub("password=***", scrubbed)
    if _parses(dsn):
        return scrubbed
    return QUOTED.sub(_redact_quoted_fragment(dsn), scrubbed)


def _redact_quoted_fragment(dsn: str) -> Callable[[re.Match[str]], str]:
    def redact_fragment(quoted: re.Match[str]) -> str:
        fragment = quoted[1]
        if fragment in dsn and any(character.isalnum() for character in fragment):
            return '"***"'
        return quoted[0]

    return redact_fragment


def _parses(dsn: str) -> bool:
    import psycopg
    from psycopg.conninfo import conninfo_to_dict

    try:
        conninfo_to_dict(dsn)
    except psycopg.Error:
        return False
    return True


def _json_safe(value):
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def redacted_arguments(arguments: Mapping) -> dict:
    safe: dict = {}
    for key, value in arguments.items():
        if key in SECRET_ARGUMENTS and value is not None:
            safe[key] = redact("EINVOICE_DSN", str(value))
        else:
            safe[key] = _json_safe(value)
    return safe


def render(resolved: Sequence[ResolvedSetting]) -> str:
    width = max(len(r.setting.name) for r in resolved)
    return "\n".join(f"{r.setting.name:<{width}}  {r.display}  [{r.source}]" for r in resolved)
