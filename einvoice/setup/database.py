from __future__ import annotations

from urllib.parse import quote, unquote, urlsplit, urlunsplit

from einvoice import config
from einvoice.setup.common import (
    COMPOSE_DB_HOST,
    HOST_GATEWAY,
    LOOPBACK_HOSTS,
    NONE,
    PGDATA_VOLUME,
    PLACEHOLDER_PASSWORD,
    QUOTED_TOKEN,
    SetupError,
)
from einvoice.setup.postgres_sizing import (
    GIB,
    SETTINGS,
    VARIABLES,
    postgres_memory,
    postgres_settings,
)
from einvoice.setup.session import Session, _one_line, _writable


def _host(dsn: str | None) -> str | None:
    if not dsn:
        return None
    try:
        return urlsplit(dsn).hostname
    except ValueError:
        return None


def _check_dsn(dsn: str) -> str:
    try:
        parts = urlsplit(dsn)
        host = parts.hostname
    except ValueError:
        raise SetupError("that is not a connection string") from None
    if parts.scheme not in ("postgresql", "postgres") or not host:
        raise SetupError("expected postgresql://user:password@host:5432/database")
    return dsn


def _from_the_host(dsn: str) -> str:
    parts = urlsplit(dsn)
    if parts.hostname != HOST_GATEWAY:
        return dsn
    return urlunsplit(parts._replace(netloc=parts.netloc.replace(HOST_GATEWAY, "localhost")))


def _compose_password(session: Session) -> str:
    if not session.prompter.interactive:
        given = session.prompter.secret("postgres_password", "")
        if given:
            return _writable("postgres_password", "POSTGRES_PASSWORD", given)
    existing = session.existing.get("POSTGRES_PASSWORD")
    if existing and existing != PLACEHOLDER_PASSWORD:
        session.prompter.say("  keeping the POSTGRES_PASSWORD already in the file")
        return existing
    if session.checks.volume_exists():
        if not session.prompter.interactive:
            raise SetupError(
                f"postgres_password: the {PGDATA_VOLUME} volume already exists and keeps the "
                f"password it was created with; give that password, or remove the volume first"
            )
        session.prompter.say(
            f"  the {PGDATA_VOLUME} volume already exists, and Postgres keeps the password it "
            f"was created with, so a new one would lock the stack out"
        )
        while True:
            typed = session.prompter.secret(
                "postgres_password",
                "  Type that password, or press Enter to generate a new one and reset the volume "
                "yourself (deploy/demo/walkthrough.sh reset deletes its data)",
            )
            if not typed:
                break
            try:
                return _writable("postgres_password", "POSTGRES_PASSWORD", typed)
            except SetupError as refusal:
                session.prompter.say(f"  {refusal}")
    session.prompter.say("  generated a new Postgres password")
    return session.checks.new_password()


def configure_database(session: Session) -> None:
    session.prompter.say("\nDatabase")
    kind = session.prompter.ask(
        "database", "Database type", default="postgres", choices=("postgres",)
    )
    existing_dsn = session.existing.get("EINVOICE_DSN")
    existing_host = _host(existing_dsn)
    external_before = existing_host not in (None, COMPOSE_DB_HOST)
    location = session.prompter.ask(
        "database_location",
        "Run Postgres in the stack's own container, or use a server you already have",
        default="external" if external_before else "compose",
        choices=("compose", "external"),
    )
    user = session.existing.get("POSTGRES_USER") or "einvoice"
    name = session.existing.get("POSTGRES_DB") or "einvoice"
    if location == "compose":
        password = _compose_password(session)
        session.set("POSTGRES_PASSWORD", password)
        dsn = f"postgresql://{quote(user, safe='')}:{quote(password, safe='')}@{COMPOSE_DB_HOST}:5432/{quote(name, safe='')}"
        session.set("EINVOICE_DSN", dsn)
        session.note(
            "database", f"{kind}, the stack's own container ({user}@{COMPOSE_DB_HOST}/{name})"
        )
        configure_postgres_sizing(session)
        return
    dsn = _external_dsn(session, existing_dsn if external_before else None)
    session.set("EINVOICE_DSN", dsn)
    placeholder = session.existing.get("POSTGRES_PASSWORD") in (None, "", PLACEHOLDER_PASSWORD)
    if placeholder:
        session.set("POSTGRES_PASSWORD", session.checks.new_password())
    session.note("database", f"{kind}, external ({config.redact('EINVOICE_DSN', dsn)})")


def configure_postgres_sizing(session: Session) -> None:
    current = {name: session.existing[name] for name in VARIABLES if session.existing.get(name)}
    kept = "the sizes already in the file" if current else "compose.yaml's defaults"
    resources = session.checks.host_resources()
    if resources is None:
        session.prompter.say(
            f"  could not read this machine's memory and CPUs; Postgres keeps {kept}"
        )
        session.note("postgres sizing", f"unchanged, {kept}")
        return
    proposed = postgres_settings(resources.memory_bytes, resources.cpus)
    session.prompter.say(
        f"  {resources.source} has {resources.memory_bytes / GIB:.1f} GB and {resources.cpus} "
        f"CPUs; sized for Postgres to use {postgres_memory(resources.memory_bytes) / GIB:.1f} GB "
        f"of it:"
    )
    for setting in SETTINGS:
        now = current.get(setting.variable)
        was = f" (now {now})" if now and now != proposed[setting.variable] else ""
        session.prompter.say(f"    {setting.parameter} = {proposed[setting.variable]}{was}")
    if all(current.get(name) == proposed[name] for name in VARIABLES):
        session.note("postgres sizing", "already sized for this machine")
        return
    choice = session.prompter.ask(
        "postgres_sizing",
        f"  Write these sizes to .env, or keep {kept}",
        default="keep" if current else "write",
        choices=("write", "keep"),
    )
    if choice == "keep":
        session.note("postgres sizing", f"unchanged, {kept}")
        return
    for name in VARIABLES:
        session.set(name, proposed[name])
    session.prompter.say("  takes effect when the postgres container restarts")
    session.note(
        "postgres sizing",
        f"shared_buffers {proposed['EINVOICE_PG_SHARED_BUFFERS']}, for "
        f"{resources.memory_bytes / GIB:.1f} GB and {resources.cpus} CPUs",
    )


def _external_dsn(session: Session, existing: str | None) -> str:
    keep = " (Enter keeps the current one)" if existing else ""
    while True:
        typed = session.prompter.secret(
            "dsn", f"Connection string, as the container will use it{keep}"
        )
        dsn = typed or existing
        if not dsn:
            if not session.prompter.interactive:
                raise SetupError("dsn: an external database needs a connection string")
            session.prompter.say("  a connection string is needed")
            continue
        try:
            _check_dsn(dsn)
            _writable("dsn", "EINVOICE_DSN", dsn)
        except SetupError as refusal:
            if not session.prompter.interactive:
                raise SetupError(f"dsn: {refusal}") from None
            session.prompter.say(f"  {refusal}")
            continue
        if _host(dsn) in LOOPBACK_HOSTS:
            session.prompter.say(
                f"  note: inside a container {_host(dsn)} is the container itself; a server on "
                f"this machine is {HOST_GATEWAY}"
            )
        try:
            reached = session.checks.connect(_from_the_host(dsn))
        except Exception as failure:  # noqa: BLE001 - any failure to connect is reported to the operator
            session.prompter.say(
                f"  could not connect from this machine: {_scrubbed(_one_line(failure), dsn)}"
            )
            choice = session.prompter.ask(
                "database_unreachable",
                "  Try another connection string, or keep this one",
                default="retry" if session.prompter.interactive else None,
                choices=("retry", "keep"),
            )
            if choice == "keep":
                return dsn
            if not session.prompter.interactive:
                raise SetupError(
                    "database_unreachable: retry needs a person; fix dsn, or answer keep"
                ) from None
            existing = None
            continue
        session.prompter.say(f"  connected: {reached}")
        return dsn


DASHBOARD_DSN = "EINVOICE_DASHBOARD_DSN"


def configure_dashboard_dsn(session: Session) -> None:
    existing = session.existing.get(DASHBOARD_DSN)
    keep = "keeps the current one" if existing else "reads the pipeline database"
    while True:
        typed = session.prompter.secret(
            "dashboard_dsn",
            f"Connection string the dashboard reads, such as a read replica's (Enter {keep}, "
            f"'{NONE}' reads the pipeline database)",
        )
        if not typed and existing:
            session.prompter.say("  keeping the dashboard's connection string already in the file")
            session.note("dashboard", f"reads {config.redact(DASHBOARD_DSN, existing)}")
            return
        if not typed or typed == NONE:
            session.set(DASHBOARD_DSN, None)
            session.note("dashboard", "reads the pipeline database")
            return
        kind = _dashboard_reader(session, typed)
        if kind is not None:
            session.set(DASHBOARD_DSN, typed)
            session.note("dashboard", f"reads {config.redact(DASHBOARD_DSN, typed)}, {kind}")
            return


def _dashboard_reader(session: Session, dsn: str) -> str | None:
    try:
        _check_dsn(dsn)
        _writable("dashboard_dsn", DASHBOARD_DSN, dsn)
    except SetupError as refusal:
        if not session.prompter.interactive:
            raise SetupError(f"dashboard_dsn: {refusal}") from None
        session.prompter.say(f"  {refusal}")
        return None
    try:
        reader = session.checks.inspect_reader(_from_the_host(dsn))
    except Exception as failure:  # noqa: BLE001 - any failure to connect is reported to the operator
        session.prompter.say(
            f"  could not connect from this machine: {_scrubbed(_one_line(failure), dsn)}"
        )
        choice = session.prompter.ask(
            "dashboard_unreachable",
            "  Try another connection string, or keep this one",
            default="retry" if session.prompter.interactive else None,
            choices=("retry", "keep"),
        )
        if choice == "keep":
            return "unchecked"
        if not session.prompter.interactive:
            raise SetupError(
                "dashboard_unreachable: retry needs a person; fix dashboard_dsn, or answer keep"
            ) from None
        return None
    if reader.standby:
        session.prompter.say(f"  connected: {reader.server}, a standby (pg_is_in_recovery)")
        return "a standby"
    session.prompter.say(
        f"  connected: {reader.server}, a primary rather than a standby, so the "
        f"dashboard's reads still land on a server that takes writes"
    )
    return "a primary"


def _scrubbed(text: str, dsn: str) -> str:
    try:
        password = urlsplit(dsn).password
    except ValueError:
        password = None
    hidden = text.replace(dsn, config.redact("EINVOICE_DSN", dsn))
    for secret_text in {password, unquote(password or "")} - {None, ""}:
        hidden = hidden.replace(secret_text, "***")  # type: ignore[arg-type]
    return QUOTED_TOKEN.sub('"***"', hidden)
