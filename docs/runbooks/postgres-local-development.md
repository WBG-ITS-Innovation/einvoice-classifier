# Postgres: Local Development Run-Book

Covers running a local Postgres instance for the state-store adapters under `einvoice/adapters/postgres/`, and the test harness that runs against it.

---

## Overview

The state ports - `ItemStore`, `ReferenceStore`, `AuditLog`, `CommandLog`, `RetentionLog`, `LockService`, `Cache`, `Waker` and `MetricsStore` - are defined once in `einvoice/ports/` and implemented twice: the in-memory adapters in `einvoice/adapters/memory/`, and the Postgres adapters under `einvoice/adapters/postgres/`.
The same conformance suite in `einvoice/conformance/` runs against both, so the Postgres tests need a real database, not a mock.

That database is optional for everyday work.
Tests marked `postgres` skip cleanly when no test database is configured, so `pytest` stays green in a fresh checkout with nothing running.
They only execute when you explicitly start the compose service below and point the suite at it.

---

## Prerequisites

- Docker and `docker compose` (this repo uses `docker compose`, the plugin form, not the standalone `docker-compose` binary)
- The Python dependencies installed with `uv sync`, which include `psycopg[binary]` and `psycopg-pool`

See the repository [README](../../README.md) for general environment setup.

---

## Starting the Database

From the project root:

```bash
docker compose -f compose.test.yaml up -d
```

This starts a single `postgres:17` container named for the compose project, publishing port `5432` inside the container to `55432` on the host so it does not collide with a Postgres instance you may already be running locally.
The container has a healthcheck (`pg_isready`), so `docker compose ps` reports `healthy` once it is ready to accept connections - usually within a couple of seconds.

```bash
docker compose -f compose.test.yaml ps
```

---

## Stopping the Database

To pause for the session and pick up with the same data next time, use `stop`, not `down`:

```bash
docker compose -f compose.test.yaml stop
```

This stops the container without removing it, so a later `start` resumes with the same rows and the same schema:

```bash
docker compose -f compose.test.yaml start
```

`down` is not a pause here - see below for why, and use it only when you actually want a reset.

---

## The Two Environment Variables

Two different variables are involved, deliberately kept separate:

| Variable | Read by | Purpose |
|----------|---------|---------|
| `EINVOICE_DSN` | `connection.resolve_dsn()` at runtime | The database the application itself connects to |
| `EINVOICE_TEST_DSN` | `einvoice/tests/conftest.py` | The database the test suite's Postgres fixtures connect to |

For local development against the compose service, export the test variable:

```bash
export EINVOICE_TEST_DSN=postgresql://einvoice:einvoice@localhost:55432/einvoice_test
```

Setting `EINVOICE_DSN` instead has no effect on the tests - it is what `python -m einvoice` commands such as `migrate`, `worker` or `report` connect to when run directly against a database, and `--dsn` overrides it for one command.

---

## Running the Tests

With `EINVOICE_TEST_DSN` exported and the compose service healthy, run just the Postgres-dependent tests:

```bash
./.venv/bin/python -m pytest -m postgres -q
```

Or run the whole suite - Postgres tests included - the same way you always do:

```bash
./.venv/bin/python -m pytest -q
```

### Running everything without a database

Unset `EINVOICE_TEST_DSN` (or simply never set it) and run the suite as normal:

```bash
unset EINVOICE_TEST_DSN
./.venv/bin/python -m pytest -q
```

Every test marked `postgres` skips with a message naming the variable to set, and everything else runs and passes.
This is the state of a fresh checkout.
CI runs both: its `test` job runs the suite with no database, and its `postgres` job starts a `postgres:17` service and runs `pytest -m postgres` against it (`.github/workflows/ci.yml`).

---

## Resetting

`compose.test.yaml` declares no named volume, so Postgres's data directory lives in an anonymous volume tied to the container rather than something `stop`/`start` or `down` can selectively keep or wipe.
`stop`/`start` (above) never touch the container, so the anonymous volume survives with it - that is the only path in this run-book that actually preserves data across a pause.
`down`, with or without `-v`, removes the container. Once the container is gone, nothing references its anonymous volume, so the next `up -d` cannot reattach to it - it creates a brand-new container with a brand-new, empty anonymous volume, and the old one is left behind as a dangling volume rather than reused.
The only difference `-v` makes is whether that orphaned volume is deleted (`-v`) or left dangling on disk to accumulate across cycles (no `-v`). Either way, the result for your data is the same: gone.
`clean_db` (the function-scoped fixture in `conftest.py`) truncates every table before each test that depends on it, so ordinary test runs never need a manual reset at all.

When you do want a genuinely empty database - for example, after changing a migration - prefer `-v` so it does not also leave a dangling volume behind:

```bash
docker compose -f compose.test.yaml down -v
docker compose -f compose.test.yaml up -d
```

---

## Common Issues

| Symptom | Cause | Fix |
|---------|-------|-----|
| Postgres tests skip even though the container is running | `EINVOICE_TEST_DSN` not exported in the current shell | `export EINVOICE_TEST_DSN=postgresql://einvoice:einvoice@localhost:55432/einvoice_test` |
| `connection refused` on port `55432` | Container not started, or not yet healthy | `docker compose -f compose.test.yaml up -d`, then check `docker compose -f compose.test.yaml ps` |
| Port `55432` already in use | Another process (perhaps a previous run of this same container) is bound to it | `docker compose -f compose.test.yaml stop` first (keeps its data), or stop the conflicting process |
| `PytestUnknownMarkWarning` for `postgres` | Running from a directory where `pytest.ini` is not picked up | Run `pytest` from the project root, where `pytest.ini` registers the marker |
