from __future__ import annotations

from pathlib import Path

MIGRATIONS_DIR = Path(__file__).parent / "migrations"

_LEDGER = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    filename   TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""


def apply_migrations(conn, *, directory: Path | None = None) -> list[str]:
    directory = directory or MIGRATIONS_DIR
    conn.execute(_LEDGER)
    conn.commit()

    applied = {row[0] for row in conn.execute("SELECT filename FROM schema_migrations").fetchall()}
    conn.commit()
    pending = sorted(p for p in directory.glob("*.sql") if p.name not in applied)

    for path in pending:
        with conn.transaction():
            conn.execute(path.read_text(encoding="utf-8"))
            conn.execute("INSERT INTO schema_migrations (filename) VALUES (%s)", (path.name,))
    return [p.name for p in pending]
