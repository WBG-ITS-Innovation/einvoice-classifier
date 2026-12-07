import json
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

pytestmark = pytest.mark.postgres

ROOT = Path(__file__).resolve().parents[2]
LOADER = ROOT / "deploy" / "demo" / "load_landing.py"


def _env():
    return {**os.environ, "PYTHONPATH": str(ROOT)}


ROWS = [
    {
        "invoice_id": "DEMO-1",
        "line_no": 1,
        "description": "Cafe molido 1 lb",
        "line_value": "45000.00",
        "currency": "XTS",
        "seller_activity_code": "4711",
    },
    {
        "invoice_id": "DEMO-1",
        "line_no": 2,
        "description": "Servicio de transporte",
        "currency": "XTS",
    },
]


def _write(tmp_path, rows=ROWS):
    path = tmp_path / "landing.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def _run(path, dsn, *extra):
    return subprocess.run(
        [sys.executable, str(LOADER), "--input", str(path), "--dsn", dsn, *extra],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=_env(),
    )


def _landing(pool):
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT invoice_id, line_no, description, line_value, currency,"
            " context->>'seller_activity_code' AS activity, ingested_at"
            " FROM invoice_landing ORDER BY landing_id"
        )
        return cur.fetchall()


def test_it_lands_every_row_unconsumed(clean_db, postgres_dsn, tmp_path):
    result = _run(_write(tmp_path), postgres_dsn)

    assert result.returncode == 0, result.stderr
    rows = _landing(clean_db)
    assert len(rows) == 2
    assert all(row[6] is None for row in rows)


def test_it_lands_a_line_value_as_an_exact_decimal(clean_db, postgres_dsn, tmp_path):
    _run(_write(tmp_path), postgres_dsn)

    rows = _landing(clean_db)
    assert rows[0][3] == Decimal("45000.00")
    assert rows[1][3] is None


def test_it_lands_context_as_queryable_jsonb(clean_db, postgres_dsn, tmp_path):
    _run(_write(tmp_path), postgres_dsn)

    rows = _landing(clean_db)
    assert rows[0][5] == "4711"
    assert rows[1][5] is None


def test_a_second_delivery_lands_duplicates(clean_db, postgres_dsn, tmp_path):
    path = _write(tmp_path)
    _run(path, postgres_dsn)
    _run(path, postgres_dsn)

    assert len(_landing(clean_db)) == 4


def test_a_dry_run_writes_nothing(clean_db, postgres_dsn, tmp_path):
    result = _run(_write(tmp_path), postgres_dsn, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert _landing(clean_db) == []


def test_a_prefix_lands_the_same_file_under_fresh_keys(clean_db, postgres_dsn, tmp_path):
    path = _write(tmp_path)
    _run(path, postgres_dsn)
    _run(path, postgres_dsn, "--invoice-id-prefix", "REPLAY-")

    ids = [row[0] for row in _landing(clean_db)]
    assert ids == ["DEMO-1", "DEMO-1", "REPLAY-DEMO-1", "REPLAY-DEMO-1"]


def test_a_limit_stops_short(clean_db, postgres_dsn, tmp_path):
    _run(_write(tmp_path), postgres_dsn, "--limit", "1")

    assert len(_landing(clean_db)) == 1


def test_it_reports_a_missing_dsn_rather_than_a_traceback(tmp_path):
    env = {k: v for k, v in _env().items() if not k.startswith("EINVOICE_")}
    result = subprocess.run(
        [sys.executable, str(LOADER), "--input", str(_write(tmp_path))],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode != 0
    assert "no database configured" in result.stderr
    assert "Traceback" not in result.stderr


def test_its_output_cannot_break_the_runbook_command_guard(clean_db, postgres_dsn, tmp_path):
    from einvoice.tests.test_documentation import _EINVOICE_COMMAND

    result = _run(_write(tmp_path), postgres_dsn)

    assert not _EINVOICE_COMMAND.findall(result.stdout)
