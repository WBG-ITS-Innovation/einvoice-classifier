from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml

from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.adapters.postgres.items.reapply import _HELD_AFTER_SQL, _HELD_FIRST_SQL
from einvoice.cli import main
from einvoice.conformance.items.reapply import _hold
from einvoice.tests.test_postgres_adapters import _plan_index_nodes
from einvoice.tests.test_postgres_rollup import _checked
from einvoice.types import Item, ItemState, Prediction, Resettlement
from thresholds.schema import Thresholds

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

pytestmark = pytest.mark.postgres


def _policy_file(tmp_path: Path, *, tau3: float = 0.6, description: str = "read off gold") -> Path:
    path = tmp_path / "policy.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "version": "v9",
                "currency": "XTS",
                "unknown_value_band": "standard",
                "description": description,
                "bands": [
                    {
                        "band_id": "standard",
                        "min_value": 0,
                        "max_value": 1000,
                        "tau1": 0.7,
                        "tau2": 0.6,
                        "tau3": tau3,
                    },
                    {
                        "band_id": "high",
                        "min_value": 1000,
                        "max_value": None,
                        "tau1": 0.9,
                        "tau2": 0.85,
                        "tau3": 0.95,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def _item(invoice_id: str, value: str = "100") -> Item:
    return Item(
        invoice_id=invoice_id,
        line_no=1,
        description="cafe",
        line_value=Decimal(value),
        currency="XTS",
    )


def _output_row(pool: ConnectionPool, invoice_id: str) -> dict[str, object] | None:
    with pool.connection() as conn:
        row = conn.execute(
            """
            SELECT state::text, final_category, final_source, threshold_policy_version,
                   threshold_band_id
              FROM classified_items_output WHERE invoice_id = %s
            """,
            (invoice_id,),
        ).fetchone()
    if row is None:
        return None
    keys = ("state", "category", "source", "policy", "band")
    return dict(zip(keys, row, strict=True))


class TestReapplyCommand:
    @pytest.fixture(autouse=True)
    def _env(
        self, clean_db: ConnectionPool, postgres_dsn: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.pool = clean_db
        monkeypatch.setenv("EINVOICE_DSN", postgres_dsn)
        monkeypatch.setenv("EINVOICE_ACTOR", "operator@example.org")
        self.store = PostgresItemStore(clean_db)

    def test_a_dry_run_counts_by_band_and_writes_nothing(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _hold(self.store, _item("INV-ok"), [Prediction("bebidas", 0.65)])
        _hold(self.store, _item("INV-weak"), [Prediction("bebidas", 0.5)])
        _hold(self.store, _item("INV-big", "5000"), [Prediction("bebidas", 0.65)])

        assert main(["threshold-policy", "reapply", "--policy", str(_policy_file(tmp_path))]) == 0

        out = capsys.readouterr().out
        assert "dry run, nothing written" in out
        assert "held under v1: 3" in out
        assert "standard         DONE via tier3" in out
        assert "high             LOW_CONFIDENCE" in out
        assert "scanned 3; qualify 1; rerun with --apply" in out
        assert self.store.get_result("INV-ok", 1).state is ItemState.LOW_CONFIDENCE

    def test_apply_moves_audits_and_republishes_through_the_normal_output(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _hold(self.store, _item("INV-ok"), [Prediction("bebidas", 0.65)])
        _hold(self.store, _item("INV-weak"), [Prediction("bebidas", 0.5)])
        assert main(["output", "--sink", "postgres"]) == 0
        assert _output_row(self.pool, "INV-ok") == {
            "state": "LOW_CONFIDENCE",
            "category": None,
            "source": "low_confidence",
            "policy": "v1",
            "band": "standard",
        }

        policy = str(_policy_file(tmp_path))
        assert main(["threshold-policy", "reapply", "--policy", policy, "--apply"]) == 0
        assert "moved 1; moved on before the write 0" in capsys.readouterr().out
        assert main(["output", "--sink", "postgres"]) == 0

        assert _output_row(self.pool, "INV-ok") == {
            "state": "DONE",
            "category": "bebidas",
            "source": "tier3",
            "policy": "v9",
            "band": "standard",
        }
        weak = _output_row(self.pool, "INV-weak")
        assert weak is not None
        assert weak["state"] == "LOW_CONFIDENCE"
        with self.pool.connection() as conn:
            kinds = [
                row[0]
                for row in conn.execute(
                    "SELECT kind FROM audit_entries WHERE kind LIKE 'threshold_reapply%%' ORDER BY id"
                ).fetchall()
            ]
            tau3 = conn.execute(
                "SELECT threshold_tau3 FROM invoice_items WHERE invoice_id = 'INV-ok'"
            ).fetchone()
        assert kinds == ["threshold_reapply", "threshold_reapply_run"]
        assert tau3 == (0.6,)

    def test_a_placeholder_policy_is_refused_by_reapply_and_by_load(self, tmp_path: Path) -> None:
        policy = str(_policy_file(tmp_path, description="PLACEHOLDER - fill from the runbook"))

        with pytest.raises(SystemExit, match="is a placeholder"):
            main(["threshold-policy", "reapply", "--policy", policy])
        with pytest.raises(SystemExit, match="is a placeholder"):
            main(["threshold-policy", "load", "--file", policy])

    def test_a_malformed_model_version_is_refused(self, tmp_path: Path) -> None:
        policy = str(_policy_file(tmp_path))

        with pytest.raises(SystemExit, match="--model-version takes TIER=VERSION"):
            main(["threshold-policy", "reapply", "--policy", policy, "--model-version", "t3"])
        with pytest.raises(SystemExit, match="names tier3 twice"):
            main(
                [
                    "threshold-policy",
                    "reapply",
                    "--policy",
                    policy,
                    "--model-version",
                    "tier3=a",
                    "--model-version",
                    "tier3=b",
                ]
            )


def test_resettling_keeps_every_dashboard_rollup_exact(clean_db: ConnectionPool) -> None:
    store = PostgresItemStore(clean_db)
    for n in range(4):
        _hold(store, _item(f"INV-{n}"), [Prediction("bebidas", 0.65)])
    with clean_db.connection() as conn:
        conn.execute("ALTER TABLE predictions_log DISABLE TRIGGER predictions_log_metrics_update")
        conn.execute(
            "UPDATE predictions_log SET escalated = NULL WHERE item_id IN "
            "(SELECT id FROM invoice_items WHERE invoice_id IN ('INV-2', 'INV-3'))"
        )
        conn.execute("ALTER TABLE predictions_log ENABLE TRIGGER predictions_log_metrics_update")
    _checked(clean_db)

    moved = store.resettle(
        [
            Resettlement(
                f"INV-{n}", 1, "bebidas", 0.65, "tier3", Thresholds(0.7, 0.6, 0.6, "standard", "v9")
            )
            for n in range(4)
        ]
    )

    assert len(moved) == 4
    with clean_db.connection() as conn:
        escalated: dict[str, bool] = dict(
            conn.execute(
                "SELECT tier, bool_or(escalated) FROM predictions_log GROUP BY tier"
            ).fetchall()
        )
    assert escalated == {"tier1": True, "tier3": False}
    _checked(clean_db)


def test_the_held_read_walks_its_own_index_by_id(clean_db: ConnectionPool) -> None:
    with clean_db.connection() as conn:
        conn.execute(
            """
            INSERT INTO invoice_items (
                invoice_id, line_no, description, normalized_description, is_numeric_only,
                state, finalized_at, reviewed_at
            )
            SELECT 'BULK-' || g, 1, 'bulk item', 'bulk item', false,
                   CASE WHEN g % 10 = 0 THEN 'LOW_CONFIDENCE'::item_state
                        ELSE 'DONE'::item_state END,
                   now(),
                   CASE WHEN g % 100 = 0 THEN now() END
              FROM generate_series(1, 20000) AS g
            """
        )
        conn.execute("ANALYZE invoice_items")
        conn.commit()
    first = PostgresItemStore(clean_db).held_low_confidence(10)
    assert len(first.items) == 10

    plans = {}
    with clean_db.connection() as conn:
        conn.execute("SET enable_seqscan = off")
        for name, sql, params in (
            ("first", _HELD_FIRST_SQL, {"limit": 100}),
            ("after", _HELD_AFTER_SQL, {"limit": 100, "after": first.cursor}),
        ):
            [[plan]] = conn.execute(f"EXPLAIN (FORMAT JSON) {sql}", params).fetchall()
            plans[name] = _plan_index_nodes(plan)
        conn.rollback()
        conn.execute("RESET enable_seqscan")

    assert {n: [node["Index Name"] for node in found] for n, found in plans.items()} == {
        "first": ["idx_items_held_low_confidence"],
        "after": ["idx_items_held_low_confidence"],
    }
    assert "id >" in str(plans["after"][0].get("Index Cond", ""))
