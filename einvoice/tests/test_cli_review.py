from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from einvoice import jobs
from einvoice.adapters.postgres.commands import PostgresCommandLog
from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.adapters.postgres.reference import PostgresReferenceStore
from einvoice.cli import audit as cli_audit
from einvoice.cli import main
from einvoice.cli import review as cli_review
from einvoice.conformance.contracts import _result
from einvoice.types import Item, ItemState
from taxonomy.schema import Category, Taxonomy

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool


@pytest.mark.parametrize(
    "decision",
    [[], ["--category", "bebidas", "--out-of-scope", "not_goods_or_services"]],
)
def test_review_submit_takes_exactly_one_decision(
    monkeypatch: pytest.MonkeyPatch, decision: list[str]
) -> None:
    monkeypatch.setenv("EINVOICE_ACTOR", "analyst@example.org")
    monkeypatch.setattr(cli_audit, "_command_log", lambda dsn: (None, None))
    monkeypatch.setattr(cli_review, "_connect", lambda dsn, **kw: pytest.fail("connected"))

    with pytest.raises(SystemExit, match="exactly one of --category and --out-of-scope"):
        main(
            [
                "review",
                "submit",
                "--dsn",
                "postgresql://unused",
                "--invoice-id",
                "INV-1",
                "--line-no",
                "1",
                *decision,
            ]
        )


def test_review_submit_refuses_an_out_of_scope_reason_the_gold_set_does_not_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EINVOICE_ACTOR", "analyst@example.org")
    monkeypatch.setattr(cli_audit, "_command_log", lambda dsn: (None, None))
    monkeypatch.setattr(cli_review, "_connect", lambda dsn, **kw: pytest.fail("connected"))

    with pytest.raises(
        SystemExit, match="'unknown' is not an out-of-scope reason a reviewer can give"
    ):
        main(
            [
                "review",
                "submit",
                "--dsn",
                "postgresql://unused",
                "--invoice-id",
                "INV-1",
                "--line-no",
                "1",
                "--out-of-scope",
                "unknown",
            ]
        )


@pytest.mark.postgres
class TestReviewCommand:
    @pytest.fixture(autouse=True)
    def _env(
        self, clean_db: ConnectionPool, postgres_dsn: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.pool = clean_db
        monkeypatch.setenv("EINVOICE_DSN", postgres_dsn)
        monkeypatch.setenv("EINVOICE_ACTOR", "analyst@example.org")
        monkeypatch.setenv("EINVOICE_TRIGGER", "human")
        reference = PostgresReferenceStore(clean_db)
        reference.load_taxonomy(
            Taxonomy(
                version="v1",
                categories=[
                    Category(id="alimentos", name="Alimentos", description="food"),
                    Category(id="bebidas", name="Bebidas", description="drink"),
                ],
            )
        )
        reference.promote_taxonomy("v1")
        self.store = PostgresItemStore(clean_db)

    def _low_confidence_item(self, invoice_id: str = "INV-1") -> None:
        self.store.insert_items([Item(invoice_id=invoice_id, line_no=1, description="cafe molido")])
        [item] = self.store.claim_pending(1)
        self.store.record_result(
            _result(item, state=ItemState.LOW_CONFIDENCE, category="alimentos")
        )

    def test_it_refuses_a_category_outside_the_active_taxonomy(self) -> None:
        self._low_confidence_item()

        with pytest.raises(SystemExit, match="is not in taxonomy"):
            main(
                [
                    "review",
                    "submit",
                    "--invoice-id",
                    "INV-1",
                    "--line-no",
                    "1",
                    "--category",
                    "not-a-real-category",
                ]
            )

        assert self.store.get_result("INV-1", 1).review is None

    def test_it_refuses_when_no_actor_is_configured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._low_confidence_item()
        monkeypatch.delenv("EINVOICE_ACTOR", raising=False)

        with pytest.raises(SystemExit, match="EINVOICE_ACTOR must name who is reviewing"):
            main(
                [
                    "review",
                    "submit",
                    "--invoice-id",
                    "INV-1",
                    "--line-no",
                    "1",
                    "--category",
                    "bebidas",
                ]
            )

        assert self.store.get_result("INV-1", 1).review is None

    def test_it_refuses_an_item_that_is_not_low_confidence(self) -> None:
        self.store.insert_items([Item(invoice_id="INV-2", line_no=1, description="cafe molido")])
        [item] = self.store.claim_pending(1)
        self.store.record_result(_result(item, state=ItemState.DONE, category="alimentos"))

        with pytest.raises(SystemExit, match="is not awaiting review"):
            main(
                [
                    "review",
                    "submit",
                    "--invoice-id",
                    "INV-2",
                    "--line-no",
                    "1",
                    "--category",
                    "bebidas",
                ]
            )

        assert self.store.get_result("INV-2", 1).final_category == "alimentos"

    def test_an_out_of_scope_line_is_corrected_harvested_and_republished(self) -> None:
        self.store.insert_items(
            [Item(invoice_id="INV-3", line_no=1, description="desc. p/p caja guantes")]
        )
        [item] = self.store.claim_pending(1)
        self.store.record_result(
            dataclasses.replace(
                _result(item, state=ItemState.OUT_OF_SCOPE, category=None),
                final_source="intake_rule",
                model_versions={"intake_rule": "v2"},
                out_of_scope_reason="not_goods_or_services",
                intake_rule="early-payment-discount-template",
            )
        )

        assert (
            main(
                [
                    "review",
                    "submit",
                    "--invoice-id",
                    "INV-3",
                    "--line-no",
                    "1",
                    "--category",
                    "bebidas",
                ]
            )
            == 0
        )
        assert main(["review", "harvest"]) == 0
        assert main(["output", "--sink", "postgres"]) == 0

        assert self.store.example_categories() == ["bebidas"]
        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT state::text, final_category, final_source, out_of_scope_reason,"
                " superseded_out_of_scope_reason, intake_rule FROM classified_items_output"
            ).fetchone()
        assert row == (
            "REVIEWED",
            "bebidas",
            "review",
            None,
            "not_goods_or_services",
            "early-payment-discount-template",
        )

    def test_a_review_written_by_hand_without_a_state_change_still_exports(self) -> None:
        self.store.insert_items(
            [Item(invoice_id="INV-5", line_no=1, description="sdrtr1 - b - r - g")]
        )
        [item] = self.store.claim_pending(1)
        self.store.record_result(
            dataclasses.replace(
                _result(item, state=ItemState.OUT_OF_SCOPE, category=None),
                final_source="intake_rule",
                out_of_scope_reason="insufficient_information",
                intake_rule="reservation-sdrtr",
            )
        )
        with self.pool.connection() as conn:
            conn.execute(
                "UPDATE invoice_items SET reviewed_category = 'bebidas',"
                " reviewed_by = 'analyst@example.org', reviewed_at = now()"
            )

        assert main(["output", "--sink", "postgres"]) == 0

        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT state::text, final_category, out_of_scope_reason,"
                " superseded_out_of_scope_reason FROM classified_items_output"
            ).fetchone()
        assert row == ("REVIEWED", "bebidas", None, "insufficient_information")

    def test_the_refusal_names_both_states_a_review_can_start_from(self) -> None:
        self.store.insert_items([Item(invoice_id="INV-4", line_no=1, description="x")])
        [item] = self.store.claim_pending(1)
        self.store.record_result(_result(item, state=ItemState.DONE, category="alimentos"))

        with pytest.raises(
            SystemExit, match="only a LOW_CONFIDENCE or OUT_OF_SCOPE item can be reviewed"
        ):
            main(
                [
                    "review",
                    "submit",
                    "--invoice-id",
                    "INV-4",
                    "--line-no",
                    "1",
                    "--category",
                    "bebidas",
                ]
            )

    def test_it_records_who_decided_and_leaves_the_pipeline_answer_intact(self) -> None:
        self._low_confidence_item()

        assert (
            main(
                [
                    "review",
                    "submit",
                    "--invoice-id",
                    "INV-1",
                    "--line-no",
                    "1",
                    "--category",
                    "bebidas",
                    "--note",
                    "mislabelled",
                ]
            )
            == 0
        )

        result = self.store.get_result("INV-1", 1)
        assert result.review.category == "bebidas"
        assert result.review.by == "analyst@example.org"
        assert result.review.note == "mislabelled"
        assert result.state is ItemState.REVIEWED
        assert result.final_category == "alimentos"

    def test_review_submit_takes_out_of_scope_instead_of_a_category(self) -> None:
        self._low_confidence_item()

        assert (
            main(
                [
                    "review",
                    "submit",
                    "--invoice-id",
                    "INV-1",
                    "--line-no",
                    "1",
                    "--out-of-scope",
                    "insufficient_information",
                ]
            )
            == 0
        )
        assert main(["review", "harvest"]) == 0
        assert main(["output", "--sink", "postgres"]) == 0

        result = self.store.get_result("INV-1", 1)
        assert result.state is ItemState.OUT_OF_SCOPE
        assert result.review.out_of_scope_reason == "insufficient_information"
        assert self.store.example_count() == 0
        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT state::text, final_category, final_confidence, final_source,"
                " out_of_scope_reason, superseded_out_of_scope_reason, superseded_category,"
                " reviewed_by, reviewed_at IS NOT NULL FROM classified_items_output"
            ).fetchone()
        assert row == (
            "OUT_OF_SCOPE",
            None,
            None,
            "review",
            "insufficient_information",
            None,
            "alimentos",
            "analyst@example.org",
            True,
        )

    def test_an_item_an_intake_rule_ruled_out_of_scope_cannot_be_ruled_again(self) -> None:
        self.store.insert_items([Item(invoice_id="INV-6", line_no=1, description="x")])
        [item] = self.store.claim_pending(1)
        self.store.record_result(
            dataclasses.replace(
                _result(item, state=ItemState.OUT_OF_SCOPE, category=None),
                final_source="intake_rule",
                out_of_scope_reason="insufficient_information",
                intake_rule="reservation-sdrtr",
            )
        )

        with pytest.raises(
            SystemExit, match="only a LOW_CONFIDENCE item can be ruled out of scope"
        ):
            main(
                [
                    "review",
                    "submit",
                    "--invoice-id",
                    "INV-6",
                    "--line-no",
                    "1",
                    "--out-of-scope",
                    "not_goods_or_services",
                ]
            )

        assert self.store.get_result("INV-6", 1).review is None

    def test_a_review_sheet_round_trips_through_the_store(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from openpyxl import load_workbook

        self._low_confidence_item("INV-1")
        self._low_confidence_item("INV-2")
        path = tmp_path / "review.xlsx"

        assert main(["review", "export", "--out", str(path)]) == 0
        wb = load_workbook(path)
        ws = wb.worksheets[0]
        header = [c.value for c in ws[1]]
        for row in ws.iter_rows(min_row=2):
            row[header.index("decision")].value = (
                "Bebidas" if row[0].value == "INV-1" else jobs.REVIEW_OUT_OF_SCOPE_CHOICE
            )
        ws.title = "hecho"
        wb.save(path)
        capsys.readouterr()

        assert main(["review", "import", "--file", str(path)]) == 0
        assert main(["review", "import", "--file", str(path)]) == 1

        assert capsys.readouterr().out.splitlines()[-3:] == [
            "recorded 0, refused 2",
            "INV-1/1: already decided",
            "INV-2/1: already decided",
        ]
        assert self.store.get_result("INV-1", 1).review.category == "bebidas"
        assert self.store.get_result("INV-2", 1).state is ItemState.OUT_OF_SCOPE

    def test_it_writes_a_command_run(self) -> None:
        self._low_confidence_item()

        main(
            ["review", "submit", "--invoice-id", "INV-1", "--line-no", "1", "--category", "bebidas"]
        )

        runs = list(PostgresCommandLog(self.pool).runs("review submit"))
        assert len(runs) == 1
        assert runs[0]["actor"] == "analyst@example.org"


@pytest.mark.postgres
def test_review_submit_refuses_when_no_taxonomy_is_active(
    clean_db: ConnectionPool, postgres_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EINVOICE_DSN", postgres_dsn)
    monkeypatch.setenv("EINVOICE_ACTOR", "analyst@example.org")
    store = PostgresItemStore(clean_db)
    store.insert_items([Item(invoice_id="INV-3", line_no=1, description="cafe")])
    [item] = store.claim_pending(1)
    store.record_result(_result(item, state=ItemState.LOW_CONFIDENCE))

    with pytest.raises(SystemExit, match="no taxonomy is active"):
        main(
            ["review", "submit", "--invoice-id", "INV-3", "--line-no", "1", "--category", "bebidas"]
        )

    assert store.get_result("INV-3", 1).review is None
