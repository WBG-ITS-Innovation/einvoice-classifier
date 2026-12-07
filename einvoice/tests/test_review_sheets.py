import contextlib
import dataclasses
from decimal import Decimal

import pytest
from openpyxl import load_workbook

from einvoice.adapters.memory import InMemoryItemStore, InMemoryReferenceStore
from einvoice.cli import main
from einvoice.cli import review as cli_review
from einvoice.conformance.contracts import _later, _result
from einvoice.jobs import (
    REVIEW_OUT_OF_SCOPE_CHOICE,
    REVIEW_SHEET_COLUMNS,
    export_reviews,
    import_reviews,
)
from einvoice.sheets import CHOICES_SHEET, SHEET, read_xlsx
from einvoice.types import ABSTAINED, REVIEWER_OUT_OF_SCOPE, Item, ItemState, Prediction
from taxonomy.schema import Category, Taxonomy

TAXONOMY = Taxonomy(
    version="v1",
    categories=[
        Category(id="alimentos", name="Alimentos", description="food"),
        Category(id="bebidas", name="Bebidas", description="drink"),
        Category(id="ferreteria", name="Ferretería", description="hardware"),
    ],
)

ANALYST = "analyst@example.org"
SUGGESTED = (Prediction("bebidas", 0.4),)


def _awaiting(
    store,
    invoice_id,
    *,
    value="250",
    tier3=SUGGESTED,
    description="botella de prueba",
    band="standard",
):
    store.insert_items(
        [
            Item(
                invoice_id=invoice_id,
                line_no=1,
                description=description,
                line_value=None if value is None else Decimal(value),
                currency="XTS",
            )
        ]
    )
    [item] = store.claim_pending(1)
    result = _result(item, state=ItemState.LOW_CONFIDENCE, category=None, band=band)
    store.record_result(
        dataclasses.replace(
            result,
            tier_predictions={
                "tier1": [Prediction("alimentos", 0.31)],
                "tier2": [Prediction("alimentos", 0.2)],
                "tier3": list(tier3),
            },
        )
    )


def _rows(path):
    header, rows = read_xlsx(path, columns=("invoice_id", "line_no", "decision"))
    return header, {row["invoice_id"]: row for _line, row in rows}


def _decide(path, decisions, *, rename=None, notes=None):
    wb = load_workbook(path)
    ws = wb[SHEET]
    header = [c.value for c in ws[1]]
    for row in ws.iter_rows(min_row=2):
        invoice_id = str(row[header.index("invoice_id")].value)
        if invoice_id in decisions:
            row[header.index("decision")].value = decisions[invoice_id]
        if notes and invoice_id in notes:
            row[header.index("notes")].value = notes[invoice_id]
    if rename:
        ws.title = rename
    wb.save(path)


def test_export_prefills_the_suggestion(tmp_path):
    store = InMemoryItemStore()
    _awaiting(store, "INV-low", value="100.50")
    _awaiting(store, "INV-high", value="9000")
    path = tmp_path / "review.xlsx"

    assert export_reviews(store, TAXONOMY, path, limit=10) == 2

    header, rows = _rows(path)
    assert header[: len(REVIEW_SHEET_COLUMNS)] == list(REVIEW_SHEET_COLUMNS)
    assert list(rows) == ["INV-high", "INV-low"]
    assert {k: rows["INV-low"][k] for k in REVIEW_SHEET_COLUMNS} == {
        "invoice_id": "INV-low",
        "line_no": "1",
        "description": "botella de prueba",
        "line_value": "100.50",
        "currency": "XTS",
        "band": "standard",
        "tier1": "Alimentos",
        "tier1_confidence": "0.31",
        "suggestion": "Bebidas",
        "decision": "Bebidas",
    }
    listed = [c.value for c in load_workbook(path)[CHOICES_SHEET]["A"]][1:]
    assert listed == ["Alimentos", "Bebidas", "Ferretería", REVIEW_OUT_OF_SCOPE_CHOICE]


def test_export_prefills_out_of_scope_after_an_abstention(tmp_path):
    store = InMemoryItemStore()
    _awaiting(store, "INV-1", tier3=(Prediction(ABSTAINED, 0.0),))
    _awaiting(store, "INV-2", tier3=())
    store.insert_items(
        [
            Item(
                invoice_id="INV-3",
                line_no=1,
                description="pieza sin nivel tres",
                line_value=Decimal("5"),
            )
        ]
    )
    [item] = store.claim_pending(1)
    store.record_result(_result(item, state=ItemState.LOW_CONFIDENCE, category=None))
    path = tmp_path / "review.xlsx"

    export_reviews(store, TAXONOMY, path, limit=10)

    _header, rows = _rows(path)
    assert rows["INV-1"]["decision"] == REVIEW_OUT_OF_SCOPE_CHOICE
    assert rows["INV-1"]["suggestion"] == REVIEW_OUT_OF_SCOPE_CHOICE
    assert (rows["INV-2"]["suggestion"], rows["INV-2"]["decision"]) == ("", ""), (
        "a tier 3 that answered nothing readable was read as ruling the line out of scope"
    )
    assert rows["INV-3"]["decision"] == ""
    assert rows["INV-3"]["suggestion"] == ""


def test_export_keeps_only_the_bands_asked_for(tmp_path):
    store = InMemoryItemStore()
    _awaiting(store, "INV-std", band="standard")
    _awaiting(store, "INV-high", band="high")
    path = tmp_path / "review.xlsx"

    assert export_reviews(store, TAXONOMY, path, limit=10, bands=["high"]) == 1

    assert list(_rows(path)[1]) == ["INV-high"]


def test_import_records_categories_and_out_of_scope(tmp_path):
    store = InMemoryItemStore()
    _awaiting(store, "INV-1")
    _awaiting(store, "INV-2", tier3=(Prediction(ABSTAINED, 0.0),))
    _awaiting(store, "INV-3")
    path = tmp_path / "review.xlsx"
    export_reviews(store, TAXONOMY, path, limit=10)
    _decide(
        path,
        {"INV-1": "ferreteria", "INV-3": "  Bebidas "},
        rename="mis decisiones",
        notes={"INV-1": "es un tornillo"},
    )

    report = import_reviews(store, TAXONOMY, path, by=ANALYST, at=_later())

    assert (report.recorded, report.refused) == (3, ())
    first = store.get_result("INV-1", 1)
    assert (first.state, first.review.category, first.review.by, first.review.note) == (
        ItemState.REVIEWED,
        "ferreteria",
        ANALYST,
        "es un tornillo",
    )
    second = store.get_result("INV-2", 1)
    assert second.state is ItemState.OUT_OF_SCOPE
    assert (second.review.category, second.review.out_of_scope_reason) == (
        None,
        REVIEWER_OUT_OF_SCOPE,
    )
    assert store.get_result("INV-3", 1).review.category == "bebidas"


def test_import_refuses_rows_by_line_and_records_the_rest(tmp_path):
    store = InMemoryItemStore()
    for invoice_id in ("INV-blank", "INV-unknown", "INV-decided", "INV-ruled", "INV-good"):
        _awaiting(store, invoice_id)
    path = tmp_path / "review.xlsx"
    export_reviews(store, TAXONOMY, path, limit=10)
    _decide(path, {"INV-blank": None, "INV-unknown": "Juguetes", "INV-ruled": "Alimentos"})
    store.record_review("INV-decided", 1, category="alimentos", by="other@example.org", at=_later())
    store.record_review(
        "INV-ruled",
        1,
        out_of_scope_reason=REVIEWER_OUT_OF_SCOPE,
        by="other@example.org",
        at=_later(),
    )

    report = import_reviews(store, TAXONOMY, path, by=ANALYST, at=_later())

    assert report.recorded == 1
    assert dict(report.refused) == {
        "INV-blank/1": "no decision",
        "INV-unknown/1": "'Juguetes' is not a category in taxonomy v1",
        "INV-decided/1": "already decided",
        "INV-ruled/1": "already decided",
    }
    assert store.get_result("INV-good", 1).review.category == "bebidas"
    assert store.get_result("INV-decided", 1).review.by == "other@example.org"
    ruled = store.get_result("INV-ruled", 1)
    assert (ruled.state, ruled.review.out_of_scope_reason) == (
        ItemState.OUT_OF_SCOPE,
        REVIEWER_OUT_OF_SCOPE,
    )


def test_import_refuses_a_row_repeated_and_a_line_never_queued(tmp_path):
    store = InMemoryItemStore()
    _awaiting(store, "INV-1")
    store.insert_items([Item(invoice_id="INV-done", line_no=1, description="pieza terminada")])
    [done] = store.claim_pending(1)
    store.record_result(_result(done, state=ItemState.DONE))
    path = tmp_path / "review.xlsx"
    export_reviews(store, TAXONOMY, path, limit=10)
    wb = load_workbook(path)
    ws = wb[SHEET]
    first = [c.value for c in ws[2]]
    ws.append(first)
    ws.append(["INV-done", 1, *first[2:]])
    ws.append(["INV-missing", 1, *first[2:]])
    ws.append(["INV-1", "uno", *first[2:]])
    wb.save(path)

    report = import_reviews(store, TAXONOMY, path, by=ANALYST, at=_later())

    assert report.recorded == 1
    assert list(report.refused) == [
        ("INV-1/1", "repeats sheet line 2"),
        ("INV-done/1", "not awaiting review; it is DONE"),
        ("INV-missing/1", "no such line"),
        ("INV-1/uno", "line_no 'uno' is not a whole number"),
    ]


def test_import_refuses_a_line_no_past_what_a_line_number_can_hold(tmp_path):
    store = InMemoryItemStore()
    _awaiting(store, "INV-1")
    path = tmp_path / "review.xlsx"
    export_reviews(store, TAXONOMY, path, limit=10)
    wb = load_workbook(path)
    ws = wb[SHEET]
    first = [c.value for c in ws[2]]
    huge = "9" * 30
    ws.append(["INV-1", "2147483648", *first[2:]])
    ws.append(["INV-1", huge, *first[2:]])
    wb.save(path)

    report = import_reviews(store, TAXONOMY, path, by=ANALYST, at=_later())

    assert report.recorded == 1
    assert list(report.refused) == [
        ("INV-1/2147483648", "line_no '2147483648' is out of range"),
        (f"INV-1/{huge}", f"line_no {huge!r} is out of range"),
    ]


class _LosesTheRace(InMemoryItemStore):
    def __init__(self, *, peer_decides: bool):
        super().__init__()
        self.peer_decides = peer_decides

    def record_review(self, invoice_id, line_no, **kwargs):
        if self.peer_decides:
            super().record_review(
                invoice_id, line_no, category="alimentos", by="peer@example.org", at=_later()
            )
            self.peer_decides = False
        return False


@pytest.mark.parametrize("peer_decides", [True, False], ids=["peer-decided", "store-refused"])
def test_import_reads_a_store_refusal_after_its_own_check_as_already_decided(
    tmp_path, peer_decides
):
    store = _LosesTheRace(peer_decides=peer_decides)
    _awaiting(store, "INV-1")
    path = tmp_path / "review.xlsx"
    export_reviews(store, TAXONOMY, path, limit=10)

    report = import_reviews(store, TAXONOMY, path, by=ANALYST, at=_later())

    assert report.recorded == 0
    assert list(report.refused) == [("INV-1/1", "already decided")]


def test_import_refuses_a_sheet_without_its_identifying_columns(tmp_path):
    from einvoice.sheets import write_xlsx

    path = tmp_path / "other.xlsx"
    write_xlsx(
        path,
        ["invoice_id", "decision"],
        [{"invoice_id": "INV-1", "decision": "Bebidas"}],
        ["Bebidas"],
    )

    with pytest.raises(ValueError, match=r"other.xlsx has no 'line_no' column"):
        import_reviews(InMemoryItemStore(), TAXONOMY, path, by=ANALYST, at=_later())


@pytest.fixture
def wired(monkeypatch):
    store = InMemoryItemStore()
    reference = InMemoryReferenceStore()
    monkeypatch.delenv("EINVOICE_DSN", raising=False)
    monkeypatch.setattr(cli_review, "_connect", lambda dsn, **kw: contextlib.nullcontext(object()))
    monkeypatch.setattr(cli_review, "PostgresItemStore", lambda p: store)
    monkeypatch.setattr(cli_review, "PostgresReferenceStore", lambda p: reference)
    return store, reference


def _promoted(reference):
    reference.load_taxonomy(TAXONOMY)
    reference.promote_taxonomy("v1")


def test_review_commands_round_trip_and_report_each_refusal(wired, tmp_path, monkeypatch, capsys):
    store, reference = wired
    _promoted(reference)
    _awaiting(store, "INV-1")
    _awaiting(store, "INV-2")
    path = tmp_path / "review.xlsx"
    monkeypatch.setenv("EINVOICE_ACTOR", ANALYST)

    assert main(["review", "export", "--out", str(path), "--limit", "5"]) == 0
    assert "exported 2" in capsys.readouterr().out
    _decide(path, {"INV-2": "Juguetes"})

    assert main(["review", "import", "--file", str(path)]) == 1

    assert capsys.readouterr().out.splitlines() == [
        "recorded 1, refused 1",
        "INV-2/1: 'Juguetes' is not a category in taxonomy v1",
    ]
    assert store.get_result("INV-1", 1).review.by == ANALYST


def test_import_refuses_without_an_actor(wired, tmp_path, monkeypatch):
    _store, reference = wired
    _promoted(reference)
    monkeypatch.delenv("EINVOICE_ACTOR", raising=False)

    with pytest.raises(SystemExit, match="EINVOICE_ACTOR must name who is reviewing"):
        main(["review", "import", "--file", str(tmp_path / "review.xlsx")])


@pytest.mark.parametrize("command", [["export", "--out", "r.xlsx"], ["import", "--file", "r.xlsx"]])
def test_review_sheets_refuse_without_an_active_taxonomy(wired, monkeypatch, tmp_path, command):
    monkeypatch.setenv("EINVOICE_ACTOR", ANALYST)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit, match="no taxonomy is active; promote one before reviewing"):
        main(["review", *command])


def test_export_refuses_a_path_that_is_not_xlsx(wired, tmp_path):
    _promoted(wired[1])

    with pytest.raises(SystemExit, match=r"review\.csv: a review sheet is written as \.xlsx"):
        main(["review", "export", "--out", str(tmp_path / "review.csv")])


def test_a_taxonomy_whose_names_collide_once_folded_cannot_make_a_sheet(tmp_path):
    clashing = Taxonomy(
        version="v9",
        categories=[
            Category(id="a", name="Ferretería", description="x"),
            Category(id="b", name="ferreteria ", description="y"),
        ],
    )

    with pytest.raises(ValueError, match="taxonomy v9 has two choices named 'ferreteria '"):
        export_reviews(InMemoryItemStore(), clashing, tmp_path / "r.xlsx", limit=1)
