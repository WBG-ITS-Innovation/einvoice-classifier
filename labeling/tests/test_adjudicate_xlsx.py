import json

import pytest
from openpyxl import load_workbook

from labeling.__main__ import main
from labeling.adjudicate import (
    ABSTAIN,
    compare_sheets,
    convert_sheet,
    export_blank,
    export_sheet,
    import_sheet,
    merge_decisions,
)
from labeling.io import write_keyed
from labeling.keys import KeyedItem
from taxonomy.schema import load_taxonomy

TAXONOMY = load_taxonomy("profiles/example/taxonomy/v1.yaml")
FIRST, SECOND = TAXONOMY.categories[0], TAXONOMY.categories[1]
P1, P2 = "ollama:gemma3:12b", "ollama:qwen2.5:7b"


def _proposals(tmp_path, keys):
    rows = [
        {
            "key": key,
            "description": key.upper(),
            "proposals": {
                P1: {"category": FIRST.id, "abstained": False},
                P2: {"category": SECOND.id, "abstained": False},
            },
            "agree": False,
        }
        for key in keys
    ]
    path = tmp_path / "gold_proposals.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _export(tmp_path, keys=("cemento gris", "0123")):
    out = tmp_path / "review.xlsx"
    assert export_sheet(_proposals(tmp_path, keys), out, TAXONOMY) == len(keys)
    return out


def _fill(path, decisions, *, out=None):
    wb = load_workbook(path)
    ws = wb["revision"]
    header = [c.value for c in ws[1]]
    for row in ws.iter_rows(min_row=2):
        key = row[header.index("key")].value
        if key in decisions:
            row[header.index("decision")].value = decisions[key]
    wb.save(out or path)
    return out or path


def _header(ws):
    return [c.value for c in ws[1]]


def test_export_writes_the_csv_columns_plus_notes_with_keys_as_text(tmp_path):
    ws = load_workbook(_export(tmp_path))["revision"]
    assert _header(ws) == ["key", "description", P1, P2, "agree", "decision", "notes"]
    keys = [row[0].value for row in ws.iter_rows(min_row=2)]
    assert keys == ["cemento gris", "0123"]
    assert ws["A3"].data_type == "s" and ws["A3"].number_format == "@"
    assert [ws["C2"].value, ws["D2"].value, ws["E2"].value] == [FIRST.name, SECOND.name, "FALSE"], (
        "a proposal shows the name the pick list offers, not the id"
    )


def test_the_decision_list_is_every_category_name_then_the_two_out_of_scope_labels_from_a_hidden_sheet(
    tmp_path,
):
    wb = load_workbook(_export(tmp_path))
    listed = wb["categorias"]
    assert listed.sheet_state == "hidden"
    values = [row[0].value for row in listed.iter_rows(min_row=2)]
    assert values[-2:] == ["No clasificado", "Sin información suficiente"]
    assert sorted(values[:-2]) == sorted(c.name for c in TAXONOMY.categories)
    assert len(values) == len(TAXONOMY.categories) + 2
    destination = wb.defined_names["categorias_validas"].attr_text
    assert destination == f"categorias!$A$2:$A${len(values) + 1}"


def test_the_decision_column_only_accepts_the_list(tmp_path):
    ws = load_workbook(_export(tmp_path))["revision"]
    (validation,) = ws.data_validations.dataValidation
    assert validation.type == "list"
    assert validation.formula1 == "categorias_validas"
    assert validation.errorStyle == "stop" and validation.showErrorMessage
    assert str(validation.sqref) == "F2:F3"


def test_a_pasted_value_off_the_list_is_highlighted(tmp_path):
    ws = load_workbook(_export(tmp_path))["revision"]
    ranges = {str(r.sqref): r.rules for r in ws.conditional_formatting}
    (rule,) = ranges["F2:F3"]
    assert rule.formula == ['AND(F2<>"",COUNTIF(categorias_validas,F2)=0)']


def test_the_sheet_stays_sortable_and_only_the_choices_are_protected(tmp_path):
    wb = load_workbook(_export(tmp_path))
    ws = wb["revision"]
    assert not ws.protection.sheet, "Excel refuses to sort a protected sheet"
    assert ws.auto_filter.ref == "A1:G3"
    assert ws.freeze_panes == "C2"
    assert wb["categorias"].protection.sheet


def test_a_description_that_looks_like_a_formula_is_written_and_read_back_as_text(tmp_path):
    keyed = tmp_path / "keyed.jsonl"
    write_keyed(keyed, [KeyedItem("suma", "=SUMA(A1:A3) cemento", 1)])
    out = tmp_path / "blank.xlsx"
    export_blank(keyed, out, TAXONOMY)
    assert load_workbook(out)["revision"]["B2"].data_type == "s"
    _fill(out, {"suma": FIRST.name})
    assert import_sheet(out, TAXONOMY)[0].description == "=SUMA(A1:A3) cemento"


def test_a_control_character_xlsx_cannot_hold_is_replaced_not_fatal(tmp_path):
    keyed = tmp_path / "keyed.jsonl"
    write_keyed(keyed, [KeyedItem("cemento", "CEMENTO\x0bGRIS", 1)])
    out = tmp_path / "blank.xlsx"
    assert export_blank(keyed, out, TAXONOMY) == 1
    assert load_workbook(out)["revision"]["B2"].value == "CEMENTO�GRIS"


def test_an_empty_proposal_file_writes_a_sheet_with_no_validation(tmp_path):
    out = tmp_path / "review.xlsx"
    (tmp_path / "gold_proposals.jsonl").write_text("", encoding="utf-8")
    assert export_sheet(tmp_path / "gold_proposals.jsonl", out, TAXONOMY) == 0
    ws = load_workbook(out)["revision"]
    assert ws.max_row == 1 and not ws.data_validations.dataValidation


def test_import_reads_a_filled_xlsx_by_name_id_or_abstain(tmp_path):
    path = _fill(_export(tmp_path), {"cemento gris": FIRST.name, "0123": ABSTAIN})
    rows = import_sheet(path, TAXONOMY, guidelines="v1")
    assert [(r.key, r.description, r.category, r.guidelines) for r in rows] == [
        ("cemento gris", "CEMENTO GRIS", FIRST.id, "v1"),
        ("0123", "0123", None, "v1"),
    ]


def test_import_reads_both_out_of_scope_labels_from_an_xlsx_with_their_reasons(tmp_path):
    path = _fill(
        _export(tmp_path), {"cemento gris": "No clasificado", "0123": "Sin información suficiente"}
    )
    rows = import_sheet(path, TAXONOMY)
    assert [(r.key, r.category, r.reason) for r in rows] == [
        ("cemento gris", None, "not_goods_or_services"),
        ("0123", None, "insufficient_information"),
    ]


def test_import_names_the_spreadsheet_row_of_an_unknown_decision(tmp_path):
    path = _fill(_export(tmp_path), {"cemento gris": FIRST.name, "0123": "animales vivoss"})
    with pytest.raises(
        ValueError, match=r"review\.xlsx line 3: unknown decision 'animales vivoss'"
    ):
        import_sheet(path, TAXONOMY)


def test_import_names_the_spreadsheet_row_of_a_blank_decision(tmp_path):
    path = _fill(_export(tmp_path), {"cemento gris": FIRST.name})
    with pytest.raises(ValueError, match=r"review\.xlsx line 3: blank decision for key '0123'"):
        import_sheet(path, TAXONOMY)


def test_a_key_a_spreadsheet_turned_into_a_number_reads_as_text_and_fails_the_key_check(tmp_path):
    path = _export(tmp_path)
    wb = load_workbook(path)
    wb["revision"]["A3"].value = 123
    wb.save(path)
    _fill(path, {"cemento gris": FIRST.name, 123: FIRST.name})
    rows = import_sheet(path, TAXONOMY)
    assert [r.key for r in rows] == ["cemento gris", "123"]


def test_trailing_empty_rows_are_not_read_as_items(tmp_path):
    path = _fill(_export(tmp_path), {"cemento gris": FIRST.name, "0123": FIRST.name})
    wb = load_workbook(path)
    wb["revision"]["G40"].value = None
    wb["revision"]["G40"].number_format = "@"
    wb.save(path)
    assert len(import_sheet(path, TAXONOMY)) == 2


def test_a_name_matches_whatever_its_case(tmp_path):
    path = _fill(
        _export(tmp_path), {"cemento gris": FIRST.name.upper(), "0123": f"  {FIRST.name.lower()} "}
    )
    assert [r.category for r in import_sheet(path, TAXONOMY)] == [FIRST.id, FIRST.id]


def test_a_returned_workbook_whose_answer_sheet_was_renamed_imports(tmp_path):
    path = _fill(_export(tmp_path), {"cemento gris": FIRST.name, "0123": ABSTAIN})
    wb = load_workbook(path)
    wb["revision"].title = "respuesta"
    wb.save(path)
    assert "categorias" in wb.sheetnames
    rows = import_sheet(path, TAXONOMY)
    assert [(r.key, r.category) for r in rows] == [("cemento gris", FIRST.id), ("0123", None)]


def test_a_workbook_with_two_answer_sheets_and_no_revision_sheet_is_refused_by_name(tmp_path):
    path = _export(tmp_path)
    wb = load_workbook(path)
    wb["revision"].title = "respuesta"
    copy = wb.copy_worksheet(wb["respuesta"])
    copy.title = "respuesta2"
    wb.save(path)
    with pytest.raises(
        ValueError, match=r"review\.xlsx has 2 sheets with key, description and decision columns"
    ):
        import_sheet(path, TAXONOMY)


def test_a_workbook_with_no_answer_sheet_is_refused_by_name(tmp_path):
    path = _export(tmp_path)
    wb = load_workbook(path)
    wb["revision"].title = "hoja1"
    wb["hoja1"]["A1"].value = "clave"
    wb.save(path)
    with pytest.raises(
        ValueError,
        match=r"review\.xlsx has no 'revision' sheet and no sheet with key, description and decision columns",
    ):
        import_sheet(path, TAXONOMY)


def test_the_revision_sheet_is_read_even_when_another_sheet_also_qualifies(tmp_path):
    path = _fill(_export(tmp_path), {"cemento gris": FIRST.name, "0123": FIRST.name})
    wb = load_workbook(path)
    other = wb.copy_worksheet(wb["revision"])
    other.title = "borrador"
    header = [c.value for c in other[1]]
    for row in other.iter_rows(min_row=2):
        row[header.index("decision")].value = SECOND.name
    wb.save(path)
    assert [r.category for r in import_sheet(path, TAXONOMY)] == [FIRST.id, FIRST.id]


def test_a_file_that_is_not_a_workbook_is_refused_by_name(tmp_path):
    path = tmp_path / "review.xlsx"
    path.write_text("key,description,decision\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"review\.xlsx is not an xlsx workbook"):
        import_sheet(path, TAXONOMY)


def test_blank_export_writes_an_xlsx_with_the_same_pick_list(tmp_path):
    keyed = tmp_path / "keyed.jsonl"
    write_keyed(keyed, [KeyedItem("arroz", "ARROZ", 1)])
    out = tmp_path / "blank.xlsx"
    assert export_blank(keyed, out, TAXONOMY) == 1
    ws = load_workbook(out)["revision"]
    assert _header(ws) == ["key", "description", "decision", "notes"]
    (validation,) = ws.data_validations.dataValidation
    assert str(validation.sqref) == "C2"


def test_compare_reads_two_xlsx_sheets(tmp_path):
    a = _fill(
        _export(tmp_path),
        {"cemento gris": FIRST.name, "0123": SECOND.name},
        out=tmp_path / "a.xlsx",
    )
    b = _fill(
        _export(tmp_path), {"cemento gris": FIRST.name, "0123": FIRST.name}, out=tmp_path / "b.xlsx"
    )
    report = compare_sheets(a, b, TAXONOMY)
    assert (report.agreed, report.disagreed) == (1, 1)


def test_merge_fills_an_xlsx_and_keeps_its_pick_list(tmp_path):
    into = _export(tmp_path)
    source = _fill(_export(tmp_path), {"0123": SECOND.name}, out=tmp_path / "source.xlsx")
    out = tmp_path / "merged.xlsx"
    assert merge_decisions(into, source, out) == 1
    ws = load_workbook(out)["revision"]
    assert [ws["F2"].value, ws["F3"].value] == [None, SECOND.name]
    assert ws.data_validations.dataValidation and ws.conditional_formatting


def test_merge_refuses_to_change_format(tmp_path):
    into = _export(tmp_path)
    with pytest.raises(ValueError, match="same format"):
        merge_decisions(into, into, tmp_path / "merged.csv")


def test_an_unknown_sheet_format_is_refused_by_name(tmp_path):
    with pytest.raises(ValueError, match=r"review\.ods: a review sheet is \.csv or \.xlsx"):
        export_sheet(_proposals(tmp_path, ["a"]), tmp_path / "review.ods", TAXONOMY)


def test_the_cli_round_trips_an_xlsx(tmp_path):
    proposals = _proposals(tmp_path, ["cemento gris"])
    sheet = tmp_path / "review.xlsx"
    assert main(["adjudicate", "export", "--input", str(proposals), "--output", str(sheet)]) == 0
    _fill(sheet, {"cemento gris": FIRST.name})
    gold = tmp_path / "gold.jsonl"
    assert (
        main(
            [
                "adjudicate",
                "import",
                "--input",
                str(sheet),
                "--output",
                str(gold),
                "--proposals",
                str(proposals),
            ]
        )
        == 0
    )
    assert json.loads(gold.read_text(encoding="utf-8"))["category"] == FIRST.id


REVISION = [
    "key",
    "description",
    "veces_en_el_corpus",
    "consenso",
    "sugerencia_1",
    "votos_1",
    "sugerencia_2",
    "votos_2",
    "decision",
    "nota",
]


def _revision_csv(tmp_path):
    import csv

    path = tmp_path / "revision.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(REVISION)
        writer.writerow(
            [
                "cemento gris",
                "CEMENTO GRIS",
                "12",
                "bajo (empate)",
                FIRST.id,
                "4 de 13",
                ABSTAIN,
                "4 de 13",
                "",
                "",
            ]
        )
        writer.writerow(
            ["0123", "0123", "3", "alto", SECOND.id, "13 de 13", "", "", SECOND.id, "ya revisada"]
        )
    return path


def test_convert_keeps_every_column_in_order_and_uses_nota_as_the_notes_column(tmp_path):
    out = tmp_path / "revision.xlsx"
    assert convert_sheet(_revision_csv(tmp_path), out, TAXONOMY) == 2
    ws = load_workbook(out)["revision"]
    assert _header(ws) == REVISION
    assert [c.value for c in ws[2]] == [
        "cemento gris",
        "CEMENTO GRIS",
        12,
        "bajo (empate)",
        FIRST.name,
        "4 de 13",
        ABSTAIN,
        "4 de 13",
        None,
        None,
    ]
    assert [c.value for c in ws[3]][-2:] == [SECOND.name, "ya revisada"], (
        "a decision already made shows as its name"
    )
    (validation,) = ws.data_validations.dataValidation
    assert str(validation.sqref) == "I2:I3"


def test_a_count_column_is_a_number_so_it_sorts_as_one(tmp_path):
    out = tmp_path / "revision.xlsx"
    convert_sheet(_revision_csv(tmp_path), out, TAXONOMY)
    ws = load_workbook(out)["revision"]
    assert ws["C2"].data_type == "n" and ws["A3"].data_type == "s" and ws["B3"].data_type == "s", (
        "a key or description made of digits stays text"
    )


def test_a_converted_sheet_imports_with_its_decisions(tmp_path):
    out = tmp_path / "revision.xlsx"
    convert_sheet(_revision_csv(tmp_path), out, TAXONOMY)
    _fill(out, {"cemento gris": ABSTAIN})
    assert [(r.key, r.category) for r in import_sheet(out, TAXONOMY)] == [
        ("cemento gris", None),
        ("0123", SECOND.id),
    ]


def test_convert_refuses_a_sheet_without_a_decision_column(tmp_path):
    path = tmp_path / "revision.csv"
    path.write_text("key,description\na,A\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"revision\.csv has no 'decision' column"):
        convert_sheet(path, tmp_path / "revision.xlsx", TAXONOMY)


def test_convert_writes_only_an_xlsx(tmp_path):
    with pytest.raises(ValueError, match=r"convert writes an \.xlsx"):
        convert_sheet(_revision_csv(tmp_path), tmp_path / "copy.csv", TAXONOMY)


def test_the_cli_converts_a_review_csv(tmp_path):
    out = tmp_path / "revision.xlsx"
    assert (
        main(
            ["adjudicate", "convert", "--input", str(_revision_csv(tmp_path)), "--output", str(out)]
        )
        == 0
    )
    assert _header(load_workbook(out)["revision"]) == REVISION


def test_gold_carries_the_source_description_not_the_sheets_copy(tmp_path):
    awkward = "CEMENTO\x0bGRIS\r\n42.5KG\rSACO"
    keyed = tmp_path / "keyed.jsonl"
    write_keyed(keyed, [KeyedItem("cemento gris", awkward, 1)])
    sheet = tmp_path / "blank.xlsx"
    assert main(["adjudicate", "blank", "--input", str(keyed), "--output", str(sheet)]) == 0
    _fill(sheet, {"cemento gris": FIRST.name})
    gold = tmp_path / "gold.jsonl"
    assert (
        main(
            [
                "adjudicate",
                "import",
                "--input",
                str(sheet),
                "--output",
                str(gold),
                "--keys",
                str(keyed),
            ]
        )
        == 0
    )
    assert json.loads(gold.read_text(encoding="utf-8"))["description"] == awkward

    proposals = tmp_path / "gold_proposals.jsonl"
    proposals.write_text(
        json.dumps(
            {
                "key": "cemento gris",
                "description": awkward,
                "proposals": {P1: {"category": FIRST.id, "abstained": False}},
                "agree": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sheet = tmp_path / "review.xlsx"
    assert main(["adjudicate", "export", "--input", str(proposals), "--output", str(sheet)]) == 0
    _fill(sheet, {"cemento gris": FIRST.name})
    assert (
        main(
            [
                "adjudicate",
                "import",
                "--input",
                str(sheet),
                "--output",
                str(gold),
                "--proposals",
                str(proposals),
            ]
        )
        == 0
    )
    assert json.loads(gold.read_text(encoding="utf-8"))["description"] == awkward


def test_a_proposer_named_notes_is_refused(tmp_path):
    path = tmp_path / "gold_proposals.jsonl"
    path.write_text(
        json.dumps(
            {
                "key": "a",
                "description": "a",
                "proposals": {"notes": None},
                "agree": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="collides with a fixed column"):
        export_sheet(path, tmp_path / "review.xlsx", TAXONOMY)


def test_a_csv_export_does_not_need_the_taxonomy(tmp_path):
    proposals = _proposals(tmp_path, ["a"])
    assert (
        main(
            [
                "adjudicate",
                "export",
                "--input",
                str(proposals),
                "--output",
                str(tmp_path / "r.csv"),
                "--taxonomy",
                str(tmp_path / "missing.yaml"),
            ]
        )
        == 0
    )


def test_a_stale_dimension_tag_does_not_hide_rows(tmp_path):
    import re
    import zipfile

    path = _fill(_export(tmp_path), {"cemento gris": FIRST.name, "0123": FIRST.name})
    stale = tmp_path / "stale.xlsx"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(stale, "w") as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                data = re.sub(rb'<dimension ref="[^"]*"', b'<dimension ref="A1"', data)
            dst.writestr(item, data)
    assert len(import_sheet(stale, TAXONOMY)) == 2


def _stale(path, out):
    import re
    import zipfile

    with zipfile.ZipFile(path) as src, zipfile.ZipFile(out, "w") as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename.startswith("xl/worksheets/sheet"):
                data = re.sub(rb'<dimension ref="[^"]*"', b'<dimension ref="A1"', data)
            dst.writestr(item, data)
    return out


def test_a_renamed_answer_sheet_with_a_stale_dimension_tag_imports(tmp_path):
    path = _fill(_export(tmp_path), {"cemento gris": FIRST.name, "0123": SECOND.name})
    wb = load_workbook(path)
    wb["revision"].title = "respuesta"
    wb.save(path)
    stale = _stale(path, tmp_path / "stale.xlsx")
    rows = import_sheet(stale, TAXONOMY)
    assert [(r.key, r.category) for r in rows] == [("cemento gris", FIRST.id), ("0123", SECOND.id)]


def test_a_header_with_surrounding_spaces_is_chosen_and_read_alike(tmp_path):
    path = _fill(_export(tmp_path), {"cemento gris": FIRST.name, "0123": SECOND.name})
    wb = load_workbook(path)
    ws = wb["revision"]
    ws.title = "respuesta"
    header = [c.value for c in ws[1]]
    ws.cell(row=1, column=header.index("decision") + 1).value = "decision "
    ws.cell(row=1, column=header.index("key") + 1).value = " key"
    wb.save(path)
    rows = import_sheet(path, TAXONOMY)
    assert [(r.key, r.category) for r in rows] == [("cemento gris", FIRST.id), ("0123", SECOND.id)]
