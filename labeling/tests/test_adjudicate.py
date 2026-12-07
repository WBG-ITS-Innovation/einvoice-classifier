import csv
import json

import pytest

from labeling.__main__ import main
from labeling.adjudicate import (
    GoldRow,
    choices,
    compare_sheets,
    export_blank,
    export_sheet,
    import_sheet,
    merge_decisions,
    write_gold,
)
from labeling.io import write_keyed
from labeling.keys import KeyedItem
from taxonomy.schema import load_taxonomy

TAXONOMY = load_taxonomy("profiles/example/taxonomy/v1.yaml")
FIRST = TAXONOMY.categories[0]


P1, P2 = "ollama:gemma3:12b", "ollama:qwen2.5:7b"


def _proposal(key, first, second, description=None, third=None):
    def side(cat):
        return None if cat == "NONE" else {"category": cat, "abstained": cat is None}

    proposals = {P1: side(first), P2: side(second)}
    if third is not None:
        proposals["ollama:phi4:14b"] = side(third)
    present = [p for p in proposals.values() if p is not None]
    agree = None if len(present) < 2 else all(p == present[0] for p in present)
    return {"key": key, "description": description or key, "proposals": proposals, "agree": agree}


def _proposals(tmp_path, rows):
    path = tmp_path / "gold_proposals.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _sheet(tmp_path, rows):
    path = tmp_path / "review.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["key", "description", "decision"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def _read(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def test_export_buckets_disagreements_then_single_opinion_then_agreements(tmp_path):
    rows = [
        _proposal("a1", "alimentos", "alimentos"),
        _proposal("d1", "alimentos", "joyeria"),
        _proposal("s1", "alimentos", "NONE"),
        _proposal("a2", "alimentos", "alimentos"),
        _proposal("d2", "alimentos", "joyeria"),
        _proposal("s2", "NONE", "joyeria"),
    ]
    out = tmp_path / "review.csv"
    assert export_sheet(_proposals(tmp_path, rows), out) == 6
    assert [r["key"] for r in _read(out)] == ["d1", "d2", "s1", "s2", "a1", "a2"]


def test_export_columns_and_blank_decision(tmp_path):
    rows = [
        _proposal("x", "alimentos", "alimentos"),
        _proposal("y", None, "alimentos"),
        _proposal("z", "alimentos", "NONE"),
    ]
    out = tmp_path / "review.csv"
    export_sheet(_proposals(tmp_path, rows), out)
    by_key = {r["key"]: r for r in _read(out)}
    assert list(by_key["x"]) == ["key", "description", P1, P2, "agree", "decision"]
    assert by_key["x"]["decision"] == "" and by_key["x"]["agree"] == "TRUE"
    assert by_key["y"][P1] == "ABSTAIN" and by_key["y"]["agree"] == "FALSE"
    assert by_key["z"][P2] == "" and by_key["z"]["agree"] == ""


def test_export_has_one_column_per_proposer_in_the_rows_order(tmp_path):
    rows = [
        _proposal("x", "alimentos", "alimentos", third="bebidas"),
        _proposal("y", "alimentos", "alimentos", third="alimentos"),
    ]
    out = tmp_path / "review.csv"
    export_sheet(_proposals(tmp_path, rows), out)
    by_key = {r["key"]: r for r in _read(out)}
    assert list(by_key["x"]) == [
        "key",
        "description",
        P1,
        P2,
        "ollama:phi4:14b",
        "agree",
        "decision",
    ]
    assert by_key["x"]["ollama:phi4:14b"] == "bebidas" and by_key["x"]["agree"] == "FALSE"
    assert by_key["y"]["agree"] == "TRUE"


def test_export_refuses_rows_that_list_different_proposers(tmp_path):
    rows = [
        _proposal("x", "alimentos", "alimentos"),
        _proposal("y", "alimentos", "alimentos", third="a"),
    ]
    with pytest.raises(ValueError, match=r"row 'y' lists proposers"):
        export_sheet(_proposals(tmp_path, rows), tmp_path / "review.csv")


def test_export_refuses_a_proposer_named_like_a_fixed_column(tmp_path):
    row = _proposal("x", "alimentos", "alimentos")
    row["proposals"]["agree"] = row["proposals"].pop(P1)
    with pytest.raises(ValueError, match="collides with a fixed column"):
        export_sheet(_proposals(tmp_path, [row]), tmp_path / "review.csv")


def test_import_ignores_the_proposer_columns(tmp_path):
    path = tmp_path / "review.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["key", "description", "whatever", "decision"])
        writer.writeheader()
        writer.writerow({"key": "a", "description": "arroz", "whatever": "x", "decision": FIRST.id})
    assert import_sheet(path, TAXONOMY)[0].category == FIRST.id


def test_round_trip_keeps_commas_quotes_newlines_and_accents(tmp_path):
    awkward = 'aceite, "extra"\nvirgen ñandú'
    out = tmp_path / "review.csv"
    export_sheet(_proposals(tmp_path, [_proposal("k", "alimentos", "alimentos", awkward)]), out)
    assert out.read_bytes().startswith(b"\xef\xbb\xbf")
    rows = _read(out)
    for row in rows:
        row["decision"] = "alimentos"
    sheet = _sheet(
        tmp_path,
        [
            {"key": r["key"], "description": r["description"], "decision": r["decision"]}
            for r in rows
        ],
    )
    assert import_sheet(sheet, TAXONOMY)[0].description == awkward


def test_import_refuses_a_blank_decision_naming_line_and_key(tmp_path):
    sheet = _sheet(tmp_path, [{"key": "a", "description": "arroz", "decision": "  "}])
    with pytest.raises(ValueError, match=r"line 2: blank decision for key 'a'"):
        import_sheet(sheet, TAXONOMY)


def test_import_refuses_an_unknown_decision(tmp_path):
    sheet = _sheet(tmp_path, [{"key": "a", "description": "arroz", "decision": "nonsense"}])
    with pytest.raises(ValueError, match=r"line 2: unknown decision 'nonsense' for key 'a'"):
        import_sheet(sheet, TAXONOMY)


def test_import_refuses_duplicate_keys(tmp_path):
    sheet = _sheet(
        tmp_path,
        [
            {"key": "a", "description": "x", "decision": FIRST.id},
            {"key": "a", "description": "x", "decision": FIRST.id},
        ],
    )
    with pytest.raises(ValueError, match=r"line 3: duplicate key 'a', first on line 2"):
        import_sheet(sheet, TAXONOMY)


def test_import_resolves_id_name_and_abstain(tmp_path):
    sheet = _sheet(
        tmp_path,
        [
            {"key": "a", "description": "a", "decision": FIRST.id},
            {"key": "b", "description": "b", "decision": FIRST.name},
            {"key": "c", "description": "c", "decision": " abstain "},
        ],
    )
    rows = import_sheet(sheet, TAXONOMY)
    assert [r.category for r in rows] == [FIRST.id, FIRST.id, None]
    assert {r.source for r in rows} == {"hitl_review"}


def test_write_gold_writes_null_category_for_abstain(tmp_path):
    out = tmp_path / "gold.jsonl"
    assert write_gold(out, [GoldRow("a", "A", FIRST.id), GoldRow("b", "B", None)]) == 2
    lines = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert lines[1] == {"key": "b", "description": "B", "category": None, "source": "hitl_review"}


def test_cli_export_then_import_end_to_end(tmp_path, capsys):
    proposals = _proposals(
        tmp_path, [_proposal("a", FIRST.id, FIRST.id), _proposal("b", FIRST.id, "NONE")]
    )
    review, gold = tmp_path / "review.csv", tmp_path / "gold.jsonl"
    assert main(["adjudicate", "export", "--input", str(proposals), "--output", str(review)]) == 0
    rows = _read(review)
    filled = [
        {
            "key": r["key"],
            "description": r["description"],
            "decision": "ABSTAIN" if r["key"] == "b" else FIRST.id,
        }
        for r in rows
    ]
    sheet = _sheet(tmp_path, filled)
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
    out = {j["key"]: j for j in map(json.loads, gold.read_text(encoding="utf-8").splitlines())}
    assert out["a"]["category"] == FIRST.id and out["b"]["category"] is None


def _import_cli(tmp_path, proposal_keys, sheet_keys):
    proposals = _proposals(
        tmp_path, [_proposal(k, "alimentos", "alimentos") for k in proposal_keys]
    )
    sheet = _sheet(
        tmp_path, [{"key": k, "description": k, "decision": FIRST.id} for k in sheet_keys]
    )
    return main(
        [
            "adjudicate",
            "import",
            "--input",
            str(sheet),
            "--output",
            str(tmp_path / "g.jsonl"),
            "--proposals",
            str(proposals),
        ]
    )


def test_cli_import_refuses_a_truncated_sheet(tmp_path):
    with pytest.raises(
        SystemExit, match=r"1 proposal keys missing from the sheet, first \['b'\]; 0 sheet keys"
    ):
        _import_cli(tmp_path, ["a", "b"], ["a"])
    assert not (tmp_path / "g.jsonl").exists()


def test_cli_import_refuses_an_extra_sheet_key(tmp_path):
    with pytest.raises(
        SystemExit,
        match=r"0 proposal keys missing.*1 sheet keys not in the proposals, first \['z'\]",
    ):
        _import_cli(tmp_path, ["a"], ["a", "z"])


def test_cli_import_refuses_a_mangled_key_naming_both_sides(tmp_path):
    with pytest.raises(SystemExit, match=r"first \['1e5'\].*first \['100000'\].*number or date"):
        _import_cli(tmp_path, ["a", "1e5"], ["a", "100000"])


def test_cli_import_accepts_matching_keys(tmp_path):
    assert _import_cli(tmp_path, ["a", "b"], ["b", "a"]) == 0
    assert (tmp_path / "g.jsonl").exists()


def test_cli_import_requires_proposals(tmp_path):
    with pytest.raises(SystemExit, match=r"needs exactly one of --proposals or --keys"):
        main(["adjudicate", "import", "--input", "x.csv", "--output", "y.jsonl"])


@pytest.mark.parametrize("missing", ["key", "description", "decision"])
def test_import_refuses_a_missing_header(tmp_path, missing):
    columns = [c for c in ("key", "description", "decision") if c != missing]
    path = tmp_path / "review.csv"
    path.write_text(",".join(columns) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"no '{missing}' column"):
        import_sheet(path, TAXONOMY)


def test_export_refuses_an_old_format_row_naming_the_row(tmp_path):
    old = {
        "key": "k1",
        "description": "d",
        "bedrock": {"category": "a"},
        "local": None,
        "agree": None,
    }
    with pytest.raises(ValueError, match=r"row .k1.*predates the proposals format"):
        export_sheet(_proposals(tmp_path, [old]), tmp_path / "review.csv")


def _write_sheet(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["key", "description", "decision"])
        writer.writeheader()
        writer.writerows(rows)


def test_export_blank_writes_only_key_description_and_an_empty_decision(tmp_path):
    keyed = tmp_path / "pool.jsonl"
    write_keyed(keyed, [KeyedItem("arroz", "ARROZ 5LB", 1), KeyedItem("ron", "RON BACARDI", 1)])
    out = tmp_path / "blank.csv"
    assert export_blank(keyed, out) == 2
    with open(out, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert next(list(r) for r in rows) == ["key", "description", "decision"]
    assert [r["decision"] for r in rows] == ["", ""]


def test_compare_sheets_reports_agreement_and_per_category(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _write_sheet(
        a,
        [
            {"key": "k1", "description": "d", "decision": "alimentos"},
            {"key": "k2", "description": "d", "decision": "alimentos"},
            {"key": "k3", "description": "d", "decision": "ABSTAIN"},
        ],
    )
    _write_sheet(
        b,
        [
            {"key": "k1", "description": "d", "decision": "alimentos"},
            {"key": "k2", "description": "d", "decision": "leche_lacteos_y_huevos"},
            {"key": "k3", "description": "d", "decision": "ABSTAIN"},
        ],
    )
    report = compare_sheets(a, b, TAXONOMY)
    assert report.agreed == 2 and report.disagreed == 1
    assert report.per_category["alimentos"].precision == 0.5


def test_compare_sheets_refuses_sheets_over_different_keys(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _write_sheet(a, [{"key": "k1", "description": "d", "decision": "alimentos"}])
    _write_sheet(b, [{"key": "k2", "description": "d", "decision": "alimentos"}])
    with pytest.raises(ValueError, match="k2"):
        compare_sheets(a, b, TAXONOMY)


def test_merge_decisions_fills_blank_decisions_by_key_and_leaves_the_rest(tmp_path):
    into, source, out = tmp_path / "into.csv", tmp_path / "from.csv", tmp_path / "out.csv"
    with open(into, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["key", "description", "ollama:x", "agree", "decision"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "key": "k1",
                "description": "d",
                "ollama:x": "alimentos",
                "agree": "TRUE",
                "decision": "",
            }
        )
        writer.writerow(
            {
                "key": "k2",
                "description": "d",
                "ollama:x": "alimentos",
                "agree": "TRUE",
                "decision": "",
            }
        )
    _write_sheet(source, [{"key": "k1", "description": "d", "decision": "alimentos"}])
    assert merge_decisions(into, source, out) == 1
    with open(out, newline="", encoding="utf-8-sig") as handle:
        rows = {r["key"]: r for r in csv.DictReader(handle)}
    assert rows["k1"]["decision"] == "alimentos"
    assert rows["k2"]["decision"] == ""
    assert rows["k1"]["ollama:x"] == "alimentos"


def test_merge_decisions_refuses_a_sheet_with_no_decision_column(tmp_path):
    into, source, out = tmp_path / "into.csv", tmp_path / "from.csv", tmp_path / "out.csv"
    with open(into, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["key", "description"])
        writer.writeheader()
        writer.writerow({"key": "k1", "description": "d"})
    _write_sheet(source, [{"key": "k1", "description": "d", "decision": "alimentos"}])
    with pytest.raises(ValueError, match=r"into\.csv has no 'decision' column"):
        merge_decisions(into, source, out)


def test_merge_decisions_refuses_a_source_key_the_sheet_lacks(tmp_path):
    into, source, out = tmp_path / "into.csv", tmp_path / "from.csv", tmp_path / "out.csv"
    _write_sheet(into, [{"key": "k1", "description": "d", "decision": ""}])
    _write_sheet(source, [{"key": "k9", "description": "d", "decision": "alimentos"}])
    with pytest.raises(ValueError, match="k9"):
        merge_decisions(into, source, out)


def test_import_stamps_the_guidelines_version_on_every_gold_row(tmp_path):
    sheet = tmp_path / "s.csv"
    _write_sheet(sheet, [{"key": "k1", "description": "d", "decision": "alimentos"}])
    rows = import_sheet(sheet, TAXONOMY, guidelines="v1")
    assert rows[0].guidelines == "v1"
    out = tmp_path / "gold.jsonl"
    write_gold(out, rows)
    assert json.loads(out.read_text().splitlines()[0])["guidelines"] == "v1"


def test_a_gold_row_without_a_guidelines_version_writes_no_field(tmp_path):
    out = tmp_path / "gold.jsonl"
    write_gold(out, [GoldRow("k", "d", "alimentos")])
    assert "guidelines" not in json.loads(out.read_text().splitlines()[0])


def test_check_keys_against_a_keyed_file_refuses_a_mismatch(tmp_path):
    from labeling.adjudicate import check_keys_against_keyed

    keyed = tmp_path / "probe.jsonl"
    write_keyed(keyed, [KeyedItem("k1", "d", 1), KeyedItem("k2", "d", 1)])
    with pytest.raises(ValueError, match="k2"):
        check_keys_against_keyed(keyed, [GoldRow("k1", "d", "alimentos")])
    check_keys_against_keyed(keyed, [GoldRow("k1", "d", "alimentos"), GoldRow("k2", "d", None)])


def test_cli_blank_writes_a_sheet_with_no_proposals(tmp_path):
    keyed = tmp_path / "pool.jsonl"
    write_keyed(keyed, [KeyedItem("arroz", "ARROZ 5LB", 1), KeyedItem("ron", "RON BACARDI", 1)])
    out = tmp_path / "blank.csv"
    assert main(["adjudicate", "blank", "--input", str(keyed), "--output", str(out)]) == 0
    rows = _read(out)
    assert list(rows[0]) == ["key", "description", "decision"]
    assert [r["decision"] for r in rows] == ["", ""]


def test_cli_compare_prints_agreement_and_writes_the_json_report(tmp_path, capsys):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _write_sheet(a, [{"key": "k1", "description": "d", "decision": "alimentos"}])
    _write_sheet(b, [{"key": "k1", "description": "d", "decision": "alimentos"}])
    report_path = tmp_path / "report.json"
    assert (
        main(
            [
                "adjudicate",
                "compare",
                "--a",
                str(a),
                "--b",
                str(b),
                "--json",
                str(report_path),
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "agreement=1.000 agreed=1 disagreed=0 abstained=0" in printed
    payload = json.loads(report_path.read_text())
    assert payload["agreed"] == 1 and payload["disagreed"] == 0


def test_cli_merge_fills_blank_decisions_from_another_sheet(tmp_path):
    into, source, out = tmp_path / "into.csv", tmp_path / "from.csv", tmp_path / "out.csv"
    _write_sheet(into, [{"key": "k1", "description": "d", "decision": ""}])
    _write_sheet(source, [{"key": "k1", "description": "d", "decision": "alimentos"}])
    assert (
        main(
            [
                "adjudicate",
                "merge",
                "--into",
                str(into),
                "--from",
                str(source),
                "--output",
                str(out),
            ]
        )
        == 0
    )
    rows = {r["key"]: r for r in _read(out)}
    assert rows["k1"]["decision"] == "alimentos"


def test_cli_import_accepts_keys_in_place_of_proposals(tmp_path):
    keyed = tmp_path / "probe.jsonl"
    write_keyed(keyed, [KeyedItem("a", "a", 1), KeyedItem("b", "b", 1)])
    sheet = _sheet(
        tmp_path,
        [
            {"key": "a", "description": "a", "decision": FIRST.id},
            {"key": "b", "description": "b", "decision": FIRST.id},
        ],
    )
    out = tmp_path / "g.jsonl"
    assert (
        main(
            [
                "adjudicate",
                "import",
                "--input",
                str(sheet),
                "--output",
                str(out),
                "--keys",
                str(keyed),
            ]
        )
        == 0
    )
    assert out.exists()


def test_cli_import_stamps_the_guidelines_flag_onto_gold(tmp_path):
    proposals = _proposals(tmp_path, [_proposal("a", FIRST.id, FIRST.id)])
    sheet = _sheet(tmp_path, [{"key": "a", "description": "a", "decision": FIRST.id}])
    out = tmp_path / "g.jsonl"
    assert (
        main(
            [
                "adjudicate",
                "import",
                "--input",
                str(sheet),
                "--output",
                str(out),
                "--proposals",
                str(proposals),
                "--guidelines",
                "v1",
            ]
        )
        == 0
    )
    row = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert row["guidelines"] == "v1"


def test_cli_import_refuses_both_proposals_and_keys(tmp_path):
    proposals = _proposals(tmp_path, [_proposal("a", FIRST.id, FIRST.id)])
    keyed = tmp_path / "probe.jsonl"
    write_keyed(keyed, [KeyedItem("a", "a", 1)])
    sheet = _sheet(tmp_path, [{"key": "a", "description": "a", "decision": FIRST.id}])
    with pytest.raises(SystemExit, match=r"needs exactly one of --proposals or --keys"):
        main(
            [
                "adjudicate",
                "import",
                "--input",
                str(sheet),
                "--output",
                str(tmp_path / "g.jsonl"),
                "--proposals",
                str(proposals),
                "--keys",
                str(keyed),
            ]
        )


def test_cli_names_a_missing_input_without_a_traceback(tmp_path):
    with pytest.raises(SystemExit, match=r"No such file or directory: '.*gold_proposals\.jsonl'"):
        main(
            [
                "adjudicate",
                "export",
                "--input",
                str(tmp_path / "gold_proposals.jsonl"),
                "--output",
                str(tmp_path / "review.xlsx"),
            ]
        )


def _one_decision(tmp_path, decision):
    return _sheet(tmp_path, [{"key": "a", "description": "arroz", "decision": decision}])


@pytest.mark.parametrize(
    "decision,reason",
    [
        ("No clasificado", "not_goods_or_services"),
        ("No Clasificado", "not_goods_or_services"),
        (" no clasificado ", "not_goods_or_services"),
        ("Sin información suficiente", "insufficient_information"),
        ("sin informacion suficiente", "insufficient_information"),
    ],
)
def test_an_out_of_scope_label_imports_with_its_reason(tmp_path, decision, reason):
    rows = import_sheet(_one_decision(tmp_path, decision), TAXONOMY)
    assert (rows[0].category, rows[0].reason) == (None, reason)


def test_abstain_still_imports_with_no_reason(tmp_path):
    rows = import_sheet(_one_decision(tmp_path, "ABSTAIN"), TAXONOMY)
    assert (rows[0].category, rows[0].reason) == (None, None)


def test_a_category_imports_with_no_reason(tmp_path):
    rows = import_sheet(_one_decision(tmp_path, FIRST.id), TAXONOMY)
    assert (rows[0].category, rows[0].reason) == (FIRST.id, None)


def test_the_unknown_decision_message_names_both_labels(tmp_path):
    with pytest.raises(
        ValueError,
        match=r"not a taxonomy id, name, No clasificado, Sin información suficiente or ABSTAIN",
    ):
        import_sheet(_one_decision(tmp_path, "nonsense"), TAXONOMY)


def test_the_pick_list_ends_with_both_labels_and_does_not_offer_abstain():
    listed = choices(TAXONOMY)
    assert listed[-2:] == ["No clasificado", "Sin información suficiente"]
    assert "ABSTAIN" not in listed
    assert len(listed) == len(TAXONOMY.categories) + 2


def test_a_gold_row_written_with_a_reason_carries_it_and_one_without_omits_it(tmp_path):
    out = tmp_path / "gold.jsonl"
    write_gold(
        out,
        [
            GoldRow("a", "A", None, reason="not_goods_or_services"),
            GoldRow("b", "B", None),
            GoldRow("c", "C", FIRST.id),
        ],
    )
    lines = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert [line.get("reason", "absent") for line in lines] == [
        "not_goods_or_services",
        "absent",
        "absent",
    ]
