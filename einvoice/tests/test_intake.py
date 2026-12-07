import re
from pathlib import Path

import pytest
import yaml

from einvoice.intake import (
    INTAKE_RULE_SOURCE,
    IntakeMatch,
    IntakeRulesError,
    load_intake_rules,
    parse_intake_rules,
)
from profiles.pack import current_pack
from taxonomy.schema import Category, Taxonomy, load_taxonomy

TAXONOMY = load_taxonomy(current_pack().taxonomy)
FINANCIAL = "servicios_financieros_y_de_seguros"
FEE = {"name": "bank-fee", "match": r"^cargo\s+por\s+servicio\b", "category": FINANCIAL}
FEE_LINE = "Cargo por servicio cuenta 000012345"


def _raw(**overrides):
    raw = {"version": "v1", "taxonomy_version": "v1", "patterns": [FEE]}
    raw.update(overrides)
    return raw


def test_a_matching_description_takes_the_pattern_name_and_category():
    rules = parse_intake_rules(_raw(), taxonomy=TAXONOMY)

    assert rules.match(FEE_LINE) == IntakeMatch("bank-fee", FINANCIAL)


@pytest.mark.parametrize("description", ["", "   ", "12345", "aceite de oliva", "cargo"])
def test_a_description_no_pattern_matches_does_not_match(description):
    rules = parse_intake_rules(_raw(), taxonomy=TAXONOMY)

    assert rules.match(description) is None


def test_the_lineage_is_the_rules_version_since_every_rule_is_in_the_file():
    rules = parse_intake_rules(_raw(version="v7"), taxonomy=TAXONOMY)

    assert rules.lineage == "v7"
    assert INTAKE_RULE_SOURCE == "intake_rule"


def test_a_families_section_is_refused_with_how_to_rewrite_it():
    with pytest.raises(IntakeRulesError, match=r"'families' section.*as a pattern"):
        parse_intake_rules(_raw(families={"comision": FINANCIAL}), taxonomy=TAXONOMY)


def test_a_category_absent_from_the_taxonomy_is_refused():
    bad = {**FEE, "category": "servicios_bancarios"}

    with pytest.raises(
        IntakeRulesError,
        match=r"pattern 'bank-fee' maps to 'servicios_bancarios', which taxonomy v1 does not have",
    ):
        parse_intake_rules(_raw(patterns=[bad]), taxonomy=TAXONOMY)


def test_rules_written_for_another_taxonomy_are_refused():
    other = Taxonomy(
        version="v2",
        categories=[
            Category(id=FINANCIAL, name="x", description="x"),
        ],
    )

    with pytest.raises(IntakeRulesError, match=r"written against taxonomy v1.*labels against v2"):
        parse_intake_rules(_raw(), taxonomy=other)


@pytest.mark.parametrize("missing", ["version", "taxonomy_version", "patterns"])
def test_a_missing_field_is_refused(missing):
    raw = _raw()
    del raw[missing]

    with pytest.raises(IntakeRulesError, match=rf"missing '{missing}'"):
        parse_intake_rules(raw, taxonomy=TAXONOMY)


def test_an_empty_pattern_list_is_refused():
    with pytest.raises(IntakeRulesError, match=r"'patterns' names no pattern"):
        parse_intake_rules(_raw(patterns=[]), taxonomy=TAXONOMY)


def test_a_file_that_is_not_a_mapping_is_refused(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text("- comision\n", encoding="utf-8")

    with pytest.raises(
        IntakeRulesError, match=rf"^intake rules {re.escape(str(path))} is not a mapping$"
    ):
        load_intake_rules(path, taxonomy=TAXONOMY)


def test_a_file_that_is_not_valid_yaml_is_refused(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text("patterns: [comision\n", encoding="utf-8")

    with pytest.raises(
        IntakeRulesError, match=rf"^intake rules {re.escape(str(path))} is not valid YAML: "
    ):
        load_intake_rules(path, taxonomy=TAXONOMY)


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(IntakeRulesError, match=r"intake rules file not found"):
        load_intake_rules(tmp_path / "absent.yaml", taxonomy=TAXONOMY)


def test_a_file_round_trips_through_the_loader(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump(_raw(version="v9")), encoding="utf-8")

    rules = load_intake_rules(Path(path), taxonomy=TAXONOMY)

    assert rules.version == "v9"


def test_the_first_matching_pattern_wins():
    rules = parse_intake_rules(
        _raw(
            patterns=[
                FEE,
                {"name": "any-cargo", "match": r"cargo", "category": "servicios_profesionales"},
            ]
        ),
        taxonomy=TAXONOMY,
    )
    assert rules.match(FEE_LINE).rule == "bank-fee"
    assert rules.match("otro cargo").rule == "any-cargo"


def test_a_pattern_gives_its_category_on_the_folded_raw_text():
    rules = parse_intake_rules(
        _raw(
            patterns=[
                {
                    "name": "toll",
                    "match": r"^pago (de )?peajes?\b",
                    "category": "servicios_de_transporte",
                }
            ]
        ),
        taxonomy=TAXONOMY,
    )
    assert rules.match("PAGO DE PEAJES CAMION TR07") == IntakeMatch(
        "toll", "servicios_de_transporte", None
    )


def test_an_out_of_scope_pattern_matches_with_its_reason_and_no_category():
    rules = parse_intake_rules(
        _raw(
            patterns=[
                {"name": "dpp", "match": r"^nc desc pp\b", "out_of_scope": "not_goods_or_services"}
            ]
        ),
        taxonomy=TAXONOMY,
    )
    assert rules.match("NC DESC PP 20000001") == IntakeMatch("dpp", None, "not_goods_or_services")


def test_an_out_of_scope_match_stops_a_later_category_pattern():
    rules = parse_intake_rules(
        _raw(
            patterns=[
                {"name": "first", "match": r"^nc desc", "out_of_scope": "not_goods_or_services"},
                {
                    "name": "later",
                    "match": r"desc pp",
                    "category": "servicios_financieros_y_de_seguros",
                },
            ]
        ),
        taxonomy=TAXONOMY,
    )
    assert rules.match("NC DESC PP 1").rule == "first"


def test_the_pattern_sees_accents_folded_and_surrounding_space_stripped():
    rules = parse_intake_rules(
        _raw(
            patterns=[
                {"name": "p", "match": r"^servicio x$", "category": "servicios_profesionales"}
            ]
        ),
        taxonomy=TAXONOMY,
    )
    assert rules.match("  SERVICÍO X ").rule == "p"


@pytest.mark.parametrize(
    "patterns, message",
    [
        (
            [
                {
                    "name": "p",
                    "match": "x",
                    "category": "servicios_profesionales",
                    "out_of_scope": "not_goods_or_services",
                }
            ],
            "exactly one of",
        ),
        ([{"name": "p", "match": "x"}], "exactly one of"),
        ([{"name": "p", "match": "x", "out_of_scope": "bogus"}], "unknown out-of-scope reason"),
        ([{"name": "p", "match": "x", "category": "no_such_category"}], "does not have"),
        ([{"name": "p", "match": "(", "category": "servicios_profesionales"}], "does not compile"),
        (
            [
                {"name": "p", "match": "x", "category": "servicios_profesionales"},
                {"name": "p", "match": "y", "category": "servicios_profesionales"},
            ],
            "duplicate pattern name",
        ),
        ({"name": "p"}, "'patterns' is not a list"),
    ],
)
def test_a_bad_pattern_is_refused_with_its_own_message(patterns, message):
    with pytest.raises(IntakeRulesError, match=message):
        parse_intake_rules(_raw(patterns=patterns), taxonomy=TAXONOMY)


@pytest.mark.parametrize(
    "patterns, message",
    [
        (
            [{"name": "p", "match": "x", "category": "servicios_profesionales"}, "q"],
            r"^intake rules: pattern 1 is not a mapping$",
        ),
        (
            [{"match": "x", "category": "servicios_profesionales"}],
            r"^intake rules: pattern 0 is missing 'name'$",
        ),
        (
            [{"name": "p", "category": "servicios_profesionales"}],
            r"^intake rules: pattern 0 is missing 'match'$",
        ),
    ],
    ids=["not-a-mapping", "no-name", "no-match"],
)
def test_a_malformed_pattern_entry_is_refused_by_its_index(patterns, message):
    with pytest.raises(IntakeRulesError, match=message):
        parse_intake_rules(_raw(patterns=patterns), taxonomy=TAXONOMY)
