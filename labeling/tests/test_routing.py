import re

import pytest

from einvoice.intake import IntakePattern, IntakeRules
from labeling.keys import KeyedItem
from labeling.normalize import LABELING
from labeling.routing import RULES, Outcome, Rule, route
from taxonomy.schema import load_taxonomy


def item(key, count=1):
    return KeyedItem(key=key, representative=key, raw_count=count)


def raw(text, count=1):
    return KeyedItem(key=LABELING.apply(text), representative=text, raw_count=count)


def rules_mapping(**families):
    match = {"comision": r"^comision\b", "trn_ach": r"^trn.?ach\b"}
    patterns = tuple(
        IntakePattern(name, re.compile(match[name]), category, None)
        for name, category in families.items()
    )
    return IntakeRules(version="t", taxonomy_version="v1", patterns=patterns)


FINANCIAL = "servicios_financieros_y_de_seguros"


@pytest.mark.parametrize(
    "text, pattern, category",
    [
        ("Cargo por servicio mensual cuenta 0012345", "bank-service-charge", FINANCIAL),
        ("Comision por tarjeta Visa 03/2026", "card-commission", FINANCIAL),
        (
            "Viaticos viaje 2026-03-11",
            "per-diem",
            "servicios_de_viajes_alimentacion_alojamiento_y_entretenimiento",
        ),
        ("Pago de peajes autopista marzo", "toll", "servicios_de_transporte"),
    ],
)
def test_an_intake_pattern_is_resolved_to_the_category_its_rules_file_names(
    text, pattern, category
):
    result = route(raw(text))
    assert result.outcome is Outcome.RESOLVED
    assert result.category == category
    assert result.rule == f"intake-{pattern}"


def test_an_intake_pattern_is_matched_on_the_raw_representative_not_the_key():
    rules = IntakeRules(
        version="t",
        taxonomy_version="v1",
        patterns=(IntakePattern("ref", re.compile(r"^ref\s+\d{6}\b"), "alimentos", None),),
    )
    keyed = raw("REF 202603 mantenimiento")
    assert "202603" not in keyed.key
    assert route(keyed, intake=rules).rule == "intake-ref"


def test_the_category_comes_from_the_rules_file_passed():
    rules = rules_mapping(comision="alimentos")
    result = route(raw("Comision Afiliados 000009370012345 Fecha:2026/03/11"), intake=rules)
    assert (result.outcome, result.category) == (Outcome.RESOLVED, "alimentos")


def test_a_family_the_rules_file_leaves_unmapped_falls_through_to_the_rules():
    rules = rules_mapping(trn_ach="alimentos")
    result = route(
        raw("Comision Afiliados 000009370012345 Fecha:2026/03/11 descuento"), intake=rules
    )
    assert (result.outcome, result.rule) == (Outcome.OUT_OF_SCOPE, "early-payment-discount")


def test_an_empty_key_is_out_of_scope_without_consulting_a_rule():
    assert route(item("")).outcome is Outcome.OUT_OF_SCOPE
    assert route(item("")).rule == "empty-after-normalization"
    assert route(raw("7-20000067890 0.15")).rule == "empty-after-normalization"


@pytest.mark.parametrize(
    "text, rule",
    [
        ("DESCUENTO POR PRONTO PAGO FACT 73940", "early-payment-discount"),
        ("Nota Crédito Descuento por pronto pago sobre factura E310000067890", "credit-note"),
    ],
)
def test_administrative_lines_outside_the_template_families_are_out_of_scope(text, rule):
    result = route(raw(text))
    assert (result.outcome, result.rule) == (Outcome.OUT_OF_SCOPE, rule)


@pytest.mark.parametrize(
    "key, rule",
    [
        ("descuentos por pronto pago", "early-payment-discount"),
        ("notas de credito manual", "credit-note"),
    ],
)
def test_the_plural_or_singular_a_rule_used_to_miss_now_routes_out(key, rule):
    result = route(item(key))
    assert result.outcome is Outcome.OUT_OF_SCOPE
    assert result.rule == rule


@pytest.mark.parametrize(
    "text, key",
    [
        ("V00130800001234", "v00130800001234"),
        ("VEH-2-6834-481339", "veh26834481339"),
        ("N/C:VK58-3311", "ncvk583311"),
        (
            "ABCU-1234565/MSKU-7654321/MSKU-2468013/TCLU-1357924",
            "abcu1234565msku7654321msku2468013tclu1357924",
        ),
        ("P7-15 TN602 120324", "p715 tn602"),
        ("IR3 202506", "ir3"),
        ("[51283] 51283 - P-60", "p60"),
    ],
)
def test_a_key_made_only_of_codes_routes_out(text, key):
    keyed = raw(text)
    assert keyed.key == key
    result = route(keyed)
    assert (result.outcome, result.rule) == (Outcome.OUT_OF_SCOPE, "code-only")


@pytest.mark.parametrize(
    "text",
    [
        "3175/PARRILLA",
        "13/GARRAFONES",
        "AJI.ANCHO/6OZ./MX  (512 | )",
        "ANALGES\u00bf500 X 20",
        "518824 Monitor24",
    ],
)
def test_a_word_fused_to_a_code_keeps_the_key_with_a_labeller(text):
    keyed = raw(text)
    assert all(re.search(r"\d", t) for t in keyed.key.split())
    assert route(keyed).outcome is Outcome.PASS_THROUGH


@pytest.mark.parametrize(
    "text",
    [
        "FLETE 2093340011,P:0.42",
        "VEST 4172806K",
        "R CB418 31-4 150324",
    ],
)
def test_a_key_with_a_word_beside_its_codes_passes_through(text):
    no_intake = rules_mapping()
    assert route(raw(text), intake=no_intake).outcome is Outcome.PASS_THROUGH


@pytest.mark.parametrize(
    "text, key",
    [
        ("XR-90 7.5OZ", "xr90 oz"),
        ("5Star 2Lts", "5star lt"),
        ("ROLLO 48 C-300", "rollo c300"),
        ("CAJAS 16 X 12 X 4", "caja"),
    ],
)
def test_a_unit_word_is_a_word_not_a_code(text, key):
    keyed = raw(text)
    assert keyed.key == key
    assert route(keyed).outcome is Outcome.PASS_THROUGH


def test_an_ordinary_product_passes_through():
    result = route(raw("Aceite de girasol refinado 900ML"))
    assert result.outcome is Outcome.PASS_THROUGH
    assert result.category is None


def test_no_rule_restates_a_template_family():
    names = {rule.name for rule in RULES}
    assert not names & {"insurance-authorization", "ach-reversal"}


def test_every_rule_names_itself():
    for rule in RULES:
        assert rule.name and rule.name == rule.name.strip()


def test_rule_names_are_unique():
    names = [rule.name for rule in RULES]
    assert len(names) == len(set(names))


def test_a_resolved_rule_names_a_real_category():
    known = {c.id for c in load_taxonomy("profiles/example/taxonomy/v1.yaml").categories}
    for rule in RULES:
        if rule.category is not None:
            assert rule.category in known, f"rule {rule.name} names {rule.category}"


def test_the_category_check_catches_a_rule_naming_no_real_category():
    known = {c.id for c in load_taxonomy("profiles/example/taxonomy/v1.yaml").categories}
    rules = (*RULES, Rule("fabricated", re.compile(r"x"), Outcome.RESOLVED, "no_such_category"))
    with pytest.raises(AssertionError):
        for rule in rules:
            if rule.category is not None:
                assert rule.category in known


def test_an_out_of_scope_pattern_routes_out_with_its_reason():
    r = route(raw("Segun anexo"))
    assert (r.outcome, r.category, r.rule, r.reason) == (
        Outcome.OUT_OF_SCOPE,
        None,
        "intake-see-attachment",
        "insufficient_information",
    )


def test_a_not_goods_pattern_routes_out_with_the_not_goods_reason():
    r = route(raw("Reposicion de caja chica No. 14"))
    assert (r.outcome, r.rule, r.reason) == (
        Outcome.OUT_OF_SCOPE,
        "intake-petty-cash",
        "not_goods_or_services",
    )


@pytest.mark.parametrize(
    "text",
    ["Nota de credito comision mayo", "NOTA DE CREDITO POR INTERESES"],
)
def test_a_credit_note_naming_a_commission_or_interest_stays_out_of_scope(text):
    r = route(raw(text))
    assert (r.outcome, r.rule, r.reason) == (
        Outcome.OUT_OF_SCOPE,
        "credit-note",
        "not_goods_or_services",
    )


def test_the_empty_key_carries_the_not_goods_reason():
    assert route(item("")).reason == "not_goods_or_services"


def test_every_remaining_rule_carries_the_not_goods_reason():
    assert all(r.reason == "not_goods_or_services" for r in RULES)


def test_a_resolved_or_passed_through_row_has_no_reason():
    assert route(raw("Cargo por servicio mensual cuenta 0012345")).reason is None
    assert route(raw("Aceite de girasol refinado 900ML")).reason is None


def test_the_promoted_rules_are_gone_from_rules():
    assert [r.name for r in RULES] == ["credit-note", "early-payment-discount", "code-only"]
