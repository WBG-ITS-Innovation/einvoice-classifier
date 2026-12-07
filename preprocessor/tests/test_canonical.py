import pytest

from preprocessor import canonical
from preprocessor.tier1_cleaning import clean_text
from profiles.pack import current_pack


@pytest.mark.parametrize(
    "raw, family",
    [
        ("Comision Afiliados 000009370012345 Fecha:2026/03/11", None),
        ("Vehiculos de Motor (125000012345)", "vehiculo_referencia"),
        (
            "Vehiculo : AB1234567 HAOJUE XPRESS 000 Serie LC6PCJBJ0T0012345 2026 ROJO-R42",
            "vehiculo_referencia",
        ),
        ("Vehiculo  ME4JK3090SD012345 HONDA NVA NVA110 Serie ME4JK309", "vehiculo_referencia"),
        ("", "empty"),
        ("   ", "empty"),
        ("12345", "numeric_only"),
        ("123-45 / 6.7", "digit_code"),
        ("Arroz fardo 25 lbs", None),
        ("V00360900012345", None),
    ],
)
def test_classify_family(raw, family):
    assert canonical.classify_family(raw) == family


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Vehiculos de Motor (125000012345)", "vehiculos de motor"),
        (
            "Vehiculo : AB1234567 HAOJUE XPRESS 000 Serie LC6PCJBJ0T0012345 2026 ROJO-R42",
            "vehiculo haojue xpress",
        ),
        (
            "Vehiculo  ME4JK3090SD012345 HONDA NVA NVA110 Serie ME4JK309",
            "vehiculo honda nva nva110",
        ),
    ],
)
def test_vehicle_text(raw, expected):
    assert canonical.vehicle_text(raw) == expected
    assert canonical.IDENTIFIED_GOODS["vehiculo_referencia"] is canonical.vehicle_text


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("PANTAL¿N", "PANTALoN"),
        ("PI¿A COLADA", "PIñA COLADA"),
        ("Traje de ni¿o", "Traje de niño"),
        ("PART¿CULAS", "PARTiCULAS"),
        ("QWXZ¿K", "QWXZiK"),
        ("¿Que? a ¿ b", "¿Que? a ¿ b"),
        ("QWX¿Z¿K", "QWXiZiK"),
        ("QW¿X¿Z¿K", "QWiXiZiK"),
    ],
)
def test_repair_mojibake_chooses_the_letter_from_the_vocabulary(raw, expected):
    assert canonical.repair_mojibake(raw) == expected


def test_the_mojibake_vocabulary_is_a_small_set_of_l1_words():
    vocab = canonical.mojibake_vocabulary()
    assert 0 < len(vocab) < 2000
    assert all(clean_text(word) == word and count > 0 for word, count in vocab.items())
    assert canonical.mojibake_vocabulary_file() == current_pack().mojibake_vocabulary


def test_l1_is_clean_text_after_mojibake_repair():
    assert canonical.l1("PART¿CULAS") == "particulas"
    assert canonical.l1("PANTAL¿N") == "pantalon"
    assert canonical.l1("PI¿A") == "pinna"
    for s in ["Grava ½ pulgada", 'Tubo PVC 3/4"', "AÑEJO ÑAME", "Café   con\tleche\n", ""]:
        assert canonical.l1(s) == clean_text(s)


def test_l2_removes_date_tails_and_long_numbers():
    assert (
        canonical.l2_template("comision afiliados 000009370012345 fecha20260311")
        == "comision afiliados"
    )
    assert canonical.l2_template("fecha20250 083 abc") == "abc"
    assert canonical.l2_template("tornillo 3 8 x 2") == "tornillo 3 8 x 2"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("paracetamol 40mg", "paracetamol mg"),
        ("paracetamol 500 mg", "paracetamol mg"),
        ("arroz 25 libras", "arroz lb"),
        ("leche 1 litro", "leche lt"),
        ("tubo 12 x 3 cm", "tubo cm"),
        ("12 x 3", ""),
    ],
)
def test_l3b_measures(text, expected):
    assert canonical.l3b_measures(text) == expected


def test_l3b_collapses_unit_variants_to_one_spelling():
    forms = {canonical.l3b_measures(f"x {v}") for v in canonical._UNIT_FORMS["mg"]}
    assert forms == {"mg"}


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Vehiculos de Motor (125000012345)", "vehiculos de motor"),
        (
            "Vehiculo : AB1234567 HAOJUE XPRESS 000 Serie LC6PCJBJ0T0012345 2026 ROJO-R42",
            "vehiculo haojue xpress",
        ),
        (
            "Vehiculo  ME4JK3090SD012345 HONDA NVA NVA110 Serie ME4JK309",
            "vehiculo honda nva nva110",
        ),
        ("Arroz fardo 25 lbs", "arroz fardo lb"),
        ("PART¿CULAS 500mg", "particulas mg"),
        ("PAGO CARGO MORA   009300001234", "pago cargo mora"),
        ("V00360900012345", "v00360900012345"),
    ],
)
def test_canonical(raw, expected):
    assert canonical.canonical(raw) == expected


def test_canonical_does_not_route():
    assert canonical.canonical("Comision Afiliados 000009370012345") == "comision afiliados"
    assert canonical.canonical("12345") == ""


@pytest.mark.parametrize(
    "raw",
    [
        "PART¿CULAS 500mg",
        "Arroz fardo 25 lbs",
        "Fecha:2025/02/24 abc",
        'Tubo PVC 3/4"',
        "paracetamol 40mg x 10 unidades",
        "OTR. REPSOL 75W90 X LITRO",
        "jose l 5 m gomez",
    ],
)
def test_stages_are_idempotent(raw):
    once1 = canonical.l1(raw)
    assert canonical.l1(once1) == once1
    once2 = canonical.l2_template(once1)
    assert canonical.l2_template(once2) == once2
    once3 = canonical.l3b_measures(once2)
    assert canonical.l3b_measures(once3) == once3


def test_l2_is_idempotent_on_fused_date_tail():
    once = canonical.l2_template("abc del 07al14")
    assert once == "abc"
    assert canonical.l2_template(once) == once


def _write(path, text):
    path.write_bytes(text.encode("utf-8"))
    return path


def test_iter_items_splits_on_crlf_only_and_strips_the_bom(tmp_path):
    path = _write(tmp_path / "c.csv", '﻿TOPAZ T35, "YELLOW"\r\nA\nB\r\nC\rD  \r\n\r\nlast')

    assert list(canonical.iter_items(path)) == ['TOPAZ T35, "YELLOW"', "A\nB", "C\rD  ", "", "last"]


def test_iter_items_does_not_yield_a_phantom_record_after_a_final_crlf(tmp_path):
    path = _write(tmp_path / "c.csv", "a\r\nb\r\n")

    assert list(canonical.iter_items(path)) == ["a", "b"]


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 7, 1 << 20])
def test_iter_items_is_independent_of_chunk_size(tmp_path, chunk_size):
    text = "﻿ñandú\r\nA\nB\r\nC\rD\r\n\r\náéí 10\r\nlast"
    path = _write(tmp_path / "c.csv", text)

    assert list(canonical.iter_items(path, chunk_size=chunk_size)) == [
        "ñandú",
        "A\nB",
        "C\rD",
        "",
        "áéí 10",
        "last",
    ]


def test_iter_items_limit_counts_records(tmp_path):
    path = _write(tmp_path / "c.csv", "a\r\nb\r\nc\r\n")

    assert list(canonical.iter_items(path, limit=2, chunk_size=2)) == ["a", "b"]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("guantes talla l", "guantes talla l"),
        ("media antiembolica rodilla m", "media antiembolica rodilla m"),
        ("correa g c", "correa g c"),
        ("no doc cliente", "no doc cliente"),
        ("jugo manzana cc", "jugo manzana cc"),
        ("perfil negro gal", "perfil negro gal"),
    ],
)
def test_l3b_leaves_a_unit_spelling_with_no_quantity_before_it(text, expected):
    assert canonical.l3b_measures(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("cinta 5 m", "cinta mt"),
        ("pasta 400g", "pasta gr"),
        ("jugo 1 l", "jugo lt"),
        ("motor 52cc", "motor ml"),
        ("huevos 2 doc", "huevos docena"),
        ("pintura 1 gal", "pintura galon"),
    ],
)
def test_l3b_canonicalizes_a_unit_after_a_quantity(text, expected):
    assert canonical.l3b_measures(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("aceite 75w90 l", "aceite 75w90 l"),
        ("tarpaulin 4x5m", "tarpaulin 4x5 mt"),
        ("vidrio templado x mts", "vidrio templado mt"),
        ("uvas por libra", "uvas por lb"),
    ],
)
def test_l3b_quantity_is_a_whole_number_and_only_ambiguous_spellings_need_one(text, expected):
    assert canonical.l3b_measures(text) == expected


def _identity_inputs():
    from einvoice.normalize import CANONICAL, NORMALIZATION_PROBES
    from preprocessor.tier1_cleaning import PROBES

    extra = (
        "Grava ½ pulgada",
        'MAQUINA 2" DE 1.5" Y 10.75"',
        "Folders de 6 divisiones\xa0verde",
        "AÑEJO ÑAME 3/8",
        "Paracetamol 500MG tab",
        "lona 4x5m",
        "talla l",
        "PART¿CULAS Y PI¿A",
        "Comision Afiliados 000009370012345 Fecha:2026/03/11",
        "Café́ ñ – “x”",  # noqa: RUF001 - the en dash is the input under test
    )
    return tuple(NORMALIZATION_PROBES) + tuple(CANONICAL.probes) + tuple(PROBES) + extra


@pytest.mark.parametrize("raw", _identity_inputs())
def test_clean_text_is_the_identity_on_canonical_text(raw):
    text = canonical.canonical(raw)
    assert clean_text(text) == text
