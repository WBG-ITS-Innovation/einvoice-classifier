import pytest

from labeling.__main__ import main
from labeling.io import read_keyed, write_keyed
from labeling.keys import KeyedItem
from labeling.screen import screen


@pytest.mark.parametrize(
    "text,pattern",
    [
        ("Marcos Antonio Rivas, NID 402123456", "national_id"),
        ("LUIS MIGUEL PEÑA SOTO,XA-123456-7,  C2-7 (Desistimiento).", "national_id"),
        ("1FM5K7F8XKGA12345 - FORD EXPLORER LIMITED 2019 - BLANCO", "vin"),
        ("Microsoft 365 Business Basic  usuario.demo@example.com US$7.14", "email"),
        ("maria fernandez 012-555-0142", "phone"),
        ("C. 12 34, Barrio Norte 11801 / (045) 555-0177", "phone"),
        ("ATM:COMISION MENSUAL USO ATM 2025 CTA. 1234509876", "bank_ref"),
    ],
)
def test_flags(text, pattern):
    assert screen(text) == pattern


@pytest.mark.parametrize(
    "text",
    [
        "42D0815        -BANDEJA 6*12.5cm CEDI 64/2",
        "RENOVACION REGISTRO DEL NID 14 03 2024",
        "38MTKLED5167WX52N",
        "Almacenaje En Rack Interior ZZKMB519TA0007264",
        "LAPTOP REACONDICIONADA 14 PULG, PROCESADOR I71200@3.10 COMPLETA",
        "TAPA PARACHOQUE TRAS RH829-310-0672",
        "AIRE DE 24000BTU CTA SEER19 INVERTER",
        "7315528 040-006723-00 KIT TUBO BOMBA",
    ],
)
def test_passes_product_text_that_resembles_a_pattern(text):
    assert screen(text) is None


def test_cli_splits_and_records_the_pattern(tmp_path):
    write_keyed(
        tmp_path / "in.jsonl",
        [
            KeyedItem("a", "maria fernandez 012-555-0142", 1),
            KeyedItem("b", "TAPA PARACHOQUE TRAS RH829-310-0672", 1),
        ],
    )
    assert (
        main(
            [
                "screen",
                "--input",
                str(tmp_path / "in.jsonl"),
                "--kept",
                str(tmp_path / "kept.jsonl"),
                "--screened",
                str(tmp_path / "screened.jsonl"),
            ]
        )
        == 0
    )
    assert [i.key for i in read_keyed(tmp_path / "kept.jsonl")] == ["b"]
    assert '"pattern": "phone"' in (tmp_path / "screened.jsonl").read_text(encoding="utf-8")


def _pack_with(tmp_path, monkeypatch, patterns: str) -> None:
    from profiles.pack import PACK_ENV_VAR

    for name in ("taxonomy.yaml", "policy.yaml"):
        (tmp_path / name).write_text("x\n", encoding="utf-8")
    (tmp_path / "screen.yaml").write_text(patterns, encoding="utf-8")
    (tmp_path / "pack.yaml").write_text(
        "name: xx\ntaxonomy: taxonomy.yaml\nthresholds: policy.yaml\n"
        "screen_patterns: screen.yaml\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(PACK_ENV_VAR, str(tmp_path))


def test_the_packs_patterns_are_tried_first_in_file_order(tmp_path, monkeypatch):
    _pack_with(
        tmp_path,
        monkeypatch,
        "patterns:\n"
        "  - {name: second_id, match: 'ID\\d{4}'}\n"
        "  - {name: first_id, match: 'id\\d{4}', ignore_case: true}\n",
    )

    assert screen("pedido id1234") == "first_id"
    assert screen("pedido ID1234 a usuario.demo@example.com") == "second_id"
    assert screen("usuario.demo@example.com") == "email"


def test_a_pack_with_no_screen_patterns_keeps_only_the_generic_ones(tmp_path, monkeypatch):
    from profiles.pack import PACK_ENV_VAR

    for name in ("taxonomy.yaml", "policy.yaml"):
        (tmp_path / name).write_text("x\n", encoding="utf-8")
    (tmp_path / "pack.yaml").write_text(
        "name: xx\ntaxonomy: taxonomy.yaml\nthresholds: policy.yaml\n", encoding="utf-8"
    )
    monkeypatch.setenv(PACK_ENV_VAR, str(tmp_path))

    assert screen("maria fernandez 012-555-0142") is None
    assert screen("usuario.demo@example.com") == "email"


@pytest.mark.parametrize(
    "patterns, message",
    [
        ("- a list\n", "must be a mapping"),
        ("patterns: []\n", "is missing: patterns"),
        ("patterns: {a: b}\n", "patterns must be a list"),
        ("patterns:\n  - just text\n", "pattern 1 must be a mapping"),
        ("patterns:\n  - {name: a}\n", "pattern 1 is missing: match"),
        (
            "patterns:\n  - {name: a, match: x, colour: blue}\n",
            "pattern 1 has unknown keys: colour",
        ),
        (
            "patterns:\n  - {name: a, match: x}\n  - {name: a, match: y}\n",
            "pattern 2 repeats the name a",
        ),
        ("patterns:\n  - {name: a, match: x, ignore_case: 'yes'}\n", "ignore_case must be true"),
        ("patterns:\n  - {name: a, match: '('}\n", r"pattern 1 \(a\) is not a regular expression"),
    ],
)
def test_a_malformed_screen_patterns_file_is_refused_by_name(
    tmp_path, monkeypatch, patterns, message
):
    from profiles.pack import PackError

    _pack_with(tmp_path, monkeypatch, patterns)

    with pytest.raises(PackError, match=message):
        screen("anything")
