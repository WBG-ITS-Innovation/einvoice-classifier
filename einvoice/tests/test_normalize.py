import pytest

from einvoice.normalize import (
    AGGRESSIVE,
    CONSERVATIVE,
    DEFAULT_NORMALIZATION,
    NORMALIZATION_PROBES,
    behaviour_fingerprint,
    get_normalization,
    is_numeric_only,
    normalize,
)


def test_default_is_the_conservative_hld_form():
    assert DEFAULT_NORMALIZATION is CONSERVATIVE
    assert CONSERVATIVE.name == "conservative"


def test_conservative_normalizes_case_and_whitespace():
    assert normalize("  ACEITE   DE   OLIVA  ") == "aceite de oliva"


def test_conservative_preserves_accents():
    assert normalize("Café Molido") == "café molido"


def test_conservative_preserves_punctuation():
    assert normalize("ACEITE, OLIVA (1L)") == "aceite, oliva (1l)"


def test_conservative_preserves_stopwords_and_quantities():
    assert normalize("ACEITE DE OLIVA 1L REF-4471") == "aceite de oliva 1l ref-4471"


def test_conservative_is_idempotent():
    once = normalize("  Café  Molido  ")
    assert normalize(once) == once


def test_aggressive_is_available_and_strips_more():
    aggressive = normalize("Café Molido", config=AGGRESSIVE)

    assert "é" not in aggressive
    assert aggressive != normalize("Café Molido")


def test_get_normalization_resolves_by_name():
    assert get_normalization("conservative") is CONSERVATIVE
    assert get_normalization("aggressive") is AGGRESSIVE


def test_get_normalization_rejects_an_unknown_name():
    with pytest.raises(ValueError, match="unknown normalization"):
        get_normalization("consrvative")


@pytest.mark.parametrize(
    "text",
    ["12345", "1.234,56", "  42  ", "", "   ", "---", "1-2-3", "$ 1,000.00"],
)
def test_is_numeric_only_detects_text_with_no_letters(text):
    assert is_numeric_only(text) is True


@pytest.mark.parametrize("text", ["aceite", "1L", "a1", "ñ", "café"])
def test_is_numeric_only_is_false_when_any_letter_is_present(text):
    assert is_numeric_only(text) is False


def test_empty_description_is_numeric_only():
    assert is_numeric_only("") is True
    assert is_numeric_only("   ") is True


def test_the_fingerprint_is_stable_across_calls():
    assert behaviour_fingerprint(CONSERVATIVE) == behaviour_fingerprint(CONSERVATIVE)
    assert len(behaviour_fingerprint(CONSERVATIVE)) == 64


def test_the_fingerprint_differs_between_the_shipped_configs():
    assert behaviour_fingerprint(CONSERVATIVE) != behaviour_fingerprint(AGGRESSIVE)


def test_the_probes_actually_discriminate_the_shipped_configs():
    assert any(
        CONSERVATIVE.apply(probe) != AGGRESSIVE.apply(probe) for probe in NORMALIZATION_PROBES
    )


def test_the_fingerprint_changes_when_the_normalization_changes():
    from einvoice.normalize import NormalizationConfig

    before = behaviour_fingerprint(CONSERVATIVE)
    mutated = NormalizationConfig(
        name=CONSERVATIVE.name, steps=(*CONSERVATIVE.steps, lambda t: t + "x")
    )

    assert behaviour_fingerprint(mutated) != before


CONSERVATIVE_FINGERPRINT = "8432525e08c269b45b2a99420cc7f7fd88724a47d949243b7a4552e7f8789b7b"
AGGRESSIVE_FINGERPRINT = "218bf6332b19e0a0ed30737e8da07ae1f5d1c15c799452bd05bf468df3f99c76"


def test_existing_fingerprints_did_not_move():
    assert behaviour_fingerprint(CONSERVATIVE) == CONSERVATIVE_FINGERPRINT
    assert behaviour_fingerprint(AGGRESSIVE) == AGGRESSIVE_FINGERPRINT


CANONICAL_FINGERPRINT = "fe4ee8621fbcd78daff18717ae62d7c57c00838fab729ec73d3fd1bc517b25fc"


def test_the_canonical_fingerprint_did_not_move():
    from einvoice.normalize import CANONICAL

    assert behaviour_fingerprint(CANONICAL) == CANONICAL_FINGERPRINT, (
        "canonical-v1 now answers differently under the same name, for the default country "
        "pack. A change to preprocessor/canonical.py or preprocessor.tier1_cleaning.clean_text "
        "requires: bump "
        "CANONICAL_PREPROCESSING_VERSION and the normalization name (e.g. canonical-v2), "
        "rebuild every tier-1 bundle trained on the canonical form, and rebuild the "
        "labelling frame. Then update this literal. A different mojibake vocabulary in the "
        "default pack also moves it, by design: the vocabulary's digest is part of the "
        "fingerprint, so a pack's vocabulary edit starts fresh cache entries and refuses the "
        "artifacts built under the old one."
    )


RULE_SOURCES = (
    "einvoice/normalize.py",
    "preprocessor/steps.py",
    "preprocessor/canonical.py",
    "preprocessor/tier1_cleaning.py",
    "profiles/example/mojibake_vocabulary.tsv",
)
RULE_SOURCES_DIGEST = "cb8a07746584a53c24f62845d88af81ae2f3c5014c4190ac2e524d59578a1b52"
FINGERPRINTS = {
    "conservative": "8432525e08c269b45b2a99420cc7f7fd88724a47d949243b7a4552e7f8789b7b",
    "aggressive": "218bf6332b19e0a0ed30737e8da07ae1f5d1c15c799452bd05bf468df3f99c76",
    "canonical-v1": CANONICAL_FINGERPRINT,
}


def _rule_sources_digest():
    import hashlib
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for path in RULE_SOURCES:
        digest.update(path.encode() + b"\x00")
        digest.update((root / path).read_bytes().replace(b"\r\n", b"\n") + b"\x00")
    return digest.hexdigest()


def test_a_rule_edit_moves_the_fingerprint_it_changes():
    assert _rule_sources_digest() == RULE_SOURCES_DIGEST, (
        "A normalization source changed. The cache is keyed by each normalization's "
        "behaviour fingerprint, which only sees the probes, so an edit that changes what a "
        "registered normalization outputs must move its fingerprint or old cache entries "
        "are served under the new rules. If the edit changes any output: add a probe to "
        "NORMALIZATION_PROBES or the config's own probes that the edit changes, and update "
        "FINGERPRINTS (for canonical, rename it too). Then update RULE_SOURCES_DIGEST."
    )


def test_every_registered_normalization_is_pinned():
    from einvoice.normalize import _BY_NAME

    assert {config.name for config in _BY_NAME.values()} == set(FINGERPRINTS)


def _pack_naming_former_names(tmp_path, monkeypatch, former_names):
    import shutil

    from profiles.pack import DEFAULT_PACK, INSTALL_ROOT, PACK_ENV_VAR

    root = tmp_path / "pack"
    shutil.copytree(INSTALL_ROOT / DEFAULT_PACK, root)
    manifest = root / "pack.yaml"
    manifest.write_text(manifest.read_text() + former_names, encoding="utf-8")
    monkeypatch.setenv(PACK_ENV_VAR, str(root))


def test_a_former_name_the_pack_records_resolves_and_keeps_its_own_fingerprint(
    tmp_path, monkeypatch
):
    from einvoice.normalize import CANONICAL, get_normalization, recorded_fingerprints

    _pack_naming_former_names(
        tmp_path, monkeypatch, "former_names:\n  canonical-v1: [old-canonical-v1]\n"
    )

    assert get_normalization("old-canonical-v1") is CANONICAL
    recorded = recorded_fingerprints(CANONICAL)
    assert set(recorded) == {"canonical-v1", "old-canonical-v1"}
    assert recorded["canonical-v1"] == CANONICAL_FINGERPRINT
    assert recorded["old-canonical-v1"] != CANONICAL_FINGERPRINT


def test_a_pack_naming_no_former_names_records_only_the_current_one():
    from einvoice.normalize import CANONICAL, get_normalization, recorded_fingerprints

    assert set(recorded_fingerprints(CANONICAL)) == {"canonical-v1"}
    with pytest.raises(ValueError, match="unknown normalization 'old-canonical-v1'"):
        get_normalization("old-canonical-v1")


@pytest.mark.parametrize("name", sorted(FINGERPRINTS))
def test_every_registered_normalization_has_its_fingerprint_pinned(name):
    from einvoice.normalize import get_normalization

    assert behaviour_fingerprint(get_normalization(name)) == FINGERPRINTS[name]


_INVOICE_SAMPLES = [
    "Arroz fardo 25 lbs",
    "PART¿CULAS 500mg",
    "Fecha:2025/02/24 abc",
    'Tubo PVC 3/4"',
    "paracetamol 40mg x 10 unidades",
    "OTR. REPSOL 75W90 X LITRO",
    "jose l 5 m gomez",
    "talla m",
    "camisa talla m",
    "tela 2 m",
    "Pantal¿n 3 mts",
    "Vehiculos de Motor (100000000123)",
    "Vehiculo : AA0001234 HAOJUE XPRESS 000 Serie LC6PCJBJ0T0000123 2026 ROJO-R42",
    "Comision Afiliados 000001234567890 Fecha:2026/03/11",
    "Autorización seguro medico 2025-01-000123",
    "PAGO CARGO MORA   000000001234",
    "V00000000012345",
    "12 x 3",
    "12345",
    "",
    "   ",
    "  Aceite   de OLIVA  1 L  ",
]


def test_canonical_is_registered_and_not_the_default():
    from einvoice.normalize import CANONICAL

    assert get_normalization("canonical-v1") is CANONICAL
    assert DEFAULT_NORMALIZATION is CONSERVATIVE


@pytest.mark.parametrize("raw", _INVOICE_SAMPLES)
def test_canonical_equals_the_rules_module(raw):
    from preprocessor.canonical import canonical

    assert normalize(raw, get_normalization("canonical-v1")) == canonical(raw).strip()
    assert canonical(raw) == canonical(raw).strip()


@pytest.mark.parametrize("raw", _INVOICE_SAMPLES)
def test_canonical_is_idempotent(raw):
    config = get_normalization("canonical-v1")
    once = config.apply(raw)
    assert config.apply(once) == once


def test_a_letterless_item_has_an_empty_canonical_form_that_is_numeric_only():
    config = get_normalization("canonical-v1")
    assert config.apply("12 x 3") == ""
    assert is_numeric_only(config.apply("12 x 3"))


def test_canonical_probes_cover_the_rule_families():
    from einvoice.normalize import CANONICAL

    probes = CANONICAL.probes
    assert any("3/4" in p for p in probes)
    assert any("¿" in p for p in probes)
    assert any(p.lower().startswith("vehiculo") for p in probes)
    assert any(p.lower().startswith("comision") for p in probes)
    assert any(p.lower().endswith("talla m") for p in probes)
    assert any("2 m" in p for p in probes)
    assert any("2026/03/11" in p for p in probes)


def test_canonical_fingerprint_depends_on_its_own_probes():
    from dataclasses import replace

    from einvoice.normalize import CANONICAL

    assert behaviour_fingerprint(CANONICAL) != behaviour_fingerprint(replace(CANONICAL, probes=()))
