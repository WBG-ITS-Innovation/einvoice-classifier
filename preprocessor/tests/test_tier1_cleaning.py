import unicodedata

import pytest

from einvoice.normalize import CONSERVATIVE
from preprocessor.tier1_cleaning import (
    CLEANING_ID,
    PROBES,
    behaviour_fingerprint,
    clean_text,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Grava ½ pulgada", "grava 0 5 pulgada"),
        ('Tubo PVC 3/4"', "tubo pvc 0 75 pulgadas"),
        ("Tornillo 3/8 x 2", "tornillo 0 375 x 2"),
        ("Arroz fardo 25 lbs", "arroz fardo 25 lbs"),
    ],
)
def test_it_reproduces_the_notebooks_recorded_spot_checks(raw, expected):
    assert clean_text(raw) == expected


def test_a_composed_n_tilde_becomes_a_double_n():
    assert clean_text("AÑEJO ÑAME") == "annejo nname"


def test_a_zero_denominator_leaves_the_fraction_alone():
    assert clean_text("Reduccion de 1/0 pulgadas") == "reduccion de 10 pulgadas"


def test_it_is_idempotent():
    for probe in PROBES:
        once = clean_text(probe)
        assert clean_text(once) == once


def test_non_ascii_whitespace_glues_words_unless_normalization_ran_first():
    glued = "Folders de 6 divisiones\xa0verde"

    assert clean_text(glued) == "folders de 6 divisionesverde"
    assert clean_text(CONSERVATIVE.apply(glued)) == "folders de 6 divisiones verde"


def test_a_decomposed_n_tilde_survives_unless_normalization_ran_first():
    decomposed = unicodedata.normalize("NFD", "DISEÑADO")

    assert clean_text(decomposed) == "disenado"
    assert clean_text(CONSERVATIVE.apply(decomposed)) == "disennado"


def test_the_fingerprint_is_stable_across_calls():
    assert behaviour_fingerprint() == behaviour_fingerprint()
    assert len(behaviour_fingerprint()) == 64


def test_the_fingerprint_changes_when_the_cleaning_changes(monkeypatch):
    before = behaviour_fingerprint()
    monkeypatch.setattr("preprocessor.tier1_cleaning.clean_text", lambda t: clean_text(t) + " x")

    assert behaviour_fingerprint() != before


def test_the_cleaning_id_names_the_transformation():
    assert CLEANING_ID == "clean-text-v1"


def test_a_former_cleaning_id_the_pack_records_keeps_its_own_fingerprint(tmp_path, monkeypatch):
    import shutil

    from preprocessor.tier1_cleaning import recorded_fingerprints
    from profiles.pack import DEFAULT_PACK, INSTALL_ROOT, PACK_ENV_VAR

    assert set(recorded_fingerprints()) == {CLEANING_ID}
    root = tmp_path / "pack"
    shutil.copytree(INSTALL_ROOT / DEFAULT_PACK, root)
    manifest = root / "pack.yaml"
    manifest.write_text(
        manifest.read_text() + f"former_names:\n  {CLEANING_ID}: [old-cleaning-v1]\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(PACK_ENV_VAR, str(root))

    recorded = recorded_fingerprints()
    assert recorded[CLEANING_ID] == behaviour_fingerprint()
    assert recorded["old-cleaning-v1"] not in (None, behaviour_fingerprint())
