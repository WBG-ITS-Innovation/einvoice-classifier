from __future__ import annotations

from pathlib import Path

import pytest

from einvoice.llm.prompt import load_descriptions
from profiles.pack import (
    DEFAULT_PACK,
    INSTALL_ROOT,
    PACK_ENV_VAR,
    PackError,
    current_pack,
    load_llm_prompt,
    load_pack,
    pack_root,
)


def _pack(
    tmp_path: Path, manifest: str, files: tuple[str, ...] = ("taxonomy.yaml", "policy.yaml")
) -> Path:
    for name in files:
        (tmp_path / name).write_text("x\n", encoding="utf-8")
    (tmp_path / "pack.yaml").write_text(manifest, encoding="utf-8")
    return tmp_path


MINIMAL = "name: xx\ntaxonomy: taxonomy.yaml\nthresholds: policy.yaml\n"


def test_the_shipped_pack_names_every_file_it_carries() -> None:
    pack = load_pack(INSTALL_ROOT / DEFAULT_PACK)

    assert pack.name == "example"
    assert pack.taxonomy == INSTALL_ROOT / "profiles/example/taxonomy/v1.yaml"
    assert pack.thresholds == INSTALL_ROOT / "profiles/example/thresholds/v1.yaml"
    assert pack.intake_rules == INSTALL_ROOT / "profiles/example/intake_rules/v1.yaml"
    assert pack.mojibake_vocabulary == INSTALL_ROOT / "profiles/example/mojibake_vocabulary.tsv"
    assert pack.llm_prompt == INSTALL_ROOT / "profiles/example/llm_prompt.yaml"
    assert pack.screen_patterns == INSTALL_ROOT / "profiles/example/screen_patterns.yaml"


def test_a_relative_pack_is_read_from_the_install_directory_not_the_working_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    assert pack_root("profiles/example") == INSTALL_ROOT / "profiles/example"
    assert pack_root(None) == INSTALL_ROOT / DEFAULT_PACK
    assert pack_root(str(tmp_path)) == tmp_path
    assert current_pack({}).name == "example"


def test_the_environment_selects_the_pack(tmp_path: Path) -> None:
    root = _pack(tmp_path, MINIMAL)

    pack = current_pack({PACK_ENV_VAR: str(root)})

    assert pack.name == "xx"
    assert pack.taxonomy == (root / "taxonomy.yaml").resolve()
    assert pack.intake_rules is None
    assert pack.mojibake_vocabulary is None


@pytest.mark.parametrize(
    "manifest, message",
    [
        ("name: xx\ntaxonomy: taxonomy.yaml\n", "is missing: thresholds"),
        (MINIMAL + "colour: blue\n", "has unknown keys: colour"),
        (
            MINIMAL + "intake_rules: rules.yaml\n",
            "names intake_rules rules.yaml, which does not exist",
        ),
        (
            "name: xx\ntaxonomy: ../outside.yaml\nthresholds: policy.yaml\n",
            "names taxonomy outside the pack",
        ),
        ("- a list\n", "must be a mapping"),
    ],
)
def test_a_malformed_pack_is_refused_by_name(tmp_path: Path, manifest: str, message: str) -> None:
    (tmp_path.parent / "outside.yaml").write_text("x\n", encoding="utf-8")
    root = _pack(tmp_path, manifest)

    with pytest.raises(PackError, match=message):
        load_pack(root)


def test_a_directory_with_no_manifest_is_not_a_pack(tmp_path: Path) -> None:
    with pytest.raises(PackError, match=r"is not a country pack: it has no pack.yaml"):
        load_pack(tmp_path)


def test_taxonomy_and_policy_fall_back_to_the_pack_and_say_so(tmp_path: Path) -> None:
    from einvoice import config

    root = _pack(tmp_path, MINIMAL)
    env = {PACK_ENV_VAR: str(root)}

    assert config.get("EINVOICE_TAXONOMY", env) == str((root / "taxonomy.yaml").resolve())
    assert config.get("EINVOICE_POLICY", env) == str((root / "policy.yaml").resolve())
    assert config.source_of("EINVOICE_TAXONOMY", env) == "country pack"
    assert config.get("EINVOICE_TAXONOMY", {**env, "EINVOICE_TAXONOMY": "mine.yaml"}) == "mine.yaml"
    assert (
        config.source_of("EINVOICE_TAXONOMY", {**env, "EINVOICE_TAXONOMY": "mine.yaml"})
        == "environment"
    )


def test_every_command_refuses_a_broken_pack_before_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from einvoice.cli import main

    monkeypatch.setenv(PACK_ENV_VAR, str(tmp_path))
    with pytest.raises(SystemExit, match=r"cannot load the country pack: .* has no pack.yaml"):
        main(["config", "show"])


def test_the_canonical_form_refuses_a_pack_with_no_vocabulary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from preprocessor import canonical

    monkeypatch.setenv(PACK_ENV_VAR, str(_pack(tmp_path, MINIMAL)))

    with pytest.raises(ValueError, match="names no mojibake_vocabulary"):
        canonical.mojibake_vocabulary()


def _vocabulary_pack(root: Path, vocabulary: str) -> Path:
    root.mkdir()
    (root / "vocabulary.tsv").write_text(vocabulary, encoding="utf-8")
    return _pack(root, MINIMAL + "mojibake_vocabulary: vocabulary.tsv\n")


def _canonical_fingerprint(monkeypatch: pytest.MonkeyPatch, root: Path) -> str:
    from einvoice.normalize import CANONICAL, behaviour_fingerprint

    monkeypatch.setenv(PACK_ENV_VAR, str(root))
    return behaviour_fingerprint(CANONICAL)


def test_a_pack_with_another_vocabulary_gives_the_canonical_form_another_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    one = _vocabulary_pack(tmp_path / "one", "pantalon\t5\n")
    same = _vocabulary_pack(tmp_path / "same", "# the same entries\npantalon\t5\n")
    other = _vocabulary_pack(tmp_path / "other", "pantalon\t5\nboton\t3\n")

    first = _canonical_fingerprint(monkeypatch, one)

    assert _canonical_fingerprint(monkeypatch, same) == first
    assert _canonical_fingerprint(monkeypatch, other) != first


def test_the_canonical_form_refuses_a_malformed_vocabulary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from preprocessor import canonical

    monkeypatch.setenv(PACK_ENV_VAR, str(_vocabulary_pack(tmp_path / "p", "pantalon 5\n")))

    with pytest.raises(ValueError, match=r"vocabulary.tsv is not a mojibake vocabulary"):
        canonical.mojibake_vocabulary()


def test_the_vocabulary_follows_the_selected_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from preprocessor import canonical

    assert len(canonical.mojibake_vocabulary()) == 20
    monkeypatch.setenv(PACK_ENV_VAR, str(_pack(tmp_path, MINIMAL)))

    with pytest.raises(ValueError, match="names no mojibake_vocabulary"):
        canonical.mojibake_vocabulary()


def test_a_pack_with_no_intake_rules_is_refused_where_they_are_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from einvoice.intake import pack_intake_rules
    from labeling.__main__ import main as labeling_main

    vocabulary = current_pack().mojibake_vocabulary
    assert vocabulary is not None
    (tmp_path / vocabulary.name).write_bytes(vocabulary.read_bytes())
    root = _pack(tmp_path, MINIMAL + f"mojibake_vocabulary: {vocabulary.name}\n")
    monkeypatch.setenv(PACK_ENV_VAR, str(root))
    keyed = tmp_path / "keyed.jsonl"
    keyed.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="the country pack names no intake_rules file"):
        pack_intake_rules()
    with pytest.raises(SystemExit, match="the country pack names no intake_rules file"):
        labeling_main(["route", "--input", str(keyed), "--output", str(tmp_path / "out.jsonl")])


def test_the_labelling_tool_refuses_a_broken_pack_before_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from labeling.__main__ import main as labeling_main

    monkeypatch.setenv(PACK_ENV_VAR, str(tmp_path))
    with pytest.raises(SystemExit, match=r"cannot load the country pack: .* has no pack.yaml"):
        labeling_main(["route", "--help"])


def test_selecting_the_canonical_form_refuses_a_pack_with_no_vocabulary_up_front(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from einvoice.cli import main
    from labeling.__main__ import main as labeling_main

    monkeypatch.setenv(PACK_ENV_VAR, str(_pack(tmp_path, MINIMAL)))
    keyed = tmp_path / "keyed.jsonl"
    keyed.write_text("", encoding="utf-8")

    with pytest.raises(SystemExit, match="names no mojibake_vocabulary"):
        main(
            [
                "classify-batch",
                "--input",
                str(INSTALL_ROOT / "profiles/example/fixtures/smoke-items.jsonl"),
                "--output",
                str(tmp_path / "o.csv"),
                "--taxonomy",
                str(INSTALL_ROOT / "profiles/example/taxonomy/v1.yaml"),
                "--policy",
                str(INSTALL_ROOT / "profiles/example/thresholds/v1.yaml"),
                "--normalization",
                "canonical-v1",
            ]
        )
    with pytest.raises(SystemExit, match="names no mojibake_vocabulary"):
        labeling_main(["route", "--input", str(keyed), "--output", str(tmp_path / "out.jsonl")])


EXCERPTS = "taxonomy_version: v1\ndescriptions:\n- id: alimentos\n  description: Arroz; Pan\n  status: provisional\n"


def _llm_pack(tmp_path: Path, prompt: str, files: dict[str, str] | None = None) -> Path:
    root = _pack(tmp_path, MINIMAL + "llm_prompt: llm_prompt.yaml\n")
    (root / "llm_prompt.yaml").write_text(prompt, encoding="utf-8")
    for name, text in (files or {}).items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


def test_the_shipped_pack_names_a_prompt_with_every_category() -> None:
    from taxonomy.schema import load_taxonomy

    pack = load_pack(INSTALL_ROOT / DEFAULT_PACK)
    prompt = INSTALL_ROOT / DEFAULT_PACK / "prompt"

    excerpts, rule = load_llm_prompt(pack)

    assert excerpts == load_descriptions(prompt / "excerpts.yaml")
    assert set(excerpts) == {c.id for c in load_taxonomy(pack.taxonomy).categories}
    assert rule == (prompt / "rule.txt").read_text(encoding="utf-8").strip()


def test_the_prompt_files_are_read_relative_to_the_pack(tmp_path: Path) -> None:
    root = _llm_pack(
        tmp_path,
        "excerpts: g/excerpts-v9.yaml\nrule: g/rule.txt\n",
        {"g/excerpts-v9.yaml": EXCERPTS, "g/rule.txt": "  Regla corta.\n"},
    )

    assert load_llm_prompt(load_pack(root)) == ({"alimentos": "Arroz; Pan"}, "Regla corta.")


def test_the_pack_refuses_ecf_excerpts(tmp_path: Path) -> None:
    root = _llm_pack(
        tmp_path,
        "excerpts: g/excerpts-invoice-v1-16.yaml\nrule: g/rule.txt\n",
        {"g/excerpts-invoice-v1-16.yaml": EXCERPTS, "g/rule.txt": "Regla.\n"},
    )

    with pytest.raises(
        PackError, match=r"names excerpts-invoice-v1-16.yaml: an excerpts-invoice file"
    ):
        load_llm_prompt(load_pack(root))


def test_a_pack_with_no_llm_prompt_is_refused_by_name(tmp_path: Path) -> None:
    with pytest.raises(PackError, match="names no llm_prompt"):
        load_llm_prompt(load_pack(_pack(tmp_path, MINIMAL)))


@pytest.mark.parametrize(
    "prompt, message",
    [
        ("- a list\n", "must be a mapping"),
        ("excerpts: g/excerpts-v9.yaml\n", "is missing: rule"),
        (
            "excerpts: g/excerpts-v9.yaml\nrule: g/rule.txt\ncolour: blue\n",
            "has unknown keys: colour",
        ),
        (
            "excerpts: g/excerpts-v9.yaml\nrule: g/absent.txt\n",
            "names rule g/absent.txt, which does not exist",
        ),
        ("excerpts: ../outside.yaml\nrule: g/rule.txt\n", "names excerpts outside the pack"),
        ("excerpts: g/excerpts-v9.yaml\nrule: g/empty.txt\n", "rule file .*empty.txt is empty"),
    ],
)
def test_a_malformed_llm_prompt_is_refused_by_name(
    tmp_path: Path, prompt: str, message: str
) -> None:
    (tmp_path.parent / "outside.yaml").write_text(EXCERPTS, encoding="utf-8")
    root = _llm_pack(
        tmp_path,
        prompt,
        {"g/excerpts-v9.yaml": EXCERPTS, "g/rule.txt": "Regla.\n", "g/empty.txt": "\n"},
    )

    with pytest.raises(PackError, match=message):
        load_llm_prompt(load_pack(root))
