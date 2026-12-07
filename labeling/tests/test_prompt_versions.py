from labeling.batch_records import Variant, _prompt_hashes, descriptions_for
from labeling.prompt import ARTICLES_MARKER, CATEGORIES_HEADER, build_prompt
from profiles.pack import current_pack, load_llm_prompt
from taxonomy.schema import load_taxonomy

TAXONOMY = load_taxonomy("profiles/example/taxonomy/v1.yaml")
EXCERPTS = "profiles/example/prompt/excerpts.yaml"


def _system(descriptions=None, rule=None):
    return build_prompt(TAXONOMY, [], descriptions=descriptions, rule=rule).partition(
        ARTICLES_MARKER
    )[0]


def test_a_rule_sits_between_the_instructions_and_the_categories():
    system = _system(rule="REGLA DE PRUEBA")
    assert system.count("REGLA DE PRUEBA") == 1
    assert (
        system.index("responde code 0")
        < system.index("REGLA DE PRUEBA")
        < system.index(CATEGORIES_HEADER)
    )


def test_the_rule_changes_the_prompt_hash():
    descriptions = descriptions_for([Variant("excerpts", 50)], EXCERPTS)
    assert _prompt_hashes(TAXONOMY, descriptions, rule="x") != _prompt_hashes(
        TAXONOMY, descriptions
    )


def test_the_default_pack_names_a_prompt_the_labelling_readers_load():
    excerpts, rule = load_llm_prompt(current_pack())
    assert set(excerpts) == {c.id for c in TAXONOMY.categories}
    assert rule
