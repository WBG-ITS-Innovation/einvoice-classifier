import json

import pytest

from labeling.ports import LabellerError, LabelRequest
from labeling.prompt import (
    ABSTAIN_CODE,
    ABSTAIN_LABEL,
    ARTICLES_MARKER,
    build_prompt,
    parse_answers,
)
from taxonomy.schema import Category, Taxonomy, load_taxonomy

TAXONOMY = load_taxonomy("profiles/example/taxonomy/v1.yaml")


def requests(*texts):
    return [LabelRequest(text=text, examples=()) for text in texts]


def reply(*pairs):
    return json.dumps({"answers": [{"item": i, "code": c} for i, c in pairs]})


def test_the_prompt_carries_every_category_and_its_code():
    prompt = build_prompt(TAXONOMY, requests("aceite de oliva"))
    for category in TAXONOMY.categories:
        assert f"{category.source_code}: {category.name}" in prompt


def test_the_prompt_offers_abstain_as_its_own_code():
    prompt = build_prompt(TAXONOMY, requests("descuento por pronto pago"))
    assert f"{ABSTAIN_CODE}: {ABSTAIN_LABEL}" in prompt


def test_the_prompt_carries_no_prose_beyond_the_taxonomys_own():
    prompt = build_prompt(TAXONOMY, requests("x"))
    block = prompt.split("CATEGORIAS:\n", 1)[1].split("\n\n", 1)[0]
    rendered = {line.split(": ", 1)[1] for line in block.splitlines()}
    assert rendered == {ABSTAIN_LABEL} | {c.name for c in TAXONOMY.categories}


def test_few_shot_examples_are_rendered_with_the_item_they_belong_to():
    prompt = build_prompt(
        TAXONOMY,
        [
            LabelRequest(
                text="yogurt fresa", examples=(("yogurt natural", "leche_lacteos_y_huevos"),)
            )
        ],
    )
    assert "yogurt natural" in prompt
    assert "leche_lacteos_y_huevos" in prompt


def test_a_category_without_a_source_code_is_refused():
    broken = Taxonomy(version="v1", categories=[Category(id="x", name="X", description="X")])
    with pytest.raises(ValueError, match="source_code"):
        build_prompt(broken, requests("x"))


def test_answers_are_matched_to_items_by_their_index():
    answers = parse_answers(reply((1, 39), (2, 0)), TAXONOMY, expected=2)
    assert answers[0].category == "aceites_y_grasas"
    assert answers[1].abstained is True and answers[1].category is None


def test_answers_out_of_order_are_placed_by_index_not_by_arrival():
    answers = parse_answers(reply((2, 0), (1, 39)), TAXONOMY, expected=2)
    assert answers[0].category == "aceites_y_grasas"


def test_a_reply_that_is_not_a_json_object_is_refused():
    with pytest.raises(LabellerError, match="not a JSON object"):
        parse_answers("1:39\n", TAXONOMY, expected=1)


def test_a_reply_whose_answers_is_not_a_list_is_refused():
    with pytest.raises(LabellerError, match="'answers' is not a list"):
        parse_answers(json.dumps({"answers": {"item": 1}}), TAXONOMY, expected=1)


def test_a_syntactically_valid_reply_that_is_not_an_object_is_refused():
    with pytest.raises(LabellerError, match="not a JSON object"):
        parse_answers(json.dumps([{"item": 1, "code": 39}]), TAXONOMY, expected=1)


def test_a_malformed_answer_entry_is_refused():
    with pytest.raises(
        LabellerError,
        match=r"labeller answer \{'item': '1', 'code': 39\} is not an object with integer item and code",
    ):
        parse_answers(json.dumps({"answers": [{"item": "1", "code": 39}]}), TAXONOMY, expected=1)


def test_an_item_out_of_range_is_refused():
    with pytest.raises(LabellerError, match="names item 21, but 20 items were asked"):
        parse_answers(reply(*[(i, 39) for i in range(2, 22)]), TAXONOMY, expected=20)


def test_a_duplicate_item_is_refused():
    with pytest.raises(LabellerError, match="names item 1 twice"):
        parse_answers(reply((1, 39), (1, 39)), TAXONOMY, expected=2)


def test_an_unknown_code_is_refused():
    with pytest.raises(LabellerError, match="no category with source_code 999"):
        parse_answers(reply((1, 999)), TAXONOMY, expected=1)


def test_a_short_answer_list_is_refused_rather_than_zipped():
    with pytest.raises(LabellerError, match="answered 1 of 2"):
        parse_answers(reply((1, 39)), TAXONOMY, expected=2)


def test_the_instructions_ask_for_the_json_shape():
    prompt = build_prompt(TAXONOMY, requests("x"))
    assert '"answers"' in prompt and '"item"' in prompt and '"code"' in prompt


def test_the_abstain_instruction_names_no_commission_or_instalment():
    prompt = build_prompt(TAXONOMY, requests("x"))
    instructions = prompt.split("CATEGORIAS:", 1)[0].lower()
    assert "comision" not in instructions and "cuota" not in instructions
    assert "un descuento" in instructions


def test_a_category_with_reserved_source_code_is_refused():
    broken = Taxonomy(
        version="v1",
        categories=[Category(id="x", name="X", description="X", source_code=0)],
    )
    with pytest.raises(ValueError, match="reserved"):
        build_prompt(broken, requests("x"))


def test_duplicate_source_codes_are_refused():
    broken = Taxonomy(
        version="v1",
        categories=[
            Category(id="x", name="X", description="X", source_code=1),
            Category(id="y", name="Y", description="Y", source_code=1),
        ],
    )
    with pytest.raises(ValueError, match="ambiguous"):
        build_prompt(broken, requests("x"))


def test_default_behaviour_is_unchanged_with_no_descriptions():
    prompt = build_prompt(TAXONOMY, requests("aceite de oliva"))
    for category in TAXONOMY.categories:
        assert f"{category.source_code}: {category.name}\n" in prompt + "\n"


def test_a_supplied_description_is_rendered_alongside_the_name():
    descriptions = {"aceites_y_grasas": "Cooking oils and fats, bottled or bulk."}
    prompt = build_prompt(TAXONOMY, requests("x"), descriptions=descriptions)
    assert "aceites_y_grasas" not in prompt
    oils = next(c for c in TAXONOMY.categories if c.id == "aceites_y_grasas")
    assert f"{oils.source_code}: {oils.name} - Cooking oils and fats, bottled or bulk." in prompt


def test_a_category_with_no_supplied_description_still_renders_by_name_alone():
    descriptions = {"aceites_y_grasas": "Cooking oils and fats."}
    prompt = build_prompt(TAXONOMY, requests("x"), descriptions=descriptions)
    other = next(c for c in TAXONOMY.categories if c.id != "aceites_y_grasas")
    assert f"{other.source_code}: {other.name}\n" in prompt + "\n"


def test_calling_with_descriptions_none_is_byte_identical_to_default():
    prompt1 = build_prompt(TAXONOMY, requests("x"))
    prompt2 = build_prompt(TAXONOMY, requests("x"), descriptions=None)
    assert prompt1 == prompt2


def test_an_example_with_a_line_break_renders_on_its_own_line():
    request = LabelRequest(
        text="FILTRO", examples=(("JUNTA\nDE MOTOR  2. TAPA", "suministros_de_manufactura"),)
    )
    rendered = build_prompt(TAXONOMY, [request]).partition(ARTICLES_MARKER)[2]
    assert rendered.splitlines() == [
        "",
        "1. FILTRO",
        "     similar: JUNTA DE MOTOR  2. TAPA -> suministros_de_manufactura",
    ]


def test_an_item_with_a_line_break_stays_one_numbered_line():
    rendered = build_prompt(TAXONOMY, [LabelRequest(text="TORNILLO\r\n2. ACERO")]).partition(
        ARTICLES_MARKER
    )[2]
    assert rendered.splitlines() == ["", "1. TORNILLO 2. ACERO"]


def test_a_trailing_line_break_leaves_no_blank_line():
    rendered = build_prompt(
        TAXONOMY, [LabelRequest(text="TORNILLO\n"), LabelRequest(text="TUERCA")]
    ).partition(ARTICLES_MARKER)[2]
    assert rendered.splitlines() == ["", "1. TORNILLO", "2. TUERCA"]
