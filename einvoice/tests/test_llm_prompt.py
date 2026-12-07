import pytest

from einvoice.llm.prompt import (
    AnswerError,
    PromptParts,
    build_prompt,
    load_descriptions,
    parse_codes,
    split_prompt,
)
from taxonomy.schema import Category, Taxonomy

TAXONOMY = Taxonomy(
    "t",
    [
        Category("alimentos", "Alimentos", "", None, 1),
        Category("papeleria", "Papeleria", "", None, 2),
        Category("servicios", "Servicios", "", None, 3),
    ],
)

PINNED = (
    "Clasifica cada ARTICULO en exactamente una CATEGORIA.\n"
    'Responde solo un objeto JSON con la forma {"answers": [{"item": <numero de articulo>, "code": <codigo de categoria>}, ...]},\n'
    "un elemento por articulo, en orden, sin texto adicional.\n"
    "Si un articulo no es un bien ni un servicio (un descuento, un numero de referencia), responde code 0.\n"
    "\n"
    "Regla: use la categoria mas especifica.\n"
    "\n"
    "CATEGORIAS:\n"
    "0: NINGUNA - la linea no es un bien ni un servicio\n"
    "1: Alimentos\n"
    "2: Papeleria\n"
    "3: Servicios - trabajo prestado\n"
    "\n"
    "ARTICULOS:\n"
    "1. hoja de papel bond\n"
    "     similar: resma carta -> papeleria\n"
    "2. arroz blanco"
)


def test_the_runtime_prompt_matches_the_labelling_prompt():
    prompt = build_prompt(
        TAXONOMY,
        ["hoja de papel\n  bond", "arroz blanco"],
        excerpts={"servicios": "trabajo prestado"},
        rule="Regla: use la categoria mas especifica.",
        examples=[(("resma carta", "papeleria"),), ()],
    )
    assert prompt == PINNED


def test_split_prompt_cuts_at_the_articles_marker():
    head, tail = PINNED.split("ARTICULOS:")
    parts = split_prompt(PINNED)
    assert parts == PromptParts(system=head, user="ARTICULOS:" + tail)


def test_parse_codes_refuses_a_duplicate_item():
    with pytest.raises(AnswerError, match="twice"):
        parse_codes('{"answers": [{"item": 1, "code": 1}, {"item": 1, "code": 2}]}', 2)


def test_parse_codes_reads_a_code_written_as_digits_in_quotes():
    raw = '{"answers": [{"item": 1, "code": "57"}, {"item": 2, "code": 12}, {"item": 3, "code": "0"}]}'
    assert parse_codes(raw, 3) == [57, 12, 0]


@pytest.mark.parametrize(
    "code",
    ['"5 7"', '" 57"', '"57.0"', '"-1"', '"٥٧"', '""', "57.0", "true", "null"],  # noqa: RUF001 - Arabic-Indic digits are the input under test
)
def test_parse_codes_refuses_a_code_that_is_not_plainly_an_integer(code):
    with pytest.raises(AnswerError, match="is not an object with integer item and code"):
        parse_codes('{"answers": [{"item": 1, "code": ' + code + "}]}", 1)


@pytest.mark.parametrize("item", ['"1"', "true"])
def test_parse_codes_still_wants_the_item_as_an_integer(item):
    with pytest.raises(AnswerError, match="is not an object with integer item and code"):
        parse_codes('{"answers": [{"item": ' + item + ', "code": 1}]}', 1)


def test_parse_codes_refuses_a_short_answer():
    with pytest.raises(AnswerError, match="answered 1 of 2"):
        parse_codes('{"answers": [{"item": 1, "code": 1}]}', 2)


def test_load_descriptions_refuses_a_non_provisional_row(tmp_path):
    path = tmp_path / "d.yaml"
    path.write_text(
        "descriptions:\n- {id: a, description: x, status: approved}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="only provisional"):
        load_descriptions(path)


def test_load_descriptions_refuses_a_missing_file(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        load_descriptions(tmp_path / "nope.yaml")


def test_load_descriptions_refuses_missing_keys(tmp_path):
    path = tmp_path / "d.yaml"
    path.write_text("descriptions:\n- {id: a, status: provisional}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="without 'id' and 'description'"):
        load_descriptions(path)
    path.write_text("other: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no 'descriptions' list"):
        load_descriptions(path)
