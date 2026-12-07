import pytest

from preprocessor.pipeline import Pipeline
from preprocessor.steps import (
    _PACKAGING_WORDS,
    _UNIT_WORDS,
    collapse_whitespace,
    fallback_empty,
    lowercase,
    nfc_normalize,
    strip_accents,
    strip_packaging,
    strip_punctuation,
    strip_quantities,
    strip_stopwords,
    strip_units_adjacent,
    strip_units_always,
)


class TestExpandedUnitWords:
    @pytest.mark.parametrize(
        "word",
        [
            "galon",
            "galones",
            "gal",
            "gln",
            "litro",
            "litros",
            "lt",
            "lts",
            "ltrs",
            "gramo",
            "gramos",
            "gr",
            "grs",
            "libra",
            "libras",
            "lb",
            "lbs",
            "lbr",
            "onza",
            "onzas",
            "oz",
            "pulgada",
            "pulgadas",
            "pulg",
            "pie",
            "pies",
            "ft",
            "unidad",
            "unidades",
            "und",
            "unds",
            "unid",
            "metro",
            "metros",
            "m",
            "mt",
            "mts",
            "centimetro",
            "centimetros",
            "cm",
            "mililitro",
            "mililitros",
            "ml",
            "kilogramo",
            "kilogramos",
            "kg",
            "kgs",
            "kilo",
            "kilos",
            "tonelada",
            "toneladas",
            "ton",
            "quintal",
            "quintales",
            "qq",
            "yarda",
            "yardas",
            "yd",
            "pieza",
            "piezas",
            "pcs",
            "pzs",
        ],
    )
    def test_unit_word_present(self, word):
        assert word in _UNIT_WORDS, f"'{word}' should be in _UNIT_WORDS"

    def test_strip_units_always_singular(self):
        assert "galon" not in strip_units_always("un galon de cloro")

    def test_strip_units_always_lb(self):
        result = strip_units_always("arroz lb saco")
        assert "lb" not in result.split()

    def test_strip_units_adjacent_with_number(self):
        result = strip_units_adjacent("125 lb de arroz")
        assert "lb" not in result


class TestStripPackaging:
    @pytest.mark.parametrize(
        "word",
        [
            "saco",
            "sacos",
            "caja",
            "cajas",
            "bolsa",
            "bolsas",
            "frasco",
            "frascos",
            "rollo",
            "rollos",
            "paquete",
            "paquetes",
            "sobre",
            "sobres",
            "funda",
            "fundas",
            "botella",
            "botellas",
            "bidon",
            "bidones",
            "balde",
            "baldes",
            "carton",
            "cartones",
            "lata",
            "latas",
            "envase",
            "envases",
            "tanque",
            "tanques",
            "barril",
            "barriles",
            "bulto",
            "bultos",
            "resma",
            "resmas",
        ],
    )
    def test_packaging_word_present(self, word):
        assert word in _PACKAGING_WORDS, f"'{word}' should be in _PACKAGING_WORDS"

    def test_removes_saco(self):
        assert strip_packaging("saco arroz") == "arroz"

    def test_removes_a_box_word(self):
        assert strip_packaging("caja guantes latex") == "guantes latex"

    def test_removes_multiple(self):
        assert strip_packaging("caja bolsa papel") == "papel"

    def test_preserves_non_packaging(self):
        assert strip_packaging("arroz blanco") == "arroz blanco"

    def test_empty_input(self):
        assert strip_packaging("") == ""

    def test_all_packaging(self):
        assert strip_packaging("saco bolsa caja") == ""


class TestFallbackEmpty:
    def test_passthrough(self):
        assert fallback_empty("hello") == "hello"

    def test_empty_passthrough(self):
        assert fallback_empty("") == ""


class TestPipelineFallback:
    def test_fallback_returns_original_on_empty(self):
        pipe = Pipeline(
            steps=[lambda x: ""],
            fallback_on_empty=True,
        )
        result = pipe.apply("HOLA MUNDO")
        assert result != ""
        assert "hola" in result

    def test_no_fallback_allows_empty(self):
        pipe = Pipeline(
            steps=[lambda x: ""],
            fallback_on_empty=False,
        )
        result = pipe.apply("HOLA MUNDO")
        assert result == ""

    def test_fallback_not_triggered_on_valid_result(self):
        pipe = Pipeline(
            steps=[lowercase],
            fallback_on_empty=True,
        )
        assert pipe.apply("HELLO") == "hello"


class TestUnitOrderBug:
    def test_current_pipeline_lb_survives(self):
        pipe = Pipeline(
            steps=[
                nfc_normalize,
                lowercase,
                strip_accents,
                strip_quantities,
                strip_units_adjacent,
                strip_punctuation,
                collapse_whitespace,
                strip_stopwords,
            ]
        )
        result = pipe.apply("SACO DE ARROZ DE 125 LB")
        assert "lb" in result.split()

    def test_units_always_fixes_lb(self):
        pipe = Pipeline(
            steps=[
                nfc_normalize,
                lowercase,
                strip_accents,
                strip_quantities,
                strip_units_always,
                strip_punctuation,
                collapse_whitespace,
                strip_stopwords,
            ]
        )
        result = pipe.apply("SACO DE ARROZ DE 125 LB")
        assert "lb" not in result.split()

    def test_units_first_fixes_lb(self):
        pipe = Pipeline(
            steps=[
                nfc_normalize,
                lowercase,
                strip_accents,
                strip_units_adjacent,
                strip_quantities,
                strip_punctuation,
                collapse_whitespace,
                strip_stopwords,
            ]
        )
        result = pipe.apply("SACO DE ARROZ DE 125 LB")
        assert "lb" not in result.split()


class TestEndToEndExamples:
    def test_rice_sack_full_no_sort(self):
        pipe = Pipeline(
            steps=[
                nfc_normalize,
                lowercase,
                strip_accents,
                strip_quantities,
                strip_units_always,
                strip_punctuation,
                collapse_whitespace,
                strip_stopwords,
                strip_packaging,
            ],
            fallback_on_empty=True,
        )
        result = pipe.apply("SACO DE ARROZ DE 125 LB")
        assert result == "arroz"

    def test_endotracheal_tube_no_sort(self):
        pipe = Pipeline(
            steps=[
                nfc_normalize,
                lowercase,
                strip_accents,
                strip_quantities,
                strip_units_always,
                strip_punctuation,
                collapse_whitespace,
                strip_stopwords,
                strip_packaging,
            ],
            fallback_on_empty=True,
        )
        result = pipe.apply("SONDA NASOGASTRICA 12.0 CON GUIA")
        assert result.startswith("sonda nasogastrica")
