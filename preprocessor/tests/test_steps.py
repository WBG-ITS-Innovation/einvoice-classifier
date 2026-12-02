from preprocessor.steps import (
    collapse_whitespace,
    lowercase,
    nfc_normalize,
    sort_tokens,
    strip_accents,
    strip_dates,
    strip_punctuation,
    strip_quantities,
    strip_reference_codes,
    strip_sku_patterns,
    strip_stopwords,
    strip_units_adjacent,
    strip_units_always,
)


class TestNfcNormalize:
    def test_basic(self):
        combining = "e\u0301"
        assert nfc_normalize(combining) == "é"

    def test_already_nfc(self):
        assert nfc_normalize("café") == "café"

    def test_empty(self):
        assert nfc_normalize("") == ""


class TestLowercase:
    def test_basic(self):
        assert lowercase("HELLO WORLD") == "hello world"

    def test_mixed(self):
        assert lowercase("Café Con Leche") == "café con leche"

    def test_empty(self):
        assert lowercase("") == ""


class TestCollapseWhitespace:
    def test_multiple_spaces(self):
        assert collapse_whitespace("hello   world") == "hello world"

    def test_tabs_and_newlines(self):
        assert collapse_whitespace("hello\t\n  world") == "hello world"

    def test_leading_trailing(self):
        assert collapse_whitespace("  hello  ") == "hello"

    def test_empty(self):
        assert collapse_whitespace("") == ""

    def test_single_word(self):
        assert collapse_whitespace("  word  ") == "word"


class TestStripQuantities:
    def test_standalone_integer(self):
        result = strip_quantities("saco de ase de 100 lbs")
        assert "100" not in result

    def test_standalone_decimal(self):
        result = strip_quantities("producto 3.5 litros")
        assert "3.5" not in result

    def test_thousands_separator(self):
        result = strip_quantities("precio 1,500 pesos")
        assert "1,500" not in result

    def test_preserves_words_with_digits(self):
        result = strip_quantities("papel a4 blanco")
        assert "papel" in result
        assert "blanco" in result

    def test_empty(self):
        assert strip_quantities("") == ""

    def test_multiple_numbers(self):
        result = strip_quantities("100 unidades de 50 gramos")
        assert "100" not in result
        assert "50" not in result
        assert "unidades" in result
        assert "gramos" in result


class TestStripDates:
    def test_dd_mm_yyyy_slash(self):
        result = strip_dates("factura 15/03/2025 producto")
        assert "15/03/2025" not in result
        assert "factura" in result
        assert "producto" in result

    def test_dd_mm_yy(self):
        result = strip_dates("fecha 01/06/25 item")
        assert "01/06/25" not in result

    def test_yyyy_mm_dd(self):
        result = strip_dates("2025-01-15 compra")
        assert "2025-01-15" not in result
        assert "compra" in result

    def test_month_names(self):
        result = strip_dates("factura enero 2025")
        assert "enero" not in result

    def test_preserves_non_dates(self):
        result = strip_dates("producto de limpieza")
        assert result == "producto de limpieza"

    def test_empty(self):
        assert strip_dates("") == ""


class TestStripSkuPatterns:
    def test_letters_dash_digits(self):
        result = strip_sku_patterns("producto AB-1234 bueno")
        assert "AB-1234" not in result
        assert "producto" in result
        assert "bueno" in result

    def test_digits_dash_letters(self):
        result = strip_sku_patterns("item 001-XYZ disponible")
        assert "disponible" in result

    def test_ref_pattern(self):
        result = strip_sku_patterns("ref. 12345-A producto")
        assert "producto" in result

    def test_preserves_normal_words(self):
        result = strip_sku_patterns("saco de arroz blanco")
        assert result == "saco de arroz blanco"

    def test_empty(self):
        assert strip_sku_patterns("") == ""


class TestStripUnitsAdjacent:
    def test_number_unit(self):
        result = strip_units_adjacent("saco de 100 lbs arroz")
        assert "100" not in result
        assert "lbs" not in result.lower()
        assert "saco" in result
        assert "arroz" in result

    def test_number_unit_no_space(self):
        result = strip_units_adjacent("botella 500ml agua")
        assert "500ml" not in result.lower()
        assert "botella" in result
        assert "agua" in result

    def test_preserves_standalone_unit_word(self):
        result = strip_units_adjacent("caja de unidades varias")
        assert "unidades" in result

    def test_kg(self):
        result = strip_units_adjacent("pollo 2.5 kg fresco")
        assert "2.5" not in result
        assert "pollo" in result
        assert "fresco" in result

    def test_empty(self):
        assert strip_units_adjacent("") == ""


class TestStripUnitsAlways:
    def test_removes_standalone(self):
        result = strip_units_always("peso en lbs neto")
        assert "lbs" not in result.lower()
        assert "peso" in result
        assert "neto" in result

    def test_removes_with_number(self):
        result = strip_units_always("100 lbs de producto")
        assert "lbs" not in result.lower()
        assert "producto" in result

    def test_removes_multiple(self):
        result = strip_units_always("5 kg o 11 lbs disponible")
        assert "kg" not in result.lower()
        assert "lbs" not in result.lower()
        assert "disponible" in result

    def test_empty(self):
        assert strip_units_always("") == ""


class TestStripPunctuation:
    def test_removes_special_chars(self):
        result = strip_punctuation("hello, world! (test)")
        assert "," not in result
        assert "!" not in result
        assert "(" not in result
        assert ")" not in result

    def test_preserves_letters_and_spaces(self):
        result = strip_punctuation("café con leche")
        assert "café" in result
        assert "con" in result
        assert "leche" in result

    def test_preserves_digits(self):
        result = strip_punctuation("item 123 test")
        assert "123" in result

    def test_empty(self):
        assert strip_punctuation("") == ""


class TestStripAccents:
    def test_basic(self):
        assert strip_accents("instalación") == "instalacion"

    def test_strips_an_acute_accent(self):
        assert strip_accents("café") == "cafe"

    def test_preserves_n_tilde(self):
        assert strip_accents("ñoño") == "ñoño"
        assert strip_accents("Ñuñez") == "Ñuñez"

    def test_multiple_accents(self):
        assert strip_accents("albáñilería") == "albañileria"

    def test_no_accents(self):
        assert strip_accents("producto normal") == "producto normal"

    def test_empty(self):
        assert strip_accents("") == ""


class TestStripStopwords:
    def test_basic(self):
        assert strip_stopwords("saco de ase de lbs") == "saco ase lbs"

    def test_multiple_stopwords(self):
        result = strip_stopwords("el producto para la casa")
        assert result == "producto casa"

    def test_preserves_content_words(self):
        result = strip_stopwords("arroz blanco premium")
        assert result == "arroz blanco premium"

    def test_all_stopwords(self):
        result = strip_stopwords("de la el en")
        assert result == ""

    def test_empty(self):
        assert strip_stopwords("") == ""


class TestSortTokens:
    def test_basic(self):
        assert sort_tokens("papel blanco bond") == "blanco bond papel"

    def test_already_sorted(self):
        assert sort_tokens("abc def ghi") == "abc def ghi"

    def test_single_word(self):
        assert sort_tokens("producto") == "producto"

    def test_order_invariant(self):
        assert sort_tokens("arroz blanco") == sort_tokens("blanco arroz")

    def test_empty(self):
        assert sort_tokens("") == ""


class TestStripReferenceCodes:
    def test_strips_a_bare_reference_code(self):
        assert strip_reference_codes("v00160300012345").strip() == ""

    def test_strips_a_lettered_code_inside_a_line(self):
        out = strip_reference_codes("autorizacion seguro medico h90012345")
        assert out.split() == ["autorizacion", "seguro", "medico"]

    def test_keeps_model_numbers_with_few_digits(self):
        for keep in ("a4", "wd40", "p1102w", "usb3"):
            assert keep in strip_reference_codes(f"cable {keep} negro")

    def test_keeps_ordinary_words(self):
        text = "aceite de oliva extra virgen"
        assert strip_reference_codes(text) == text

    def test_leaves_bare_numbers_to_strip_quantities(self):
        assert strip_reference_codes("precio 25000 pesos") == "precio 25000 pesos"
        assert strip_reference_codes("cantidad 15000 unidades") == "cantidad 15000 unidades"
