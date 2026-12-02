from preprocessor.pipeline import (
    Pipeline,
    cache_pipeline,
    classifier_pipeline,
    normalize_for_cache,
    normalize_for_classifier,
)
from preprocessor.steps import collapse_whitespace, lowercase, nfc_normalize


class TestPipeline:
    def test_empty_pipeline(self):
        pipe = Pipeline(steps=[])
        assert pipe.apply("hello") == "hello"

    def test_single_step(self):
        pipe = Pipeline(steps=[lowercase])
        assert pipe.apply("HELLO") == "hello"

    def test_multiple_steps(self):
        pipe = Pipeline(steps=[lowercase, collapse_whitespace])
        assert pipe.apply("  HELLO   WORLD  ") == "hello world"

    def test_deterministic(self):
        pipe = Pipeline(steps=[nfc_normalize, lowercase, collapse_whitespace])
        text = "  CAFÉ  CON  LECHE  "
        assert pipe.apply(text) == pipe.apply(text)

    def test_apply_incremental(self):
        pipe = Pipeline(steps=[lowercase, collapse_whitespace])
        result = pipe.apply_incremental("  HELLO  ")
        assert len(result) == 3
        assert result[0] == {"step": "input", "result": "  HELLO  "}
        assert result[1] == {"step": "lowercase", "result": "  hello  "}
        assert result[2] == {"step": "collapse_whitespace", "result": "hello"}


class TestCachePipeline:
    def test_collapses_quantities(self):
        pipe = cache_pipeline()
        result1 = pipe.apply("SACO DE ASE DE 100 LBS")
        result2 = pipe.apply("SACO DE ASE DE 50 LBS")
        assert result1 == result2

    def test_collapses_dates(self):
        pipe = cache_pipeline()
        result1 = pipe.apply("FACTURA 15/03/2025 SERVICIO LIMPIEZA")
        result2 = pipe.apply("FACTURA 20/06/2025 SERVICIO LIMPIEZA")
        assert result1 == result2

    def test_deterministic(self):
        pipe = cache_pipeline()
        text = "PRODUCTO ABC-123 DE 500 ML FECHA 01/01/2025"
        assert pipe.apply(text) == pipe.apply(text)

    def test_not_empty_for_real_descriptions(self):
        pipe = cache_pipeline()
        result = pipe.apply("ARROZ BLANCO PREMIUM")
        assert "arroz" in result
        assert "blanco" in result
        assert "premium" in result

    def test_collapses_accents(self):
        pipe = cache_pipeline()
        result1 = pipe.apply("INSTALACIÓN ELÉCTRICA")
        result2 = pipe.apply("INSTALACION ELECTRICA")
        assert result1 == result2

    def test_collapses_stopwords(self):
        pipe = cache_pipeline()
        result1 = pipe.apply("SACO DE ARROZ")
        result2 = pipe.apply("SACO ARROZ")
        assert result1 == result2

    def test_collapses_word_order(self):
        pipe = cache_pipeline()
        result1 = pipe.apply("PAPEL BLANCO BOND")
        result2 = pipe.apply("PAPEL BOND BLANCO")
        assert result1 == result2


class TestClassifierPipeline:
    def test_preserves_numbers(self):
        pipe = classifier_pipeline()
        result = pipe.apply("SACO DE 100 LBS")
        assert "100" in result
        assert "lbs" in result

    def test_preserves_punctuation(self):
        pipe = classifier_pipeline()
        result = pipe.apply("PRODUCTO (TIPO A)")
        assert "(" in result

    def test_lowercases(self):
        pipe = classifier_pipeline()
        assert pipe.apply("HELLO") == "hello"


class TestConvenienceFunctions:
    def test_normalize_for_cache(self):
        result = normalize_for_cache("SACO DE ASE DE 100 LBS")
        assert "100" not in result
        assert "saco" in result

    def test_normalize_for_classifier(self):
        result = normalize_for_classifier("  SACO DE ASE  DE 100 LBS  ")
        assert result == "saco de ase de 100 lbs"
