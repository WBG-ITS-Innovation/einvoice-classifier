import os

import pandas as pd
import pytest

from taxonomy.build_yaml import (
    build_taxonomy,
    load_categories,
    main,
    slugify,
    write_taxonomy_yaml,
)
from taxonomy.schema import load_taxonomy, validate_taxonomy

SOURCE_ENV_VAR = "TAXONOMY_SOURCE_XLSX"
_source_xlsx = os.environ.get(SOURCE_ENV_VAR)

requires_workbook = pytest.mark.skipif(
    not (_source_xlsx and os.path.exists(_source_xlsx)),
    reason=f"set {SOURCE_ENV_VAR} to a readable .xlsx to run the integration tests",
)


def _categories(*pairs: tuple[int, str]) -> pd.DataFrame:
    return pd.DataFrame([{"source_code": code, "name": name} for code, name in pairs])


def test_slugify_strips_accents_and_lowercases():
    assert slugify("Servicios Políticos y de Asuntos Cívicos") == (
        "servicios_politicos_y_de_asuntos_civicos"
    )


def test_slugify_collapses_punctuation_and_trims_separators():
    assert slugify("Terrenos, edificios, estructuras y vías") == (
        "terrenos_edificios_estructuras_y_vias"
    )


def test_build_taxonomy_produces_valid_categories_with_source_codes():
    taxonomy = build_taxonomy(_categories((1, "Animales vivos"), (4, "Material mineral")))

    assert validate_taxonomy(taxonomy) == []
    assert [c.id for c in taxonomy.categories] == ["animales_vivos", "material_mineral"]
    assert [c.source_code for c in taxonomy.categories] == [1, 4]
    assert [c.name for c in taxonomy.categories] == ["Animales vivos", "Material mineral"]


def test_description_is_the_official_label():
    taxonomy = build_taxonomy(_categories((1, "Animales vivos")))

    assert taxonomy.categories[0].description == "Animales vivos"


def test_build_taxonomy_rejects_duplicate_slugs():
    with pytest.raises(ValueError, match="duplicate category id"):
        build_taxonomy(_categories((1, "Material mineral"), (2, "MATERIAL  MINERAL")))


def test_build_taxonomy_honours_the_version_label():
    taxonomy = build_taxonomy(_categories((1, "Animales vivos")), version="v2")

    assert taxonomy.version == "v2"


def test_yaml_round_trips_with_source_code(tmp_path):
    taxonomy = build_taxonomy(_categories((1, "Animales vivos")))
    out = tmp_path / "v1.yaml"
    write_taxonomy_yaml(taxonomy, str(out))

    reloaded = load_taxonomy(str(out))
    assert reloaded.version == "v1"
    assert reloaded.categories[0].id == "animales_vivos"
    assert reloaded.categories[0].source_code == 1
    assert reloaded.categories[0].description == "Animales vivos"
    assert validate_taxonomy(reloaded) == []


def test_load_categories_rejects_a_missing_sheet(tmp_path):
    path = tmp_path / "book.xlsx"
    pd.DataFrame({"COD_CATEGORIA_PROP": [1], "DESCRIPCION_CATEGORIA_PROP": ["X"]}).to_excel(
        path, sheet_name="OTRA", index=False
    )

    with pytest.raises(ValueError, match="not found"):
        load_categories(str(path), sheet="NOPE")


def test_load_categories_rejects_missing_columns(tmp_path):
    path = tmp_path / "book.xlsx"
    pd.DataFrame({"SOMETHING_ELSE": [1]}).to_excel(path, sheet_name="PROPUESTA", index=False)

    with pytest.raises(ValueError, match="missing columns"):
        load_categories(str(path))


def test_load_categories_matches_sheet_name_case_insensitively(tmp_path):
    path = tmp_path / "book.xlsx"
    pd.DataFrame(
        {"COD_CATEGORIA_PROP": [1], "DESCRIPCION_CATEGORIA_PROP": ["  Animales vivos  "]}
    ).to_excel(path, sheet_name="PROPUESTA", index=False)

    df = load_categories(str(path), sheet="propuesta")

    assert list(df.columns) == ["source_code", "name"]
    assert df.loc[0, "name"] == "Animales vivos"


def test_main_writes_yaml_from_a_workbook(tmp_path):
    source = tmp_path / "book.xlsx"
    pd.DataFrame(
        {
            "COD_CATEGORIA_PROP": [1, 2],
            "DESCRIPCION_CATEGORIA_PROP": ["Animales vivos", "Material mineral"],
        }
    ).to_excel(source, sheet_name="PROPUESTA", index=False)
    out = tmp_path / "v1.yaml"

    main([str(source), "--output", str(out)])

    taxonomy = load_taxonomy(str(out))
    assert [c.id for c in taxonomy.categories] == ["animales_vivos", "material_mineral"]
    assert validate_taxonomy(taxonomy) == []


@requires_workbook
def test_load_categories_against_a_real_workbook():
    df = load_categories(_source_xlsx)

    assert list(df.columns) == ["source_code", "name"]
    assert len(df) > 0
    assert df["name"].is_unique
    assert df["name"].notna().all()

    taxonomy = build_taxonomy(df)
    assert validate_taxonomy(taxonomy) == []
    assert len({c.id for c in taxonomy.categories}) == len(df)


@requires_workbook
def test_committed_taxonomy_matches_the_real_workbook():
    rebuilt = build_taxonomy(load_categories(_source_xlsx))
    committed = load_taxonomy("profiles/example/taxonomy/v1.yaml")

    assert [(c.id, c.name, c.source_code) for c in rebuilt.categories] == [
        (c.id, c.name, c.source_code) for c in committed.categories
    ]
