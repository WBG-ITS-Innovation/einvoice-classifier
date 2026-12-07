from taxonomy.schema import ABSTAINED, Category, Taxonomy, load_taxonomy, validate_taxonomy


def _taxonomy(*categories: Category) -> Taxonomy:
    return Taxonomy(version="v1", categories=list(categories))


def test_valid_taxonomy_has_no_errors():
    taxonomy = _taxonomy(
        Category(id="food", name="Alimentos", description="Productos alimenticios."),
        Category(
            id="food_oils",
            name="Aceites",
            description="Aceites comestibles.",
            parent_id="food",
        ),
    )
    assert validate_taxonomy(taxonomy) == []


def test_duplicate_id_is_rejected():
    taxonomy = _taxonomy(
        Category(id="food", name="Alimentos", description="Uno."),
        Category(id="food", name="Alimentos 2", description="Dos."),
    )
    errors = validate_taxonomy(taxonomy)
    assert any("duplicate category id: food" in e for e in errors)


def test_the_reserved_abstention_id_is_rejected():
    taxonomy = _taxonomy(Category(id=ABSTAINED, name="Abstencion", description="Uno."))
    errors = validate_taxonomy(taxonomy)
    assert f"reserved category id: {ABSTAINED}" in errors


def test_unresolved_parent_is_rejected():
    taxonomy = _taxonomy(
        Category(id="food_oils", name="Aceites", description="Aceites.", parent_id="missing"),
    )
    errors = validate_taxonomy(taxonomy)
    assert any("unresolved parent_id" in e for e in errors)


def test_empty_description_is_rejected():
    taxonomy = _taxonomy(Category(id="food", name="Alimentos", description=""))
    errors = validate_taxonomy(taxonomy)
    assert any("empty description: food" in e for e in errors)


def test_a_self_referential_parent_is_rejected_and_reported_as_a_cycle_too():
    taxonomy = _taxonomy(Category(id="a", name="A", description="A.", parent_id="a"))
    assert validate_taxonomy(taxonomy) == [
        "self-referential parent: a",
        "cycle detected involving category: a",
    ]


def test_cycle_is_rejected():
    taxonomy = _taxonomy(
        Category(id="a", name="A", description="A.", parent_id="b"),
        Category(id="b", name="B", description="B.", parent_id="a"),
    )
    errors = validate_taxonomy(taxonomy)
    assert any("cycle detected" in e for e in errors)


def test_category_source_code_defaults_to_none():
    category = Category(id="food", name="Alimentos", description="d")
    assert category.source_code is None


def test_load_taxonomy_round_trips(tmp_path):
    yaml_text = """
version: v1
categories:
  - id: food
    name: Alimentos
    description: Productos alimenticios.
  - id: food_oils
    name: Aceites
    description: Aceites comestibles.
    parent_id: food
"""
    path = tmp_path / "v1.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    taxonomy = load_taxonomy(str(path))
    assert taxonomy.version == "v1"
    assert len(taxonomy.categories) == 2
    assert taxonomy.categories[1].parent_id == "food"
