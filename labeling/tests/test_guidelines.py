import openpyxl
import pytest

from einvoice.llm.prompt import load_descriptions
from labeling.guidelines import (
    MAX_DESCRIPTION_CHARS,
    excerpts,
    load_crosswalk,
    render_guidelines,
    write_provisional_descriptions,
)
from taxonomy.schema import load_taxonomy

TAXONOMY = load_taxonomy("profiles/example/taxonomy/v1.yaml")


def write_workbook(path, six_digit, eight_digit):
    book = openpyxl.Workbook()
    sheet6 = book.active
    sheet6.title = "match-6-digitos"
    sheet6.append(["COD_CATEGORIA_PROP", "DESCRIPCION_CATEGORIA_PROP", "clase_unspsc"])
    for row in six_digit:
        sheet6.append(list(row))
    sheet8 = book.create_sheet("match-8-digitos")
    sheet8.append(
        [
            "COD_CATEGORIA_PROP",
            "DESCRIPCION_CATEGORIA_PROP",
            "subclase_unspsc",
            "descripcion_articulo",
        ]
    )
    for row in eight_digit:
        sheet8.append(list(row))
    book.save(path)


@pytest.fixture
def workbook(tmp_path):
    path = tmp_path / "crosswalk.xlsx"
    write_workbook(
        path,
        six_digit=[
            (1, "Animales vivos", 10101500),
            (1, "Animales vivos", 10101600),
            (5, "Material textil", 11151500),
        ],
        eight_digit=[
            (1, "Animales vivos", 10101507, "Ovejas"),
            (1, "Animales vivos", 10101511, "Cerdos"),
            (1, "Animales vivos", 10101601, "Gallinas"),
            (1, "Animales vivos", 10101601, "Gallinas"),
            (5, "Material textil", 11151501, "Hilo de algodon"),
        ],
    )
    return path


def test_load_crosswalk_groups_classes_by_category_and_commodities_by_class(workbook):
    crosswalk = load_crosswalk(workbook)
    assert crosswalk.classes[1] == (10101500, 10101600)
    assert crosswalk.classes[5] == (11151500,)
    assert crosswalk.commodities[10101500] == ("Ovejas", "Cerdos")
    assert crosswalk.commodities[10101600] == ("Gallinas",)


def test_render_guidelines_refuses_a_category_code_the_taxonomy_lacks(workbook, tmp_path):
    bad = tmp_path / "bad.xlsx"
    write_workbook(bad, six_digit=[(999, "Nada", 10101500)], eight_digit=[])
    with pytest.raises(ValueError, match="999"):
        render_guidelines(
            load_crosswalk(bad), TAXONOMY, version="v0", workbook_name="bad.xlsx", decisions=""
        )


def test_render_lists_every_category_exactly_once(workbook):
    text = render_guidelines(
        load_crosswalk(workbook),
        TAXONOMY,
        version="v0",
        workbook_name="crosswalk.xlsx",
        decisions="",
    )
    for category in TAXONOMY.categories:
        assert text.count(f"## {category.source_code}. {category.name} (`{category.id}`)") == 1


def test_render_names_a_category_with_no_crosswalk_classes_rather_than_omitting_it(workbook):
    text = render_guidelines(
        load_crosswalk(workbook),
        TAXONOMY,
        version="v0",
        workbook_name="crosswalk.xlsx",
        decisions="",
    )
    section = text.split("## 80. Terrenos, edificios, estructuras y vías")[1].split("\n## ")[0]
    assert "Sin clases en el crosswalk" in section


def test_render_carries_the_classes_and_commodities_under_their_category(workbook):
    text = render_guidelines(
        load_crosswalk(workbook),
        TAXONOMY,
        version="v0",
        workbook_name="crosswalk.xlsx",
        decisions="",
    )
    section = text.split("## 1. Animales vivos")[1].split("\n## ")[0]
    assert "10101500: Ovejas, Cerdos" in section
    assert "10101600: Gallinas" in section


def test_render_appends_the_decisions_verbatim_and_names_the_version_and_source(workbook):
    decisions = "## Decisiones\n\n- Los aceites comestibles son `aceites_y_grasas`.\n"
    text = render_guidelines(
        load_crosswalk(workbook),
        TAXONOMY,
        version="v1",
        workbook_name="crosswalk.xlsx",
        decisions=decisions,
    )
    assert text.endswith(decisions)
    assert "version: v1" in text
    assert "crosswalk.xlsx" in text
    assert "provisional" in text


def test_excerpts_sample_within_the_cap_and_from_the_category_alone(workbook):
    mapping = excerpts(load_crosswalk(workbook), TAXONOMY, per_category=2)
    picked = mapping["animales_vivos"].split("; ")
    assert len(picked) == 2 and set(picked) <= {"Ovejas", "Cerdos", "Gallinas"}
    assert mapping["material_textil"] == "Hilo de algodon"
    assert "terrenos_edificios_estructuras_y_vias" not in mapping


def wide_workbook(path, classes=10, names_per_class=1, extra=()):
    six = [(1, "Animales vivos", 10100000 + 100 * c) for c in range(classes)] + [
        row[:3] for row in extra
    ]
    eight = [
        (1, "Animales vivos", 10100000 + 100 * c + n + 1, f"Animal {c}-{n}")
        for c in range(classes)
        for n in range(names_per_class)
    ] + [(row[0], row[1], row[2] + 1, row[3]) for row in extra]
    write_workbook(path, six_digit=six, eight_digit=eight)
    return load_crosswalk(path)


def test_excerpts_reach_every_class_not_only_the_lowest_numbered(tmp_path):
    crosswalk = wide_workbook(tmp_path / "w.xlsx", classes=10)
    seen = set()
    for seed in range(50):
        seen.update(
            excerpts(crosswalk, TAXONOMY, per_category=8, seed=seed)["animales_vivos"].split("; ")
        )
    assert seen == {f"Animal {c}-0" for c in range(10)}


def test_excerpts_reach_past_the_first_names_of_one_class(tmp_path):
    crosswalk = wide_workbook(tmp_path / "w.xlsx", classes=1, names_per_class=20)
    seen = set()
    for seed in range(50):
        seen.update(
            excerpts(crosswalk, TAXONOMY, per_category=8, seed=seed)["animales_vivos"].split("; ")
        )
    assert len(seen) == 20


def test_excerpts_pick_a_name_listed_under_two_classes_once(tmp_path):
    path = tmp_path / "dup.xlsx"
    write_workbook(
        path,
        six_digit=[(1, "Animales vivos", 10101500), (1, "Animales vivos", 10101600)],
        eight_digit=[
            (1, "Animales vivos", 10101501, "Ovejas"),
            (1, "Animales vivos", 10101601, "Ovejas"),
        ],
    )
    assert excerpts(load_crosswalk(path), TAXONOMY, per_category=8)["animales_vivos"] == "Ovejas"


def test_excerpts_give_every_name_when_the_pool_is_under_the_cap(tmp_path):
    crosswalk = wide_workbook(tmp_path / "w.xlsx", classes=3)
    picked = excerpts(crosswalk, TAXONOMY, per_category=8)["animales_vivos"].split("; ")
    assert sorted(picked) == ["Animal 0-0", "Animal 1-0", "Animal 2-0"]


def test_excerpts_repeat_under_a_seed_and_move_with_it(tmp_path):
    crosswalk = wide_workbook(tmp_path / "w.xlsx", classes=30)
    first = excerpts(crosswalk, TAXONOMY, per_category=8, seed=0)
    assert excerpts(crosswalk, TAXONOMY, per_category=8, seed=0) == first
    assert excerpts(crosswalk, TAXONOMY, per_category=8, seed=1) != first


def test_excerpts_of_one_category_do_not_move_when_an_earlier_one_is_added(tmp_path):
    textil = [(5, "Material textil", 11150000 + 100 * c, f"Hilo {c}") for c in range(30)]
    alone = wide_workbook(tmp_path / "a.xlsx", classes=0, extra=textil)
    widened = wide_workbook(tmp_path / "b.xlsx", classes=30, extra=textil)
    assert "animales_vivos" not in excerpts(alone, TAXONOMY)
    assert (
        excerpts(widened, TAXONOMY)["material_textil"]
        == excerpts(alone, TAXONOMY)["material_textil"]
    )


def test_excerpts_do_not_move_when_the_workbook_rows_are_reordered(tmp_path):
    six = [(1, "Animales vivos", 10101500), (1, "Animales vivos", 10101600)]
    eight = [
        (1, "Animales vivos", clase + n + 1, f"Animal {clase}-{n}")
        for clase in (10101500, 10101600)
        for n in range(15)
    ]
    write_workbook(tmp_path / "a.xlsx", six_digit=six, eight_digit=eight)
    write_workbook(tmp_path / "b.xlsx", six_digit=six[::-1], eight_digit=eight[::-1])
    first = excerpts(load_crosswalk(tmp_path / "a.xlsx"), TAXONOMY)["animales_vivos"]
    assert excerpts(load_crosswalk(tmp_path / "b.xlsx"), TAXONOMY)["animales_vivos"] == first


def test_the_excerpts_command_samples_under_its_seed_and_records_it(tmp_path):
    import yaml

    from labeling.__main__ import main

    wide_workbook(tmp_path / "w.xlsx", classes=30)
    outputs = {}
    for seed in (0, 1):
        out = tmp_path / f"excerpts-{seed}.yaml"
        main(
            [
                "guidelines",
                "excerpts",
                "--workbook",
                str(tmp_path / "w.xlsx"),
                "--sampler",
                "flat",
                "--seed",
                str(seed),
                "--output",
                str(out),
            ]
        )
        rows = {r["id"]: r for r in yaml.safe_load(out.read_text(encoding="utf-8"))["descriptions"]}
        assert rows["animales_vivos"]["generated_by"] == f"crosswalk:w.xlsx;seed={seed}"
        outputs[seed] = rows["animales_vivos"]["description"]
    crosswalk = load_crosswalk(tmp_path / "w.xlsx")
    assert outputs[1] == excerpts(crosswalk, TAXONOMY, seed=1)["animales_vivos"] != outputs[0]


def test_excerpts_never_exceed_the_description_limit(workbook):
    mapping = excerpts(load_crosswalk(workbook), TAXONOMY, per_category=500)
    assert all(len(text) <= MAX_DESCRIPTION_CHARS for text in mapping.values())


def ranked(crosswalk, **kwargs):
    from labeling.guidelines import ranked_excerpts

    return {
        cid: text.split("; ")
        for cid, text in ranked_excerpts(crosswalk, TAXONOMY, **kwargs).items()
    }


def classes_workbook(path, names_by_class):
    six = [(1, "Animales vivos", 10100000 + 100 * c) for c in range(len(names_by_class))]
    eight = [
        (1, "Animales vivos", 10100000 + 100 * c + n + 1, name)
        for c, names in enumerate(names_by_class)
        for n, name in enumerate(names)
    ]
    write_workbook(path, six_digit=six, eight_digit=eight)
    return load_crosswalk(path)


def test_ranked_excerpts_without_purchases_take_one_name_from_every_class_before_a_second(tmp_path):
    crosswalk = classes_workbook(
        tmp_path / "w.xlsx", [[f"Animal {c}-{n}" for n in range(3)] for c in range(10)]
    )
    for seed in range(20):
        picked = ranked(crosswalk, per_category=10, seed=seed)["animales_vivos"]
        assert sorted(name.split("-")[0] for name in picked) == sorted(
            f"Animal {c}" for c in range(10)
        )


def test_ranked_excerpts_without_purchases_reach_every_name_of_a_class_across_seeds(tmp_path):
    crosswalk = classes_workbook(tmp_path / "w.xlsx", [[f"Animal {n}" for n in range(20)]])
    seen = set()
    for seed in range(50):
        seen.update(ranked(crosswalk, per_category=4, seed=seed)["animales_vivos"])
    assert len(seen) == 20


def test_ranked_excerpts_visit_the_most_bought_classes_first_and_their_most_bought_name_first(
    tmp_path,
):
    crosswalk = classes_workbook(
        tmp_path / "w.xlsx",
        [["Rare a", "Rare b"], ["Common a", "Common b"], ["Middle a", "Middle b"]],
    )
    purchases = {
        "Rare a": 60,
        "Rare b": 55,
        "Common a": 900,
        "Common b": 1000,
        "Middle a": 400,
        "Middle b": 80,
    }
    assert ranked(crosswalk, purchases=purchases, per_category=3)["animales_vivos"] == [
        "Common b",
        "Middle a",
        "Rare a",
    ]


def test_ranked_excerpts_hold_back_a_rarely_bought_name_until_every_better_bought_one_is_used(
    tmp_path,
):
    crosswalk = classes_workbook(tmp_path / "w.xlsx", [["Tyre", "Brake"], ["Seaplane"]])
    purchases = {"Tyre": 1000, "Brake": 900, "Seaplane": 10}
    assert ranked(crosswalk, purchases=purchases, per_category=2)["animales_vivos"] == [
        "Tyre",
        "Brake",
    ]
    assert ranked(crosswalk, purchases=purchases, per_category=2, min_purchases=5)[
        "animales_vivos"
    ] == ["Tyre", "Seaplane"]


def test_ranked_excerpts_give_an_overridden_category_its_own_count(tmp_path):
    textil = [(5, "Material textil", 11150000 + 100 * c, f"Hilo {c}") for c in range(30)]
    crosswalk = wide_workbook(tmp_path / "w.xlsx", classes=30, extra=textil)
    picked = ranked(crosswalk, per_category=8, overrides={"material_textil": 20})
    assert len(picked["animales_vivos"]) == 8
    assert len(picked["material_textil"]) == 20


def test_ranked_excerpts_refuse_an_override_naming_no_category(tmp_path):
    from labeling.guidelines import ranked_excerpts

    crosswalk = wide_workbook(tmp_path / "w.xlsx", classes=3)
    with pytest.raises(ValueError, match="no category 'vehiculos' in taxonomy"):
        ranked_excerpts(crosswalk, TAXONOMY, overrides={"vehiculos": 32})


def test_ranked_excerpts_refuse_a_count_below_one(tmp_path):
    from labeling.guidelines import ranked_excerpts

    crosswalk = wide_workbook(tmp_path / "w.xlsx", classes=3)
    with pytest.raises(ValueError, match="at least 1 name per category"):
        ranked_excerpts(crosswalk, TAXONOMY, overrides={"animales_vivos": 0})


def test_ranked_excerpts_are_not_cut_to_the_description_limit(tmp_path):
    from labeling.guidelines import ranked_excerpts

    crosswalk = classes_workbook(
        tmp_path / "w.xlsx", [[f"Animal de nombre bastante largo numero {c}"] for c in range(20)]
    )
    text = ranked_excerpts(crosswalk, TAXONOMY, per_category=20)["animales_vivos"]
    assert len(text) > MAX_DESCRIPTION_CHARS
    assert len(text.split("; ")) == 20


def test_ranked_excerpts_pick_a_name_listed_under_two_classes_once(tmp_path):
    crosswalk = classes_workbook(tmp_path / "w.xlsx", [["Ovejas", "Cabras"], ["ovejas", "Cerdos"]])
    picked = ranked(crosswalk, per_category=8)["animales_vivos"]
    assert len(picked) == 3
    assert {name.casefold() for name in picked} == {"ovejas", "cabras", "cerdos"}


def test_ranked_excerpts_give_every_name_when_the_category_has_fewer(tmp_path):
    crosswalk = wide_workbook(tmp_path / "w.xlsx", classes=3)
    assert sorted(ranked(crosswalk, per_category=8)["animales_vivos"]) == [
        "Animal 0-0",
        "Animal 1-0",
        "Animal 2-0",
    ]
    assert "terrenos_edificios_estructuras_y_vias" not in ranked(crosswalk)


def test_ranked_excerpts_repeat_under_a_seed_and_move_with_it(tmp_path):
    crosswalk = classes_workbook(
        tmp_path / "w.xlsx", [[f"Animal {c}-{n}" for n in range(5)] for c in range(30)]
    )
    first = ranked(crosswalk, seed=0)
    assert ranked(crosswalk, seed=0) == first
    assert ranked(crosswalk, seed=1) != first


def test_ranked_excerpts_of_one_category_do_not_move_when_an_earlier_one_is_added(tmp_path):
    textil = [(5, "Material textil", 11150000 + 100 * c, f"Hilo {c}") for c in range(30)]
    alone = wide_workbook(tmp_path / "a.xlsx", classes=0, extra=textil)
    widened = wide_workbook(tmp_path / "b.xlsx", classes=30, extra=textil)
    assert ranked(widened)["material_textil"] == ranked(alone)["material_textil"]


def test_ranked_excerpts_do_not_move_when_the_workbook_rows_are_reordered(tmp_path):
    six = [(1, "Animales vivos", 10101500), (1, "Animales vivos", 10101600)]
    eight = [
        (1, "Animales vivos", clase + n + 1, f"Animal {clase}-{n}")
        for clase in (10101500, 10101600)
        for n in range(15)
    ]
    write_workbook(tmp_path / "a.xlsx", six_digit=six, eight_digit=eight)
    write_workbook(tmp_path / "b.xlsx", six_digit=six[::-1], eight_digit=eight[::-1])
    purchases = {f"Animal 10101500-{n}": 100 for n in range(15)}
    for kwargs in ({}, {"purchases": purchases}):
        first = ranked(load_crosswalk(tmp_path / "a.xlsx"), **kwargs)
        assert ranked(load_crosswalk(tmp_path / "b.xlsx"), **kwargs) == first


def write_procurement(path, names):
    header = ["codigo_proceso", "subclase_unspsc", "descripcion_articulo", "cantidad"]
    lines = ["\x01".join(header)] + ["\x01".join(["P1", "10101501", name, "1"]) for name in names]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_count_purchases_counts_the_lines_naming_each_article_in_the_procurement_export(tmp_path):
    from labeling.guidelines import count_purchases

    write_procurement(tmp_path / "procurement.csv", ["Ovejas", " Ovejas ", "Cerdos", "", "Ovejas"])
    assert count_purchases(tmp_path / "procurement.csv") == {"Ovejas": 3, "Cerdos": 1}


def test_count_purchases_refuses_an_export_without_the_article_column(tmp_path):
    from labeling.guidelines import count_purchases

    (tmp_path / "procurement.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="descripcion_articulo"):
        count_purchases(tmp_path / "procurement.csv")


def test_the_excerpts_command_ranks_by_purchases_and_records_how(tmp_path):
    import yaml

    from labeling.__main__ import main
    from labeling.guidelines import count_purchases, ranked_excerpts

    textil = [(5, "Material textil", 11150000 + 100 * c, f"Hilo {c}") for c in range(30)]
    crosswalk = wide_workbook(tmp_path / "w.xlsx", classes=30, extra=textil)
    write_procurement(tmp_path / "procurement.csv", ["Hilo 7"] * 60 + ["Animal 3-0"] * 70)
    (tmp_path / "emphasis.txt").write_text("# contested\nmaterial_textil\n\n", encoding="utf-8")
    out = tmp_path / "excerpts.yaml"
    main(
        [
            "guidelines",
            "excerpts",
            "--workbook",
            str(tmp_path / "w.xlsx"),
            "--sampler",
            "ranked",
            "--purchases",
            str(tmp_path / "procurement.csv"),
            "--emphasis",
            str(tmp_path / "emphasis.txt"),
            "--emphasis-per-category",
            "12",
            "--output",
            str(out),
        ]
    )
    rows = {r["id"]: r for r in yaml.safe_load(out.read_text(encoding="utf-8"))["descriptions"]}
    assert rows["material_textil"]["generated_by"] == (
        "crosswalk:w.xlsx;ranked;purchases=procurement.csv;min=50;per_category=8;emphasis=emphasis.txt:12;seed=0"
    )
    assert rows["material_textil"]["description"].split("; ")[0] == "Hilo 7"
    assert len(rows["material_textil"]["description"].split("; ")) == 12
    assert rows["animales_vivos"]["description"].split("; ")[0] == "Animal 3-0"
    assert len(rows["animales_vivos"]["description"].split("; ")) == 8
    expected = ranked_excerpts(
        crosswalk,
        TAXONOMY,
        purchases=count_purchases(tmp_path / "procurement.csv"),
        overrides={"material_textil": 12},
    )
    assert {cid: row["description"] for cid, row in rows.items()} == expected


def test_the_excerpts_command_refuses_emphasis_without_its_count(tmp_path):
    from labeling.__main__ import main

    wide_workbook(tmp_path / "w.xlsx", classes=3)
    (tmp_path / "emphasis.txt").write_text("animales_vivos\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="--emphasis and --emphasis-per-category go together"):
        main(
            [
                "guidelines",
                "excerpts",
                "--workbook",
                str(tmp_path / "w.xlsx"),
                "--emphasis",
                str(tmp_path / "emphasis.txt"),
                "--output",
                str(tmp_path / "out.yaml"),
            ]
        )


def test_the_excerpts_command_refuses_ranking_options_for_the_flat_sampler(tmp_path):
    from labeling.__main__ import main

    wide_workbook(tmp_path / "w.xlsx", classes=3)
    write_procurement(tmp_path / "procurement.csv", ["Animal 0-0"])
    with pytest.raises(SystemExit, match="--sampler flat takes no --purchases"):
        main(
            [
                "guidelines",
                "excerpts",
                "--workbook",
                str(tmp_path / "w.xlsx"),
                "--sampler",
                "flat",
                "--purchases",
                str(tmp_path / "procurement.csv"),
                "--output",
                str(tmp_path / "out.yaml"),
            ]
        )


def test_load_descriptions_round_trips_what_was_written(tmp_path):
    path = tmp_path / "d.yaml"
    ids = [c.id for c in TAXONOMY.categories[:2]]
    written = {ids[0]: "Aceites y grasas.", ids[1]: "Bebidas."}
    write_provisional_descriptions(path, TAXONOMY, written, "model-x")
    assert load_descriptions(path) == written


def test_writing_descriptions_refuses_a_category_the_taxonomy_lacks(tmp_path):
    with pytest.raises(ValueError, match="'no_such' is not in the taxonomy"):
        write_provisional_descriptions(tmp_path / "d.yaml", TAXONOMY, {"no_such": "x"}, "model-x")
    assert list(tmp_path.iterdir()) == []


def test_a_failing_dump_leaves_neither_the_target_nor_a_partial(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("dump failed")

    monkeypatch.setattr("labeling.guidelines.yaml.safe_dump", boom)
    path = tmp_path / "d.yaml"
    with pytest.raises(RuntimeError, match="dump failed"):
        write_provisional_descriptions(path, TAXONOMY, {TAXONOMY.categories[0].id: "x"}, "model-x")
    assert list(tmp_path.iterdir()) == []
