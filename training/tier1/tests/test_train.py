import csv
import json

import openpyxl
import pandas
import pytest

pytest.importorskip("sklearn")

from einvoice.normalize import CANONICAL, CONSERVATIVE
from preprocessor.tier1_cleaning import clean_text
from taxonomy.schema import load_taxonomy
from training.tier1.train import (
    gated_rules,
    load_invoices,
    load_procurement,
    main,
    prepare,
    stratified_split,
)

TAXONOMY = load_taxonomy("profiles/example/taxonomy/v1.yaml")


def _procurement(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\x01")
        writer.writerow(["clase_unspsc", "descripcion_usuario", "descripcion_articulo"])
        writer.writerows(rows)


def _lookup(path):
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "match-6-digitos"
    sheet.append(["COD_CATEGORIA_PROP", "DESCRIPCION_CATEGORIA_PROP", "clase_unspsc"])
    sheet.append([1, "Animales vivos", 10101500])
    sheet.append([5, "Material textil", 11151500])
    book.save(path)


def _corpus(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def data(tmp_path):
    procurement, lookup, corpus = (
        tmp_path / "procurement.csv",
        tmp_path / "lookup.xlsx",
        tmp_path / "corpus.jsonl",
    )
    _procurement(
        procurement,
        [
            (10101507, "cerdos ovejas ganado vacuno vivo", ""),
            (10101507, "ovejas vivas de granja lote", ""),
            (10101507, "ganado vacuno vivo en pie", ""),
            (10101507, "", "vacas lecheras en pie lote"),
            (11151501, "hilo de algodon tela de lino", ""),
            (11151501, "tela de algodon por metro rollo", ""),
            (11151501, "hilo de poliester industrial cono", ""),
            (11151501, "tela de lino cruda por metro", ""),
            (99999999, "sin categoria en el lookup", ""),
        ],
    )
    _lookup(lookup)
    _corpus(
        corpus,
        [
            {
                "key": "k1",
                "description": "CHIVOS VIVOS DE CRIA",
                "category": "animales_vivos",
                "source": "llm_label",
            },
            {
                "key": "k2",
                "description": "TELA DE ALGODON ESTAMPADA",
                "category": "material_textil",
                "source": "hitl_review",
            },
            {
                "key": "k3",
                "description": "GALLINAS DE GRANJA PONEDORAS VIVAS",
                "category": "animales_vivos",
                "source": "llm_label",
            },
            {
                "key": "k4",
                "description": "HILO DE LINO CRUDO EN ROLLO",
                "category": "material_textil",
                "source": "hitl_review",
            },
        ],
    )
    return procurement, lookup, corpus


def test_load_procurement_joins_the_label_and_falls_back_to_the_article_description(data):
    procurement, lookup, _ = data
    frame = load_procurement(procurement, lookup)
    assert len(frame) == 8
    assert "vacas lecheras en pie lote" in set(frame["text"])
    assert set(frame["code"]) == {1, 5}


def test_load_invoices_resolves_ids_to_codes_and_honours_restrict_keys(data):
    _, _, corpus = data
    frame = load_invoices(corpus, TAXONOMY, restrict_keys={"k1", "k2"})
    assert sorted(frame["key"]) == ["k1", "k2"]
    assert dict(zip(frame["key"], frame["code"])) == {"k1": 1, "k2": 5}


def test_prepare_normalizes_before_cleaning_and_dedups_a_non_breaking_space_variant():
    frame = pandas.DataFrame(
        {
            "text": [
                "Folders de 6 divisiones\xa0verde grande",
                "Folders de 6 divisiones verde grande",
            ],
            "code": [1, 1],
            "origin": ["procurement"] * 2,
            "key": [None] * 2,
            "source": [None] * 2,
        }
    )
    prepared = prepare(frame, min_tokens=3, normalization=CONSERVATIVE)

    expected = clean_text(CONSERVATIVE.apply("Folders de 6 divisiones verde grande"))
    assert list(prepared["text_clean"]) == [expected]


TEMPLATE = "Cargo por servicio mensual 000009370012345 Fecha:2026/03/11"
VEHICLE = "Vehiculo : AB1234567 HAOJUE XPRESS 000 Serie LC6PCJBJ0T0012345 2026 ROJO-R42"
GATE_TEXTS = [TEMPLATE, "12 x 3", VEHICLE, "Paracetamol 500MG tabletas caja"]


def _frame(texts, codes=None):
    codes = codes or [1] * len(texts)
    return pandas.DataFrame(
        {
            "text": texts,
            "code": codes,
            "origin": ["invoice"] * len(texts),
            "key": [f"k{i}" for i in range(len(texts))],
            "source": ["llm_label"] * len(texts),
        }
    )


def test_prepare_defaults_to_the_canonical_form_and_drops_what_never_reaches_tier1():
    gated = {}
    prepared = prepare(_frame(GATE_TEXTS), min_tokens=1, gated=gated)

    assert list(prepared["key"]) == ["k2", "k3"]
    assert list(prepared["text_clean"]) == [
        clean_text(CANONICAL.apply(VEHICLE)),
        clean_text(CANONICAL.apply("Paracetamol 500MG tabletas caja")),
    ]
    assert gated == {"template": 1, "letterless": 1}


def test_prepare_under_conservative_keeps_template_rows_as_it_always_has():
    gated = {}
    prepared = prepare(_frame(GATE_TEXTS), min_tokens=1, normalization=CONSERVATIVE, gated=gated)

    assert list(prepared["key"]) == ["k0", "k1", "k2", "k3"]
    assert list(prepared["text_clean"]) == [clean_text(CONSERVATIVE.apply(t)) for t in GATE_TEXTS]
    assert gated == {}


def test_prepare_drops_a_text_that_carries_two_different_labels():
    frame = pandas.DataFrame(
        {
            "text": ["arroz blanco premium", "arroz blanco premium"],
            "code": [1, 5],
            "origin": ["procurement"] * 2,
            "key": [None] * 2,
            "source": [None] * 2,
        }
    )
    prepared = prepare(frame, min_tokens=3)

    assert len(prepared) == 0


def test_prepare_drops_a_text_shorter_than_min_tokens():
    frame = pandas.DataFrame(
        {
            "text": ["corto"],
            "code": [1],
            "origin": ["procurement"],
            "key": [None],
            "source": [None],
        }
    )
    prepared = prepare(frame, min_tokens=3)

    assert len(prepared) == 0


def test_main_writes_every_artifact_and_puts_invoice_rows_in_train(data, tmp_path):
    procurement, lookup, corpus = data
    out = tmp_path / "out"
    assert (
        main(
            [
                "--procurement",
                str(procurement),
                "--lookup",
                str(lookup),
                "--invoice-corpus",
                str(corpus),
                "--variant",
                "mixed",
                "--out",
                str(out),
                "--stopwords",
                "none",
                "--test-size",
                "0.25",
                "--min-tokens",
                "3",
            ]
        )
        == 0
    )
    for name in (
        "improved_pipeline_ovr.joblib",
        "label_encoder.joblib",
        "train_deduped.parquet",
        "test_deduped.parquet",
        "cleaning_fingerprint.txt",
        "split.jsonl",
        "training_extra.json",
    ):
        assert (out / name).exists(), name
    split = [json.loads(l) for l in (out / "split.jsonl").read_text().splitlines()]
    assert all(r["split"] == "train" for r in split if r["origin"] == "invoice")
    extra = json.loads((out / "training_extra.json").read_text())
    assert extra["variant"] == "mixed" and extra["invoice_rows"] == 4
    assert extra["invoice_sources"] == {"llm_label": 2, "hitl_review": 2}
    assert extra["normalized_before_cleaning"] is True
    assert extra["input_normalization"] == "canonical-v1"
    assert extra["intake_gate"] == {"template": 0, "letterless": 0}


def test_main_records_the_normalization_it_trained_under_and_what_the_gate_dropped(data, tmp_path):
    procurement, lookup, _ = data
    corpus = tmp_path / "gated.jsonl"
    _corpus(
        corpus,
        [
            {
                "key": "t",
                "description": TEMPLATE,
                "category": "animales_vivos",
                "source": "llm_label",
            },
            {
                "key": "n",
                "description": "12 x 3",
                "category": "animales_vivos",
                "source": "llm_label",
            },
            {
                "key": "g",
                "description": "CHIVOS VIVOS DE CRIA",
                "category": "animales_vivos",
                "source": "llm_label",
            },
        ],
    )
    canonical, conservative = tmp_path / "canonical", tmp_path / "conservative"
    common = [
        "--procurement",
        str(procurement),
        "--lookup",
        str(lookup),
        "--invoice-corpus",
        str(corpus),
        "--variant",
        "mixed",
        "--stopwords",
        "none",
        "--test-size",
        "0.25",
        "--min-tokens",
        "1",
    ]
    assert main([*common, "--out", str(canonical)]) == 0
    assert main([*common, "--out", str(conservative), "--normalization", "conservative"]) == 0

    extra = json.loads((canonical / "training_extra.json").read_text())
    assert extra["input_normalization"] == "canonical-v1"
    assert extra["intake_gate"] == {"template": 1, "letterless": 1}
    assert extra["intake_gate_rules"] == gated_rules().lineage
    assert extra["invoice_rows"] == 1
    split = [json.loads(l) for l in (canonical / "split.jsonl").read_text().splitlines()]
    assert [r["key"] for r in split if r["origin"] == "invoice"] == ["g"]

    extra = json.loads((conservative / "training_extra.json").read_text())
    assert extra["input_normalization"] == "conservative"
    assert extra["intake_gate"] == {}
    assert extra["intake_gate_rules"] is None
    assert extra["invoice_rows"] == 3


def test_main_refuses_a_normalization_no_bundle_is_trained_under(data, tmp_path, capsys):
    procurement, lookup, _ = data
    with pytest.raises(SystemExit):
        main(
            [
                "--procurement",
                str(procurement),
                "--lookup",
                str(lookup),
                "--variant",
                "procurement-only",
                "--out",
                str(tmp_path / "o"),
                "--normalization",
                "aggressive",
            ]
        )
    assert "argument --normalization: invalid choice: 'aggressive'" in capsys.readouterr().err


def test_restrict_keys_limits_the_invoice_rows_the_run_actually_uses(data, tmp_path):
    from labeling.io import write_keyed
    from labeling.keys import KeyedItem

    procurement, lookup, corpus = data
    restrict = tmp_path / "restrict.jsonl"
    write_keyed(
        restrict,
        [
            KeyedItem(key="k1", representative="chivos vivos de cria", raw_count=1),
            KeyedItem(key="k3", representative="gallinas de granja ponedoras vivas", raw_count=1),
        ],
    )
    out = tmp_path / "out"
    assert (
        main(
            [
                "--procurement",
                str(procurement),
                "--lookup",
                str(lookup),
                "--invoice-corpus",
                str(corpus),
                "--restrict-keys",
                str(restrict),
                "--variant",
                "mixed",
                "--out",
                str(out),
                "--stopwords",
                "none",
                "--test-size",
                "0.25",
                "--min-tokens",
                "3",
            ]
        )
        == 0
    )

    extra = json.loads((out / "training_extra.json").read_text())
    assert extra["invoice_rows"] == 2

    split = [json.loads(l) for l in (out / "split.jsonl").read_text().splitlines()]
    assert sorted(r["key"] for r in split if r["origin"] == "invoice") == ["k1", "k3"]


def test_procurement_only_ignores_the_corpus_and_invoice_only_ignores_procurement(data, tmp_path):
    procurement, lookup, corpus = data
    a, b = tmp_path / "a", tmp_path / "b"
    main(
        [
            "--procurement",
            str(procurement),
            "--lookup",
            str(lookup),
            "--invoice-corpus",
            str(corpus),
            "--variant",
            "procurement-only",
            "--out",
            str(a),
            "--stopwords",
            "none",
            "--test-size",
            "0.25",
        ]
    )
    main(
        [
            "--procurement",
            str(procurement),
            "--lookup",
            str(lookup),
            "--invoice-corpus",
            str(corpus),
            "--variant",
            "invoice-only",
            "--out",
            str(b),
            "--stopwords",
            "none",
            "--test-size",
            "0.5",
            "--min-tokens",
            "1",
        ]
    )
    assert json.loads((a / "training_extra.json").read_text())["invoice_rows"] == 0
    assert json.loads((b / "training_extra.json").read_text())["procurement_rows"] == 0


def test_ecf_only_routes_a_singleton_category_into_training(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    _corpus(
        corpus,
        [
            {
                "key": "k1",
                "description": "CHIVOS VIVOS DE CRIA",
                "category": "animales_vivos",
                "source": "llm_label",
            },
            {
                "key": "k2",
                "description": "TELA DE ALGODON ESTAMPADA",
                "category": "material_textil",
                "source": "hitl_review",
            },
            {
                "key": "k3",
                "description": "GALLINAS DE GRANJA PONEDORAS VIVAS",
                "category": "animales_vivos",
                "source": "llm_label",
            },
            {
                "key": "k4",
                "description": "HILO DE LINO CRUDO EN ROLLO",
                "category": "material_textil",
                "source": "hitl_review",
            },
            {
                "key": "k5",
                "description": "PIEDRA CALIZA TRITURADA FINA",
                "category": "material_mineral",
                "source": "llm_label",
            },
        ],
    )
    out = tmp_path / "out"
    assert (
        main(
            [
                "--invoice-corpus",
                str(corpus),
                "--variant",
                "invoice-only",
                "--out",
                str(out),
                "--stopwords",
                "none",
                "--test-size",
                "0.5",
                "--min-tokens",
                "1",
            ]
        )
        == 0
    )

    extra = json.loads((out / "training_extra.json").read_text())
    assert extra["singleton_categories"] == {"rows": 1, "codes": [4]}

    split = [json.loads(l) for l in (out / "split.jsonl").read_text().splitlines()]
    singleton_row = next(r for r in split if r["key"] == "k5")
    assert singleton_row["split"] == "train"


def test_stratified_split_reports_no_singletons_when_every_class_has_two(data):
    _, _, corpus = data
    invoices = load_invoices(corpus, TAXONOMY)
    train_idx, test_idx, singleton_codes = stratified_split(invoices, test_size=0.5, seed=0)
    assert singleton_codes == []
    assert sorted(train_idx + test_idx) == sorted(invoices.index)


def test_stopwords_spanish_refuses_with_the_one_time_download_command():
    from training.tier1.train import _stop_words

    try:
        from nltk.corpus import stopwords

        stopwords.words("spanish")
    except LookupError:
        pass
    else:
        pytest.skip("NLTK's Spanish stopwords are already installed in this environment")

    with pytest.raises(SystemExit, match=r"nltk\.download\('stopwords'\)"):
        _stop_words("spanish")


def _svc_fixture(tmp_path):
    procurement, lookup = tmp_path / "procurement.csv", tmp_path / "lookup.xlsx"
    _procurement(
        procurement,
        [
            (10101507, "cerdos ovejas ganado vacuno vivo", ""),
            (10101507, "ovejas vivas de granja lote", ""),
            (10101507, "ganado vacuno vivo en pie", ""),
            (10101507, "vacas lecheras en pie lote", ""),
            (10101507, "chivos vivos de cria", ""),
            (10101507, "gallinas ponedoras vivas", ""),
            (11151501, "hilo de algodon tela de lino", ""),
            (11151501, "tela de algodon por metro rollo", ""),
            (11151501, "hilo de poliester industrial cono", ""),
            (11151501, "tela de lino cruda por metro", ""),
            (11151501, "tela estampada de algodon", ""),
            (11151501, "hilo de lino crudo en rollo", ""),
        ],
    )
    _lookup(lookup)
    return procurement, lookup


def test_svc_calibrated_word_char_fits_a_calibrated_union_and_records_the_recipe(tmp_path):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import FeatureUnion

    procurement, lookup = _svc_fixture(tmp_path)
    out = tmp_path / "out"
    assert (
        main(
            [
                "--procurement",
                str(procurement),
                "--lookup",
                str(lookup),
                "--variant",
                "procurement-only",
                "--out",
                str(out),
                "--stopwords",
                "none",
                "--test-size",
                "0.25",
                "--min-tokens",
                "1",
                "--model",
                "svc-calibrated",
                "--vectorizer",
                "word-char",
            ]
        )
        == 0
    )

    import joblib

    pipeline = joblib.load(out / "improved_pipeline_ovr.joblib")
    assert isinstance(pipeline.named_steps["tfidf"], FeatureUnion)
    assert isinstance(pipeline.named_steps["clf"], CalibratedClassifierCV)
    assert len(pipeline.named_steps["clf"].calibrated_classifiers_) == 3
    probabilities = pipeline.predict_proba(["ovejas vivas", "tela de algodon"])
    assert probabilities.shape == (2, 2)
    assert abs(probabilities.sum(axis=1) - 1.0).max() < 1e-9

    extra = json.loads((out / "training_extra.json").read_text())
    assert extra["model"] == "svc-calibrated"
    assert extra["vectorizer"] == "word-char"
    assert extra["min_tokens_filter"] == 1


def test_the_default_recipe_is_still_word_tfidf_into_ovr_logistic_regression(data, tmp_path):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier

    procurement, lookup, _ = data
    out = tmp_path / "out"
    main(
        [
            "--procurement",
            str(procurement),
            "--lookup",
            str(lookup),
            "--variant",
            "procurement-only",
            "--out",
            str(out),
            "--stopwords",
            "none",
            "--test-size",
            "0.25",
        ]
    )

    import joblib

    pipeline = joblib.load(out / "improved_pipeline_ovr.joblib")
    vectorizer, classifier = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]
    assert type(vectorizer) is TfidfVectorizer
    assert (vectorizer.max_features, vectorizer.ngram_range, vectorizer.min_df) == (
        66_823,
        (1, 2),
        2,
    )
    assert type(classifier) is OneVsRestClassifier
    assert type(classifier.estimator) is LogisticRegression
    extra = json.loads((out / "training_extra.json").read_text())
    assert (extra["model"], extra["vectorizer"], extra["min_tokens_filter"]) == (
        "lr-ovr",
        "word",
        3,
    )


def test_an_unknown_model_or_vectorizer_is_refused_by_name():
    from training.tier1.train import build_classifier, build_vectorizer

    with pytest.raises(ValueError, match="unknown model 'svm'"):
        build_classifier("svm")
    with pytest.raises(ValueError, match="unknown vectorizer 'chars'"):
        build_vectorizer("chars", None)


TRN_ACH = "Trn_ACH  Afiliados 000009370067890 Fecha:2025/06/17"


def test_the_intake_gate_drops_only_the_families_the_rules_file_maps(tmp_path, monkeypatch):
    import training.tier1.train as train

    rules = tmp_path / "rules.yaml"
    rules.write_text(
        "version: t\ntaxonomy_version: v1\n"
        "patterns:\n"
        "  - {name: cargo, match: '^cargo', category: servicios_financieros_y_de_seguros}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(train, "pack_intake_rules", lambda: rules)

    assert train.intake_gate(TEMPLATE, CANONICAL.apply(TEMPLATE)) == "template"
    assert train.intake_gate(TRN_ACH, CANONICAL.apply(TRN_ACH)) is None


def test_a_per_diem_line_is_gated_as_a_template():
    from training.tier1.train import intake_gate

    raw = "VIATICOS A CARLOS M Y PEDRO DIAZ"
    assert intake_gate(raw, CANONICAL.apply(raw)) == "template"


def test_an_out_of_scope_pattern_is_not_gated():
    from training.tier1.train import gated_rules, intake_gate

    raw = "Reposicion de caja chica No. 14"
    match = gated_rules().match(raw)
    assert match is not None and match.category is None
    assert intake_gate(raw, CANONICAL.apply(raw)) is None


def _withheld(tmp_path, gold_keys, groups):
    gold, groups_path = tmp_path / "gold.jsonl", tmp_path / "groups.jsonl"
    _corpus(
        gold,
        [
            {"key": k, "description": k, "category": None, "source": "hitl_review"}
            for k in gold_keys
        ],
    )
    _corpus(groups_path, [{"key": k, "group": g} for k, g in groups.items()])
    return ["--withhold", str(gold), "--groups", str(groups_path)]


def _mixed(data, tmp_path, *extra):
    procurement, lookup, corpus = data
    return main(
        [
            "--procurement",
            str(procurement),
            "--lookup",
            str(lookup),
            "--invoice-corpus",
            str(corpus),
            "--variant",
            "mixed",
            "--out",
            str(tmp_path / "out"),
            "--stopwords",
            "none",
            "--test-size",
            "0.25",
            "--min-tokens",
            "3",
            *extra,
        ]
    )


GROUPS = {"k1": 1, "k2": 2, "k3": 3, "k4": 4, "g1": 9, "g2": 3}


def test_withhold_refuses_a_training_key_that_is_a_withheld_key(data, tmp_path):
    with pytest.raises(
        SystemExit, match="invoice training data overlaps --withhold: key 'k2' is in both slices"
    ):
        _mixed(data, tmp_path, *_withheld(tmp_path, ["k2"], GROUPS))
    assert not (tmp_path / "out").exists()


def test_withhold_refuses_a_training_key_sharing_a_group_with_a_withheld_key(data, tmp_path):
    with pytest.raises(
        SystemExit, match="invoice training data overlaps --withhold: key 'k3' shares group 3"
    ):
        _mixed(data, tmp_path, *_withheld(tmp_path, ["g2"], GROUPS))


def test_withhold_refuses_a_training_key_with_no_group(data, tmp_path):
    groups = {k: g for k, g in GROUPS.items() if k != "k4"}
    with pytest.raises(
        SystemExit,
        match="invoice training data overlaps --withhold: 1 keys have no group, first 'k4'",
    ):
        _mixed(data, tmp_path, *_withheld(tmp_path, ["g1"], groups))


def test_withhold_passes_a_disjoint_corpus_and_records_what_it_withheld(data, tmp_path):
    assert _mixed(data, tmp_path, *_withheld(tmp_path, ["g1"], GROUPS)) == 0
    extra = json.loads((tmp_path / "out" / "training_extra.json").read_text())
    assert extra["withheld"] == {"files": ["gold.jsonl"], "keys": 1, "groups": 1}
    assert extra["invoice_rows"] == 4


@pytest.mark.parametrize("variant", ["mixed", "invoice-only"])
def test_a_variant_that_reads_invoice_rows_refuses_to_run_without_a_corpus(data, tmp_path, variant):
    procurement, lookup, _ = data
    with pytest.raises(SystemExit, match=f"^--variant {variant} needs --invoice-corpus$"):
        main(
            [
                "--procurement",
                str(procurement),
                "--lookup",
                str(lookup),
                "--variant",
                variant,
                "--out",
                str(tmp_path / "out"),
            ]
        )
    assert not (tmp_path / "out").exists()


def test_withhold_and_groups_go_together(data, tmp_path):
    with pytest.raises(SystemExit, match="--withhold and --groups go together"):
        _mixed(data, tmp_path, "--groups", str(tmp_path / "groups.jsonl"))


def test_a_run_without_withhold_records_none(data, tmp_path):
    assert _mixed(data, tmp_path) == 0
    assert json.loads((tmp_path / "out" / "training_extra.json").read_text())["withheld"] is None


def _rare_corpus(path):
    rows = [
        {
            "key": f"a{i}",
            "description": f"CHIVOS VIVOS DE CRIA LOTE {w}",
            "category": "animales_vivos",
            "source": "llm_label",
        }
        for i, w in enumerate(["uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho"])
    ]
    rows += [
        {
            "key": f"t{i}",
            "description": f"TELA DE ALGODON ESTAMPADA ROLLO {w}",
            "category": "material_textil",
            "source": "llm_label",
        }
        for i, w in enumerate(["uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho"])
    ]
    rows += [
        {
            "key": "m1",
            "description": "PIEDRA CALIZA TRITURADA FINA",
            "category": "material_mineral",
            "source": "llm_label",
        },
        {
            "key": "m2",
            "description": "ARENA SILICA LAVADA GRUESA",
            "category": "material_mineral",
            "source": "llm_label",
        },
    ]
    _corpus(path, rows)


def test_svc_calibrated_leaves_out_a_category_too_rare_to_calibrate_and_records_it(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    _rare_corpus(corpus)
    out = tmp_path / "out"
    assert (
        main(
            [
                "--invoice-corpus",
                str(corpus),
                "--variant",
                "invoice-only",
                "--out",
                str(out),
                "--stopwords",
                "none",
                "--test-size",
                "0.25",
                "--min-tokens",
                "1",
                "--model",
                "svc-calibrated",
                "--vectorizer",
                "word-char",
            ]
        )
        == 0
    )

    extra = json.loads((out / "training_extra.json").read_text())
    split = [json.loads(line) for line in (out / "split.jsonl").read_text().splitlines()]
    unused = [row for row in split if row["split"] == "unused"]
    assert extra["uncalibrated_categories"]["codes"] == [4]
    assert extra["uncalibrated_categories"]["rows"] == len(unused) >= 1
    assert {row["key"] for row in unused} == {"m1", "m2"}
    import joblib

    assert 4 not in set(joblib.load(out / "label_encoder.joblib").classes_)


def test_lr_ovr_keeps_a_rare_category_since_it_needs_no_calibration_folds(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    _rare_corpus(corpus)
    out = tmp_path / "out"
    assert (
        main(
            [
                "--invoice-corpus",
                str(corpus),
                "--variant",
                "invoice-only",
                "--out",
                str(out),
                "--stopwords",
                "none",
                "--test-size",
                "0.25",
                "--min-tokens",
                "1",
            ]
        )
        == 0
    )
    extra = json.loads((out / "training_extra.json").read_text())
    assert extra["uncalibrated_categories"] == {"rows": 0, "test_rows": 0, "codes": []}
