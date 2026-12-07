from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from einvoice.corpus import LabeledExample
from einvoice.normalize import get_normalization
from einvoice.tier3_models import CALIBRATION_NAME, HOLDOUT_NAME
from taxonomy.schema import Category, Taxonomy
from training.tier3.train import (
    EXPORT_RECORD_NAME,
    OPSET,
    TrainingError,
    export_onnx,
    fine_tune,
    load_examples,
    split_examples,
)


def _taxonomy() -> Taxonomy:
    return Taxonomy(
        version="v1",
        categories=[
            Category(id="animales_vivos", name="A", description="A", source_code=1),
            Category(id="material_textil", name="B", description="B", source_code=5),
        ],
    )


def _rows(path: Path, rows) -> Path:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    return path


def _corpus(path: Path) -> Path:
    return _rows(
        path,
        [
            {"description": "TOROS de Lidia fina", "category": "animales_vivos"},
            {"description": "cabras lecheras finas", "category": "animales_vivos"},
            {"description": "tela de algodon fina", "category": "material_textil"},
            {"description": "hilo de seda fino", "category": "material_textil"},
        ],
    )


def _big_corpus(path: Path, per_category: int = 20) -> Path:
    rows = []
    for i in range(per_category):
        rows.append({"description": f"toros de lidia numero {i}", "category": "animales_vivos"})
        rows.append({"description": f"tela de algodon numero {i}", "category": "material_textil"})
    return _rows(path, rows)


def _write_taxonomy(path: Path) -> Path:
    path.write_text(
        "version: v1\ncategories:\n"
        "- id: animales_vivos\n  source_code: 1\n  name: A\n  description: A\n"
        "- id: material_textil\n  source_code: 5\n  name: B\n  description: B\n",
        encoding="utf-8",
    )
    return path


def test_load_examples_reads_and_prepares_the_corpus(tmp_path):
    path = _rows(
        tmp_path / "c.jsonl",
        [
            {"description": "toros de lidia fina", "category": "animales_vivos"},
            {"description": "cabras cortas", "category": "animales_vivos"},
            {"description": "tela de algodon fina", "category": "material_textil"},
        ],
    )

    examples = load_examples(path, taxonomy=_taxonomy())

    assert [e.description for e in examples] == [
        "toros de lidia fina",
        "tela de algodon fina",
    ]


def test_a_corpus_with_fewer_than_two_categories_is_refused(tmp_path):
    path = _rows(
        tmp_path / "one.jsonl",
        [
            {"description": "toros de lidia fina", "category": "animales_vivos"},
        ],
    )

    with pytest.raises(TrainingError, match="one category"):
        load_examples(path, taxonomy=_taxonomy())


def test_split_examples_draws_calibration_and_holdout_and_keeps_a_remainder(tmp_path):
    examples = load_examples(_big_corpus(tmp_path / "c.jsonl"), taxonomy=_taxonomy())

    parts = split_examples(
        examples,
        normalization=get_normalization("conservative"),
        calibration_fraction=0.1,
        holdout_fraction=0.1,
        seed=0,
    )

    assert parts["calibration"]
    assert parts["holdout"]
    assert parts["remainder"]
    assert len(parts["calibration"]) + len(parts["holdout"]) + len(parts["remainder"]) == len(
        examples
    )


def test_a_nonzero_fraction_that_draws_no_rows_is_refused():
    examples = [
        LabeledExample(description="toros de lidia fina", category="animales_vivos"),
        LabeledExample(description="tela de algodon fina", category="material_textil"),
    ]

    with pytest.raises(TrainingError, match="drew no rows"):
        split_examples(
            examples,
            normalization=get_normalization("conservative"),
            calibration_fraction=0.5,
            holdout_fraction=0.0,
            seed=0,
        )


def test_both_fractions_at_zero_are_refused():
    examples = [
        LabeledExample(description="toros de lidia fina", category="animales_vivos"),
        LabeledExample(description="tela de algodon fina", category="material_textil"),
    ]

    with pytest.raises(TrainingError, match="could not be built"):
        split_examples(
            examples,
            normalization=get_normalization("conservative"),
            calibration_fraction=0.0,
            holdout_fraction=0.0,
            seed=0,
        )


_WORDS = [
    "toros",
    "de",
    "lidia",
    "cabras",
    "lecheras",
    "tela",
    "algodon",
    "hilo",
    "seda",
    "numero",
    "arroz",
    "blanco",
    "saco",
    "100",
    "libras",
    "servicio",
    "asesoria",
    "juridica",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
]


def _tiny_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {
        token: i
        for i, token in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", *sorted(set(_WORDS))])
    }
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )


def _tiny(label_list):
    from transformers import DistilBertConfig, DistilBertForSequenceClassification

    config = DistilBertConfig(
        vocab_size=len(_tiny_tokenizer().get_vocab()),
        dim=32,
        n_layers=2,
        n_heads=2,
        hidden_dim=64,
        max_position_embeddings=64,
        num_labels=len(label_list),
    )
    return DistilBertForSequenceClassification(config)


def _offline(monkeypatch):
    monkeypatch.setattr(
        "training.tier3.train._blank_model", lambda base_model_id, label_list: _tiny(label_list)
    )
    monkeypatch.setattr(
        "training.tier3.train._load_tokenizer", lambda base_model_id: _tiny_tokenizer()
    )


def test_the_export_writes_a_graph_a_tokenizer_and_a_record(tmp_path, monkeypatch):
    examples = load_examples(_corpus(tmp_path / "c.jsonl"), taxonomy=_taxonomy())
    normalization = get_normalization("conservative")
    texts = [normalization.apply(e.description) for e in examples]
    labels = [e.category for e in examples]
    label_list = sorted(set(labels))

    _offline(monkeypatch)
    model, tokenizer, record = fine_tune(
        texts,
        labels,
        label_list,
        base_model_id="distilbert-base-multilingual-cased",
        epochs=1,
        batch_size=2,
        learning_rate=5e-5,
        max_seq_length=32,
        seed=0,
        device="cpu",
    )

    out = tmp_path / "export"
    divergence = export_onnx(model, tokenizer, out, max_seq_length=32, opset=OPSET)

    assert (out / "model.onnx").exists()
    assert (out / "tokenizer.json").exists()
    assert divergence < 1e-3
    assert record["epochs"] == 1


def test_the_export_record_carries_the_label_order_and_the_divergence(tmp_path, monkeypatch):
    from training.tier3.train import main

    _offline(monkeypatch)
    corpus = _corpus(tmp_path / "c.jsonl")
    taxonomy_file = _write_taxonomy(tmp_path / "taxonomy.yaml")
    out = tmp_path / "export"

    main(
        [
            "--corpus",
            str(corpus),
            "--taxonomy",
            str(taxonomy_file),
            "--out",
            str(out),
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--max-seq-length",
            "32",
            "--device",
            "cpu",
            "--calibration-fraction",
            "0",
            "--holdout-fraction",
            "0.5",
        ]
    )

    record = json.loads((out / EXPORT_RECORD_NAME).read_text(encoding="utf-8"))
    assert record["labels"] == ["animales_vivos", "material_textil"]
    assert record["normalization"] == "conservative"
    assert "torch_onnx_divergence" in record
    assert record["opset"] == OPSET
    assert record["split"] == {
        "calibration_fraction": 0.0,
        "holdout_fraction": 0.5,
        "seed": 0,
        "by": "content",
        "min_tokens": 3,
        "counts": {"remainder": 2, "calibration": 0, "holdout": 2},
    }


def test_the_export_carries_calibration_and_holdout_slices_and_their_counts(tmp_path, monkeypatch):
    from training.tier3.train import main

    _offline(monkeypatch)
    corpus = _big_corpus(tmp_path / "c.jsonl")
    taxonomy_file = _write_taxonomy(tmp_path / "taxonomy.yaml")
    out = tmp_path / "export"

    main(
        [
            "--corpus",
            str(corpus),
            "--taxonomy",
            str(taxonomy_file),
            "--out",
            str(out),
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--max-seq-length",
            "16",
            "--device",
            "cpu",
            "--calibration-fraction",
            "0.1",
            "--holdout-fraction",
            "0.1",
            "--seed",
            "0",
        ]
    )

    record = json.loads((out / EXPORT_RECORD_NAME).read_text(encoding="utf-8"))
    calibration_rows = [
        json.loads(line)
        for line in (out / CALIBRATION_NAME).read_text(encoding="utf-8").splitlines()
    ]
    holdout_rows = [
        json.loads(line) for line in (out / HOLDOUT_NAME).read_text(encoding="utf-8").splitlines()
    ]

    split = record["split"]
    assert split["calibration_fraction"] == 0.1
    assert split["holdout_fraction"] == 0.1
    assert split["seed"] == 0
    assert split["counts"]["calibration"] == len(calibration_rows)
    assert split["counts"]["holdout"] == len(holdout_rows)
    assert (
        split["counts"]["remainder"] + split["counts"]["calibration"] + split["counts"]["holdout"]
        == 40
    )
    assert calibration_rows, "the split drew nothing to calibrate on; the test proves nothing"
    assert holdout_rows, "the split drew nothing to hold out; the test proves nothing"


def test_the_model_is_trained_only_on_the_rows_the_split_left(tmp_path, monkeypatch):
    from training.tier3.train import main

    _offline(monkeypatch)
    seen_texts: list[str] = []
    real_fine_tune = fine_tune

    def _spy(texts, labels, label_list, **kwargs):
        seen_texts.extend(texts)
        return real_fine_tune(texts, labels, label_list, **kwargs)

    monkeypatch.setattr("training.tier3.train.fine_tune", _spy)

    corpus = _big_corpus(tmp_path / "c.jsonl")
    taxonomy_file = _write_taxonomy(tmp_path / "taxonomy.yaml")
    out = tmp_path / "export"

    main(
        [
            "--corpus",
            str(corpus),
            "--taxonomy",
            str(taxonomy_file),
            "--out",
            str(out),
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--max-seq-length",
            "16",
            "--device",
            "cpu",
            "--calibration-fraction",
            "0.1",
            "--holdout-fraction",
            "0.1",
            "--seed",
            "0",
        ]
    )

    calibration_rows = [
        json.loads(line)
        for line in (out / CALIBRATION_NAME).read_text(encoding="utf-8").splitlines()
    ]
    holdout_rows = [
        json.loads(line) for line in (out / HOLDOUT_NAME).read_text(encoding="utf-8").splitlines()
    ]
    held_back = {row["normalized"] for row in calibration_rows} | {
        row["normalized"] for row in holdout_rows
    }

    assert held_back, "the split drew nothing to hold back; the test proves nothing"
    assert not (held_back & set(seen_texts))


def test_fractions_that_leave_no_remainder_are_refused_not_raised(tmp_path):
    from training.tier3.train import main

    corpus = _corpus(tmp_path / "c.jsonl")
    taxonomy_file = _write_taxonomy(tmp_path / "taxonomy.yaml")
    out = tmp_path / "export"

    with pytest.raises(SystemExit, match="leave a remainder"):
        main(
            [
                "--corpus",
                str(corpus),
                "--taxonomy",
                str(taxonomy_file),
                "--out",
                str(out),
                "--device",
                "cpu",
                "--calibration-fraction",
                "0.6",
                "--holdout-fraction",
                "0.5",
            ]
        )


def _grouped_corpus(path: Path, groups: int = 20) -> Path:
    rows = []
    for g in range(groups):
        for variant in ("numero", "lote"):
            rows.append(
                {
                    "description": f"toros de lidia {variant} {g}",
                    "category": "animales_vivos",
                    "group": f"a{g}",
                }
            )
            rows.append(
                {
                    "description": f"tela de algodon {variant} {g}",
                    "category": "material_textil",
                    "group": f"t{g}",
                }
            )
    return _rows(path, rows)


def test_a_split_by_group_holds_back_whole_groups(tmp_path):
    examples = load_examples(_grouped_corpus(tmp_path / "c.jsonl"), taxonomy=_taxonomy())

    parts = split_examples(
        examples,
        normalization=get_normalization("conservative"),
        calibration_fraction=0.1,
        holdout_fraction=0.1,
        seed=0,
        by="group",
    )

    held = {e.group for e in parts["calibration"] + parts["holdout"]}
    trained = {e.group for e in parts["remainder"]}
    assert held, "the split held nothing back; the test proves nothing"
    assert not held & trained


def test_a_split_by_content_lets_a_group_straddle_the_split(tmp_path):
    examples = load_examples(_grouped_corpus(tmp_path / "c.jsonl"), taxonomy=_taxonomy())

    parts = split_examples(
        examples,
        normalization=get_normalization("conservative"),
        calibration_fraction=0.1,
        holdout_fraction=0.1,
        seed=0,
    )

    held = {e.group for e in parts["calibration"] + parts["holdout"]}
    trained = {e.group for e in parts["remainder"]}
    assert held & trained


def test_an_unknown_split_unit_is_refused(tmp_path):
    examples = load_examples(_grouped_corpus(tmp_path / "c.jsonl"), taxonomy=_taxonomy())

    with pytest.raises(TrainingError, match="not 'row'"):
        split_examples(
            examples,
            normalization=get_normalization("conservative"),
            calibration_fraction=0.1,
            holdout_fraction=0.1,
            seed=0,
            by="row",
        )


def test_a_split_by_group_over_an_ungrouped_corpus_is_refused_by_name(tmp_path):
    from training.tier3.train import main

    with pytest.raises(SystemExit, match="carry no group"):
        main(
            [
                "--corpus",
                str(_big_corpus(tmp_path / "c.jsonl")),
                "--taxonomy",
                str(_write_taxonomy(tmp_path / "taxonomy.yaml")),
                "--out",
                str(tmp_path / "export"),
                "--device",
                "cpu",
                "--split-by",
                "group",
            ]
        )


def test_the_token_floor_reaches_the_corpus_and_the_record(tmp_path, monkeypatch):
    from training.tier3.train import main

    _offline(monkeypatch)
    seen_texts: list[str] = []
    real_fine_tune = fine_tune

    def _spy(texts, labels, label_list, **kwargs):
        seen_texts.extend(texts)
        return real_fine_tune(texts, labels, label_list, **kwargs)

    monkeypatch.setattr("training.tier3.train.fine_tune", _spy)
    grouped = _grouped_corpus(tmp_path / "g.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in grouped]
    rows.append({"description": "toros", "category": "animales_vivos", "group": "solo"})
    corpus = _rows(tmp_path / "c.jsonl", rows)
    out = tmp_path / "export"

    main(
        [
            "--corpus",
            str(corpus),
            "--taxonomy",
            str(_write_taxonomy(tmp_path / "taxonomy.yaml")),
            "--out",
            str(out),
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--max-seq-length",
            "16",
            "--device",
            "cpu",
            "--split-by",
            "group",
            "--min-tokens",
            "1",
        ]
    )

    record = json.loads((out / EXPORT_RECORD_NAME).read_text(encoding="utf-8"))
    held = [
        json.loads(line)["normalized"]
        for name in (CALIBRATION_NAME, HOLDOUT_NAME)
        for line in (out / name).read_text(encoding="utf-8").splitlines()
    ]
    assert "toros" in seen_texts + held
    assert record["split"]["by"] == "group"
    assert record["split"]["min_tokens"] == 1


def test_an_export_keeps_its_weights_in_the_graph_and_builds_a_servable_model(
    tmp_path, monkeypatch
):
    import onnx

    from einvoice.tier3_build import build_tier3_model
    from einvoice.tier3_models import OnnxSequenceClassifier, read_tier3_model
    from taxonomy.schema import load_taxonomy
    from training.tier3.train import MODEL_NAME, main

    _offline(monkeypatch)
    taxonomy_file = _write_taxonomy(tmp_path / "taxonomy.yaml")
    out = tmp_path / "export"
    main(
        [
            "--corpus",
            str(_big_corpus(tmp_path / "c.jsonl")),
            "--taxonomy",
            str(taxonomy_file),
            "--out",
            str(out),
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--max-seq-length",
            "16",
            "--device",
            "cpu",
            "--calibration-fraction",
            "0",
            "--holdout-fraction",
            "0.2",
        ]
    )

    assert sorted(p.name for p in out.iterdir() if p.name.startswith(MODEL_NAME)) == [MODEL_NAME]
    graph = onnx.load(str(out / MODEL_NAME))
    assert max(len(t.raw_data) for t in graph.graph.initializer) > 256
    built = build_tier3_model(
        out,
        out_dir=tmp_path / "model",
        taxonomy=load_taxonomy(taxonomy_file),
        normalization=get_normalization("conservative"),
    )
    head = OnnxSequenceClassifier(read_tier3_model(built.root))
    assert head.logits(["toros de lidia numero 3"]).shape == (1, 2)
