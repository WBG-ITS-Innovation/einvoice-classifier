import json
from pathlib import Path

import numpy
import pytest

from einvoice.embeddings import (
    EMBEDDING_MANIFEST_NAME,
    EMBEDDING_SCHEMA,
    EmbeddingError,
    read_embedding_model,
)


def _manifest_payload(**overrides) -> dict:
    payload = {
        "schema": EMBEDDING_SCHEMA,
        "model_id": "tiny/probe-encoder",
        "dimension": 8,
        "max_seq_length": 16,
        "pooling": "mean",
        "normalize": True,
        "query_prefix": "",
        "passage_prefix": "",
        "pad_id": 0,
        "pad_token": "[PAD]",
        "opset": 17,
        "artifacts": {},
        "libraries": {"onnxruntime": "1.29.0"},
        "probe_count": 0,
        "probe_tolerance": 1e-4,
    }
    payload.update(overrides)
    return payload


def _write(root: Path, payload: dict) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / EMBEDDING_MANIFEST_NAME).write_text(json.dumps(payload), encoding="utf-8")
    return root


def test_a_directory_with_no_manifest_is_not_an_embedding_model(tmp_path):
    with pytest.raises(EmbeddingError, match="is not an embedding model"):
        read_embedding_model(tmp_path)


def test_a_manifest_from_a_later_schema_is_refused(tmp_path):
    _write(tmp_path, _manifest_payload(schema="einvoice.embedding-model/99"))
    with pytest.raises(EmbeddingError, match="unknown embedding-model schema"):
        read_embedding_model(tmp_path)


def test_a_manifest_missing_a_field_names_the_field(tmp_path):
    payload = _manifest_payload()
    del payload["dimension"]
    _write(tmp_path, payload)
    with pytest.raises(EmbeddingError, match="'dimension'"):
        read_embedding_model(tmp_path)


def test_a_non_positive_dimension_is_refused(tmp_path):
    _write(tmp_path, _manifest_payload(dimension=0))
    with pytest.raises(EmbeddingError, match="dimension"):
        read_embedding_model(tmp_path)


def test_an_unknown_pooling_rule_is_refused(tmp_path):
    _write(tmp_path, _manifest_payload(pooling="cls"))
    with pytest.raises(EmbeddingError, match="pooling"):
        read_embedding_model(tmp_path)


def test_a_model_that_does_not_normalize_is_refused(tmp_path):
    _write(tmp_path, _manifest_payload(normalize=False))
    with pytest.raises(EmbeddingError, match="normalize"):
        read_embedding_model(tmp_path)


def test_a_truthy_normalize_that_is_not_true_is_refused(tmp_path):
    _write(tmp_path, _manifest_payload(normalize="yes"))
    with pytest.raises(EmbeddingError, match="normalize"):
        read_embedding_model(tmp_path)


def test_a_declared_artifact_that_is_absent_is_refused(tmp_path):
    _write(tmp_path, _manifest_payload(artifacts={"model.onnx": "0" * 64}))
    model = read_embedding_model(tmp_path)
    with pytest.raises(EmbeddingError, match=r"model.onnx is missing"):
        model.verify_artifacts()


def test_a_declared_artifact_that_changed_is_refused(tmp_path):
    (tmp_path / "model.onnx").parent.mkdir(parents=True, exist_ok=True)
    _write(tmp_path, _manifest_payload(artifacts={"model.onnx": "0" * 64}))
    (tmp_path / "model.onnx").write_bytes(b"not the bytes the manifest hashed")
    model = read_embedding_model(tmp_path)
    with pytest.raises(EmbeddingError, match="does not match the manifest"):
        model.verify_artifacts()


def test_the_digest_changes_when_an_artifact_hash_changes(tmp_path):
    a = _write(tmp_path / "a", _manifest_payload(artifacts={"model.onnx": "a" * 64}))
    b = _write(tmp_path / "b", _manifest_payload(artifacts={"model.onnx": "b" * 64}))
    assert read_embedding_model(a).digest() != read_embedding_model(b).digest()


def test_the_digest_is_stable_across_reads(tmp_path):
    root = _write(tmp_path, _manifest_payload(artifacts={"model.onnx": "a" * 64}))
    assert read_embedding_model(root).digest() == read_embedding_model(root).digest()


def test_the_digest_changes_when_max_seq_length_changes(tmp_path):
    a = _write(tmp_path / "a", _manifest_payload(max_seq_length=16))
    b = _write(tmp_path / "b", _manifest_payload(max_seq_length=32))
    assert read_embedding_model(a).digest() != read_embedding_model(b).digest()


from einvoice.embeddings import (
    MODEL_NAME,
    PROBES_NAME,
    TOKENIZER_NAME,
    OnnxTextEncoder,
    PassageProbes,
    sha256_file,
)

VOCAB = {"<pad>": 0, "[UNK]": 1, "arroz": 2, "papel": 3, "blanco": 4, "saco": 5}
DIMENSION = 8


def _write_tokenizer(root: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer = Tokenizer(models.WordLevel(VOCAB, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(root / TOKENIZER_NAME))


def _write_onnx_model(root: Path) -> None:
    import torch

    class TinyEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            table = torch.arange(len(VOCAB) * DIMENSION, dtype=torch.float32)
            table = table.reshape(len(VOCAB), DIMENSION) / 100.0
            self.table = torch.nn.Embedding.from_pretrained(table, freeze=True)

        def forward(self, input_ids, attention_mask):
            return self.table(input_ids) * attention_mask.unsqueeze(-1)

    ids = torch.tensor([[2, 3], [3, 2]], dtype=torch.int64)
    mask = torch.ones_like(ids)
    axes = {0: torch.export.Dim.DYNAMIC, 1: torch.export.Dim.DYNAMIC}
    torch.onnx.export(
        TinyEncoder().eval(),
        (ids, mask),
        str(root / MODEL_NAME),
        input_names=["input_ids", "attention_mask"],
        output_names=["last_hidden_state"],
        dynamic_shapes=(axes, dict(axes)),
        opset_version=17,
        dynamo=True,
        external_data=False,
        verbose=False,
    )


@pytest.fixture
def tiny_model(tmp_path):
    root = tmp_path / "tiny"
    root.mkdir()
    _write_tokenizer(root)
    _write_onnx_model(root)
    payload = _manifest_payload(
        dimension=DIMENSION,
        pad_token="<pad>",
        query_prefix="papel ",
        passage_prefix="blanco ",
        artifacts={
            MODEL_NAME: sha256_file(root / MODEL_NAME),
            TOKENIZER_NAME: sha256_file(root / TOKENIZER_NAME),
        },
    )
    (root / EMBEDDING_MANIFEST_NAME).write_text(json.dumps(payload), encoding="utf-8")
    return read_embedding_model(root)


def test_the_encoder_returns_one_unit_vector_per_text(tiny_model):
    encoder = OnnxTextEncoder(tiny_model)
    vectors = encoder.encode(["arroz blanco", "papel"])

    assert vectors.shape == (2, DIMENSION)
    assert vectors.dtype == numpy.float32
    numpy.testing.assert_allclose(numpy.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_the_encoder_is_deterministic(tiny_model):
    encoder = OnnxTextEncoder(tiny_model)
    numpy.testing.assert_allclose(encoder.encode(["arroz"]), encoder.encode(["arroz"]))


def test_the_default_provider_is_cpu_only(tiny_model, monkeypatch):
    import onnxruntime

    captured = {}
    original_init = onnxruntime.InferenceSession.__init__

    def spy(self, *args, **kwargs):
        captured["providers"] = kwargs.get("providers")
        return original_init(self, *args, **kwargs)

    monkeypatch.setattr(onnxruntime.InferenceSession, "__init__", spy)
    OnnxTextEncoder(tiny_model)
    assert captured["providers"] == ["CPUExecutionProvider"]


def test_an_explicit_provider_list_is_passed_through(tiny_model, monkeypatch):
    import onnxruntime

    captured = {}
    original_init = onnxruntime.InferenceSession.__init__

    def spy(self, *args, **kwargs):
        captured["providers"] = kwargs.get("providers")
        return original_init(self, *args, **kwargs)

    monkeypatch.setattr(onnxruntime.InferenceSession, "__init__", spy)
    OnnxTextEncoder(tiny_model, providers=["CoreMLExecutionProvider", "CPUExecutionProvider"])
    assert captured["providers"] == ["CoreMLExecutionProvider", "CPUExecutionProvider"]


def test_padding_does_not_change_a_short_texts_vector(tiny_model):
    encoder = OnnxTextEncoder(tiny_model)
    alone = encoder.encode(["arroz"])[0]
    batched = encoder.encode(["arroz", "arroz blanco papel saco"])[0]

    numpy.testing.assert_allclose(alone, batched, atol=1e-5)


def test_an_empty_text_encodes_without_raising(tiny_model):
    vectors = OnnxTextEncoder(tiny_model).encode([""])

    assert vectors.shape == (1, DIMENSION)
    assert numpy.isfinite(vectors).all()


def test_a_prefix_changes_the_vector(tiny_model):
    encoder = OnnxTextEncoder(tiny_model)
    plain = encoder.encode(["arroz"])
    prefixed = encoder.encode(["arroz"], prefix="papel ")

    assert not numpy.allclose(plain, prefixed)


def test_encode_passages_applies_the_passage_prefix_and_not_the_query_prefix(tiny_model):
    encoder = OnnxTextEncoder(tiny_model)
    passages = encoder.encode_passages(["arroz"])

    numpy.testing.assert_allclose(
        passages, encoder.encode(["arroz"], prefix=tiny_model.manifest.passage_prefix)
    )
    assert not numpy.allclose(
        passages, encoder.encode(["arroz"], prefix=tiny_model.manifest.query_prefix)
    )


def test_encode_queries_applies_the_query_prefix_and_not_the_passage_prefix(tiny_model):
    encoder = OnnxTextEncoder(tiny_model)
    queries = encoder.encode_queries(["arroz"])

    numpy.testing.assert_allclose(
        queries, encoder.encode(["arroz"], prefix=tiny_model.manifest.query_prefix)
    )
    assert not numpy.allclose(
        queries, encoder.encode(["arroz"], prefix=tiny_model.manifest.passage_prefix)
    )


def test_passage_probes_encodes_the_same_as_encode_passages(tiny_model):
    encoder = OnnxTextEncoder(tiny_model)
    texts = ["arroz", "papel blanco"]

    numpy.testing.assert_allclose(
        PassageProbes(encoder).encode(texts), encoder.encode_passages(texts)
    )


def test_the_encoder_configures_padding_with_the_manifests_pad_token(tiny_model):
    encoder = OnnxTextEncoder(tiny_model)

    assert encoder._tokenizer.padding["pad_token"] == tiny_model.manifest.pad_token


def test_probes_verify_against_the_encoder_that_wrote_them(tiny_model):
    encoder = OnnxTextEncoder(tiny_model)
    texts = ["arroz blanco", "papel"]
    vectors = encoder.encode(texts)
    rows = [
        json.dumps({"text": t, "vector": [float(x) for x in v]}) for t, v in zip(texts, vectors)
    ]
    (tiny_model.root / PROBES_NAME).write_text("\n".join(rows) + "\n", encoding="utf-8")
    payload = json.loads((tiny_model.root / EMBEDDING_MANIFEST_NAME).read_text(encoding="utf-8"))
    payload["probe_count"] = len(rows)
    (tiny_model.root / EMBEDDING_MANIFEST_NAME).write_text(json.dumps(payload), encoding="utf-8")

    read_embedding_model(tiny_model.root).verify_probes(encoder)


def test_a_probe_the_encoder_no_longer_reproduces_is_refused(tiny_model):
    encoder = OnnxTextEncoder(tiny_model)
    wrong = numpy.zeros(DIMENSION, dtype=numpy.float32)
    wrong[0] = 1.0
    (tiny_model.root / PROBES_NAME).write_text(
        json.dumps({"text": "arroz blanco", "vector": [float(x) for x in wrong]}) + "\n",
        encoding="utf-8",
    )
    payload = json.loads((tiny_model.root / EMBEDDING_MANIFEST_NAME).read_text(encoding="utf-8"))
    payload["probe_count"] = 1
    (tiny_model.root / EMBEDDING_MANIFEST_NAME).write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(EmbeddingError, match="encodes to a vector at cosine"):
        read_embedding_model(tiny_model.root).verify_probes(encoder)
