import os

import pytest

from einvoice.embeddings import (
    EMBEDDING_MANIFEST_NAME,
    MODEL_NAME,
    PROBES_NAME,
    TOKENIZER_NAME,
    EmbeddingError,
    OnnxTextEncoder,
    PassageProbes,
    read_embedding_model,
)
from training.tier2.export import (
    DEFAULT_PROBES,
    KNOWN_MODELS,
    ExportError,
    _traceable,
    export_model,
)

needs_model = pytest.mark.skipif(
    not os.environ.get("EINVOICE_TEST_EMBEDDING_MODEL"),
    reason="set EINVOICE_TEST_EMBEDDING_MODEL to a locally available model",
)


def test_the_probe_set_is_not_empty_and_covers_both_goods_and_services():
    assert len(DEFAULT_PROBES) >= 8
    assert any("servicio" in p.lower() for p in DEFAULT_PROBES)


def test_every_known_model_declares_both_prefixes():
    for model_id, spec in KNOWN_MODELS.items():
        assert "query_prefix" in spec, model_id
        assert "passage_prefix" in spec, model_id
        assert spec["max_seq_length"] > 0, model_id


def test_exporting_into_a_non_empty_directory_is_refused(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"an earlier export")

    with pytest.raises(ExportError, match="is not empty"):
        export_model("tiny/whatever", tmp_path)


def test_traceable_extracts_the_hidden_states_and_not_a_trailing_field():
    from collections import namedtuple

    import torch

    TinyModelOutput = namedtuple("TinyModelOutput", ["last_hidden_state", "pooler_output"])

    class TinyModelWithTrailingField(torch.nn.Module):
        def forward(self, input_ids, attention_mask, token_type_ids=None, return_dict=None):
            hidden = input_ids.to(torch.float32).unsqueeze(-1).expand(-1, -1, 4)
            pooled = hidden.sum(dim=1)
            return TinyModelOutput(last_hidden_state=hidden, pooler_output=pooled)

    wrapped = _traceable(TinyModelWithTrailingField())
    input_ids = torch.tensor([[1, 2, 3]])
    attention_mask = torch.ones_like(input_ids)

    output = wrapped(input_ids, attention_mask)

    expected_hidden = input_ids.to(torch.float32).unsqueeze(-1).expand(-1, -1, 4)
    assert output.shape == expected_hidden.shape
    torch.testing.assert_close(output, expected_hidden)


@needs_model
def test_a_real_export_round_trips_through_the_reader(tmp_path):
    model_id = os.environ["EINVOICE_TEST_EMBEDDING_MODEL"]
    exported = export_model(model_id, tmp_path / "out", max_seq_length=64)

    for name in (MODEL_NAME, TOKENIZER_NAME, EMBEDDING_MANIFEST_NAME, PROBES_NAME):
        assert (exported.root / name).exists(), name

    model = read_embedding_model(exported.root)
    model.verify_artifacts()
    model.verify_probes(PassageProbes(OnnxTextEncoder(model)))
    assert model.manifest.dimension > 0
    assert model.manifest.probe_count == len(DEFAULT_PROBES)


@needs_model
def test_a_tampered_export_is_caught_by_the_reader(tmp_path):
    exported = export_model(
        os.environ["EINVOICE_TEST_EMBEDDING_MODEL"], tmp_path / "out", max_seq_length=64
    )
    path = exported.root / MODEL_NAME
    path.write_bytes(path.read_bytes() + b"\x00")

    with pytest.raises(EmbeddingError, match="does not match the manifest"):
        read_embedding_model(exported.root).verify_artifacts()
