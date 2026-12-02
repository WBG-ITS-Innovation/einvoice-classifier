from __future__ import annotations

import argparse
import json
import platform
from collections.abc import Sequence
from pathlib import Path

from einvoice.embeddings import (
    EMBEDDING_MANIFEST_NAME,
    EMBEDDING_SCHEMA,
    MODEL_NAME,
    PROBES_NAME,
    TOKENIZER_NAME,
    EmbeddingManifest,
    EmbeddingModel,
    OnnxTextEncoder,
    PassageProbes,
    read_embedding_model,
    sha256_file,
)

DEFAULT_PROBES = (
    "arroz blanco saco de 100 libras",
    "servicio de asesoria juridica mensual",
    "papel bond carta resma 500 hojas",
    "reparacion de aire acondicionado split",
    "café molido premium 1 kg",
    "alquiler de equipo pesado por dia",
    "tornillo hexagonal 3/8 pulgadas acero",
    "consultoria en tecnologia de la informacion",
    "pollo fresco entero refrigerado",
    "",
)

KNOWN_MODELS = {
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": {
        "query_prefix": "",
        "passage_prefix": "",
        "max_seq_length": 128,
    },
    "intfloat/multilingual-e5-base": {
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
        "max_seq_length": 128,
    },
}


class ExportError(Exception): ...


def _dynamic_shapes(inputs: int) -> tuple:
    import torch

    axes = {0: torch.export.Dim.DYNAMIC, 1: torch.export.Dim.DYNAMIC}
    return tuple(dict(axes) for _ in range(inputs))


def _traceable(model):
    import torch

    class _Wrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask, token_type_ids=None):
            kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
            if token_type_ids is not None:
                kwargs["token_type_ids"] = token_type_ids
            return self.inner(**kwargs, return_dict=False)[0]

    return _Wrapper(model).eval()


def _libraries() -> dict[str, str]:
    import onnx
    import onnxruntime
    import tokenizers
    import torch
    import transformers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": onnxruntime.__version__,
        "tokenizers": tokenizers.__version__,
    }


def export_model(
    model_id: str,
    out_dir: Path | str,
    *,
    max_seq_length: int | None = None,
    query_prefix: str | None = None,
    passage_prefix: str | None = None,
    opset: int = 17,
    probes: Sequence[str] = DEFAULT_PROBES,
    probe_tolerance: float = 1e-4,
) -> EmbeddingModel:
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ExportError(
            f"{out_dir} is not empty; export into a new directory so a partial "
            f"export cannot be mistaken for a complete one"
        )

    spec = KNOWN_MODELS.get(model_id, {})
    max_seq_length = max_seq_length or spec.get("max_seq_length", 128)
    query_prefix = spec.get("query_prefix", "") if query_prefix is None else query_prefix
    passage_prefix = spec.get("passage_prefix", "") if passage_prefix is None else passage_prefix

    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModel, AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.backend_tokenizer.save(str(out_dir / TOKENIZER_NAME))
    pad_token = tokenizer.pad_token or "<pad>"

    model = AutoModel.from_pretrained(model_id).eval()
    dimension = int(model.config.hidden_size)

    sample = tokenizer(
        ["arroz blanco", "servicio de asesoria juridica"], padding=True, return_tensors="pt"
    )
    args = (sample["input_ids"], sample["attention_mask"])
    input_names = ["input_ids", "attention_mask"]
    if "token_type_ids" in sample:
        args = (*args, sample["token_type_ids"])
        input_names.append("token_type_ids")

    with torch.no_grad():
        torch.onnx.export(
            _traceable(model),
            args,
            str(out_dir / MODEL_NAME),
            input_names=input_names,
            output_names=["last_hidden_state"],
            dynamic_shapes=_dynamic_shapes(len(args)),
            opset_version=opset,
            dynamo=True,
            external_data=False,
            verbose=False,
        )

    manifest = EmbeddingManifest(
        schema=EMBEDDING_SCHEMA,
        model_id=model_id,
        dimension=dimension,
        max_seq_length=int(max_seq_length),
        pooling="mean",
        normalize=True,
        query_prefix=query_prefix,
        passage_prefix=passage_prefix,
        pad_id=int(tokenizer.pad_token_id or 0),
        pad_token=pad_token,
        opset=opset,
        artifacts={
            MODEL_NAME: sha256_file(out_dir / MODEL_NAME),
            TOKENIZER_NAME: sha256_file(out_dir / TOKENIZER_NAME),
        },
        libraries=_libraries(),
        probe_count=len(probes),
        probe_tolerance=probe_tolerance,
    )
    (out_dir / EMBEDDING_MANIFEST_NAME).write_text(
        json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    reference = SentenceTransformer(model_id)
    reference.max_seq_length = int(max_seq_length)
    vectors = reference.encode(
        [passage_prefix + text for text in probes],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    (out_dir / PROBES_NAME).write_text(
        "".join(
            json.dumps({"text": text, "vector": [float(x) for x in vector]}, ensure_ascii=False)
            + "\n"
            for text, vector in zip(probes, vectors)
        ),
        encoding="utf-8",
    )

    exported = read_embedding_model(out_dir)
    exported.verify_artifacts()
    exported.verify_probes(PassageProbes(OnnxTextEncoder(exported)))
    return exported


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m training.tier2.export",
        description="Export a sentence-embedding model to the artifact directory the runtime reads",
    )
    parser.add_argument(
        "--model-id", required=True, help=f"one of {sorted(KNOWN_MODELS)}, or any transformers id"
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args(argv)

    exported = export_model(
        args.model_id, args.out, max_seq_length=args.max_seq_length, opset=args.opset
    )
    print(f"exported {exported.manifest.model_id} to {exported.root}")
    print(f"  dimension {exported.manifest.dimension}, digest {exported.digest()[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
