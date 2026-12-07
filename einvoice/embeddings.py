from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy

EMBEDDING_SCHEMA = "einvoice.embedding-model/1"

EMBEDDING_MANIFEST_NAME = "manifest.json"
MODEL_NAME = "model.onnx"
TOKENIZER_NAME = "tokenizer.json"
PROBES_NAME = "probes.jsonl"

POOLING_RULES = ("mean",)

_FIELDS = (
    "schema",
    "model_id",
    "dimension",
    "max_seq_length",
    "pooling",
    "normalize",
    "query_prefix",
    "passage_prefix",
    "pad_id",
    "pad_token",
    "opset",
    "artifacts",
    "libraries",
    "probe_count",
    "probe_tolerance",
)


class EmbeddingError(Exception): ...


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class EmbeddingManifest:
    schema: str
    model_id: str
    dimension: int
    max_seq_length: int
    pooling: str
    normalize: bool
    query_prefix: str
    passage_prefix: str
    pad_id: int
    pad_token: str
    opset: int
    artifacts: dict[str, str]
    libraries: dict[str, str]
    probe_count: int
    probe_tolerance: float

    @classmethod
    def from_dict(cls, payload: dict) -> EmbeddingManifest:
        missing = [name for name in _FIELDS if name not in payload]
        if missing:
            raise EmbeddingError(f"manifest is missing {missing[0]!r}")

        if payload["schema"] != EMBEDDING_SCHEMA:
            raise EmbeddingError(
                f"unknown embedding-model schema {payload['schema']!r}; "
                f"this reader speaks {EMBEDDING_SCHEMA!r}"
            )

        try:
            dimension = int(payload["dimension"])
            max_seq_length = int(payload["max_seq_length"])
            pad_id = int(payload["pad_id"])
            opset = int(payload["opset"])
            probe_count = int(payload["probe_count"])
            probe_tolerance = float(payload["probe_tolerance"])
        except (TypeError, ValueError) as exc:
            raise EmbeddingError(f"manifest holds a non-numeric field: {exc}") from None

        if dimension <= 0:
            raise EmbeddingError(f"manifest dimension must be positive, got {dimension}")
        if max_seq_length <= 0:
            raise EmbeddingError(f"manifest max_seq_length must be positive, got {max_seq_length}")
        if payload["pooling"] not in POOLING_RULES:
            raise EmbeddingError(
                f"manifest names pooling {payload['pooling']!r}; this runtime "
                f"implements {list(POOLING_RULES)}"
            )
        if payload["normalize"] is not True:
            raise EmbeddingError(
                f"manifest declares normalize {payload['normalize']!r}; probe "
                "verification and tier-2 scoring both take a dot product as the "
                "cosine, which holds only over unit vectors"
            )

        try:
            artifacts = dict(payload["artifacts"])
            libraries = dict(payload["libraries"])
        except (TypeError, ValueError):
            raise EmbeddingError("manifest artifacts and libraries must be mappings") from None

        return cls(
            schema=payload["schema"],
            model_id=str(payload["model_id"]),
            dimension=dimension,
            max_seq_length=max_seq_length,
            pooling=payload["pooling"],
            normalize=bool(payload["normalize"]),
            query_prefix=str(payload["query_prefix"]),
            passage_prefix=str(payload["passage_prefix"]),
            pad_id=pad_id,
            pad_token=str(payload["pad_token"]),
            opset=opset,
            artifacts=artifacts,
            libraries=libraries,
            probe_count=probe_count,
            probe_tolerance=probe_tolerance,
        )

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "model_id": self.model_id,
            "dimension": self.dimension,
            "max_seq_length": self.max_seq_length,
            "pooling": self.pooling,
            "normalize": self.normalize,
            "query_prefix": self.query_prefix,
            "passage_prefix": self.passage_prefix,
            "pad_id": self.pad_id,
            "pad_token": self.pad_token,
            "opset": self.opset,
            "artifacts": dict(self.artifacts),
            "libraries": dict(self.libraries),
            "probe_count": self.probe_count,
            "probe_tolerance": self.probe_tolerance,
        }


@dataclass(frozen=True)
class EmbeddingModel:
    root: Path
    manifest: EmbeddingManifest

    def verify_artifacts(self) -> None:
        for name, expected in self.manifest.artifacts.items():
            path = self.root / name
            if not path.exists():
                raise EmbeddingError(f"{name} is missing from {self.root}")
            actual = sha256_file(path)
            if actual != expected:
                raise EmbeddingError(
                    f"{name} does not match the manifest: expected {expected}, got {actual}"
                )

    def digest(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.manifest.model_id.encode("utf-8"))
        digest.update(self.manifest.pooling.encode("utf-8"))
        digest.update(str(self.manifest.dimension).encode("utf-8"))
        digest.update(self.manifest.query_prefix.encode("utf-8"))
        digest.update(self.manifest.passage_prefix.encode("utf-8"))
        digest.update(b"\x1e")
        digest.update(str(self.manifest.max_seq_length).encode("utf-8"))
        digest.update(b"\x1e")
        digest.update(str(self.manifest.opset).encode("utf-8"))
        digest.update(b"\x1e")
        digest.update(str(self.manifest.normalize).encode("utf-8"))
        digest.update(b"\x1e")
        digest.update(str(self.manifest.pad_id).encode("utf-8"))
        digest.update(b"\x1e")
        digest.update(self.manifest.pad_token.encode("utf-8"))
        for name in sorted(self.manifest.artifacts):
            digest.update(b"\x1e")
            digest.update(name.encode("utf-8"))
            digest.update(self.manifest.artifacts[name].encode("utf-8"))
        return digest.hexdigest()

    def probe_rows(self) -> list[dict]:
        path = self.root / PROBES_NAME
        if not path.exists():
            raise EmbeddingError(f"{PROBES_NAME} is missing from {self.root}")
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(rows) != self.manifest.probe_count:
            raise EmbeddingError(
                f"{PROBES_NAME} holds {len(rows)} rows, the manifest declares "
                f"{self.manifest.probe_count}"
            )
        return rows

    def verify_probes(self, encoder) -> None:
        rows = self.probe_rows()
        if not rows:
            return
        expected = numpy.asarray([row["vector"] for row in rows], dtype=numpy.float32)
        actual = encoder.encode([row["text"] for row in rows])
        if actual.shape != expected.shape:
            raise EmbeddingError(
                f"probe: encoder returned {actual.shape}, the fixture holds {expected.shape}"
            )
        similarity = (actual * expected).sum(axis=1)
        worst = float(similarity.min())
        if worst < 1.0 - self.manifest.probe_tolerance:
            index = int(similarity.argmin())
            raise EmbeddingError(
                f"probe: {rows[index]['text']!r} encodes to a vector at cosine "
                f"{worst} from the recorded one, tolerance {self.manifest.probe_tolerance}"
            )


def read_embedding_model(root: Path | str) -> EmbeddingModel:
    root = Path(root)
    manifest_path = root / EMBEDDING_MANIFEST_NAME
    if not manifest_path.exists():
        raise EmbeddingError(f"{manifest_path} does not exist: {root} is not an embedding model")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EmbeddingError(f"{manifest_path} is not valid JSON: {exc}") from None
    return EmbeddingModel(root=root, manifest=EmbeddingManifest.from_dict(payload))


class OnnxTextEncoder:
    def __init__(
        self,
        model: EmbeddingModel,
        *,
        threads: int | None = None,
        providers: Sequence[str] | None = None,
    ):
        import onnxruntime
        from tokenizers import Tokenizer

        self._manifest = model.manifest
        self._tokenizer = Tokenizer.from_file(str(model.root / TOKENIZER_NAME))
        self._tokenizer.enable_truncation(max_length=self._manifest.max_seq_length)
        self._tokenizer.enable_padding(
            pad_id=self._manifest.pad_id, pad_token=self._manifest.pad_token, length=None
        )

        options = onnxruntime.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            str(model.root / MODEL_NAME),
            sess_options=options,
            providers=list(providers) if providers is not None else ["CPUExecutionProvider"],
        )
        self._input_names = {i.name for i in self._session.get_inputs()}

    @property
    def model_id(self) -> str:
        return self._manifest.model_id

    @property
    def dimension(self) -> int:
        return self._manifest.dimension

    def encode(self, texts: Sequence[str], *, prefix: str = "") -> numpy.ndarray:
        if not texts:
            return numpy.zeros((0, self._manifest.dimension), dtype=numpy.float32)

        encodings = self._tokenizer.encode_batch([prefix + text for text in texts])
        input_ids = numpy.asarray([e.ids for e in encodings], dtype=numpy.int64)
        attention_mask = numpy.asarray([e.attention_mask for e in encodings], dtype=numpy.int64)

        feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = numpy.zeros_like(input_ids)

        hidden = self._session.run(None, feeds)[0]
        return self._pool(hidden, attention_mask)

    def encode_queries(self, texts: Sequence[str]) -> numpy.ndarray:
        return self.encode(texts, prefix=self._manifest.query_prefix)

    def encode_passages(self, texts: Sequence[str]) -> numpy.ndarray:
        return self.encode(texts, prefix=self._manifest.passage_prefix)

    def _pool(self, hidden: numpy.ndarray, attention_mask: numpy.ndarray) -> numpy.ndarray:
        mask = attention_mask[:, :, None].astype(numpy.float32)
        summed = (hidden.astype(numpy.float32) * mask).sum(axis=1)
        counts = numpy.clip(mask.sum(axis=1), 1e-9, None)
        vectors = summed / counts
        if self._manifest.normalize:
            norms = numpy.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / numpy.clip(norms, 1e-12, None)
        return numpy.ascontiguousarray(vectors, dtype=numpy.float32)


class PassageProbes:
    def __init__(self, encoder: OnnxTextEncoder) -> None:
        self._encoder = encoder

    def encode(self, texts):
        return self._encoder.encode_passages(texts)


__all__ = [
    "EMBEDDING_MANIFEST_NAME",
    "EMBEDDING_SCHEMA",
    "MODEL_NAME",
    "PROBES_NAME",
    "TOKENIZER_NAME",
    "EmbeddingError",
    "EmbeddingManifest",
    "EmbeddingModel",
    "OnnxTextEncoder",
    "PassageProbes",
    "read_embedding_model",
    "sha256_file",
]
