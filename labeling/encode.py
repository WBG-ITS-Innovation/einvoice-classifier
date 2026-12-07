from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy

from einvoice.embeddings import OnnxTextEncoder, PassageProbes, read_embedding_model
from labeling.io import _atomic_write

BATCH = 256

_PROVIDERS: dict[str, tuple[str, ...]] = {
    "cpu": ("CPUExecutionProvider",),
    "cuda": ("CUDAExecutionProvider", "CPUExecutionProvider"),
}


def build_encoder(embedding_model_path: Path | str, *, threads: int | None = None):
    model = read_embedding_model(embedding_model_path)
    model.verify_artifacts()
    encoder = OnnxTextEncoder(model, threads=threads)
    model.verify_probes(PassageProbes(encoder))
    return encoder


def _device_available(device: str) -> bool:
    import onnxruntime

    return _PROVIDERS[device][0] in onnxruntime.get_available_providers()


def encode(
    texts: Sequence[str], embedding_model_path: Path | str, *, device: str = "cpu"
) -> numpy.ndarray:
    if device not in _PROVIDERS:
        raise ValueError(f"device must be one of {sorted(_PROVIDERS)}, got {device!r}")

    cpu_encoder = build_encoder(embedding_model_path)

    if device == "cpu":
        encoder = cpu_encoder
    else:
        if not _device_available(device):
            import onnxruntime

            raise SystemExit(
                f"--device {device} is not available here (onnxruntime "
                f"providers: {', '.join(onnxruntime.get_available_providers())}). "
                f"Run on a machine where it is, or omit --device to use the CPU."
            )
        model = read_embedding_model(embedding_model_path)
        encoder = OnnxTextEncoder(model, providers=list(_PROVIDERS[device]))

    if not texts:
        return numpy.zeros((0, cpu_encoder.dimension), dtype=numpy.float32)

    chunks = [
        encoder.encode_queries(list(texts[start : start + BATCH]))
        for start in range(0, len(texts), BATCH)
    ]
    vectors = numpy.ascontiguousarray(numpy.vstack(chunks), dtype=numpy.float32)
    vectors /= numpy.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors


def write_vectors(
    path: Path | str, keys: Sequence[str], vectors: numpy.ndarray, device: str
) -> int:
    with _atomic_write(path, "wb") as handle:
        numpy.savez(
            handle,
            keys=numpy.asarray(list(keys), dtype=object),
            vectors=numpy.asarray(vectors, dtype=numpy.float32),
            device=numpy.asarray(device),
        )
    return len(keys)


def read_vectors(path: Path | str) -> tuple[list[str], numpy.ndarray, str]:
    with open(path, "rb") as handle:
        data = numpy.load(handle, allow_pickle=True)
        keys = list(data["keys"])
        vectors = data["vectors"]
        device = str(data["device"])
    return keys, vectors, device


__all__ = ["build_encoder", "encode", "read_vectors", "write_vectors"]
