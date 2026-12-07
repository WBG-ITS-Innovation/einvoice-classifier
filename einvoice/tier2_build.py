from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy

from einvoice.calibration import fit_isotonic
from einvoice.corpus import LabeledExample
from einvoice.embeddings import sha256_file
from einvoice.indexes import (
    DEFAULT_TOP_N,
    EMBEDDINGS_NAME,
    EXAMPLES_NAME,
    HOLDOUT_NAME,
    INDEX_MANIFEST_NAME,
    INDEX_PARITY_NAME,
    INDEX_SCHEMA,
    SCORE_RULE,
    Index,
    IndexManifest,
    read_index,
)
from einvoice.normalize import NormalizationConfig
from einvoice.normalize import behaviour_fingerprint as normalization_fingerprint
from einvoice.splits import SplitError, dedupe_by_content, split_by_content, stride_sample
from einvoice.tier2 import ENCODE_BATCH, Tier2IndexClassifier

DEFAULT_PARITY_COUNT = 200

MIN_INDEXED_EXAMPLES = 2

DEFAULT_CONFIDENCE_TOLERANCE = 1e-4


class BuildError(SplitError): ...


def _libraries() -> dict[str, str]:
    import onnxruntime
    import tokenizers

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "onnxruntime": onnxruntime.__version__,
        "tokenizers": tokenizers.__version__,
    }


def _encode_all(encoder, texts: Sequence[str]) -> numpy.ndarray:
    chunks = [
        encoder.encode_passages(list(texts[start : start + ENCODE_BATCH]))
        for start in range(0, len(texts), ENCODE_BATCH)
    ]
    return numpy.ascontiguousarray(numpy.vstack(chunks), dtype=numpy.float32)


def _version(
    *,
    name: str,
    embedding_digest: str,
    normalization_fingerprint_value: str,
    taxonomy_version: str,
    top_n: int,
    min_similarity: float,
    vectors: numpy.ndarray,
    labels: Sequence[str],
    calibration_fraction: float,
    holdout_fraction: float,
    seed: int,
    calibration: dict | None,
    build_date: date,
) -> str:
    digest = hashlib.sha256()
    digest.update(INDEX_SCHEMA.encode("utf-8"))
    digest.update(embedding_digest.encode("utf-8"))
    digest.update(normalization_fingerprint_value.encode("utf-8"))
    digest.update(taxonomy_version.encode("utf-8"))
    digest.update(
        json.dumps(
            {
                "top_n": top_n,
                "min_similarity": min_similarity,
                "score_rule": SCORE_RULE,
                "calibration_fraction": calibration_fraction,
                "holdout_fraction": holdout_fraction,
                "seed": seed,
            },
            sort_keys=True,
        ).encode("utf-8")
    )
    digest.update(numpy.ascontiguousarray(vectors, dtype=numpy.float32).tobytes())
    for label in labels:
        digest.update(b"\x1e")
        digest.update(label.encode("utf-8"))
    if calibration is None:
        digest.update(b"no-calibration")
    else:
        digest.update(
            json.dumps(
                {"method": calibration["method"], "x": calibration["x"], "y": calibration["y"]},
                sort_keys=True,
            ).encode("utf-8")
        )
    digest.update(build_date.isoformat().encode("utf-8"))
    short = digest.hexdigest()[:8]
    return f"{name.replace('.', '-')}-{len(labels)}-{build_date:%Y%m%d}-{short}"


def _remove_written_files(out_dir: Path) -> None:
    for name in (
        EMBEDDINGS_NAME,
        EXAMPLES_NAME,
        HOLDOUT_NAME,
        INDEX_PARITY_NAME,
        INDEX_MANIFEST_NAME,
    ):
        path = out_dir / name
        if path.exists():
            path.unlink()


def _refuse_a_used_directory(out_dir: Path) -> None:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise BuildError(
            f"{out_dir} is not empty; build into a new directory so a partial "
            f"build cannot be mistaken for a complete one"
        )


def _split_corpus(
    examples: Sequence[LabeledExample],
    *,
    normalization: NormalizationConfig,
    calibration_fraction: float,
    holdout_fraction: float,
    seed: int,
) -> tuple[dict[str, list[LabeledExample]], dict[str, int]]:
    parts = split_by_content(
        examples,
        normalization=normalization,
        fractions={"calibration": calibration_fraction, "holdout": holdout_fraction},
        seed=seed,
    )
    indexed = parts["remainder"]
    if len(indexed) < MIN_INDEXED_EXAMPLES:
        raise BuildError(
            f"the corpus leaves {len(indexed)} examples to index after its "
            f"calibration and holdout slices; at least {MIN_INDEXED_EXAMPLES} are needed"
        )
    requested = (("calibration", calibration_fraction), ("holdout", holdout_fraction))
    for slice_name, fraction in requested:
        if fraction > 0 and not parts[slice_name]:
            raise BuildError(
                f"a nonzero {slice_name}_fraction={fraction} drew no rows: in every "
                f"category each content group is either the one group held back so "
                f"the index cannot be left empty, or large enough that drawing it "
                f"would carry the slice farther past its target than declining it "
                f"falls short"
            )
    corpus_categories = {example.category for example in examples}
    missing = {
        slice_name: len(corpus_categories - {row.category for row in parts[slice_name]})
        for slice_name, _ in requested
    }
    return parts, missing


def _write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


@dataclass(frozen=True)
class _IndexBuild:
    out_dir: Path
    name: str
    embedding_model: Any
    taxonomy: Any
    normalization: NormalizationConfig
    fingerprint: str
    vectors: numpy.ndarray
    indexed: list[LabeledExample]
    corpus_count: int
    parts: dict[str, list[LabeledExample]]
    missing: dict[str, int]
    top_n: int
    min_similarity: float
    calibration_fraction: float
    holdout_fraction: float
    seed: int
    build_date: date

    def version(self, calibration: dict | None) -> str:
        return _version(
            name=self.name,
            embedding_digest=self.embedding_model.digest(),
            normalization_fingerprint_value=self.fingerprint,
            taxonomy_version=self.taxonomy.version,
            top_n=self.top_n,
            min_similarity=self.min_similarity,
            vectors=self.vectors,
            labels=[example.category for example in self.indexed],
            calibration_fraction=self.calibration_fraction,
            holdout_fraction=self.holdout_fraction,
            seed=self.seed,
            calibration=calibration,
            build_date=self.build_date,
        )

    def write_manifest(self, version: str, calibration: dict | None, parity_rows: int) -> None:
        out_dir = self.out_dir
        categories = sorted({example.category for example in self.indexed})
        category_set = set(categories)
        unreachable = sorted(
            category.id for category in self.taxonomy.categories if category.id not in category_set
        )
        artifacts = {
            EMBEDDINGS_NAME: sha256_file(out_dir / EMBEDDINGS_NAME),
            EXAMPLES_NAME: sha256_file(out_dir / EXAMPLES_NAME),
            HOLDOUT_NAME: sha256_file(out_dir / HOLDOUT_NAME),
        }
        parity_path = out_dir / INDEX_PARITY_NAME
        if parity_path.exists():
            artifacts[INDEX_PARITY_NAME] = sha256_file(parity_path)
        manifest = IndexManifest(
            schema=INDEX_SCHEMA,
            name=self.name,
            version=version,
            taxonomy_version=self.taxonomy.version,
            embedding_model_id=self.embedding_model.manifest.model_id,
            embedding_digest=self.embedding_model.digest(),
            dimension=int(self.vectors.shape[1]),
            input_normalization=self.normalization.name,
            normalization_fingerprint=self.fingerprint,
            example_count=len(self.indexed),
            categories=tuple(categories),
            unreachable_category_ids=tuple(unreachable),
            top_n=self.top_n,
            min_similarity=self.min_similarity,
            score_rule=SCORE_RULE,
            calibration=calibration,
            artifacts=artifacts,
            libraries=_libraries(),
            training={
                "corpus_count": self.corpus_count,
                "indexed_count": len(self.indexed),
                "calibration_count": len(self.parts["calibration"]),
                "holdout_count": len(self.parts["holdout"]),
                "categories_without_calibration_rows": self.missing["calibration"],
                "categories_without_holdout_rows": self.missing["holdout"],
                "seed": self.seed,
                "build_date": self.build_date.isoformat(),
            },
            metrics={},
            parity_count=parity_rows,
            confidence_tolerance=DEFAULT_CONFIDENCE_TOLERANCE,
        )
        (out_dir / INDEX_MANIFEST_NAME).write_text(
            json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def _fit_calibration(
    classifier: Tier2IndexClassifier,
    normalization: NormalizationConfig,
    examples: Sequence[LabeledExample],
    *,
    calibration_fraction: float,
    out_dir: Path,
) -> dict | None:
    calibration_rows = [
        (normalization.apply(example.description), example.category) for example in examples
    ]
    if not calibration_rows:
        return None
    answers = classifier.classify_batch([(text, {}) for text, _ in calibration_rows])
    scores: list[float] = []
    correct: list[bool] = []
    for answer, (_, category) in zip(answers, calibration_rows):
        if not answer:
            continue
        scores.append(answer[0].confidence)
        correct.append(answer[0].category == category)
    calibration = fit_isotonic(scores, correct)
    if calibration_fraction > 0 and calibration is None:
        _remove_written_files(out_dir)
        raise BuildError(
            f"a nonzero calibration_fraction={calibration_fraction} drew "
            f"{len(calibration_rows)} calibration rows, {len(scores)} of them scored, "
            f"but no calibrator could be fitted from them"
        )
    return calibration


def _write_parity(
    out_dir: Path,
    calibrated: Tier2IndexClassifier,
    holdout_rows: list[dict],
    indexed_rows: list[dict],
    parity_count: int,
) -> int:
    candidates = holdout_rows if holdout_rows else indexed_rows
    sampled = stride_sample(dedupe_by_content(candidates), parity_count)
    parity_texts = [row["normalized"] for row in sampled]
    parity_answers = calibrated.classify_batch([(text, {}) for text in parity_texts])
    _write_jsonl(
        out_dir / INDEX_PARITY_NAME,
        [
            {
                "normalized": text,
                "category": answer[0].category if answer else None,
                "confidence": answer[0].confidence if answer else 0.0,
            }
            for text, answer in zip(parity_texts, parity_answers)
        ],
    )
    return len(parity_texts)


def build_index(
    examples: Sequence[LabeledExample],
    *,
    out_dir: Path | str,
    embedding_model,
    encoder,
    taxonomy,
    normalization: NormalizationConfig,
    name: str = "tier2.index",
    top_n: int = DEFAULT_TOP_N,
    min_similarity: float = 0.0,
    calibration_fraction: float = 0.10,
    holdout_fraction: float = 0.10,
    parity_count: int = DEFAULT_PARITY_COUNT,
    seed: int = 0,
    build_date: date | None = None,
) -> Index:
    out_dir = Path(out_dir)
    _refuse_a_used_directory(out_dir)
    build_date = build_date or datetime.now(UTC).date()

    parts, missing = _split_corpus(
        examples,
        normalization=normalization,
        calibration_fraction=calibration_fraction,
        holdout_fraction=holdout_fraction,
        seed=seed,
    )
    indexed = parts["remainder"]
    normalized = [normalization.apply(example.description) for example in indexed]
    vectors = _encode_all(encoder, normalized)

    out_dir.mkdir(parents=True, exist_ok=True)
    numpy.save(out_dir / EMBEDDINGS_NAME, vectors)
    _write_jsonl(
        out_dir / EXAMPLES_NAME,
        [
            {"normalized": text, "category": example.category, "source": example.source}
            for text, example in zip(normalized, indexed)
        ],
    )
    _write_jsonl(
        out_dir / HOLDOUT_NAME,
        [
            {"normalized": normalization.apply(example.description), "category": example.category}
            for example in parts["holdout"]
        ],
    )

    build = _IndexBuild(
        out_dir=out_dir,
        name=name,
        embedding_model=embedding_model,
        taxonomy=taxonomy,
        normalization=normalization,
        fingerprint=normalization_fingerprint(normalization),
        vectors=vectors,
        indexed=indexed,
        corpus_count=len(examples),
        parts=parts,
        missing=missing,
        top_n=top_n,
        min_similarity=min_similarity,
        calibration_fraction=calibration_fraction,
        holdout_fraction=holdout_fraction,
        seed=seed,
        build_date=build_date,
    )
    build.write_manifest(build.version(None), None, 0)
    index = read_index(out_dir)
    classifier = Tier2IndexClassifier(index, encoder, vectors, index.load_examples())

    calibration = _fit_calibration(
        classifier,
        normalization,
        parts["calibration"],
        calibration_fraction=calibration_fraction,
        out_dir=out_dir,
    )

    version = build.version(calibration)
    build.write_manifest(version, calibration, 0)
    calibrated = Tier2IndexClassifier(read_index(out_dir), encoder, vectors, index.load_examples())

    parity_rows = _write_parity(
        out_dir,
        calibrated,
        index.holdout_rows(),
        [
            {"normalized": text, "category": example.category}
            for text, example in zip(normalized, indexed)
        ],
        parity_count,
    )
    build.write_manifest(version, calibration, parity_rows)
    return read_index(out_dir)


__all__ = ["DEFAULT_PARITY_COUNT", "BuildError", "build_index"]
