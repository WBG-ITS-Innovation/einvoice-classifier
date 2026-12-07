from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import tempfile
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy
import scipy
import sklearn
from sklearn.base import clone

from einvoice.bundles import (
    MANIFEST_NAME,
    PARITY_NAME,
    SCHEMA,
    WEIGHTS_NAME,
    BundleManifest,
    sha256_file,
)
from einvoice.normalize import CONSERVATIVE, NormalizationConfig, get_normalization
from einvoice.normalize import behaviour_fingerprint as normalization_behaviour_fingerprint
from preprocessor.tier1_cleaning import CLEANING_ID, behaviour_fingerprint, clean_text
from profiles.pack import current_pack

DEFAULT_NAME = "tier1.lr-ovr"

NAMES = {"lr-ovr": "tier1.lr-ovr", "svc-calibrated": "tier1.svc-cal"}
DEFAULT_TOLERANCE = 1e-06

CLEANING_FINGERPRINT_FILE = "cleaning_fingerprint.txt"

MIN_TOKENS_FILTER = 3


class BundleBuildError(Exception): ...


def _libraries() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
    }


def _stop_words_count(vectorizer) -> int:
    words = vectorizer.get_stop_words()
    return len(words) if words else 0


def _vectorizer_parts(pipeline) -> list[tuple[str, object]]:
    vectorizer = pipeline.named_steps["tfidf"]
    if hasattr(vectorizer, "transformer_list"):
        return list(vectorizer.transformer_list)
    return [("tfidf", vectorizer)]


def _vectorizer_settings(vectorizer) -> dict:
    return {
        "max_features": int(vectorizer.max_features) if vectorizer.max_features else None,
        "vocabulary_size": len(vectorizer.vocabulary_),
        "ngram_range": list(vectorizer.ngram_range),
        "min_df": vectorizer.min_df,
        "sublinear_tf": bool(vectorizer.sublinear_tf),
        "stop_words": _stop_words_count(vectorizer),
    }


def _hyperparameters(pipeline) -> dict:
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["clf"]
    parts = _vectorizer_parts(pipeline)
    if parts == [("tfidf", vectorizer)]:
        return {
            "vectorizer": type(vectorizer).__name__,
            **_vectorizer_settings(vectorizer),
            "classifier": _classifier_repr(classifier),
        }
    settings = {
        name: {"analyzer": part.analyzer, **_vectorizer_settings(part)} for name, part in parts
    }
    return {
        "vectorizer": type(vectorizer).__name__,
        "max_features": sum(s["max_features"] or s["vocabulary_size"] for s in settings.values()),
        "vocabulary_size": sum(s["vocabulary_size"] for s in settings.values()),
        "parts": settings,
        "classifier": _classifier_repr(classifier),
    }


def _classifier_repr(classifier) -> str:
    unfitted = clone(classifier)
    unfitted.set_params(**{key: None for key in unfitted.get_params() if key.endswith("n_jobs")})
    return repr(unfitted)


def _class_arrays(label_encoder, taxonomy) -> tuple[tuple[str, ...], tuple[int, ...]]:
    by_code = {category.source_code: category.id for category in taxonomy.categories}
    source_codes = tuple(int(code) for code in label_encoder.classes_)
    ids = []
    for code in source_codes:
        if code not in by_code:
            raise ValueError(
                f"the model predicts source_code {code}, which taxonomy "
                f"{taxonomy.version} does not carry"
            )
        ids.append(by_code[code])
    return tuple(ids), source_codes


def _model_digest(pipeline) -> str:
    classifier = pipeline.named_steps["clf"]

    digest = hashlib.sha256()
    for _, vectorizer in _vectorizer_parts(pipeline):
        for term, index in sorted(vectorizer.vocabulary_.items()):
            digest.update(term.encode("utf-8"))
            digest.update(b"\x1e")
            digest.update(str(index).encode("utf-8"))
            digest.update(b"\x1e")
        digest.update(vectorizer.idf_.tobytes())
        digest.update(b"\x1e")
    for array in _linear_parameters(classifier):
        digest.update(array.tobytes())
        digest.update(b"\x1e")
    digest.update(numpy.asarray(classifier.classes_).tobytes())
    return digest.hexdigest()


def _linear_parameters(classifier) -> Iterator[numpy.ndarray]:
    if hasattr(classifier, "calibrated_classifiers_"):
        for fold in classifier.calibrated_classifiers_:
            yield from _linear_parameters(fold.estimator)
            for calibrator in fold.calibrators:
                yield numpy.asarray([calibrator.a_, calibrator.b_], dtype=numpy.float64)
        return
    for estimator in classifier.estimators_:
        yield estimator.coef_
        yield estimator.intercept_


def _version(
    name: str, hyperparameters: dict, model_digest: str, cleaning: str, normalization: str
) -> str:
    payload = json.dumps(
        {
            "name": name,
            "hyperparameters": hyperparameters,
            "model": model_digest,
            "cleaning": cleaning,
            "normalization": normalization,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    short = hashlib.sha256(payload).hexdigest()[:8]
    family = name.split(".")[-1]
    size = hyperparameters.get("max_features") or hyperparameters["vocabulary_size"]
    return f"{family}-{size}-{datetime.now(UTC):%Y%m%d}-{short}"


def _parity_rows(pipeline, classes, raw_samples, normalization: NormalizationConfig) -> list[dict]:
    rows = []
    for raw in raw_samples:
        normalized = normalization.apply(raw)
        cleaned = _clean(normalized)
        if not cleaned:
            rows.append(
                {"description": raw, "normalized": normalized, "category": None, "confidence": None}
            )
            continue
        probabilities = pipeline.predict_proba([cleaned])[0]
        best = int(probabilities.argmax())
        rows.append(
            {
                "description": raw,
                "normalized": normalized,
                "category": classes[best],
                "confidence": float(probabilities[best]),
            }
        )
    return rows


def _clean(text: str) -> str:
    return clean_text(text)


def _verify_recorded_cleaning_fingerprint(source: Path) -> None:
    path = source / CLEANING_FINGERPRINT_FILE
    if not path.exists():
        raise BundleBuildError(
            f"{path} is missing. The notebook run that produced {source} did not "
            "record what cleaning fitted the weights, so this step cannot confirm "
            "they match preprocessor/tier1_cleaning.py as it stands now. Re-run "
            "the notebook (cells 0-29) and try again."
        )
    recorded = path.read_text(encoding="utf-8").strip()
    current = behaviour_fingerprint()
    if recorded != current:
        raise BundleBuildError(
            f"the cleaning has changed since the notebook run that produced "
            f"{source}: it recorded {recorded!r} in {path}, this process computes "
            f"{current!r} from preprocessor/tier1_cleaning.py as it stands now. "
            "Re-run the notebook (cells 0-29) and try again."
        )


def build_bundle(
    *,
    pipeline,
    label_encoder,
    taxonomy,
    raw_samples: Sequence[str],
    out_root: Path,
    metrics: dict,
    training: dict,
    divergence: dict,
    name: str = DEFAULT_NAME,
    confidence_tolerance: float = DEFAULT_TOLERANCE,
    normalization: NormalizationConfig = CONSERVATIVE,
) -> Path:
    out_root = Path(out_root)
    classes, source_codes = _class_arrays(label_encoder, taxonomy)
    hyperparameters = _hyperparameters(pipeline)
    cleaning = behaviour_fingerprint()
    normalization_fingerprint = normalization_behaviour_fingerprint(normalization)
    version = _version(
        name, hyperparameters, _model_digest(pipeline), cleaning, normalization_fingerprint
    )
    if normalization.name != CONSERVATIVE.name:
        raw_samples = [*raw_samples, *CANONICAL_PARITY_PROBES]

    with tempfile.TemporaryDirectory() as staging:
        staging_path = Path(staging)
        weights_path = staging_path / WEIGHTS_NAME
        joblib.dump(pipeline, weights_path)
        weights_digest = sha256_file(weights_path)

        rows = _parity_rows(pipeline, classes, raw_samples, normalization)
        (staging_path / PARITY_NAME).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )

        reachable = set(classes)
        manifest = BundleManifest(
            schema=SCHEMA,
            name=name,
            version=version,
            taxonomy_version=taxonomy.version,
            cleaning_id=CLEANING_ID,
            cleaning_fingerprint=cleaning,
            input_normalization=normalization.name,
            normalization_fingerprint=normalization_fingerprint,
            classes=classes,
            source_codes=source_codes,
            unreachable_category_ids=tuple(
                c.id for c in taxonomy.categories if c.id not in reachable
            ),
            artifacts={WEIGHTS_NAME: weights_digest},
            libraries=_libraries(),
            hyperparameters=hyperparameters,
            training=dict(training),
            metrics=dict(metrics),
            divergence=dict(divergence),
            parity_count=len(rows),
            confidence_tolerance=confidence_tolerance,
        )
        (staging_path / MANIFEST_NAME).write_text(
            json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        root = out_root / version
        out_root.mkdir(parents=True, exist_ok=True)
        if root.exists():
            shutil.rmtree(root)
        shutil.move(str(staging_path), str(root))

    return root


DIVERGENCE = {
    "measured_on": "data/procurement.csv",
    "distinct_descriptions": 959980,
    "differing": 371,
    "rate": 0.000386,
    "causes": {
        "non_ascii_whitespace": 355,
        "decomposed_n_tilde": 16,
    },
    "note": (
        "The weights were fitted to clean_text(raw); the cascade hands the "
        "classifier clean_text(conservative(raw)). A retrain should apply the "
        "conservative normalization before cleaning."
    ),
}


def _metrics(pipeline, train_parquet: Path, test_parquet: Path, classes) -> tuple[dict, dict]:
    import pandas
    from sklearn.metrics import accuracy_score, f1_score

    frame = pandas.read_parquet(test_parquet)
    texts = [_clean(t) for t in frame["text"].tolist()]
    truth = frame["label"].to_numpy()
    probabilities = pipeline.predict_proba(texts)
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)

    coverage = {}
    for tau in (0.0, 0.30, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95):
        mask = confidence >= tau
        coverage[f"{tau:.2f}"] = {
            "coverage": float(mask.mean()),
            "accuracy": float(accuracy_score(truth[mask], predicted[mask])) if mask.any() else None,
        }

    metrics = {
        "accuracy": float(accuracy_score(truth, predicted)),
        "f1_weighted": float(f1_score(truth, predicted, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(truth, predicted, average="macro", zero_division=0)),
        "coverage_curve": coverage,
    }
    training = {
        "rows_trained": len(pandas.read_parquet(train_parquet)),
        "rows_tested": len(frame),
        "n_classes": len(classes),
        "min_tokens_filter": MIN_TOKENS_FILTER,
        "excludes_conflicting_labels": True,
    }
    return metrics, training


def main(argv=None) -> int:
    from taxonomy.schema import load_taxonomy

    parser = argparse.ArgumentParser(
        prog="python -m training.tier1.bundle",
        description="Package the training notebook's output as a versioned model bundle.",
    )
    parser.add_argument(
        "--from",
        dest="source",
        default="classifier/results/improved_pipeline",
        help="the notebook's OUT_DIR",
    )
    parser.add_argument("--out", default="models/tier1", help="where bundles are written")
    parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    parser.add_argument("--name", default=None, help="defaults from training_extra.json's model")
    parser.add_argument(
        "--parity-samples",
        type=int,
        default=200,
        help="raw descriptions sampled into the parity fixture",
    )
    parser.add_argument(
        "--samples-from",
        default="data/procurement.csv",
        help="the source the parity descriptions are drawn from",
    )
    args = parser.parse_args(argv)

    source = Path(args.source)
    _verify_recorded_cleaning_fingerprint(source)
    pipeline = joblib.load(source / "improved_pipeline_ovr.joblib")
    label_encoder = joblib.load(source / "label_encoder.joblib")
    taxonomy = load_taxonomy(args.taxonomy)
    classes, _ = _class_arrays(label_encoder, taxonomy)

    metrics, training = _metrics(
        pipeline, source / "train_deduped.parquet", source / "test_deduped.parquet", classes
    )
    training["parity_samples_from"] = args.samples_from
    training["trained_from"] = str(source)

    extra_path = source / "training_extra.json"
    divergence = DIVERGENCE
    extra = json.loads(extra_path.read_text(encoding="utf-8")) if extra_path.exists() else {}
    training.update(extra)
    normalization = get_normalization(extra.get("input_normalization", CONSERVATIVE.name))
    if extra.get("normalized_before_cleaning"):
        divergence = {
            "measured_on": None,
            "distinct_descriptions": None,
            "differing": 0,
            "rate": 0.0,
            "causes": {},
            "note": f"trained on clean_text({normalization.name}(raw)), the text the cascade hands the model",
        }

    name = args.name or NAMES.get(training.get("model"), DEFAULT_NAME)
    raw_samples = _sample_descriptions(Path(args.samples_from), args.parity_samples)
    root = build_bundle(
        pipeline=pipeline,
        label_encoder=label_encoder,
        taxonomy=taxonomy,
        raw_samples=raw_samples,
        out_root=Path(args.out),
        metrics=metrics,
        training=training,
        divergence=divergence,
        name=name,
        normalization=normalization,
    )
    print(f"wrote {root}")
    print(f"  classes: {len(classes)}  parity rows: {args.parity_samples}")
    print(f"  accuracy {metrics['accuracy']:.2%}  f1 macro {metrics['f1_macro']:.2%}")
    return 0


PARITY_ALWAYS = (
    "Folders de 6 divisiones\xa0verde",
    "Grava ½ pulgada",
    'Tubo PVC 3/4"',
    "   ",
    "12345",
)

CANONICAL_PARITY_PROBES = (
    "Comision Afiliados 000009370012345 Fecha:2026/03/11",
    "Vehiculo : AB1234567 HAOJUE XPRESS 000 Serie LC6PCJBJ0T0012345 2026 ROJO-R42",
    "PART¿CULAS Y PI¿A",
    "Paracetamol 500MG tabletas",
)


def _sample_descriptions(path: Path, count: int) -> list[str]:
    import csv

    csv.field_size_limit(10**9)
    seen = set()
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\x01"):
            text = (row.get("descripcion_usuario") or "").strip()
            if text:
                seen.add(text)
            if len(seen) >= 200_000:
                break
    ordered = sorted(seen)
    stride = max(1, len(ordered) // max(1, count - len(PARITY_ALWAYS)))
    sampled = ordered[::stride][: count - len(PARITY_ALWAYS)]
    return list(PARITY_ALWAYS) + sampled


if __name__ == "__main__":
    raise SystemExit(main())
