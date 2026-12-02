from __future__ import annotations

import argparse
import csv
import json
from functools import cache
from pathlib import Path

import joblib
import numpy
import pandas
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

from einvoice.intake import IntakeRules, load_intake_rules, pack_intake_rules
from einvoice.normalize import (
    CANONICAL,
    CONSERVATIVE,
    NormalizationConfig,
    get_normalization,
    is_numeric_only,
)
from preprocessor.tier1_cleaning import behaviour_fingerprint, clean_text
from profiles.pack import current_pack
from taxonomy.schema import Taxonomy, load_taxonomy

VARIANTS = ("mixed", "invoice-only", "procurement-only")
MODELS = ("lr-ovr", "svc-calibrated")
VECTORIZERS = ("word", "word-char")

NORMALIZATIONS = (CANONICAL.name, CONSERVATIVE.name)

TFIDF_MAX_FEATURES = 66_823


def load_procurement(csv_path: Path | str, lookup_path: Path | str) -> pandas.DataFrame:
    csv.field_size_limit(10**9)
    frame = pandas.read_csv(csv_path, sep="\x01", engine="c", on_bad_lines="skip", dtype=str)
    for column in ("descripcion_usuario", "descripcion_articulo"):
        frame[column] = frame[column].fillna("").astype(str).str.strip()
    frame = frame.drop_duplicates().reset_index(drop=True)
    frame["COD_CLASE"] = (
        pandas.to_numeric(frame["clase_unspsc"], errors="coerce").astype("Int64") // 100
    )

    lookup = pandas.read_excel(lookup_path, sheet_name="match-6-digitos")
    lookup["COD_CLASE"] = lookup["clase_unspsc"].astype(int) // 100
    lookup = lookup[["COD_CLASE", "COD_CATEGORIA_PROP"]].drop_duplicates("COD_CLASE")

    frame = frame.merge(lookup, on="COD_CLASE", how="inner")
    text = frame["descripcion_usuario"].replace("", numpy.nan).fillna(frame["descripcion_articulo"])
    return pandas.DataFrame({"text": text, "code": frame["COD_CATEGORIA_PROP"].astype(int)})


def load_invoices(
    corpus_path: Path | str, taxonomy: Taxonomy, restrict_keys: set[str] | None = None
) -> pandas.DataFrame:
    code_of = {c.id: c.source_code for c in taxonomy.categories}
    rows = []
    with open(corpus_path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if restrict_keys is not None and row.get("key") not in restrict_keys:
                continue
            if row["category"] not in code_of:
                raise ValueError(
                    f"{corpus_path} line {number}: category {row['category']!r} is not in the taxonomy"
                )
            rows.append(
                {
                    "text": row["description"],
                    "code": code_of[row["category"]],
                    "key": row.get("key"),
                    "source": row.get("source"),
                }
            )
    return pandas.DataFrame(rows, columns=["text", "code", "key", "source"])


def check_withheld(invoice_keys: list, withhold_paths: list[str], groups_path: str) -> dict:
    from labeling.slices import check_group_disjoint

    withheld: set[str] = set()
    for path in withhold_paths:
        with open(path, encoding="utf-8") as handle:
            withheld.update(json.loads(line)["key"] for line in handle if line.strip())
    groups: dict[str, int] = {}
    with open(groups_path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                groups[row["key"]] = int(row["group"])
    if any(not isinstance(key, str) for key in invoice_keys):
        raise ValueError("an invoice row has no key, so it cannot be checked")
    check_group_disjoint(withheld, set(invoice_keys), groups)
    return {
        "files": [Path(path).name for path in withhold_paths],
        "keys": len(withheld),
        "groups": len({groups[key] for key in withheld}),
    }


def gates_intake(normalization: NormalizationConfig) -> bool:
    return normalization.name == CANONICAL.name


@cache
def _rules_at(path: Path) -> IntakeRules:
    return load_intake_rules(path, taxonomy=load_taxonomy(current_pack().taxonomy))


def gated_rules() -> IntakeRules:
    return _rules_at(pack_intake_rules())


def intake_gate(raw: str, normalized: str) -> str | None:
    if is_numeric_only(normalized):
        return "letterless"
    match = gated_rules().match(raw)
    if match is not None and match.category is not None:
        return "template"
    return None


def prepare(
    frame: pandas.DataFrame,
    min_tokens: int = 3,
    *,
    normalization: NormalizationConfig = CANONICAL,
    gated: dict | None = None,
) -> pandas.DataFrame:
    frame = frame.copy()
    normalized = [normalization.apply(str(t)) for t in frame["text"]]
    if gates_intake(normalization):
        reasons = [intake_gate(str(raw), text) for raw, text in zip(frame["text"], normalized)]
        if gated is not None:
            gated.update(
                {"template": reasons.count("template"), "letterless": reasons.count("letterless")}
            )
        keep = [reason is None for reason in reasons]
        frame = frame[keep]
        normalized = [text for text, kept in zip(normalized, keep) if kept]
    frame["text_clean"] = [clean_text(text) for text in normalized]
    frame = frame[frame["text_clean"] != ""]
    frame = frame.drop_duplicates(subset=["text_clean", "code"]).reset_index(drop=True)
    per_text = frame.groupby("text_clean")["code"].nunique()
    conflicts = set(per_text[per_text > 1].index)
    frame = frame[~frame["text_clean"].isin(conflicts)]
    frame = frame[frame["text_clean"].str.split().str.len() >= min_tokens]
    return frame[["text_clean", "code", "origin", "key", "source"]].reset_index(drop=True)


def stratified_split(
    frame: pandas.DataFrame, test_size: float, seed: int
) -> tuple[list, list, list[int]]:
    counts = frame["code"].value_counts()
    singleton_codes = sorted(int(c) for c in counts[counts < 2].index)
    if not singleton_codes:
        train_idx, test_idx = train_test_split(
            frame.index, test_size=test_size, random_state=seed, stratify=frame["code"]
        )
        return list(train_idx), list(test_idx), []

    singleton_mask = frame["code"].isin(singleton_codes)
    singleton_idx = list(frame.index[singleton_mask])
    remainder = frame[~singleton_mask]
    if len(remainder) == 0:
        return singleton_idx, [], singleton_codes
    train_idx, test_idx = train_test_split(
        remainder.index, test_size=test_size, random_state=seed, stratify=remainder["code"]
    )
    return list(train_idx) + singleton_idx, list(test_idx), singleton_codes


def build_vectorizer(kind: str, stop_words):
    if kind == "word":
        return TfidfVectorizer(
            max_features=TFIDF_MAX_FEATURES,
            stop_words=stop_words,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
        )
    if kind == "word-char":
        return FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        max_features=40_000,
                        stop_words=stop_words,
                        ngram_range=(1, 2),
                        min_df=1,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        max_features=40_000,
                        min_df=1,
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
    raise ValueError(f"unknown vectorizer {kind!r}")


CALIBRATION_FOLDS = 3


def uncalibratable_codes(codes, model: str) -> list[int]:
    if model != "svc-calibrated":
        return []
    counts = pandas.Series(codes).value_counts()
    return sorted(int(c) for c in counts[counts < CALIBRATION_FOLDS].index)


def build_classifier(kind: str, n_jobs: int | None = None):
    if kind == "lr-ovr":
        return OneVsRestClassifier(LogisticRegression(solver="liblinear", max_iter=1000, C=1.0))
    if kind == "svc-calibrated":
        return CalibratedClassifierCV(
            OneVsRestClassifier(LinearSVC(max_iter=2000, C=1.0), n_jobs=n_jobs),
            cv=CALIBRATION_FOLDS,
        )
    raise ValueError(f"unknown model {kind!r}")


def fit(
    texts,
    codes,
    stop_words,
    *,
    model: str = "lr-ovr",
    vectorizer: str = "word",
    n_jobs: int | None = None,
):
    encoder = LabelEncoder().fit(codes)
    pipeline = Pipeline(
        [
            ("tfidf", build_vectorizer(vectorizer, stop_words)),
            ("clf", build_classifier(model, n_jobs)),
        ]
    )
    pipeline.fit(list(texts), encoder.transform(codes))
    return pipeline, encoder


def _stop_words(choice: str):
    if choice == "none":
        return None
    try:
        from nltk.corpus import stopwords

        return stopwords.words("spanish")
    except LookupError as exc:
        raise SystemExit(
            "NLTK's Spanish stopwords are not installed; run "
            "python -c \"import nltk; nltk.download('stopwords')\" once, or pass --stopwords none"
        ) from exc


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m training.tier1.train",
        description="Train a tier-1 model on procurement and, optionally, invoice rows.",
    )
    parser.add_argument("--procurement", default="data/procurement.csv")
    parser.add_argument("--lookup", default="data/procurement-categories.xlsx")
    parser.add_argument(
        "--invoice-corpus",
        default=None,
        help="a labeled corpus.jsonl (description, category, key, source)",
    )
    parser.add_argument(
        "--restrict-keys", default=None, help="a keyed file; only these corpus keys are used"
    )
    parser.add_argument(
        "--withhold",
        action="append",
        default=[],
        help="a file of keys (the gold draw); refuse invoice training rows sharing a key or group with it",
    )
    parser.add_argument(
        "--groups", default=None, help="the near-duplicate groups --withhold is checked by"
    )
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    parser.add_argument(
        "--normalization",
        choices=NORMALIZATIONS,
        default=CANONICAL.name,
        help="the cascade normalization the bundle will be served under",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--stopwords", choices=("spanish", "none"), default="spanish")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--min-tokens", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", choices=MODELS, default="lr-ovr")
    parser.add_argument("--vectorizer", choices=VECTORIZERS, default="word")
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=None,
        help="parallel one-vs-rest fits; each holds its own copy of the training matrix",
    )
    return parser


def _load_invoices(
    args: argparse.Namespace, taxonomy: Taxonomy
) -> tuple[pandas.DataFrame, dict | None]:
    restrict = None
    if args.restrict_keys:
        from labeling.io import read_keyed

        restrict = {item.key for item in read_keyed(args.restrict_keys)}
    invoices = load_invoices(args.invoice_corpus, taxonomy, restrict)
    withheld = None
    if args.withhold:
        try:
            withheld = check_withheld(list(invoices["key"]), args.withhold, args.groups)
        except ValueError as exc:
            raise SystemExit(f"invoice training data overlaps --withhold: {exc}") from exc
    invoices["origin"] = "invoice"
    return invoices, withheld


def _load_rows(
    args: argparse.Namespace, taxonomy: Taxonomy
) -> tuple[list[pandas.DataFrame], dict | None]:
    parts = []
    withheld = None
    if args.variant != "invoice-only":
        procurement = load_procurement(args.procurement, args.lookup)
        procurement["origin"], procurement["key"], procurement["source"] = "procurement", None, None
        parts.append(procurement)
    if args.variant != "procurement-only":
        invoices, withheld = _load_invoices(args, taxonomy)
        parts.append(invoices)
    return parts, withheld


def _assign_splits(prepared: pandas.DataFrame, args: argparse.Namespace) -> dict:
    procurement_rows = prepared[prepared["origin"] == "procurement"]
    invoice_rows = prepared[prepared["origin"] == "invoice"]
    if args.variant == "invoice-only":
        train_idx, _test_idx, singleton_codes = stratified_split(
            invoice_rows, args.test_size, args.seed
        )
    else:
        train_idx, _test_idx, singleton_codes = stratified_split(
            procurement_rows, args.test_size, args.seed
        )
        train_idx = train_idx + list(invoice_rows.index)
    split = pandas.Series("test", index=prepared.index)
    split.loc[list(train_idx)] = "train"
    prepared["split"] = split
    uncalibrated = uncalibratable_codes(
        prepared.loc[prepared["split"] == "train", "code"], args.model
    )
    left_out = prepared["code"].isin(uncalibrated)
    left_out_test = int((left_out & (prepared["split"] == "test")).sum())
    prepared.loc[left_out, "split"] = "unused"
    return {
        "procurement_rows": len(procurement_rows),
        "invoice_rows": len(invoice_rows),
        "invoice_sources": {
            str(k): int(v) for k, v in invoice_rows["source"].value_counts().items()
        },
        "singleton_categories": {"rows": len(singleton_codes), "codes": singleton_codes},
        "uncalibrated_categories": {
            "rows": int(left_out.sum()),
            "test_rows": left_out_test,
            "codes": uncalibrated,
        },
    }


def _write_split(path: Path, prepared: pandas.DataFrame) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for row in prepared.itertuples(index=False):
            handle.write(
                json.dumps(
                    {
                        "text": row.text_clean,
                        "code": int(row.code),
                        "origin": row.origin,
                        "split": row.split,
                        "key": row.key if isinstance(row.key, str) else None,
                        "source": row.source if isinstance(row.source, str) else None,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def _write_model(out: Path, pipeline, encoder, *, train, test, prepared: pandas.DataFrame) -> None:
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out / "improved_pipeline_ovr.joblib")
    joblib.dump(encoder, out / "label_encoder.joblib")
    pandas.DataFrame(
        {"text": train["text_clean"].values, "label": encoder.transform(train["code"])}
    ).to_parquet(out / "train_deduped.parquet", index=False)
    pandas.DataFrame(
        {"text": test["text_clean"].values, "label": encoder.transform(test["code"])}
    ).to_parquet(out / "test_deduped.parquet", index=False)
    (out / "cleaning_fingerprint.txt").write_text(behaviour_fingerprint(), encoding="utf-8")
    _write_split(out / "split.jsonl", prepared)


def main(argv=None) -> int:
    args = _parser().parse_args(argv)

    if args.variant != "procurement-only" and args.invoice_corpus is None:
        raise SystemExit(f"--variant {args.variant} needs --invoice-corpus")
    if bool(args.withhold) != (args.groups is not None):
        raise SystemExit("--withhold and --groups go together")
    taxonomy = load_taxonomy(args.taxonomy)
    parts, withheld = _load_rows(args, taxonomy)
    normalization = get_normalization(args.normalization)
    gated: dict = {}
    prepared = prepare(
        pandas.concat(parts, ignore_index=True),
        min_tokens=args.min_tokens,
        normalization=normalization,
        gated=gated,
    )
    measured = _assign_splits(prepared, args)

    train = prepared[prepared["split"] == "train"]
    test = prepared[prepared["split"] == "test"]
    pipeline, encoder = fit(
        train["text_clean"],
        train["code"].to_numpy(),
        _stop_words(args.stopwords),
        model=args.model,
        vectorizer=args.vectorizer,
        n_jobs=args.n_jobs,
    )

    out = Path(args.out)
    _write_model(out, pipeline, encoder, train=train, test=test, prepared=prepared)
    extra = {
        "variant": args.variant,
        "model": args.model,
        "vectorizer": args.vectorizer,
        "min_tokens_filter": args.min_tokens,
        "procurement_rows": measured["procurement_rows"],
        "invoice_rows": measured["invoice_rows"],
        "invoice_sources": measured["invoice_sources"],
        "withheld": withheld,
        "split_file": "split.jsonl",
        "normalized_before_cleaning": True,
        "input_normalization": normalization.name,
        "intake_gate": gated,
        "intake_gate_rules": gated_rules().lineage if gates_intake(normalization) else None,
        "seed": args.seed,
        "singleton_categories": measured["singleton_categories"],
        "uncalibrated_categories": measured["uncalibrated_categories"],
    }
    (out / "training_extra.json").write_text(json.dumps(extra, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}: train {len(train)} test {len(test)} classes {len(encoder.classes_)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
