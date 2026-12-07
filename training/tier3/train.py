from __future__ import annotations

import argparse
import json
import platform
import random
from collections.abc import Sequence
from pathlib import Path

from einvoice.corpus import MIN_TOKENS, LabeledExample, prepare_examples, read_labeled_corpus
from einvoice.normalize import behaviour_fingerprint as normalization_fingerprint
from einvoice.normalize import get_normalization
from einvoice.splits import SplitError, split_by_content, split_by_group
from einvoice.tier3_models import (
    CALIBRATION_NAME,
    EXPORT_RECORD_NAME,
    HOLDOUT_NAME,
    MODEL_NAME,
    TOKENIZER_NAME,
)
from profiles.pack import current_pack
from taxonomy.schema import load_taxonomy

DEFAULT_BASE_MODEL = "distilbert-base-multilingual-cased"

OPSET = 17

EXPORT_TOLERANCE = 1e-4

SPLIT_UNITS = ("content", "group")


class TrainingError(Exception): ...


def load_examples(path, *, taxonomy, min_tokens: int = MIN_TOKENS) -> list[LabeledExample]:
    examples = read_labeled_corpus(
        path,
        taxonomy=taxonomy,
        description_column="description",
        category_column="category",
        label_kind="id",
    )
    examples, _ = prepare_examples(examples, min_tokens=min_tokens)
    if not examples:
        raise TrainingError(f"{path} carries no usable rows")
    categories = sorted({example.category for example in examples})
    if len(categories) < 2:
        raise TrainingError(
            f"{path} carries one category ({categories[0]!r}); a fine-tune over it "
            f"answers that category at confidence one for every input, and no "
            f"calibrator can be fitted from a single distinct score"
        )
    return examples


def split_examples(
    examples: Sequence[LabeledExample],
    *,
    normalization,
    calibration_fraction: float,
    holdout_fraction: float,
    seed: int,
    by: str = "content",
) -> dict[str, list[LabeledExample]]:
    if by not in SPLIT_UNITS:
        raise TrainingError(f"a split is by one of {list(SPLIT_UNITS)}, not {by!r}")
    if calibration_fraction == 0 and holdout_fraction == 0:
        raise TrainingError(
            "calibration_fraction and holdout_fraction are both 0: the export "
            "would carry no calibration or holdout rows, and the export could "
            "not be built into a servable model with no calibrator and no "
            "parity fixture"
        )
    fractions = {"calibration": calibration_fraction, "holdout": holdout_fraction}
    if by == "group":
        parts = split_by_group(examples, fractions=fractions, seed=seed)
    else:
        parts = split_by_content(
            examples,
            normalization=normalization,
            fractions=fractions,
            seed=seed,
        )
    for slice_name, fraction in (
        ("calibration", calibration_fraction),
        ("holdout", holdout_fraction),
    ):
        if fraction > 0 and not parts[slice_name]:
            raise TrainingError(
                f"a nonzero {slice_name}_fraction={fraction} drew no rows: every "
                f"category's content groups are either the one kept back for "
                f"training or too large to draw without overshooting the target"
            )
    return parts


def _load_tokenizer(base_model_id: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(base_model_id)


def _blank_model(base_model_id: str, label_list: Sequence[str]):
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(
        base_model_id,
        num_labels=len(label_list),
        id2label=dict(enumerate(label_list)),
        label2id={name: i for i, name in enumerate(label_list)},
    )


def fine_tune(
    texts,
    labels,
    label_list,
    *,
    base_model_id,
    epochs,
    batch_size,
    learning_rate,
    max_seq_length,
    seed,
    device,
):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    random.seed(seed)
    torch.manual_seed(seed)

    tokenizer = _load_tokenizer(base_model_id)
    model = _blank_model(base_model_id, label_list).to(device)

    index = {name: i for i, name in enumerate(label_list)}
    encoded = tokenizer(
        list(texts),
        truncation=True,
        max_length=max_seq_length,
        padding="max_length",
        return_tensors="pt",
    )
    dataset = TensorDataset(
        encoded["input_ids"],
        encoded["attention_mask"],
        torch.tensor([index[label] for label in labels], dtype=torch.long),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    model.train()
    losses = []
    for _ in range(epochs):
        for input_ids, attention_mask, target in loader:
            optimizer.zero_grad()
            output = model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                labels=target.to(device),
            )
            output.loss.backward()
            optimizer.step()
            losses.append(float(output.loss.detach().cpu()))
    model.eval()

    import transformers

    record = {
        "base_model_id": base_model_id,
        "labels": list(label_list),
        "rows": len(texts),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "max_seq_length": max_seq_length,
        "seed": seed,
        "device": str(device),
        "final_loss": losses[-1] if losses else None,
        "libraries": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
    }
    return model, tokenizer, record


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

        def forward(self, input_ids, attention_mask):
            return self.inner(
                input_ids=input_ids, attention_mask=attention_mask, return_dict=False
            )[0]

    return _Wrapper(model).eval()


def export_onnx(model, tokenizer, out_dir, *, max_seq_length, opset=OPSET) -> float:
    import numpy
    import onnxruntime
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.backend_tokenizer.save(str(out_dir / TOKENIZER_NAME))

    probe = tokenizer(
        ["arroz blanco saco de 100 libras", "servicio de asesoria juridica"],
        truncation=True,
        max_length=max_seq_length,
        padding="max_length",
        return_tensors="pt",
    )
    traceable = _traceable(model.to("cpu"))
    with torch.no_grad():
        expected = traceable(probe["input_ids"], probe["attention_mask"]).numpy()

    torch.onnx.export(
        traceable,
        (probe["input_ids"], probe["attention_mask"]),
        str(out_dir / MODEL_NAME),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_shapes=_dynamic_shapes(2),
        opset_version=opset,
        dynamo=True,
        external_data=False,
        verbose=False,
    )

    session = onnxruntime.InferenceSession(
        str(out_dir / MODEL_NAME), providers=["CPUExecutionProvider"]
    )
    actual = session.run(
        None,
        {
            "input_ids": probe["input_ids"].numpy(),
            "attention_mask": probe["attention_mask"].numpy(),
        },
    )[0]

    divergence = float(numpy.abs(actual - expected).max())
    if divergence > EXPORT_TOLERANCE:
        raise TrainingError(
            f"the exported graph disagrees with the trained model by {divergence} "
            f"on a probe, tolerance {EXPORT_TOLERANCE}: the export changed the model"
        )
    return divergence


def _write_jsonl(path: Path, rows) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m training.tier3.train",
        description="fine-tune and export the tier-3 classifier",
    )
    parser.add_argument(
        "--corpus",
        required=True,
        help="labelled JSONL: training.procurement_corpus's output, or a labelled invoice corpus",
    )
    parser.add_argument("--out", required=True, help="staging directory for einvoice tier3 build")
    parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    parser.add_argument("--normalization", default="conservative")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--max-seq-length", type=int, default=128)
    parser.add_argument("--calibration-fraction", type=float, default=0.10)
    parser.add_argument("--holdout-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--min-tokens",
        type=int,
        default=MIN_TOKENS,
        help="drop a row whose cleaned text has fewer words than this",
    )
    parser.add_argument(
        "--split-by",
        choices=SPLIT_UNITS,
        default="content",
        help="hold back whole exact texts, or whole near-duplicate groups the corpus names",
    )
    parser.add_argument("--device", default=None, help="cuda, mps or cpu; detected when omitted")
    args = parser.parse_args(argv)

    import torch

    device = args.device or (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    taxonomy = load_taxonomy(args.taxonomy)
    normalization = get_normalization(args.normalization)

    try:
        examples = load_examples(args.corpus, taxonomy=taxonomy, min_tokens=args.min_tokens)
        parts = split_examples(
            examples,
            normalization=normalization,
            calibration_fraction=args.calibration_fraction,
            holdout_fraction=args.holdout_fraction,
            seed=args.seed,
            by=args.split_by,
        )
    except (SplitError, TrainingError, ValueError) as e:
        raise SystemExit(str(e)) from None

    remainder = parts["remainder"]
    label_list = sorted({example.category for example in remainder})
    texts = [normalization.apply(example.description) for example in remainder]
    labels = [example.category for example in remainder]
    print(
        f"corpus {len(examples)} rows: {len(remainder)} trained on, "
        f"{len(parts['calibration'])} calibration, {len(parts['holdout'])} holdout, "
        f"over {len(label_list)} categories, device {device}"
    )

    model, tokenizer, record = fine_tune(
        texts,
        labels,
        label_list,
        base_model_id=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_seq_length=args.max_seq_length,
        seed=args.seed,
        device=device,
    )

    out = Path(args.out)
    divergence = export_onnx(model, tokenizer, out, max_seq_length=args.max_seq_length, opset=OPSET)

    _write_jsonl(
        out / CALIBRATION_NAME,
        (
            {"normalized": normalization.apply(example.description), "category": example.category}
            for example in parts["calibration"]
        ),
    )
    _write_jsonl(
        out / HOLDOUT_NAME,
        (
            {"normalized": normalization.apply(example.description), "category": example.category}
            for example in parts["holdout"]
        ),
    )

    pad_token = tokenizer.pad_token or "[PAD]"
    record.update(
        {
            "taxonomy_version": taxonomy.version,
            "normalization": normalization.name,
            "normalization_fingerprint": normalization_fingerprint(normalization),
            "unreachable_category_ids": sorted(
                c.id for c in taxonomy.categories if c.id not in set(label_list)
            ),
            "pad_id": int(tokenizer.pad_token_id or 0),
            "pad_token": pad_token,
            "opset": OPSET,
            "torch_onnx_divergence": divergence,
            "split": {
                "calibration_fraction": args.calibration_fraction,
                "holdout_fraction": args.holdout_fraction,
                "seed": args.seed,
                "by": args.split_by,
                "min_tokens": args.min_tokens,
                "counts": {
                    "remainder": len(remainder),
                    "calibration": len(parts["calibration"]),
                    "holdout": len(parts["holdout"]),
                },
            },
        }
    )
    (out / EXPORT_RECORD_NAME).write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"exported to {out}, torch/onnx divergence {divergence:.3e}")
    print(f"  {len(record['unreachable_category_ids'])} taxonomy categories unreachable")
    print(f"next: einvoice tier3 build --export {out} --out models/tier3/<name>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
