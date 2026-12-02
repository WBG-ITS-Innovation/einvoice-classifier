from __future__ import annotations

import argparse

from einvoice.cascade import CacheMode
from einvoice.cli.common import _env_default
from einvoice.cli.parser.shared import _confidence_range, _positive_int, add_strict_unknown_value
from einvoice.export.run import DEFAULT_PART_ROWS
from einvoice.export.trace import Mode


def _fraction(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number in (0, 1], got {raw!r}") from None
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(f"expected a number in (0, 1], got {raw!r}")
    return value


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    export = sub.add_parser("export", help="write the cascade's answers to a delivery file")
    export_sub = export.add_subparsers(dest="subcommand", required=True)
    predictions = export_sub.add_parser(
        "predictions",
        help="classify a corpus or the gold set and write every stage's answer per line, "
        "resumable after a stop",
    )
    source = predictions.add_mutually_exclusive_group(required=True)
    source.add_argument("--corpus", help="the consumption extract, one description per record")
    source.add_argument("--gold", help="a gold-set JSONL with description and category")
    predictions.add_argument("--gold-split", help="the gold set's tune/test split JSON")
    predictions.add_argument(
        "--out", required=True, help="a new directory, or the one a stopped run left"
    )
    predictions.add_argument("--name", default="predictions", help="the data file's stem")
    predictions.add_argument(
        "--mode",
        default=Mode.AS_DECIDED.value,
        choices=[mode.value for mode in Mode],
        help="'full-trace' also asks every tier about every line that reaches the tiers",
    )
    predictions.add_argument("--sample-fraction", type=_fraction, default=None)
    predictions.add_argument("--sample-seed", type=int, default=None)
    predictions.add_argument("--limit", type=_positive_int, default=None)
    predictions.add_argument("--part-rows", type=_positive_int, default=DEFAULT_PART_ROWS)
    predictions.add_argument(
        "--workers",
        type=_positive_int,
        default=1,
        help="processes scoring in parallel; the files do not depend on it",
    )
    predictions.add_argument(
        "--worker-threads",
        type=_positive_int,
        default=None,
        help="ONNX threads per worker process; defaults to the cores divided by --workers",
    )
    predictions.add_argument("--taxonomy", default=_env_default("EINVOICE_TAXONOMY"))
    predictions.add_argument("--policy", default=_env_default("EINVOICE_POLICY"))
    predictions.add_argument("--normalization", default=_env_default("EINVOICE_NORMALIZATION"))
    predictions.add_argument(
        "--cache-mode",
        default=_env_default("EINVOICE_CACHE_MODE"),
        choices=[mode.value for mode in CacheMode],
    )
    predictions.add_argument("--intake-rules", default=_env_default("EINVOICE_INTAKE_RULES"))
    predictions.add_argument("--tier1-model", default=_env_default("EINVOICE_TIER1_MODEL"))
    predictions.add_argument("--tier3-model", default=None)
    predictions.add_argument("--no-tier3", action="store_true")
    predictions.add_argument(
        "--stub-tiers",
        action="store_true",
        help="allow placeholder classifiers for a tier left without a model, for a "
        "rehearsal; never for a delivery",
    )
    for tier in (1, 3):
        predictions.add_argument(
            f"--tier{tier}-confidence",
            type=_confidence_range,
            default=(0.0, 1.0),
            metavar="LO,HI",
            help=f"confidence range for the tier-{tier} placeholder, with --stub-tiers",
        )
    add_strict_unknown_value(predictions)
    predictions.add_argument("--seed", type=int, default=0)
