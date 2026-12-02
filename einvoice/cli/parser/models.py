from __future__ import annotations

import argparse

from einvoice.cascade import CacheMode
from einvoice.cli.common import _env_default
from einvoice.cli.parser.shared import add_dsn, add_lock_timeout, add_strict_unknown_value
from einvoice.corpus import LABEL_KINDS, MIN_TOKENS
from einvoice.indexes import DEFAULT_TOP_N


def _add_tier2(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    tier2_parser = sub.add_parser("tier2", help="build and evaluate the tier-2 index")
    tier2_sub = tier2_parser.add_subparsers(dest="subcommand", required=True)

    tier2_build = tier2_sub.add_parser(
        "build", help="encode a labeled corpus into a versioned index"
    )
    tier2_build.add_argument("--corpus", required=True)
    tier2_build.add_argument("--out", required=True)
    tier2_build.add_argument(
        "--embedding-model", default=_env_default("EINVOICE_EMBEDDING_MODEL"), required=False
    )
    tier2_build.add_argument("--taxonomy", default=_env_default("EINVOICE_TAXONOMY"))
    tier2_build.add_argument("--normalization", default=_env_default("EINVOICE_NORMALIZATION"))
    tier2_build.add_argument("--description-column", default="description")
    tier2_build.add_argument("--category-column", default="category")
    tier2_build.add_argument("--label-kind", default="id", choices=list(LABEL_KINDS))
    tier2_build.add_argument(
        "--max-per-category",
        type=int,
        default=500,
        help="cap on examples indexed per category; the corpus is far larger "
        "than an index needs and a cap keeps the encode bounded; 0 means no "
        "cap rather than a cap of zero",
    )
    tier2_build.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    tier2_build.add_argument("--calibration-fraction", type=float, default=0.10)
    tier2_build.add_argument("--holdout-fraction", type=float, default=0.10)
    tier2_build.add_argument("--name", default="tier2.index")
    tier2_build.add_argument("--seed", type=int, default=0)

    tier2_evaluate = tier2_sub.add_parser(
        "evaluate", help="measure an index, and what it adds over tier 1 alone"
    )
    tier2_evaluate.add_argument("--index", required=True)
    tier2_evaluate.add_argument(
        "--embedding-model", default=_env_default("EINVOICE_EMBEDDING_MODEL")
    )
    tier2_evaluate.add_argument(
        "--corpus",
        default=None,
        help="a labeled file to evaluate against; omitted, the index's own "
        "held-out slice is used. A promotion gate must pass one, so two index "
        "versions are compared on the same rows",
    )
    tier2_evaluate.add_argument("--description-column", default="description")
    tier2_evaluate.add_argument("--category-column", default="category")
    tier2_evaluate.add_argument("--label-kind", default="id", choices=list(LABEL_KINDS))
    tier2_evaluate.add_argument("--taxonomy", default=_env_default("EINVOICE_TAXONOMY"))
    tier2_evaluate.add_argument("--policy", default=_env_default("EINVOICE_POLICY"))
    tier2_evaluate.add_argument("--normalization", default=_env_default("EINVOICE_NORMALIZATION"))
    tier2_evaluate.add_argument("--tier1-model", default=_env_default("EINVOICE_TIER1_MODEL"))
    tier2_evaluate.add_argument("--json", default=None, help="write the report to this path")


def _add_tier3(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    tier3_parser = sub.add_parser("tier3", help="build, evaluate and run the tier-3 classifier")
    tier3_sub = tier3_parser.add_subparsers(dest="subcommand", required=True)

    tier3_build = tier3_sub.add_parser(
        "build", help="calibrate a staged export into a versioned tier-3 model"
    )
    tier3_build.add_argument("--export", required=True)
    tier3_build.add_argument("--out", required=True)
    tier3_build.add_argument("--taxonomy", default=_env_default("EINVOICE_TAXONOMY"))
    tier3_build.add_argument("--normalization", default=_env_default("EINVOICE_NORMALIZATION"))
    tier3_build.add_argument("--name", default="tier3.model")

    tier3_evaluate = tier3_sub.add_parser(
        "evaluate", help="measure a tier-3 model, and what it adds over tiers 1 and 2"
    )
    tier3_evaluate.add_argument("--model", required=True)
    tier3_evaluate.add_argument(
        "--corpus",
        default=None,
        help="a labeled file to evaluate against; omitted, the model's own "
        "held-out slice is used. Must not be the corpus the model was trained "
        "on: every row of that file other than the holdout and calibration "
        "slices is training data",
    )
    tier3_evaluate.add_argument("--description-column", default="description")
    tier3_evaluate.add_argument("--category-column", default="category")
    tier3_evaluate.add_argument("--label-kind", default="id", choices=list(LABEL_KINDS))
    tier3_evaluate.add_argument(
        "--min-tokens",
        type=int,
        default=MIN_TOKENS,
        help="leave out a corpus row whose cleaned text has fewer words than this",
    )
    tier3_evaluate.add_argument(
        "--allow-uncategorised",
        action="store_true",
        help="leave out a corpus row with no category, and report how many such "
        "rows the model answers at the tau3 of the policy's unknown_value_band (0.50 with no "
        "--policy), instead of refusing the file",
    )
    tier3_evaluate.add_argument("--taxonomy", default=_env_default("EINVOICE_TAXONOMY"))
    tier3_evaluate.add_argument("--policy", default=_env_default("EINVOICE_POLICY"))
    tier3_evaluate.add_argument("--normalization", default=_env_default("EINVOICE_NORMALIZATION"))
    tier3_evaluate.add_argument("--tier1-model", default=_env_default("EINVOICE_TIER1_MODEL"))
    tier3_evaluate.add_argument("--tier2-index", default=_env_default("EINVOICE_TIER2_INDEX"))
    tier3_evaluate.add_argument(
        "--embedding-model", default=_env_default("EINVOICE_EMBEDDING_MODEL")
    )
    tier3_evaluate.add_argument("--json", default=None, help="write the report to this path")

    tier3_run = tier3_sub.add_parser(
        "run", help="drain AWAITING_TIER3 highest-value-first through a trained tier-3 model"
    )
    add_dsn(tier3_run)
    tier3_run.add_argument("--taxonomy", default=_env_default("EINVOICE_TAXONOMY"))
    tier3_run.add_argument("--policy", default=_env_default("EINVOICE_POLICY"))
    tier3_run.add_argument(
        "--normalization",
        default=_env_default("EINVOICE_NORMALIZATION"),
        help="cache-key normalization; a change starts the cache cold for the new one",
    )
    tier3_run.add_argument(
        "--cache-mode",
        default=_env_default("EINVOICE_CACHE_MODE"),
        choices=[mode.value for mode in CacheMode],
        help="which halves of the cache are live; 'off' classifies every item, "
        "'write_only' refreshes entries without serving them",
    )
    tier3_run.add_argument(
        "--tier3-model",
        default=None,
        help="path to a tier-3 model directory; defaults to EINVOICE_TIER3_MODEL",
    )
    tier3_run.add_argument(
        "--limit", type=int, default=5000, help="maximum items claimed across the whole pass"
    )
    tier3_run.add_argument(
        "--batch-size", type=int, default=200, help="items claimed per store round trip"
    )
    tier3_run.add_argument(
        "--deadline-seconds",
        type=float,
        default=None,
        help="stop claiming once this many seconds have elapsed; omitted runs until drained",
    )
    add_strict_unknown_value(tier3_run)
    add_lock_timeout(tier3_run, what="a taxonomy promotion to finish")


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    _add_tier2(sub)
    _add_tier3(sub)
