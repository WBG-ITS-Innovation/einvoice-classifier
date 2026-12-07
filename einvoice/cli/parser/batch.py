from __future__ import annotations

import argparse

from einvoice.cascade import CacheMode
from einvoice.cli.common import _env_default
from einvoice.cli.parser.shared import _confidence_range, add_strict_unknown_value


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    batch = sub.add_parser(
        "classify-batch",
        help="run a file of items through the cascade using stub classifiers",
    )
    batch.add_argument("--input", required=True, help="input CSV or JSONL")
    batch.add_argument("--output", required=True, help="output CSV or JSONL")
    batch.add_argument("--taxonomy", default=_env_default("EINVOICE_TAXONOMY"))
    batch.add_argument("--policy", default=_env_default("EINVOICE_POLICY"))
    batch.add_argument("--limit", type=int, default=None)
    batch.add_argument(
        "--normalization",
        default=_env_default("EINVOICE_NORMALIZATION"),
        help="cache-key normalization; a change starts the cache cold for the new one",
    )
    batch.add_argument(
        "--cache-mode",
        default=_env_default("EINVOICE_CACHE_MODE"),
        choices=[mode.value for mode in CacheMode],
        help="which halves of the cache are live; 'off' classifies every item, "
        "'write_only' refreshes entries without serving them",
    )
    batch.add_argument("--description-column", default=None)
    batch.add_argument("--value-column", default=None)
    for tier in (1, 2, 3):
        batch.add_argument(
            f"--tier{tier}-confidence",
            type=_confidence_range,
            default=(0.0, 1.0),
            metavar="LO,HI",
            help=f"confidence range for the tier-{tier} stub",
        )
    batch.add_argument(
        "--no-tier3",
        action="store_true",
        help="omit tier 3, so escalating items land in AWAITING_TIER3 as they "
        "would in production, for the tier-3 job to drain later",
    )
    batch.add_argument(
        "--tier1-model",
        default=_env_default("EINVOICE_TIER1_MODEL"),
        help="path to a tier-1 model bundle; omitted runs the placeholder classifier",
    )
    batch.add_argument(
        "--tier2-index",
        default=None,
        help="path to a tier-2 index directory; defaults to EINVOICE_TIER2_INDEX, "
        "and unset either way runs the placeholder classifier",
    )
    batch.add_argument(
        "--embedding-model",
        default=_env_default("EINVOICE_EMBEDDING_MODEL"),
        help="path to the embedding artifact the index was built against; "
        "required with --tier2-index",
    )
    batch.add_argument("--no-tier2", action="store_true", help="run tier 1 alone, with no tier 2")
    batch.add_argument(
        "--tier3-model",
        default=None,
        help="path to a tier-3 model directory; defaults to EINVOICE_TIER3_MODEL, "
        "and unset either way runs the placeholder classifier",
    )
    batch.add_argument(
        "--intake-rules",
        default=_env_default("EINVOICE_INTAKE_RULES"),
        help="intake rules file labelling template families before the cache; "
        "omitted runs no rules",
    )
    add_strict_unknown_value(batch)
    batch.add_argument("--seed", type=int, default=0)
