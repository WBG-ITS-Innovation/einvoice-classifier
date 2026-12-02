from __future__ import annotations

import argparse

from einvoice.cli.parser.shared import _positive_int, add_dsn
from einvoice.types import REVIEWER_OUT_OF_SCOPE_REASONS


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    review_parser = sub.add_parser("review", help="record and harvest human corrections")
    review_sub = review_parser.add_subparsers(dest="subcommand", required=True)
    review_submit = review_sub.add_parser(
        "submit",
        help="record a reviewer's category, or an out-of-scope ruling, for a low-confidence item",
    )
    add_dsn(review_submit)
    review_submit.add_argument("--invoice-id", required=True)
    review_submit.add_argument("--line-no", type=int, required=True)
    review_submit.add_argument("--category", default=None, help="the category the item belongs to")
    review_submit.add_argument(
        "--out-of-scope",
        default=None,
        metavar="REASON",
        help=(
            "rule a LOW_CONFIDENCE item not a good or a service instead of giving a category: "
            f"{' or '.join(REVIEWER_OUT_OF_SCOPE_REASONS)}; never copied into the training corpus"
        ),
    )
    review_submit.add_argument("--note", default=None)

    review_export = review_sub.add_parser(
        "export",
        help=(
            "write the low-confidence lines awaiting review to an .xlsx sheet, highest value "
            "first, each decision pre-filled with the tier-3 suggestion"
        ),
    )
    add_dsn(review_export)
    review_export.add_argument("--out", required=True, help="the .xlsx file to write")
    review_export.add_argument(
        "--limit", type=_positive_int, default=500, help="maximum lines written to the sheet"
    )
    review_export.add_argument(
        "--band",
        action="append",
        default=None,
        metavar="BAND",
        help="keep only lines decided under this threshold band; repeat for several",
    )

    review_import = review_sub.add_parser(
        "import",
        help="record every decision in a sheet written by review export, refusing rows one by one",
    )
    add_dsn(review_import)
    review_import.add_argument("--file", required=True, help="the .xlsx sheet a reviewer filled in")

    review_harvest = review_sub.add_parser(
        "harvest", help="copy reviewed items into the training corpus"
    )
    add_dsn(review_harvest)
    review_harvest.add_argument(
        "--limit", type=int, default=1000, help="maximum reviewed items harvested in one pass"
    )
