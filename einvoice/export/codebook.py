from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from einvoice.export.columns import READR_CODES, Column
from taxonomy.schema import Taxonomy
from thresholds.schema import ThresholdPolicy

_DATA_TABLE_CLASSES = {
    "integer": "integer",
    "double": "numeric",
    "character": "character",
    "logical": "logical",
}


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(_cell(value) for value in row) + " |" for row in rows]
    return lines


def _reading_in_r(file_name: str, columns: Sequence[Column]) -> list[str]:
    readr_types = "".join(READR_CODES[c.type] for c in columns)
    classes = ", ".join(f'"{_DATA_TABLE_CLASSES[c.type]}"' for c in columns)
    return [
        "## Reading the file in R",
        "",
        "The file is UTF-8 CSV, gzip-compressed, with a header row and `\\n` line endings.",
        "Every text value is quoted, so commas, quotes and line breaks inside a description are safe.",
        "A missing value is an empty, unquoted field.",
        "Read it with the column types below rather than letting R guess them, and keep spaces: "
        "many descriptions start or end with spaces that are part of what was written.",
        "",
        "```r",
        "library(readr)",
        "predictions <- read_csv(",
        f'  "{file_name}",',
        f'  col_types = "{readr_types}",',
        '  na = "",',
        "  trim_ws = FALSE",
        ")",
        "```",
        "",
        "With data.table, which needs the R.utils package to read a `.gz` file:",
        "",
        "```r",
        "library(data.table)",
        "predictions <- fread(",
        f'  "{file_name}",',
        f"  colClasses = c({classes}),",
        '  na.strings = "",',
        "  strip.white = FALSE,",
        '  encoding = "UTF-8"',
        ")",
        "```",
        "",
    ]


_STAGES = [
    "## How the system classifies a line",
    "",
    "Each line passes through a fixed sequence of stages, and the first stage that is sure "
    "enough decides it.",
    "",
    "1. **Preprocessing.** The text is cleaned into `description_normalized`, the form two "
    "differently written lines must share to count as the same text.",
    "The column `normalization` names the procedure; `canonical-v1` lower-cases the "
    "text, removes accents and punctuation, and drops numbers that stand alone, so "
    "`CAFE 2 LB` and `Café 3 lb` read the same.",
    "Every later stage reads this form, not the original.",
    "2. **Numeric lines.** A line whose cleaned text is only digits cannot be classified and "
    "ends as `numeric_only`.",
    "3. **Intake rules.** Hand-written rules recognise recurring line shapes.",
    "A rule either assigns a category, with confidence 1, or ends the line as `out_of_scope`, "
    "meaning it is not a good or a service (a person's name, a payment reference).",
    "4. **The cache.** When an earlier line with the same cleaned text was decided by a model, "
    "and that answer is strong enough for this line's value band, the answer is reused.",
    "5. **Tier 1**, a fast linear text classifier, then **tier 3**, a fine-tuned transformer "
    "model.",
    "Each proposes categories with a confidence, and decides the line only when its "
    "confidence reaches its threshold for the line's value band.",
    "6. A line no stage decided is `low_confidence`: in production it goes to a person for "
    "review, carrying the models' suggestions.",
    "It is not a wrong answer; it is the system declining to answer.",
    "",
    "There is no tier 2 in this file: the threshold policy in use does not run it.",
    "",
]


def _thresholds(policy: ThresholdPolicy) -> list[str]:
    rows = [
        (
            band.band_id,
            band.min_value,
            "" if band.max_value is None else band.max_value,
            band.tau1,
            band.tau3,
        )
        for band in policy.sorted_bands()
    ]
    lines = [
        "## Confidence and thresholds",
        "",
        "A confidence is the model's calibrated probability that its category is right: among "
        "many lines given 0.8, about 80% should be right.",
        "Tier 1's and tier 3's confidences are calibrated separately, so compare each only with "
        "its own threshold.",
        "A threshold is set per value band, higher where a mistake costs more, from the lowest "
        "confidence at which the model met the band's precision target on the gold set.",
        "A threshold of 1.0 means no confidence met the target, so that tier practically never "
        "decides in that band and only suggests.",
        f"Lines without an amount, which is every line of the consumption corpus, use the "
        f"`{policy.unknown_value_band}` band.",
        "",
        *_table(
            ["band", "from (currency units)", "below", "tier 1 threshold", "tier 3 threshold"],
            rows,
        ),
        "",
    ]
    if policy.description:
        lines += [
            "How the thresholds were measured, as the policy records it:",
            "",
            f"> {policy.description}",
            "",
        ]
    return lines


_TRACE = [
    "## As decided, and the full trace",
    "",
    "In production a line stops at the first stage that decides it, so a line tier 1 decided "
    "has no tier-3 answer.",
    "A full-trace export also asks every model about every line that reached the models, "
    "after the decision was made, so the two tiers can be compared on the same lines.",
    "Those extra answers are marked `trace` in the `tierN_scored` columns.",
    "They never change `final_category`, `decided_by` or `status`, which always describe "
    "what the system actually decided.",
    "",
]


_LIMITS = [
    "## What the file can and cannot tell you",
    "",
    "- **One row per distinct description, not per invoice line.** The consumption corpus "
    "holds each distinct text once, with no counts, so shares in this file are shares of "
    "distinct texts, not of transactions or of value.",
    "- **No amounts, dates or issuers.** The source carries only the description, so every "
    "line falls in one value band and nothing can be grouped by time or seller.",
    "- **The cache share is a floor.** On real traffic the same text arrives many times, so "
    "the cache would serve far more lines than here.",
    "- **Many lines are not goods or services.** Names, references and similar text are "
    "common; intake rules end part of them `out_of_scope`, and the models, which always "
    "propose a category, may give the rest one, usually with low confidence.",
    "- **Accuracy is measured on a small gold set.** About three thousand lines were labelled "
    "by people; the gold file in this delivery lets you measure accuracy per tier, band and "
    "category yourself, and only its `test` half was never used to set a threshold.",
    "- **A confidence describes many lines, not one.** A single line at 0.9 can be wrong.",
    "",
]


def render_codebook(
    manifest: Mapping[str, Any],
    *,
    columns: Sequence[Column],
    taxonomy: Taxonomy,
    policy: ThresholdPolicy,
    file_name: str,
    title: str,
) -> str:
    parameters = manifest["parameters"]
    lines = [
        f"# {title}",
        "",
        "This file holds the classification system's answer for every line of its input, "
        "with what each stage of the system said about it.",
        f"It has {manifest['rows']:,} rows, one per line, and {len(columns)} columns.",
        f"`manifest.json` beside it records the versions, the counts and the checksum of "
        f"`{file_name}`.",
        "",
        *_reading_in_r(file_name, columns),
        *_STAGES,
        *_thresholds(policy),
        *_TRACE,
        "## Columns",
        "",
        *_table(["column", "type", "meaning"], [(c.name, c.type, c.meaning) for c in columns]),
        "",
        "## Lines by status and by deciding stage",
        "",
        *_table(["status", "rows"], sorted(manifest["by_status"].items())),
        "",
        *_table(["decided_by", "rows"], sorted(manifest["by_decided_by"].items())),
        "",
        "## Categories",
        "",
        f"Taxonomy version `{taxonomy.version}`, {len(taxonomy.categories)} categories.",
        "",
        *_table(["category", "name"], [(c.id, c.name) for c in taxonomy.categories]),
        "",
        *_LIMITS,
        "## Versions and how to reproduce the file",
        "",
        f"Run `{manifest['run_id']}`, code commit `{manifest.get('code_commit') or 'unknown'}`.",
        "The command and every setting it ran with:",
        "",
        "```json",
        json.dumps(parameters, indent=2, sort_keys=True, ensure_ascii=False),
        "```",
        "",
    ]
    return "\n".join(lines)
