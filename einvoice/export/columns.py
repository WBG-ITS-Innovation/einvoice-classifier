from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from einvoice.export.inputs import Record
from einvoice.intake import INTAKE_RULE_SOURCE
from einvoice.tiers import TierSpec, admissible
from einvoice.types import ABSTAINED, ClassificationResult, ItemState, Prediction

INTEGER = "integer"
DOUBLE = "double"
CHARACTER = "character"
LOGICAL = "logical"

READR_CODES = {INTEGER: "i", DOUBLE: "d", CHARACTER: "c", LOGICAL: "l"}

CASCADE = "cascade"
TRACE = "trace"
TRACE_FAILED = "trace_failed"

STATUS_BY_STATE = {
    ItemState.DONE: "decided",
    ItemState.OUT_OF_SCOPE: "out_of_scope",
    ItemState.UNCLASSIFIABLE_NUMERIC: "numeric_only",
    ItemState.LOW_CONFIDENCE: "low_confidence",
    ItemState.AWAITING_TIER3: "awaiting_tier3",
    ItemState.FAILED: "failed",
}

DECIDED_BY_SOURCE = {
    INTAKE_RULE_SOURCE: "intake_rule",
    "numeric_fallback": "numeric_rule",
    "cache": "cache",
}

UNREACHED_STATES = frozenset(
    {ItemState.OUT_OF_SCOPE, ItemState.UNCLASSIFIABLE_NUMERIC, ItemState.FAILED}
)


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    meaning: str


@dataclass(frozen=True)
class Traced:
    record: Record
    result: ClassificationResult
    shadow: Mapping[str, list[Prediction] | BaseException] = field(default_factory=dict)


@dataclass(frozen=True)
class RowContext:
    tiers: tuple[TierSpec, ...]
    names: Mapping[str, str]
    normalization: str
    intake_rules: str | None
    taxonomy_version: str
    cache_reads: bool
    run_id: str


_LEADING = (
    Column("line_id", INTEGER, "Position of the line in the input file, counting from 1."),
    Column("description", CHARACTER, "The line's text exactly as written on the invoice."),
    Column(
        "description_normalized",
        CHARACTER,
        "The text after preprocessing: the form the cache and the models read.",
    ),
    Column("normalization", CHARACTER, "Name of the preprocessing that produced it."),
    Column(
        "value_band",
        CHARACTER,
        "Value band whose thresholds applied; every line without an amount gets the "
        "policy's band for unknown values.",
    ),
    Column("policy_version", CHARACTER, "Threshold policy the bands come from."),
    Column(
        "intake_rule",
        CHARACTER,
        "Identifier of the intake rule that matched the line; empty when none did.",
    ),
    Column(
        "intake_outcome",
        CHARACTER,
        "What the matching rule did: 'category' assigned one, 'out_of_scope' ended the "
        "line as not a good or service; empty when no rule matched.",
    ),
    Column(
        "out_of_scope_reason",
        CHARACTER,
        "Why a rule ended the line out of scope; empty otherwise.",
    ),
    Column(
        "numeric_only",
        LOGICAL,
        "TRUE when the normalized text holds only digits, so it cannot be classified.",
    ),
    Column(
        "cache_hit",
        LOGICAL,
        "TRUE when the answer was reused from an earlier line with the same normalized "
        "text; FALSE when the cache was asked and had no usable answer; empty when the "
        "line never reached the cache.",
    ),
    Column(
        "cache_written_by",
        CHARACTER,
        "For a cache hit, the tier whose answer was reused.",
    ),
)


def _tier_columns(tier: str) -> tuple[Column, ...]:
    return (
        Column(f"{tier}_category", CHARACTER, f"Category id {tier} ranked first."),
        Column(f"{tier}_category_name", CHARACTER, f"Name of {tier}_category."),
        Column(
            f"{tier}_confidence",
            DOUBLE,
            f"{tier}'s calibrated confidence in its first category, from 0 to 1.",
        ),
        Column(f"{tier}_second_category", CHARACTER, f"Category id {tier} ranked second."),
        Column(f"{tier}_second_confidence", DOUBLE, f"{tier}'s confidence in its second category."),
        Column(
            f"{tier}_threshold",
            DOUBLE,
            f"The confidence {tier} needed, in this line's value band, to decide the line.",
        ),
        Column(
            f"{tier}_cleared",
            LOGICAL,
            f"TRUE when {tier}_confidence reached {tier}_threshold.",
        ),
        Column(
            f"{tier}_scored",
            CHARACTER,
            f"'cascade' when the system asked {tier} while deciding the line; 'trace' when "
            f"{tier} was asked only afterwards, for this file, and its answer changed "
            f"nothing; 'trace_failed' when that later question failed; empty when {tier} "
            "was never asked, and then every other column of this tier is empty too.",
        ),
        Column(f"{tier}_decided", LOGICAL, f"TRUE when {tier}'s answer is the final decision."),
        Column(f"{tier}_model", CHARACTER, f"Version of the {tier} model that answered."),
    )


_TRAILING = (
    Column(
        "final_category",
        CHARACTER,
        "The category the system assigned; empty when it assigned none.",
    ),
    Column("final_category_name", CHARACTER, "Name of final_category."),
    Column(
        "final_confidence",
        DOUBLE,
        "Confidence of the final decision; 1 for an intake rule.",
    ),
    Column(
        "decided_by",
        CHARACTER,
        "Which stage made the final decision: intake_rule, numeric_rule, cache, or a "
        "tier; empty when no stage did.",
    ),
    Column(
        "status",
        CHARACTER,
        "decided, out_of_scope, numeric_only, low_confidence (no stage was confident "
        "enough, so the line waits for a person), awaiting_tier3, or failed.",
    ),
    Column("error", CHARACTER, "The error a failed line raised."),
    Column(
        "gold_category",
        CHARACTER,
        "Gold set only: the category a human reviewer assigned.",
    ),
    Column("gold_category_name", CHARACTER, "Name of gold_category."),
    Column(
        "gold_out_of_scope_reason",
        CHARACTER,
        "Gold set only: the reason a reviewer gave for a line that is not a good or service.",
    ),
    Column(
        "gold_half",
        CHARACTER,
        "Gold set only: 'tune' rows set the thresholds, 'test' rows were held out to measure them.",
    ),
    Column("intake_rules", CHARACTER, "Version of the intake rules."),
    Column("taxonomy_version", CHARACTER, "Version of the category list."),
    Column(
        "run_id",
        CHARACTER,
        "Identifies the export run; manifest.json records everything it ran with.",
    ),
)


TIER_WIDTH = len(_tier_columns("tier"))


def columns(tiers: Sequence[TierSpec]) -> tuple[Column, ...]:
    middle = tuple(column for spec in tiers for column in _tier_columns(spec.name))
    return _LEADING + middle + _TRAILING


def _flag(value: bool | None) -> str | None:
    if value is None:
        return None
    return "TRUE" if value else "FALSE"


def _number(value: float | None) -> float | None:
    return None if value is None else round(float(value), 6)


def _ranked(answer: Sequence[Prediction]) -> list[Prediction]:
    return [p for p in answer if p.category != ABSTAINED]


def reaches_the_tiers(result: ClassificationResult) -> bool:
    return (
        result.state not in UNREACHED_STATES
        and result.final_source != INTAKE_RULE_SOURCE
        and result.normalized is not None
    )


def _tier_values(spec: TierSpec, traced: Traced, ctx: RowContext) -> list[object]:
    result = traced.result
    answer: list[Prediction] | BaseException
    if spec.name in result.tier_predictions:
        answer, scored = result.tier_predictions[spec.name], CASCADE
    elif spec.name in traced.shadow:
        answer = traced.shadow[spec.name]
        scored = TRACE_FAILED if isinstance(answer, BaseException) else TRACE
    else:
        return [None] * TIER_WIDTH
    threshold = spec.floor(result.thresholds) if result.thresholds is not None else None
    if isinstance(answer, BaseException):
        return [None] * 5 + [threshold, None, scored, _flag(False), spec.classifier.version]
    ranked = _ranked(answer)
    first = ranked[0] if ranked else None
    second = ranked[1] if len(ranked) > 1 else None
    cleared = admissible(answer) and threshold is not None and answer[0].confidence >= threshold
    return [
        first.category if first else None,
        ctx.names.get(first.category) if first else None,
        _number(first.confidence) if first else None,
        second.category if second else None,
        _number(second.confidence) if second else None,
        threshold,
        _flag(cleared),
        scored,
        _flag(result.final_source == spec.name),
        spec.classifier.version,
    ]


def _decided_by(result: ClassificationResult, tiers: Sequence[TierSpec]) -> str | None:
    source = result.final_source
    if source in DECIDED_BY_SOURCE:
        return DECIDED_BY_SOURCE[source]
    if any(spec.name == source for spec in tiers):
        return source
    return None


def _intake_outcome(result: ClassificationResult) -> str | None:
    if result.intake_rule is None:
        return None
    return "out_of_scope" if result.state is ItemState.OUT_OF_SCOPE else "category"


def row(traced: Traced, ctx: RowContext) -> list[object]:
    result, record = traced.result, traced.record
    reached = reaches_the_tiers(result) and ctx.cache_reads
    hit = result.final_source == "cache"
    gold = record.gold
    values: list[object] = [
        record.number,
        record.item.description,
        result.normalized,
        ctx.normalization,
        result.thresholds.band_id if result.thresholds else None,
        result.thresholds.policy_version if result.thresholds else None,
        result.intake_rule,
        _intake_outcome(result),
        result.out_of_scope_reason,
        _flag(result.state is ItemState.UNCLASSIFIABLE_NUMERIC),
        _flag(hit) if reached else None,
        result.cache_source_tier if hit else None,
    ]
    for spec in ctx.tiers:
        values.extend(_tier_values(spec, traced, ctx))
    values.extend(
        [
            result.final_category,
            ctx.names.get(result.final_category) if result.final_category else None,
            _number(result.final_confidence),
            _decided_by(result, ctx.tiers),
            STATUS_BY_STATE.get(result.state, str(result.state).lower()),
            result.error,
            gold.category if gold else None,
            ctx.names.get(gold.category) if gold and gold.category else None,
            gold.out_of_scope_reason if gold else None,
            gold.half if gold else None,
            ctx.intake_rules,
            ctx.taxonomy_version,
            ctx.run_id,
        ]
    )
    return values
