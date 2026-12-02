from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from einvoice.export.columns import Traced, reaches_the_tiers
from einvoice.export.inputs import Record
from einvoice.tiers import TierSpec, score_tier, tier_context
from einvoice.types import ClassificationResult, Prediction


class Mode(StrEnum):
    AS_DECIDED = "as-decided"
    FULL_TRACE = "full-trace"


def trace(
    records: Sequence[Record],
    results: Sequence[ClassificationResult],
    tiers: Sequence[TierSpec],
    mode: Mode,
) -> list[Traced]:
    shadows: list[dict[str, list[Prediction] | BaseException]] = [{} for _ in results]
    if mode is Mode.FULL_TRACE:
        for spec in tiers:
            _shadow_tier(spec, results, shadows)
    return [
        Traced(record=record, result=result, shadow=shadow)
        for record, result, shadow in zip(records, results, shadows)
    ]


def _shadow_tier(
    spec: TierSpec,
    results: Sequence[ClassificationResult],
    shadows: list[dict[str, list[Prediction] | BaseException]],
) -> None:
    wanted = [
        index
        for index, result in enumerate(results)
        if reaches_the_tiers(result) and spec.name not in result.tier_predictions
    ]
    if not wanted:
        return
    batch = []
    for index in wanted:
        result = results[index]
        known = {
            **result.tier_predictions,
            **{
                tier: answer
                for tier, answer in shadows[index].items()
                if not isinstance(answer, BaseException)
            },
        }
        batch.append((result.normalized or "", tier_context(spec, result.item, known)))
    for index, answer in zip(wanted, score_tier(spec, batch)):
        shadows[index][spec.name] = answer
