from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from einvoice.ports import Classifier
from einvoice.types import ABSTAINED, ClassificationResult, Item, Prediction
from thresholds.schema import Thresholds

if TYPE_CHECKING:
    from einvoice.cascade import Attempt

TIER1_CANDIDATES_KEY = "tier1_predictions"
TIER2_CANDIDATES_KEY = "tier2_predictions"
RAW_DESCRIPTION_KEY = "raw_description"

THRESHOLD_NAMES = ("tau1", "tau2", "tau3")


class TierUnavailable(Exception): ...


@dataclass(frozen=True)
class TierSpec:
    name: str
    classifier: Classifier
    threshold: str
    cacheable: bool = True
    receives_candidates: bool = False

    def __post_init__(self) -> None:
        if self.threshold not in THRESHOLD_NAMES:
            raise ValueError(
                f"tier {self.name!r} names unknown threshold {self.threshold!r}; "
                f"expected one of {list(THRESHOLD_NAMES)}"
            )

    def floor(self, thresholds: Thresholds) -> float:
        return getattr(thresholds, self.threshold)


def run_tiers(
    attempts: Sequence[Attempt], tiers: Sequence[TierSpec], *, deferred: bool
) -> list[ClassificationResult]:
    results: list[ClassificationResult | None] = [None] * len(attempts)
    pending = list(range(len(attempts)))

    for spec in tiers:
        if not pending:
            break
        pending = _run_tier(spec, attempts, pending, results)

    for index in pending:
        results[index] = attempts[index].exhausted(deferred=deferred)

    return results


def _run_tier(
    spec: TierSpec,
    attempts: Sequence[Attempt],
    pending: Sequence[int],
    results: list[ClassificationResult | None],
) -> list[int]:
    batch: list[tuple[str, Mapping]] = []
    contexts: dict[int, Any] = {}
    asked: list[int] = []
    for index in pending:
        try:
            contexts[index] = _context_for(spec, attempts[index])
        except Exception as exc:  # noqa: BLE001 - deliberate per-item containment
            results[index] = attempts[index].failed(exc)
            continue
        asked.append(index)
        batch.append((attempts[index].ctx.normalized, contexts[index]))

    still_pending: list[int] = []
    for index, answer in zip(asked, _answers(spec, batch)):
        if isinstance(answer, BaseException):
            results[index] = attempts[index].failed(answer)
            continue
        try:
            attempt = attempts[index]
            attempt.record_tier(spec.name, answer, spec.classifier.version)
            if admissible(answer) and answer[0].confidence >= spec.floor(attempt.ctx.thresholds):
                results[index] = attempt.accepted(
                    tier=spec.name,
                    prediction=answer[0],
                    cacheable=spec.cacheable,
                    context=contexts[index],
                    consumes_context_keys=spec.classifier.consumes_context_keys,
                )
            else:
                still_pending.append(index)
        except Exception as exc:  # noqa: BLE001 - deliberate per-item containment
            results[index] = attempts[index].failed(exc)

    return still_pending


def admissible(answer: Sequence[Prediction]) -> bool:
    return bool(answer) and answer[0].category != ABSTAINED


def _answers(
    spec: TierSpec, batch: Sequence[tuple[str, Mapping]]
) -> list[list[Prediction] | BaseException]:
    if len(batch) > 1 and spec.classifier.supports_batching:
        try:
            answers = spec.classifier.classify_batch(batch)
            _check_length(spec, len(answers), len(batch))
            return list(answers)
        except TierUnavailable:
            raise
        except Exception:  # noqa: BLE001, S110 - retried per item to attribute the failure
            pass
    return [_one_answer(spec, pair) for pair in batch]


def _one_answer(spec: TierSpec, pair: tuple[str, Mapping]) -> list[Prediction] | BaseException:
    try:
        answers = spec.classifier.classify_batch([pair])
        _check_length(spec, len(answers), 1)
        return answers[0]
    except TierUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - deliberate per-item containment
        return exc


def _check_length(spec: TierSpec, answered: int, asked: int) -> None:
    if answered != asked:
        raise ValueError(
            f"tier {spec.name!r} classifier {spec.classifier.name!r} answered "
            f"{answered} of {asked} items; classify_batch must answer every item "
            f"it is given, in order"
        )


def _context_for(spec: TierSpec, attempt: Attempt) -> dict[str, Any]:
    return tier_context(spec, attempt.ctx.item, attempt.tier_predictions)


def tier_context(
    spec: TierSpec, item: Item, tier_predictions: Mapping[str, Sequence[Prediction]]
) -> dict[str, Any]:
    context = dict(item.context)
    if spec.receives_candidates:
        context[TIER1_CANDIDATES_KEY] = list(tier_predictions.get("tier1", []))
        context[TIER2_CANDIDATES_KEY] = list(tier_predictions.get("tier2", []))
        context[RAW_DESCRIPTION_KEY] = item.description
    return context


def score_tier(
    spec: TierSpec, batch: Sequence[tuple[str, Mapping]]
) -> list[list[Prediction] | BaseException]:
    return _answers(spec, batch)


def default_tiers(
    tier1: Classifier,
    tier2: Classifier | None = None,
    tier3: Classifier | None = None,
) -> tuple[TierSpec, ...]:
    specs = [TierSpec(name="tier1", classifier=tier1, threshold="tau1")]
    if tier2 is not None:
        specs.append(TierSpec(name="tier2", classifier=tier2, threshold="tau2"))
    if tier3 is not None:
        specs.append(
            TierSpec(
                name="tier3",
                classifier=tier3,
                threshold="tau3",
                receives_candidates=True,
            )
        )
    return tuple(specs)
