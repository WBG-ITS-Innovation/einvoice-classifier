from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class CategoryAgreement:
    precision: float
    recall: float
    support: int


@dataclass(frozen=True)
class AgreementReport:
    overall: float
    agreed: int
    disagreed: int
    abstained: int
    attempted: float = field(default=0.0)
    per_category: Mapping[str, CategoryAgreement] = field(default_factory=dict)


def compare(predicted: Mapping[str, str | None], gold: Mapping[str, str | None]) -> AgreementReport:
    if not predicted:
        raise ValueError("no items to compare")
    missing = set(predicted) - set(gold)
    if missing:
        raise ValueError(
            f"{len(missing)} predicted keys are not in the gold set, first {sorted(missing)[0]!r}"
        )

    agreed = disagreed = abstained = 0
    hits: dict[str, int] = defaultdict(int)
    called: dict[str, int] = defaultdict(int)
    support: dict[str, int] = defaultdict(int)

    for key, prediction in predicted.items():
        truth = gold[key]
        if truth is not None:
            support[truth] += 1
        if prediction is not None:
            called[prediction] += 1
        if prediction == truth:
            agreed += 1
            if truth is not None:
                hits[truth] += 1
        elif prediction is None:
            abstained += 1
        else:
            disagreed += 1

    categories = set(called) | set(support)
    per_category = {
        category: CategoryAgreement(
            precision=hits[category] / called[category] if called[category] else 0.0,
            recall=hits[category] / support[category] if support[category] else 0.0,
            support=support[category],
        )
        for category in sorted(categories)
    }
    return AgreementReport(
        overall=agreed / len(predicted),
        agreed=agreed,
        disagreed=disagreed,
        abstained=abstained,
        attempted=len(predicted) / len(gold),
        per_category=per_category,
    )


def check_disjoint(corpus_keys: set[str], gold_keys: set[str]) -> None:
    overlap = corpus_keys & gold_keys
    if overlap:
        raise ValueError(
            f"{len(overlap)} gold keys appear in the corpus, "
            f"first {sorted(overlap)[0]!r}; a gold set the corpus contains "
            f"measures agreement with the labeller rather than accuracy"
        )
