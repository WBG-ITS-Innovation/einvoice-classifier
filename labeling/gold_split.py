from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from einvoice.intake import IntakeRules
from labeling.keys import KeyedItem
from labeling.routing import Outcome, route


@dataclass(frozen=True)
class RuleCheck:
    key: str
    description: str
    rule: str
    ruled: str | None
    gold: str | None
    agrees: bool
    ruled_reason: str | None = None
    gold_reason: str | None = None


@dataclass(frozen=True)
class GoldSplit:
    rule_checks: tuple[RuleCheck, ...]
    model_gold: dict[str, str | None]


def split_gold(rows: Iterable[dict], intake: IntakeRules | None = None) -> GoldSplit:
    checks: list[RuleCheck] = []
    model_gold: dict[str, str | None] = {}
    for row in rows:
        routed = route(KeyedItem(row["key"], row["description"], 1), intake)
        if routed.outcome == Outcome.PASS_THROUGH:
            model_gold[row["key"]] = row["category"]
            continue
        checks.append(
            RuleCheck(
                key=row["key"],
                description=row["description"],
                rule=routed.rule,
                ruled=routed.category,
                gold=row["category"],
                agrees=routed.category == row["category"],
                ruled_reason=routed.reason,
                gold_reason=row.get("reason"),
            )
        )
    return GoldSplit(tuple(checks), model_gold)
