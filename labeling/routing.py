from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from functools import cache

from einvoice.intake import (
    NOT_GOODS_OR_SERVICES,
    IntakeRules,
    load_intake_rules,
    pack_intake_rules,
)
from labeling.keys import KeyedItem
from profiles.pack import current_pack
from taxonomy.schema import load_taxonomy

INTAKE_RULE_PREFIX = "intake-"

_MONTHS = "enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre"

_CODE_TOKEN = r"(?:[a-z]{0,4}\d)+[a-z]{0,4}"  # noqa: S105 - a code-shaped token pattern, not a secret


class Outcome(StrEnum):
    RESOLVED = "resolved"
    OUT_OF_SCOPE = "out_of_scope"
    PASS_THROUGH = "pass_through"  # noqa: S105 - an outcome name, not a secret


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern
    outcome: Outcome
    category: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class Routed:
    outcome: Outcome
    category: str | None = None
    rule: str | None = None
    reason: str | None = None


RULES: tuple[Rule, ...] = (
    Rule(
        "credit-note",
        re.compile(r"\bnotas? (de )?credito\b"),
        Outcome.OUT_OF_SCOPE,
        reason=NOT_GOODS_OR_SERVICES,
    ),
    Rule(
        "early-payment-discount",
        re.compile(r"\bdescuentos?\b"),
        Outcome.OUT_OF_SCOPE,
        reason=NOT_GOODS_OR_SERVICES,
    ),
    Rule(
        "code-only",
        re.compile(rf"^{_CODE_TOKEN}(?: {_CODE_TOKEN})*$"),
        Outcome.OUT_OF_SCOPE,
        reason=NOT_GOODS_OR_SERVICES,
    ),
)


@cache
def default_intake_rules() -> IntakeRules:
    return load_intake_rules(pack_intake_rules(), taxonomy=load_taxonomy(current_pack().taxonomy))


def route(item: KeyedItem, intake: IntakeRules | None = None) -> Routed:
    rules = intake if intake is not None else default_intake_rules()
    match = rules.match(item.representative)
    if match is not None:
        rule = INTAKE_RULE_PREFIX + match.rule
        if match.category is None:
            return Routed(Outcome.OUT_OF_SCOPE, None, rule, match.reason)
        return Routed(Outcome.RESOLVED, match.category, rule)
    if not item.key:
        return Routed(
            Outcome.OUT_OF_SCOPE, rule="empty-after-normalization", reason=NOT_GOODS_OR_SERVICES
        )
    for rule in RULES:
        if rule.pattern.search(item.key):
            return Routed(rule.outcome, rule.category, rule.name, rule.reason)
    return Routed(Outcome.PASS_THROUGH)
