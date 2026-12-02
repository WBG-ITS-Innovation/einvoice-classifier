from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from einvoice.types import INTAKE_RULE_SOURCE
from preprocessor.canonical import fold
from profiles.pack import current_pack
from taxonomy.schema import Taxonomy


def pack_intake_rules() -> Path:
    path = current_pack().intake_rules
    if path is None:
        raise ValueError("the country pack names no intake_rules file")
    return path


NOT_GOODS_OR_SERVICES = "not_goods_or_services"
INSUFFICIENT_INFORMATION = "insufficient_information"
OUT_OF_SCOPE_REASONS: tuple[str, ...] = (NOT_GOODS_OR_SERVICES, INSUFFICIENT_INFORMATION)


class IntakeRulesError(ValueError): ...


@dataclass(frozen=True)
class IntakePattern:
    name: str
    pattern: re.Pattern
    category: str | None
    reason: str | None


@dataclass(frozen=True)
class IntakeMatch:
    rule: str
    category: str | None
    reason: str | None = None


@dataclass(frozen=True)
class IntakeRules:
    version: str
    taxonomy_version: str
    patterns: tuple[IntakePattern, ...] = ()

    @property
    def lineage(self) -> str:
        return self.version

    def match(self, raw_description: str) -> IntakeMatch | None:
        folded = fold(raw_description).strip()
        for p in self.patterns:
            if p.pattern.search(folded):
                return IntakeMatch(p.name, p.category, p.reason)
        return None


def parse_intake_rules(raw, *, taxonomy: Taxonomy, source: str = "intake rules") -> IntakeRules:
    if not isinstance(raw, Mapping):
        raise IntakeRulesError(f"{source} is not a mapping")
    if "families" in raw:
        raise IntakeRulesError(
            f"{source} has a 'families' section, which the matcher no longer reads; "
            "write each family as a pattern at the head of 'patterns'"
        )
    for key in ("version", "taxonomy_version", "patterns"):
        if key not in raw:
            raise IntakeRulesError(f"{source} is missing '{key}'")

    version = str(raw["version"])
    taxonomy_version = str(raw["taxonomy_version"])

    if taxonomy_version != taxonomy.version:
        raise IntakeRulesError(
            f"{source} {version} were written against taxonomy {taxonomy_version}, "
            f"and this run labels against {taxonomy.version}"
        )

    patterns = _parse_patterns(raw["patterns"], taxonomy, source)
    if not patterns:
        raise IntakeRulesError(
            f"{source}: 'patterns' names no pattern; leave the rules unconfigured instead"
        )

    return IntakeRules(version=version, taxonomy_version=taxonomy_version, patterns=patterns)


def _parse_patterns(raw, taxonomy: Taxonomy, source: str) -> tuple[IntakePattern, ...]:
    if not isinstance(raw, list):
        raise IntakeRulesError(f"{source}: 'patterns' is not a list")
    patterns: list[IntakePattern] = []
    names: set[str] = set()
    for index, entry in enumerate(raw):
        pattern = _parse_pattern(index, entry, names, taxonomy, source)
        names.add(pattern.name)
        patterns.append(pattern)
    return tuple(patterns)


def _parse_pattern(
    index: int, entry, names: set[str], taxonomy: Taxonomy, source: str
) -> IntakePattern:
    if not isinstance(entry, Mapping):
        raise IntakeRulesError(f"{source}: pattern {index} is not a mapping")
    for key in ("name", "match"):
        if key not in entry:
            raise IntakeRulesError(f"{source}: pattern {index} is missing '{key}'")
    name = str(entry["name"])
    if name in names:
        raise IntakeRulesError(f"{source}: duplicate pattern name {name!r}")
    category = entry.get("category")
    reason = entry.get("out_of_scope")
    _check_outcome(name, category, reason, taxonomy, source)
    try:
        compiled = re.compile(str(entry["match"]))
    except re.error as e:
        raise IntakeRulesError(f"{source}: pattern {name!r} does not compile: {e}") from None
    return IntakePattern(
        name=name,
        pattern=compiled,
        category=None if category is None else str(category),
        reason=None if reason is None else str(reason),
    )


def _check_outcome(name: str, category, reason, taxonomy: Taxonomy, source: str) -> None:
    if (category is None) == (reason is None):
        raise IntakeRulesError(
            f"{source}: pattern {name!r} must set exactly one of 'category' and 'out_of_scope'"
        )
    if category is not None and category not in taxonomy.by_id():
        raise IntakeRulesError(
            f"{source}: pattern {name!r} maps to {category!r}, "
            f"which taxonomy {taxonomy.version} does not have"
        )
    if reason is not None and reason not in OUT_OF_SCOPE_REASONS:
        raise IntakeRulesError(
            f"{source}: pattern {name!r} has unknown out-of-scope reason {reason!r}; "
            f"expected one of {', '.join(OUT_OF_SCOPE_REASONS)}"
        )


def load_intake_rules(path, *, taxonomy: Taxonomy) -> IntakeRules:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise IntakeRulesError(f"intake rules file not found: {path}") from None
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise IntakeRulesError(f"intake rules {path} is not valid YAML: {e}") from None
    return parse_intake_rules(raw, taxonomy=taxonomy, source=f"intake rules {path}")


__all__ = [
    "INSUFFICIENT_INFORMATION",
    "INTAKE_RULE_SOURCE",
    "NOT_GOODS_OR_SERVICES",
    "OUT_OF_SCOPE_REASONS",
    "IntakeMatch",
    "IntakePattern",
    "IntakeRules",
    "IntakeRulesError",
    "load_intake_rules",
    "pack_intake_rules",
    "parse_intake_rules",
]
