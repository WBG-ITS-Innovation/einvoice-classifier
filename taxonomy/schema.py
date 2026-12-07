from __future__ import annotations

import os
from dataclasses import dataclass, field

import yaml

ABSTAINED = "__abstained__"
RESERVED_IDS = (ABSTAINED,)


@dataclass(frozen=True)
class Category:
    id: str
    name: str
    description: str
    parent_id: str | None = None
    source_code: int | None = None


@dataclass(frozen=True)
class Taxonomy:
    version: str
    categories: list[Category] = field(default_factory=list)

    def by_id(self) -> dict[str, Category]:
        return {c.id: c for c in self.categories}


def load_taxonomy(path: str | os.PathLike[str]) -> Taxonomy:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    categories = [
        Category(
            id=entry["id"],
            name=entry["name"],
            description=entry["description"],
            parent_id=entry.get("parent_id"),
            source_code=entry.get("source_code"),
        )
        for entry in raw["categories"]
    ]
    return Taxonomy(version=raw["version"], categories=categories)


def validate_taxonomy(taxonomy: Taxonomy) -> list[str]:
    errors, seen_ids = _identity_errors(taxonomy.categories)
    errors.extend(_parent_errors(taxonomy.categories, seen_ids))
    errors.extend(_cycle_errors(taxonomy))
    return errors


def _identity_errors(categories: list[Category]) -> tuple[list[str], set[str]]:
    errors: list[str] = []
    seen_ids: set[str] = set()
    for category in categories:
        if category.id in RESERVED_IDS:
            errors.append(f"reserved category id: {category.id}")
        if category.id in seen_ids:
            errors.append(f"duplicate category id: {category.id}")
        seen_ids.add(category.id)
        if not category.description or not category.description.strip():
            errors.append(f"empty description: {category.id}")
    return errors, seen_ids


def _parent_errors(categories: list[Category], seen_ids: set[str]) -> list[str]:
    errors: list[str] = []
    for category in categories:
        if category.parent_id is None:
            continue
        if category.parent_id == category.id:
            errors.append(f"self-referential parent: {category.id}")
        elif category.parent_id not in seen_ids:
            errors.append(
                f"unresolved parent_id '{category.parent_id}' on category '{category.id}'"
            )
    return errors


def _cycle_errors(taxonomy: Taxonomy) -> list[str]:
    by_id = taxonomy.by_id()
    return [
        f"cycle detected involving category: {category.id}"
        for category in taxonomy.categories
        if _reaches_itself(category, by_id)
    ]


def _reaches_itself(category: Category, by_id: dict[str, Category]) -> bool:
    visited = {category.id}
    current: Category | None = category
    while current is not None and current.parent_id is not None:
        if current.parent_id in visited:
            return True
        visited.add(current.parent_id)
        current = by_id.get(current.parent_id)
    return False
