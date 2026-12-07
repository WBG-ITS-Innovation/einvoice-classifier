from __future__ import annotations

import random
from collections import Counter, deque
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas
import yaml

from labeling.io import _atomic_write
from taxonomy.schema import Taxonomy

SIX_DIGIT_SHEET = "match-6-digitos"
EIGHT_DIGIT_SHEET = "match-8-digitos"
NO_CLASSES = "Sin clases en el crosswalk"

PROCUREMENT_DELIMITER = "\x01"
ARTICLE_COLUMN = "descripcion_articulo"
PROCUREMENT_CHUNK_ROWS = 500_000
MAX_DESCRIPTION_CHARS = 400


@dataclass(frozen=True)
class Crosswalk:
    classes: dict[int, tuple[int, ...]]
    commodities: dict[int, tuple[str, ...]]


def load_crosswalk(workbook: Path | str) -> Crosswalk:
    six = pandas.read_excel(workbook, sheet_name=SIX_DIGIT_SHEET)
    eight = pandas.read_excel(workbook, sheet_name=EIGHT_DIGIT_SHEET)
    classes: dict[int, set[int]] = {}
    for code, unspsc_class in zip(six["COD_CATEGORIA_PROP"], six["clase_unspsc"]):
        classes.setdefault(int(code), set()).add(int(unspsc_class))
    commodities: dict[int, list[str]] = {}
    for unspsc_subclass, name in zip(eight["subclase_unspsc"], eight["descripcion_articulo"]):
        unspsc_class = int(unspsc_subclass) // 100 * 100
        names = commodities.setdefault(unspsc_class, [])
        text = str(name).strip()
        if text and text not in names:
            names.append(text)
    return Crosswalk(
        classes={code: tuple(sorted(codes)) for code, codes in classes.items()},
        commodities={unspsc_class: tuple(names) for unspsc_class, names in commodities.items()},
    )


def _check_codes(crosswalk: Crosswalk, taxonomy: Taxonomy) -> dict[int, object]:
    by_code = {c.source_code: c for c in taxonomy.categories}
    unknown = sorted(code for code in crosswalk.classes if code not in by_code)
    if unknown:
        raise ValueError(
            f"the crosswalk names category code {unknown[0]}, which taxonomy "
            f"{taxonomy.version} does not carry ({len(unknown)} such codes)"
        )
    return by_code


def render_guidelines(
    crosswalk: Crosswalk,
    taxonomy: Taxonomy,
    *,
    version: str,
    workbook_name: str,
    decisions: str,
    examples_per_class: int = 5,
) -> str:
    _check_codes(crosswalk, taxonomy)
    lines = [
        f"# Guia de anotacion - version: {version}",
        "",
        f"Derivada del crosswalk UNSPSC del steward de la taxonomia ({workbook_name}, "
        f"hojas `{SIX_DIGIT_SHEET}` y `{EIGHT_DIGIT_SHEET}`).",
        "Es provisional: la prosa validada por el steward la reemplaza.",
        "Cada categoria se define por las clases UNSPSC que el crosswalk le asigna, "
        "con ejemplos de articulos de cada clase.",
        "Nada aqui fue redactado por un modelo.",
        "",
    ]
    for category in taxonomy.categories:
        lines.append(f"## {category.source_code}. {category.name} (`{category.id}`)")
        lines.append("")
        codes = crosswalk.classes.get(category.source_code, ())
        if not codes:
            lines.append(NO_CLASSES)
            lines.append("")
            continue
        for unspsc_class in codes:
            names = crosswalk.commodities.get(unspsc_class, ())[:examples_per_class]
            lines.append(f"- {unspsc_class}: {', '.join(names)}" if names else f"- {unspsc_class}")
        lines.append("")
    body = "\n".join(lines)
    return body + decisions if decisions else body


def excerpts(
    crosswalk: Crosswalk, taxonomy: Taxonomy, *, per_category: int = 8, seed: int = 0
) -> dict[str, str]:
    _check_codes(crosswalk, taxonomy)
    out: dict[str, str] = {}
    for category in taxonomy.categories:
        pool = sorted(
            {
                name
                for unspsc_class in crosswalk.classes.get(category.source_code, ())
                for name in crosswalk.commodities.get(unspsc_class, ())
            }
        )
        if not pool:
            continue
        rng = random.Random(f"{seed}:{category.source_code}")
        picked = rng.sample(pool, min(per_category, len(pool)))
        text = "; ".join(picked)
        while len(text) > MAX_DESCRIPTION_CHARS and len(picked) > 1:
            picked.pop()
            text = "; ".join(picked)
        out[category.id] = text[:MAX_DESCRIPTION_CHARS]
    return out


def count_purchases(csv_path: Path | str) -> Counter[str]:
    counts: Counter[str] = Counter()
    try:
        chunks = pandas.read_csv(
            csv_path,
            sep=PROCUREMENT_DELIMITER,
            engine="c",
            on_bad_lines="skip",
            dtype=str,
            usecols=[ARTICLE_COLUMN],
            chunksize=PROCUREMENT_CHUNK_ROWS,
        )
        for chunk in chunks:
            names = chunk[ARTICLE_COLUMN].dropna().str.strip()
            counts.update(names[names != ""].value_counts().to_dict())
    except ValueError as exc:
        if ARTICLE_COLUMN not in str(exc):
            raise
        raise ValueError(f"{csv_path} has no {ARTICLE_COLUMN!r} column delimited by \\x01") from exc
    return counts


def ranked_excerpts(
    crosswalk: Crosswalk,
    taxonomy: Taxonomy,
    *,
    purchases: Mapping[str, int] | None = None,
    per_category: int = 8,
    overrides: Mapping[str, int] | None = None,
    min_purchases: int = 50,
    seed: int = 0,
) -> dict[str, str]:
    _check_codes(crosswalk, taxonomy)
    overrides = dict(overrides or {})
    known = {category.id for category in taxonomy.categories}
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise ValueError(
            f"no category {unknown[0]!r} in taxonomy {taxonomy.version} ({len(unknown)} such ids)"
        )
    if min([per_category, *overrides.values()]) < 1:
        raise ValueError("an excerpt needs at least 1 name per category")
    bought = purchases or {}
    out: dict[str, str] = {}
    for category in taxonomy.categories:
        order = _names_by_class_turns(crosswalk, category.source_code, bought, seed)
        if not order:
            continue
        common = [name for name in order if bought.get(name, 0) >= min_purchases]
        rare = [name for name in order if bought.get(name, 0) < min_purchases]
        out[category.id] = "; ".join((common + rare)[: overrides.get(category.id, per_category)])
    return out


def _names_by_class_turns(
    crosswalk: Crosswalk, code: int, bought: Mapping[str, int], seed: int
) -> list[str]:
    rng = random.Random(f"{seed}:{code}")
    queues = []
    for unspsc_class in crosswalk.classes.get(code, ()):
        names = sorted(set(crosswalk.commodities.get(unspsc_class, ())))
        if not names:
            continue
        rng.shuffle(names)
        names.sort(key=lambda name: -bought.get(name, 0))
        queues.append((-sum(bought.get(name, 0) for name in names), rng.random(), deque(names)))
    queues.sort(key=lambda queue: queue[:2])
    pending = [queue for _total, _tie, queue in queues]
    order: list[str] = []
    seen: set[str] = set()
    while pending:
        for queue in pending:
            while queue and queue[0].casefold() in seen:
                queue.popleft()
            if queue:
                name = queue.popleft()
                order.append(name)
                seen.add(name.casefold())
        pending = [queue for queue in pending if queue]
    return order


def write_provisional_descriptions(
    path: Path | str, taxonomy: Taxonomy, descriptions: dict[str, str], model_id: str
) -> int:
    known = {c.id for c in taxonomy.categories}
    unknown = set(descriptions) - known
    if unknown:
        raise ValueError(f"{sorted(unknown)[0]!r} is not in the taxonomy")
    rows = [
        {
            "id": category_id,
            "description": text,
            "status": "provisional",
            "generated_by": model_id,
        }
        for category_id, text in descriptions.items()
    ]
    with _atomic_write(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {"taxonomy_version": taxonomy.version, "descriptions": rows},
            handle,
            allow_unicode=True,
            sort_keys=False,
        )
    return len(rows)
