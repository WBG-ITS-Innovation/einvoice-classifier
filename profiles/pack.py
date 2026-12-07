from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import yaml

from einvoice.llm.prompt import load_descriptions, read_rule

PACK_ENV_VAR = "EINVOICE_COUNTRY_PACK"
INSTALL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACK = "profiles/example"
MANIFEST = "pack.yaml"
REQUIRED = ("name", "taxonomy", "thresholds")
OPTIONAL = ("intake_rules", "mojibake_vocabulary", "llm_prompt", "screen_patterns")
LLM_PROMPT_KEYS = ("excerpts", "rule")
REFUSED_EXCERPTS = "excerpts-invoice"
SCREEN_PATTERN_KEYS = ("name", "match")
SCREEN_PATTERN_OPTIONAL = ("ignore_case",)
FORMER_NAMES = "former_names"


class PackError(ValueError):
    pass


@dataclass(frozen=True)
class CountryPack:
    root: Path
    name: str
    taxonomy: Path
    thresholds: Path
    intake_rules: Path | None = None
    mojibake_vocabulary: Path | None = None
    llm_prompt: Path | None = None
    screen_patterns: Path | None = None
    former_names: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


def pack_root(value: str | None) -> Path:
    path = Path(value or DEFAULT_PACK)
    return path if path.is_absolute() else INSTALL_ROOT / path


def _pack_file(root: Path, manifest: Path, key: str, value: object) -> Path:
    path = (root / str(value)).resolve()
    if not path.is_relative_to(root.resolve()):
        raise PackError(f"{manifest} names {key} outside the pack: {value}")
    if not path.is_file():
        raise PackError(f"{manifest} names {key} {value}, which does not exist")
    return path


def _mapping(
    path: Path, required: tuple[str, ...], optional: tuple[str, ...] = ()
) -> dict[str, object]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise PackError(f"{path} must be a mapping")
    unknown = sorted(set(data) - set(required) - set(optional))
    if unknown:
        raise PackError(f"{path} has unknown keys: {', '.join(unknown)}")
    missing = [key for key in required if not data.get(key)]
    if missing:
        raise PackError(f"{path} is missing: {', '.join(missing)}")
    return data


def load_pack(root: Path) -> CountryPack:
    manifest = root / MANIFEST
    if not manifest.is_file():
        raise PackError(f"{root} is not a country pack: it has no {MANIFEST}")
    data = _mapping(manifest, REQUIRED, (*OPTIONAL, FORMER_NAMES))
    optional = {
        key: _pack_file(root, manifest, key, data[key]) if data.get(key) else None
        for key in OPTIONAL
    }
    former = _former_names(manifest, data.get(FORMER_NAMES))
    return CountryPack(
        root=root,
        name=str(data["name"]),
        taxonomy=_pack_file(root, manifest, "taxonomy", data["taxonomy"]),
        thresholds=_pack_file(root, manifest, "thresholds", data["thresholds"]),
        **optional,
        former_names=former,
    )


def _former_names(manifest: Path, raw: object) -> dict[str, tuple[str, ...]]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise PackError(f"{manifest}: {FORMER_NAMES} must map a current name to its former names")
    former: dict[str, tuple[str, ...]] = {}
    for current, names in raw.items():
        if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
            raise PackError(f"{manifest}: {FORMER_NAMES} for {current!r} must be a list of names")
        former[str(current)] = tuple(names)
    return former


def load_llm_prompt(pack: CountryPack) -> tuple[dict[str, str], str]:
    if pack.llm_prompt is None:
        raise PackError(f"{pack.root / MANIFEST} names no llm_prompt, which the LLM tier needs")
    data = _mapping(pack.llm_prompt, LLM_PROMPT_KEYS)
    name = Path(str(data["excerpts"])).name
    if name.startswith(REFUSED_EXCERPTS):
        raise PackError(
            f"{pack.llm_prompt} names {name}: an {REFUSED_EXCERPTS} file quotes taxpayer lines, "
            f"which never ship in the image or travel in a prompt"
        )
    paths = {key: _pack_file(pack.root, pack.llm_prompt, key, data[key]) for key in LLM_PROMPT_KEYS}
    try:
        return load_descriptions(paths["excerpts"]), read_rule(paths["rule"])
    except ValueError as exc:
        raise PackError(str(exc)) from exc


def load_screen_patterns(pack: CountryPack) -> tuple[tuple[str, re.Pattern[str]], ...]:
    if pack.screen_patterns is None:
        return ()
    return _screen_patterns(pack.screen_patterns)


@cache
def _screen_patterns(path: Path) -> tuple[tuple[str, re.Pattern[str]], ...]:
    entries = _mapping(path, ("patterns",))["patterns"]
    if not isinstance(entries, list):
        raise PackError(f"{path}: patterns must be a list")
    patterns: list[tuple[str, re.Pattern[str]]] = []
    for number, entry in enumerate(entries, start=1):
        where = f"{path}: pattern {number}"
        if not isinstance(entry, dict):
            raise PackError(f"{where} must be a mapping")
        unknown = sorted(set(entry) - set(SCREEN_PATTERN_KEYS) - set(SCREEN_PATTERN_OPTIONAL))
        if unknown:
            raise PackError(f"{where} has unknown keys: {', '.join(unknown)}")
        missing = [
            key
            for key in SCREEN_PATTERN_KEYS
            if not isinstance(entry.get(key), str) or not entry[key]
        ]
        if missing:
            raise PackError(f"{where} is missing: {', '.join(missing)}")
        name = entry["name"]
        if name in {known for known, _ in patterns}:
            raise PackError(f"{where} repeats the name {name}")
        ignore_case = entry.get("ignore_case", False)
        if not isinstance(ignore_case, bool):
            raise PackError(f"{where}: ignore_case must be true or false")
        try:
            pattern = re.compile(entry["match"], re.IGNORECASE if ignore_case else 0)
        except re.error as exc:
            raise PackError(f"{where} ({name}) is not a regular expression: {exc}") from None
        patterns.append((name, pattern))
    return tuple(patterns)


@cache
def _cached(root: Path) -> CountryPack:
    return load_pack(root)


def current_pack(env: Mapping[str, str] | None = None) -> CountryPack:
    environ = os.environ if env is None else env
    return _cached(pack_root(environ.get(PACK_ENV_VAR)))
