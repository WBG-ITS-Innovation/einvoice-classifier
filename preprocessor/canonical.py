from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from unicodedata import normalize as unicode_normalize

from preprocessor.tier1_cleaning import clean_text
from profiles.pack import current_pack

CANONICAL_PREPROCESSING_VERSION = "v2"

_RE_NUMERIC_ONLY = re.compile(r"^\d+$")
_RE_DIGIT_CODE = re.compile(r"^[\d\s\-./]+$")

_RE_VEHICLE_MOTOR_ID = r"^vehiculos de motor \(\d+\)$"
_RE_VEHICLE_PLATE = r"^vehiculo\s*:\s*[a-z0-9-]+\s+[a-z]"
_RE_VEHICLE_CHASSIS = r"^vehiculo\s+(?=\S*\d)(?=\S*[a-z])[a-z0-9-]{10,17}\s+[a-z]"
_RE_VEHICLE = re.compile("|".join([_RE_VEHICLE_MOTOR_ID, _RE_VEHICLE_PLATE, _RE_VEHICLE_CHASSIS]))

VEHICLE_REFERENCE = "vehiculo_referencia"


def fold(s) -> str:
    s = str(s).lower()
    return unicode_normalize("NFD", s).encode("ascii", "ignore").decode("utf-8")


def classify_family(raw_text) -> str | None:
    s = fold(raw_text).strip()
    if not s:
        return "empty"
    if _RE_NUMERIC_ONLY.match(s):
        return "numeric_only"
    if _RE_DIGIT_CODE.match(s):
        return "digit_code"
    if _RE_VEHICLE.search(s):
        return VEHICLE_REFERENCE
    return None


def vehicle_text(raw_text) -> str:
    s = fold(raw_text).strip()
    if re.match(_RE_VEHICLE_MOTOR_ID, s):
        return "vehiculos de motor"
    s = re.split(r"\bserie\b", s, maxsplit=1)[0]
    tokens = s.replace(":", " ").split()[2:]
    return " ".join(["vehiculo"] + [t for t in tokens if t.strip("0")])


IDENTIFIED_GOODS = {VEHICLE_REFERENCE: vehicle_text}

_RE_MOJIBAKE_WORD = re.compile(r"[A-Za-z]+(?:¿[A-Za-z]+)+")
_MOJIBAKE_LETTERS = ("i", "o", "a", "e", "u", "ñ")


def _read_vocabulary(path: Path) -> dict[str, int]:
    vocab = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            word, count = line.split("\t")
            vocab[word] = int(count)
    return vocab


def mojibake_vocabulary_file() -> Path:
    path = current_pack().mojibake_vocabulary
    if path is None:
        raise ValueError(
            "the country pack names no mojibake_vocabulary, which the canonical form needs"
        )
    return path


def vocabulary_digest(vocab: dict[str, int]) -> str:
    entries = "".join(f"{word}\t{count}\n" for word, count in sorted(vocab.items()))
    return hashlib.sha256(entries.encode("utf-8")).hexdigest()


@cache
def _vocabulary(path: Path) -> dict[str, int]:
    try:
        return _read_vocabulary(path)
    except ValueError:
        raise ValueError(
            f"{path} is not a mojibake vocabulary: every line is a word, a tab and a count"
        ) from None


def mojibake_vocabulary() -> dict[str, int]:
    return _vocabulary(mojibake_vocabulary_file())


def mojibake_vocabulary_digest() -> str:
    return vocabulary_digest(mojibake_vocabulary())


def mojibake_candidates(word: str) -> list[str]:
    if word.count("¿") > 2:
        return []
    spellings = [word]
    while "¿" in spellings[0]:
        spellings = [w.replace("¿", c, 1) for w in spellings for c in _MOJIBAKE_LETTERS]
    return spellings


def _repair_word(match) -> str:
    word = match.group(0)
    best, best_count = None, 0
    for spelling in mojibake_candidates(word):
        count = mojibake_vocabulary().get(clean_text(spelling), 0)
        if count > best_count:
            best, best_count = spelling, count
    return best if best is not None else word.replace("¿", "i")


def repair_mojibake(text: str) -> str:
    return _RE_MOJIBAKE_WORD.sub(_repair_word, text) if "¿" in text else text


def l1(text) -> str:
    return clean_text(repair_mojibake(str(text)))


RE_LONGNUM = re.compile(r"\b\d{4,}\b")
RE_DATEISH = re.compile(r"\b(?:fecha|del|al)\s*\d[\d\s]*")


def l2_template(t: str) -> str:
    while True:
        out = RE_DATEISH.sub(" ", t)
        out = RE_LONGNUM.sub(" ", out)
        out = re.sub(r"\s+", " ", out).strip()
        if out == t:
            return out
        t = out


_UNIT_FORMS = {
    "mg": ["mg", "mgs", "miligramos", "miligramo"],
    "mcg": ["mcg", "ug", "mcgs", "microgramos"],
    "gr": ["gr", "grs", "g", "gramos", "gramo"],
    "kg": ["kg", "kgs", "kilos", "kilo", "kilogramos"],
    "lb": ["lb", "lbs", "libras", "libra"],
    "oz": ["oz", "onzas", "onza"],
    "ml": ["ml", "mls", "mililitros", "mililitro", "cc"],
    "lt": ["lt", "lts", "l", "litros", "litro"],
    "cm": ["cm", "cms", "centimetros", "centimetro"],
    "mm": ["mm", "mms", "milimetros"],
    "mt": ["mt", "mts", "m", "metros", "metro"],
    "km": ["km", "kms", "kilometros"],
    "pulgadas": ["pulgadas", "pulgada", "pulg", "plg"],
    "und": [
        "und",
        "unds",
        "unid",
        "unids",
        "uds",
        "ud",
        "unidades",
        "unidad",
        "pza",
        "pzas",
        "piezas",
    ],
    "caja": ["caja", "cajas", "cja", "cjas"],
    "paq": ["paq", "paqs", "paquete", "paquetes", "pack", "packs"],
    "docena": ["docena", "docenas", "doc"],
    "galon": ["galon", "galones", "gl", "gal"],
    "rollo": ["rollo", "rollos"],
}
_VARIANT_TO_CANON = {v: c for c, vs in _UNIT_FORMS.items() for v in vs}
_AMBIGUOUS = {"m", "l", "g", "cc", "doc", "gal", "ug"}


def _alternation(variants):
    return "|".join(sorted(variants, key=len, reverse=True))


_RE_FUSED = re.compile(r"(?<=\d)(" + _alternation(_VARIANT_TO_CANON) + r")\b")
_RE_NUM = re.compile(r"\b\d+\b")
_RE_AMBIGUOUS_UNIT = re.compile(r"\b(\d+ )(" + _alternation(_AMBIGUOUS) + r")\b")
_RE_UNIT = re.compile(r"\b(" + _alternation(set(_VARIANT_TO_CANON) - _AMBIGUOUS) + r")\b")


def l3b_measures(t: str) -> str:
    t = _RE_FUSED.sub(lambda m: " " + _VARIANT_TO_CANON[m.group(1)], t)
    t = _RE_AMBIGUOUS_UNIT.sub(lambda m: m.group(1) + _VARIANT_TO_CANON[m.group(2)], t)
    t = _RE_NUM.sub(" ", t)
    t = _RE_UNIT.sub(lambda m: _VARIANT_TO_CANON[m.group(1)], t)
    t = re.sub(r"\b(x)\b", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def canonical(raw) -> str:
    raw = str(raw)
    family = classify_family(raw)
    if family in IDENTIFIED_GOODS:
        raw = IDENTIFIED_GOODS[family](raw)
    return l3b_measures(l2_template(l1(raw)))


RECORD_SEPARATOR = b"\r\n"
_BOM = b"\xef\xbb\xbf"


def iter_items(
    path: Path | str, limit: int | None = None, chunk_size: int = 1 << 24
) -> Iterator[str]:
    count = 0
    tail = b""
    first = True
    with open(path, "rb") as handle:
        while chunk := handle.read(max(chunk_size, len(_BOM)) if first else chunk_size):
            if first:
                if chunk.startswith(_BOM):
                    chunk = chunk[len(_BOM) :]
                first = False
            parts = (tail + chunk).split(RECORD_SEPARATOR)
            tail = parts.pop()
            for part in parts:
                if limit is not None and count >= limit:
                    return
                yield part.decode("utf-8")
                count += 1
    if tail and (limit is None or count < limit):
        yield tail.decode("utf-8")
