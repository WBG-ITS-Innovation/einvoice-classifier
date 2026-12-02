from __future__ import annotations

import re

from profiles.pack import current_pack, load_screen_patterns

VIN = "vin"

PATTERNS: dict[str, re.Pattern] = {
    VIN: re.compile(
        r"\b(?=[a-hj-npr-z0-9]*[a-hj-npr-z])(?=[a-hj-npr-z0-9]*\d)[a-hj-npr-z0-9]{17}\b",
        re.IGNORECASE,
    ),
    "email": re.compile(r"\b[\w.+-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}\b", re.IGNORECASE),
    "bank_ref": re.compile(
        r"\b(?:cuenta|cta|transferencia|transf|deposito|dep)\b\.?\W{0,3}(?:no\.?|#|num\.?)?\W{0,3}\d{6,}",
        re.IGNORECASE,
    ),
}

_TRANSLITERATION = {
    **{str(d): d for d in range(10)},
    **dict(zip("ABCDEFGH", range(1, 9))),
    **dict(zip("JKLMN", range(1, 6))),
    "P": 7,
    "R": 9,
    **dict(zip("STUVWXYZ", range(2, 10))),
}
_WEIGHTS = (8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2)


def _vin_check_digit_holds(candidate: str) -> bool:
    candidate = candidate.upper()
    total = sum(_TRANSLITERATION[c] * w for c, w in zip(candidate, _WEIGHTS)) % 11
    return candidate[8] == ("X" if total == 10 else str(total))


def screen(text: str) -> str | None:
    for name, pattern in load_screen_patterns(current_pack()):
        if pattern.search(text):
            return name
    for name, pattern in PATTERNS.items():
        if name == VIN:
            if any(_vin_check_digit_holds(m.group()) for m in pattern.finditer(text)):
                return name
        elif pattern.search(text):
            return name
    return None
