from __future__ import annotations

import hashlib
from re import sub
from unicodedata import normalize

from profiles.pack import current_pack

CLEANING_ID = "clean-text-v1"

UNICODE_FRACS = {
    "½": "0 5",
    "¼": "0 25",
    "¾": "0 75",
    "⅓": "0 33",
    "⅔": "0 67",
    "⅛": "0 125",
    "⅜": "0 375",
    "⅝": "0 625",
    "⅞": "0 875",
}


def _slash_frac(m):
    try:
        val = int(m.group(1)) / int(m.group(2))
        return str(round(val, 3)).replace(".", " ")
    except ZeroDivisionError:
        return m.group(0)


def clean_text(text):
    text = str(text).lower()
    for frac, rep in UNICODE_FRACS.items():
        text = text.replace(frac, rep)
    text = sub(r'(\d+(?:\.\d+)?)"', r"\1 pulgadas", text)
    text = sub(r"\b(\d{1,3})/(\d{1,3})\b", _slash_frac, text)
    text = text.replace("ñ", "nn")
    text = str(normalize("NFD", text).encode("ascii", "ignore").decode("utf-8"))
    text = sub(r"[^a-z\d\s]", "", text)
    text = sub(r"\s+", " ", text)
    return text.strip()


PROBES = (
    "Grava ½ pulgada",
    'Tubo PVC 3/4"',
    "Tornillo 3/8 x 2",
    "Arroz fardo 25 lbs",
    "AÑEJO ÑAME",
    "Reduccion de 1/0 pulgadas",
    "Café   con\tleche\n",
    "SKU AB-1234 / 001-XYZ",
    "⅞ x ⅛ x ⅜",
    'MAQUINA 2" DE 1.5" Y 10.75"',
    "",
    "12345",
)


def behaviour_fingerprint() -> str:
    return _fingerprint(CLEANING_ID)


def recorded_fingerprints() -> dict[str, str]:
    former = current_pack().former_names.get(CLEANING_ID, ())
    return {cleaning: _fingerprint(cleaning) for cleaning in (CLEANING_ID, *former)}


def _fingerprint(cleaning_id: str) -> str:
    digest = hashlib.sha256()
    digest.update(cleaning_id.encode("utf-8"))
    for probe in PROBES:
        digest.update(b"\x1e")
        digest.update(clean_text(probe).encode("utf-8"))
    return digest.hexdigest()
