from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass

from preprocessor.canonical import canonical as canonical
from preprocessor.canonical import mojibake_vocabulary, mojibake_vocabulary_digest
from preprocessor.steps import (
    collapse_whitespace,
    lowercase,
    nfc_normalize,
    strip_accents,
    strip_dates,
    strip_packaging,
    strip_punctuation,
    strip_quantities,
    strip_sku_patterns,
    strip_stopwords,
    strip_units_always,
)
from profiles.pack import current_pack

StepFn = Callable[[str], str]


@dataclass(frozen=True)
class NormalizationConfig:
    name: str
    steps: tuple[StepFn, ...]
    probes: tuple[str, ...] = ()
    data_digest: Callable[[], str] | None = None

    def apply(self, text: str) -> str:
        for step in self.steps:
            text = step(text)
        return text.strip()


CONSERVATIVE = NormalizationConfig(
    name="conservative",
    steps=(nfc_normalize, lowercase, collapse_whitespace),
)

AGGRESSIVE = NormalizationConfig(
    name="aggressive",
    steps=(
        nfc_normalize,
        lowercase,
        strip_accents,
        strip_dates,
        strip_quantities,
        strip_units_always,
        strip_sku_patterns,
        strip_punctuation,
        collapse_whitespace,
        strip_stopwords,
        strip_packaging,
    ),
)

CANONICAL = NormalizationConfig(
    name="canonical-v1",
    data_digest=mojibake_vocabulary_digest,
    steps=(canonical,),
    probes=(
        'Tubo PVC 3/4" x 1 1/2',
        "Arroz fardo 25lbs 500mg",
        "camisa talla m",
        "tela 2 m",
        "Entrega Fecha:2026/03/11 del 07 al14",
        "Vehiculo : AB1234567 HAOJUE XPRESS 000 Serie LC6PCJBJ0T0012345 2026 ROJO-R42",
        "PART¿CULAS Y PI¿A",
        "Comision Afiliados 000009370012345 Fecha:2026/03/11",
        "12 x 3",
        "Servicio del 07al14 de marzo",
        "V¿LV¿LA DE PASO",
        "talla l jose m perez no doc c/c gal ug cc",
        "2 l 3 g 5 cc 1 doc 2 gal 10 ug 4 m",
        "lona 4x5m",
        "Vehiculos de Motor (125000012345)",
        "Vehiculo  ME4JK3090SD012345 HONDA NVA NVA110 Serie ME4JK309",
    ),
)

DEFAULT_NORMALIZATION = CONSERVATIVE

_BY_NAME = {c.name: c for c in (CONSERVATIVE, AGGRESSIVE, CANONICAL)}


def get_normalization(name: str) -> NormalizationConfig:
    try:
        config = _BY_NAME.get(name) or _BY_NAME[_current_name(name)]
    except KeyError:
        raise ValueError(
            f"unknown normalization {name!r}; expected one of {sorted(_BY_NAME)}"
        ) from None
    if config is CANONICAL:
        mojibake_vocabulary()
    return config


def normalize(text: str, config: NormalizationConfig = DEFAULT_NORMALIZATION) -> str:
    return config.apply(text)


NORMALIZATION_PROBES = (
    "Café con leche, 25/12/2025",
    "Saco de arroz 100 LBS - REF-4471",
    "  La   Tela   de   Algodón  ",
    "",
)


def behaviour_fingerprint(config: NormalizationConfig) -> str:
    return _fingerprint(config, config.name)


def _current_name(former: str) -> str:
    for current, names in current_pack().former_names.items():
        if former in names:
            return current
    raise KeyError(former)


def recorded_fingerprints(config: NormalizationConfig) -> dict[str, str]:
    former = current_pack().former_names.get(config.name, ())
    return {name: _fingerprint(config, name) for name in (config.name, *former)}


def _fingerprint(config: NormalizationConfig, name: str) -> str:
    digest = hashlib.sha256()
    digest.update(name.encode("utf-8"))
    if name == config.name and config.data_digest is not None:
        digest.update(b"\x1d")
        digest.update(config.data_digest().encode("utf-8"))
    for probe in NORMALIZATION_PROBES:
        digest.update(b"\x1e")
        digest.update(config.apply(probe).encode("utf-8"))
    for probe in config.probes:
        digest.update(b"\x1e")
        digest.update(config.apply(probe).encode("utf-8"))
    return digest.hexdigest()


def is_numeric_only(text: str) -> bool:
    return not any(ch.isalpha() for ch in text)
