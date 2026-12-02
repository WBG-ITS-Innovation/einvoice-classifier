import re
from unicodedata import category, normalize


def nfc_normalize(text: str) -> str:
    return normalize("NFC", text)


def lowercase(text: str) -> str:
    return text.lower()


def collapse_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def strip_quantities(text: str) -> str:
    text = re.sub(
        r"\b\d{1,3}(?:[.,]\d{3})*(?:[.,]\d+)?\b",
        "",
        text,
    )
    text = re.sub(r"\b\d+([.,]\d+)?\b", "", text)
    return text


def strip_dates(text: str) -> str:
    text = re.sub(
        r"\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b",
        "",
        text,
    )
    text = re.sub(
        r"\b\d{4}[/\-]\d{1,2}[/\-]\d{1,2}\b",
        "",
        text,
    )
    _months = (
        r"enero|febrero|marzo|abril|mayo|junio|"
        r"julio|agosto|septiembre|octubre|noviembre|diciembre"
    )
    text = re.sub(
        rf"\b(?:{_months})\b",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return text


def strip_sku_patterns(text: str) -> str:
    text = re.sub(r"\b[A-Za-z]{1,4}[\-\.]\d{2,}\b", "", text)
    text = re.sub(r"\b\d{2,}[\-\.][A-Za-z]{1,4}\b", "", text)
    text = re.sub(r"\b(?:no|num|ref|cod|sku)\.?\s*\d[\w\-]*\b", "", text, flags=re.IGNORECASE)
    return text


_REFERENCE_CODE = re.compile(r"\b[A-Za-z]{1,4}\d{5,}[A-Za-z0-9]*\b")


def strip_reference_codes(text: str) -> str:
    return _REFERENCE_CODE.sub(" ", text)


_UNIT_WORDS = {
    "lb",
    "lbs",
    "lbr",
    "libra",
    "libras",
    "kg",
    "kgs",
    "kilo",
    "kilos",
    "kilogramo",
    "kilogramos",
    "gr",
    "grs",
    "gramo",
    "gramos",
    "oz",
    "onza",
    "onzas",
    "mg",
    "miligramo",
    "miligramos",
    "ton",
    "tonelada",
    "toneladas",
    "qq",
    "quintal",
    "quintales",
    "ml",
    "mililitro",
    "mililitros",
    "l",
    "lt",
    "lts",
    "ltrs",
    "litro",
    "litros",
    "gal",
    "gln",
    "galon",
    "galones",
    "cc",
    "cm3",
    "mm",
    "milimetro",
    "milimetros",
    "cm",
    "centimetro",
    "centimetros",
    "m",
    "mt",
    "mts",
    "metro",
    "metros",
    "km",
    "kilometro",
    "kilometros",
    "pulg",
    "pulgada",
    "pulgadas",
    "pie",
    "pies",
    "ft",
    "yd",
    "yarda",
    "yardas",
    "und",
    "unds",
    "unid",
    "unids",
    "unidad",
    "unidades",
    "pcs",
    "pzs",
    "pieza",
    "piezas",
    "pack",
    "packs",
    "m2",
    "m3",
    "sqft",
}

_PACKAGING_WORDS = frozenset(
    {
        "saco",
        "sacos",
        "caja",
        "cajas",
        "bolsa",
        "bolsas",
        "frasco",
        "frascos",
        "rollo",
        "rollos",
        "paquete",
        "paquetes",
        "sobre",
        "sobres",
        "funda",
        "fundas",
        "botella",
        "botellas",
        "bidon",
        "bidones",
        "balde",
        "baldes",
        "carton",
        "cartones",
        "lata",
        "latas",
        "envase",
        "envases",
        "galon",
        "galones",
        "tanque",
        "tanques",
        "barril",
        "barriles",
        "bulto",
        "bultos",
        "resma",
        "resmas",
    }
)


def strip_units_adjacent(text: str) -> str:
    units_pattern = "|".join(re.escape(u) for u in sorted(_UNIT_WORDS, key=len, reverse=True))
    text = re.sub(
        rf"\b(\d+(?:[.,]\d+)?)\s*(?:{units_pattern})\b",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        rf"\b(?:{units_pattern})\s*(\d+(?:[.,]\d+)?)\b",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return text


def strip_units_always(text: str) -> str:
    units_pattern = "|".join(re.escape(u) for u in sorted(_UNIT_WORDS, key=len, reverse=True))
    text = re.sub(
        rf"\b(?:{units_pattern})\b",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return text


def strip_punctuation(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text)


def strip_accents(text: str) -> str:
    text = text.replace("ñ", "\x00").replace("Ñ", "\x01")
    decomposed = normalize("NFD", text)
    stripped = "".join(c for c in decomposed if category(c) != "Mn")
    stripped = stripped.replace("\x00", "ñ").replace("\x01", "Ñ")
    return stripped


_SPANISH_STOPWORDS = frozenset(
    {
        "a",
        "al",
        "con",
        "de",
        "del",
        "el",
        "en",
        "es",
        "la",
        "las",
        "lo",
        "los",
        "o",
        "para",
        "por",
        "que",
        "se",
        "su",
        "un",
        "una",
        "uno",
        "unos",
        "unas",
        "y",
        "e",
        "u",
        "ni",
        "como",
        "pero",
        "sin",
        "sobre",
        "entre",
        "desde",
        "hasta",
        "cada",
        "todo",
        "toda",
        "todos",
        "todas",
        "este",
        "esta",
        "estos",
        "estas",
        "ese",
        "esa",
        "esos",
        "esas",
        "aquel",
        "aquella",
        "nos",
        "les",
        "mas",
        "muy",
    }
)


def strip_stopwords(text: str) -> str:
    words = text.split()
    return " ".join(w for w in words if w not in _SPANISH_STOPWORDS)


def sort_tokens(text: str) -> str:
    words = text.split()
    return " ".join(sorted(words))


def strip_packaging(text: str) -> str:
    words = text.split()
    result = " ".join(w for w in words if w not in _PACKAGING_WORDS)
    return result


def fallback_empty(text: str) -> str:
    return text
