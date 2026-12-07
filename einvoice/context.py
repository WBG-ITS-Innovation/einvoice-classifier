from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping

_ABSENT = "\x00absent\x00"


def fingerprint(context: Mapping, keys: Iterable[str]) -> str | None:
    ordered = sorted(keys)
    if not ordered:
        return None

    digest = hashlib.blake2b(digest_size=16)
    for key in ordered:
        value = context.get(key, _ABSENT)
        digest.update(key.encode("utf-8"))
        digest.update(b"\x1f")
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\x1e")
    return digest.hexdigest()
