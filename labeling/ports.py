from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


class LabellerError(Exception): ...


@dataclass(frozen=True)
class LabelRequest:
    text: str
    examples: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class LabelAnswer:
    category: str | None
    abstained: bool = False


class Labeller(Protocol):
    @property
    def name(self) -> str: ...

    def label_batch(self, requests: Sequence[LabelRequest]) -> list[LabelAnswer]: ...
