from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from einvoice.setup.checks import Checks
from einvoice.setup.common import SetupError
from einvoice.setup.envfile import render_value
from einvoice.setup.prompters import Prompter


@dataclass
class Session:
    prompter: Prompter
    root: Path
    existing: dict[str, str]
    checks: Checks
    updates: dict[str, str | None] = field(default_factory=dict)
    pack_dir: str = ""
    policy_bundle: str | None = None
    summary: list[tuple[str, str]] = field(default_factory=list)

    def value(self, name: str) -> str | None:
        if name in self.updates:
            return self.updates[name]
        return self.existing.get(name) or None

    def set(self, name: str, value: str | None) -> None:
        self.updates[name] = value

    def note(self, what: str, outcome: str) -> None:
        self.summary.append((what, outcome))

    def ask_valid[T](
        self,
        key: str,
        question: str,
        check: Callable[[str], T],
        *,
        default: str | None = None,
        choices: Sequence[str] | None = None,
    ) -> T:
        while True:
            answer = self.prompter.ask(key, question, default=default, choices=choices)
            try:
                return check(answer)
            except SetupError as refusal:
                if not self.prompter.interactive:
                    raise SetupError(f"{key}: {refusal}") from None
                self.prompter.say(f"  {refusal}")


def _writable(key: str, name: str, value: str) -> str:
    try:
        render_value(name, value)
    except SetupError as refusal:
        raise SetupError(f"{key}: {refusal}") from None
    return value


def _named(name: str, version: str) -> str:
    return name if name == version else f"{name} ({version})"


def _one_line(error: Exception) -> str:
    text = str(error).strip().splitlines()
    return text[0] if text else type(error).__name__
