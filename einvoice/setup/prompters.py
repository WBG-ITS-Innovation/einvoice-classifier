from __future__ import annotations

import getpass
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import yaml

from einvoice.setup.common import KEYS, SetupError


class Prompter(Protocol):
    interactive: bool

    def ask(
        self,
        key: str,
        question: str,
        *,
        default: str | None = None,
        choices: Sequence[str] | None = None,
    ) -> str: ...

    def secret(self, key: str, question: str) -> str: ...

    def say(self, text: str) -> None: ...


@dataclass
class TerminalPrompter:
    read: Callable[[str], str] = input
    read_secret: Callable[[str], str] = getpass.getpass
    write: Callable[[str], None] = print
    interactive: bool = True

    def ask(
        self,
        key: str,
        question: str,
        *,
        default: str | None = None,
        choices: Sequence[str] | None = None,
    ) -> str:
        hint = f" [{'/'.join(choices)}]" if choices else ""
        shown = f" (default: {default})" if default else ""
        while True:
            answer = self.read(f"{question}{hint}{shown}: ").strip()
            if not answer:
                if default is None:
                    self.write("  an answer is needed")
                    continue
                answer = default
            if choices and answer not in choices:
                self.write(f"  choose one of: {', '.join(choices)}")
                continue
            return answer

    def secret(self, key: str, question: str) -> str:
        return self.read_secret(f"{question}: ").strip()

    def say(self, text: str) -> None:
        self.write(text)


@dataclass
class AnswersPrompter:
    answers: Mapping[str, object]
    write: Callable[[str], None] = print
    interactive: bool = False

    def __post_init__(self) -> None:
        unknown = sorted(set(self.answers) - KEYS)
        if unknown:
            raise SetupError(
                f"the answers file has unknown keys: {', '.join(unknown)}; "
                f"known keys are {', '.join(sorted(KEYS))}"
            )

    def ask(
        self,
        key: str,
        question: str,
        *,
        default: str | None = None,
        choices: Sequence[str] | None = None,
    ) -> str:
        value = self.answers.get(key)
        answer = default if value is None else _scalar(value)
        if answer is None:
            raise SetupError(f"{key}: no answer in the answers file and no default ({question})")
        if choices and answer not in choices:
            raise SetupError(f"{key}: {answer!r} is not one of {', '.join(choices)}")
        return answer

    def secret(self, key: str, question: str) -> str:
        value = self.answers.get(key)
        return "" if value is None else _scalar(value)

    def say(self, text: str) -> None:
        self.write(text)


def _scalar(value: object) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value).strip()


def load_answers(path: Path) -> dict[str, object]:
    data = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)  # noqa: S506 - BaseLoader builds strings, lists and dicts only, never objects
    if data is None or data == "":
        return {}
    if not isinstance(data, dict):
        raise SetupError(f"{path} must be a mapping of question keys to answers")
    return data
