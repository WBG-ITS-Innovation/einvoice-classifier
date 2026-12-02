from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from einvoice.llm.spend import Usage
from einvoice.tiers import TierUnavailable

REJECTED = "rejected"


class ProviderUnavailable(TierUnavailable):
    def __init__(self, message: str, *, uncertain_attempts: int = 0):
        super().__init__(message)
        self.uncertain_attempts = uncertain_attempts


@dataclass(frozen=True)
class LlmReply:
    text: str
    usage: Usage
    stop_reason: str | None
    uncertain_attempts: int = 0


class LlmProvider(Protocol):
    name: str
    model: str

    def complete(self, system: str, user: str, *, max_tokens: int) -> LlmReply: ...


@dataclass(frozen=True)
class ScriptedCall:
    system: str
    user: str
    max_tokens: int


class ScriptedProvider:
    def __init__(
        self,
        replies: Callable[[str, str], LlmReply | Exception],
        *,
        name: str = "scripted",
        model: str = "scripted-model",
    ):
        self.name = name
        self.model = model
        self.calls: list[ScriptedCall] = []
        self._replies = replies
        self._lock = threading.Lock()

    def complete(self, system: str, user: str, *, max_tokens: int) -> LlmReply:
        with self._lock:
            self.calls.append(ScriptedCall(system, user, max_tokens))
        reply = self._replies(system, user)
        if isinstance(reply, Exception):
            raise reply
        return reply
