from __future__ import annotations

import math
import time
from collections.abc import Callable

import anthropic

from einvoice.llm.provider import REJECTED, LlmReply, ProviderUnavailable
from einvoice.llm.spend import EFFORTS, Usage

BACKOFF_SECONDS = 2.0
MAX_BACKOFF_SECONDS = 30.0
DEFAULT_TIMEOUT_SECONDS = 120.0
SETUP_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_RETRIES = 8

RETRIED_STATUSES = (
    anthropic.RateLimitError,
    anthropic.RequestTimeoutError,
    anthropic.InternalServerError,
)
RETRIED = (*RETRIED_STATUSES, anthropic.APIConnectionError)
POSSIBLY_BILLED = (anthropic.APITimeoutError, anthropic.InternalServerError)
REJECTED_STATUSES = (
    anthropic.BadRequestError,
    anthropic.ContentTooLargeError,
    anthropic.UnprocessableEntityError,
)


def thinking_request(effort: str) -> dict:
    if effort not in EFFORTS:
        raise ValueError(f"effort {effort!r} is not one of {', '.join(EFFORTS)}")
    if effort == "off":
        return {"thinking": {"type": "disabled"}}
    return {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}


def worst_case_seconds(timeout_seconds: float, max_retries: int = DEFAULT_MAX_RETRIES) -> float:
    phases = 3 * SETUP_TIMEOUT_SECONDS + timeout_seconds
    return phases * (max_retries + 1) + MAX_BACKOFF_SECONDS * max_retries


def _seconds(value: str | None, scale: float = 1.0) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value) / scale
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def _retry_after(error: Exception) -> float | None:
    response = getattr(error, "response", None)
    if response is None:
        return None
    headers = response.headers
    in_ms = _seconds(headers.get("retry-after-ms"), 1000.0)
    return in_ms if in_ms is not None else _seconds(headers.get("retry-after"))


def _describe(error: Exception) -> str:
    if isinstance(error, anthropic.APIStatusError):
        kind = f" ({error.type})" if error.type else ""
        request = f", request {error.request_id}" if error.request_id else ""
        return f"answered {error.status_code}{kind}{request}"
    if isinstance(error, anthropic.APITimeoutError):
        return "timed out"
    return "could not be reached"


class FoundryProvider:
    name = "foundry"

    def __init__(
        self,
        *,
        endpoint: str,
        model: str,
        api_key: str,
        effort: str,
        client=None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = DEFAULT_MAX_RETRIES,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ):
        if max_retries < 0:
            raise ValueError(f"max_retries must not be negative, not {max_retries}")
        if not (math.isfinite(timeout_seconds) and timeout_seconds > 0):
            raise ValueError(f"timeout_seconds must be a positive number, not {timeout_seconds}")
        self.model = model
        self._thinking = thinking_request(effort)
        self._sleep = sleep
        self._max_retries = max_retries
        self._timeout = anthropic.Timeout(
            connect=SETUP_TIMEOUT_SECONDS,
            read=float(timeout_seconds),
            write=SETUP_TIMEOUT_SECONDS,
            pool=SETUP_TIMEOUT_SECONDS,
        )
        self._client = (
            client
            if client is not None
            else anthropic.AnthropicFoundry(
                base_url=endpoint,
                api_key=api_key,
                max_retries=0,
                timeout=self._timeout,
            )
        )

    @property
    def worst_case_seconds(self) -> float:
        return worst_case_seconds(self._timeout.read, self._max_retries)

    def complete(self, system: str, user: str, *, max_tokens: int) -> LlmReply:
        attempts = self._max_retries + 1
        uncertain = 0
        for attempt in range(attempts):
            try:
                message = self._client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    system=[
                        {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
                    ],
                    messages=[{"role": "user", "content": user}],
                    timeout=self._timeout,
                    **self._thinking,
                )
            except RETRIED as error:
                uncertain += isinstance(error, POSSIBLY_BILLED)
                if attempt + 1 == attempts:
                    raise ProviderUnavailable(
                        f"the Foundry deployment {_describe(error)} after {attempts} attempts",
                        uncertain_attempts=uncertain,
                    ) from error
                wait = _retry_after(error)
                if wait is None:
                    wait = BACKOFF_SECONDS * 2**attempt
                self._sleep(min(wait, MAX_BACKOFF_SECONDS))
                continue
            except REJECTED_STATUSES:
                return LlmReply("", Usage(), REJECTED, uncertain_attempts=uncertain)
            except anthropic.APIResponseValidationError as error:
                request = getattr(error.response, "headers", {}).get("request-id")
                raise ProviderUnavailable(
                    f"the Foundry deployment answered a reply the SDK could not read"
                    f"{f', request {request}' if request else ''}",
                    uncertain_attempts=uncertain + 1,
                ) from error
            except anthropic.APIStatusError as error:
                raise ProviderUnavailable(
                    f"the Foundry deployment refused the request with status {error.status_code}"
                    f"{f' ({error.type})' if error.type else ''}",
                    uncertain_attempts=uncertain,
                ) from error
            return _reply(message, uncertain)
        raise AssertionError("unreachable")


def _reply(message, uncertain: int) -> LlmReply:
    text = "".join(block.text for block in message.content if block.type == "text")
    usage = message.usage
    return LlmReply(
        text=text,
        usage=Usage(
            input_tokens=usage.input_tokens or 0,
            output_tokens=usage.output_tokens or 0,
            cache_read_tokens=usage.cache_read_input_tokens or 0,
            cache_write_tokens=usage.cache_creation_input_tokens or 0,
        ),
        stop_reason=message.stop_reason,
        uncertain_attempts=uncertain,
    )
