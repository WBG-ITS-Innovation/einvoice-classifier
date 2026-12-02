from __future__ import annotations

import random
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    ReadTimeoutError,
)

from einvoice.llm.provider import LlmReply
from einvoice.llm.spend import EFFORTS, Usage

RETRYABLE_CODES = frozenset(
    {
        "ThrottlingException",
        "ServiceUnavailableException",
        "InternalServerException",
        "ModelNotReadyException",
    }
)
RETRYABLE_TRANSPORT = (
    EndpointConnectionError,
    ConnectTimeoutError,
    ReadTimeoutError,
    ConnectionClosedError,
)


REFUSES_CACHE_POINT = ("openai.gpt-6-sol", "openai.gpt-6-luna", "openai.gpt-oss-")
MAX_RETRIES = 8
BACKOFF_SECONDS = 2.0


class BedrockCallError(Exception): ...


def thinking_fields(level: str | None) -> dict | None:
    if level is None:
        return None
    if level == "off":
        return {"thinking": {"type": "disabled"}}
    if level in EFFORTS:
        return {"thinking": {"type": "adaptive"}, "output_config": {"effort": level}}
    raise ValueError(f"thinking {level!r} is not one of {', '.join(EFFORTS)}")


def takes_cache_point(model_id: str) -> bool:
    return not any(prefix in model_id for prefix in REFUSES_CACHE_POINT)


@dataclass(frozen=True)
class Reply:
    text: str
    usage: Usage
    stop_reason: str | None


def converse_reply(
    client,
    model_id: str,
    system: str,
    user: str,
    *,
    cache_system: bool = True,
    max_tokens: int | None = None,
    additional_fields: Mapping | None = None,
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
    max_backoff_seconds: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> Reply:
    system_blocks = [{"text": system}]
    if cache_system:
        system_blocks.append({"cachePoint": {"type": "default"}})
    request = {
        "modelId": model_id,
        "system": system_blocks,
        "messages": [{"role": "user", "content": [{"text": user}]}],
    }
    if max_tokens is not None:
        request["inferenceConfig"] = {"maxTokens": max_tokens}
    if additional_fields:
        request["additionalModelRequestFields"] = dict(additional_fields)
    rng = rng or random.Random()
    attempt = 0
    while True:
        try:
            response = client.converse(**request)
            break
        except ClientError as error:
            code = error.response["Error"]["Code"]
            message = f"{code}: {error.response['Error']['Message']}"
            retryable = code in RETRYABLE_CODES
            failure = error
        except RETRYABLE_TRANSPORT as error:
            message = f"{type(error).__name__}: {error}"
            retryable = True
            failure = error
        if not retryable or attempt >= max_retries:
            raise BedrockCallError(message) from failure
        sleep(rng.uniform(0, min(max_backoff_seconds, backoff_seconds * 2**attempt)))
        attempt += 1
    blocks = response["output"]["message"]["content"]
    usage = response.get("usage", {})
    return Reply(
        text="".join(block["text"] for block in blocks if isinstance(block.get("text"), str)),
        usage=Usage(
            input_tokens=usage.get("inputTokens", 0),
            output_tokens=usage.get("outputTokens", 0),
            cache_read_tokens=usage.get("cacheReadInputTokens", 0),
            cache_write_tokens=usage.get("cacheWriteInputTokens", 0),
        ),
        stop_reason=response.get("stopReason"),
    )


def converse(client, model_id: str, system: str, user: str, **kwargs) -> str:
    return converse_reply(client, model_id, system, user, **kwargs).text


class BedrockProvider:
    name = "bedrock"

    def __init__(
        self,
        client,
        model_id: str,
        *,
        thinking: str | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = MAX_RETRIES,
        backoff_seconds: float = BACKOFF_SECONDS,
    ):
        self.model = model_id
        self._client = client
        self._fields = thinking_fields(thinking)
        self._sleep = sleep
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds

    def complete(self, system: str, user: str, *, max_tokens: int) -> LlmReply:
        reply = converse_reply(
            self._client,
            self.model,
            system,
            user,
            max_tokens=max_tokens,
            additional_fields=self._fields,
            cache_system=takes_cache_point(self.model),
            max_retries=self._max_retries,
            backoff_seconds=self._backoff_seconds,
            sleep=self._sleep,
        )
        return LlmReply(reply.text, reply.usage, reply.stop_reason)
