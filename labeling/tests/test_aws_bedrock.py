import random
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    EndpointConnectionError,
    ReadTimeoutError,
)

from labeling.aws_bedrock import BedrockCallError, Usage, converse, converse_reply


def _client(response_text, error=None):
    client = MagicMock()
    if error is not None:
        client.converse.side_effect = error
    else:
        client.converse.return_value = {
            "output": {"message": {"content": [{"text": response_text}]}}
        }
    return client


def test_converse_returns_the_model_text():
    client = _client("1:39\n")
    assert converse(client, "model-x", "system", "user") == "1:39\n"


def test_converse_sends_a_cache_point_on_the_system_block_by_default():
    client = _client("ok")
    converse(client, "model-x", "system text", "user text")
    kwargs = client.converse.call_args.kwargs
    assert kwargs["system"][-1] == {"cachePoint": {"type": "default"}}


def test_converse_omits_the_cache_point_when_disabled():
    client = _client("ok")
    converse(client, "model-x", "system text", "user text", cache_system=False)
    kwargs = client.converse.call_args.kwargs
    assert kwargs["system"] == [{"text": "system text"}]


def test_a_throttling_error_is_retried_then_raises_bedrockcallerror():
    error = ClientError(
        {"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "Converse"
    )
    client = _client(None, error=error)
    with pytest.raises(BedrockCallError, match="ThrottlingException"):
        converse(client, "model-x", "system", "user", max_retries=1, backoff_seconds=0)
    assert client.converse.call_count == 2


def test_a_non_throttling_error_is_not_retried():
    error = ClientError(
        {"Error": {"Code": "ValidationException", "Message": "bad request"}}, "Converse"
    )
    client = _client(None, error=error)
    with pytest.raises(BedrockCallError, match="ValidationException"):
        converse(client, "model-x", "system", "user", max_retries=3, backoff_seconds=0)
    assert client.converse.call_count == 1


def _reply_client(content, usage=None, stop_reason="end_turn"):
    client = MagicMock()
    client.converse.return_value = {
        "output": {"message": {"content": content}},
        "usage": usage or {},
        "stopReason": stop_reason,
    }
    return client


def test_converse_skips_a_reasoning_block_ahead_of_the_text():
    client = _reply_client(
        [{"reasoningContent": {"reasoningText": {"text": ""}}}, {"text": '{"answers": []}'}]
    )
    assert converse(client, "model-x", "system", "user") == '{"answers": []}'


def test_converse_reply_carries_usage_and_stop_reason():
    client = _reply_client(
        [{"text": "ok"}],
        usage={
            "inputTokens": 30,
            "outputTokens": 12,
            "cacheReadInputTokens": 1400,
            "cacheWriteInputTokens": 0,
        },
        stop_reason="max_tokens",
    )
    reply = converse_reply(client, "model-x", "system", "user")
    assert reply.text == "ok"
    assert reply.stop_reason == "max_tokens"
    assert reply.usage == Usage(
        input_tokens=30, output_tokens=12, cache_read_tokens=1400, cache_write_tokens=0
    )


def test_a_reply_with_no_usage_counts_zero_tokens():
    reply = converse_reply(_reply_client([{"text": "ok"}]), "model-x", "system", "user")
    assert reply.usage == Usage(0, 0, 0, 0)


def test_converse_reply_sends_max_tokens_and_model_fields_and_no_temperature():
    client = _reply_client([{"text": "ok"}])
    fields = {"thinking": {"type": "disabled"}}
    converse_reply(client, "model-x", "system", "user", max_tokens=900, additional_fields=fields)
    kwargs = client.converse.call_args.kwargs
    assert kwargs["inferenceConfig"] == {"maxTokens": 900}
    assert kwargs["additionalModelRequestFields"] == fields


def test_converse_reply_omits_optional_fields_when_unset():
    client = _reply_client([{"text": "ok"}])
    converse_reply(client, "model-x", "system", "user")
    kwargs = client.converse.call_args.kwargs
    assert "inferenceConfig" not in kwargs
    assert "additionalModelRequestFields" not in kwargs


@pytest.mark.parametrize(
    "code", ["ServiceUnavailableException", "InternalServerException", "ModelNotReadyException"]
)
def test_a_transient_service_error_is_retried_like_a_throttle(code):
    error = ClientError({"Error": {"Code": code, "Message": "try again"}}, "Converse")
    client = _client(None, error=error)
    with pytest.raises(BedrockCallError, match=code):
        converse(
            client,
            "model-x",
            "system",
            "user",
            max_retries=2,
            backoff_seconds=0,
            sleep=lambda s: None,
        )
    assert client.converse.call_count == 3


@pytest.mark.parametrize(
    "error",
    [
        EndpointConnectionError(endpoint_url="https://bedrock"),
        ReadTimeoutError(endpoint_url="https://bedrock"),
        ConnectionClosedError(endpoint_url="https://bedrock"),
    ],
)
def test_a_dropped_connection_is_retried_then_raises_bedrockcallerror(error):
    client = _client(None, error=error)
    with pytest.raises(BedrockCallError, match=type(error).__name__):
        converse(
            client,
            "model-x",
            "system",
            "user",
            max_retries=2,
            backoff_seconds=0,
            sleep=lambda s: None,
        )
    assert client.converse.call_count == 3


def test_an_expired_session_is_not_retried():
    error = ClientError(
        {"Error": {"Code": "ExpiredTokenException", "Message": "expired"}}, "Converse"
    )
    client = _client(None, error=error)
    with pytest.raises(BedrockCallError, match="ExpiredTokenException"):
        converse(
            client,
            "model-x",
            "system",
            "user",
            max_retries=5,
            backoff_seconds=0,
            sleep=lambda s: None,
        )
    assert client.converse.call_count == 1


def test_retries_back_off_exponentially_with_jitter_under_a_ceiling():
    error = ClientError(
        {"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "Converse"
    )
    client = _client(None, error=error)
    waits = []
    with pytest.raises(BedrockCallError):
        converse(
            client,
            "model-x",
            "system",
            "user",
            max_retries=7,
            backoff_seconds=1.0,
            max_backoff_seconds=10.0,
            sleep=waits.append,
            rng=random.Random(0),
        )
    ceilings = [min(10.0, 2.0**n) for n in range(7)]
    assert len(waits) == 7
    assert all(0 <= wait <= ceiling for wait, ceiling in zip(waits, ceilings))
    assert waits != ceilings
    assert max(waits) > 2.0
