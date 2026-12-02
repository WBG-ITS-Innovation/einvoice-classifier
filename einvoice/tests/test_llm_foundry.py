import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from einvoice.llm.foundry import MAX_BACKOFF_SECONDS, SETUP_TIMEOUT_SECONDS, FoundryProvider
from einvoice.llm.provider import LlmReply, ProviderUnavailable
from einvoice.llm.settings import build_llm_provider, llm_settings
from einvoice.llm.spend import Prices, Usage

ENDPOINT = "https://example-resource.services.ai.azure.com/anthropic/"
REQUEST = httpx2.Request("POST", ENDPOINT + "v1/messages")


def _status(error_class, status: int, headers: dict | None = None):
    response = httpx2.Response(status, headers=headers or {}, request=REQUEST)
    return error_class(f"status {status}", response=response, body=None)


def _message(text: str = '{"1": 12}', *, stop_reason: str = "end_turn", **usage):
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking="..."),
            SimpleNamespace(type="text", text=text),
        ],
        stop_reason=stop_reason,
        usage=SimpleNamespace(
            input_tokens=usage.get("input_tokens", 10),
            output_tokens=usage.get("output_tokens", 5),
            cache_read_input_tokens=usage.get("cache_read_input_tokens"),
            cache_creation_input_tokens=usage.get("cache_creation_input_tokens"),
        ),
    )


class FakeClient:
    def __init__(self, *outcomes):
        self._outcomes = list(outcomes)
        self.calls: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _provider(client, *, effort="low", max_retries=8, sleeps=None, timeout_seconds=120.0):
    return FoundryProvider(
        endpoint=ENDPOINT,
        model="claude-haiku-5-5",
        api_key="test-key",
        effort=effort,
        client=client,
        sleep=(sleeps.append if sleeps is not None else lambda seconds: None),
        max_retries=max_retries,
        timeout_seconds=timeout_seconds,
    )


def test_throttling_backs_off_and_retries_honouring_retry_after():
    throttled = _status(anthropic.RateLimitError, 429, {"retry-after": "3"})
    client = FakeClient(throttled, throttled, _message("ok"))
    sleeps: list[float] = []

    reply = _provider(client, sleeps=sleeps).complete("system", "user", max_tokens=100)

    assert sleeps == [3, 3]
    assert reply.text == "ok"
    assert len(client.calls) == 3


def test_a_retry_after_in_milliseconds_wins_over_seconds():
    throttled = _status(
        anthropic.RateLimitError, 429, {"retry-after-ms": "1500", "retry-after": "3"}
    )
    sleeps: list[float] = []

    _provider(FakeClient(throttled, _message()), sleeps=sleeps).complete("s", "u", max_tokens=100)

    assert sleeps == [1.5]


def test_a_retry_after_longer_than_the_cap_is_capped():
    throttled = _status(anthropic.RateLimitError, 429, {"retry-after": "86400"})
    sleeps: list[float] = []

    _provider(FakeClient(throttled, _message()), sleeps=sleeps).complete("s", "u", max_tokens=100)

    assert sleeps == [MAX_BACKOFF_SECONDS]


def test_throttling_without_retry_after_backs_off_exponentially_up_to_the_cap():
    throttled = _status(anthropic.RateLimitError, 429)
    sleeps: list[float] = []

    _provider(FakeClient(*[throttled] * 8, _message()), sleeps=sleeps).complete(
        "s", "u", max_tokens=100
    )

    assert sleeps == [2, 4, 8, 16, 30, 30, 30, 30]


def test_throttling_past_the_retries_is_unavailable():
    throttled = _status(anthropic.RateLimitError, 429, {"retry-after": "1"})
    client = FakeClient(*[throttled] * 3)
    sleeps: list[float] = []

    with pytest.raises(ProviderUnavailable, match="429 after 3 attempts"):
        _provider(client, max_retries=2, sleeps=sleeps).complete("s", "u", max_tokens=100)

    assert len(client.calls) == 3
    assert sleeps == [1, 1]


def test_a_server_error_is_unavailable():
    failing = _status(anthropic.InternalServerError, 500)
    client = FakeClient(*[failing] * 3)

    with pytest.raises(ProviderUnavailable, match="500 after 3 attempts"):
        _provider(client, max_retries=2).complete("s", "u", max_tokens=100)

    assert len(client.calls) == 3


def test_a_server_error_that_clears_is_retried():
    client = FakeClient(_status(anthropic.InternalServerError, 503), _message("ok"))

    assert _provider(client).complete("s", "u", max_tokens=100).text == "ok"


def test_a_timeout_past_the_retries_is_unavailable():
    client = FakeClient(anthropic.APITimeoutError(REQUEST), anthropic.APITimeoutError(REQUEST))

    with pytest.raises(ProviderUnavailable, match="timed out after 2 attempts"):
        _provider(client, max_retries=1).complete("s", "u", max_tokens=100)


def test_a_connection_error_that_clears_is_retried():
    client = FakeClient(anthropic.APIConnectionError(request=REQUEST), _message("ok"))

    assert _provider(client).complete("s", "u", max_tokens=100).text == "ok"


@pytest.mark.parametrize(
    "error_class, status",
    [
        (anthropic.BadRequestError, 400),
        (anthropic.ContentTooLargeError, 413),
        (anthropic.UnprocessableEntityError, 422),
    ],
)
def test_a_rejected_request_is_a_rejected_reply(error_class, status):
    client = FakeClient(_status(error_class, status))

    reply = _provider(client).complete("s", "u", max_tokens=100)

    assert reply == LlmReply("", Usage(), "rejected")
    assert len(client.calls) == 1


def test_an_overloaded_deployment_is_retried():
    client = FakeClient(_status(anthropic.OverloadedError, 529), _message("ok"))
    sleeps: list[float] = []

    assert _provider(client, sleeps=sleeps).complete("s", "u", max_tokens=100).text == "ok"
    assert sleeps == [2]


def test_attempts_that_may_have_been_billed_are_counted():
    client = FakeClient(
        anthropic.APITimeoutError(REQUEST),
        _status(anthropic.InternalServerError, 500),
        _status(anthropic.RateLimitError, 429),
        anthropic.APIConnectionError(request=REQUEST),
        _message("ok"),
    )

    assert _provider(client).complete("s", "u", max_tokens=100).uncertain_attempts == 2


def test_a_rejection_after_a_timeout_still_counts_the_timeout():
    client = FakeClient(anthropic.APITimeoutError(REQUEST), _status(anthropic.BadRequestError, 400))

    reply = _provider(client).complete("s", "u", max_tokens=100)

    assert (reply.stop_reason, reply.uncertain_attempts) == ("rejected", 1)


def test_unavailable_after_timeouts_carries_their_count():
    client = FakeClient(*[anthropic.APITimeoutError(REQUEST)] * 3)

    with pytest.raises(ProviderUnavailable) as raised:
        _provider(client, max_retries=2).complete("s", "u", max_tokens=100)

    assert raised.value.uncertain_attempts == 3


def test_a_reply_the_sdk_cannot_read_is_unavailable_and_counted_as_billed():
    response = httpx2.Response(200, headers={"request-id": "req_123"}, request=REQUEST)
    unreadable = anthropic.APIResponseValidationError(response, {"echo": "linea secreta"})
    client = FakeClient(anthropic.APITimeoutError(REQUEST), unreadable)

    with pytest.raises(
        ProviderUnavailable, match="answered a reply the SDK could not read"
    ) as raised:
        _provider(client).complete("s", "u", max_tokens=100)

    assert raised.value.uncertain_attempts == 2
    assert "linea secreta" not in str(raised.value)
    assert len(client.calls) == 2


def test_a_rejected_credential_is_unavailable_without_a_retry():
    client = FakeClient(_status(anthropic.AuthenticationError, 401))

    with pytest.raises(ProviderUnavailable, match="refused the request with status 401"):
        _provider(client).complete("s", "u", max_tokens=100)

    assert len(client.calls) == 1


def test_a_refusal_is_returned_as_a_reply():
    client = FakeClient(_message("", stop_reason="refusal"))

    reply = _provider(client).complete("s", "u", max_tokens=100)

    assert reply.stop_reason == "refusal"
    assert len(client.calls) == 1


def test_usage_maps_cache_tokens():
    message = _message(
        "ok",
        input_tokens=40,
        output_tokens=7,
        cache_read_input_tokens=3000,
        cache_creation_input_tokens=200,
    )

    reply = _provider(FakeClient(message)).complete("s", "u", max_tokens=100)

    assert reply == LlmReply(
        text="ok",
        usage=Usage(
            input_tokens=40, output_tokens=7, cache_read_tokens=3000, cache_write_tokens=200
        ),
        stop_reason="end_turn",
    )


def test_absent_cache_counts_are_zero():
    reply = _provider(FakeClient(_message())).complete("s", "u", max_tokens=100)

    assert (reply.usage.cache_read_tokens, reply.usage.cache_write_tokens) == (0, 0)


def test_the_system_block_is_marked_for_the_prompt_cache():
    client = FakeClient(_message())

    _provider(client).complete("the rules", "the lines", max_tokens=321)

    call = client.calls[0]
    assert call["system"] == [
        {"type": "text", "text": "the rules", "cache_control": {"type": "ephemeral"}}
    ]
    assert call["messages"] == [{"role": "user", "content": "the lines"}]
    assert (call["model"], call["max_tokens"]) == ("claude-haiku-5-5", 321)
    timeout = call["timeout"]
    assert (timeout.read, timeout.connect, timeout.write, timeout.pool) == (120.0, 10.0, 10.0, 10.0)


def test_effort_off_disables_thinking():
    client = FakeClient(_message())

    _provider(client, effort="off").complete("s", "u", max_tokens=100)

    assert client.calls[0]["thinking"] == {"type": "disabled"}
    assert "output_config" not in client.calls[0]


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_an_effort_sends_adaptive_thinking_at_that_effort(effort):
    client = FakeClient(_message())

    _provider(client, effort=effort).complete("s", "u", max_tokens=100)

    assert client.calls[0]["thinking"] == {"type": "adaptive"}
    assert client.calls[0]["output_config"] == {"effort": effort}


def test_an_unknown_effort_is_refused():
    with pytest.raises(ValueError, match="effort 'max' is not one of off, low, medium, high"):
        _provider(FakeClient(), effort="max")


def test_the_worst_case_counts_every_attempt_and_every_back_off():
    provider = _provider(FakeClient(), max_retries=8, timeout_seconds=120.0)

    assert SETUP_TIMEOUT_SECONDS == 10.0
    assert (
        provider.worst_case_seconds
        == (120.0 + 3 * SETUP_TIMEOUT_SECONDS) * 9 + 8 * MAX_BACKOFF_SECONDS
    )


def test_the_sdk_client_retries_nothing_itself():
    provider = FoundryProvider(
        endpoint=ENDPOINT, model="claude-haiku-5-5", api_key="test-key", effort="low"
    )

    client = provider._client
    assert isinstance(client, anthropic.AnthropicFoundry)
    assert client.max_retries == 0
    assert str(client.base_url) == ENDPOINT
    assert (
        client.timeout.read,
        client.timeout.connect,
        client.timeout.write,
        client.timeout.pool,
    ) == (120.0, 10.0, 10.0, 10.0)
    assert provider.name == "foundry"
    assert provider.model == "claude-haiku-5-5"


SETTINGS = {
    "EINVOICE_TIER3_LLM_PROVIDER": "foundry",
    "EINVOICE_TIER3_LLM_ENDPOINT": ENDPOINT,
    "EINVOICE_TIER3_LLM_API_KEY": "test-key",
    "EINVOICE_TIER3_LLM_PRICES": "1,5,0.1,1.25",
    "EINVOICE_TIER3_LLM_MONTHLY_CAP_USD": "250",
}


def _without(name: str) -> dict:
    return {key: value for key, value in SETTINGS.items() if key != name}


def test_the_settings_resolve_with_their_defaults():
    resolved = llm_settings(SETTINGS)

    assert resolved.provider == "foundry"
    assert resolved.model == "claude-haiku-5-5"
    assert (resolved.concurrency, resolved.lines_per_request, resolved.effort) == (4, 50, "low")
    assert resolved.timeout_seconds == 120.0
    assert resolved.prices == Prices(1.0, 5.0, 0.1, 1.25)
    assert resolved.monthly_cap_usd == 250.0


def test_build_llm_provider_builds_a_foundry_provider():
    provider = build_llm_provider({**SETTINGS, "EINVOICE_TIER3_LLM_EFFORT": "off"})

    assert isinstance(provider, FoundryProvider)
    assert provider.model == "claude-haiku-5-5"


def test_a_missing_endpoint_is_refused_by_name():
    with pytest.raises(ValueError, match="EINVOICE_TIER3_LLM_ENDPOINT must be set"):
        build_llm_provider(_without("EINVOICE_TIER3_LLM_ENDPOINT"))


@pytest.mark.parametrize(
    "name",
    [
        "EINVOICE_TIER3_LLM_PROVIDER",
        "EINVOICE_TIER3_LLM_API_KEY",
        "EINVOICE_TIER3_LLM_PRICES",
        "EINVOICE_TIER3_LLM_MONTHLY_CAP_USD",
    ],
)
def test_each_required_setting_is_refused_by_name(name):
    with pytest.raises(ValueError, match=f"{name} must be set"):
        llm_settings(_without(name))


def test_an_unknown_provider_is_refused_by_name():
    with pytest.raises(
        ValueError, match="EINVOICE_TIER3_LLM_PROVIDER 'bedrock' is not one of foundry"
    ):
        llm_settings({**SETTINGS, "EINVOICE_TIER3_LLM_PROVIDER": "bedrock"})


@pytest.mark.parametrize("spec", ["1,5,0.1", "1,x", "-1,5", "1,5,0.1,-2"])
def test_malformed_prices_are_refused_naming_the_setting(spec):
    with pytest.raises(
        ValueError, match=r"EINVOICE_TIER3_LLM_PRICES .* must be IN,OUT,CACHE_READ,CACHE_WRITE"
    ):
        llm_settings({**SETTINGS, "EINVOICE_TIER3_LLM_PRICES": spec})


def test_two_prices_are_refused_since_the_cache_prices_are_required():
    with pytest.raises(
        ValueError, match="EINVOICE_TIER3_LLM_PRICES '1,5' must be IN,OUT,CACHE_READ,CACHE_WRITE"
    ):
        llm_settings({**SETTINGS, "EINVOICE_TIER3_LLM_PRICES": "1,5"})


@pytest.mark.parametrize("cap", ["0", "-5", "nan", "inf", "lots"])
def test_a_cap_that_is_not_a_positive_amount_is_refused(cap):
    with pytest.raises(
        ValueError, match=r"EINVOICE_TIER3_LLM_MONTHLY_CAP_USD .* must be a positive amount"
    ):
        llm_settings({**SETTINGS, "EINVOICE_TIER3_LLM_MONTHLY_CAP_USD": cap})


@pytest.mark.parametrize(
    "name", ["EINVOICE_TIER3_LLM_CONCURRENCY", "EINVOICE_TIER3_LLM_LINES_PER_REQUEST"]
)
@pytest.mark.parametrize("value", ["0", "-1", "2.5", "many"])
def test_a_count_that_is_not_a_positive_integer_is_refused(name, value):
    with pytest.raises(ValueError, match=f"{name} {value!r} must be a positive integer"):
        llm_settings({**SETTINGS, name: value})


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "soon"])
def test_a_timeout_that_is_not_a_positive_number_is_refused(value):
    with pytest.raises(
        ValueError, match=f"EINVOICE_TIER3_LLM_TIMEOUT_SECONDS {value!r} must be a positive number"
    ):
        llm_settings({**SETTINGS, "EINVOICE_TIER3_LLM_TIMEOUT_SECONDS": value})


def test_an_unknown_effort_setting_is_refused_by_name():
    with pytest.raises(
        ValueError, match="EINVOICE_TIER3_LLM_EFFORT 'max' is not one of off, low, medium, high"
    ):
        llm_settings({**SETTINGS, "EINVOICE_TIER3_LLM_EFFORT": "max"})


def test_the_api_key_stays_out_of_the_settings_repr():
    assert "test-key" not in repr(llm_settings(SETTINGS))


def test_the_real_sdk_client_carries_the_request_and_its_throttling_to_the_provider():
    seen = []

    def handler(request):
        seen.append((request.headers.get("x-api-key"), json.loads(request.content)))
        if len(seen) == 1:
            return httpx2.Response(
                429,
                headers={"retry-after": "3"},
                json={
                    "type": "error",
                    "error": {"type": "rate_limit_error", "message": "slow down"},
                },
            )
        return httpx2.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": '{"1": 12}'}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": 30,
                    "output_tokens": 6,
                    "cache_read_input_tokens": 900,
                    "cache_creation_input_tokens": 0,
                },
            },
        )

    client = anthropic.AnthropicFoundry(
        base_url=ENDPOINT,
        api_key="test-key",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    sleeps: list[float] = []

    reply = _provider(client, effort="medium", sleeps=sleeps).complete(
        "rules", "lines", max_tokens=250
    )

    assert sleeps == [3]
    assert reply == LlmReply('{"1": 12}', Usage(30, 6, 900, 0), "end_turn")
    key, body = seen[-1]
    assert key == "test-key"
    assert body["system"] == [
        {"type": "text", "text": "rules", "cache_control": {"type": "ephemeral"}}
    ]
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "medium"}
    assert (body["model"], body["max_tokens"]) == ("claude-haiku-5-5", 250)


def test_the_default_worst_case_fits_inside_a_reservation_s_life():
    from einvoice.llm.spend import DEFAULT_STALE_AFTER

    provider = FoundryProvider(
        endpoint=ENDPOINT, model="claude-haiku-5-5", api_key="test-key", effort="low"
    )

    assert provider.worst_case_seconds < DEFAULT_STALE_AFTER.total_seconds()
