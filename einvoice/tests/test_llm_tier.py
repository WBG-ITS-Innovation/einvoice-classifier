from __future__ import annotations

import hashlib
import json
import re
import threading
from contextlib import contextmanager

import pytest

from einvoice.llm import tier as tier_module
from einvoice.llm.prompt import ABSTAIN_CODE, ARTICLES_MARKER
from einvoice.llm.provider import LlmReply, ProviderUnavailable, ScriptedProvider
from einvoice.llm.spend import Prices, Usage, worst_case
from einvoice.llm.tier import LlmTier3Classifier, agreement_confidence
from einvoice.tiers import RAW_DESCRIPTION_KEY, TIER1_CANDIDATES_KEY
from einvoice.types import ABSTAINED, Prediction
from taxonomy.schema import Category, Taxonomy

TAXONOMY = Taxonomy(
    "v1",
    [
        Category("alimentos", "Alimentos", "", None, 1),
        Category("papeleria", "Papeleria", "", None, 2),
        Category("servicios", "Servicios", "", None, 3),
    ],
)
CODES = {"arroz": 1, "papel": 2, "corte": 3, "descuento": ABSTAIN_CODE}
PRICES = Prices(1.0, 5.0, 0.1, 1.25)
USAGE = Usage(input_tokens=1000, output_tokens=100)


class FakeBudget:
    def __init__(self, refuse: bool = False):
        self.events: list[tuple[str, float]] = []
        self._refuse = refuse

    @contextmanager
    def __call__(self, worst_usd: float):
        if self._refuse:
            raise ProviderUnavailable("the monthly cap would be passed")
        self.events.append(("reserve", worst_usd))
        settled: list[float] = []

        def settle(actual_usd: float) -> None:
            settled.append(actual_usd)
            self.events.append(("settle", actual_usd))

        try:
            yield settle
        finally:
            if not settled:
                self.events.append(("release", worst_usd))


def _texts(user: str) -> list[str]:
    lines = user.partition(ARTICLES_MARKER)[2].strip().splitlines()
    return [line.split(". ", 1)[1] for line in lines]


def _code(text: str) -> int:
    return next(code for word, code in CODES.items() if word in text)


def _answer(codes) -> LlmReply:
    body = {"answers": [{"item": i, "code": c} for i, c in enumerate(codes, start=1)]}
    return LlmReply(json.dumps(body), USAGE, "end_turn")


def _by_word(system: str, user: str) -> LlmReply:
    return _answer([_code(text) for text in _texts(user)])


def _tier(
    provider,
    *,
    rule="Regla: use la categoria mas especifica.",
    budget=None,
    lines_per_request=50,
    concurrency=2,
    effort="off",
    **options,
) -> LlmTier3Classifier:
    return LlmTier3Classifier(
        provider,
        TAXONOMY,
        excerpts={"servicios": "corte de cabello; lavado"},
        rule=rule,
        lines_per_request=lines_per_request,
        concurrency=concurrency,
        budget=budget or FakeBudget(),
        prices=PRICES,
        effort=effort,
        **options,
    )


def _items(texts, tier1=()):
    return [(text, {TIER1_CANDIDATES_KEY: list(tier1)}) for text in texts]


def test_it_sends_lines_in_requests_of_the_configured_size():
    provider = ScriptedProvider(_by_word)

    answers = _tier(provider).classify_batch(_items([f"arroz {n}" for n in range(120)]))

    assert sorted(len(_texts(call.user)) for call in provider.calls) == [20, 50, 50]
    assert len(answers) == 120
    assert all(answer[0].category == "alimentos" for answer in answers)


def test_the_provider_is_asked_the_raw_description_the_context_carries():
    provider = ScriptedProvider(lambda system, user: _answer([1] * len(_texts(user))))
    items = [
        (
            "arroz blanco 5lb",
            {TIER1_CANDIDATES_KEY: [], RAW_DESCRIPTION_KEY: "  ARROZ Blanco 5LB \n"},
        ),
        ("papel bond", {TIER1_CANDIDATES_KEY: []}),
    ]

    _tier(provider).classify_batch(items)

    [call] = provider.calls
    assert _texts(call.user) == ["ARROZ Blanco 5LB", "papel bond"]


def test_answers_return_in_the_order_the_lines_were_given():
    provider = ScriptedProvider(_by_word)
    texts = [("arroz", "papel", "corte")[n % 3] + f" {n}" for n in range(7)]

    answers = _tier(provider, lines_per_request=2, concurrency=4).classify_batch(_items(texts))

    assert [a[0].category for a in answers] == [
        ("alimentos", "papeleria", "servicios")[n % 3] for n in range(7)
    ]


def test_agreement_gives_tier_one_confidence_and_disagreement_zero():
    provider = ScriptedProvider(_by_word)
    tier = _tier(provider)

    agreed, disagreed, alone = tier.classify_batch(
        [
            ("arroz blanco", {TIER1_CANDIDATES_KEY: [Prediction("alimentos", 0.62)]}),
            ("papel bond", {TIER1_CANDIDATES_KEY: [Prediction("alimentos", 0.91)]}),
            ("corte de pelo", {}),
        ]
    )

    assert agreed == [Prediction("alimentos", 0.62)]
    assert disagreed == [Prediction("papeleria", 0.0)]
    assert alone == [Prediction("servicios", 0.0)]


def test_agreement_confidence_reads_only_tier_ones_top_candidate():
    tier1 = [Prediction("alimentos", 0.4), Prediction("papeleria", 0.3)]

    assert agreement_confidence(None, tier1) is None
    assert agreement_confidence("alimentos", tier1) == 0.4
    assert agreement_confidence("papeleria", tier1) == 0.0
    assert agreement_confidence("alimentos", []) == 0.0


def test_an_abstention_is_the_reserved_abstention_and_an_unreadable_line_is_no_prediction():
    def unknown_for_paper(system, user):
        return _answer([99 if "papel" in t else _code(t) for t in _texts(user)])

    provider = ScriptedProvider(unknown_for_paper)

    answers = _tier(provider).classify_batch(_items(["descuento cliente", "arroz", "papel"]))

    assert answers[0] == [Prediction(ABSTAINED, 0.0)]
    assert answers[1][0].category == "alimentos"
    assert answers[2] == []


def test_a_malformed_line_is_reasked_alone_once():
    def unknown_for_the_second(system, user):
        texts = _texts(user)
        return _answer([99 if "papel" in t else _code(t) for t in texts])

    provider = ScriptedProvider(unknown_for_the_second)

    answers = _tier(provider).classify_batch(_items(["arroz", "papel bond", "corte"]))

    assert [len(_texts(call.user)) for call in provider.calls] == [3, 1]
    assert _texts(provider.calls[1].user) == ["papel bond"]
    assert answers[0][0].category == "alimentos"
    assert answers[1] == []
    assert answers[2][0].category == "servicios"


def test_a_reasked_line_that_answers_well_keeps_its_answer():
    def unknown_in_company(system, user):
        texts = _texts(user)
        if len(texts) == 1:
            return _answer([_code(texts[0])])
        return _answer([99 if "papel" in t else _code(t) for t in texts])

    provider = ScriptedProvider(unknown_in_company)

    answers = _tier(provider).classify_batch(_items(["arroz", "papel bond", "corte"]))

    assert [len(_texts(call.user)) for call in provider.calls] == [3, 1]
    assert [a[0].category for a in answers] == ["alimentos", "papeleria", "servicios"]


@pytest.mark.parametrize(
    "reply",
    [
        LlmReply("not json at all", USAGE, "end_turn"),
        LlmReply('{"answers": [{"item": 1, "code": 1}', USAGE, "max_tokens"),
    ],
)
def test_an_unreadable_reply_reasks_every_line_alone(reply):
    def first_unreadable(system, user):
        texts = _texts(user)
        return reply if len(texts) > 1 else _answer([_code(texts[0])])

    provider = ScriptedProvider(first_unreadable)

    answers = _tier(provider).classify_batch(_items(["arroz", "papel"]))

    assert [len(_texts(call.user)) for call in provider.calls] == [2, 1, 1]
    assert [a[0].category for a in answers] == ["alimentos", "papeleria"]


def test_a_fenced_reply_is_read():
    def fenced(system, user):
        return LlmReply("```json\n" + _by_word(system, user).text + "\n```", USAGE, "end_turn")

    answers = _tier(ScriptedProvider(fenced)).classify_batch(_items(["arroz"]))

    assert answers == [[Prediction("alimentos", 0.0)]]


def test_unavailable_propagates_and_is_not_contained():
    budget = FakeBudget()
    provider = ScriptedProvider(lambda system, user: ProviderUnavailable("throttled past retries"))

    with pytest.raises(ProviderUnavailable, match="throttled past retries"):
        _tier(provider, budget=budget).classify_batch(_items(["arroz", "papel"]))

    assert [kind for kind, _ in budget.events] == ["reserve", "release"]


def test_unavailable_from_one_request_cancels_the_requests_not_yet_sent():
    def first_unavailable(system, user):
        raise_now = "arroz 0" in _texts(user)
        return ProviderUnavailable("outage") if raise_now else _by_word(system, user)

    provider = ScriptedProvider(first_unavailable)

    with pytest.raises(ProviderUnavailable, match="outage"):
        _tier(provider, lines_per_request=1, concurrency=1).classify_batch(
            _items([f"arroz {n}" for n in range(10)])
        )

    assert len(provider.calls) == 1


def test_unavailable_stops_a_request_already_in_flight_from_reasking(monkeypatch):
    stopped = threading.Event()

    class SignallingStop(threading.Event):
        def set(self):
            super().set()
            stopped.set()

    monkeypatch.setattr(tier_module, "Event", SignallingStop)

    def outage_while_the_other_waits(system, user):
        texts = _texts(user)
        if "corte" in texts[0]:
            return ProviderUnavailable("outage")
        assert stopped.wait(5)
        return _answer([99 for _ in texts])

    provider = ScriptedProvider(outage_while_the_other_waits)

    with pytest.raises(ProviderUnavailable, match="outage"):
        _tier(provider, lines_per_request=2, concurrency=2).classify_batch(
            _items(["arroz", "papel", "corte"])
        )

    assert sorted(len(_texts(call.user)) for call in provider.calls) == [1, 2]


def test_a_refused_reservation_sends_nothing():
    provider = ScriptedProvider(_by_word)

    with pytest.raises(ProviderUnavailable, match="monthly cap"):
        _tier(provider, budget=FakeBudget(refuse=True)).classify_batch(_items(["arroz"]))

    assert provider.calls == []


def test_each_request_reserves_its_worst_case_and_settles_its_cost():
    budget = FakeBudget()
    provider = ScriptedProvider(_by_word)

    _tier(provider, budget=budget).classify_batch(_items(["arroz", "papel"]))

    (call,) = provider.calls
    expected = worst_case(PRICES, system=call.system, user=call.user, max_tokens=call.max_tokens)
    assert budget.events == [("reserve", expected), ("settle", PRICES.cost(USAGE))]


@pytest.mark.parametrize("effort, allowance", [("off", 0), ("low", 4000), ("high", 4000)])
def test_thinking_adds_its_allowance_to_max_tokens(effort, allowance):
    provider = ScriptedProvider(_by_word)

    _tier(provider, effort=effort).classify_batch(_items(["arroz", "papel", "corte"]))

    assert provider.calls[0].max_tokens == 40 * 3 + 200 + allowance


def test_an_unknown_effort_is_refused_by_name():
    with pytest.raises(ValueError, match="effort 'max' is not one of off, low, medium, high"):
        _tier(ScriptedProvider(_by_word), effort="max")


def test_excerpts_for_a_category_the_taxonomy_lacks_are_refused():
    with pytest.raises(ValueError, match="excerpts name a category the taxonomy lacks: 'bebidas'"):
        LlmTier3Classifier(
            ScriptedProvider(_by_word),
            TAXONOMY,
            excerpts={"bebidas": "agua"},
            rule=None,
            lines_per_request=50,
            concurrency=1,
            budget=FakeBudget(),
            prices=PRICES,
            effort="off",
        )


def test_every_request_carries_the_same_system_block():
    provider = ScriptedProvider(_by_word)
    tier = _tier(provider, lines_per_request=2)

    tier.classify_batch(_items(["arroz", "papel", "corte"]))

    assert {call.system for call in provider.calls} == {provider.calls[0].system}
    assert "corte de cabello; lavado" in provider.calls[0].system
    assert ARTICLES_MARKER not in provider.calls[0].system


def test_the_version_moves_with_the_rule():
    provider = ScriptedProvider(_by_word)
    first = _tier(provider, rule="Regla uno.")
    second = _tier(provider, rule="Regla dos.")

    first.classify_batch(_items(["arroz"]))
    sha8 = hashlib.sha256(provider.calls[0].system.encode("utf-8")).hexdigest()[:8]

    assert first.version == f"llm-scripted-scripted-model-{sha8}-off-l50"
    assert re.fullmatch(r"llm-scripted-scripted-model-[0-9a-f]{8}-off-l50", second.version)
    assert first.version != second.version


def test_the_version_names_the_effort_and_the_lines_per_request():
    provider = ScriptedProvider(_by_word)

    for effort, lines in (("off", 50), ("low", 50), ("off", 20)):
        version = _tier(provider, effort=effort, lines_per_request=lines).version
        assert version.endswith(f"-{effort}-l{lines}"), version


def test_the_tier_declares_what_it_reads_and_how_it_batches():
    tier = _tier(ScriptedProvider(_by_word))

    assert tier.consumes_context_keys == ()
    assert tier.supports_batching is True
    assert tier.taxonomy_version == "v1"
    assert tier.classify("arroz", {}) == [Prediction("alimentos", 0.0)]


def test_a_blank_line_is_not_sent():
    provider = ScriptedProvider(_by_word)

    answers = _tier(provider).classify_batch(_items(["   ", "arroz"]))

    assert answers[0] == []
    assert [_texts(call.user) for call in provider.calls] == [["arroz"]]


REJECTED = LlmReply("", Usage(), "rejected")


def test_a_rejected_request_isolates_the_line_the_deployment_rejects():
    def rejects_paper(system, user):
        texts = _texts(user)
        if len(texts) > 1 or "papel" in texts[0]:
            return REJECTED
        return _answer([_code(texts[0])])

    provider = ScriptedProvider(rejects_paper)

    answers = _tier(provider).classify_batch(_items(["arroz", "papel bond", "corte"]))

    assert [len(_texts(call.user)) for call in provider.calls] == [3, 1, 1, 1]
    assert answers[0][0].category == "alimentos"
    assert answers[1] == []
    assert answers[2][0].category == "servicios"


def test_a_request_whose_every_line_is_rejected_alone_is_unavailable():
    provider = ScriptedProvider(lambda system, user: REJECTED)

    with pytest.raises(
        ProviderUnavailable, match=r"rejected every line of a 3-line request.*configuration"
    ):
        _tier(provider, concurrency=1).classify_batch(_items(["arroz", "papel", "corte"]))

    assert [len(_texts(call.user)) for call in provider.calls] == [3, 1, 1, 1]


def test_a_single_line_request_rejected_ends_without_a_prediction():
    provider = ScriptedProvider(lambda system, user: REJECTED)

    assert _tier(provider).classify_batch(_items(["papel"])) == [[]]
    assert len(provider.calls) == 1


def test_uncertain_attempts_are_settled_at_the_reserved_worst_case():
    budget = FakeBudget()

    def after_two_timeouts(system, user):
        reply = _by_word(system, user)
        return LlmReply(reply.text, reply.usage, reply.stop_reason, uncertain_attempts=2)

    provider = ScriptedProvider(after_two_timeouts)

    _tier(provider, budget=budget).classify_batch(_items(["arroz"]))

    (call,) = provider.calls
    reserved = worst_case(PRICES, system=call.system, user=call.user, max_tokens=call.max_tokens)
    assert budget.events == [("reserve", reserved), ("settle", PRICES.cost(USAGE) + 2 * reserved)]


def test_unavailable_after_uncertain_attempts_settles_them_before_it_propagates():
    budget = FakeBudget()
    provider = ScriptedProvider(
        lambda system, user: ProviderUnavailable("timed out", uncertain_attempts=3)
    )

    with pytest.raises(ProviderUnavailable, match="timed out"):
        _tier(provider, budget=budget).classify_batch(_items(["arroz"]))

    (call,) = provider.calls
    reserved = worst_case(PRICES, system=call.system, user=call.user, max_tokens=call.max_tokens)
    assert budget.events == [("reserve", reserved), ("settle", 3 * reserved)]


def _reserved(call) -> float:
    return worst_case(PRICES, system=call.system, user=call.user, max_tokens=call.max_tokens)


def test_an_unexpected_provider_error_is_unavailable_and_settles_the_worst_case():
    budget = FakeBudget()
    provider = ScriptedProvider(lambda system, user: RuntimeError("the body had no content"))

    with pytest.raises(ProviderUnavailable, match="RuntimeError") as raised:
        _tier(provider, budget=budget).classify_batch(_items(["arroz", "papel"]))

    assert isinstance(raised.value.__cause__, RuntimeError)
    assert "the body had no content" not in str(raised.value)
    (call,) = provider.calls
    assert budget.events == [("reserve", _reserved(call)), ("settle", _reserved(call))]


class FailingSettleBudget(FakeBudget):
    @contextmanager
    def __call__(self, worst_usd: float):
        self.events.append(("reserve", worst_usd))

        def settle(actual_usd: float) -> None:
            self.events.append(("settle", actual_usd))
            raise KeyError("no reservation 'abc'")

        try:
            yield settle
        finally:
            self.events.append(("release", worst_usd))


def test_a_settle_that_fails_after_a_paid_call_is_unavailable():
    budget = FailingSettleBudget()
    provider = ScriptedProvider(_by_word)

    with pytest.raises(ProviderUnavailable, match="KeyError"):
        _tier(provider, budget=budget).classify_batch(_items(["arroz", "papel"]))

    (call,) = provider.calls
    assert budget.events == [
        ("reserve", _reserved(call)),
        ("settle", PRICES.cost(USAGE)),
        ("settle", _reserved(call)),
        ("release", _reserved(call)),
    ]


def test_an_error_before_the_call_is_unavailable_and_releases():
    class RefusingStore(FakeBudget):
        @contextmanager
        def __call__(self, worst_usd: float):
            raise ConnectionError("the spend store is down")
            yield

    provider = ScriptedProvider(_by_word)

    with pytest.raises(ProviderUnavailable, match="ConnectionError"):
        _tier(provider, budget=RefusingStore()).classify_batch(_items(["arroz"]))

    assert provider.calls == []


def test_an_interrupt_is_not_turned_into_unavailable():
    class Interrupted:
        name = "scripted"
        model = "scripted-model"

        def complete(self, system, user, *, max_tokens):
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        _tier(Interrupted(), concurrency=1).classify_batch(_items(["arroz"]))


def test_a_description_answered_once_is_not_asked_again_in_this_process():
    provider = ScriptedProvider(_by_word)
    tier = _tier(provider)

    first = tier.classify_batch(
        [
            ("arroz", {TIER1_CANDIDATES_KEY: [Prediction("alimentos", 0.4)]}),
            ("descuento", {}),
        ]
    )
    second = tier.classify_batch(
        [
            ("arroz", {TIER1_CANDIDATES_KEY: [Prediction("alimentos", 0.7)]}),
            ("descuento", {}),
            ("arroz", {TIER1_CANDIDATES_KEY: [Prediction("papeleria", 0.9)]}),
        ]
    )

    assert len(provider.calls) == 1
    assert first == [[Prediction("alimentos", 0.4)], [Prediction(ABSTAINED, 0.0)]]
    assert second == [
        [Prediction("alimentos", 0.7)],
        [Prediction(ABSTAINED, 0.0)],
        [Prediction("alimentos", 0.0)],
    ]


def test_a_line_left_unreadable_is_asked_again_next_time():
    provider = ScriptedProvider(lambda system, user: _answer([99] * len(_texts(user))))
    tier = _tier(provider)

    assert tier.classify_batch(_items(["papel"])) == [[]]
    assert tier.classify_batch(_items(["papel"])) == [[]]

    assert len(provider.calls) == 2


def test_the_memo_keeps_only_its_most_recent_descriptions():
    provider = ScriptedProvider(_by_word)
    tier = _tier(provider, memo_size=2)

    for text in ("arroz", "papel", "arroz", "corte", "papel", "arroz"):
        tier.classify_batch(_items([text]))

    assert [_texts(call.user) for call in provider.calls] == [
        ["arroz"],
        ["papel"],
        ["corte"],
        ["papel"],
        ["arroz"],
    ]


def test_answers_from_requests_that_finished_before_an_outage_are_memoized():
    def outage_for_cut(system, user):
        return (
            ProviderUnavailable("outage") if "corte" in _texts(user)[0] else _by_word(system, user)
        )

    provider = ScriptedProvider(outage_for_cut)
    tier = _tier(provider, lines_per_request=1, concurrency=1)

    with pytest.raises(ProviderUnavailable):
        tier.classify_batch(_items(["arroz", "corte"]))
    asked = len(provider.calls)
    tier.classify_batch(_items(["arroz"]))

    assert len(provider.calls) == asked
