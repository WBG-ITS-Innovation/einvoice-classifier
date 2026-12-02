from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import AbstractContextManager
from threading import Event, Lock

from einvoice.llm.prompt import (
    ABSTAIN_CODE,
    AnswerError,
    build_prompt,
    parse_codes,
    split_prompt,
    strip_fence,
)
from einvoice.llm.provider import REJECTED, LlmProvider, ProviderUnavailable
from einvoice.llm.spend import Prices, reply_tokens, worst_case
from einvoice.tiers import RAW_DESCRIPTION_KEY, TIER1_CANDIDATES_KEY, TierUnavailable
from einvoice.types import ABSTAINED, Prediction
from taxonomy.schema import Taxonomy

Budget = Callable[[float], AbstractContextManager[Callable[[float], None]]]

UNREADABLE_STOPS = ("max_tokens", "refusal", REJECTED)
DEFAULT_MEMO_SIZE = 100_000

_MALFORMED = object()


class _Stopped(Exception): ...


def agreement_confidence(category: str | None, tier1: Sequence[Prediction]) -> float | None:
    if category is None or category == ABSTAINED:
        return None
    if tier1 and tier1[0].category == category:
        return tier1[0].confidence
    return 0.0


def _asked(text: str, context: Mapping) -> str:
    raw = (context.get(RAW_DESCRIPTION_KEY) or "").strip()
    return raw or text


class LlmTier3Classifier:
    def __init__(
        self,
        provider: LlmProvider,
        taxonomy: Taxonomy,
        *,
        excerpts: Mapping[str, str] | None,
        rule: str | None,
        lines_per_request: int,
        concurrency: int,
        budget: Budget,
        prices: Prices,
        effort: str,
        memo_size: int = DEFAULT_MEMO_SIZE,
    ):
        if memo_size < 0:
            raise ValueError(f"memo_size must not be negative, not {memo_size}")
        if lines_per_request < 1:
            raise ValueError(f"lines_per_request must be at least 1, not {lines_per_request}")
        if concurrency < 1:
            raise ValueError(f"concurrency must be at least 1, not {concurrency}")
        reply_tokens(1, effort)
        known = taxonomy.by_id()
        unknown = sorted(set(excerpts or {}) - set(known))
        if unknown:
            raise ValueError(f"excerpts name a category the taxonomy lacks: {unknown[0]!r}")
        self._provider = provider
        self._taxonomy = taxonomy
        self._excerpts = dict(excerpts or {})
        self._rule = rule
        self._lines = lines_per_request
        self._concurrency = concurrency
        self._budget = budget
        self._prices = prices
        self._effort = effort
        self._system = split_prompt(self._render([])).system
        self._by_code = {c.source_code: c.id for c in taxonomy.categories}
        sha8 = hashlib.sha256(self._system.encode("utf-8")).hexdigest()[:8]
        self._version = f"llm-{provider.name}-{provider.model}-{sha8}-{effort}-l{lines_per_request}"
        self._memo: OrderedDict[str, str] = OrderedDict()
        self._memo_size = memo_size
        self._memo_lock = Lock()

    @property
    def name(self) -> str:
        return f"llm-{self._provider.name}"

    @property
    def version(self) -> str:
        return self._version

    @property
    def taxonomy_version(self) -> str:
        return self._taxonomy.version

    @property
    def supports_batching(self) -> bool:
        return True

    @property
    def consumes_context_keys(self) -> tuple[str, ...]:
        return ()

    def classify(self, text: str, context: Mapping) -> list[Prediction]:
        return self.classify_batch([(text, context)])[0]

    def classify_batch(self, items: Sequence[tuple[str, Mapping]]) -> list[list[Prediction]]:
        try:
            return self._classify_batch(items)
        except TierUnavailable:
            raise
        except Exception as exc:
            raise ProviderUnavailable(f"the LLM tier failed with {type(exc).__name__}") from exc

    def _classify_batch(self, items: Sequence[tuple[str, Mapping]]) -> list[list[Prediction]]:
        known, wanted = self._split_remembered(items)
        chunks = [
            wanted[start : start + self._lines] for start in range(0, len(wanted), self._lines)
        ]
        if chunks:
            self._ask(items, chunks, known)
        return [self._prediction(known.get(text), context) for text, context in items]

    def _split_remembered(
        self, items: Sequence[tuple[str, Mapping]]
    ) -> tuple[dict[str, str], list[int]]:
        known: dict[str, str] = {}
        asking: dict[str, int] = {}
        for index, (text, _) in enumerate(items):
            if not text.strip() or text in known or text in asking:
                continue
            remembered = self._recall(text)
            if remembered is None:
                asking[text] = index
            else:
                known[text] = remembered
        return known, list(asking.values())

    def _ask(
        self,
        items: Sequence[tuple[str, Mapping]],
        chunks: list[list[int]],
        known: dict[str, str],
    ) -> None:
        error: BaseException | None = None
        stop = Event()
        with ThreadPoolExecutor(max_workers=min(self._concurrency, len(chunks))) as pool:
            futures = {
                pool.submit(self._answer, [_asked(*items[i]) for i in chunk], stop): chunk
                for chunk in chunks
            }
            for future in as_completed(futures):
                if future.cancelled():
                    continue
                failure = future.exception()
                if failure is None:
                    self._learn(items, futures[future], future.result(), known)
                elif error is None and not isinstance(failure, _Stopped):
                    error = failure
                    for pending in futures:
                        pending.cancel()
        if error is not None:
            raise error

    def _learn(
        self,
        items: Sequence[tuple[str, Mapping]],
        chunk: list[int],
        answers: list[str | None],
        known: dict[str, str],
    ) -> None:
        for index, category in zip(chunk, answers):
            if category is not None:
                known[items[index][0]] = category
                self._remember(items[index][0], category)

    def _recall(self, text: str) -> str | None:
        with self._memo_lock:
            category = self._memo.get(text)
            if category is not None:
                self._memo.move_to_end(text)
            return category

    def _remember(self, text: str, category: str) -> None:
        if not self._memo_size:
            return
        with self._memo_lock:
            self._memo[text] = category
            self._memo.move_to_end(text)
            while len(self._memo) > self._memo_size:
                self._memo.popitem(last=False)

    def _prediction(self, category: str | None, context: Mapping) -> list[Prediction]:
        if category is None:
            return []
        if category == ABSTAINED:
            return [Prediction(ABSTAINED, 0.0)]
        tier1 = context.get(TIER1_CANDIDATES_KEY) or []
        return [Prediction(category, agreement_confidence(category, tier1))]

    def _answer(self, texts: Sequence[str], stop: Event) -> list[str | None]:
        try:
            results, rejected = self._request(texts, stop)
            if len(texts) > 1:
                alone_rejected = 0
                for slot, result in enumerate(results):
                    if result is _MALFORMED:
                        (results[slot],), alone = self._request([texts[slot]], stop)
                        alone_rejected += alone
                if rejected and alone_rejected == len(texts):
                    raise ProviderUnavailable(
                        f"the deployment rejected every line of a {len(texts)}-line request, each "
                        f"asked alone too, which is likely a configuration fault rather than the lines"
                    )
        except BaseException:
            stop.set()
            raise
        return [None if result is _MALFORMED else result for result in results]

    def _render(self, texts: Sequence[str]) -> str:
        return build_prompt(self._taxonomy, texts, excerpts=self._excerpts, rule=self._rule)

    def _request(self, texts: Sequence[str], stop: Event) -> tuple[list, bool]:
        parts = split_prompt(self._render(texts))
        if parts.system != self._system:
            raise ValueError(
                "the prompt's leading block varies with its items, which would defeat the prompt cache"
            )
        max_tokens = reply_tokens(len(texts), self._effort)
        if stop.is_set():
            raise _Stopped()
        worst = worst_case(
            self._prices, system=parts.system, user=parts.user, max_tokens=max_tokens
        )
        with self._budget(worst) as settle:
            try:
                reply = self._provider.complete(parts.system, parts.user, max_tokens=max_tokens)
                settle(self._prices.cost(reply.usage) + reply.uncertain_attempts * worst)
            except ProviderUnavailable as unavailable:
                if unavailable.uncertain_attempts:
                    settle(unavailable.uncertain_attempts * worst)
                raise
            except Exception:
                settle(worst)
                raise
        if reply.stop_reason in UNREADABLE_STOPS:
            return [_MALFORMED] * len(texts), reply.stop_reason == REJECTED
        body, _ = strip_fence(reply.text)
        try:
            codes = parse_codes(body, len(texts))
        except AnswerError:
            return [_MALFORMED] * len(texts), False
        answers = [
            ABSTAINED if code == ABSTAIN_CODE else self._by_code.get(code, _MALFORMED)
            for code in codes
        ]
        return answers, False
