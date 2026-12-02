from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum

from einvoice.cache import CachedResult
from einvoice.context import fingerprint
from einvoice.intake import INTAKE_RULE_SOURCE, IntakeMatch, IntakeRules
from einvoice.normalize import (
    DEFAULT_NORMALIZATION,
    NormalizationConfig,
    behaviour_fingerprint,
    is_numeric_only,
)
from einvoice.normalize import (
    normalize as normalize_text,
)
from einvoice.ports import Cache, StoreUnavailable
from einvoice.tiers import TierSpec, default_tiers, run_tiers
from einvoice.types import ClassificationResult, Item, ItemState, Prediction
from thresholds.routing import admission_reason, resolve_thresholds
from thresholds.schema import ThresholdPolicy, Thresholds

ThresholdResolver = Callable[[Item], Thresholds]
Normalizer = Callable[[str], str]
Prior = Mapping[tuple[str, int], Mapping[str, Sequence[Prediction]]]
PriorVersions = Mapping[tuple[str, int], Mapping[str, str]]

DEFAULT_CHUNK_SIZE = 512


@dataclass(frozen=True)
class ClassifyContext:
    item: Item
    thresholds: Thresholds
    normalized: str
    taxonomy_version: str


@dataclass(frozen=True)
class _PendingWrite:
    context: Mapping
    consumes_context_keys: tuple[str, ...]


@dataclass
class Attempt:
    ctx: ClassifyContext
    tier_predictions: dict[str, list[Prediction]] = field(default_factory=dict)
    model_versions: dict[str, str] = field(default_factory=dict)
    pending_cache_write: _PendingWrite | None = None
    seeded: set[str] = field(default_factory=set)

    def record_tier(self, tier: str, predictions: Sequence[Prediction], version: str) -> None:
        self.tier_predictions[tier] = list(predictions)
        self.model_versions[tier] = version
        self.seeded.discard(tier)

    def _recorded_predictions(self) -> dict[str, list[Prediction]]:
        return {
            tier: predictions
            for tier, predictions in self.tier_predictions.items()
            if tier not in self.seeded
        }

    def _result(
        self,
        *,
        state,
        category=None,
        confidence=None,
        source=None,
        error=None,
        out_of_scope_reason=None,
        intake_rule=None,
    ):
        return ClassificationResult(
            item=self.ctx.item,
            state=state,
            final_category=category,
            final_confidence=confidence,
            final_source=source,
            tier_predictions=self._recorded_predictions(),
            model_versions=self.model_versions,
            taxonomy_version=self.ctx.taxonomy_version,
            thresholds=self.ctx.thresholds,
            error=error,
            out_of_scope_reason=out_of_scope_reason,
            intake_rule=intake_rule,
            normalized=self.ctx.normalized,
        )

    def accepted(self, *, tier, prediction, cacheable, context, consumes_context_keys):
        if cacheable:
            self.pending_cache_write = _PendingWrite(
                context=context, consumes_context_keys=tuple(consumes_context_keys)
            )
        return self._result(
            state=ItemState.DONE,
            category=prediction.category,
            confidence=prediction.confidence,
            source=tier,
        )

    def from_cache(self, entry: CachedResult):
        return ClassificationResult(
            item=self.ctx.item,
            state=ItemState.DONE,
            final_category=entry.category,
            final_confidence=entry.confidence,
            final_source="cache",
            model_versions=dict(entry.model_versions),
            taxonomy_version=entry.taxonomy_version or self.ctx.taxonomy_version,
            thresholds=self.ctx.thresholds,
            normalized=self.ctx.normalized,
            cache_source_tier=entry.source_tier,
        )

    def numeric(self):
        return self._result(state=ItemState.UNCLASSIFIABLE_NUMERIC, source="numeric_fallback")

    def intake_rule(self, match: IntakeMatch, lineage: str):
        self.model_versions[INTAKE_RULE_SOURCE] = lineage
        return self._result(
            state=ItemState.DONE,
            category=match.category,
            confidence=1.0,
            source=INTAKE_RULE_SOURCE,
            intake_rule=match.rule,
        )

    def out_of_scope(self, match: IntakeMatch, lineage: str):
        self.model_versions[INTAKE_RULE_SOURCE] = lineage
        return self._result(
            state=ItemState.OUT_OF_SCOPE,
            source=INTAKE_RULE_SOURCE,
            out_of_scope_reason=match.reason,
            intake_rule=match.rule,
        )

    def exhausted(self, *, deferred: bool):
        return self._result(
            state=ItemState.AWAITING_TIER3 if deferred else ItemState.LOW_CONFIDENCE,
            source=None if deferred else "low_confidence",
        )

    def failed(self, exc: BaseException):
        return self._result(state=ItemState.FAILED, error=f"{type(exc).__name__}: {exc}")


class CacheMode(StrEnum):
    READ_WRITE = "read_write"
    READ_ONLY = "read_only"
    WRITE_ONLY = "write_only"
    OFF = "off"

    @property
    def reads(self) -> bool:
        return self in (CacheMode.READ_WRITE, CacheMode.READ_ONLY)

    @property
    def writes(self) -> bool:
        return self in (CacheMode.READ_WRITE, CacheMode.WRITE_ONLY)


@dataclass
class CacheCounters:
    lookups: int = 0
    hits: int = 0
    admitted: int = 0
    rejected_weak: int = 0
    rejected_context: int = 0

    def as_payload(self) -> dict:
        return {
            "lookups": self.lookups,
            "hits": self.hits,
            "admitted": self.admitted,
            "rejected_weak": self.rejected_weak,
            "rejected_context": self.rejected_context,
        }

    def snapshot(self) -> CacheCounters:
        return replace(self)

    def since(self, baseline: CacheCounters) -> dict:
        return {
            "lookups": self.lookups - baseline.lookups,
            "hits": self.hits - baseline.hits,
            "admitted": self.admitted - baseline.admitted,
            "rejected_weak": self.rejected_weak - baseline.rejected_weak,
            "rejected_context": self.rejected_context - baseline.rejected_context,
        }


class CacheLayer:
    def __init__(
        self,
        cache: Cache,
        *,
        normalization: str,
        mode: CacheMode = CacheMode.READ_WRITE,
        now: Callable[[], datetime] | None = None,
    ):
        self._cache = cache
        self.normalization = normalization
        self.mode = mode
        self._now = now or (lambda: datetime.now(UTC))
        self.counters = CacheCounters()

    def read(self, ctx: ClassifyContext) -> CachedResult | None:
        self.count_lookups(1)
        return self.admit(ctx, self.fetch([ctx]).get(ctx.normalized))

    def count_lookups(self, count: int) -> None:
        if self.mode.reads:
            self.counters.lookups += count

    def fetch(self, contexts: Sequence[ClassifyContext]) -> dict[str, CachedResult]:
        if not self.mode.reads or not contexts:
            return {}
        return self._cache.lookup_many(
            [ctx.normalized for ctx in contexts], normalization=self.normalization
        )

    def admit(self, ctx: ClassifyContext, entry: CachedResult | None) -> CachedResult | None:
        if not self.mode.reads:
            return None
        if entry is None:
            return None
        self.counters.hits += 1

        item_fingerprint = (
            fingerprint(ctx.item.context, entry.context_keys)
            if entry.context_fingerprint is not None
            else None
        )
        reason = admission_reason(
            entry.source_tier,
            entry.confidence,
            ctx.thresholds,
            entry_fingerprint=entry.context_fingerprint,
            item_fingerprint=item_fingerprint,
        )
        if reason == "admitted":
            self.counters.admitted += 1
            return entry
        if reason == "context":
            self.counters.rejected_context += 1
        else:
            self.counters.rejected_weak += 1
        return None

    def write(self, attempt: Attempt, result: ClassificationResult) -> bool:
        entry = self.entry(attempt, result)
        if entry is None:
            return False
        self.store([(attempt.ctx.normalized, entry)])
        return True

    def entry(self, attempt: Attempt, result: ClassificationResult) -> CachedResult | None:
        pending = attempt.pending_cache_write
        if not self.mode.writes or pending is None or result.state is not ItemState.DONE:
            return None
        return CachedResult(
            category=result.final_category,
            confidence=result.final_confidence,
            source_tier=result.final_source,
            context_fingerprint=fingerprint(pending.context, pending.consumes_context_keys),
            context_keys=tuple(pending.consumes_context_keys),
            model_versions=dict(attempt.model_versions),
            taxonomy_version=attempt.ctx.taxonomy_version,
            cached_at=self._now(),
        )

    def store(self, entries: Sequence[tuple[str, CachedResult]]) -> None:
        if entries:
            self._cache.put_many(entries, normalization=self.normalization)


@dataclass(frozen=True)
class ItemClassifier:
    resolve_thresholds: ThresholdResolver
    normalize: Normalizer
    cache: CacheLayer
    tiers: tuple[TierSpec, ...]
    taxonomy_version: str
    deferred: bool
    chunk_size: int = DEFAULT_CHUNK_SIZE
    intake_rules: IntakeRules | None = None

    def classify(self, item: Item) -> ClassificationResult:
        (result,) = self.classify_many([item])
        return result

    def classify_many(
        self,
        items: Iterable[Item],
        *,
        prior: Prior | None = None,
        prior_versions: PriorVersions | None = None,
    ) -> Iterator[ClassificationResult]:
        for results in self.classify_chunks(items, prior=prior, prior_versions=prior_versions):
            yield from results

    def classify_chunks(
        self,
        items: Iterable[Item],
        *,
        prior: Prior | None = None,
        prior_versions: PriorVersions | None = None,
    ) -> Iterator[list[ClassificationResult]]:
        for chunk in _chunked(items, self.chunk_size):
            yield self._classify_chunk(chunk, prior or {}, prior_versions or {})

    def _classify_chunk(
        self, items: list[Item], prior: Prior, prior_versions: PriorVersions
    ) -> list[ClassificationResult]:
        results: list[ClassificationResult | None] = [None] * len(items)
        attempts: list[Attempt | None] = [None] * len(items)

        for index, item in enumerate(items):
            try:
                key = (item.invoice_id, item.line_no)
                seeded = {
                    tier: list(predictions) for tier, predictions in prior.get(key, {}).items()
                }
                attempts[index] = Attempt(
                    ctx=ClassifyContext(
                        item=item,
                        thresholds=self.resolve_thresholds(item),
                        normalized=self.normalize(item.description),
                        taxonomy_version=self.taxonomy_version,
                    ),
                    tier_predictions=seeded,
                    model_versions=dict(prior_versions.get(key, {})),
                    seeded=set(seeded),
                )
            except Exception as exc:  # noqa: BLE001 - per-item containment
                results[index] = _failure(item, None, self.taxonomy_version, exc)

        for round_ in _rounds(attempts):
            self._run_round(round_, attempts, results)

        return results

    def _run_round(
        self,
        indices: Sequence[int],
        attempts: Sequence[Attempt | None],
        results: list[ClassificationResult | None],
    ) -> None:
        live = {index: attempt for index in indices if (attempt := attempts[index]) is not None}
        unsettled = [index for index in live if not self._settle(live[index], index, results)]
        self.cache.count_lookups(len(unsettled))
        found = self._fetch(unsettled, live, results)
        pending: list[int] = []
        for index in unsettled:
            attempt = live[index]
            if results[index] is not None:
                continue
            try:
                entry = self.cache.admit(attempt.ctx, found.get(attempt.ctx.normalized))
                if entry is not None:
                    results[index] = attempt.from_cache(entry)
                    continue
                pending.append(index)
            except Exception as exc:  # noqa: BLE001 - per-item containment
                results[index] = attempt.failed(exc)
        self._score(pending, live, results)

    def _settle(
        self, attempt: Attempt, index: int, results: list[ClassificationResult | None]
    ) -> bool:
        try:
            if is_numeric_only(attempt.ctx.normalized):
                results[index] = attempt.numeric()
                return True
            if self.intake_rules is not None:
                match = self.intake_rules.match(attempt.ctx.item.description)
                if match is not None:
                    lineage = self.intake_rules.lineage
                    results[index] = (
                        attempt.intake_rule(match, lineage)
                        if match.category is not None
                        else attempt.out_of_scope(match, lineage)
                    )
                    return True
        except Exception as exc:  # noqa: BLE001 - per-item containment
            results[index] = attempt.failed(exc)
            return True
        return False

    def _score(
        self,
        pending: Sequence[int],
        live: Mapping[int, Attempt],
        results: list[ClassificationResult | None],
    ) -> None:
        scored = run_tiers([live[index] for index in pending], self.tiers, deferred=self.deferred)
        writes: list[int] = []
        entries: list[tuple[str, CachedResult]] = []
        for index, result in zip(pending, scored):
            results[index] = result
            try:
                entry = self.cache.entry(live[index], result)
            except Exception as exc:  # noqa: BLE001 - per-item containment
                results[index] = live[index].failed(exc)
                continue
            if entry is not None:
                writes.append(index)
                entries.append((live[index].ctx.normalized, entry))
        self._store(writes, entries, live, results)

    def _fetch(
        self,
        indices: Sequence[int],
        live: Mapping[int, Attempt],
        results: list[ClassificationResult | None],
    ) -> dict[str, CachedResult]:
        try:
            return self.cache.fetch([live[index].ctx for index in indices])
        except StoreUnavailable:
            raise
        except Exception:  # noqa: BLE001 - retried one item at a time, so only a failing item fails
            found: dict[str, CachedResult] = {}
            for index in indices:
                try:
                    found.update(self.cache.fetch([live[index].ctx]))
                except Exception as exc:  # noqa: BLE001 - per-item containment
                    results[index] = live[index].failed(exc)
            return found

    def _store(
        self,
        indices: Sequence[int],
        entries: Sequence[tuple[str, CachedResult]],
        live: Mapping[int, Attempt],
        results: list[ClassificationResult | None],
    ) -> None:
        try:
            self.cache.store(entries)
        except StoreUnavailable:
            raise
        except Exception:  # noqa: BLE001 - retried one item at a time, so only a failing item fails
            for index, entry in zip(indices, entries):
                try:
                    self.cache.store([entry])
                except Exception as exc:  # noqa: BLE001 - per-item containment
                    results[index] = live[index].failed(exc)


def _chunked(items: Iterable[Item], size: int) -> Iterator[list[Item]]:
    chunk: list[Item] = []
    for item in items:
        chunk.append(item)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _rounds(attempts: Sequence[Attempt | None]) -> list[list[int]]:
    seen: Counter[str] = Counter()
    rounds: list[list[int]] = []
    for index, attempt in enumerate(attempts):
        if attempt is None:
            continue
        number = seen[attempt.ctx.normalized]
        seen[attempt.ctx.normalized] += 1
        while len(rounds) <= number:
            rounds.append([])
        rounds[number].append(index)
    return rounds


def _failure(item, ctx, taxonomy_version, exc) -> ClassificationResult:
    if ctx is not None:
        return Attempt(ctx=ctx).failed(exc)
    return ClassificationResult(
        item=item,
        state=ItemState.FAILED,
        final_category=None,
        final_confidence=None,
        final_source=None,
        taxonomy_version=taxonomy_version,
        thresholds=None,
        error=f"{type(exc).__name__}: {exc}",
    )


def build_item_classifier(
    *,
    cache: Cache,
    taxonomy_version: str,
    tiers: Sequence[TierSpec],
    policy: ThresholdPolicy | None = None,
    resolve_thresholds: ThresholdResolver | None = None,
    normalization: NormalizationConfig = DEFAULT_NORMALIZATION,
    defer_when_exhausted: bool | None = None,
    cache_mode: CacheMode = CacheMode.READ_WRITE,
    strict_unknown_value: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    intake_rules: IntakeRules | None = None,
) -> ItemClassifier:
    if resolve_thresholds is None:
        if policy is None:
            raise ValueError("pass either policy= or resolve_thresholds=")
        resolve_thresholds = _amount_based_resolver(
            policy, strict_unknown_value=strict_unknown_value
        )

    if not tiers:
        raise ValueError("tiers must not be empty")

    if chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, got {chunk_size}")

    if defer_when_exhausted is None:
        defer_when_exhausted = not any(spec.threshold == "tau3" for spec in tiers)

    return ItemClassifier(
        resolve_thresholds=resolve_thresholds,
        normalize=_normalizer(normalization),
        cache=CacheLayer(
            cache, normalization=behaviour_fingerprint(normalization), mode=cache_mode
        ),
        tiers=tuple(tiers),
        taxonomy_version=taxonomy_version,
        deferred=defer_when_exhausted,
        chunk_size=chunk_size,
        intake_rules=intake_rules,
    )


def _amount_based_resolver(
    policy: ThresholdPolicy, *, strict_unknown_value: bool = False
) -> ThresholdResolver:
    def resolve(item: Item) -> Thresholds:
        return resolve_thresholds(
            policy,
            item.line_value,
            item.currency,
            strict_unknown_value=strict_unknown_value,
        )

    return resolve


def _normalizer(config: NormalizationConfig) -> Normalizer:
    def run(text: str) -> str:
        return normalize_text(text, config)

    return run


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "Attempt",
    "CacheLayer",
    "CacheMode",
    "ClassifyContext",
    "ItemClassifier",
    "TierSpec",
    "build_item_classifier",
    "default_tiers",
]
