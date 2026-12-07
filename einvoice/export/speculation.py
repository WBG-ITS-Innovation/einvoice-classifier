from __future__ import annotations

from collections import deque
from collections.abc import Generator, Iterator, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from itertools import count

from einvoice.cache import CachedResult, lookup_each, put_each
from einvoice.cascade import CacheCounters, CacheLayer
from einvoice.export.answers import Abstaining, Answer, Answered, AnswerKey
from einvoice.export.engine import CacheKey, ChunkOutcome, ChunkTask, Engine, Workers
from einvoice.export.inputs import Record
from einvoice.export.journal import JournaledCache, decode

PRESCORE_ROWS = 4096
Prediction = dict[CacheKey, CachedResult | None]


@dataclass
class CommittedPart:
    records: list[Record]
    rows: list[list[object]]
    journal: list[str]
    chunks: int
    recomputed: int


def _bare(entry: CachedResult | None) -> CachedResult | None:
    return None if entry is None else replace(entry, cached_at=None)


def _same(prediction: Mapping[CacheKey, CachedResult | None], cache: JournaledCache) -> bool:
    return all(
        _bare(entry) == _bare(cache.lookup(key, normalization=normalization))
        for (normalization, key), entry in prediction.items()
    )


class _Overlay:
    def __init__(self, base: JournaledCache) -> None:
        self.base = base
        self.layers: dict[int, dict[CacheKey, CachedResult]] = {}
        self.writing = -1
        self.reads: Prediction = {}
        self.puts: list[tuple[CacheKey, CachedResult | None]] = []

    def lookup(self, normalized_description: str, *, normalization: str) -> CachedResult | None:
        key = (normalization, normalized_description)
        entry = self._find(key)
        self.reads.setdefault(key, entry)
        return entry

    def _find(self, key: CacheKey) -> CachedResult | None:
        for number in sorted(self.layers, reverse=True):
            if key in self.layers[number]:
                return self.layers[number][key]
        return self.base.lookup(key[1], normalization=key[0])

    def put(self, normalized_description: str, result: CachedResult, *, normalization: str) -> None:
        key = (normalization, normalized_description)
        self.layers[self.writing][key] = result
        self.puts.append((key, _bare(result)))

    def lookup_many(
        self, normalized_descriptions: Sequence[str], *, normalization: str
    ) -> dict[str, CachedResult]:
        return lookup_each(self, normalized_descriptions, normalization=normalization)

    def put_many(self, entries: Sequence[tuple[str, CachedResult]], *, normalization: str) -> None:
        put_each(self, entries, normalization=normalization)

    def invalidate(self, filter: object = None) -> int:
        raise NotImplementedError("the simulation never invalidates")


@dataclass
class _Part:
    number: int
    records: list[Record]
    prescores: list[Future[dict[AnswerKey, Answer]]]
    chunks: list[tuple[Record, ...]]
    predictions: list[Prediction] = field(default_factory=list)
    answers: list[tuple[tuple[AnswerKey, Answer], ...]] = field(default_factory=list)
    puts: list[tuple[CacheKey, CachedResult | None]] = field(default_factory=list)
    futures: list[Future[ChunkOutcome]] = field(default_factory=list)


class Speculation:
    def __init__(
        self,
        engine: Engine,
        workers: Workers,
        cache: JournaledCache,
        counters: CacheCounters,
    ) -> None:
        self.engine = engine
        self.workers = workers
        self.cache = cache
        self.counters = counters
        self.chunk_rows = engine.classifier.chunk_size
        self._overlay = _Overlay(cache)

    def parts(self, batches: Iterator[list[Record]]) -> Generator[CommittedPart]:
        pending: deque[_Part] = deque()
        numbers = count()

        def admit() -> None:
            records = next(batches, None)
            if records is not None:
                pending.append(self._admit(next(numbers), records))

        for _ in range(3):
            admit()
        for part in list(pending)[:2]:
            self._dispatch(part)
        while pending:
            part = pending.popleft()
            committed, real = self._commit(part)
            self._overlay.layers.pop(part.number, None)
            if real != part.puts and pending:
                self._redispatch(pending[0])
            admit()
            if len(pending) > 1:
                self._dispatch(pending[1])
            yield committed

    def _admit(self, number: int, records: list[Record]) -> _Part:
        items = [record.item for record in records]
        prescores = [
            self.workers.prescore(items[start : start + PRESCORE_ROWS])
            for start in range(0, len(items), PRESCORE_ROWS)
        ]
        chunks = [
            tuple(records[start : start + self.chunk_rows])
            for start in range(0, len(records), self.chunk_rows)
        ]
        return _Part(number=number, records=records, prescores=prescores, chunks=chunks)

    def _simulate(self, part: _Part) -> None:
        answers: dict[AnswerKey, Answer] = {}
        for future in part.prescores:
            for key, answer in future.result().items():
                answers.setdefault(key, answer)
        first, *rest = self.engine.tiers
        overlay = self._overlay
        simulated = replace(
            self.engine.classifier,
            cache=CacheLayer(
                overlay,
                normalization=self.engine.classifier.cache.normalization,
                mode=self.engine.classifier.cache.mode,
            ),
            tiers=(
                replace(first, classifier=Answered(first.classifier, answers)),
                *(replace(spec, classifier=Abstaining(spec.classifier)) for spec in rest),
            ),
        )
        by_text: dict[str, list[AnswerKey]] = {}
        for key in answers:
            by_text.setdefault(key[0], []).append(key)
        overlay.layers[part.number] = {}
        overlay.writing = part.number
        overlay.puts = []
        part.predictions = []
        part.answers = []
        for chunk in part.chunks:
            overlay.reads = {}
            texts = {
                result.normalized
                for result in simulated.classify_many([record.item for record in chunk])
                if result.normalized is not None
            }
            part.predictions.append(overlay.reads)
            part.answers.append(
                tuple(
                    (key, answers[key]) for text in sorted(texts) for key in by_text.get(text, ())
                )
            )
        part.puts = overlay.puts

    def _task(self, part: _Part, index: int, prediction: Prediction) -> ChunkTask:
        seed = tuple((key, entry) for key, entry in prediction.items() if entry is not None)
        return ChunkTask(records=part.chunks[index], seed=seed, answers=part.answers[index])

    def _dispatch(self, part: _Part) -> None:
        self._simulate(part)
        part.futures = [
            self.workers.score_chunk(self._task(part, index, prediction))
            for index, prediction in enumerate(part.predictions)
        ]

    def _redispatch(self, part: _Part) -> None:
        self._overlay.layers.pop(part.number, None)
        before = part.predictions
        self._simulate(part)
        for index, prediction in enumerate(part.predictions):
            if {k: _bare(v) for k, v in prediction.items()} != {
                k: _bare(v) for k, v in before[index].items()
            }:
                part.futures[index].cancel()
                part.futures[index] = self.workers.score_chunk(self._task(part, index, prediction))

    def _commit(
        self, part: _Part
    ) -> tuple[CommittedPart, list[tuple[CacheKey, CachedResult | None]]]:
        rows: list[list[object]] = []
        journal: list[str] = []
        real: list[tuple[CacheKey, CachedResult | None]] = []
        recomputed = 0
        for index, (prediction, future) in enumerate(zip(part.predictions, part.futures)):
            outcome = future.result()
            if not _same(prediction, self.cache):
                recomputed += 1
                truth = {key: self.cache.lookup(key[1], normalization=key[0]) for key in prediction}
                outcome = self.engine.score_chunk(self._task(part, index, truth))
            self.cache.apply(outcome.journal)
            _add(self.counters, outcome.counters)
            rows.extend(outcome.rows)
            journal.extend(outcome.journal)
            real.extend(_puts(outcome.journal))
        committed = CommittedPart(
            records=part.records,
            rows=rows,
            journal=journal,
            chunks=len(part.futures),
            recomputed=recomputed,
        )
        return committed, real


def _puts(lines: Sequence[str]) -> list[tuple[CacheKey, CachedResult | None]]:
    decoded = []
    for line in lines:
        normalization, key, entry = decode(line)
        decoded.append(((normalization, key), _bare(entry)))
    return decoded


def _add(total: CacheCounters, delta: CacheCounters) -> None:
    for name in ("lookups", "hits", "admitted", "rejected_weak", "rejected_context"):
        setattr(total, name, getattr(total, name) + getattr(delta, name))
