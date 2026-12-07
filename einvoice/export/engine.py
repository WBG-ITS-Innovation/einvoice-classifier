from __future__ import annotations

import multiprocessing
import os
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from einvoice.cache import CachedResult, InMemoryCache
from einvoice.cascade import CacheCounters, CacheLayer, CacheMode, ItemClassifier
from einvoice.export.answers import Answer, Answered, AnswerKey, Asked
from einvoice.export.columns import Column, RowContext, row
from einvoice.export.inputs import Record
from einvoice.export.journal import JournaledCache
from einvoice.export.trace import Mode, trace
from einvoice.tiers import TierSpec, score_tier
from einvoice.types import Item

THREADS_VARIABLES = ("EINVOICE_EMBEDDING_THREADS", "EINVOICE_TIER3_THREADS")
CacheKey = tuple[str, str]
Seed = tuple[tuple[CacheKey, CachedResult], ...]


@dataclass(frozen=True)
class ChunkTask:
    records: tuple[Record, ...]
    seed: Seed
    answers: tuple[tuple[AnswerKey, Answer], ...]


@dataclass
class ChunkOutcome:
    rows: list[list[object]]
    journal: list[str]
    counters: CacheCounters = field(default_factory=CacheCounters)


@dataclass(frozen=True)
class Engine:
    classifier: ItemClassifier
    mode: Mode
    columns: tuple[Column, ...]
    row_context: RowContext

    @property
    def tiers(self) -> tuple[TierSpec, ...]:
        return self.classifier.tiers

    def prescore(self, items: Sequence[Item]) -> dict[AnswerKey, Answer]:
        first = self.tiers[0]
        asked = Asked(first.classifier)
        probe = replace(
            self.classifier,
            cache=CacheLayer(
                InMemoryCache(),
                normalization=self.classifier.cache.normalization,
                mode=CacheMode.OFF,
            ),
            tiers=(replace(first, classifier=asked),),
        )
        for _ in probe.classify_many(items):
            pass
        keys = list(asked.asked)
        answers = score_tier(first, [asked.asked[key] for key in keys])
        return dict(zip(keys, answers))

    def score_chunk(self, task: ChunkTask) -> ChunkOutcome:
        cache = JournaledCache()
        cache.seed(task.seed)
        layer = CacheLayer(
            cache,
            normalization=self.classifier.cache.normalization,
            mode=self.classifier.cache.mode,
        )
        first, *rest = self.tiers
        tiers = (replace(first, classifier=Answered(first.classifier, dict(task.answers))), *rest)
        classifier = replace(
            self.classifier, cache=layer, tiers=tiers, chunk_size=max(1, len(task.records))
        )
        results = list(classifier.classify_many([record.item for record in task.records]))
        rows = [
            row(traced, self.row_context)
            for traced in trace(task.records, results, tiers, self.mode)
        ]
        return ChunkOutcome(rows=rows, journal=cache.drain(), counters=layer.counters)


class Workers(Protocol):
    def prescore(self, items: Sequence[Item]) -> Future[dict[AnswerKey, Answer]]: ...

    def score_chunk(self, task: ChunkTask) -> Future[ChunkOutcome]: ...

    def close(self) -> None: ...


def _done(compute: Callable[[], Any]) -> Future[Any]:
    future: Future[Any] = Future()
    try:
        future.set_result(compute())
    except BaseException as exc:  # noqa: BLE001 - handed to the caller through the future
        future.set_exception(exc)
    return future


class InProcess:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def prescore(self, items: Sequence[Item]) -> Future[dict[AnswerKey, Answer]]:
        return _done(lambda: self._engine.prescore(items))

    def score_chunk(self, task: ChunkTask) -> Future[ChunkOutcome]:
        return _done(lambda: self._engine.score_chunk(task))

    def close(self) -> None:
        return None


_ENGINE: Engine | None = None


def _watch_parent(parent: int) -> None:
    while os.getppid() == parent:
        time.sleep(1.0)
    os._exit(1)


def _start(build: Callable[[], Engine], threads: int, parent: int) -> None:
    global _ENGINE
    for variable in THREADS_VARIABLES:
        os.environ[variable] = str(threads)
    threading.Thread(target=_watch_parent, args=(parent,), daemon=True).start()
    _ENGINE = build()


def _engine() -> Engine:
    if _ENGINE is None:
        raise RuntimeError("this worker process was started without an engine")
    return _ENGINE


def _prescore(items: Sequence[Item]) -> dict[AnswerKey, Answer]:
    return _engine().prescore(items)


def _score_chunk(task: ChunkTask) -> ChunkOutcome:
    return _engine().score_chunk(task)


class Pool:
    def __init__(self, build: Callable[[], Engine], *, workers: int, threads: int) -> None:
        self._executor = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_start,
            initargs=(build, threads, os.getpid()),
        )

    def prescore(self, items: Sequence[Item]) -> Future[dict[AnswerKey, Answer]]:
        return self._executor.submit(_prescore, list(items))

    def score_chunk(self, task: ChunkTask) -> Future[ChunkOutcome]:
        return self._executor.submit(_score_chunk, task)

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
