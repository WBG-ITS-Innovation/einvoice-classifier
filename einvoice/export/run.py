from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
import shutil
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from einvoice.cascade import DEFAULT_CHUNK_SIZE, CacheCounters, ItemClassifier
from einvoice.export.columns import Column, RowContext
from einvoice.export.engine import Engine, InProcess, Workers
from einvoice.export.inputs import ReadCounts, Record
from einvoice.export.journal import JournaledCache
from einvoice.export.speculation import CommittedPart, Speculation
from einvoice.export.trace import Mode
from einvoice.tiers import TierSpec

FORMAT = "predictions-export-v1"
DEFAULT_PART_ROWS = 51_200
CHUNK_ROWS = DEFAULT_CHUNK_SIZE
PART_LEVEL = 1
FINAL_LEVEL = 6
CHECKPOINT = "checkpoint.json"
MANIFEST = "manifest.json"
CODEBOOK = "CODEBOOK.md"
RUN_LOG = "run-log.jsonl"
LOCK = ".export.lock"
PARTS = "parts"


class ExportRefused(Exception): ...


@dataclass(frozen=True)
class ExportJob:
    out: Path
    records: Callable[[ReadCounts], Iterator[Record]]
    total_records: int
    classifier: ItemClassifier
    cache: JournaledCache
    tiers: tuple[TierSpec, ...]
    mode: Mode
    columns: tuple[Column, ...]
    row_context: RowContext
    parameters: Mapping[str, Any]
    codebook: Callable[[Mapping[str, Any]], str]
    code_commit: str | None = None
    name: str = "predictions"
    part_rows: int = DEFAULT_PART_ROWS
    log: Callable[[str], None] = print
    stop_after_parts: int | None = None
    start_workers: Callable[[Engine], Workers] = InProcess


@dataclass
class _Session:
    started: float
    first_record: int
    rows: int = 0


@dataclass
class _State:
    parts: list[dict[str, Any]] = field(default_factory=list)
    by_status: Counter[str] = field(default_factory=Counter)
    by_decided_by: Counter[str] = field(default_factory=Counter)
    rows: int = 0
    code_commit: str | None = None
    read_counts: dict[str, int] = field(default_factory=dict)

    @property
    def last_record(self) -> int:
        return self.parts[-1]["last_record"] if self.parts else 0


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def _atomic_bytes(target: Path, write: Callable[[io.BufferedWriter], None]) -> None:
    temporary = target.with_name(f".{target.name}.tmp")
    try:
        with open(temporary, "wb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_text(target: Path, text: str) -> None:
    def write(handle: io.BufferedWriter) -> None:
        handle.write(text.encode("utf-8"))

    _atomic_bytes(target, write)


def _json(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def csv_writer(handle: io.TextIOBase) -> Any:
    return csv.writer(handle, lineterminator="\n", quoting=csv.QUOTE_STRINGS)


def _write_gzip_csv(
    rows: Iterable[Sequence[object]], level: int
) -> Callable[[io.BufferedWriter], None]:
    def write(handle: io.BufferedWriter) -> None:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=handle, mtime=0, compresslevel=level
        ) as z:
            text = io.TextIOWrapper(z, encoding="utf-8", newline="")
            csv_writer(text).writerows(rows)
            text.flush()
            text.detach()

    return write


def _write_gzip_lines(lines: Sequence[str]) -> Callable[[io.BufferedWriter], None]:
    def write(handle: io.BufferedWriter) -> None:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=handle, mtime=0, compresslevel=PART_LEVEL
        ) as z:
            for line in lines:
                z.write(line.encode("utf-8") + b"\n")

    return write


class Export:
    def __init__(self, job: ExportJob) -> None:
        self.job = job
        self.out = job.out
        self.parts_dir = job.out / PARTS

    def run(self) -> dict[str, Any]:
        self.out.mkdir(parents=True, exist_ok=True)
        if (self.out / MANIFEST).exists():
            raise ExportRefused(
                f"{self.out} already holds a finished export; give a new --out to run another"
            )
        self._lock()
        try:
            state = self._resume()
            self._event({"event": "start", "resumed_after_part": len(state.parts)})
            finished = self._produce(state)
            if not finished:
                self._event({"event": "stopped", "parts": len(state.parts)})
                return {"finished": False, "parts": len(state.parts), "rows": state.rows}
            manifest = self._assemble(state)
            self._event({"event": "finished", "rows": state.rows})
            return manifest
        finally:
            (self.out / LOCK).unlink(missing_ok=True)

    def _lock(self) -> None:
        lock = self.out / LOCK
        if lock.exists():
            holder = lock.read_text(encoding="utf-8").strip()
            if holder.isdigit() and _alive(int(holder)):
                raise ExportRefused(
                    f"process {holder} is already exporting into {self.out}; stop it first"
                )
            lock.unlink()
        with open(lock, "x", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()}\n")

    def _event(self, payload: dict[str, Any]) -> None:
        with open(self.out / RUN_LOG, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"at": _now(), "pid": os.getpid(), **payload}) + "\n")

    def _resume(self) -> _State:
        self.parts_dir.mkdir(exist_ok=True)
        for stray in (*self.out.glob(".*.tmp"), *self.parts_dir.glob(".*.tmp")):
            stray.unlink()
        path = self.out / CHECKPOINT
        if not path.exists():
            if any(self.parts_dir.iterdir()):
                raise ExportRefused(
                    f"{self.parts_dir} holds parts but {path} is missing; "
                    "give a new --out rather than mix runs"
                )
            return _State(code_commit=self.job.code_commit)
        saved = json.loads(path.read_text(encoding="utf-8"))
        self._check_parameters(saved["parameters"])
        state = _State(
            parts=list(saved["parts"]),
            by_status=Counter(saved["by_status"]),
            by_decided_by=Counter(saved["by_decided_by"]),
            rows=saved["rows"],
            code_commit=saved.get("code_commit"),
        )
        self._verify_and_replay(state)
        self.job.classifier.cache.counters = CacheCounters(**saved["cache_counters"])
        if self.job.code_commit != state.code_commit:
            self.job.log(
                f"warning: resuming a run started at commit {state.code_commit} "
                f"from commit {self.job.code_commit}"
            )
        return state

    def _check_parameters(self, saved: Mapping[str, Any]) -> None:
        current = json.loads(json.dumps(self.job.parameters, sort_keys=True))
        if saved == current:
            return
        changed = sorted(
            key for key in set(saved) | set(current) if saved.get(key) != current.get(key)
        )
        raise ExportRefused(
            f"{self.out} holds a run started with different settings ({', '.join(changed)}); "
            "repeat the original command to resume it, or give a new --out"
        )

    def _verify_and_replay(self, state: _State) -> None:
        kept = set()
        for part in state.parts:
            for kind in ("csv", "cache"):
                path = self.parts_dir / part[f"{kind}_file"]
                if not path.exists() or _sha256(path) != part[f"{kind}_sha256"]:
                    raise ExportRefused(
                        f"{path} is missing or does not match its checkpoint; the run cannot "
                        "resume safely, so give a new --out"
                    )
                kept.add(path.name)
            with gzip.open(self.parts_dir / part["cache_file"], "rt", encoding="utf-8") as handle:
                self.job.cache.replay(handle)
        for path in self.parts_dir.iterdir():
            if path.name not in kept:
                path.unlink()

    def _produce(self, state: _State) -> bool:
        job = self.job
        counts = ReadCounts()
        session = _Session(started=time.monotonic(), first_record=state.last_record)
        engine = Engine(
            classifier=job.classifier,
            mode=job.mode,
            columns=job.columns,
            row_context=job.row_context,
        )
        workers = job.start_workers(engine)
        try:
            speculation = Speculation(engine, workers, job.cache, job.classifier.cache.counters)
            with closing(speculation.parts(self._batches(state, counts))) as parts:
                for part in parts:
                    session.rows += len(part.rows)
                    self._write_part(state, part, session)
                    if self._told_to_stop(state):
                        return False
        finally:
            workers.close()
        state.read_counts = counts.as_payload()
        return True

    def _batches(self, state: _State, counts: ReadCounts) -> Iterator[list[Record]]:
        batch: list[Record] = []
        for record in self.job.records(counts):
            if record.number <= state.last_record:
                continue
            batch.append(record)
            if len(batch) == self.job.part_rows:
                yield batch
                batch = []
        if batch:
            yield batch

    def _told_to_stop(self, state: _State) -> bool:
        limit = self.job.stop_after_parts
        return limit is not None and len(state.parts) >= limit

    def _write_part(self, state: _State, part: CommittedPart, session: _Session) -> None:
        job = self.job
        status, decided_by = _index(job.columns, "status"), _index(job.columns, "decided_by")
        for values in part.rows:
            state.by_status[str(values[status])] += 1
            state.by_decided_by[str(values[decided_by] or "none")] += 1
        number = len(state.parts) + 1
        csv_file, cache_file = f"part-{number:05d}.csv.gz", f"cache-{number:05d}.jsonl.gz"
        _atomic_bytes(self.parts_dir / csv_file, _write_gzip_csv(part.rows, PART_LEVEL))
        _atomic_bytes(self.parts_dir / cache_file, _write_gzip_lines(part.journal))
        state.rows += len(part.rows)
        state.parts.append(
            {
                "number": number,
                "rows": len(part.rows),
                "last_record": part.records[-1].number,
                "chunks": part.chunks,
                "recomputed_chunks": part.recomputed,
                "csv_file": csv_file,
                "csv_sha256": _sha256(self.parts_dir / csv_file),
                "cache_file": cache_file,
                "cache_sha256": _sha256(self.parts_dir / cache_file),
            }
        )
        self._checkpoint(state)
        self._progress(state, session)

    def _checkpoint(self, state: _State) -> None:
        payload = {
            "format": FORMAT,
            "parameters": self.job.parameters,
            "code_commit": state.code_commit,
            "parts": state.parts,
            "rows": state.rows,
            "by_status": dict(state.by_status),
            "by_decided_by": dict(state.by_decided_by),
            "cache_counters": self.job.classifier.cache.counters.as_payload(),
        }
        _atomic_text(self.out / CHECKPOINT, _json(payload))

    def _progress(self, state: _State, session: _Session) -> None:
        elapsed = max(time.monotonic() - session.started, 1e-9)
        last = state.last_record
        total = self.job.total_records
        rate = session.rows / elapsed
        eta = eta_seconds(total=total, last=last, first=session.first_record, elapsed=elapsed)
        self.job.log(
            f"part {len(state.parts)}: {state.rows:,} rows, record {last:,} of {total:,} "
            f"({100 * last / total if total else 100:.1f}%), {rate:,.0f} lines/s this session, "
            f"ETA {_duration(eta)}"
        )
        self._event(
            {
                "event": "part",
                "number": len(state.parts),
                "rows": state.rows,
                "record": last,
                "recomputed_chunks": state.parts[-1]["recomputed_chunks"],
            }
        )

    def _assemble(self, state: _State) -> dict[str, Any]:
        job = self.job
        final = self.out / f"{job.name}.csv.gz"

        def write(handle: io.BufferedWriter) -> None:
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=handle, mtime=0, compresslevel=FINAL_LEVEL
            ) as z:
                header = io.StringIO()
                csv_writer(header).writerow([column.name for column in job.columns])
                z.write(header.getvalue().encode("utf-8"))
                for part in state.parts:
                    with gzip.open(self.parts_dir / part["csv_file"], "rb") as source:
                        shutil.copyfileobj(source, z, 1 << 20)

        _atomic_bytes(final, write)
        manifest: dict[str, Any] = {
            "format": FORMAT,
            "run_id": job.row_context.run_id,
            "code_commit": state.code_commit,
            "parameters": job.parameters,
            "rows": state.rows,
            "input": state.read_counts,
            "by_status": dict(sorted(state.by_status.items())),
            "by_decided_by": dict(sorted(state.by_decided_by.items())),
            "cache": job.classifier.cache.counters.as_payload(),
            "cache_entries": len(job.cache),
            "chunks": {
                "scored": sum(part.get("chunks", 0) for part in state.parts),
                "recomputed": sum(part.get("recomputed_chunks", 0) for part in state.parts),
            },
            "columns": [{"name": c.name, "type": c.type} for c in job.columns],
            "files": {
                final.name: {
                    "sha256": _sha256(final),
                    "bytes": final.stat().st_size,
                    "rows": state.rows,
                }
            },
        }
        codebook = self.out / CODEBOOK
        _atomic_text(codebook, job.codebook(manifest))
        manifest["files"][CODEBOOK] = {
            "sha256": _sha256(codebook),
            "bytes": codebook.stat().st_size,
        }
        _atomic_text(self.out / MANIFEST, _json(manifest))
        shutil.rmtree(self.parts_dir)
        (self.out / CHECKPOINT).unlink()
        return manifest


def eta_seconds(*, total: int, last: int, first: int, elapsed: float) -> float:
    done = last - first
    if done <= 0 or elapsed <= 0:
        return float("inf")
    return max(total - last, 0) * elapsed / done


def _index(columns: tuple[Column, ...], name: str) -> int:
    return next(i for i, column in enumerate(columns) if column.name == name)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _duration(seconds: float) -> str:
    if seconds == float("inf"):
        return "unknown"
    minutes = int(seconds // 60)
    return f"{minutes // 60}h{minutes % 60:02d}m"
