from __future__ import annotations

import csv
import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from einvoice.types import ABSTAINED, ClassificationResult, WriteReceipt

FIELDNAMES = (
    "invoice_id",
    "line_no",
    "description",
    "state",
    "final_category",
    "final_confidence",
    "final_source",
    "model_versions",
    "tier_predictions",
    "threshold_band_id",
    "threshold_policy_version",
    "taxonomy_version",
    "error",
    "out_of_scope_reason",
    "intake_rule",
)


def to_row(result: ClassificationResult) -> dict:
    return {
        "invoice_id": result.item.invoice_id,
        "line_no": result.item.line_no,
        "description": result.item.description,
        "state": str(result.state),
        "final_category": result.final_category or "",
        "final_confidence": (
            "" if result.final_confidence is None else f"{result.final_confidence:.6f}"
        ),
        "final_source": result.final_source or "",
        "model_versions": (
            json.dumps(result.model_versions, sort_keys=True) if result.model_versions else ""
        ),
        "tier_predictions": (
            json.dumps(
                {
                    tier: [
                        {"category": p.category, "confidence": p.confidence}
                        for p in predictions
                        if p.category != ABSTAINED
                    ]
                    for tier, predictions in result.tier_predictions.items()
                },
                sort_keys=True,
            )
            if result.tier_predictions
            else ""
        ),
        "threshold_band_id": result.thresholds.band_id if result.thresholds else "",
        "threshold_policy_version": (result.thresholds.policy_version if result.thresholds else ""),
        "taxonomy_version": result.taxonomy_version or "",
        "error": result.error or "",
        "out_of_scope_reason": result.out_of_scope_reason or "",
        "intake_rule": result.intake_rule or "",
    }


@dataclass
class FileOutputSink:
    path: str

    def write(self, results: Iterable[ClassificationResult]) -> WriteReceipt:
        target = Path(self.path)
        written = 0
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            try:
                if target.suffix.lower() == ".jsonl":
                    for result in results:
                        handle.write(json.dumps(to_row(result), ensure_ascii=False) + "\n")
                        written += 1
                else:
                    writer = csv.DictWriter(handle, fieldnames=list(FIELDNAMES))
                    writer.writeheader()
                    for result in results:
                        writer.writerow(to_row(result))
                        written += 1
            except BaseException:
                handle.close()
                temporary.unlink(missing_ok=True)
                raise
        renamed = False
        try:
            os.replace(temporary, target)
            renamed = True
        finally:
            if not renamed:
                temporary.unlink(missing_ok=True)
        return WriteReceipt(written=written, sink=f"file:{self.path}")

    def supports_partial_results(self) -> bool:
        return False


@dataclass(frozen=True)
class MultiSink:
    sinks: tuple

    def write(self, results) -> WriteReceipt:
        batch = list(results)
        parts = tuple(sink.write(batch) for sink in self.sinks)
        return WriteReceipt(written=len(batch), sink="multi", parts=parts)

    def supports_partial_results(self) -> bool:
        return all(sink.supports_partial_results() for sink in self.sinks)
