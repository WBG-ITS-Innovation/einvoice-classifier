from __future__ import annotations

from collections.abc import Iterable, Mapping

from labeling.agreement import check_disjoint, compare
from labeling.corpus_out import LLM_LABEL_SOURCE, RULE_LABEL_SOURCE

CORPUS_SOURCES = frozenset({RULE_LABEL_SOURCE, LLM_LABEL_SOURCE})
GOLD_SOURCE = "hitl_review"


def run_agree(
    corpus_keys: set[str],
    gold_predictions: Mapping[str, str | None],
    gold: Mapping[str, str | None],
    min_agreement: float,
    *,
    corpus_sources: Iterable[str] | None = None,
    disjoint_gold_keys: Iterable[str] | None = None,
) -> tuple[str, bool]:
    if not 0 < min_agreement <= 1:
        raise ValueError(f"min_agreement must be in (0, 1], got {min_agreement}")
    check_disjoint(
        corpus_keys=corpus_keys,
        gold_keys=set(gold if disjoint_gold_keys is None else disjoint_gold_keys),
    )

    lines = []
    passed = True

    if gold_predictions:
        report = compare(gold_predictions, gold)
        missing = len(gold) - len(gold_predictions)
        ok = report.overall >= min_agreement and report.attempted == 1.0
        passed &= ok
        line = (
            f"1. overall agreement={report.overall:.3f} threshold={min_agreement} "
            f"attempted={report.attempted:.3f} {'PASS' if ok else 'FAIL'}"
        )
        if missing:
            line += f" ({missing} gold keys have no prediction)"
        lines.append(line)
        lines.append("2. per-category (reporting only):")
        for category, agreement in sorted(report.per_category.items()):
            lines.append(
                f"   {category}: precision={agreement.precision:.3f} "
                f"recall={agreement.recall:.3f} support={agreement.support}"
            )
    else:
        passed = False
        lines.append("1. overall agreement=n/a (no predictions supplied) FAIL")
        lines.append("2. per-category: n/a (no predictions supplied)")

    if corpus_sources is None:
        lines.append("3. provenance: corpus sources not checked")
    else:
        offenders = sorted(
            {source if isinstance(source, str) else "<missing>" for source in corpus_sources}
            - CORPUS_SOURCES
        )
        if offenders:
            passed = False
            lines.append(
                f"3. provenance: FAIL, corpus sources {offenders} are not in {sorted(CORPUS_SOURCES)}"
            )
        else:
            lines.append("3. provenance: PASS")

    lines.append("4. gold keys disjoint from the corpus: PASS")
    return "\n".join(lines), passed
