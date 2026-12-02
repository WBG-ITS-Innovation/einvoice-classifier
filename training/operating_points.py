from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import yaml

from einvoice.llm.tier import agreement_confidence
from einvoice.normalize import is_numeric_only
from einvoice.tier_evaluate import DECLINED, _answers
from einvoice.types import Prediction
from thresholds.schema import ThresholdPolicy

GRID = tuple(round(i / 100, 2) for i in range(101))
TARGETS = {"low": 0.85, "standard": 0.90, "high": 0.95, "critical": 0.97}
UNREACHABLE = 1.0
ANSWERS_CONDITION = "excerpts@50"
FALLBACK_OPENING = "No threshold meets the "


@dataclass(frozen=True)
class ScoredRow:
    key: str
    side: str
    gold: str | None
    reached: bool
    t1: str
    t1_conf: float
    t3: str | None
    t3_conf: float | None


@dataclass(frozen=True)
class BandChoice:
    tau1: float
    tau1_admitted: int
    tau1_lower: float
    tau3: float
    tau3_admitted: int
    tau3_lower: float
    unreachable: tuple[str, ...]


def wilson_lower(successes: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = successes / n
    denominator = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / denominator


def lowest_meeting(
    scored: Sequence[tuple[float, bool]], target: float, grid: Sequence[float] = GRID
) -> tuple[float, int, float] | None:
    for tau in sorted(grid):
        admitted = [right for confidence, right in scored if confidence >= tau]
        lower = wilson_lower(sum(admitted), len(admitted))
        if admitted and lower >= target:
            return tau, len(admitted), lower
    return None


def _choose(scored: Sequence[tuple[float, bool]], target: float) -> tuple[float, int, float, bool]:
    found = lowest_meeting(scored, target)
    if found is None:
        admitted = [right for confidence, right in scored if confidence >= UNREACHABLE]
        return UNREACHABLE, len(admitted), wilson_lower(sum(admitted), len(admitted)), True
    return (*found, False)


def select(
    rows: Sequence[ScoredRow],
    targets: Mapping[str, float],
    tau3_targets: Mapping[str, float] | None = None,
) -> dict[str, BandChoice]:
    tune = [r for r in rows if r.side == "tune" and r.reached]
    choices = {}
    for band, target in targets.items():
        tau1, admitted1, lower1, miss1 = _choose(
            [(r.t1_conf, r.t1 == r.gold) for r in tune], target
        )
        residual = [r for r in tune if r.t1_conf < tau1 and r.t3 is not None]
        tau3, admitted3, lower3, miss3 = _choose(
            [(r.t3_conf, r.t3 == r.gold) for r in residual], (tau3_targets or targets)[band]
        )
        unreachable = tuple(name for name, missed in (("tau1", miss1), ("tau3", miss3)) if missed)
        choices[band] = BandChoice(tau1, admitted1, lower1, tau3, admitted3, lower3, unreachable)
    return choices


def load_tier3_answers(
    run_dirs: Sequence[str], condition: str = ANSWERS_CONDITION
) -> dict[str, str | None]:
    answers: dict[str, str | None] = {}
    for run_dir in run_dirs:
        with open(f"{run_dir}/answers.jsonl", encoding="utf-8") as handle:
            for line in filter(str.strip, handle):
                row = json.loads(line)
                if f"{row['condition']}@{row['record_size']}" != condition:
                    continue
                category = (
                    None if row.get("abstained") or not row.get("category") else row["category"]
                )
                key = row["key"]
                if key in answers and answers[key] != category:
                    raise ValueError(
                        f"key {key!r} is answered twice, as {answers[key]!r} and as {category!r}"
                    )
                answers[key] = category
    return answers


def score_gold(
    rows: Sequence[Mapping],
    *,
    normalization,
    intake_rules,
    tier1,
    tier3=None,
    tier3_answers: Mapping[str, str | None] | None = None,
) -> list[ScoredRow]:
    if tier3 is not None and tier3_answers is not None:
        raise ValueError("score tier 3 from a model or from answers, not both")
    prepared = []
    for row in rows:
        normalized = normalization.apply(row["description"])
        reached = not is_numeric_only(normalized) and (
            intake_rules is None or intake_rules.match(row["description"]) is None
        )
        prepared.append({**row, "normalized": normalized, "reached": reached})
    tier_rows = [r for r in prepared if r["reached"]]
    if tier3_answers is not None:
        missing = sum(r["key"] not in tier3_answers for r in tier_rows)
        if missing:
            noun = "row reaching the tiers has" if missing == 1 else "rows reaching the tiers have"
            raise ValueError(f"{missing} gold {noun} no tier-3 answer")
    first = iter(_answers(tier1, tier_rows))
    third = iter(_answers(tier3, tier_rows)) if tier3 is not None else None
    scored = []
    for row in prepared:
        t1, c1, t3, c3 = DECLINED, -1.0, None, None
        if row["reached"]:
            t1, c1 = next(first)
            if third is not None:
                t3, c3 = next(third)
            elif tier3_answers is not None:
                candidates = [] if t1 == DECLINED else [Prediction(t1, c1)]
                t3 = tier3_answers[row["key"]]
                c3 = agreement_confidence(t3, candidates)
        scored.append(
            ScoredRow(
                key=row["key"],
                side=row["side"],
                gold=row["category"],
                reached=row["reached"],
                t1=t1,
                t1_conf=c1,
                t3=t3,
                t3_conf=c3,
            )
        )
    return scored


def _fallback_note(band_id: str, name: str, choice: BandChoice) -> str:
    admitted, lower = (
        (choice.tau1_admitted, choice.tau1_lower)
        if name == "tau1"
        else (choice.tau3_admitted, choice.tau3_lower)
    )
    note = (
        f"{FALLBACK_OPENING}{band_id} target on gold for {name}; set to {UNREACHABLE}, the highest a "
        "policy may hold, which still admits an answer calibrated to exactly 1.0."
    )
    if admitted:
        reach = "such answer reaches" if admitted == 1 else "such answers reach"
        return note + (
            f" On the tune half {admitted} {reach} it, at a Wilson lower bound of "
            f"{lower:.3f}, below the target."
        )
    return note + " On the tune half none does, so every answer escalates."


def write_policy(
    base: ThresholdPolicy, choices: Mapping[str, BandChoice], *, version: str, description: str
) -> str:
    bands = []
    for band in base.bands:
        choice = choices[band.band_id]
        entry = {
            "band_id": band.band_id,
            "min_value": int(band.min_value)
            if band.min_value == int(band.min_value)
            else str(band.min_value),
            "max_value": None
            if band.max_value is None
            else (
                int(band.max_value)
                if band.max_value == int(band.max_value)
                else str(band.max_value)
            ),
            "tau1": choice.tau1,
            "tau2": band.tau2,
            "tau3": choice.tau3,
        }
        carried = " ".join((band.notes or "").split()).split(FALLBACK_OPENING)[0].strip()
        notes = [carried] if carried else []
        notes += [_fallback_note(band.band_id, name, choice) for name in choice.unreachable]
        if notes:
            entry["notes"] = " ".join(notes)
        bands.append(entry)
    document = {
        "version": version,
        "currency": base.currency,
        "unknown_value_band": base.unknown_value_band,
        "description": description,
        "bands": bands,
    }
    return yaml.safe_dump(document, sort_keys=False, allow_unicode=True)


def _held_out(rows: Sequence[ScoredRow], choices: Mapping[str, BandChoice]) -> dict:
    test = [r for r in rows if r.side == "test" and r.reached]
    report = {}
    for band, choice in choices.items():
        first = [r for r in test if r.t1_conf >= choice.tau1]
        residual = [r for r in test if r.t1_conf < choice.tau1 and r.t3 is not None]
        third = [r for r in residual if r.t3_conf >= choice.tau3]
        right1 = sum(r.t1 == r.gold for r in first)
        right3 = sum(r.t3 == r.gold for r in third)
        report[band] = {
            "test_reached": len(test),
            "tier1_admitted": len(first),
            "tier1_precision": right1 / len(first) if first else None,
            "tier1_lower": wilson_lower(right1, len(first)),
            "tier3_offered": len(residual),
            "tier3_admitted": len(third),
            "tier3_precision": right3 / len(third) if third else None,
            "tier3_lower": wilson_lower(right3, len(third)),
            "escalated": len(test) - len(first) - len(third),
        }
    return report


def _held_out_admission(
    name: str, tau: float, admitted: int, precision: float | None, lower: float
) -> str:
    if not admitted:
        return f"{name} {tau} admits none"
    return f"{name} {tau} admits {admitted} at precision {precision:.3f}, Wilson lower {lower:.3f}"


def _held_out_sentence(choices: Mapping[str, BandChoice], held_out: Mapping[str, dict]) -> str:
    reached = next(iter(held_out.values()))["test_reached"] if held_out else 0
    bands = " ".join(
        f"{band}: "
        + _held_out_admission(
            "tau1",
            choice.tau1,
            held_out[band]["tier1_admitted"],
            held_out[band]["tier1_precision"],
            held_out[band]["tier1_lower"],
        )
        + "; "
        + _held_out_admission(
            "tau3",
            choice.tau3,
            held_out[band]["tier3_admitted"],
            held_out[band]["tier3_precision"],
            held_out[band]["tier3_lower"],
        )
        + "."
        for band, choice in choices.items()
    )
    return f"Held out on the test half ({reached} lines reaching the tiers). {bands}"


def _score_command(args) -> int:
    from einvoice.intake import load_intake_rules
    from einvoice.normalize import get_normalization
    from einvoice.tier1 import load_tier1
    from einvoice.tier3 import load_tier3
    from taxonomy.schema import load_taxonomy

    taxonomy = load_taxonomy(args.taxonomy)
    normalization = get_normalization(args.normalization)
    with open(args.split, encoding="utf-8") as handle:
        side = json.load(handle)["side"]
    with open(args.gold, encoding="utf-8") as handle:
        gold = [
            {**row, "side": side[row["key"]]} for row in map(json.loads, filter(str.strip, handle))
        ]
    tier1 = load_tier1(
        args.tier1_model, taxonomy_version=taxonomy.version, normalization=normalization
    )
    tier3 = (
        None
        if args.tier3_model is None
        else load_tier3(
            args.tier3_model, taxonomy_version=taxonomy.version, normalization=normalization
        )
    )
    rules = (
        None
        if args.intake_rules is None
        else load_intake_rules(args.intake_rules, taxonomy=taxonomy)
    )
    answers = (
        None
        if args.tier3_answers is None
        else load_tier3_answers(args.tier3_answers, args.tier3_answers_condition)
    )
    scored = score_gold(
        gold,
        normalization=normalization,
        intake_rules=rules,
        tier1=tier1,
        tier3=tier3,
        tier3_answers=answers,
    )
    with open(args.out, "w", encoding="utf-8") as handle:
        for row in scored:
            handle.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
    print(f"scored {len(scored)} gold rows, {sum(r.reached for r in scored)} reach the tiers")
    return 0


def _targets_text(targets: Mapping[str, float]) -> str:
    return ", ".join(f"{b} {t}" for b, t in targets.items())


def _band_targets(pairs: Sequence[str], bands: Mapping[str, float]) -> dict[str, float]:
    chosen: dict[str, float] = {}
    for pair in pairs:
        band, sep, raw = pair.partition("=")
        try:
            value = float(raw) if sep else math.nan
        except ValueError:
            value = math.nan
        if band not in bands or not 0.0 < value <= 1.0:
            raise SystemExit(
                f"--tau3-target takes BAND=PRECISION with BAND one of {sorted(bands)} and a "
                f"precision in (0, 1]; got {pair!r}"
            )
        chosen[band] = value
    return chosen


def _select_command(args) -> int:
    from thresholds.schema import load_policy

    with open(args.scored, encoding="utf-8") as handle:
        rows = [ScoredRow(**json.loads(line)) for line in handle if line.strip()]
    base = load_policy(args.base_policy)
    targets = {band.band_id: TARGETS[band.band_id] for band in base.bands}
    tau3_targets = {**targets, **_band_targets(args.tau3_target, targets)}
    choices = select(rows, targets, tau3_targets)
    held_out = _held_out(rows, choices)
    tune = sum(r.side == "tune" and r.reached for r in rows)
    tau3_sentence = (
        ""
        if tau3_targets == targets
        else f" tau3 meets its own target instead ({_targets_text(tau3_targets)})."
    )
    description = (
        f"Tier-1 and tier-3 operating points read off the gold set's tune half ({tune} lines reaching "
        f"the tiers): each band's tau is the lowest at which the 95% Wilson lower bound on precision "
        f"meets its target ({_targets_text(targets)}).{tau3_sentence} {args.provenance} "
        f"tau2 is carried from {base.version} unchanged. Each tau3 is read on what tier 1 leaves, so it "
        f"describes a cascade run without tier 2. {_held_out_sentence(choices, held_out)}"
    )
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(write_policy(base, choices, version=args.version, description=description))
    report = {
        "tune": {
            band: {**asdict(choice), "target": targets[band], "tau3_target": tau3_targets[band]}
            for band, choice in choices.items()
        },
        "test": held_out,
    }
    with open(args.report, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))
    return 0


def main(argv=None) -> int:
    from profiles.pack import current_pack

    parser = argparse.ArgumentParser(
        prog="python -m training.operating_points",
        description="Score gold through the cascade's prelude and tiers, and read each band's tau1 and tau3 off "
        "the tune half by the Wilson rule.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("score", help="score every gold row with tier 1 and tier 3")
    score.add_argument("--gold", required=True, help="gold JSON Lines: key, description, category")
    score.add_argument(
        "--split", required=True, help="JSON with a 'side' map from key to tune or test"
    )
    score.add_argument("--tier1-model", required=True)
    tier3_source = score.add_mutually_exclusive_group()
    tier3_source.add_argument("--tier3-model", default=None)
    tier3_source.add_argument(
        "--tier3-answers",
        nargs="+",
        default=None,
        metavar="RUN_DIR",
        help="labelling runs whose answers.jsonl answer tier 3 by key, scored by agreement with tier 1's top "
        "answer; several runs merge, and a key answered two ways refuses",
    )
    score.add_argument(
        "--tier3-answers-condition",
        default=ANSWERS_CONDITION,
        help="which condition@record_size of the runs' answers to read",
    )
    score.add_argument("--intake-rules", default=None)
    score.add_argument("--normalization", default="canonical-v1")
    score.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    score.add_argument("--out", required=True)
    score.set_defaults(handler=_score_command)
    choose = sub.add_parser(
        "select", help="choose each band's tau1 and tau3 on the tune half and write a policy"
    )
    choose.add_argument("--scored", required=True)
    choose.add_argument("--base-policy", required=True)
    choose.add_argument("--version", required=True)
    choose.add_argument(
        "--provenance", required=True, help="which tier-1 bundle and tier-3 model were scored"
    )
    choose.add_argument(
        "--tau3-target",
        action="append",
        default=[],
        metavar="BAND=PRECISION",
        help="read this band's tau3 against its own precision target instead of the band's; "
        "tau1 keeps the band's. Repeatable, once per band",
    )
    choose.add_argument("--out", required=True)
    choose.add_argument("--report", required=True)
    choose.set_defaults(handler=_select_command)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
