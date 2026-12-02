from __future__ import annotations

import argparse

from labeling.cli.common import DEFAULT_FLOOR, DEFAULT_MAX_ROWS
from profiles.pack import current_pack


def _add_io(stage: argparse.ArgumentParser) -> None:
    stage.add_argument("--input", required=True)
    stage.add_argument("--output", required=True)


def _add_corpus_stages(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    sub.add_parser(
        "corpus-dir",
        help="print the corpus directory: EINVOICE_CORPUS_DIR, else data/corpus in the main checkout",
    )
    key_parser = sub.add_parser("key", help="collapse raw descriptions onto labelling keys")
    _add_io(key_parser)
    key_parser.add_argument(
        "--limit", type=int, default=None, help="stop after this many raw input rows"
    )

    route_parser = sub.add_parser("route", help="resolve what a rule can resolve")
    _add_io(route_parser)
    route_parser.add_argument(
        "--intake-rules",
        default=None,
        help="template-family rules file, the one the cascade is configured with; "
        "unset, the country pack's",
    )
    route_parser.add_argument(
        "--taxonomy",
        default=str(current_pack().taxonomy),
        help="taxonomy the intake rules are validated against",
    )

    subsample_parser = sub.add_parser(
        "subsample", help="draw a uniform pool from the pass-through keys"
    )
    _add_io(subsample_parser)
    subsample_parser.add_argument(
        "--size",
        type=int,
        default=None,
        help="pool size; omit to keep every pass-through key",
    )
    subsample_parser.add_argument("--seed", type=int, default=0)

    encode_parser = sub.add_parser("encode", help="encode keys with the tier-2 embedding model")
    _add_io(encode_parser)
    encode_parser.add_argument("--embedding-model", required=True)
    encode_parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])

    group_parser = sub.add_parser("group", help="group near-duplicate vectors")
    _add_io(group_parser)
    group_parser.add_argument("--threshold", type=float, required=True)
    group_parser.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    group_parser.add_argument("--device", default="cpu")

    partition_parser = sub.add_parser(
        "partition", help="split into the head to label exhaustively and the sampled tail"
    )
    partition_parser.add_argument("--input", required=True)
    partition_parser.add_argument("--head-output", required=True)
    partition_parser.add_argument("--tail-output", required=True)
    partition_parser.add_argument("--head-size", type=int, required=True)


def _add_sample_stages(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    sample_parser = sub.add_parser("sample", help="draw the final labelling sample")
    _add_io(sample_parser)
    sample_parser.add_argument("--size", type=int, required=True)
    sample_parser.add_argument("--seed", type=int, required=True)
    sample_parser.add_argument(
        "--groups",
        default=None,
        help="group ids from the group stage, for a stratified rather than uniform draw",
    )

    gold_parser = sub.add_parser(
        "gold-pool",
        help="withhold the gold pool from the tail, with every group it touches",
    )
    gold_parser.add_argument("--input", required=True)
    gold_parser.add_argument("--groups", required=True)
    gold_parser.add_argument("--gold-output", required=True)
    gold_parser.add_argument("--tail-output", required=True)
    gold_parser.add_argument(
        "--groups-output",
        required=True,
        help="groups aligned with --tail-output, for the sample stage that follows",
    )
    gold_parser.add_argument("--size", type=int, required=True)
    gold_parser.add_argument("--seed", type=int, default=0)


def _add_guidelines(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    guidelines_parser = sub.add_parser(
        "guidelines",
        help="render annotation guidelines or prompt excerpts from the crosswalk workbook",
    )
    guidelines_sub = guidelines_parser.add_subparsers(dest="guidelines_command", required=True)
    render_parser = guidelines_sub.add_parser("render", help="write the guidelines document")
    render_parser.add_argument("--workbook", required=True)
    render_parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    render_parser.add_argument(
        "--decisions", default=None, help="a Markdown file appended verbatim"
    )
    render_parser.add_argument("--version", required=True)
    render_parser.add_argument("--examples-per-class", type=int, default=5)
    render_parser.add_argument("--output", required=True)
    excerpts_parser = guidelines_sub.add_parser(
        "excerpts", help="write per-category prompt excerpts in the provisional-descriptions format"
    )
    excerpts_parser.add_argument("--workbook", required=True)
    excerpts_parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    excerpts_parser.add_argument(
        "--sampler",
        choices=("ranked", "flat"),
        default="ranked",
        help="ranked: classes take turns, ranked by --purchases where given; flat: excerpts-v1's sample of every name "
        "alike, cut to 400 characters",
    )
    excerpts_parser.add_argument("--per-category", type=int, default=8)
    excerpts_parser.add_argument(
        "--purchases",
        default=None,
        help="the procurement export (data/procurement.csv), ranking names by lines bought",
    )
    excerpts_parser.add_argument(
        "--min-purchases",
        type=int,
        default=50,
        help="names bought on fewer lines follow every better-bought name",
    )
    excerpts_parser.add_argument(
        "--emphasis", default=None, help="category ids, one per line, given their own count"
    )
    excerpts_parser.add_argument("--emphasis-per-category", type=int, default=None)
    excerpts_parser.add_argument(
        "--seed", type=int, default=0, help="seeds each category's random sample of names"
    )
    excerpts_parser.add_argument("--output", required=True)


def _add_adjudicate(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    adjudicate_parser = sub.add_parser(
        "adjudicate",
        help="round-trip the gold-set proposals through a review sheet, .csv or .xlsx by extension",
    )
    adjudicate_sub = adjudicate_parser.add_subparsers(dest="adjudicate_command", required=True)
    export_parser = adjudicate_sub.add_parser(
        "export",
        help="write the review sheet; an .xlsx output offers decision as a list of category names",
    )
    _add_io(export_parser)
    export_parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    blank_parser = adjudicate_sub.add_parser(
        "blank", help="a sheet with no proposals, for independent annotation"
    )
    _add_io(blank_parser)
    blank_parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    convert_parser = adjudicate_sub.add_parser(
        "convert", help="a review CSV as the .xlsx pick-list workbook, keeping every column it has"
    )
    _add_io(convert_parser)
    convert_parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    compare_parser = adjudicate_sub.add_parser(
        "compare", help="agreement between two filled sheets"
    )
    compare_parser.add_argument("--a", required=True)
    compare_parser.add_argument("--b", required=True)
    compare_parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    compare_parser.add_argument("--json", default=None)
    merge_parser = adjudicate_sub.add_parser(
        "merge", help="fill a sheet's blank decisions from another sheet"
    )
    merge_parser.add_argument("--into", required=True)
    merge_parser.add_argument("--from", dest="source", required=True)
    merge_parser.add_argument("--output", required=True)
    import_parser = adjudicate_sub.add_parser(
        "import", help="read the reviewed sheet into gold.jsonl"
    )
    _add_io(import_parser)
    import_parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    import_parser.add_argument(
        "--proposals",
        required=False,
        default=None,
        help="gold_proposals.jsonl; refuse unless the sheet's keys are exactly its keys",
    )
    import_parser.add_argument(
        "--keys",
        required=False,
        default=None,
        help="the keyed file a blank sheet was exported from; refuse unless the sheet's keys are exactly its keys",
    )
    import_parser.add_argument(
        "--guidelines", default=None, help="guidelines version stamped on every gold row"
    )


def _add_slices(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    slices_parser = sub.add_parser("slices", help="nested, group-disjoint learning-curve slices")
    slices_parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="keyed pools to draw from (head, tail sample)",
    )
    slices_parser.add_argument("--groups", required=True)
    slices_parser.add_argument(
        "--withhold",
        action="append",
        default=[],
        help="keyed files whose keys and groups are excluded (gold pool, probe)",
    )
    slices_parser.add_argument("--sizes", default="5000,20000,50000")
    slices_parser.add_argument("--seed", type=int, default=0)
    slices_parser.add_argument("--output-prefix", required=True)
    slices_parser.add_argument("--human-size", type=int, default=0)
    slices_parser.add_argument("--human-output", default=None)


def _add_screen(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    screen_parser = sub.add_parser(
        "screen", help="split out items carrying identifying text before a hosted call"
    )
    screen_parser.add_argument("--input", required=True)
    screen_parser.add_argument("--kept", required=True)
    screen_parser.add_argument("--screened", required=True)


def _add_rule_checks(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    agree_parser = sub.add_parser(
        "agree", help="check a labelled corpus against the gold set and the acceptance criteria"
    )
    agree_parser.add_argument("--corpus", nargs="+", required=True)
    agree_parser.add_argument("--corpus-out-of-scope", nargs="*", default=[])
    agree_parser.add_argument("--gold", required=True)
    agree_parser.add_argument("--gold-predictions", required=True)
    agree_parser.add_argument("--gold-predictions-abstained", required=True)
    agree_parser.add_argument("--min-agreement", type=float, required=True)

    probe_parser = sub.add_parser(
        "rule-probe", help="measure a candidate routing pattern on the routed corpus"
    )
    probe_parser.add_argument("--routed", required=True)
    probe_parser.add_argument("--pattern", required=True)
    probe_parser.add_argument("--heaviest", type=int, default=15)
    probe_parser.add_argument("--random", type=int, default=20)
    probe_parser.add_argument("--seed", type=int, default=0)

    sample_rule_parser = sub.add_parser(
        "rule-sample", help="read a sample of the rows one routing rule caught"
    )
    sample_rule_parser.add_argument("--routed", required=True)
    sample_rule_parser.add_argument(
        "--rule", required=True, help="the recorded rule name, e.g. intake-per-diem"
    )
    sample_rule_parser.add_argument("--heaviest", type=int, default=15)
    sample_rule_parser.add_argument("--random", type=int, default=85)
    sample_rule_parser.add_argument("--seed", type=int, default=0)

    gold_rules_parser = sub.add_parser(
        "gold-rules", help="check the intake rules against the gold rows they catch"
    )
    gold_rules_parser.add_argument("--gold", required=True)
    gold_rules_parser.add_argument(
        "--intake-rules", default=None, help="defaults to the shipped intake rules"
    )
    gold_rules_parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    gold_rules_parser.add_argument("--json", default=None)


def _add_draw_stages(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    composition_parser = sub.add_parser(
        "composition", help="per-category procurement counts a stratified draw is allocated against"
    )
    composition_parser.add_argument(
        "--parquet", required=True, help="a training run's test_deduped.parquet"
    )
    composition_parser.add_argument(
        "--label-encoder", required=True, help="that run's label_encoder.joblib"
    )
    composition_parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    composition_parser.add_argument("--output", required=True)

    lines_parser = sub.add_parser(
        "lines", help="one representative per line, for training.tier1.score_corpus"
    )
    _add_io(lines_parser)

    stratify_parser = sub.add_parser(
        "stratify", help="each pool key's stratum from a score_corpus run"
    )
    stratify_parser.add_argument("--pool", required=True)
    stratify_parser.add_argument(
        "--scores", required=True, help="items-scored.csv from score_corpus over `lines` output"
    )
    stratify_parser.add_argument("--output", required=True)

    draw_parser = sub.add_parser(
        "draw",
        help="nested draws: uniform over near-duplicate groups, or stratified to a category mix",
    )
    draw_parser.add_argument("--pool", required=True)
    draw_parser.add_argument("--groups", required=True)
    draw_parser.add_argument(
        "--uniform",
        action="store_true",
        help="one key per near-duplicate group before any gives a second, groups in seeded random order; no strata",
    )
    draw_parser.add_argument("--strata", default=None, help="required for a stratified draw")
    draw_parser.add_argument("--composition", default=None)
    draw_parser.add_argument(
        "--proportional", action="store_true", help="allocate to the frame's own stratum sizes"
    )
    draw_parser.add_argument("--sizes", required=True, help="ascending, comma-separated")
    draw_parser.add_argument(
        "--floor",
        type=int,
        default=None,
        help=f"per-stratum floor of a stratified draw, {DEFAULT_FLOOR} if not given",
    )
    draw_parser.add_argument("--seed", type=int, default=0)
    draw_parser.add_argument(
        "--withhold", action="append", default=[], help="keyed file whose groups are excluded"
    )
    draw_parser.add_argument(
        "--withhold-similar",
        type=float,
        default=None,
        help="also exclude every key at least this cosine-similar to a withheld key (--uniform only)",
    )
    draw_parser.add_argument(
        "--vectors", default=None, help="encode-stage vectors covering the pool and --withhold"
    )
    draw_parser.add_argument("--output-prefix", required=True)


def _add_bedrock_batch(bedrock_sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    prepare_parser = bedrock_sub.add_parser("prepare", help="write a run's records and manifest")
    prepare_parser.add_argument(
        "--items", default=None, help="a keyed file that has passed `screen`"
    )
    prepare_parser.add_argument("--run-dir", required=True)
    prepare_parser.add_argument("--run-id", required=True)
    prepare_parser.add_argument("--model-id", default=None)
    prepare_parser.add_argument("--region", default=None)
    prepare_parser.add_argument(
        "--variant", action="append", default=None, metavar="CONDITION@SIZE"
    )
    prepare_parser.add_argument(
        "--body-format", choices=("converse", "anthropic"), default="converse"
    )
    prepare_parser.add_argument("--excerpts", default=None)
    prepare_parser.add_argument(
        "--rule", default=None, help="a text file whose rule every prompt of the run carries"
    )
    prepare_parser.add_argument("--guidelines-version", default=None)
    prepare_parser.add_argument("--min-records", type=int, default=100)
    prepare_parser.add_argument("--max-records", type=int, default=50_000)
    prepare_parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    prepare_parser.add_argument(
        "--retry-from", default=None, help="a collected run whose failures this run retries"
    )
    submit_parser = bedrock_sub.add_parser(
        "submit", help="upload a prepared run and create its batch jobs"
    )
    submit_parser.add_argument("--run-dir", required=True)
    submit_parser.add_argument(
        "--bucket", required=True, help="LabellingBatchBucketName from the stack outputs"
    )
    submit_parser.add_argument("--prefix", default="labelling")
    submit_parser.add_argument(
        "--role-arn", required=True, help="LabellingBatchServiceRoleArn from the stack outputs"
    )
    status_parser = bedrock_sub.add_parser("status", help="each part's job state")
    status_parser.add_argument("--run-dir", required=True)
    collect_parser = bedrock_sub.add_parser(
        "collect", help="read finished jobs into answers, failures and a shape report"
    )
    collect_parser.add_argument("--run-dir", required=True)
    collect_parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    realtime_parser = bedrock_sub.add_parser(
        "realtime", help="answer a run's failed items one call each"
    )
    realtime_parser.add_argument("--run-dir", required=True)
    realtime_parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))


def _add_live_arguments(live_parser: argparse.ArgumentParser, *, thinking_required: bool) -> None:
    live_parser.add_argument("--items", required=True, help="a keyed file that has passed `screen`")
    live_parser.add_argument(
        "--run-dir", required=True, help="rerunning the same command resumes this run"
    )
    live_parser.add_argument("--run-id", required=True)
    live_parser.add_argument("--variant", action="append", required=True, metavar="CONDITION@SIZE")
    live_parser.add_argument("--excerpts", default=None)
    live_parser.add_argument(
        "--rule", default=None, help="a text file whose rule every prompt of the run carries"
    )
    live_parser.add_argument("--guidelines-version", default=None)
    live_parser.add_argument(
        "--thinking",
        choices=("off", "low", "medium", "high"),
        required=thinking_required,
        default=None,
        help="off disables thinking; low/medium/high is adaptive thinking at that effort"
        + ("" if thinking_required else "; omit for the model's default"),
    )
    live_parser.add_argument(
        "--thinking-tokens",
        type=int,
        default=4000,
        help="output tokens allowed for thinking per call, on top of the answer",
    )
    live_parser.add_argument(
        "--price",
        required=True,
        metavar="IN,OUT[,CACHE_READ,CACHE_WRITE]",
        help="on-demand USD per million input and output tokens",
    )
    live_parser.add_argument(
        "--budget-usd",
        type=float,
        required=True,
        help="no call is sent whose worst case would take the ledger past this",
    )
    live_parser.add_argument(
        "--spend-ledger", required=True, help="shared by every run the cap covers"
    )
    live_parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    live_parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="records answered at once; not part of the run, so a rerun may change it",
    )


def _add_bedrock_live(bedrock_sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    live_parser = bedrock_sub.add_parser(
        "live",
        help="answer a run with real-time calls, many items per call, under a shared spend cap",
    )
    live_parser.add_argument("--model-id", required=True, help="a model or inference-profile id")
    live_parser.add_argument("--region", required=True)
    _add_live_arguments(live_parser, thinking_required=False)


def _add_foundry(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    foundry_parser = sub.add_parser("foundry", help="label through a Microsoft Foundry deployment")
    foundry_sub = foundry_parser.add_subparsers(dest="foundry_command", required=True)
    live_parser = foundry_sub.add_parser(
        "live",
        help="answer a run with real-time calls to a Foundry deployment, as `bedrock live` does; "
        "the API key is read from EINVOICE_TIER3_LLM_API_KEY",
    )
    live_parser.add_argument(
        "--model-id",
        default=None,
        help="the deployment's model name; defaults to EINVOICE_TIER3_LLM_MODEL",
    )
    live_parser.add_argument(
        "--endpoint",
        default=None,
        help="the deployment's Anthropic endpoint; defaults to EINVOICE_TIER3_LLM_ENDPOINT",
    )
    live_parser.add_argument(
        "--timeout-seconds", type=float, default=120.0, help="read timeout of one attempt"
    )
    _add_live_arguments(live_parser, thinking_required=True)


def _add_bedrock_runs(bedrock_sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    merge_parser = bedrock_sub.add_parser(
        "merge", help="merge a run and its retries into merged.jsonl in the first run"
    )
    merge_parser.add_argument(
        "--run", action="append", required=True, help="repeat; the first is the original run"
    )
    to_corpus_parser = bedrock_sub.add_parser(
        "to-corpus", help="write one variant of a merged run as a corpus"
    )
    to_corpus_parser.add_argument("--run-dir", required=True)
    to_corpus_parser.add_argument("--condition", required=True)
    to_corpus_parser.add_argument("--record-size", type=int, required=True)
    to_corpus_parser.add_argument("--groups", default=None)
    to_corpus_parser.add_argument("--taxonomy", default=str(current_pack().taxonomy))
    to_corpus_parser.add_argument("--corpus-output", required=True)
    to_corpus_parser.add_argument("--out-of-scope-output", required=True)


def _add_bedrock(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    bedrock_parser = sub.add_parser("bedrock", help="label through Bedrock batch inference")
    bedrock_sub = bedrock_parser.add_subparsers(dest="bedrock_command", required=True)
    _add_bedrock_batch(bedrock_sub)
    _add_bedrock_live(bedrock_sub)
    _add_bedrock_runs(bedrock_sub)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="labeling")
    sub = parser.add_subparsers(dest="command", required=True)
    _add_corpus_stages(sub)
    _add_sample_stages(sub)
    _add_guidelines(sub)
    _add_adjudicate(sub)
    _add_slices(sub)
    _add_screen(sub)
    _add_rule_checks(sub)
    _add_draw_stages(sub)
    _add_bedrock(sub)
    _add_foundry(sub)
    return parser
