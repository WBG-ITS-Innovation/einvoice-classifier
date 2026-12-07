from __future__ import annotations

import argparse
import signal

from einvoice.llm.provider import LlmProvider, ProviderUnavailable
from labeling.aws_bedrock import BedrockCallError
from labeling.cli.bedrock import _parse_variant
from labeling.io import read_keyed
from labeling.live import RetryCount, run_live
from labeling.spend import Prices, SpendLedger
from taxonomy.schema import load_taxonomy


def run_live_command(
    args: argparse.Namespace, provider: LlmProvider, *, region: str | None, waits: RetryCount
) -> int:
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        prices = Prices.parse(args.price)
        ledger = SpendLedger(args.spend_ledger, cap_usd=args.budget_usd)
        report = run_live(
            args.run_dir,
            read_keyed(args.items),
            load_taxonomy(args.taxonomy),
            provider=provider,
            run_id=args.run_id,
            region=region,
            variants=[_parse_variant(v) for v in args.variant],
            excerpts_path=args.excerpts,
            guidelines_version=args.guidelines_version,
            thinking=args.thinking,
            prices=prices,
            ledger=ledger,
            thinking_tokens=args.thinking_tokens,
            workers=args.workers,
            rule_path=args.rule,
            waits=waits,
        )
    except (ValueError, BedrockCallError, ProviderUnavailable) as exc:
        raise SystemExit(str(exc)) from exc
    unanswered = 0
    for variant, stats in report.items():
        if variant.startswith("_"):
            continue
        unanswered += stats["items"] - stats["answered_items"]
        print(
            f"{variant}: {stats['answered_items']}/{stats['items']} answered, {stats['calls']} calls "
            f"({stats['fallback_calls']} fallback), cache read {stats['cache_read_tokens']} write "
            f"{stats['cache_write_tokens']} tokens, ${stats['cost_usd']:.4f}, failures {stats['failures']}"
        )
    print(
        f"this run ${report['_spent_usd']:.4f}; spent ${ledger.spent:.4f} of the ${ledger.cap:.2f} cap in {args.spend_ledger}"
    )
    if report["_stopped"]:
        print(f"stopped: {report['_stopped']}")
    return 1 if report["_stopped"] or unanswered else 0
