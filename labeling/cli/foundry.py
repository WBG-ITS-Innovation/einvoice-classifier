from __future__ import annotations

import argparse
import os

ENDPOINT = "EINVOICE_TIER3_LLM_ENDPOINT"
MODEL = "EINVOICE_TIER3_LLM_MODEL"
API_KEY = "EINVOICE_TIER3_LLM_API_KEY"


def _setting(flag: str | None, name: str, option: str) -> str:
    value = flag or os.environ.get(name)
    if not value:
        raise SystemExit(f"{option} or {name} must name the Foundry deployment's {option[2:]}")
    return value


def _cmd_foundry_live(args: argparse.Namespace) -> int:
    from einvoice.llm.foundry import FoundryProvider
    from labeling.cli.live import run_live_command
    from labeling.live import RetryCount

    endpoint = _setting(args.endpoint, ENDPOINT, "--endpoint")
    model = _setting(args.model_id, MODEL, "--model-id")
    api_key = os.environ.get(API_KEY)
    if not api_key:
        raise SystemExit(f"{API_KEY} must hold the Foundry deployment's API key")
    waits = RetryCount()
    try:
        provider = FoundryProvider(
            endpoint=endpoint,
            model=model,
            api_key=api_key,
            effort=args.thinking,
            sleep=waits,
            timeout_seconds=args.timeout_seconds,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    return run_live_command(args, provider, region=None, waits=waits)


FOUNDRY_HANDLERS = {"live": _cmd_foundry_live}


def _cmd_foundry(args: argparse.Namespace) -> int:
    return FOUNDRY_HANDLERS[args.foundry_command](args)
