from __future__ import annotations

from collections.abc import Sequence

from labeling.cli.bedrock import _cmd_bedrock
from labeling.cli.corpus import (
    _cmd_corpus_dir,
    _cmd_encode,
    _cmd_group,
    _cmd_key,
    _cmd_partition,
    _cmd_route,
    _cmd_screen,
    _cmd_subsample,
)
from labeling.cli.draw import _cmd_composition, _cmd_draw, _cmd_lines, _cmd_slices, _cmd_stratify
from labeling.cli.foundry import _cmd_foundry
from labeling.cli.gold import (
    _cmd_agree,
    _cmd_gold_pool,
    _cmd_gold_rules,
    _cmd_rule_probe,
    _cmd_rule_sample,
    _cmd_sample,
)
from labeling.cli.guidelines import _cmd_adjudicate, _cmd_guidelines
from labeling.cli.parser import build_parser
from preprocessor.canonical import mojibake_vocabulary
from profiles.pack import PackError

HANDLERS = {
    "corpus-dir": _cmd_corpus_dir,
    "key": _cmd_key,
    "route": _cmd_route,
    "subsample": _cmd_subsample,
    "encode": _cmd_encode,
    "group": _cmd_group,
    "partition": _cmd_partition,
    "sample": _cmd_sample,
    "gold-pool": _cmd_gold_pool,
    "guidelines": _cmd_guidelines,
    "slices": _cmd_slices,
    "adjudicate": _cmd_adjudicate,
    "screen": _cmd_screen,
    "bedrock": _cmd_bedrock,
    "foundry": _cmd_foundry,
    "agree": _cmd_agree,
    "rule-probe": _cmd_rule_probe,
    "rule-sample": _cmd_rule_sample,
    "gold-rules": _cmd_gold_rules,
    "composition": _cmd_composition,
    "lines": _cmd_lines,
    "stratify": _cmd_stratify,
    "draw": _cmd_draw,
}


def main(argv: Sequence[str] | None = None) -> int:
    try:
        parser = build_parser()
        mojibake_vocabulary()
    except PackError as error:
        raise SystemExit(f"cannot load the country pack: {error}") from None
    except ValueError as error:
        raise SystemExit(str(error)) from None
    args = parser.parse_args(argv)
    return HANDLERS[args.command](args)
