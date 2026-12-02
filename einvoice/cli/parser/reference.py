from __future__ import annotations

import argparse

from einvoice.cli.common import _env_default
from einvoice.cli.parser.shared import (
    _positive_int,
    add_dsn,
    add_lock_timeout,
    add_strict_unknown_value,
)


def _add_config(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    config_parser = sub.add_parser(
        "config",
        help="inspect the resolved configuration",
    )
    config_sub = config_parser.add_subparsers(dest="subcommand", required=True)
    config_sub.add_parser(
        "show",
        help="print the effective configuration with secrets redacted",
    )


def _add_setup(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    setup_parser = sub.add_parser(
        "setup",
        help="write .env for a local Compose stack by asking for each setting and checking it",
    )
    setup_parser.add_argument(
        "--env-file",
        default=None,
        help="the file to write; defaults to .env beside compose.yaml",
    )
    setup_parser.add_argument(
        "--answers",
        default=None,
        help="a YAML mapping of question keys to answers, to run without prompting",
    )
    setup_parser.add_argument(
        "--yes",
        action="store_true",
        help="with --answers, replace an existing env file without asking",
    )


def _add_taxonomy(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    taxonomy_parser = sub.add_parser("taxonomy", help="manage taxonomy versions")
    taxonomy_sub = taxonomy_parser.add_subparsers(dest="subcommand", required=True)

    taxonomy_load = taxonomy_sub.add_parser(
        "load", help="store a taxonomy version without promoting it"
    )
    add_dsn(taxonomy_load)
    taxonomy_load.add_argument("--file", default=_env_default("EINVOICE_TAXONOMY"))

    taxonomy_promote = taxonomy_sub.add_parser(
        "promote", help="make a loaded taxonomy version current"
    )
    add_dsn(taxonomy_promote)
    taxonomy_promote.add_argument("--version", required=True)
    taxonomy_promote.add_argument(
        "--no-cache-invalidation",
        action="store_true",
        help="keep the cache; entries were produced against the previous label space",
    )
    add_lock_timeout(taxonomy_promote, what="in-flight classify batches to drain")


def _add_threshold_policy(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    policy_parser = sub.add_parser("threshold-policy", help="manage threshold-policy versions")
    policy_sub = policy_parser.add_subparsers(dest="subcommand", required=True)

    policy_load = policy_sub.add_parser("load", help="store a policy version without promoting it")
    add_dsn(policy_load)
    policy_load.add_argument("--file", default=_env_default("EINVOICE_POLICY"))

    policy_promote = policy_sub.add_parser("promote", help="make a loaded policy version current")
    add_dsn(policy_promote)
    policy_promote.add_argument("--version", required=True)
    add_lock_timeout(policy_promote, what="a competing promotion to finish")

    reapply = policy_sub.add_parser(
        "reapply",
        help="re-decide unreviewed LOW_CONFIDENCE items under a policy from their stored "
        "predictions, running no model; a dry run unless --apply",
    )
    add_dsn(reapply)
    reapply.add_argument(
        "--policy",
        required=True,
        help="the threshold-policy file to re-decide under; its version is recorded on "
        "every item it moves",
    )
    reapply.add_argument(
        "--apply",
        action="store_true",
        help="move the items that newly qualify to DONE; without it nothing is written",
    )
    reapply.add_argument(
        "--model-version",
        action="append",
        default=[],
        metavar="TIER=VERSION",
        help="accept a tier's answer only when it came from this model version, the one the "
        "policy was read off gold for; an item answered by another is left LOW_CONFIDENCE "
        "and counted as version_mismatch. Repeatable, once per tier",
    )
    reapply.add_argument("--batch", type=_positive_int, default=1000, help="items per batch")
    reapply.add_argument(
        "--limit", type=_positive_int, default=None, help="stop after this many items"
    )
    reapply.add_argument(
        "--after",
        default=None,
        help="resume after this cursor, the last one a previous run printed",
    )
    add_strict_unknown_value(reapply)


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    _add_config(sub)
    _add_setup(sub)
    _add_taxonomy(sub)
    _add_threshold_policy(sub)
