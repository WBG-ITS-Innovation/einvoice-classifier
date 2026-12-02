from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, NoReturn

from einvoice import config
from einvoice.adapters.postgres.connection import ConnectionFailed, pool
from einvoice.classifiers import StubClassifier
from einvoice.intake import IntakeRulesError, load_intake_rules
from einvoice.normalize import get_normalization
from profiles.pack import PackError, current_pack, load_llm_prompt

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

    from einvoice.intake import IntakeRules
    from einvoice.llm.provider import LlmProvider
    from einvoice.llm.settings import LlmSettings
    from einvoice.llm.tier import LlmTier3Classifier
    from einvoice.normalize import NormalizationConfig
    from einvoice.ports import Classifier, SpendStore
    from taxonomy.schema import Taxonomy


def _env_default(name: str) -> str | None:
    return config.get(name)


def _normalization(name: str) -> NormalizationConfig:
    try:
        return get_normalization(name)
    except ValueError as refusal:
        raise SystemExit(str(refusal)) from None


def _connect(dsn: str | None, *, min_size: int = 1, max_size: int = 1) -> ConnectionPool:
    try:
        return pool(dsn, min_size=min_size, max_size=max_size)
    except (ValueError, ConnectionFailed) as e:
        raise SystemExit(str(e)) from None


def _tier2_selection(args: argparse.Namespace) -> None:
    if args.tier2_index is not None and args.no_tier2:
        raise SystemExit("--tier2-index and --no-tier2 ask for opposite things")
    if args.no_tier2:
        args.tier2_index = None
        return
    if args.tier2_index is None:
        args.tier2_index = _env_default("EINVOICE_TIER2_INDEX")
    if args.tier2_index and not args.embedding_model:
        raise SystemExit(
            "--tier2-index needs --embedding-model (or EINVOICE_EMBEDDING_MODEL): "
            "an index holds vectors and no way to encode a query against them"
        )


def _tier3_selection(args: argparse.Namespace) -> None:
    if args.tier3_model is not None and args.no_tier3:
        raise SystemExit("--tier3-model and --no-tier3 ask for opposite things")
    args.tier3_llm = False
    if args.no_tier3:
        args.tier3_model = None
        return
    if args.tier3_model is None:
        args.tier3_model = _env_default("EINVOICE_TIER3_MODEL")
    args.tier3_llm = _llm_selected(args.tier3_model)


def _llm_selected(tier3_model: str | None) -> bool:
    if not config.get("EINVOICE_TIER3_LLM_PROVIDER"):
        return False
    if tier3_model:
        raise SystemExit(
            "EINVOICE_TIER3_LLM_PROVIDER and EINVOICE_TIER3_MODEL (or --tier3-model) both "
            "select a tier 3; set only the one that should answer"
        )
    return True


def _refuse_the_llm_tier(command: str, remedy: str) -> None:
    raise SystemExit(
        f"{command} cannot run the LLM tier EINVOICE_TIER3_LLM_PROVIDER selects: its monthly "
        f"spend cap is held in the database, so only `einvoice worker` and `einvoice tier3 run` "
        f"run it; {remedy}"
    )


@dataclass(frozen=True)
class _LlmPlan:
    settings: LlmSettings
    excerpts: dict[str, str]
    rule: str | None


def _llm_plan() -> _LlmPlan:
    from einvoice.llm.settings import llm_settings, worst_case_seconds
    from einvoice.llm.spend import DEFAULT_STALE_AFTER

    try:
        resolved = llm_settings(os.environ)
    except ValueError as error:
        raise SystemExit(f"the LLM tier cannot start: {error}") from None
    longest = worst_case_seconds(resolved)
    reserved = DEFAULT_STALE_AFTER.total_seconds()
    if longest >= reserved:
        raise SystemExit(
            f"the LLM tier cannot start: one request may take up to {longest:.0f} s with "
            f"EINVOICE_TIER3_LLM_TIMEOUT_SECONDS={resolved.timeout_seconds:g} and its retries, "
            f"longer than a spend reservation's {reserved:.0f} s life, after which parallel "
            f"calls could pass the monthly cap; lower EINVOICE_TIER3_LLM_TIMEOUT_SECONDS"
        )
    try:
        excerpts, rule = load_llm_prompt(current_pack())
    except PackError as error:
        raise SystemExit(f"the LLM tier cannot start: {error}") from None
    return _LlmPlan(settings=resolved, excerpts=excerpts, rule=rule)


def _llm_provider(resolved: LlmSettings) -> LlmProvider:
    from einvoice.llm.settings import provider_from

    return provider_from(resolved)


def _spend_store(p: ConnectionPool) -> SpendStore:
    from einvoice.adapters.postgres.spend import PostgresSpendStore

    return PostgresSpendStore(p)


def _llm_tier(plan: _LlmPlan, taxonomy: Taxonomy, spend_store: SpendStore) -> LlmTier3Classifier:
    from einvoice.llm.spend import DEFAULT_STALE_AFTER, store_budget
    from einvoice.llm.tier import LlmTier3Classifier

    resolved = plan.settings
    budget = store_budget(
        spend_store,
        cap_usd=resolved.monthly_cap_usd,
        stale_after=DEFAULT_STALE_AFTER,
        clock=lambda: datetime.now(UTC),
    )
    try:
        return LlmTier3Classifier(
            _llm_provider(resolved),
            taxonomy,
            excerpts=plan.excerpts,
            rule=plan.rule,
            lines_per_request=resolved.lines_per_request,
            concurrency=resolved.concurrency,
            budget=budget,
            prices=resolved.prices,
            effort=resolved.effort,
        )
    except ValueError as error:
        raise SystemExit(f"the LLM tier cannot start: {error}") from None


def _llm_pool_size(plan: _LlmPlan | None, base: int) -> int:
    return base + (plan.settings.concurrency if plan is not None else 0)


def _build_tiers(
    args: argparse.Namespace, taxonomy: Taxonomy, normalization: NormalizationConfig
) -> tuple[Classifier, Classifier | None, Classifier | None]:
    categories = [c.id for c in taxonomy.categories]

    def stub(tier: int, confidence_range: tuple[float, float]) -> StubClassifier:
        return StubClassifier(
            name=f"stub-tier{tier}",
            version=f"stub-tier{tier}-1",
            taxonomy_version=taxonomy.version,
            categories=categories,
            confidence_range=confidence_range,
            seed=args.seed + tier,
        )

    if args.tier1_model:
        from einvoice.tier1 import load_tier1

        tier1: Classifier = load_tier1(
            args.tier1_model,
            taxonomy_version=taxonomy.version,
            normalization=normalization,
        )
    else:
        tier1 = stub(1, args.tier1_confidence)

    if args.tier2_index:
        from einvoice.tier2 import load_tier2

        tier2: Classifier | None = load_tier2(
            args.tier2_index,
            args.embedding_model,
            taxonomy_version=taxonomy.version,
            normalization=normalization,
            threads=config.thread_count("EINVOICE_EMBEDDING_THREADS"),
        )
    elif args.no_tier2:
        tier2 = None
    else:
        tier2 = stub(2, args.tier2_confidence)

    if args.tier3_model:
        from einvoice.tier3 import load_tier3

        tier3: Classifier | None = load_tier3(
            args.tier3_model,
            taxonomy_version=taxonomy.version,
            normalization=normalization,
            threads=config.tier3_threads(),
        )
    elif args.no_tier3 or args.tier3_llm:
        tier3 = None
    else:
        tier3 = stub(3, args.tier3_confidence)
    return tier1, tier2, tier3


def _intake_rules(args: argparse.Namespace, taxonomy: Taxonomy) -> IntakeRules | None:
    if not args.intake_rules:
        return None
    try:
        return load_intake_rules(args.intake_rules, taxonomy=taxonomy)
    except IntakeRulesError as e:
        raise SystemExit(str(e)) from None


def _print_intake(rules: IntakeRules | None) -> None:
    if rules is not None:
        print(f"intake rules: {rules.version} ({len(rules.patterns)} patterns)")


def _print_tiers(
    tier1: Classifier | None, tier2: Classifier | None, tier3: Classifier | None
) -> None:
    for number, tier in ((1, tier1), (2, tier2), (3, tier3)):
        print(
            f"tier {number}: off" if tier is None else f"tier {number}: {tier.name} {tier.version}"
        )


def _refuse(error: Exception) -> NoReturn:
    raise SystemExit(str(error)) from None


def _lock_refusal(lock: str, timeout: float, holder: str) -> NoReturn:
    raise SystemExit(
        f"could not acquire the {lock!r} lock within {timeout}s: {holder}. "
        "Retry once it finishes, or raise --lock-timeout."
    ) from None
