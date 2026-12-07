from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from einvoice import config
from einvoice.setup.common import (
    CONTAINER_MODELS,
    DEFAULT_NORMALIZATION,
    LLM_FIELDS,
    LLM_PREFIX,
    NONE,
    SKIP,
    TIER_VARIABLES,
    SetupError,
)
from einvoice.setup.session import Session, _named, _one_line, _writable
from profiles.pack import CountryPack, PackError, load_llm_prompt


def _manifest(directory: Path) -> Any:
    return json.loads((directory / "manifest.json").read_text(encoding="utf-8"))


def candidates(models: Path, tier: str) -> list[str]:
    folder = models / tier
    if not folder.is_dir():
        return []
    return sorted(p.name for p in folder.iterdir() if (p / "manifest.json").is_file())


def missing_artifacts(directory: Path) -> list[str]:
    artifacts = _manifest(directory).get("artifacts") or {}
    return [name for name in artifacts if not (directory / name).exists()]


def _complete(models: Path, tier: str, name: str) -> bool:
    return not missing_artifacts(models / tier / name)


def _current_name(value: str | None, tier: str) -> str | None:
    if not value:
        return None
    prefix = f"{CONTAINER_MODELS}/{tier}/"
    return value[len(prefix) :].strip("/") if value.startswith(prefix) else None


def _wait_for_artifacts(session: Session, directories: Sequence[Path]) -> bool:
    while True:
        missing = [(d, missing_artifacts(d)) for d in directories]
        missing = [(d, names) for d, names in missing if names]
        if not missing:
            return True
        lines = [f"  copy into {d}: {', '.join(names)}" for d, names in missing]
        if not session.prompter.interactive:
            raise SetupError("model weights are missing:\n" + "\n".join(lines))
        session.prompter.say("  the weights are not there yet:\n" + "\n".join(lines))
        reply = session.prompter.ask(
            "copied",
            "  Press Enter once they are copied, or type skip",
            default="",
        )
        if reply.strip().lower() == SKIP:
            return False


def _verify(
    session: Session,
    tier: str,
    path: Path,
    *,
    embedding: Path | None,
    taxonomy_version: str,
    normalization: str,
) -> str | None:
    while True:
        session.prompter.say(f"  loading {path.name} the way the worker will...")
        try:
            return session.checks.load_model(
                tier,
                path,
                embedding=embedding,
                taxonomy_version=taxonomy_version,
                normalization=normalization,
            )
        except Exception as failure:  # noqa: BLE001 - any failure to load is a refusal of the answer
            message = f"{path.name} does not load: {_one_line(failure)}"
            if not session.prompter.interactive:
                raise SetupError(message) from None
            session.prompter.say(f"  {message}")
            choice = session.prompter.ask(
                f"{tier}_failed",
                "  Retry after fixing it, or skip this tier",
                default="retry",
                choices=("retry", SKIP),
            )
            if choice == SKIP:
                return None


def _choose_model(session: Session, tier: str, key: str, question: str) -> str | None:
    models = session.root / "models"
    names = candidates(models, tier)
    current = _current_name(session.existing.get(TIER_VARIABLES.get(tier, "")), tier)
    if current not in names:
        ready = [n for n in names if _complete(models, tier, n)]
        current = ready[-1] if ready else NONE
    if not names:
        session.prompter.say(
            f"  no {tier} artifact under {models / tier}; each needs its manifest.json"
        )
    answer = session.prompter.ask(key, question, default=current, choices=(*names, NONE))
    return None if answer == NONE else answer


def configure_tier1(session: Session, taxonomy_version: str) -> str:
    session.prompter.say("\nTier 1")
    models = session.root / "models"
    normalization = session.existing.get("EINVOICE_NORMALIZATION") or DEFAULT_NORMALIZATION
    name = _choose_model(session, "tier1", "tier1_model", "Tier-1 model bundle")
    version = None
    if name is not None:
        directory = models / "tier1" / name
        fitted = _manifest(directory).get("input_normalization") or normalization
        if _wait_for_artifacts(session, [directory]):
            version = _verify(
                session,
                "tier1",
                directory,
                embedding=None,
                taxonomy_version=taxonomy_version,
                normalization=fitted,
            )
        if version is not None:
            normalization = fitted
    if version is None:
        session.set("EINVOICE_TIER1_MODEL", None)
        session.note("tier 1", "placeholder classifier")
    else:
        session.set("EINVOICE_TIER1_MODEL", f"{CONTAINER_MODELS}/tier1/{name}")
        session.note("tier 1", f"{_named(name, version)}, normalization {normalization}")  # type: ignore[arg-type]
    measured = session.policy_bundle
    if measured and measured != version:
        session.prompter.say(
            f"  note: the threshold policy was measured against tier-1 bundle {measured}, and "
            f"this one is {version or 'the placeholder'}; its thresholds may not mean what they "
            f"say for it"
        )
    session.set("EINVOICE_NORMALIZATION", normalization)
    return normalization


def configure_tier2(session: Session, taxonomy_version: str, normalization: str) -> None:
    session.prompter.say("\nTier 2")
    models = session.root / "models"
    name = _choose_model(session, "tier2", "tier2_index", "Tier-2 semantic index")
    version = embedding_name = None
    if name is not None:
        directory = models / "tier2" / name
        embedding_name = _choose_embedding(session, directory)
        if embedding_name is not None:
            embedding = models / "embedding" / embedding_name
            if _wait_for_artifacts(session, [directory, embedding]):
                version = _verify(
                    session,
                    "tier2",
                    directory,
                    embedding=embedding,
                    taxonomy_version=taxonomy_version,
                    normalization=normalization,
                )
    if version is None:
        session.set("EINVOICE_TIER2_INDEX", None)
        session.set("EINVOICE_EMBEDDING_MODEL", None)
        session.note("tier 2", "placeholder classifier")
        return
    session.set("EINVOICE_TIER2_INDEX", f"{CONTAINER_MODELS}/tier2/{name}")
    session.set("EINVOICE_EMBEDDING_MODEL", f"{CONTAINER_MODELS}/embedding/{embedding_name}")
    session.note("tier 2", f"{_named(name, version)} with {embedding_name}")  # type: ignore[arg-type]


def _choose_embedding(session: Session, index: Path) -> str | None:
    wanted = _manifest(index).get("embedding_model_id")
    models = session.root / "models"
    matching = [
        n
        for n in candidates(models, "embedding")
        if _manifest(models / "embedding" / n).get("model_id") == wanted
    ]
    if not matching:
        session.prompter.say(
            f"  {index.name} was built against {wanted}, and no directory under "
            f"{models / 'embedding'} holds that model's manifest; tier 2 stays unset"
        )
        return None
    if len(matching) == 1:
        return matching[0]
    return session.prompter.ask(
        "embedding_model",
        "  Embedding model for that index",
        default=matching[0],
        choices=matching,
    )


def configure_tier3(
    session: Session, pack: CountryPack, taxonomy_version: str, normalization: str
) -> None:
    session.prompter.say("\nTier 3")
    if session.existing.get(f"{LLM_PREFIX}PROVIDER"):
        current = "llm"
    elif session.existing.get("EINVOICE_TIER3_MODEL"):
        current = "model"
    else:
        current = NONE
    kind = session.prompter.ask(
        "tier3",
        "Tier 3: none, a fine-tuned model, or an LLM on Microsoft Foundry",
        default=current,
        choices=(NONE, "model", "llm"),
    )
    if kind == "llm":
        session.set("EINVOICE_TIER3_MODEL", None)
        configure_llm(session, pack)
        return
    _clear_llm(session)
    if kind == NONE:
        session.set("EINVOICE_TIER3_MODEL", None)
        session.note("tier 3", "none: deferred lines wait in AWAITING_TIER3")
        return
    models = session.root / "models"
    name = _choose_model(session, "tier3", "tier3_model", "Tier-3 model")
    version = None
    if name is not None:
        directory = models / "tier3" / name
        if _wait_for_artifacts(session, [directory]):
            version = _verify(
                session,
                "tier3",
                directory,
                embedding=None,
                taxonomy_version=taxonomy_version,
                normalization=normalization,
            )
    if version is None:
        session.set("EINVOICE_TIER3_MODEL", None)
        session.note("tier 3", "none: deferred lines wait in AWAITING_TIER3")
        return
    session.set("EINVOICE_TIER3_MODEL", f"{CONTAINER_MODELS}/tier3/{name}")
    session.note("tier 3", _named(name, version))  # type: ignore[arg-type]


def _clear_llm(session: Session) -> None:
    for name in config.BY_NAME:
        if name.startswith(LLM_PREFIX) and name in session.existing:
            session.set(name, None)


def configure_llm(session: Session, pack: CountryPack) -> None:
    from einvoice.llm.settings import llm_settings, worst_case_seconds
    from einvoice.llm.spend import DEFAULT_STALE_AFTER

    try:
        load_llm_prompt(pack)
    except PackError as error:
        raise SetupError(f"the LLM tier cannot use this pack: {error}") from None
    session.prompter.say("  nothing is sent to the model now; these settings are only checked")
    values: dict[str, str] = {f"{LLM_PREFIX}PROVIDER": "foundry"}
    pending = [suffix for suffix, _ in LLM_FIELDS] + ["API_KEY"]
    while pending:
        for suffix in pending:
            values[LLM_PREFIX + suffix] = _llm_answer(session, suffix)
        pending = []
        try:
            resolved = llm_settings(values)
        except ValueError as refusal:
            pending = _refused_field(session, str(refusal))
            continue
        longest = worst_case_seconds(resolved)
        reserved = DEFAULT_STALE_AFTER.total_seconds()
        if longest >= reserved:
            pending = _refused_field(
                session,
                f"{LLM_PREFIX}TIMEOUT_SECONDS: with its retries one request may take {longest:.0f} s, "
                f"longer than a spend reservation's {reserved:.0f} s",
            )
    endpoint = values[f"{LLM_PREFIX}ENDPOINT"]
    if not endpoint.rstrip("/").endswith("/anthropic"):
        session.prompter.say("  note: a Foundry endpoint for Claude usually ends in /anthropic/")
    for name, value in values.items():
        session.set(name, value)
    session.note(
        "tier 3",
        f"LLM {values[f'{LLM_PREFIX}MODEL']} on Foundry, {values[f'{LLM_PREFIX}CONCURRENCY']} in "
        f"flight, cap {values[f'{LLM_PREFIX}MONTHLY_CAP_USD']} USD a month",
    )


def _llm_answer(session: Session, suffix: str) -> str:
    name = LLM_PREFIX + suffix
    key = f"llm_{suffix.lower()}"
    current = session.existing.get(name) or config.BY_NAME[name].default
    if suffix == "API_KEY":
        keep = " (Enter keeps the current one)" if current else ""
        while True:
            typed = session.prompter.secret(key, f"  API key of the deployment{keep}")
            try:
                return _writable(key, name, typed) if typed else current or ""
            except SetupError as refusal:
                if not session.prompter.interactive:
                    raise
                session.prompter.say(f"  {refusal}")
    question = dict(LLM_FIELDS)[suffix]
    return session.prompter.ask(key, f"  {question}", default=current)


def _refused_field(session: Session, refusal: str) -> list[str]:
    suffix = next(
        (
            s
            for s, _ in (*LLM_FIELDS, ("API_KEY", ""))
            if re.search(rf"\b{LLM_PREFIX}{s}\b", refusal)
        ),
        None,
    )
    if not session.prompter.interactive or suffix is None:
        raise SetupError(refusal)
    session.prompter.say(f"  {refusal}")
    return [suffix]
