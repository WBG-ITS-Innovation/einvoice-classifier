from __future__ import annotations

from pathlib import Path

from einvoice.setup.checks import REAL_CHECKS, Checks
from einvoice.setup.common import YES_NO, SetupError
from einvoice.setup.database import configure_dashboard_dsn, configure_database
from einvoice.setup.envfile import apply_updates, read_env, redacted_diff, write_env
from einvoice.setup.pack import (
    _taxonomy_version,
    configure_intake,
    configure_pack,
    configure_policy,
)
from einvoice.setup.prompters import Prompter
from einvoice.setup.session import Session
from einvoice.setup.tiers import configure_tier1, configure_tier2, configure_tier3


def run_setup(
    prompter: Prompter,
    *,
    root: Path,
    env_path: Path,
    checks: Checks = REAL_CHECKS,
    assume_yes: bool = False,
) -> int:
    if not (root / "compose.yaml").is_file():
        raise SetupError(f"run setup from a checkout of the repository: {root} has no compose.yaml")
    exists = env_path.is_file()
    source = env_path if exists else root / ".env.example"
    before = source.read_text(encoding="utf-8")
    session = Session(prompter=prompter, root=root, existing=read_env(before), checks=checks)
    prompter.say(
        f"Writing {env_path} for a local Compose stack, starting from {source.name}.\n"
        f"Retention, drift and worker cadence keep the values already in the file."
    )
    configure_database(session)
    configure_dashboard_dsn(session)
    pack = configure_pack(session)
    configure_policy(session, pack)
    taxonomy_version = _taxonomy_version(session, pack)
    normalization = configure_tier1(session, taxonomy_version)
    configure_tier2(session, taxonomy_version, normalization)
    configure_tier3(session, pack, taxonomy_version, normalization)
    configure_intake(session, pack)

    after = apply_updates(before, session.updates)
    width = max(len(what) for what, _ in session.summary)
    prompter.say("\nSummary")
    for what, outcome in session.summary:
        prompter.say(f"  {what:<{width}}  {outcome}")
    diff = redacted_diff(before, after, env_path.name)
    prompter.say("\n" + (diff or f"{env_path.name} is unchanged"))
    if exists and after == before:
        prompter.say("\nnothing to write")
        return 0
    if prompter.interactive:
        if prompter.ask("write", f"\nWrite {env_path}", default="yes", choices=YES_NO) != "yes":
            prompter.say("nothing was written")
            return 1
    elif exists and not assume_yes:
        raise SetupError(f"{env_path} exists; pass --yes to replace it from the answers file")
    write_env(env_path, after)
    prompter.say(
        f"\nwrote {env_path}. Next:\n"
        f"  docker compose build\n"
        f"  docker compose up -d\n"
        f"  docker compose run --rm einvoice config show\n"
        f"The worker creates the schema and promotes the pack's taxonomy and policy on its "
        f"first start."
    )
    return 0
