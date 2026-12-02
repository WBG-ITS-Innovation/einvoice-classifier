from __future__ import annotations

from pathlib import Path

import yaml

from einvoice.setup.common import POLICY_BUNDLE, YES_NO, SetupError
from einvoice.setup.session import Session, _one_line
from profiles.pack import DEFAULT_PACK, MANIFEST, CountryPack, PackError, load_pack


def configure_pack(session: Session) -> CountryPack:
    session.prompter.say("\nCountry pack")
    packs = sorted(
        str(manifest.parent.relative_to(session.root))
        for manifest in (session.root / "profiles").glob(f"*/{MANIFEST}")
    )
    current = session.existing.get("EINVOICE_COUNTRY_PACK") or DEFAULT_PACK

    def check(answer: str) -> tuple[str, CountryPack]:
        try:
            return answer, load_pack(session.root / answer)
        except (PackError, OSError, yaml.YAMLError) as error:
            raise SetupError(f"that pack does not load: {error}") from None

    value, pack = session.ask_valid(
        "country_pack",
        "Country pack",
        check,
        default=current,
        choices=packs or None,
    )
    session.set("EINVOICE_COUNTRY_PACK", value)
    session.pack_dir = value
    session.note("country pack", f"{value} ({pack.name})")
    return pack


def configure_policy(session: Session, pack: CountryPack) -> None:
    from thresholds.schema import load_policy, validate_policy

    folder = pack.thresholds.parent
    names = sorted(path.name for path in folder.glob("*.yaml"))
    override = session.existing.get("EINVOICE_POLICY")
    current = (
        Path(override).name if override and Path(override).name in names else pack.thresholds.name
    )

    def check(answer: str) -> Path:
        path = folder / answer
        try:
            errors = validate_policy(load_policy(path))
        except Exception as error:  # noqa: BLE001 - any failure to load is a refusal of the answer
            raise SetupError(f"{answer} does not load: {_one_line(error)}") from None
        if errors:
            raise SetupError(f"{answer} is not a valid policy: {'; '.join(errors)}")
        return path

    path = session.ask_valid(
        "threshold_policy",
        "Threshold policy",
        check,
        default=current,
        choices=names,
    )
    if path.resolve() == pack.thresholds.resolve():
        session.set("EINVOICE_POLICY", None)
    else:
        session.set("EINVOICE_POLICY", _in_pack(session, pack, path))
    session.note("threshold policy", path.name)
    found = POLICY_BUNDLE.search(_policy_description(path))
    session.policy_bundle = found.group(1) if found else None


def _in_pack(session: Session, pack: CountryPack, path: Path) -> str:
    inside = path.resolve().relative_to(pack.root.resolve())
    return f"{session.pack_dir.rstrip('/')}/{inside.as_posix()}"


def _policy_description(path: Path) -> str:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return " ".join(str(data.get("description") or "").split()) if isinstance(data, dict) else ""


def configure_intake(session: Session, pack: CountryPack) -> None:
    session.prompter.say("\nIntake rules")
    if pack.intake_rules is None:
        session.set("EINVOICE_INTAKE_RULES", None)
        session.note("intake rules", "none in this pack")
        return
    relative = _in_pack(session, pack, pack.intake_rules)
    answer = session.prompter.ask(
        "intake_rules",
        f"Label template families before the cache with {relative}",
        default="yes",
        choices=YES_NO,
    )
    session.set("EINVOICE_INTAKE_RULES", relative if answer == "yes" else None)
    session.note("intake rules", relative if answer == "yes" else "off")


def _taxonomy_version(session: Session, pack: CountryPack) -> str:
    from taxonomy.schema import load_taxonomy

    override = session.existing.get("EINVOICE_TAXONOMY")
    path = session.root / override if override else pack.taxonomy
    if override and not path.is_file():
        session.prompter.say(
            f"  EINVOICE_TAXONOMY names {override}, which does not exist; using the pack's "
            f"taxonomy instead and clearing the line"
        )
        session.set("EINVOICE_TAXONOMY", None)
        path = pack.taxonomy
    try:
        return load_taxonomy(path).version
    except Exception as error:  # noqa: BLE001 - any failure to load is a refusal of the answer
        raise SetupError(f"the taxonomy {path} does not load: {_one_line(error)}") from None
