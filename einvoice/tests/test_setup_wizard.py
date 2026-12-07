import json
import os
import re
import shutil
import stat
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest
import yaml

from einvoice.cli import main
from einvoice.setup import (
    AnswersPrompter,
    Checks,
    SetupError,
    TerminalPrompter,
    apply_updates,
    checks,
    load_answers,
    read_env,
    redacted_diff,
    render_value,
    run_setup,
)
from einvoice.setup.checks import HostResources, ReaderStatus
from einvoice.setup.postgres_sizing import GIB, VARIABLES, postgres_settings

REPO = Path(__file__).resolve().parents[2]
TIER1 = "svc-test-1"
TIER2 = "index-test-1"
EMBEDDING = "embed-test-1"
TIER3 = "tier3-test-1"
MODEL_ID = "example/embedding"


def _model(
    root: Path, tier: str, name: str, artifacts: list[str], *, present: bool = True, **extra: object
) -> Path:
    directory = root / "models" / tier / name
    directory.mkdir(parents=True)
    manifest = {"artifacts": dict.fromkeys(artifacts, "digest"), **extra}
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if present:
        for artifact in artifacts:
            (directory / artifact).write_text("weights", encoding="utf-8")
    return directory


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "compose.yaml").write_text("name: einvoice\n", encoding="utf-8")
    shutil.copy(REPO / ".env.example", tmp_path / ".env.example")
    shutil.copytree(REPO / "profiles", tmp_path / "profiles")
    _model(tmp_path, "tier1", TIER1, ["pipeline.joblib"], input_normalization="canonical-v1")
    _model(tmp_path, "tier2", TIER2, ["embeddings.npy"], embedding_model_id=MODEL_ID)
    _model(tmp_path, "embedding", EMBEDDING, ["model.onnx"], model_id=MODEL_ID)
    _model(tmp_path, "tier3", TIER3, ["model.onnx"], present=False)
    return tmp_path


class Runaway(BaseException):
    pass


STANDBY = ReaderStatus("PostgreSQL 17.2", True)


class FakeChecks:
    def __init__(
        self,
        *,
        volume: bool = False,
        reachable: bool = True,
        broken: Iterable[str] = (),
        refusal: str = "connection refused",
        resources: HostResources | None = None,
        reader: ReaderStatus | None = STANDBY,
    ) -> None:
        self.resources = resources
        self.reader = reader
        self.inspected: list[str] = []
        self.loaded: list[tuple[str, str, str | None, str]] = []
        self.volume = volume
        self.reachable = reachable
        self.refusal = refusal
        self.broken = set(broken)
        self.connected: list[str] = []

    def load_model(
        self,
        tier: str,
        path: Path,
        *,
        embedding: Path | None,
        taxonomy_version: str,
        normalization: str,
    ) -> str:
        self.loaded.append((tier, path.name, embedding.name if embedding else None, normalization))
        if path.name in self.broken:
            raise ValueError(f"{path.name} failed its parity replay\nsecond line")
        return path.name

    def connect(self, dsn: str) -> str:
        self.connected.append(dsn)
        if len(self.connected) > 5:
            raise Runaway(f"connected {len(self.connected)} times")
        if not self.reachable:
            raise OSError(self.refusal)
        return "PostgreSQL 17.2"

    def checks(self) -> Checks:
        return Checks(
            load_model=self.load_model,
            connect=self.connect,
            volume_exists=lambda: self.volume,
            new_password=lambda: "generated-pw",
            host_resources=lambda: self.resources,
            inspect_reader=self.inspect_reader,
        )

    def inspect_reader(self, dsn: str) -> ReaderStatus:
        self.inspected.append(dsn)
        if self.reader is None:
            raise OSError(f'connection to "{dsn}" failed: password authentication failed')
        return self.reader


def _run(
    root: Path,
    answers: Mapping[str, object],
    *,
    fake: FakeChecks | None = None,
    assume_yes: bool = False,
    env_name: str = ".env",
) -> tuple[int, dict[str, str], str]:
    fake = fake or FakeChecks()
    said: list[str] = []
    prompter = AnswersPrompter(answers, write=said.append)
    env = root / env_name
    code = run_setup(prompter, root=root, env_path=env, checks=fake.checks(), assume_yes=assume_yes)
    return code, read_env(env.read_text(encoding="utf-8")) if env.exists() else {}, "\n".join(said)


BASE = {"database_location": "compose", "tier1_model": TIER1, "tier2_index": TIER2, "tier3": "none"}


def test_updates_replace_uncomment_clear_and_append() -> None:
    text = "A=1\n# B=old\n# prose about C=\nC=3\n# C=example\nC=4\n"
    after = apply_updates(text, {"A": "2", "B": "new", "C": None, "D": "x"})
    assert after.splitlines() == ["A=2", "B=new", "# prose about C=", "# C=", "# C=", "# C=", "D=x"]


def test_other_active_assignments_are_cleared_so_the_new_value_wins() -> None:
    after = apply_updates("A=1\nA=2\n", {"A": "3"})
    assert read_env(after) == {"A": "3"}
    assert after.splitlines() == ["# A=", "A=3"]


def test_read_env_reads_a_file_the_way_compose_does() -> None:
    text = '# A=1\nA=\'x # y\'\nB="z \\"q\\""\nC=abc # rotated\nD=first\nD=last\n'
    assert read_env(text) == {"A": "x # y", "B": 'z "q"', "C": "abc", "D": "last"}


def test_values_compose_would_interpolate_are_quoted_so_they_read_back_unchanged() -> None:
    assert render_value("K", "abc-123_x") == "abc-123_x"
    for value in ("pa$$word", "two words", "it's", 'say "hi"', "back\\slash", "a#b"):
        assert read_env(f"K={render_value('K', value)}\n") == {"K": value}
    assert render_value("K", "pa$$word") == "'pa$$word'"
    with pytest.raises(SetupError, match="both a single quote and a \\$"):
        render_value("K", "it's $5")
    with pytest.raises(SetupError, match="line break"):
        render_value("K", "a\nb")


def test_the_diff_shows_a_changed_secret_line_without_the_secret() -> None:
    before = (
        "EINVOICE_DSN=postgresql://u:old-secret@postgres:5432/d\nPOSTGRES_PASSWORD=old-secret\n"
    )
    after = "EINVOICE_DSN=postgresql://u:new-secret@postgres:5432/d\nPOSTGRES_PASSWORD=new-secret\n"
    diff = redacted_diff(before, after, ".env")
    assert "-EINVOICE_DSN=postgresql://u:***@postgres:5432/d" in diff
    assert "+POSTGRES_PASSWORD=***" in diff
    assert "secret" not in diff


def test_a_fresh_setup_writes_the_compose_database_and_container_paths(root: Path) -> None:
    fake = FakeChecks()
    code, env, _ = _run(root, BASE, fake=fake)
    assert code == 0
    assert env["POSTGRES_PASSWORD"] == "generated-pw"
    assert env["EINVOICE_DSN"] == "postgresql://einvoice:generated-pw@postgres:5432/einvoice"
    assert env["EINVOICE_TIER1_MODEL"] == f"/models/tier1/{TIER1}"
    assert env["EINVOICE_TIER2_INDEX"] == f"/models/tier2/{TIER2}"
    assert env["EINVOICE_EMBEDDING_MODEL"] == f"/models/embedding/{EMBEDDING}"
    assert "EINVOICE_TIER3_MODEL" not in env
    assert env["EINVOICE_INTAKE_RULES"] == "profiles/example/intake_rules/v1.yaml"
    assert stat.S_IMODE(os.stat(root / ".env").st_mode) == 0o600


def test_normalization_follows_the_tier1_bundle_and_binds_the_other_tiers(root: Path) -> None:
    fake = FakeChecks()
    _, env, _ = _run(root, BASE, fake=fake)
    assert env["EINVOICE_NORMALIZATION"] == "canonical-v1"
    assert fake.loaded == [
        ("tier1", TIER1, None, "canonical-v1"),
        ("tier2", TIER2, EMBEDDING, "canonical-v1"),
    ]


DOCKER_VM = HostResources(8 * GIB, 4, "the Docker engine")


def test_setup_writes_postgres_sizes_proposed_from_the_docker_engine(root: Path) -> None:
    code, env, said = _run(root, BASE, fake=FakeChecks(resources=DOCKER_VM))
    assert code == 0
    assert {name: env[name] for name in VARIABLES} == postgres_settings(8 * GIB, 4)
    assert env["EINVOICE_PG_SHARED_BUFFERS"] == "1GB"
    assert "the Docker engine has 8.0 GB and 4 CPUs" in said
    assert "takes effect when the postgres container restarts" in said


def test_postgres_sizes_can_be_left_at_the_compose_defaults(root: Path) -> None:
    _, env, _ = _run(
        root, {**BASE, "postgres_sizing": "keep"}, fake=FakeChecks(resources=DOCKER_VM)
    )
    assert not set(VARIABLES) & set(env)


def test_without_the_hosts_resources_the_sizes_are_left_alone(root: Path) -> None:
    _, env, said = _run(root, BASE, fake=FakeChecks(resources=None))
    assert not set(VARIABLES) & set(env)
    assert "could not read this machine's memory and CPUs" in said


def test_sizes_already_in_the_file_are_kept_unless_the_proposal_is_chosen(root: Path) -> None:
    (root / ".env").write_text(
        "POSTGRES_PASSWORD=kept-pw\nEINVOICE_PG_SHARED_BUFFERS=3GB\n", encoding="utf-8"
    )
    _, env, said = _run(root, BASE, fake=FakeChecks(resources=DOCKER_VM), assume_yes=True)
    assert env["EINVOICE_PG_SHARED_BUFFERS"] == "3GB"
    assert "shared_buffers = 1GB (now 3GB)" in said
    _, env, _ = _run(
        root,
        {**BASE, "postgres_sizing": "write"},
        fake=FakeChecks(resources=DOCKER_VM),
        assume_yes=True,
    )
    assert env["EINVOICE_PG_SHARED_BUFFERS"] == "1GB"


def test_an_external_database_is_not_sized(root: Path) -> None:
    answers = {**BASE, "database_location": "external", "dsn": "postgresql://u:p@db.example:5432/d"}
    _, env, said = _run(root, answers, fake=FakeChecks(resources=DOCKER_VM))
    assert not set(VARIABLES) & set(env)
    assert "shared_buffers" not in said


REPLICA = "postgresql://dashboard:replica-secret@replica.example:5432/einvoice"


def test_without_a_dashboard_dsn_the_dashboard_reads_the_pipeline_database(root: Path) -> None:
    fake = FakeChecks()
    _, env, said = _run(root, BASE, fake=fake)
    assert "EINVOICE_DASHBOARD_DSN" not in env
    assert fake.inspected == []
    assert "reads the pipeline database" in said


def test_a_dashboard_dsn_is_checked_and_its_standby_reported(root: Path) -> None:
    fake = FakeChecks()
    _, env, said = _run(root, {**BASE, "dashboard_dsn": REPLICA}, fake=fake)
    assert env["EINVOICE_DASHBOARD_DSN"] == REPLICA
    assert fake.inspected == [REPLICA]
    assert "connected: PostgreSQL 17.2, a standby (pg_is_in_recovery)" in said
    assert "replica-secret" not in said


def test_a_dashboard_dsn_on_a_primary_is_kept_with_a_warning(root: Path) -> None:
    fake = FakeChecks(reader=ReaderStatus("PostgreSQL 17.2", False))
    _, env, said = _run(root, {**BASE, "dashboard_dsn": REPLICA}, fake=fake)
    assert env["EINVOICE_DASHBOARD_DSN"] == REPLICA
    assert "a primary rather than a standby" in said


def test_an_unreachable_dashboard_dsn_is_refused_unless_kept(root: Path) -> None:
    with pytest.raises(SetupError, match="dashboard_unreachable: no answer"):
        _run(root, {**BASE, "dashboard_dsn": REPLICA}, fake=FakeChecks(reader=None))
    _, env, said = _run(
        root,
        {**BASE, "dashboard_dsn": REPLICA, "dashboard_unreachable": "keep"},
        fake=FakeChecks(reader=None),
    )
    assert env["EINVOICE_DASHBOARD_DSN"] == REPLICA
    assert "password authentication failed" in said
    assert "replica-secret" not in said


def test_a_malformed_dashboard_dsn_is_refused(root: Path) -> None:
    with pytest.raises(SetupError, match="dashboard_dsn: expected postgresql://"):
        _run(root, {**BASE, "dashboard_dsn": "mysql://u:p@h/d"})


def test_a_dashboard_dsn_can_be_cleared_and_never_shows_in_the_diff(root: Path) -> None:
    (root / ".env").write_text(
        f"POSTGRES_PASSWORD=kept-pw\nEINVOICE_DASHBOARD_DSN={REPLICA}\n", encoding="utf-8"
    )
    _, env, said = _run(root, {**BASE, "dashboard_dsn": "none"}, assume_yes=True)
    assert "EINVOICE_DASHBOARD_DSN" not in env
    assert (
        "-EINVOICE_DASHBOARD_DSN=postgresql://dashboard:***@replica.example:5432/einvoice" in said
    )
    assert "replica-secret" not in said


def test_comments_of_the_example_are_kept(root: Path) -> None:
    _run(root, BASE)
    written = (root / ".env").read_text(encoding="utf-8")
    assert written.startswith("# Configuration for the einvoice stack.")
    assert "# --- Compose stack only ---" in written


def test_a_new_password_beside_an_existing_volume_is_refused_without_a_person(root: Path) -> None:
    with pytest.raises(SetupError, match="postgres_password: the einvoice_pgdata volume"):
        _run(root, BASE, fake=FakeChecks(volume=True))
    assert not (root / ".env").exists()


def test_the_volumes_password_can_be_given(root: Path) -> None:
    _, env, _ = _run(root, {**BASE, "postgres_password": "volume-pw"}, fake=FakeChecks(volume=True))
    assert env["POSTGRES_PASSWORD"] == "volume-pw"
    assert ":volume-pw@postgres" in env["EINVOICE_DSN"]


def test_an_existing_password_is_kept(root: Path) -> None:
    (root / ".env").write_text("POSTGRES_PASSWORD=kept-pw\n", encoding="utf-8")
    _, env, _ = _run(root, BASE, fake=FakeChecks(volume=True), assume_yes=True)
    assert env["POSTGRES_PASSWORD"] == "kept-pw"


def test_an_existing_file_is_replaced_from_answers_only_with_yes(root: Path) -> None:
    (root / ".env").write_text("POSTGRES_PASSWORD=kept-pw\n", encoding="utf-8")
    with pytest.raises(SetupError, match="pass --yes"):
        _run(root, BASE)
    assert (root / ".env").read_text(encoding="utf-8") == "POSTGRES_PASSWORD=kept-pw\n"
    code, env, _ = _run(root, BASE, assume_yes=True)
    assert code == 0 and env["EINVOICE_TIER1_MODEL"] == f"/models/tier1/{TIER1}"


def test_missing_weights_name_the_directory_and_the_files(root: Path) -> None:
    with pytest.raises(SetupError, match=rf"models/tier3/{TIER3}: model\.onnx"):
        _run(root, {**BASE, "tier3": "model", "tier3_model": TIER3})


def test_a_model_that_does_not_load_is_refused_with_its_reason(root: Path) -> None:
    with pytest.raises(
        SetupError, match=f"{TIER1} does not load: {TIER1} failed its parity replay$"
    ):
        _run(root, BASE, fake=FakeChecks(broken={TIER1}))


def test_an_index_with_no_matching_embedding_model_leaves_tier2_unset(root: Path) -> None:
    shutil.rmtree(root / "models" / "embedding" / EMBEDDING)
    _, env, said = _run(root, BASE)
    assert "EINVOICE_TIER2_INDEX" not in env and "EINVOICE_EMBEDDING_MODEL" not in env
    assert f"built against {MODEL_ID}" in said


def test_choosing_none_comments_a_tier_out(root: Path) -> None:
    (root / ".env").write_text(f"EINVOICE_TIER1_MODEL=/models/tier1/{TIER1}\n", encoding="utf-8")
    _, env, _ = _run(root, {**BASE, "tier1_model": "none"}, assume_yes=True)
    assert "EINVOICE_TIER1_MODEL" not in env
    written = (root / ".env").read_text(encoding="utf-8").splitlines()
    assert [line for line in written if "EINVOICE_TIER1_MODEL=" in line] == [
        "# EINVOICE_TIER1_MODEL="
    ]


LLM = {
    **BASE,
    "tier3": "llm",
    "llm_endpoint": "https://example.services.ai.azure.com/anthropic/",
    "llm_api_key": "key-123",
    "llm_concurrency": 50,
    "llm_prices": "1,5,0.1,1.25",
    "llm_monthly_cap_usd": 200,
}


def test_the_llm_tier_is_written_with_its_defaults_and_no_fine_tuned_model(root: Path) -> None:
    (root / ".env").write_text(f"EINVOICE_TIER3_MODEL=/models/tier3/{TIER3}\n", encoding="utf-8")
    _, env, said = _run(root, LLM, assume_yes=True)
    assert env["EINVOICE_TIER3_LLM_PROVIDER"] == "foundry"
    assert env["EINVOICE_TIER3_LLM_MODEL"] == "claude-haiku-5-5"
    assert env["EINVOICE_TIER3_LLM_CONCURRENCY"] == "50"
    assert env["EINVOICE_TIER3_LLM_API_KEY"] == "key-123"
    assert "EINVOICE_TIER3_MODEL" not in env
    assert "key-123" not in said


def test_an_invalid_llm_setting_is_refused_by_name(root: Path) -> None:
    with pytest.raises(
        SetupError, match="EINVOICE_TIER3_LLM_CONCURRENCY '0' must be a positive integer"
    ):
        _run(root, {**LLM, "llm_concurrency": 0})


def test_an_llm_timeout_longer_than_a_reservation_is_refused(root: Path) -> None:
    with pytest.raises(SetupError, match="TIMEOUT_SECONDS: with its retries"):
        _run(root, {**LLM, "llm_timeout_seconds": 900})


def test_leaving_the_llm_tier_clears_every_llm_line_and_never_prints_the_key(root: Path) -> None:
    _run(root, LLM)
    _, env, said = _run(root, BASE, assume_yes=True)
    assert not [name for name in env if name.startswith("EINVOICE_TIER3_LLM_")]
    assert "key-123" not in said
    assert "key-123" not in (root / ".env").read_text(encoding="utf-8")


def test_a_cleared_secret_line_is_masked_in_the_diff() -> None:
    before = "EINVOICE_DSN=postgresql://u:one@h/d\nEINVOICE_DSN=postgresql://u:two@h/d\n# POSTGRES_PASSWORD=old\n"
    after = apply_updates(before, {"EINVOICE_DSN": "postgresql://u:three@h/d"})
    diff = redacted_diff(before, after, ".env")
    assert "one" not in diff and "two" not in diff and "three" not in diff
    assert "old" not in redacted_diff(before, before.replace("old", "new"), ".env")


def test_after_choosing_the_llm_the_walkthrough_finds_no_tier3_model_to_turn_on(root: Path) -> None:
    _run(root, LLM)
    lines = (root / ".env").read_text(encoding="utf-8").splitlines()
    first = next(line for line in lines if re.match(r"^#? *EINVOICE_TIER3_MODEL=", line))
    assert first.split("=", 1)[1] == ""


def test_retry_without_a_person_is_refused_rather_than_looped(root: Path) -> None:
    answers = {
        **BASE,
        "database_location": "external",
        "dsn": "postgresql://a:b@db.internal/x",
        "database_unreachable": "retry",
    }
    fake = FakeChecks(reachable=False)
    with pytest.raises(SetupError, match="retry needs a person"):
        _run(root, answers, fake=fake)
    assert len(fake.connected) == 1


def test_a_connection_failure_never_prints_the_password(root: Path) -> None:
    dsn = "postgresql://app:pa%25zzss@db.internal/x"
    fake = FakeChecks(
        reachable=False, refusal='invalid percent-encoded token: "pa%zzss" at pa%25zzss'
    )
    answers = {**BASE, "database_location": "external", "dsn": dsn, "database_unreachable": "keep"}
    _, _, said = _run(root, answers, fake=fake)
    assert "could not connect from this machine" in said
    assert "zzss" not in said


def test_answers_are_read_as_text_so_a_password_is_never_retyped(
    root: Path, tmp_path: Path
) -> None:
    answers = tmp_path / "answers.yaml"
    answers.write_text(
        "database_location: compose\npostgres_password: 0123\ntier1_model: none\n"
        "tier2_index: none\ntier3: none\nintake_rules: yes\n",
        encoding="utf-8",
    )
    _, env, _ = _run(root, load_answers(answers))
    assert env["POSTGRES_PASSWORD"] == "0123"
    assert env["EINVOICE_INTAKE_RULES"] == "profiles/example/intake_rules/v1.yaml"


def test_an_answers_password_replaces_the_one_in_the_file(root: Path) -> None:
    (root / ".env").write_text("POSTGRES_PASSWORD=old-pw\n", encoding="utf-8")
    _, env, _ = _run(root, {**BASE, "postgres_password": "new-pw"}, assume_yes=True)
    assert env["POSTGRES_PASSWORD"] == "new-pw"


def test_a_skipped_bundle_does_not_change_the_normalization(root: Path) -> None:
    (root / "models" / "tier1" / TIER1 / "pipeline.joblib").unlink()
    replies = ["", "", "", "", TIER1, "skip", "none", "none", "yes", "yes"]
    prompter, _, left = _terminal(replies)
    run_setup(prompter, root=root, env_path=root / ".env", checks=FakeChecks().checks())
    env = read_env((root / ".env").read_text(encoding="utf-8"))
    assert left == [] and env["EINVOICE_NORMALIZATION"] == "conservative"


def test_an_unwritable_password_is_asked_again_at_once(root: Path) -> None:
    replies = ["", "", "", "", TIER1, TIER2, "none", "yes", "yes"]
    prompter, said, left = _terminal(replies, secrets=["it's $5", "volume-pw"])
    fake = FakeChecks(volume=True)
    run_setup(prompter, root=root, env_path=root / ".env", checks=fake.checks())
    assert left == [] and any("both a single quote and a $" in line for line in said)
    assert read_env((root / ".env").read_text(encoding="utf-8"))["POSTGRES_PASSWORD"] == "volume-pw"


def test_an_external_database_is_test_connected_from_the_host(root: Path) -> None:
    fake = FakeChecks()
    dsn = "postgresql://app:pw@host.docker.internal:5433/einvoice"
    _, env, said = _run(root, {**BASE, "database_location": "external", "dsn": dsn}, fake=fake)
    assert env["EINVOICE_DSN"] == dsn
    assert fake.connected == ["postgresql://app:pw@localhost:5433/einvoice"]
    assert "connected: PostgreSQL 17.2" in said


def test_an_unreachable_external_database_needs_an_explicit_keep(root: Path) -> None:
    answers = {**BASE, "database_location": "external", "dsn": "postgresql://a:b@db.internal/x"}
    with pytest.raises(SetupError, match="database_unreachable: no answer"):
        _run(root, answers, fake=FakeChecks(reachable=False))
    _, env, _ = _run(
        root, {**answers, "database_unreachable": "keep"}, fake=FakeChecks(reachable=False)
    )
    assert env["EINVOICE_DSN"] == "postgresql://a:b@db.internal/x"


def test_a_malformed_connection_string_is_refused(root: Path) -> None:
    with pytest.raises(SetupError, match="dsn: expected postgresql://"):
        _run(root, {**BASE, "database_location": "external", "dsn": "mysql://a@b/c"})


def test_a_policy_measured_on_another_bundle_is_pointed_out(root: Path) -> None:
    folder = root / "profiles" / "example" / "thresholds"
    policy = yaml.safe_load((folder / "v1.yaml").read_text(encoding="utf-8"))
    policy["description"] = "Scored: tier-1 bundle svc-other-9, under conservative."
    (folder / "v9.yaml").write_text(yaml.safe_dump(policy), encoding="utf-8")
    _, env, said = _run(root, {**BASE, "threshold_policy": "v9.yaml"})
    assert env["EINVOICE_POLICY"] == "profiles/example/thresholds/v9.yaml"
    assert f"measured against tier-1 bundle svc-other-9, and this one is {TIER1}" in said


def test_a_policy_measured_on_the_chosen_bundle_is_not_pointed_out(root: Path) -> None:
    folder = root / "profiles" / "example" / "thresholds"
    policy = yaml.safe_load((folder / "v1.yaml").read_text(encoding="utf-8"))
    policy["description"] = f"Scored: tier-1 bundle {TIER1}."
    (folder / "v9.yaml").write_text(yaml.safe_dump(policy), encoding="utf-8")
    _, _, said = _run(root, {**BASE, "threshold_policy": "v9.yaml"})
    assert "measured against" not in said


def test_the_packs_own_policy_is_left_unassigned(root: Path) -> None:
    _, env, said = _run(root, {**BASE, "threshold_policy": "v1.yaml"})
    assert "EINVOICE_POLICY" not in env
    assert "measured against" not in said


def test_overrides_naming_files_that_moved_are_cleared_in_favour_of_the_pack(root: Path) -> None:
    (root / ".env").write_text(
        "EINVOICE_TAXONOMY=taxonomy/v1.yaml\nEINVOICE_POLICY=thresholds/v1.yaml\n", encoding="utf-8"
    )
    code, env, said = _run(root, BASE, assume_yes=True)
    assert code == 0
    assert "EINVOICE_TAXONOMY" not in env and "EINVOICE_POLICY" not in env
    assert "EINVOICE_TAXONOMY names taxonomy/v1.yaml, which does not exist" in said


def test_an_override_naming_a_taxonomy_that_does_not_load_is_still_refused(root: Path) -> None:
    (root / "broken.yaml").write_text("not: a taxonomy\n", encoding="utf-8")
    (root / ".env").write_text("EINVOICE_TAXONOMY=broken.yaml\n", encoding="utf-8")
    with pytest.raises(SetupError, match=r"the taxonomy .*broken.yaml does not load"):
        _run(root, BASE, assume_yes=True)


def test_unknown_answer_keys_are_refused() -> None:
    with pytest.raises(SetupError, match="unknown keys: tier_1_model"):
        AnswersPrompter({"tier_1_model": "x"})


def test_setup_refuses_outside_a_checkout(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match=r"no compose.yaml"):
        run_setup(AnswersPrompter({}), root=tmp_path, env_path=tmp_path / ".env")


def _terminal(
    replies: Iterable[str], secrets: Iterable[str] = (), *, dashboard_dsn: str = ""
) -> tuple[TerminalPrompter, list[str], list[str]]:
    replies, secrets, said = list(replies), [*secrets, dashboard_dsn], []

    def read(prompt: str) -> str:
        said.append(prompt)
        return replies.pop(0)

    prompter = TerminalPrompter(
        read=read, read_secret=lambda prompt: secrets.pop(0), write=said.append
    )
    return prompter, said, replies


def test_a_person_copies_missing_weights_and_setup_waits_for_them(root: Path) -> None:
    weights = root / "models" / "tier3" / TIER3 / "model.onnx"
    replies = ["", "", "", "", TIER1, TIER2, "model", TIER3, "", "yes", "yes"]
    said = []

    def read(prompt: str) -> str:
        said.append(prompt)
        if "Press Enter once" in prompt:
            weights.write_text("weights", encoding="utf-8")
        return replies.pop(0)

    prompter = TerminalPrompter(read=read, read_secret=lambda prompt: "", write=said.append)
    code = run_setup(prompter, root=root, env_path=root / ".env", checks=FakeChecks().checks())
    env = read_env((root / ".env").read_text(encoding="utf-8"))
    assert code == 0 and replies == []
    assert env["EINVOICE_TIER3_MODEL"] == f"/models/tier3/{TIER3}"
    assert any(f"models/tier3/{TIER3}: model.onnx" in line for line in said)


def test_a_person_can_skip_a_tier_whose_weights_are_missing(root: Path) -> None:
    replies = ["", "", "", "", TIER1, TIER2, "model", TIER3, "skip", "no", "yes"]
    prompter, _, left = _terminal(replies)
    run_setup(prompter, root=root, env_path=root / ".env", checks=FakeChecks().checks())
    env = read_env((root / ".env").read_text(encoding="utf-8"))
    assert left == [] and "EINVOICE_TIER3_MODEL" not in env and "EINVOICE_INTAKE_RULES" not in env


def test_a_person_who_declines_writes_nothing(root: Path) -> None:
    replies = ["", "", "", "", TIER1, TIER2, "none", "yes", "no"]
    prompter, _, _ = _terminal(replies)
    assert run_setup(prompter, root=root, env_path=root / ".env", checks=FakeChecks().checks()) == 1
    assert not (root / ".env").exists()


def test_a_wrong_choice_is_asked_again(root: Path) -> None:
    replies = ["mysql", "", "", "", "", TIER1, TIER2, "none", "yes", "yes"]
    prompter, said, left = _terminal(replies)
    run_setup(prompter, root=root, env_path=root / ".env", checks=FakeChecks().checks())
    assert left == [] and "  choose one of: postgres" in said


def test_the_cli_reports_a_refusal_without_a_traceback(tmp_path: Path) -> None:
    answers = tmp_path / "answers.yaml"
    answers.write_text("tier_1_model: x\n", encoding="utf-8")
    with pytest.raises(
        SystemExit, match=r"^setup: the answers file has unknown keys: tier_1_model"
    ):
        main(["setup", "--answers", str(answers), "--env-file", str(tmp_path / ".env")])


def _docker_answers(
    monkeypatch: pytest.MonkeyPatch, stdout: str = "", returncode: int = 0, raises: bool = False
) -> None:
    def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if raises:
            raise subprocess.TimeoutExpired(argv, 20)
        return subprocess.CompletedProcess(argv, returncode, stdout=stdout, stderr="")

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(subprocess, "run", run)


def test_the_docker_engine_reports_its_memory_and_cpus(monkeypatch: pytest.MonkeyPatch) -> None:
    _docker_answers(monkeypatch, stdout="8321499136 8\n")

    assert checks._docker_engine() == HostResources(8321499136, 8, "the Docker engine")


@pytest.mark.parametrize(
    "stdout, returncode, raises",
    [
        ("8321499136 8\n", 1, False),
        ("8321499136\n", 0, False),
        ("8321499136 8 4\n", 0, False),
        ("<no value> 8\n", 0, False),
        ("", 0, True),
    ],
)
def test_a_docker_engine_that_cannot_answer_is_no_answer(
    monkeypatch: pytest.MonkeyPatch, stdout: str, returncode: int, raises: bool
) -> None:
    _docker_answers(monkeypatch, stdout=stdout, returncode=returncode, raises=raises)

    assert checks._docker_engine() is None


def test_no_docker_on_the_path_is_no_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)

    assert checks._docker_engine() is None


def _machine(monkeypatch: pytest.MonkeyPatch, pages: int | Exception, cpus: int | None) -> None:
    def sysconf(name: str) -> int:
        if isinstance(pages, Exception):
            raise pages
        return 4096 if name == "SC_PAGE_SIZE" else pages

    monkeypatch.setattr(os, "sysconf", sysconf)
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)


def test_this_machine_reports_its_memory_and_cpus(monkeypatch: pytest.MonkeyPatch) -> None:
    _machine(monkeypatch, pages=2_000_000, cpus=12)

    assert checks._this_machine() == HostResources(4096 * 2_000_000, 12, "this machine")


@pytest.mark.parametrize(
    "pages, cpus",
    [(ValueError("unrecognized configuration name"), 12), (0, 12), (2_000_000, None)],
)
def test_a_machine_that_cannot_say_is_no_answer(
    monkeypatch: pytest.MonkeyPatch, pages: int | Exception, cpus: int | None
) -> None:
    _machine(monkeypatch, pages=pages, cpus=cpus)

    assert checks._this_machine() is None


def test_the_machine_answers_when_the_docker_engine_cannot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _docker_answers(monkeypatch, returncode=1)
    _machine(monkeypatch, pages=2_000_000, cpus=12)

    assert checks.host_resources() == HostResources(4096 * 2_000_000, 12, "this machine")
