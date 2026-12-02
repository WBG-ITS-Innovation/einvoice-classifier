from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from einvoice.llm.provider import LlmReply

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from einvoice import cli
from einvoice.cli import common as cli_common
from einvoice.cli import main
from einvoice.cli import models as cli_models
from einvoice.cli import pipeline as cli_pipeline
from einvoice.tests._cli_helpers import POLICY, TAXONOMY


def _bad_rules(tmp_path: Path) -> str:
    path = tmp_path / "rules.yaml"
    path.write_text(
        "version: v1\ntaxonomy_version: v1\npatterns:\n"
        "  - {name: comision, match: '^comision', category: servicios_bancarios}\n",
        encoding="utf-8",
    )
    return str(path)


@pytest.mark.parametrize(
    "command",
    [
        ["classify-batch", "--input", "unused.csv", "--output", "unused.csv"],
        ["classify"],
        ["worker"],
    ],
)
def test_every_classifying_command_refuses_rules_the_taxonomy_cannot_satisfy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: list[str]
) -> None:
    monkeypatch.delenv("EINVOICE_DSN", raising=False)

    with pytest.raises(SystemExit, match=r"maps to 'servicios_bancarios', which taxonomy v1"):
        main(
            [
                *command,
                "--taxonomy",
                TAXONOMY,
                "--policy",
                POLICY,
                "--intake-rules",
                _bad_rules(tmp_path),
            ]
        )


@pytest.mark.parametrize("command", ["classify", "worker"])
def test_the_database_commands_read_the_rules_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.delenv("EINVOICE_DSN", raising=False)
    monkeypatch.setenv("EINVOICE_INTAKE_RULES", _bad_rules(tmp_path))

    with pytest.raises(SystemExit, match=r"maps to 'servicios_bancarios'"):
        main([command, "--taxonomy", TAXONOMY, "--policy", POLICY])


LLM_ENV = {
    "EINVOICE_TIER3_LLM_PROVIDER": "foundry",
    "EINVOICE_TIER3_LLM_ENDPOINT": "https://example.invalid/anthropic/",
    "EINVOICE_TIER3_LLM_API_KEY": "not-a-real-key",
    "EINVOICE_TIER3_LLM_PRICES": "1,5,0.1,1.25",
    "EINVOICE_TIER3_LLM_MONTHLY_CAP_USD": "10",
}


def _llm_answers(code: int | None) -> Callable[[str, str], LlmReply]:
    from einvoice.llm.prompt import ARTICLES_MARKER
    from einvoice.llm.provider import LlmReply
    from einvoice.llm.spend import Usage

    def reply(system: str, user: str) -> LlmReply:
        lines = user.partition(ARTICLES_MARKER)[2].strip().splitlines()
        answers = [{"item": i, "code": code} for i in range(1, len(lines) + 1)]
        return LlmReply(json.dumps({"answers": answers}), Usage(1000, 50), "end_turn")

    return reply


class TestLlmTier3Selection:
    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name, value in LLM_ENV.items():
            monkeypatch.setenv(name, value)
        for name in ("EINVOICE_TIER3_MODEL", "EINVOICE_DSN"):
            monkeypatch.delenv(name, raising=False)

    def _unreachable_database(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def connect(dsn: str | None, **kwargs: object) -> None:
            raise SystemExit("reached the database")

        for module in (cli_pipeline, cli_models):
            monkeypatch.setattr(module, "_connect", connect)

    def test_classify_batch_refuses_the_llm_tier(self) -> None:
        with pytest.raises(SystemExit, match="classify-batch cannot run the LLM tier"):
            main(
                [
                    "classify-batch",
                    "--input",
                    "unused.csv",
                    "--output",
                    "unused.csv",
                    "--taxonomy",
                    TAXONOMY,
                    "--policy",
                    POLICY,
                ]
            )

    def test_classify_refuses_the_llm_tier(self) -> None:
        with pytest.raises(SystemExit, match="classify cannot run the LLM tier"):
            main(["classify", "--taxonomy", TAXONOMY, "--policy", POLICY])

    def test_classify_batch_runs_with_no_tier3_whatever_the_provider(self, tmp_path: Path) -> None:
        output = tmp_path / "out.csv"

        assert (
            main(
                [
                    "classify-batch",
                    "--input",
                    "profiles/example/fixtures/smoke-items.jsonl",
                    "--output",
                    str(output),
                    "--taxonomy",
                    TAXONOMY,
                    "--policy",
                    POLICY,
                    "--no-tier3",
                ]
            )
            == 0
        )

    def test_tier3_evaluate_refuses_the_llm_tier(self, tmp_path: Path) -> None:
        with pytest.raises(SystemExit, match="tier3 evaluate cannot measure the LLM tier"):
            main(["tier3", "evaluate", "--model", str(tmp_path), "--taxonomy", TAXONOMY])

    @pytest.mark.parametrize(
        "command",
        [
            ["worker", "--tier3-model", "models/tier3/x"],
            ["tier3", "run", "--tier3-model", "models/tier3/x"],
            [
                "classify-batch",
                "--input",
                "unused.csv",
                "--output",
                "unused.csv",
                "--tier3-model",
                "models/tier3/x",
            ],
        ],
    )
    def test_both_tier3_selections_refuse_the_start(
        self, monkeypatch: pytest.MonkeyPatch, command: list[str]
    ) -> None:
        self._unreachable_database(monkeypatch)

        with pytest.raises(
            SystemExit, match="EINVOICE_TIER3_LLM_PROVIDER and EINVOICE_TIER3_MODEL"
        ):
            main([*command, "--taxonomy", TAXONOMY, "--policy", POLICY])

    def test_a_model_the_environment_names_beside_the_provider_refuses_the_start(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EINVOICE_TIER3_MODEL", "models/tier3/x")
        self._unreachable_database(monkeypatch)

        with pytest.raises(
            SystemExit, match="EINVOICE_TIER3_LLM_PROVIDER and EINVOICE_TIER3_MODEL"
        ):
            main(["worker", "--taxonomy", TAXONOMY, "--policy", POLICY])

    @pytest.mark.parametrize("command", [["worker"], ["tier3", "run"]])
    @pytest.mark.parametrize(
        "name, value",
        [
            ("EINVOICE_TIER3_LLM_PRICES", None),
            ("EINVOICE_TIER3_LLM_EFFORT", "extreme"),
            ("EINVOICE_TIER3_LLM_MONTHLY_CAP_USD", "0"),
        ],
    )
    def test_a_bad_llm_setting_refuses_the_start_by_name(
        self, monkeypatch: pytest.MonkeyPatch, command: list[str], name: str, value: str | None
    ) -> None:
        if value is None:
            monkeypatch.delenv(name)
        else:
            monkeypatch.setenv(name, value)
        self._unreachable_database(monkeypatch)

        with pytest.raises(SystemExit, match=f"the LLM tier cannot start: {name}"):
            main([*command, "--taxonomy", TAXONOMY, "--policy", POLICY])

    @pytest.mark.parametrize("command", [["worker"], ["tier3", "run"]])
    def test_a_request_that_can_outlast_its_reservation_refuses_the_start(
        self, monkeypatch: pytest.MonkeyPatch, command: list[str]
    ) -> None:
        monkeypatch.setenv("EINVOICE_TIER3_LLM_TIMEOUT_SECONDS", "150")
        self._unreachable_database(monkeypatch)

        with pytest.raises(
            SystemExit, match=r"up to 1860 s.*1800 s.*lower EINVOICE_TIER3_LLM_TIMEOUT_SECONDS"
        ):
            main([*command, "--taxonomy", TAXONOMY, "--policy", POLICY])

    def test_a_request_exactly_as_long_as_its_reservation_refuses_the_start(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from einvoice.llm import spend
        from einvoice.llm.foundry import DEFAULT_TIMEOUT_SECONDS, worst_case_seconds

        longest = worst_case_seconds(DEFAULT_TIMEOUT_SECONDS)
        monkeypatch.setattr(spend, "DEFAULT_STALE_AFTER", timedelta(seconds=longest))
        self._unreachable_database(monkeypatch)

        with pytest.raises(SystemExit, match=rf"up to {longest:.0f} s.*{longest:.0f} s life"):
            main(["worker", "--taxonomy", TAXONOMY, "--policy", POLICY])

    def test_the_default_timeout_fits_inside_the_reservation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._unreachable_database(monkeypatch)

        with pytest.raises(SystemExit, match="reached the database"):
            main(["worker", "--taxonomy", TAXONOMY, "--policy", POLICY])

    def test_tier3_run_accepts_the_llm_tier_in_place_of_a_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._unreachable_database(monkeypatch)

        with pytest.raises(SystemExit, match="reached the database"):
            main(["tier3", "run", "--taxonomy", TAXONOMY, "--policy", POLICY])

    def test_tier3_run_reads_the_model_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("EINVOICE_TIER3_LLM_PROVIDER")
        monkeypatch.setenv("EINVOICE_TIER3_MODEL", "models/tier3/from-env")

        def load(path: str, **kwargs: object) -> None:
            raise SystemExit(f"loading {path}")

        monkeypatch.setattr("einvoice.tier3.load_tier3", load)

        with pytest.raises(SystemExit, match="loading models/tier3/from-env"):
            main(["tier3", "run", "--taxonomy", TAXONOMY, "--policy", POLICY])

    def test_the_worker_builds_the_llm_tier_from_settings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from einvoice.adapters.memory import InMemorySpendStore
        from einvoice.llm.provider import ScriptedProvider
        from einvoice.llm.spend import reply_tokens, utc_period
        from profiles.pack import current_pack, load_llm_prompt
        from taxonomy.schema import load_taxonomy

        monkeypatch.setenv("EINVOICE_TIER3_LLM_EFFORT", "medium")
        monkeypatch.setenv("EINVOICE_TIER3_LLM_LINES_PER_REQUEST", "2")
        monkeypatch.setenv("EINVOICE_TIER3_LLM_CONCURRENCY", "1")
        monkeypatch.setenv("EINVOICE_TIER3_LLM_MODEL", "claude-test-model")
        taxonomy = load_taxonomy(TAXONOMY)
        first = taxonomy.categories[0]
        provider = ScriptedProvider(
            _llm_answers(first.source_code), name="foundry", model="claude-test-model"
        )
        built = []
        monkeypatch.setattr(
            cli_common,
            "_llm_provider",
            lambda resolved: (built.append(resolved), provider)[1],  # type: ignore[func-returns-value]
        )
        spend = InMemorySpendStore()

        tier = cli._llm_tier(cli._llm_plan(), taxonomy, spend)
        answers = tier.classify_batch([(f"articulo inventado {n}", {}) for n in range(3)])

        [resolved] = built
        assert resolved.effort == "medium"
        assert resolved.model == "claude-test-model"
        assert sorted(call.max_tokens for call in provider.calls) == [
            reply_tokens(1, "medium"),
            reply_tokens(2, "medium"),
        ]
        _, rule = load_llm_prompt(current_pack())
        assert rule in provider.calls[0].system
        assert [a[0].category for a in answers] == [first.id] * 3
        assert tier.version.startswith("llm-foundry-claude-test-model-")
        assert spend.spent(utc_period(datetime.now(UTC))) > 0

    def test_the_llm_tier_holds_the_configured_monthly_cap(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from einvoice.adapters.memory import InMemorySpendStore
        from einvoice.llm.provider import ProviderUnavailable, ScriptedProvider
        from taxonomy.schema import load_taxonomy

        monkeypatch.setenv("EINVOICE_TIER3_LLM_MONTHLY_CAP_USD", "0.000001")
        taxonomy = load_taxonomy(TAXONOMY)
        provider = ScriptedProvider(_llm_answers(taxonomy.categories[0].source_code))
        monkeypatch.setattr(cli_common, "_llm_provider", lambda resolved: provider)

        tier = cli._llm_tier(cli._llm_plan(), taxonomy, InMemorySpendStore())

        with pytest.raises(ProviderUnavailable, match=r"monthly cap of 0.00 USD"):
            tier.classify_batch([("articulo inventado", {})])
        assert provider.calls == []
