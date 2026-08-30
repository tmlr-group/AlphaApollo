# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Composition-root coverage for `runtime.type: external` and `environment.type: none`."""

from __future__ import annotations

import importlib
import json
import threading
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.workflows import resources as workflow_resources
from alphaapollo.workflows.config import ConfigError, RunConfig, load_run_config, parse_run_config

workflow_main = importlib.import_module("alphaapollo.workflows.main")

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_CONFIG = REPOSITORY_ROOT / "examples/aime/configs/external_fake_vanilla.yaml"
PODMAN_IMAGE = f"alphaapollo-codex@sha256:{'a' * 64}"
PODMAN_LAUNCHER = {"type": "podman", "options": {"image": PODMAN_IMAGE}}


def _external_runtime(**session_options: Any) -> dict[str, Any]:
    return {
        "type": "external",
        "options": {
            "agent": "fake",
            "model": "scripted-external",
            "session": {"answer": "scripted answer", **session_options},
        },
    }


def _run_mapping(tmp_path: Path) -> dict[str, Any]:
    (tmp_path / "prepared.jsonl").write_text(
        json.dumps({"task_id": "t-1", "question": "public problem", "source": "unit"}) + "\n"
    )
    return {
        "version": 1,
        "workflow": {
            "version": 1,
            "name": "offline-external",
            "roles": [{"id": "solver", "target": "solver", "system_prompt": "Solve the problem."}],
            "steps": [{"id": "solve", "kind": "agent", "role": "solver", "output": True}],
            "entry_step": "solve",
            "transitions": [],
        },
        "dataset": {
            "path": "prepared.jsonl",
            "format": "jsonl",
            "input_key": "question",
            "id_key": "task_id",
            "metadata_keys": ["source"],
        },
        "runtimes": {"solver": _external_runtime()},
        "verifiers": {},
        "environment": {"type": "none", "options": {}},
        "output": {"directory": str(tmp_path / "output"), "format": "jsonl"},
    }


def _config(tmp_path: Path, **overrides: Any) -> RunConfig:
    mapping = _run_mapping(tmp_path)
    mapping.update(overrides)
    return parse_run_config(mapping, base_dir=tmp_path)


def _alphaapollo_runtime() -> dict[str, Any]:
    return {
        "type": "alphaapollo",
        "options": {
            "backend": {"type": "fake", "options": {"text": "offline"}},
            "model": "offline-model",
            "sampling": {"temperature": 0.0, "max_tokens": 32},
            "max_turns": 1,
        },
    }


class TestRuntimeResourceValidation:
    def test_external_runtime_is_accepted(self, tmp_path: Path) -> None:
        workflow_resources._validate_composition_config(_config(tmp_path))

    def test_unknown_runtime_type_names_both_supported_kinds(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["type"] = "codex_direct"
        with pytest.raises(ConfigError, match="'alphaapollo' or 'external'"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_unknown_agent_is_rejected_against_the_closed_registry(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"]["agent"] = "gpt-cli"
        with pytest.raises(ConfigError, match="options.agent must be one of"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_unknown_option_is_rejected(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"]["sandbox"] = "workspace-write"
        with pytest.raises(ConfigError, match="sandbox"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_launcher_schema_error_retains_the_runtime_config_path(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"]["launcher"] = {
            "type": "podman",
            "options": {"image": PODMAN_IMAGE, "privileged": True},
        }

        with pytest.raises(
            ConfigError,
            match=r"runtime 'solver'\.options\.launcher.*unknown options.*privileged",
        ):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_explicit_host_launcher_preserves_the_existing_fake_runtime(
        self, tmp_path: Path
    ) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"]["launcher"] = {"type": "host"}

        with workflow_resources.compose_resources(
            parse_run_config(mapping, base_dir=tmp_path)
        ) as resources:
            assert "solver" in resources.runtimes

    def test_fake_runtime_rejects_a_non_host_launcher(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"]["launcher"] = PODMAN_LAUNCHER

        with pytest.raises(ConfigError, match="does not run a CLI and cannot use a runner"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_launcher_and_session_runner_are_not_competing_authorities(
        self, tmp_path: Path
    ) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"].update(
            agent="codex",
            launcher=PODMAN_LAUNCHER,
            session={"runner": "direct-session-runner"},
        )

        with pytest.raises(ConfigError, match="runner cannot be configured in both"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_probe_and_runtime_factory_share_one_resolved_runner(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from alphaapollo.reasoning.runtime import external as external_registry
        from alphaapollo.reasoning.runtime.external import launchers
        from alphaapollo.reasoning.runtime.external.cli import CliRunner
        from alphaapollo.reasoning.runtime.external.launchers.podman import PodmanCliRunner

        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"].update(
            agent="codex",
            launcher=PODMAN_LAUNCHER,
            session={"sandbox": "read-only"},
        )
        built: list[CliRunner | None] = []
        seen: list[CliRunner | None] = []
        real_build_cli_runner = launchers.build_cli_runner
        real_session_factory = external_registry.session_factory

        def recording_build_cli_runner(value: Any) -> CliRunner | None:
            runner = real_build_cli_runner(value)
            built.append(runner)
            return runner

        def recording_session_factory(
            agent: str,
            options: Any = None,
            *,
            runner: CliRunner | None = None,
        ) -> Any:
            seen.append(runner)
            return real_session_factory(agent, options, runner=runner)

        monkeypatch.setattr(launchers, "build_cli_runner", recording_build_cli_runner)
        monkeypatch.setattr(external_registry, "session_factory", recording_session_factory)

        with workflow_resources.compose_resources(
            parse_run_config(mapping, base_dir=tmp_path)
        ) as resources:
            assert len(built) == 1
            runner = built[0]
            runtime = resources.runtimes["solver"]
            session = runtime._session_factory()  # type: ignore[attr-defined]
            try:
                assert session._settings.runner is runner  # type: ignore[attr-defined]
            finally:
                session.close()

        assert isinstance(runner, PodmanCliRunner)
        assert runner.image == PODMAN_IMAGE
        assert seen == [runner, runner]
        assert seen[0] is seen[1]

    def test_missing_model_is_rejected(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        del mapping["runtimes"]["solver"]["options"]["model"]
        with pytest.raises(ConfigError, match="model"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_bad_session_option_is_a_config_error_not_a_late_type_error(
        self, tmp_path: Path
    ) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"]["session"] = {"nonexistent": True}
        with pytest.raises(ConfigError, match="cannot configure the 'fake' session"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_invalid_session_value_is_a_config_error(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"]["session"] = {"termination_reason": "gave_up"}
        with pytest.raises(ConfigError, match="cannot configure the 'fake' session"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_non_positive_concurrency_is_rejected(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"]["concurrency"] = 0
        with pytest.raises(ConfigError, match="concurrency"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_reuse_workspace_is_accepted_and_composed(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"]["reuse_workspace"] = True
        config = parse_run_config(mapping, base_dir=tmp_path)

        with workflow_resources.compose_resources(config) as resources:
            runtime = resources.runtimes["solver"]
            assert runtime._reuse_workspace is True  # type: ignore[attr-defined]

    def test_non_boolean_reuse_workspace_is_rejected(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"]["reuse_workspace"] = "yes"

        with pytest.raises(ConfigError, match="reuse_workspace must be a bool"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_post_termination_grace_is_composed_into_the_runtime(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"]["post_termination_grace_s"] = 2.5
        config = parse_run_config(mapping, base_dir=tmp_path)

        with workflow_resources.compose_resources(config) as resources:
            runtime = resources.runtimes["solver"]
            assert runtime._post_termination_grace_s == 2.5  # type: ignore[attr-defined]

    @pytest.mark.parametrize(
        "grace",
        [-1, True, float("nan"), float("inf"), threading.TIMEOUT_MAX + 1, 10**1000],
    )
    def test_unusable_post_termination_grace_is_rejected(
        self, tmp_path: Path, grace: object
    ) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"]["post_termination_grace_s"] = grace

        with pytest.raises(ConfigError, match="post_termination_grace_s"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )


class TestEnvironmentRequirement:
    def test_none_is_rejected_when_a_runtime_needs_an_environment(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"] = _alphaapollo_runtime()
        with pytest.raises(ConfigError, match="requires every referenced runtime to own its loop"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_external_runtime_accepts_and_receives_a_configured_environment(
        self, tmp_path: Path
    ) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["environment"] = {"type": "text_only", "options": {}}
        config = parse_run_config(mapping, base_dir=tmp_path)

        workflow_resources._validate_composition_config(config)
        with workflow_resources.compose_resources(config) as resources:
            runtime = resources.runtimes["solver"]
            assert runtime._environment_factory is not None  # type: ignore[attr-defined]

    @pytest.mark.parametrize(
        "launcher",
        [None, PODMAN_LAUNCHER],
        ids=["host", "podman"],
    )
    def test_native_codex_refuses_an_environment_it_cannot_exclusively_own(
        self, tmp_path: Path, launcher: dict[str, Any] | None
    ) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["environment"] = {"type": "text_only", "options": {}}
        mapping["runtimes"]["solver"]["options"].update(
            agent="codex", session={"sandbox": "read-only"}
        )
        if launcher is not None:
            mapping["runtimes"]["solver"]["options"]["launcher"] = launcher

        with pytest.raises(ConfigError, match="Codex cannot disable all native execution tools"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_codex_via_pi_uses_the_runtime_model_and_exclusive_tool_mode(
        self, tmp_path: Path
    ) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["environment"] = {"type": "default", "options": {}}
        mapping["runtimes"]["solver"]["options"].update(
            agent="codex_via_pi",
            model="gpt-5.4-mini",
            tools=["bash"],
            session={},
        )
        config = parse_run_config(mapping, base_dir=tmp_path)

        workflow_resources._validate_composition_config(config)
        session_options = workflow_resources._external_session_options(
            config.runtimes["solver"],
            ("bash",),
            where="runtimes.solver",
            environment_backed=True,
        )

        assert session_options["model"] == "gpt-5.4-mini"
        assert session_options["tool_mode"] == "no_builtin"
        assert "alphaapollo" in session_options["mcp_servers"]

    def test_codex_via_pi_rejects_conflicting_model_authorities(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["environment"] = {"type": "text_only", "options": {}}
        mapping["runtimes"]["solver"]["options"].update(
            agent="codex_via_pi",
            model="gpt-5.4-mini",
            session={"model": "gpt-5.6-sol"},
        )

        with pytest.raises(ConfigError, match="options.model and .*session.model must match"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_unused_alphaapollo_runtime_does_not_force_an_environment(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["unused"] = _alphaapollo_runtime()
        workflow_resources._validate_composition_config(
            parse_run_config(mapping, base_dir=tmp_path)
        )

    def test_workflow_without_any_runtime_is_refused_before_the_environment_question(
        self, tmp_path: Path
    ) -> None:
        # This case used to compose: a deterministic verifier referencing no
        # runtime at all was accepted so that its Environment would not be judged
        # unusable. The topology itself is the defect -- with no agent step
        # nothing produced the candidate, so the verifier judged the problem
        # statement and the report died on an empty agent-target list. The
        # refusal now lands in WorkflowConfig, which is why the runtime set
        # reaching _validate_environment_requirement is never empty.
        mapping = _run_mapping(tmp_path)
        mapping["workflow"]["roles"][0] = {"id": "solver", "target": "judge"}
        mapping["workflow"]["steps"][0]["kind"] = "verifier"
        mapping["runtimes"] = {}
        mapping["verifiers"] = {"judge": {"type": "lean4", "options": {}}}
        mapping["environment"] = {"type": "text_only", "options": {}}
        with pytest.raises(ConfigError, match="at least one agent step"):
            parse_run_config(mapping, base_dir=tmp_path)

    def test_unknown_environment_type_names_the_supported_kinds(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["environment"] = {"type": "sandboxed", "options": {}}
        with pytest.raises(
            ConfigError,
            match="'circle_packing', 'default', 'robotics', 'text_only', or 'none'",
        ):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_none_environment_factory_fails_loudly_if_a_runtime_asks_for_one(self) -> None:
        from alphaapollo.workflows.config import ResourceConfig

        create = workflow_resources._environment_factory(ResourceConfig(type="none", options={}))
        with pytest.raises(ConfigError, match="a runtime asked for an Environment"):
            create(object())


class TestEndToEnd:
    def test_external_run_persists_real_environment_transition(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["environment"] = {"type": "text_only", "options": {}}

        workflow_main.run_workflow(parse_run_config(mapping, base_dir=tmp_path))

        trajectory = json.loads(
            (tmp_path / "output" / "trajectories.jsonl").read_text().splitlines()[0]
        )
        assert trajectory["metadata"]["environment"]["stepped"] is True
        transition = trajectory["turns"][0]["environment_transition"]
        assert transition["metadata"]["external_environment"] == {
            "environment_stepped": True,
            "synthesized": False,
        }
        assert transition["termination_reason"] == "model_output"

    def test_external_run_persists_results_and_labelled_trajectories(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"]["session"] = {
            "answer": "Final answer: 204",
            "tool_id": "bash",
            "tool_arguments": {"command": "python3 -c 'print(204)'"},
            "tool_result": "204",
        }
        config = parse_run_config(mapping, base_dir=tmp_path)

        results = workflow_main.run_workflow(config)

        assert len(results) == 1
        assert results[0].output.final_text == "Final answer: 204"

        output_dir = tmp_path / "output"
        summaries = [
            json.loads(line)
            for line in (output_dir / "workflow_results.jsonl").read_text().splitlines()
        ]
        trajectories = [
            json.loads(line)
            for line in (output_dir / "trajectories.jsonl").read_text().splitlines()
        ]
        assert len(summaries) == 1
        assert len(trajectories) == 1

        trajectory = trajectories[0]
        assert trajectory["metadata"]["policy_source"] == "external_agent"
        assert trajectory["metadata"]["trainable"] is False
        assert [turn["index"] for turn in trajectory["turns"]] == [0, 1]

        tool_turn, final_turn = trajectory["turns"]
        assert tool_turn["generation_response"]["tool_calls"][0]["function"]["name"] == "bash"
        assert tool_turn["environment_transition"]["observation"]["content"] == "204"
        assert tool_turn["environment_transition"]["done"] is False
        assert final_turn["environment_transition"]["done"] is True
        assert final_turn["environment_transition"]["termination_reason"] == "final"
        for turn in trajectory["turns"]:
            response = turn["generation_response"]
            assert response["provenance"] is None
            assert response["response_token_ids"] is None
            assert response["response_logprobs"] is None

    def test_no_host_path_leaks_into_persisted_records(self, tmp_path: Path) -> None:
        config = _config(tmp_path)
        workflow_main.run_workflow(config)
        trajectory = (tmp_path / "output" / "trajectories.jsonl").read_text()
        assert "alphaapollo-external-" not in trajectory


@pytest.mark.parametrize(
    ("filename", "agent"),
    [
        ("external_fake_vanilla.yaml", "fake"),
        ("external_claude_smoke.yaml", "claude_code"),
        ("external_claude_bridged_smoke.yaml", "claude_code"),
        ("external_codex_smoke.yaml", "codex"),
    ],
)
def test_shipped_example_configs_validate(filename: str, agent: str) -> None:
    # The live recipes cost real CLI invocations, so validate them here instead
    # of running them; a broken shipped config should fail in CI, not in a lab.
    path = EXAMPLE_CONFIG.parent / filename
    config = load_run_config(path)
    assert config.environment.type == "none"
    assert {name: resource.type for name, resource in config.runtimes.items()} == {
        "solver": "external",
        "verifier_runtime": "external",
    }
    assert all(dict(resource.options)["agent"] == agent for resource in config.runtimes.values())
    workflow_resources._validate_composition_config(config)


class TestBridgedToolGrants:
    """`tools:` means the same thing for an external runtime as a native one."""

    def _bridged(self, tmp_path: Path, **options: Any) -> dict[str, Any]:
        """A runtime on an agent that can actually be bridged."""

        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"].update(
            agent="claude_code", session={"safe_mode": False}, **options
        )
        return mapping

    def test_a_tool_grant_becomes_the_mcp_bridge(self, tmp_path: Path) -> None:
        config = parse_run_config(self._bridged(tmp_path, tools=["bash"]), base_dir=tmp_path)
        workflow_resources._validate_composition_config(config)

        session = workflow_resources._external_session_options(
            config.runtimes["solver"], ("bash",), where="runtimes.solver"
        )

        server = session["mcp_servers"]["alphaapollo"]
        assert server["args"][:2] == [
            "-m",
            "alphaapollo.reasoning.runtime.external.bridge.mcp_server",
        ]
        assert server["args"][server["args"].index("--tools") + 1] == "bash"

    def test_environment_backed_grant_routes_the_bridge_to_the_runtime(
        self, tmp_path: Path
    ) -> None:
        mapping = self._bridged(tmp_path, tools=["bash"])
        mapping["runtimes"]["solver"]["options"]["session"]["tools"] = []
        mapping["environment"] = {"type": "default", "options": {"max_tool_calls": 2}}
        config = parse_run_config(mapping, base_dir=tmp_path)

        session = workflow_resources._external_session_options(
            config.runtimes["solver"],
            ("bash",),
            where="runtimes.solver",
            environment_backed=True,
        )

        args = session["mcp_servers"]["alphaapollo"]["args"]
        assert args[args.index("--environment-socket") + 1] == (".alphaapollo-environment.json")
        assert "--max-tool-calls" not in args
        assert session["tools"] == ()

    def test_environment_backed_agent_requires_an_explicit_exclusive_mode(self) -> None:
        from alphaapollo.workflows.config import ResourceConfig

        resource = ResourceConfig(
            type="external",
            options={"agent": "future_vendor", "model": "m", "session": {}},
        )

        with pytest.raises(ConfigError, match="no verified exclusive Environment tool mode"):
            workflow_resources._external_session_options(
                resource,
                ("bash",),
                where="runtimes.solver",
                environment_backed=True,
            )

    def test_fake_agent_cannot_claim_environment_owned_tools(self, tmp_path: Path) -> None:
        config = parse_run_config(_run_mapping(tmp_path), base_dir=tmp_path)

        with pytest.raises(ConfigError, match="scripted fake agent"):
            workflow_resources._external_session_options(
                config.runtimes["solver"],
                ("bash",),
                where="runtimes.solver",
                environment_backed=True,
            )

    def test_a_role_grant_reaches_the_runtime_that_executes_it(self, tmp_path: Path) -> None:
        mapping = self._bridged(tmp_path)
        mapping["workflow"]["roles"][0]["tools"] = ["bash"]
        config = parse_run_config(mapping, base_dir=tmp_path)
        workflow_resources._validate_composition_config(config)

        assert workflow_resources._runtime_tool_ids(config, {}, "solver") == ("bash",)

    def test_an_agent_with_no_tool_surface_cannot_be_granted_one(self, tmp_path: Path) -> None:
        # The scripted `fake` agent runs no CLI, so it can serve no bridge.
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"]["tools"] = ["bash"]

        with pytest.raises(ConfigError, match="cannot configure the 'fake' session"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_no_grant_leaves_the_session_untouched(self, tmp_path: Path) -> None:
        config = parse_run_config(_run_mapping(tmp_path), base_dir=tmp_path)

        session = workflow_resources._external_session_options(
            config.runtimes["solver"], (), where="runtimes.solver"
        )

        assert "mcp_servers" not in session

    def test_granting_tools_and_declaring_the_bridge_is_ambiguous(self, tmp_path: Path) -> None:
        mapping = self._bridged(tmp_path, tools=["bash"])
        mapping["runtimes"]["solver"]["options"]["session"]["mcp_servers"] = {
            "alphaapollo": {"command": "python"}
        }

        with pytest.raises(ConfigError, match="declare one or the other"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_an_unknown_tool_fails_before_any_agent_starts(self, tmp_path: Path) -> None:
        mapping = self._bridged(tmp_path, tools=["telepathy"])

        with pytest.raises(ConfigError, match="unknown tool"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_an_agent_that_cannot_serve_the_grant_is_a_config_error(self, tmp_path: Path) -> None:
        # Claude Code disables MCP servers under --safe-mode, so this recipe
        # would have run with none of the tools it asked for.
        mapping = self._bridged(tmp_path, tools=["bash"])
        mapping["runtimes"]["solver"]["options"]["agent"] = "claude_code"
        mapping["runtimes"]["solver"]["options"]["session"] = {"safe_mode": True}

        with pytest.raises(ConfigError, match="safe_mode"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )
