# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Composition-root coverage for `runtime.type: external` and `environment.type: none`."""

from __future__ import annotations

import importlib
import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest

import alphaapollo.workflows.setup.composition as workflow_resources
import alphaapollo.workflows.setup.runtime as runtime_resources
from alphaapollo.workflows.config import (
    ConfigError,
    RunConfig,
    execution_label,
    load_run_config,
    parse_run_config,
)

workflow_main = importlib.import_module("alphaapollo.workflows.main")

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_CONFIG = REPOSITORY_ROOT / "examples/math/aime/configs/external_fake_vanilla.yaml"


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

    @pytest.mark.parametrize("launcher_type", ["host", "podman", "bubblewrap"])
    def test_removed_launcher_option_is_rejected_before_session_creation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launcher_type: str
    ) -> None:
        from alphaapollo.reasoning.agents import external

        def unexpected_session(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("removed launcher options must fail before creating a session")

        monkeypatch.setattr(external, "session_factory", unexpected_session)
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"]["launcher"] = {"type": launcher_type}
        with pytest.raises(ConfigError, match="unknown keys.*launcher"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

    def test_removed_codex_profile_does_not_fall_back_to_exec(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"].update(
            agent="codex", session={"profile": "mcp-only-app-server-v1"}
        )
        with pytest.raises(ConfigError, match="cannot configure the 'codex' session.*profile"):
            workflow_resources._validate_composition_config(
                parse_run_config(mapping, base_dir=tmp_path)
            )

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

    def test_tool_result_feedback_is_closed_and_requires_a_tool(self, tmp_path: Path) -> None:
        unknown = _run_mapping(tmp_path)
        unknown["runtimes"]["solver"]["options"]["tool_result_feedback"] = "verbose"
        with pytest.raises(ConfigError, match="tool_result_feedback must be one of"):
            workflow_resources._validate_composition_config(
                parse_run_config(unknown, base_dir=tmp_path)
            )

        unused = _run_mapping(tmp_path)
        unused["runtimes"]["solver"]["options"]["tool_result_feedback"] = "raw"
        with pytest.raises(ConfigError, match="requires at least one AlphaApollo tool"):
            workflow_resources._validate_composition_config(
                parse_run_config(unused, base_dir=tmp_path)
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

    @pytest.mark.parametrize("agent, model", [("codex", "gpt-5.6-sol"), ("pi", "local-model")])
    def test_reuse_session_is_composed_with_a_shared_workspace(
        self, tmp_path: Path, agent: str, model: str
    ) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"].update(
            agent=agent,
            model=model,
            reuse_workspace=True,
            reuse_session=True,
            session={},
        )
        config = parse_run_config(mapping, base_dir=tmp_path)

        with workflow_resources.compose_resources(config) as resources:
            runtime = resources.runtimes["solver"]
            assert runtime._reuse_session is True  # type: ignore[attr-defined]
            session = runtime._session_factory()  # type: ignore[attr-defined]
            try:
                assert session.supports_continuation is True
            finally:
                session.close()

    def test_reuse_session_requires_workspace_and_a_verified_provider(self, tmp_path: Path) -> None:
        missing_workspace = _run_mapping(tmp_path)
        missing_workspace["runtimes"]["solver"]["options"]["reuse_session"] = True
        with pytest.raises(ConfigError, match="requires reuse_workspace"):
            workflow_resources._validate_composition_config(
                parse_run_config(missing_workspace, base_dir=tmp_path)
            )

        unverified = _run_mapping(tmp_path)
        unverified["runtimes"]["solver"]["options"].update(
            reuse_workspace=True,
            reuse_session=True,
        )
        with pytest.raises(ConfigError, match="supported for agents 'codex' and 'pi'"):
            workflow_resources._validate_composition_config(
                parse_run_config(unverified, base_dir=tmp_path)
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

    def test_native_codex_can_use_an_environment_with_its_native_tools(
        self, tmp_path: Path
    ) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["environment"] = {"type": "text_only", "options": {}}
        mapping["runtimes"]["solver"]["options"].update(
            agent="codex", session={"sandbox": "read-only"}
        )
        config = parse_run_config(mapping, base_dir=tmp_path)
        workflow_resources._validate_composition_config(config)
        with workflow_resources.compose_resources(config) as resources:
            assert resources.runtimes["solver"]._environment_factory is not None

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
        session_options = runtime_resources._external_session_options(
            config.runtimes["solver"],
            ("bash",),
            where="runtimes.solver",
            environment_backed=True,
        )

        assert session_options["model"] == "gpt-5.4-mini"
        assert session_options["tool_mode"] == "no_builtin"
        assert "alphaapollo" in session_options["mcp_servers"]

    def test_codex_runtime_model_reaches_the_provider_command(self, tmp_path: Path) -> None:
        from alphaapollo.reasoning.agents.external import session_factory

        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"].update(
            agent="codex",
            model="gpt-5.6-sol",
            session={"sandbox": "workspace-write"},
        )
        config = parse_run_config(mapping, base_dir=tmp_path)
        options = runtime_resources._external_session_options(
            config.runtimes["solver"],
            (),
            where="runtimes.solver",
        )
        session = session_factory("codex", options)()

        argv = session.argv()  # type: ignore[attr-defined]

        assert argv[argv.index("-m") + 1] == "gpt-5.6-sol"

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
            match="'circle_packing', 'default', 'text_only', or 'none'",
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

        session = runtime_resources._external_session_options(
            config.runtimes["solver"], ("bash",), where="runtimes.solver"
        )

        server = session["mcp_servers"]["alphaapollo"]
        assert server["args"][:2] == [
            "-m",
            "alphaapollo.reasoning.agents.external.bridge.mcp_server",
        ]
        assert server["args"][server["args"].index("--tools") + 1] == "bash"
        assert server["args"][server["args"].index("--tool-result-feedback") + 1] == "guided"

    def test_raw_tool_result_feedback_reaches_the_mcp_bridge(self, tmp_path: Path) -> None:
        config = parse_run_config(
            self._bridged(tmp_path, tools=["bash"], tool_result_feedback="raw"),
            base_dir=tmp_path,
        )
        workflow_resources._validate_composition_config(config)

        session = runtime_resources._external_session_options(
            config.runtimes["solver"], ("bash",), where="runtimes.solver"
        )

        args = session["mcp_servers"]["alphaapollo"]["args"]
        assert args[args.index("--tool-result-feedback") + 1] == "raw"

    def test_cgal_grant_uses_the_bounded_direct_bridge(self, tmp_path: Path) -> None:
        config = parse_run_config(
            self._bridged(tmp_path, tools=["cgal_surface_remesh"]),
            base_dir=tmp_path,
        )
        workflow_resources._validate_composition_config(config)

        session = runtime_resources._external_session_options(
            config.runtimes["solver"],
            ("cgal_surface_remesh",),
            where="runtimes.solver",
        )

        args = session["mcp_servers"]["alphaapollo"]["args"]
        assert args[args.index("--tools") + 1] == "cgal_surface_remesh"
        assert args[args.index("--timeout-s") + 1] == "600.0"
        assert "--max-tool-calls" not in args

    def test_codex_grant_keeps_sandbox_and_approves_only_granted_tools(
        self, tmp_path: Path
    ) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"].update(
            agent="codex",
            tools=["bash"],
            session={"sandbox": "workspace-write"},
        )
        config = parse_run_config(mapping, base_dir=tmp_path)

        session = runtime_resources._external_session_options(
            config.runtimes["solver"], ("bash",), where="runtimes.solver"
        )

        assert session["sandbox"] == "workspace-write"
        assert session["mcp_auto_approve_tools"] == {"alphaapollo": ["bash"]}

    def test_codex_auto_approves_the_complete_mixed_math_grant(self, tmp_path: Path) -> None:
        tools = [
            "python_execute",
            "cgal_surface_remesh",
            "matlab_execute",
            "sage_execute",
            "regina_inspect",
            "regina_propose_or_apply",
        ]
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"].update(
            agent="codex",
            tools=tools,
            session={"sandbox": "workspace-write"},
        )
        config = parse_run_config(mapping, base_dir=tmp_path)

        workflow_resources._validate_composition_config(config)
        session = runtime_resources._external_session_options(
            config.runtimes["solver"], tuple(tools), where="runtimes.solver"
        )

        assert session["mcp_auto_approve_tools"] == {"alphaapollo": tools}

    def test_codex_grant_preserves_explicit_third_party_approvals(self, tmp_path: Path) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"]["options"].update(
            agent="codex",
            tools=["bash"],
            session={
                "sandbox": "workspace-write",
                "mcp_servers": {"reference": {"command": "reference-server"}},
                "mcp_auto_approve_tools": {"reference": ["lookup"]},
            },
        )
        config = parse_run_config(mapping, base_dir=tmp_path)

        session = runtime_resources._external_session_options(
            config.runtimes["solver"], ("bash",), where="runtimes.solver"
        )

        assert session["mcp_auto_approve_tools"] == {
            "reference": ["lookup"],
            "alphaapollo": ["bash"],
        }

    def test_math_bridge_forwards_only_required_runtime_settings(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PYTHONPATH", "/opt/matlab/engine")
        monkeypatch.setenv("MLM_LICENSE_FILE", "27000@licenses.example.test")
        config = parse_run_config(
            self._bridged(tmp_path, tools=["matlab_execute"]), base_dir=tmp_path
        )

        session = runtime_resources._external_session_options(
            config.runtimes["solver"], ("matlab_execute",), where="runtimes.solver"
        )

        from alphaapollo.reasoning.agents.external.bridge.mcp_config import (
            alphaapollo_bridge,
        )

        required_path = alphaapollo_bridge(tool_ids=("matlab_execute",))["env"]["PYTHONPATH"]
        bridge_environment = session["mcp_servers"]["alphaapollo"]["env"]
        assert bridge_environment["MLM_LICENSE_FILE"] == "27000@licenses.example.test"
        assert bridge_environment["PYTHONPATH"].split(os.pathsep) == [
            "/opt/matlab/engine",
            required_path,
        ]

    def test_sage_bridge_forwards_only_its_runtime_setting(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ALPHAAPOLLO_SAGE_COMMAND", "/opt/sage/bin/sage")
        monkeypatch.setenv("PYTHONPATH", "/opt/matlab/engine")
        config = parse_run_config(
            self._bridged(tmp_path, tools=["sage_execute"]), base_dir=tmp_path
        )

        session = runtime_resources._external_session_options(
            config.runtimes["solver"], ("sage_execute",), where="runtimes.solver"
        )

        from alphaapollo.reasoning.agents.external.bridge.mcp_config import (
            alphaapollo_bridge,
        )

        required_path = alphaapollo_bridge(tool_ids=("sage_execute",))["env"]["PYTHONPATH"]
        assert session["mcp_servers"]["alphaapollo"]["env"] == {
            "ALPHAAPOLLO_SAGE_COMMAND": "/opt/sage/bin/sage",
            "PYTHONPATH": required_path,
        }

    def test_math_tools_can_share_one_external_agent_bridge(self, tmp_path: Path) -> None:
        tools = [
            "read",
            "python_execute",
            "cgal_surface_remesh",
            "matlab_execute",
            "sage_execute",
            "regina_inspect",
            "regina_propose_or_apply",
        ]
        config = parse_run_config(self._bridged(tmp_path, tools=tools), base_dir=tmp_path)

        workflow_resources._validate_composition_config(config)
        session = runtime_resources._external_session_options(
            config.runtimes["solver"], tuple(tools), where="runtimes.solver"
        )

        args = session["mcp_servers"]["alphaapollo"]["args"]
        assert args[args.index("--tools") + 1] == ",".join(tools)
        assert args[args.index("--timeout-s") + 1] == "600.0"
        assert "--max-tool-calls" not in args

    def test_environment_backed_external_host_math_grant_is_rejected_before_agent_probe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mapping = self._bridged(
            tmp_path,
            tools=["python_execute", "sage_execute"],
        )
        mapping["runtimes"]["solver"]["options"].update(
            agent="pi",
            session={"tool_mode": "no_builtin"},
        )
        mapping["environment"] = {"type": "default", "options": {"max_tool_calls": 2}}
        config = parse_run_config(mapping, base_dir=tmp_path)
        probed = False

        def _unexpected_probe(*_args: object, **_kwargs: object) -> None:
            nonlocal probed
            probed = True

        monkeypatch.setattr(runtime_resources, "_probe_external_session", _unexpected_probe)

        with pytest.raises(
            ConfigError,
            match="cannot route host Math tools.*sage_execute.*environment.type='default'",
        ):
            workflow_resources._validate_composition_config(config)
        assert probed is False

    def test_environment_backed_grant_routes_the_bridge_to_the_runtime(
        self, tmp_path: Path
    ) -> None:
        mapping = self._bridged(tmp_path, tools=["bash"])
        mapping["runtimes"]["solver"]["options"]["session"]["tools"] = []
        mapping["environment"] = {"type": "default", "options": {"max_tool_calls": 2}}
        config = parse_run_config(mapping, base_dir=tmp_path)

        session = runtime_resources._external_session_options(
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
            runtime_resources._external_session_options(
                resource,
                ("bash",),
                where="runtimes.solver",
                environment_backed=True,
            )

    def test_fake_agent_cannot_claim_environment_owned_tools(self, tmp_path: Path) -> None:
        config = parse_run_config(_run_mapping(tmp_path), base_dir=tmp_path)

        with pytest.raises(ConfigError, match="scripted fake agent"):
            runtime_resources._external_session_options(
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

        assert runtime_resources._runtime_tool_ids(config, {}, "solver") == ("bash",)

    def test_runtime_math_preset_expands_before_schema_and_mcp_consumers(
        self, tmp_path: Path
    ) -> None:
        mapping = self._bridged(
            tmp_path,
            tools=["preset-math-topology", "python_execute"],
        )
        config = parse_run_config(mapping, base_dir=tmp_path)

        workflow_resources._validate_composition_config(config)
        tool_ids = runtime_resources._runtime_tool_ids(config, {}, "solver")
        effective = runtime_resources._effective_workflow_config(config, {})
        session = runtime_resources._external_session_options(
            config.runtimes["solver"], tool_ids, where="runtimes.solver"
        )

        assert tool_ids == (
            "regina_inspect",
            "regina_propose_or_apply",
            "python_execute",
        )
        assert effective.roles[0].tools == tool_ids
        args = session["mcp_servers"]["alphaapollo"]["args"]
        assert args[args.index("--tools") + 1] == ",".join(tool_ids)
        assert "preset-" not in args[args.index("--tools") + 1]
        assert execution_label(config) == ("python_execute_regina_inspect_regina_propose_or_apply")

    def test_role_math_preset_expands_and_omitted_tools_stay_disabled(self, tmp_path: Path) -> None:
        mapping = self._bridged(tmp_path)
        mapping["workflow"]["roles"][0]["tools"] = ["preset-math-geometry"]
        config = parse_run_config(mapping, base_dir=tmp_path)

        workflow_resources._validate_composition_config(config)
        tool_ids = runtime_resources._runtime_tool_ids(config, {}, "solver")
        session = runtime_resources._external_session_options(
            config.runtimes["solver"], tool_ids, where="runtimes.solver"
        )

        assert tool_ids == ("cgal_surface_remesh",)
        assert "python_execute" not in tool_ids
        args = session["mcp_servers"]["alphaapollo"]["args"]
        assert args[args.index("--tools") + 1] == "cgal_surface_remesh"
        assert "--max-tool-calls" not in args

    def test_unknown_math_preset_fails_before_agent_probe(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mapping = self._bridged(tmp_path, tools=["preset-math-unknown"])
        config = parse_run_config(mapping, base_dir=tmp_path)
        probed = False

        def _unexpected_probe(*_args: object, **_kwargs: object) -> None:
            nonlocal probed
            probed = True

        monkeypatch.setattr(runtime_resources, "_probe_external_session", _unexpected_probe)

        with pytest.raises(ConfigError, match="unknown Math tool preset.*available presets"):
            workflow_resources._validate_composition_config(config)
        assert probed is False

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

        session = runtime_resources._external_session_options(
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


def test_file_submission_option_is_composed(tmp_path: Path) -> None:
    from alphaapollo.workflows.config import ResourceConfig
    from alphaapollo.workflows.setup.composition import compose_external_runtime

    resource = ResourceConfig(
        type="external",
        options={
            "agent": "fake",
            "model": "test",
            "candidate_file": "solution.cpp",
        },
    )
    runtime = compose_external_runtime(resource)
    try:
        assert runtime._candidate_file == "solution.cpp"
    finally:
        runtime.close()


@pytest.mark.parametrize("name", ["../solution.cpp", "/tmp/solution.cpp", "..", ""])
def test_invalid_candidate_file_is_rejected_before_execution(tmp_path: Path, name: str) -> None:
    raw = _run_mapping(tmp_path)
    raw["runtimes"]["solver"]["options"]["candidate_file"] = name
    with pytest.raises(ConfigError, match="candidate_file"):
        workflow_resources._validate_composition_config(parse_run_config(raw, base_dir=tmp_path))


def _cli_stream(agent: str, text: str, *, model: str) -> str:
    if agent == "codex":
        return "\n".join(
            (
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {"id": "answer", "type": "agent_message", "text": text},
                    }
                ),
                json.dumps({"type": "turn.completed", "usage": {}}),
            )
        )
    if agent == "claude_code":
        return "\n".join(
            (
                json.dumps(
                    {
                        "type": "assistant",
                        "message": {"content": [{"type": "text", "text": text}]},
                    }
                ),
                json.dumps({"type": "result", "subtype": "success", "result": text}),
            )
        )
    if agent == "pi":
        return "\n".join(
            (
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": text}],
                            "provider": "test-provider",
                            "model": model,
                        },
                    }
                ),
                json.dumps({"type": "agent_settled"}),
            )
        )
    raise AssertionError(f"unexpected agent {agent!r}")


def _cli_model_arg(agent: str, argv: list[str]) -> str:
    flag = "-m" if agent == "codex" else "--model"
    return argv[argv.index(flag) + 1]


def _solver_and_agent_verifier_mapping(
    tmp_path: Path,
    *,
    agent: str = "codex",
    solver_runtime_model: str = "gpt-5.4",
    solver_role_model: str | None = None,
    verifier_runtime_model: str = "gpt-5.4-mini",
    verifier_role_model: str | None = None,
    solver_session: dict[str, Any] | None = None,
    verifier_session: dict[str, Any] | None = None,
) -> dict[str, Any]:
    (tmp_path / "prepared.jsonl").write_text(
        json.dumps({"task_id": "t-1", "question": "Compute 2 + 2."}) + "\n",
        encoding="utf-8",
    )
    solver_role: dict[str, Any] = {
        "id": "solver",
        "target": "solver",
        "system_prompt": "Solve the problem.",
    }
    if solver_role_model is not None:
        solver_role["model"] = solver_role_model
    verifier_role: dict[str, Any] = {
        "id": "judge",
        "target": "check",
        "system_prompt": "Verify the candidate.",
        "input_template": "Problem: {problem}\nCandidate: {candidate}",
        "output_format": "json",
    }
    if verifier_role_model is not None:
        verifier_role["model"] = verifier_role_model
    return {
        "version": 1,
        "workflow": {
            "version": 1,
            "name": "external-model-authority",
            "roles": [solver_role, verifier_role],
            "steps": [
                {"id": "solve", "kind": "agent", "role": "solver"},
                {"id": "verify", "kind": "verifier", "role": "judge", "output": True},
            ],
            "entry_step": "solve",
            "transitions": [{"source": "solve", "target": "verify"}],
        },
        "dataset": {
            "path": "prepared.jsonl",
            "format": "jsonl",
            "input_key": "question",
            "id_key": "task_id",
        },
        "runtimes": {
            "solver": {
                "type": "external",
                "options": {
                    "agent": agent,
                    "model": solver_runtime_model,
                    "session": {} if solver_session is None else dict(solver_session),
                },
            },
            "verifier_runtime": {
                "type": "external",
                "options": {
                    "agent": agent,
                    "model": verifier_runtime_model,
                    "session": {} if verifier_session is None else dict(verifier_session),
                },
            },
        },
        "verifiers": {
            "check": {
                "type": "agent",
                "options": {"runtime": "verifier_runtime"},
            }
        },
        "environment": {"type": "none", "options": {}},
        "output": {"directory": str(tmp_path / "output"), "format": "jsonl"},
    }


class TestExternalRuntimeModelAuthority:
    """Reject role/verifier vs external runtime model conflicts at composition time."""

    @pytest.mark.parametrize("agent", ["codex", "claude_code", "pi"])
    @pytest.mark.parametrize("solver_role_model", [None, "gpt-5.4"])
    def test_solver_omitted_or_matching_model_agrees_across_cli_and_results(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        agent: str,
        solver_role_model: str | None,
    ) -> None:
        from alphaapollo.reasoning.agents.external.cli import CliRun

        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"] = {
            "type": "external",
            "options": {"agent": agent, "model": "gpt-5.4", "session": {}},
        }
        if solver_role_model is not None:
            mapping["workflow"]["roles"][0]["model"] = solver_role_model
        config = parse_run_config(mapping, base_dir=tmp_path)

        seen_argv: list[list[str]] = []

        def spawn(argv: list[str], *, prompt: str, workspace: Path, **_: object) -> CliRun:
            del prompt, workspace
            seen_argv.append(list(argv))
            return CliRun(_cli_stream(agent, "4", model="gpt-5.4"), "", 0, timed_out=False)

        monkeypatch.setattr("alphaapollo.reasoning.agents.external.cli.host_cli_runner", spawn)
        (result,) = workflow_main.run_workflow(config)

        assert len(seen_argv) == 1
        assert _cli_model_arg(agent, seen_argv[0]) == "gpt-5.4"
        assert result.output is not None
        assert result.output.metadata["external"]["model"] == "gpt-5.4"
        assert result.output.turns[0].generation_request.model == "gpt-5.4"

    @pytest.mark.parametrize("agent", ["fake", "codex", "claude_code", "pi"])
    def test_solver_conflicting_role_model_is_rejected_before_resource_startup(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        agent: str,
    ) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"] = {
            "type": "external",
            "options": {"agent": agent, "model": "gpt-5.4", "session": {}},
        }
        mapping["workflow"]["roles"][0]["model"] = "gpt-4o"
        config = parse_run_config(mapping, base_dir=tmp_path)

        def must_not_run(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("conflicting model must be rejected before probing or building")

        monkeypatch.setattr(runtime_resources, "_probe_external_session", must_not_run)
        monkeypatch.setattr(runtime_resources, "_build_runtime", must_not_run)

        with pytest.raises(ConfigError) as raised:
            workflow_resources.compose_resources(config)

        message = str(raised.value)
        assert "workflow.roles.solver.model" in message
        assert "runtimes.solver.options.model" in message
        assert "'gpt-4o'" in message
        assert "'gpt-5.4'" in message

    @pytest.mark.parametrize(
        ("role_model", "runtime_model", "session"),
        [
            ("gpt-5", "configured_default", {}),
            ("configured_default", "gpt-5", {}),
            ("gpt-5", "configured_default", {"configured_default": True}),
            ("gpt-5", "pi-configured-default", {"configured_default": True}),
        ],
    )
    def test_solver_configured_default_vs_explicit_model_is_rejected_both_ways(
        self,
        tmp_path: Path,
        role_model: str,
        runtime_model: str,
        session: dict[str, Any],
    ) -> None:
        mapping = _run_mapping(tmp_path)
        mapping["runtimes"]["solver"] = {
            "type": "external",
            "options": {"agent": "pi", "model": runtime_model, "session": session},
        }
        mapping["workflow"]["roles"][0]["model"] = role_model
        config = parse_run_config(mapping, base_dir=tmp_path)

        with pytest.raises(ConfigError) as raised:
            workflow_resources.validate_composition_config(config)

        message = str(raised.value)
        assert "workflow.roles.solver.model" in message
        assert "runtimes.solver.options.model" in message
        assert repr(role_model) in message
        assert repr(runtime_model) in message

    @pytest.mark.parametrize("agent", ["codex", "claude_code", "pi"])
    @pytest.mark.parametrize("verifier_role_model", [None, "gpt-5.4-mini"])
    def test_agent_verifier_omitted_or_matching_model_agrees_across_cli_and_results(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        agent: str,
        verifier_role_model: str | None,
    ) -> None:
        from alphaapollo.reasoning.agents.external.cli import CliRun
        from alphaapollo.reasoning.verification import VerificationResult

        config = parse_run_config(
            _solver_and_agent_verifier_mapping(
                tmp_path,
                agent=agent,
                solver_runtime_model="gpt-5.4",
                solver_role_model="gpt-5.4",
                verifier_runtime_model="gpt-5.4-mini",
                verifier_role_model=verifier_role_model,
            ),
            base_dir=tmp_path,
        )

        seen_argv: list[list[str]] = []

        def spawn(argv: list[str], *, prompt: str, workspace: Path, **_: object) -> CliRun:
            del prompt, workspace
            seen_argv.append(list(argv))
            if len(seen_argv) == 1:
                return CliRun(_cli_stream(agent, "4", model="gpt-5.4"), "", 0, timed_out=False)
            payload = json.dumps({"verdict": "pass", "feedback": "verified", "details": {}})
            return CliRun(_cli_stream(agent, payload, model="gpt-5.4-mini"), "", 0, timed_out=False)

        monkeypatch.setattr("alphaapollo.reasoning.agents.external.cli.host_cli_runner", spawn)
        (result,) = workflow_main.run_workflow(config)

        assert len(seen_argv) == 2
        assert _cli_model_arg(agent, seen_argv[0]) == "gpt-5.4"
        assert _cli_model_arg(agent, seen_argv[1]) == "gpt-5.4-mini"

        solver_output = result.steps[0].output
        assert solver_output.metadata["external"]["model"] == "gpt-5.4"
        assert solver_output.turns[0].generation_request.model == "gpt-5.4"

        verification = result.steps[1].output
        assert isinstance(verification, VerificationResult)
        assert verification.verdict == "pass"
        assert verification.details["model"] == "gpt-5.4-mini"
        assert verification.agent_result is not None
        assert verification.agent_result.metadata["external"]["model"] == "gpt-5.4-mini"
        assert verification.agent_result.turns[0].generation_request.model == "gpt-5.4-mini"

    @pytest.mark.parametrize(
        ("verifier_role_model", "verifier_runtime_model"),
        [
            ("gpt-4o", "gpt-5.4-mini"),
            ("gpt-5", "configured_default"),
            ("configured_default", "gpt-5"),
        ],
    )
    def test_agent_verifier_conflicting_model_is_rejected_before_resource_startup(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        verifier_role_model: str,
        verifier_runtime_model: str,
    ) -> None:
        config = parse_run_config(
            _solver_and_agent_verifier_mapping(
                tmp_path,
                agent="codex",
                verifier_runtime_model=verifier_runtime_model,
                verifier_role_model=verifier_role_model,
            ),
            base_dir=tmp_path,
        )

        def must_not_run(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("conflicting verifier model must fail before probing or building")

        monkeypatch.setattr(runtime_resources, "_probe_external_session", must_not_run)
        monkeypatch.setattr(runtime_resources, "_build_runtime", must_not_run)

        with pytest.raises(ConfigError) as raised:
            workflow_resources.compose_resources(config)

        message = str(raised.value)
        assert "workflow.roles.judge.model" in message
        assert "verifiers.check" in message
        assert "runtimes.verifier_runtime.options.model" in message
        assert repr(verifier_role_model) in message
        assert repr(verifier_runtime_model) in message

    def test_final_response_mode_still_rejects_conflicting_role_model(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from alphaapollo.workflows.setup.math import resources as math_resources

        mapping = _run_mapping(tmp_path)
        mapping["environment"] = {"type": "circle_packing", "options": {}}
        mapping["memory"] = {"mode": "working", "adapter": "math", "options": {}}
        mapping["runtimes"]["solver"] = {
            "type": "external",
            "options": {
                "agent": "codex",
                "model": "configured-model",
                "environment_mode": "final_response",
                "session": {},
            },
        }
        mapping["workflow"]["roles"][0]["model"] = "other-model"
        config = parse_run_config(mapping, base_dir=tmp_path)
        monkeypatch.setattr(math_resources, "validate_memory_composition", lambda _config: None)

        with pytest.raises(ConfigError, match="model.*must match") as raised:
            workflow_resources.validate_composition_config(config)

        message = str(raised.value)
        assert "workflow.roles.solver.model" in message
        assert "runtimes.solver.options.model" in message
        assert "'other-model'" in message
        assert "'configured-model'" in message


def test_failed_candidate_snapshot_keeps_the_invocation_trajectory(tmp_path: Path) -> None:
    """A step that fails after model turns keeps those turns as partial evidence."""

    from alphaapollo.records.workflow import ScoredTask
    from alphaapollo.workflows.run import run_batch

    raw = _run_mapping(tmp_path)
    raw["runtimes"]["solver"] = _external_runtime(
        tool_id="bash",
        tool_arguments={"command": "ls"},
        tool_result="nothing written",
        usage={"input": 11, "output": 7},
    )
    raw["runtimes"]["solver"]["options"]["candidate_file"] = "solution.cpp"
    problem = ScoredTask(id="p", problem="Public problem p.", gold_answer="", metadata={})

    record = run_batch(
        parse_run_config(raw, base_dir=tmp_path), workdir=tmp_path / "w", problems=[problem]
    )[0]

    assert record.termination_reason == "error"
    assert record.metrics_evidence_status == "partial"
    assert record.solver_tool_calls == 1
    assert (record.prompt_tokens, record.completion_tokens) == (11, 7)
    assert any("failed invocation" in gap for gap in record.metrics_evidence_gaps)
    cell = next((tmp_path / "w").glob("*/p0000/sample-000"))
    result = json.loads((cell / "result.json").read_text(encoding="utf-8"))
    assert "could not be opened as a regular file" in result["error"]
    assert result["solver_tool_calls"] == 1
    assert result["metrics_evidence_status"] == "partial"
    assert (cell / "traj.jsonl").stat().st_size


def test_failed_invocation_of_another_input_is_not_projected(tmp_path: Path) -> None:
    from alphaapollo.reasoning.agents import AgentTask
    from alphaapollo.reasoning.agents.evidence import PartialAgentEvidence
    from alphaapollo.records.trajectory.metrics import TrajectoryEvidenceError
    from alphaapollo.workflows._data.projection import write_checkpoint_trajectory_projection

    config = _config(tmp_path)
    task = AgentTask(
        task_id="other:branch-0:solve:iteration-1",
        system="",
        prompt="",
        metadata={
            "workflow_input_id": "other",
            "workflow_step_id": "solve",
            "branch_index": 0,
            "iteration": 1,
        },
    )
    from alphaapollo.reasoning.agents.external import FakeExternalSession
    from alphaapollo.reasoning.agents.external_agent_runtime import ExternalAgentRuntime

    runtime = ExternalAgentRuntime(
        lambda: FakeExternalSession(answer="done"),
        agent="fake",
        model="test",
        workspace_root=tmp_path / "ws",
    )
    try:
        (completed,) = runtime.run_batch([task])
    finally:
        runtime.close()
    assert completed.turns
    foreign = PartialAgentEvidence(task, completed)
    path = tmp_path / "traj.jsonl"
    with pytest.raises(TrajectoryEvidenceError, match="does not belong"):
        write_checkpoint_trajectory_projection(
            config, path, input_id="t-1", session_id="s", failed_invocations=(foreign,)
        )
    assert not path.exists()


def test_zero_turn_failure_keeps_the_base_error_and_writes_no_trajectory(tmp_path: Path) -> None:
    """A failure before any turn adds no evidence, no gap and no error suffix."""

    from alphaapollo.reasoning.agents import AgentResult, AgentTask
    from alphaapollo.reasoning.agents.evidence import PartialAgentEvidence
    from alphaapollo.records.workflow import ScoredTask
    from alphaapollo.workflows._data.projection import write_checkpoint_trajectory_projection
    from alphaapollo.workflows.run import run_batch

    config = _config(tmp_path)
    task = AgentTask(
        task_id="t-1:branch-0:solve:iteration-1",
        system="",
        prompt="",
        metadata={
            "workflow_input_id": "t-1",
            "workflow_step_id": "solve",
            "branch_index": 0,
            "iteration": 1,
        },
    )
    empty = PartialAgentEvidence(task, AgentResult(task_id=task.task_id, final_text=""))
    path = tmp_path / "traj.jsonl"
    assert not write_checkpoint_trajectory_projection(
        config, path, input_id="t-1", session_id="s", failed_invocations=(empty,)
    )
    assert not path.exists()

    # End to end: an agent that returns no turns and writes no candidate.
    raw = _run_mapping(tmp_path)
    raw["runtimes"]["solver"] = _external_runtime(answer="")
    raw["runtimes"]["solver"]["options"]["candidate_file"] = "solution.cpp"
    problem = ScoredTask(id="p", problem="Public problem p.", gold_answer="", metadata={})
    record = run_batch(
        parse_run_config(raw, base_dir=tmp_path), workdir=tmp_path / "w", problems=[problem]
    )[0]
    cell = next((tmp_path / "w").glob("*/p0000/sample-000"))
    result = json.loads((cell / "result.json").read_text(encoding="utf-8"))
    assert result["error"] == (
        "ValueError: candidate file 'solution.cpp' could not be opened as a regular file"
    )
    assert record.metrics_evidence_status == "unavailable"
    assert not (cell / "traj.jsonl").exists() or not (cell / "traj.jsonl").stat().st_size


_INTERRUPTED_CELLS_SCRIPT = r"""
import json
import sys
from pathlib import Path

from alphaapollo.records.workflow import ScoredTask
from alphaapollo.workflows.config import parse_run_config
from alphaapollo.workflows.run import run_batch

root, cli, resume = Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "resume"
(root / "prepared.jsonl").write_text(json.dumps({"task_id": "t", "question": "q"}) + "\n")
raw = {
    "version": 1,
    "workflow": {
        "version": 1,
        "name": "w",
        "roles": [{"id": "solver", "target": "solver", "system_prompt": "S"}],
        "steps": [{"id": "solve", "kind": "agent", "role": "solver", "output": True}],
        "entry_step": "solve",
        "transitions": [],
    },
    "dataset": {
        "path": "prepared.jsonl", "format": "jsonl", "input_key": "question", "id_key": "task_id"
    },
    "runtimes": {"solver": {"type": "external", "options": {
        "agent": "claude_code", "model": "m", "session": {"cli": cli, "timeout_s": 300}}}},
    "verifiers": {},
    "environment": {"type": "none", "options": {}},
    "output": {"directory": str(root / "output"), "format": "jsonl"},
    "execution": {"samples": 1, "concurrency": 2},
}
problems = [
    ScoredTask(id=f"p{i}", problem=f"P {i}", gold_answer="42", metadata={}) for i in range(2)
]
print("starting", flush=True)
config = parse_run_config(raw, base_dir=root)
records = run_batch(config, workdir=root / "w", problems=problems, resume=resume)
print(json.dumps([[r.termination_reason, r.correct] for r in records]), flush=True)
"""


def _claude_stream_agent(path: Path, *, sleep: str) -> Path:
    import shlex

    # The answer is already on stdout when the agent hangs, so a cut-off cell
    # would otherwise look correct.
    pid_directory = path.with_suffix(".pids")
    pid_directory.mkdir()
    path.write_text(
        "#!/bin/sh\n"
        f"echo $$ > {shlex.quote(str(pid_directory))}/agent-$$.pid\n"
        "cat >/dev/null\n"
        'echo \'{"type":"system","subtype":"init","session_id":"s1","model":"m"}\'\n'
        'echo \'{"type":"assistant","message":{"role":"assistant","content":'
        '[{"type":"text","text":"42"}],"usage":{"input_tokens":5,"output_tokens":3}}}\'\n'
        'echo \'{"type":"result","subtype":"success","is_error":false,"result":"42",'
        '"session_id":"s1","usage":{"input_tokens":5,"output_tokens":3}}\'\n'
        f"{sleep}\n"
    )
    path.chmod(0o755)
    return path


@pytest.mark.parametrize(
    ("interrupts", "gap_s"),
    [(1, 0.0), (2, 0.0), (2, 0.02)],
    ids=["once", "twice-0ms", "twice-20ms"],
)
def test_interrupted_concurrent_cells_are_retried_on_resume(
    tmp_path: Path, interrupts: int, gap_s: float
) -> None:
    """Cells cut off by Ctrl-C are retryable errors, never finished results.

    A second Ctrl-C ~20 ms later lands while the pool waits for its workers and
    clears the process-wide flag early; the per-cell decision must not depend on it.
    """

    import re
    import signal
    import subprocess
    import sys
    import time
    from uuid import uuid4

    # A unique sleep duration marks this test's agents (concurrent runs are safe).
    tag = f"96.{uuid4().int}"
    pattern = f"^sleep {re.escape(tag)}$"
    slow = _claude_stream_agent(tmp_path / "slow.sh", sleep=f"sleep {tag}")
    fast = _claude_stream_agent(tmp_path / "fast.sh", sleep="true")
    run = [sys.executable, "-c", _INTERRUPTED_CELLS_SCRIPT, str(tmp_path)]
    child = subprocess.Popen(
        [*run, str(slow), "fresh"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        assert child.stdout.readline() == "starting\n"
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            running = subprocess.run(
                ["pgrep", "-f", pattern], capture_output=True, text=True
            ).stdout.split()
            if len(running) == 2:
                break
            time.sleep(0.1)
        assert len(running) == 2
        child.send_signal(signal.SIGINT)
        if interrupts == 2:
            time.sleep(gap_s)
            child.send_signal(signal.SIGINT)
        child.communicate(timeout=30)
        survivor_status = subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
        for path in slow.with_suffix(".pids").glob("agent-*.pid"):
            pid = int(path.read_text())
            try:
                command = subprocess.run(
                    ["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True
                ).stdout
                if os.getpgid(pid) == pid and str(slow) in command:
                    os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    # Capture the original check before fallback cleanup; surviving agents still fail.
    assert survivor_status == 1
    results = sorted((tmp_path / "w").glob("*/p000*/sample-000/result.json"))
    # Every cancelled cell records its error even after a second Ctrl-C: the
    # pool waits for its workers with SIGINT blocked, so the CPython < 3.13
    # Thread.join interrupt bug cannot mark a live worker stopped and let the
    # interpreter exit under it. Writes are atomic: no temporary file remains.
    assert len(results) == 2
    assert not list((tmp_path / "w").rglob("*.tmp"))
    for path in results:
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["termination_reason"] == "error"
        assert "StopRequested" in saved["error"]

    resumed = subprocess.run(
        [*run, str(fast), "resume"], capture_output=True, text=True, timeout=60, check=True
    )
    assert json.loads(resumed.stdout.splitlines()[-1]) == [["final", True], ["final", True]]
