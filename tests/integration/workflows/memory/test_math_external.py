"""Math search composition with native external Agent sessions."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from alphaapollo.workflows.config import ConfigError, ResourceConfig, RunConfig, load_run_config
from alphaapollo.workflows.setup.composition import compose_resources, validate_composition_config
from alphaapollo.workflows.setup.runtime import (
    _external_session_options,
    _validate_runtime_resource,
)

_ROOT = Path(__file__).parents[4]
_METHODS = ("topk", "best_of_n", "beam_search", "openevolve_native", "adaevolve")
_AGENTS = ("codex", "claude_code", "pi", "codex_via_pi")


def _external_math_config(
    *, method: str = "topk", agent: str = "codex", session: dict[str, object] | None = None
) -> RunConfig:
    config = load_run_config(_ROOT / "examples/math/circle_packing/configs" / f"{method}.yaml")
    runtime = ResourceConfig(
        type="external",
        options={
            "agent": agent,
            "model": "configured-model",
            "environment_mode": "final_response",
            "session": session or {},
        },
    )
    return replace(config, runtimes={"solver": runtime})


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("agent", _AGENTS)
def test_external_example_supports_ordinary_workflow_and_harness_overrides(
    method: str, agent: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("skydiscover")
    from alphaapollo.workflows.config import compose_config_mapping, parse_run_config
    from alphaapollo.workflows.run import _apply_override

    monkeypatch.setenv("ALPHAAPOLLO_MODEL", "configured-model")
    path = _ROOT / "examples/math/circle_packing/configs/external.yaml"
    raw = compose_config_mapping(path)
    _apply_override(
        raw, f"workflow=../../../../alphaapollo/configs/domains/math/preset/{method}.yaml"
    )
    _apply_override(raw, f"runtimes.solver.options.agent={agent}")
    config = parse_run_config(raw, base_dir=path.parent)
    validate_composition_config(config)
    assert config.workflow.name == f"math_{method}"
    assert config.memory.options["candidate_budget"] == 2
    assert config.runtimes["solver"].options["model"] == "configured-model"


def test_external_runtime_accepts_explicit_final_response_mode() -> None:
    config = _external_math_config()
    _validate_runtime_resource("solver", config.runtimes["solver"])


@pytest.mark.parametrize("mode", ["automatic", "", None, True])
def test_external_runtime_rejects_unknown_environment_mode(mode: object) -> None:
    resource = _external_math_config().runtimes["solver"]
    resource = replace(resource, options={**resource.options, "environment_mode": mode})
    with pytest.raises(ConfigError, match="environment_mode"):
        _validate_runtime_resource("solver", resource)


@pytest.mark.parametrize("agent", _AGENTS)
def test_final_response_session_uses_one_model_and_native_tools(agent: str) -> None:
    resource = _external_math_config(agent=agent).runtimes["solver"]
    session = _external_session_options(
        resource, (), where="runtimes.solver", environment_backed=True
    )
    assert session["model"] == "configured-model"
    assert "tools" not in session
    assert "tool_mode" not in session
    assert "mcp_servers" not in session


@pytest.mark.parametrize("agent", _AGENTS)
def test_final_response_rejects_session_model_conflict(agent: str) -> None:
    resource = _external_math_config(agent=agent, session={"model": "other-model"}).runtimes[
        "solver"
    ]
    with pytest.raises(ConfigError, match="model.*must match"):
        _external_session_options(resource, (), where="runtimes.solver", environment_backed=True)


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("agent", _AGENTS)
def test_each_math_method_composes_with_each_registered_native_session(
    method: str, agent: str
) -> None:
    pytest.importorskip("skydiscover")
    config = _external_math_config(method=method, agent=agent)
    validate_composition_config(config)
    with compose_resources(config) as resources:
        runtime = resources.runtimes["solver"]
        assert runtime._environment_mode == "final_response"


@pytest.mark.parametrize("environment", ["none", "text_only", "default"])
def test_final_response_rejects_non_math_composition_before_resources(
    environment: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = replace(
        _external_math_config(),
        memory=None,
        environment=ResourceConfig(type=environment, options={}),
    )

    def must_not_build(*args: object, **kwargs: object) -> None:
        raise AssertionError("invalid composition must not construct a Runtime")

    monkeypatch.setattr("alphaapollo.workflows.setup.runtime._build_runtime", must_not_build)
    with pytest.raises(ConfigError, match="final_response.*MathMemory"):
        compose_resources(config)


def test_final_response_requires_non_fake_session() -> None:
    resource = _external_math_config(agent="fake").runtimes["solver"]
    with pytest.raises(ConfigError, match="final_response.*non-fake"):
        _external_session_options(resource, (), where="runtimes.solver", environment_backed=True)


@pytest.mark.parametrize("agent", _AGENTS)
def test_final_response_rejects_environment_owned_tool_grants(agent: str) -> None:
    resource = _external_math_config(agent=agent).runtimes["solver"]
    with pytest.raises(ConfigError, match="final_response.*tools"):
        _external_session_options(
            resource, ("bash",), where="runtimes.solver", environment_backed=True
        )


@pytest.mark.parametrize(
    ("agent", "session"),
    [
        ("claude_code", {"tools": []}),
        ("pi", {"tool_mode": "none"}),
        ("pi", {"tool_mode": "no_builtin"}),
        ("codex_via_pi", {"tool_mode": "allowlist", "tools": ["read"]}),
    ],
)
def test_final_response_rejects_non_native_tool_configuration(
    agent: str, session: dict[str, object]
) -> None:
    resource = _external_math_config(agent=agent, session=session).runtimes["solver"]
    with pytest.raises(ConfigError, match="final_response.*native"):
        _external_session_options(resource, (), where="runtimes.solver", environment_backed=True)


@pytest.mark.parametrize("method", _METHODS)
def test_final_response_rejects_conflicting_role_model(method: str) -> None:
    pytest.importorskip("skydiscover")
    config = _external_math_config(method=method)
    config = replace(
        config,
        workflow=replace(
            config.workflow,
            roles=tuple(replace(role, model="other-model") for role in config.workflow.roles),
        ),
    )
    with pytest.raises(ConfigError, match="model.*must match") as raised:
        validate_composition_config(config)
    message = str(raised.value)
    assert "workflow.roles.optimizer.model" in message
    assert "runtimes.solver.options.model" in message
    assert "'other-model'" in message
    assert "'configured-model'" in message


@pytest.mark.parametrize("agent", _AGENTS)
@pytest.mark.parametrize(
    "arguments", [["--model", "other"], ["--system-prompt=replace"], ["--tools", "read"]]
)
def test_final_response_rejects_unvalidated_cli_overrides(agent: str, arguments: list[str]) -> None:
    resource = _external_math_config(agent=agent, session={"extra_args": arguments}).runtimes[
        "solver"
    ]
    with pytest.raises(ConfigError, match="final_response.*extra_args"):
        _external_session_options(resource, (), where="runtimes.solver", environment_backed=True)


@pytest.mark.parametrize(
    "override", ['model="other"', 'base_instructions="replace"', "features.shell_tool=false"]
)
def test_final_response_rejects_codex_behavior_overrides(override: str) -> None:
    resource = _external_math_config(session={"config_overrides": [override]}).runtimes["solver"]
    with pytest.raises(ConfigError, match="final_response.*config_overrides"):
        _external_session_options(resource, (), where="runtimes.solver", environment_backed=True)


def test_final_response_allows_explicit_codex_provider_routing() -> None:
    overrides = [
        'model_provider="local"',
        'model_providers.local.base_url="http://localhost:8000/v1"',
        'model_reasoning_effort="high"',
    ]
    resource = _external_math_config(session={"config_overrides": overrides}).runtimes["solver"]
    session = _external_session_options(
        resource, (), where="runtimes.solver", environment_backed=True
    )
    assert session["config_overrides"] == overrides


def _native_stream(agent: str, response: str) -> str:
    """Synthetic vendor records at the process boundary, never live-run evidence."""
    usage = {"input_tokens": 100, "output_tokens": 20}
    if agent == "codex":
        records = [
            {
                "type": "item.completed",
                "item": {
                    "id": "call-1",
                    "type": "command_execution",
                    "command": "python candidate.py",
                    "aggregated_output": "native preview",
                    "exit_code": 0,
                },
            },
            {
                "type": "item.completed",
                "item": {
                    "id": "answer",
                    "type": "agent_message",
                    "text": response,
                },
            },
            {"type": "turn.completed", "usage": usage},
        ]
    elif agent == "claude_code":
        records = [
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "call-1",
                            "name": "Bash",
                            "input": {"command": "python candidate.py"},
                        }
                    ]
                },
            },
            {
                "type": "user",
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call-1",
                            "content": "native preview",
                        }
                    ]
                },
            },
            {"type": "assistant", "message": {"content": [{"type": "text", "text": response}]}},
            {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "result": response,
                "usage": usage,
            },
        ]
    else:
        records = [
            {
                "type": "tool_execution_start",
                "toolCallId": "call-1",
                "toolName": "bash",
                "args": {"command": "python candidate.py"},
            },
            {
                "type": "tool_execution_end",
                "toolCallId": "call-1",
                "toolName": "bash",
                "result": {"content": [{"type": "text", "text": "native preview"}]},
                "isError": False,
            },
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": response}],
                    "model": "configured-model",
                    "provider": "openai-codex",
                    "usage": usage,
                },
            },
            {"type": "agent_settled"},
        ]
    return "\n".join(json.dumps(record) for record in records)


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("agent", _AGENTS)
@pytest.mark.parametrize("invalid_first", [False, True])
def test_registered_session_runs_two_math_candidates_with_canonical_evidence(
    method: str,
    agent: str,
    invalid_first: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("skydiscover")
    from alphaapollo.domains.math import circle_packing
    from alphaapollo.domains.math.circle_packing.projection import project_program
    from alphaapollo.reasoning.agents.external.cli import CliRun
    from alphaapollo.workflows.run import run_workflow

    config = _external_math_config(method=method, agent=agent)
    assert config.memory is not None
    config = replace(
        config,
        memory=replace(config.memory, options={**config.memory.options, "candidate_budget": 2}),
        output=replace(config.output, directory=tmp_path / "output"),
    )
    programs: list[str] = []
    prompts: list[str] = []
    workspaces: list[Path] = []
    replies: list[str] = []

    class FixtureRunner:
        def run(self, program: str, context: object) -> circle_packing.CandidateRun:
            programs.append(program)
            # The canonical evaluator validates geometry; only candidate process execution
            # is replaced. No generated Python executes on the test host.
            radius = (
                0.095
                if "# candidate-2" in program
                else 0.09
                if "# candidate-1" in program
                else 0.08
            )
            radii = [radius] * 25 + [0.0]
            return circle_packing.CandidateRun(
                payload={
                    "centers": [[0.1 + 0.2 * x, 0.1 + 0.2 * y] for x in range(5) for y in range(5)]
                    + [[0.0, 0.0]],
                    "radii": radii,
                    "reported_sum": sum(radii),
                }
            )

    original_environment = circle_packing.CirclePackingEnvironment
    monkeypatch.setattr(
        circle_packing,
        "CirclePackingEnvironment",
        lambda **options: original_environment(runner=FixtureRunner(), **options),
    )

    def spawn(argv: list[str], *, prompt: str, workspace: Path, **kwargs: object) -> CliRun:
        prompts.append(prompt)
        workspaces.append(workspace)
        index = len(prompts)
        assert "configured-model" in argv
        assert "--system-prompt" not in argv
        assert "--no-tools" not in argv
        assert "--no-builtin-tools" not in argv
        assert "# EVOLVE-BLOCK-START" in prompt
        assert "<<<<<<< SEARCH" in prompt
        response = (
            "<<<<<<< SEARCH\n# EVOLVE-BLOCK-START\n=======\n"
            f"# EVOLVE-BLOCK-START\n# candidate-{index}\n>>>>>>> REPLACE"
        )
        if invalid_first and index == 1:
            response = "invalid candidate without a diff"
        replies.append(response)
        return CliRun(_native_stream(agent, response), "", 0, timed_out=False)

    monkeypatch.setattr("alphaapollo.reasoning.agents.external.cli.host_cli_runner", spawn)
    (result,) = run_workflow(config)

    assert len(prompts) == 2
    assert len(programs) == (2 if invalid_first else 3)  # seed plus valid diffs only
    assert len(set(workspaces)) == 2
    assert all(not workspace.exists() for workspace in workspaces)
    assert result.status == "completed"
    assert result.output is not None
    assert project_program(result.output.final_text) == (programs[-1], True)
    assert "# candidate-2" in result.output.final_text
    candidates = [step.output for step in result.steps if step.step_id != "initial_program"]
    assert len(candidates) == 2
    for candidate, reply in zip(candidates, replies, strict=True):
        assert candidate.final_text == reply
        native, evaluated = candidate.turns
        assert native.environment_transition.reward == 0
        assert native.environment_transition.metadata["external"]["synthesized"] is True
        assert evaluated.environment_transition.done
        assert evaluated.generation_response.content == reply
        assert candidate.metadata["external"]["agent"] == agent
        assert candidate.metadata["trainable"] is False
        assert any(
            event["kind"] == "tool_call" for event in candidate.metadata["external"]["events"]
        )

    records = [
        json.loads(line)
        for line in (config.output.directory / "workflow-memory.jsonl").read_text().splitlines()
    ]
    observed = [record for record in records if record["kind"] == "math_candidate_observed"]
    assert len(observed) == 2
    assert [record["valid"] for record in observed] == [not invalid_first, True]
    assert observed[0]["parent_candidate_id"] is not None
    assert all(record["parent_id"] for record in observed)
    assert observed[1]["reward"] == result.output.turns[-1].environment_transition.reward
    assert observed[1]["reward"] > observed[0]["reward"]
    assert observed[0]["error"] is not None if invalid_first else observed[0]["error"] is None
    (selected,) = [record for record in records if record["kind"] == "math_candidate_selected"]
    assert selected["evaluated_candidates"] == 2
    assert selected["termination_reason"] == "candidate_budget"
    assert (config.output.directory / "trajectories.jsonl").is_file()
