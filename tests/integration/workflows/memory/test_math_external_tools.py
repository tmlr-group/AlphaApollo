"""Opt-in workspace tools within the existing MathMemory candidate loop.

These are deterministic integration fixtures, not live model capability evidence.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.reasoning.agents.external.bridge.environment_socket import (
    EnvironmentSocketToolBridge,
)
from alphaapollo.tool_execution import ExecutionContext
from alphaapollo.tool_execution.sandbox.manager import SandboxManager
from alphaapollo.tool_execution.tools import ToolCallRecord
from alphaapollo.workflows.config import ConfigError, ResourceConfig, RunConfig, load_run_config
from alphaapollo.workflows.setup.composition import validate_composition_config
from alphaapollo.workflows.setup.runtime import _external_session_options

ROOT = Path(__file__).parents[4]
MODE = "final_response_with_tools"
METHODS = ("topk", "best_of_n", "beam_search", "openevolve_native", "adaevolve")
TOOL_AGENTS = ("codex", "claude_code", "pi")


def _config(*, method: str = "topk", agent: str = "codex") -> RunConfig:
    base = load_run_config(ROOT / f"examples/math/circle_packing/configs/{method}.yaml")
    return replace(
        base,
        workflow=replace(
            base.workflow,
            roles=tuple(replace(role, tools=("bash",)) for role in base.workflow.roles),
        ),
        runtimes={
            "solver": ResourceConfig(
                type="external",
                options={"agent": agent, "model": "fixture-model", "environment_mode": MODE},
            )
        },
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("agent", TOOL_AGENTS)
def test_math_tools_composition_keeps_native_session_and_uses_workspace_endpoint(
    method: str, agent: str
) -> None:
    config = _config(method=method, agent=agent)
    session = _external_session_options(
        config.runtimes["solver"], ("bash",), where="solver", environment_backed=True
    )
    assert session["model"] == "fixture-model"
    if agent == "codex":
        assert "tools" not in session and "tool_mode" not in session
    elif agent == "claude_code":
        assert session["tools"] == ()
        assert session["safe_mode"] is False
        assert session["permission_mode"] == "dontAsk"
        assert session["mcp_auto_approve_tools"] == {"alphaapollo": ["bash"]}
    else:
        assert session["tool_mode"] == "no_builtin"
    args = session["mcp_servers"]["alphaapollo"]["args"]
    assert args[-2:] == ["--tool-socket", ".alphaapollo-tools.json"]
    assert "--environment-socket" not in args


@pytest.mark.parametrize("agent", ["fake", "codex_via_pi"])
def test_math_tools_requires_a_supported_harness(agent: str) -> None:
    with pytest.raises(ConfigError, match="final_response_with_tools currently supports"):
        validate_composition_config(_config(agent=agent))


@pytest.mark.parametrize(
    ("agent", "session"),
    [
        ("claude_code", {"safe_mode": True}),
        ("claude_code", {"tools": ["Bash"]}),
        ("pi", {"tool_mode": "default"}),
        ("pi", {"tool_mode": "none"}),
        ("pi", {"tool_mode": "allowlist", "tools": ["bash"]}),
    ],
)
def test_math_tools_reject_settings_that_disable_or_shadow_apollo(
    agent: str, session: dict[str, Any]
) -> None:
    resource = _config(agent=agent).runtimes["solver"]
    resource = replace(resource, options={**resource.options, "session": session})
    with pytest.raises(ConfigError, match="safe_mode|native|tool_mode"):
        _external_session_options(resource, ("bash",), where="solver", environment_backed=True)


@pytest.mark.parametrize("agent", TOOL_AGENTS)
def test_math_tools_recipe_reuses_topk_topology(
    agent: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from alphaapollo.workflows.config import compose_config_mapping, parse_run_config
    from alphaapollo.workflows.run import _apply_override

    monkeypatch.setenv("ALPHAAPOLLO_MODEL", "fixture-model")
    pytest.importorskip("skydiscover")
    source = ROOT / "examples/math/circle_packing/configs/external_tools.yaml"
    raw = compose_config_mapping(source)
    if agent != "codex":
        _apply_override(raw, f"runtimes.solver.options.agent={agent}")
        _apply_override(raw, 'runtimes.solver.options.session={"timeout_s":180}')
    config = parse_run_config(raw, base_dir=source.parent)
    base = _config()
    validate_composition_config(config)
    assert config.workflow.steps == base.workflow.steps
    assert config.workflow.transitions == base.workflow.transitions
    assert config.workflow.roles[0].tools == ("bash",)
    assert config.memory.options["candidate_budget"] == 2


@pytest.mark.parametrize("missing", ["environment_factory", "tool_bridge_factory"])
def test_math_tools_runtime_requires_both_owners(missing: str) -> None:
    from alphaapollo.reasoning.agents.external_agent_runtime import ExternalAgentRuntime

    factories = {
        "environment_factory": lambda task: object(),
        "tool_bridge_factory": lambda path: object(),
    }
    factories.pop(missing)
    with pytest.raises(ValueError, match="requires|workspace tools"):
        ExternalAgentRuntime(
            lambda: None, agent="codex", model="fixture", environment_mode=MODE, **factories
        )


@pytest.mark.parametrize("tools", [(), ("unknown_tool",), ("python",)])
def test_math_tools_reject_missing_or_non_public_grants(tools: tuple[str, ...]) -> None:
    resource = _config().runtimes["solver"]
    with pytest.raises(ConfigError, match="requires.*public Apollo"):
        _external_session_options(resource, tools, where="solver", environment_backed=True)


@pytest.mark.parametrize(
    "session",
    [
        {"model": "wrong"},
        {"extra_args": ["--model", "wrong"]},
        {"config_overrides": ['model="wrong"']},
        {"mcp_servers": {"alphaapollo": {"command": "wrong"}}},
    ],
)
def test_math_tools_reject_conflicting_session_controls(session: dict[str, Any]) -> None:
    config = _config()
    resource = config.runtimes["solver"]
    resource = replace(resource, options={**resource.options, "session": session})
    with pytest.raises(ConfigError):
        _external_session_options(resource, ("bash",), where="solver", environment_backed=True)


@pytest.mark.parametrize("environment", ["none", "default", "text_only"])
def test_math_tools_reject_non_math_environment_before_build(environment: str) -> None:
    config = replace(_config(), memory=None, environment=ResourceConfig(type=environment))
    with pytest.raises(ConfigError, match="requires MathMemory"):
        validate_composition_config(config)


@pytest.mark.parametrize("search_backend", ["fixture", "skydiscover"])
@pytest.mark.parametrize("outcome", ["improve", "invalid", "nonimproving"])
@pytest.mark.parametrize("method", ["topk", "adaevolve"])
@pytest.mark.parametrize("timeout_s", [None, 30, 2.5])
@pytest.mark.parametrize("agent", TOOL_AGENTS)
def test_math_tools_feed_authoritative_results_into_existing_search(
    outcome: str,
    search_backend: str,
    method: str,
    timeout_s: float | None,
    agent: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if search_backend == "skydiscover":
        pytest.importorskip("skydiscover")
    else:
        _install_search_fixture(monkeypatch)
    from alphaapollo.domains.math import circle_packing
    from alphaapollo.reasoning.agents.external.cli import CliRun
    from alphaapollo.workflows.memory import math as math_memory
    from alphaapollo.workflows.run import run_workflow

    prompt_timeouts = []
    load_builder = math_memory._load_skydiscover_prompt_builder

    def record_builder(*args, **kwargs):
        prompt_timeouts.append(kwargs.get("evaluator_timeout_s"))
        return load_builder(*args, **kwargs)

    monkeypatch.setattr(math_memory, "_load_skydiscover_prompt_builder", record_builder)

    config = _config(method=method, agent=agent)
    assert config.memory is not None
    environment_options = dict(config.environment.options)
    environment_options.pop("timeout_s", None)
    if timeout_s is not None:
        environment_options["timeout_s"] = timeout_s
    expected_timeout = 600.0 if timeout_s is None else timeout_s
    config = replace(
        config,
        memory=replace(config.memory, options={**config.memory.options, "candidate_budget": 2}),
        environment=replace(config.environment, options=environment_options),
        output=replace(config.output, directory=tmp_path / "output"),
    )
    prompts: list[str] = []
    programs: list[str] = []
    backends: list[Any] = []
    radius = 0.095 if outcome == "improve" else 0.085

    class Backend:
        released = False

        def exec(self, command: str) -> ToolCallRecord:
            assert not self.released
            assert command == "python -c 'print(0.095)'"
            return ToolCallRecord(tool_id="bash", stdout=str(radius), exit_code=0)

        def release(self) -> None:
            self.released = True

        def copy_out(self, container_path: str, host_dest: str) -> None:
            return None

    def acquire(*args: Any, **kwargs: Any) -> Backend:
        backend = Backend()
        backends.append(backend)
        return backend

    class Runner:
        def run(self, program: str, context: object) -> circle_packing.CandidateRun:
            assert context.timeout_s == expected_timeout
            programs.append(program)
            r = radius if "# tool-radius=" in program else 0.09 if "# first" in program else 0.08
            radii = [r] * 25 + [0.0]
            return circle_packing.CandidateRun(
                payload={
                    "centers": [[0.1 + 0.2 * x, 0.1 + 0.2 * y] for x in range(5) for y in range(5)]
                    + [[0.0, 0.0]],
                    "radii": radii,
                    # This is not trusted as the objective: geometry recomputes it.
                    "reported_sum": sum(radii),
                }
            )

    environment_class = circle_packing.CirclePackingEnvironment
    monkeypatch.setattr(
        circle_packing,
        "CirclePackingEnvironment",
        lambda **options: environment_class(runner=Runner(), **options),
    )
    monkeypatch.setattr(SandboxManager, "acquire", acquire)

    def spawn(argv: list[str], *, prompt: str, workspace: Path, **kwargs: Any) -> CliRun:
        prompts.append(prompt)
        round_number = len(prompts)
        assert "fixture-model" in argv
        assert not (workspace / ".alphaapollo-environment.json").exists()
        bridge = EnvironmentSocketToolBridge(workspace / ".alphaapollo-tools.json")
        payload = bridge.dispatch(
            {
                "id": "call-1",
                "function": {"name": "bash", "arguments": {"command": "python -c 'print(0.095)'"}},
            },
            ExecutionContext(session_id="mcp-client"),
        ).observation_payload()
        assert payload["ok"], payload
        # The final mutation consumes the actual returned tool value.
        marker = "# first" if round_number == 1 else f"# tool-radius={payload['stdout']}"
        response = (
            "<<<<<<< SEARCH\n# EVOLVE-BLOCK-START\n=======\n"
            f"# EVOLVE-BLOCK-START\n{marker}\n>>>>>>> REPLACE"
        )
        if round_number == 2 and outcome == "invalid":
            response = "invalid response without a mutation"
        stream = [
            {"type": "thread.started", "thread_id": f"fixture-{round_number}"},
            {
                "type": "item.completed",
                "item": {
                    "id": "call-1",
                    "type": "mcp_tool_call",
                    "server": "alphaapollo",
                    "tool": "bash",
                    "arguments": {"command": "python -c 'print(0.095)'"},
                    "result": {"content": [{"type": "text", "text": json.dumps(payload)}]},
                    "status": "completed",
                },
            },
            {
                "type": "item.completed",
                "item": {"id": "answer", "type": "agent_message", "text": response},
            },
            {"type": "turn.completed", "usage": {"input_tokens": 0, "output_tokens": 0}},
        ]
        if agent == "claude_code":
            assert "--strict-mcp-config" in argv and "--safe-mode" not in argv
            assert argv[-2:] == ["--tools", ""]
            assert argv[argv.index("--allowedTools") + 1] == "mcp__alphaapollo__bash"
            stream = [
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "call-1",
                                "name": "mcp__alphaapollo__bash",
                                "input": {"command": "python -c 'print(0.095)'"},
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
                                "content": json.dumps(payload),
                                "is_error": False,
                            }
                        ]
                    },
                },
                {"type": "result", "subtype": "success", "result": response},
            ]
        elif agent == "pi":
            assert "--no-builtin-tools" in argv and "-e" in argv
            assert "--no-tools" not in argv
            stream = [
                {
                    "type": "tool_execution_start",
                    "toolCallId": "call-1",
                    "toolName": "bash",
                    "args": {"command": "python -c 'print(0.095)'"},
                },
                {
                    "type": "tool_execution_end",
                    "toolCallId": "call-1",
                    "toolName": "bash",
                    "result": {"content": [{"type": "text", "text": json.dumps(payload)}]},
                    "isError": False,
                },
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": response}],
                    },
                },
                {"type": "agent_settled"},
            ]
        return CliRun("\n".join(json.dumps(row) for row in stream), "", 0, timed_out=False)

    monkeypatch.setattr("alphaapollo.reasoning.agents.external.cli.host_cli_runner", spawn)
    (result,) = run_workflow(config)
    assert len(prompts) == 2
    assert prompt_timeouts == [expected_timeout]
    for prompt in prompts:
        assert f"{expected_timeout:g}-second timeout" in prompt
        if search_backend == "skydiscover":
            advertised_timeouts = re.findall(
                r"- Time limit: Programs should complete execution within ([\d.]+) seconds", prompt
            )
            assert [float(value) for value in advertised_timeouts] == [expected_timeout]
        assert "twenty measured mutation candidates" not in prompt
    assert "2.25" in prompts[1], "the first authoritative score must enter the next prompt"
    assert "# first" in prompts[1]
    assert len(backends) == 2 and all(backend.released for backend in backends)
    assert len(programs) == (2 if outcome == "invalid" else 3)
    candidates = [step.output for step in result.steps if step.step_id != "initial_program"]
    assert len(candidates) == 2
    for candidate in candidates:
        assert candidate.metadata["environment"]["mode"] == MODE
        assert candidate.metadata["environment"]["transitions"] == 1
        tool_turn, evaluated = candidate.turns
        expected_tool_name = {
            "codex": "alphaapollo.bash",
            "claude_code": "mcp__alphaapollo__bash",
            "pi": "bash",
        }[agent]
        assert tool_turn.generation_response.tool_calls[0].name == expected_tool_name
        assert tool_turn.environment_transition.reward == 0
        assert tool_turn.environment_transition.metadata["external"]["synthesized"]
        assert (
            evaluated.environment_transition.metadata["external_environment"]["synthesized"]
            is False
        )
    assert result.output is not None
    assert ("# tool-radius=" in result.output.final_text) is (outcome == "improve")
    final = result.output.turns[-1].environment_transition
    expected_sum = 2.375 if outcome == "improve" else 2.25
    assert final.metadata["sum_radii"] == pytest.approx(expected_sum)
    assert final.reward == pytest.approx(expected_sum / circle_packing.TARGET_SUM_RADII)
    journal = [
        json.loads(line)
        for line in (config.output.directory / "workflow-memory.jsonl").read_text().splitlines()
    ]
    observed = [row for row in journal if row["kind"] == "math_candidate_observed"]
    assert len(observed) == 2
    assert observed[1]["valid"] is (outcome != "invalid")
    assert all(row["parent_candidate_id"] for row in observed)
    assert sum(row["kind"] == "math_candidate_selected" for row in journal) == 1
    assert (config.output.directory / "trajectories.jsonl").is_file()
    assert len(list(config.output.directory.glob("workflow-step-*.json"))) == 2


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_RUN_REAL_PODMAN") != "1",
    reason="opt-in real MCP and candidate containers; never calls a model",
)
@pytest.mark.parametrize("agent", TOOL_AGENTS)
def test_real_math_tools_workflow_runs_canonical_geometry_and_retains_candidate(
    agent: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from alphaapollo.domains.math.circle_packing import TARGET_SUM_RADII
    from alphaapollo.workflows.run import run_workflow

    monkeypatch.setenv("ALPHAAPOLLO_MODEL", "fixture-model")
    if agent == "pi":
        node = shutil.which("node")
        if node is None:
            pytest.skip("Node with --experimental-transform-types is required for the Pi extension")
        monkeypatch.setenv("ALPHAAPOLLO_TEST_NODE", node)
        monkeypatch.setenv(
            "ALPHAAPOLLO_TEST_PI_CLIENT",
            str(ROOT / "tests/unit/reasoning/runtime/fixtures/pi_math_mcp_client.mjs"),
        )
    config = load_run_config(ROOT / "examples/math/circle_packing/configs/external_tools.yaml")
    cli = tmp_path / "math-no-model-cli"
    fixture = ROOT / "tests/unit/reasoning/runtime/fixtures/math_mcp_client.py"
    cli.write_text(f"#!{sys.executable}\n" + fixture.read_text())
    cli.chmod(0o700)
    seed = tmp_path / "seed.py"
    seed.write_text(
        "import numpy as np\n# EVOLVE-BLOCK-START\n_RADIUS = 0.08\n"
        "# EVOLVE-BLOCK-END\ndef run_packing():\n"
        "    grid = [[0.1 + 0.2*x, 0.1 + 0.2*y] for x in range(5) for y in range(5)]\n"
        "    centers = np.array(grid + [[0.0, 0.0]])\n"
        "    radii = np.array([_RADIUS] * 25 + [0.0])\n"
        "    return centers, radii, float(sum(radii))\n"
    )
    resource = config.runtimes["solver"]
    config = replace(
        config,
        runtimes={
            "solver": replace(
                resource,
                options={
                    **resource.options,
                    "agent": agent,
                    "workspace_root": str(tmp_path / "workspaces"),
                    "keep_workspaces": True,
                    "session": {"timeout_s": 180, "cli": str(cli)},
                },
            )
        },
        memory=replace(
            config.memory, options={**config.memory.options, "initial_program_path": str(seed)}
        ),
        output=replace(config.output, directory=tmp_path / "output"),
    )
    acquired = []
    acquire = SandboxManager.acquire

    def observe(manager: SandboxManager, *args: Any, **kwargs: Any) -> Any:
        backend = acquire(manager, *args, **kwargs)
        acquired.append(backend)
        return backend

    monkeypatch.setattr(SandboxManager, "acquire", observe)
    try:
        (result,) = run_workflow(config)
        assert result.status == "completed"
        assert result.output.turns[-1].environment_transition.reward == pytest.approx(
            2.375 / TARGET_SUM_RADII
        )
        assert result.output.turns[-1].environment_transition.metadata[
            "sum_radii"
        ] == pytest.approx(2.375)
        assert "_RADIUS = 0.095" in result.output.final_text
        assert int(cli.with_suffix(".count").read_text()) == 2
        candidates = [step.output for step in result.steps if step.step_id != "initial_program"]
        assert [
            candidate.turns[-1].environment_transition.reward for candidate in candidates
        ] == pytest.approx([2.25 / TARGET_SUM_RADII, 2.375 / TARGET_SUM_RADII])
        for candidate in candidates:
            assert candidate.metadata["environment"]["transitions"] == 1
            assert (
                candidate.turns[0].generation_response.tool_calls[0].name
                == {
                    "codex": "alphaapollo.bash",
                    "claude_code": "mcp__alphaapollo__bash",
                    "pi": "bash",
                }[agent]
            )
            assert candidate.turns[0].environment_transition.reward == 0
        probes = [
            json.loads(p.read_text())
            for p in (tmp_path / "workspaces").rglob("math-tools-probe.json")
        ]
        assert len(probes) == 2 and all(probe["model_calls"] == 0 for probe in probes)
        assert next(probe for probe in probes if probe["round"] == 2)["prior_score_in_prompt"]
        assert not list((tmp_path / "workspaces").rglob(".alphaapollo-tools.json"))
        assert len(acquired) == 5  # Seed evaluation, two tool owners, two candidate evaluations.
        for backend in acquired:
            check = subprocess.run(
                ["podman", "container", "exists", f"apollo_pod_{backend.instance_id}"], timeout=10
            )
            assert check.returncode == 1
    finally:
        for backend in acquired:
            backend.release()


@pytest.mark.parametrize(
    ("agent", "reuse"), [("codex", False), ("claude_code", False), ("pi", False), ("codex", True)]
)
@pytest.mark.parametrize("feedback", ["raw", "guided"])
def test_math_tool_feedback_reaches_runtime_owned_mcp(
    agent: str, reuse: bool, feedback: str
) -> None:
    resource = ResourceConfig(
        type="external",
        options={
            "agent": agent,
            "model": "fixture-model",
            "environment_mode": MODE,
            "tool_result_feedback": feedback,
            "reuse_workspace": reuse,
            "reuse_session": reuse,
        },
    )
    session = _external_session_options(
        resource, ("python_execute",), where="solver", environment_backed=True
    )
    args = session["mcp_servers"]["alphaapollo"]["args"]
    assert args[args.index("--tool-socket") + 1] == ".alphaapollo-tools.json"
    assert args[args.index("--tool-result-feedback") + 1] == feedback
    if reuse:
        assert session["continuation"] is True


@pytest.mark.parametrize("mode", ["final_response", MODE])
def test_math_codex_continuation_reaches_session_options(mode: str) -> None:
    resource = _config().runtimes["solver"]
    resource = replace(
        resource,
        options={
            **resource.options,
            "environment_mode": mode,
            "reuse_workspace": True,
            "reuse_session": True,
        },
    )
    session = _external_session_options(
        resource, ("bash",) if mode == MODE else (), where="solver", environment_backed=True
    )
    assert session["continuation"] is True


def test_evaluated_program_survives_workflow_serialization() -> None:
    from alphaapollo.reasoning.agents.evidence import environment_transition_record
    from alphaapollo.tool_execution.environments.base import EnvironmentTransition

    program = "<program>def run_packing(): pass</program>"
    transition = EnvironmentTransition(
        observation="accepted",
        reward=1.0,
        done=True,
        executed_action=program,
        termination_reason="success",
    )
    assert environment_transition_record(transition)["executed_action"] == program


def _install_search_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace only optional search/diff dependencies, not Apollo's loop or scoring.

    This exercises orchestration locally; it does not certify SkyDiscover parity.
    The same test separately runs against the pinned dependency when installed.
    """
    import alphaapollo.workflows.memory.math as memory
    from tests.integration.workflows.memory.test_math import (
        FakeAdaDatabase,
        FakeDatabase,
        FakeProgram,
        FakePromptBuilder,
    )

    class PromptBuilder(FakePromptBuilder):
        def build_prompt(self, current_program, context):
            result = super().build_prompt(current_program, context)
            program = next(iter(current_program.values()))
            result["user"] += f"\nAuthoritative parent metrics: {program.metrics}"
            return result

    def database(name, *_args):
        cls = FakeAdaDatabase if name == "adaevolve" else FakeDatabase
        return cls(name), FakeProgram

    def extract(text):
        return re.findall(r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE", text, re.S)

    def apply(parent, text):
        for search, replacement in extract(text):
            parent = parent.replace(search, replacement, 1)
        return parent

    monkeypatch.setattr(memory, "_validated_skydiscover_database_config", lambda *_args: None)
    monkeypatch.setattr(memory, "_load_skydiscover_database", database)
    monkeypatch.setattr(
        memory, "_load_skydiscover_prompt_builder", lambda *_args, **_kwargs: PromptBuilder()
    )
    monkeypatch.setattr(
        "alphaapollo.workflows.setup.math.resources._load_math_diff_tools",
        lambda: (apply, extract, lambda diffs: repr(diffs)),
    )
