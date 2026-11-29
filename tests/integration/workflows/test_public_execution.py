"""Public execution uses the real workflow while excluding evaluation inputs."""

import json
import subprocess
import sys
from dataclasses import replace

import pytest

import alphaapollo.workflows.setup.runtime as runtime
from alphaapollo.execution import EXECUTION_API_VERSION, RunControl, execute_problem
from alphaapollo.tool_execution.control import StopRequested
from alphaapollo.workflows.config import ConfigError, ScoringConfig, parse_run_config

from .test_main import _run_mapping, _solver_then_verifier


def test_execute_problem_refuses_unknown_environment_before_output(tmp_path):
    raw = _run_mapping(tmp_path)
    raw["environment"] = {"type": "unsupported_environment"}
    config = parse_run_config(raw)
    output = tmp_path / "run"

    with pytest.raises(ConfigError, match="environment.type must be"):
        execute_problem(config, task_id="public", problem="question", output_dir=output)

    assert not output.exists()


def test_real_workflow_ignores_dataset_and_preserves_canonical_trajectory(tmp_path, monkeypatch):
    raw = _run_mapping(tmp_path)
    config = parse_run_config(raw, base_dir=tmp_path)
    closed = []
    original = runtime._FakeBackend.close

    def close(backend):
        closed.append(backend)
        original(backend)

    monkeypatch.setattr(runtime._FakeBackend, "close", close)
    assert not config.dataset.path.exists()
    result = execute_problem(
        config, task_id="public-1", problem="What is 1+1?", output_dir=tmp_path / "run"
    )
    assert EXECUTION_API_VERSION == 1
    assert result.task_id == "public-1"
    assert result.status == "completed"
    assert result.final_answer == "fake response: What is 1+1?"
    assert result.termination_reason == result.workflow_result.output.termination_reason
    assert result.model_calls == 1 and result.tool_calls == 0
    assert result.prompt_tokens > 0 and result.completion_tokens > 0
    assert result.wall_seconds >= 0
    assert result.trajectory_path == tmp_path / "run" / "trajectories.jsonl"
    trajectory = json.loads(result.trajectory_path.read_text())
    assert trajectory["task_id"] == result.workflow_result.trajectory_refs[0]
    assert trajectory["turns"][0]["generation_request"]["messages"][-1]["content"] == "What is 1+1?"
    assert config.output.directory == tmp_path / "output"
    assert len(closed) == 1


def test_terminal_verifier_returns_candidate_and_counts_both_trajectories(tmp_path):
    raw = _run_mapping(tmp_path)
    role = _solver_then_verifier(raw)
    role.update(
        target="judge",
        system_prompt="Judge this candidate.",
        input_template="{problem}\n{candidate}",
        output_format="json",
    )
    raw["runtimes"]["judge_runtime"] = raw["runtimes"]["solver"]
    raw["verifiers"] = {"judge": {"type": "agent", "options": {"runtime": "judge_runtime"}}}
    result = execute_problem(
        parse_run_config(raw), task_id="p", problem="2+2", output_dir=tmp_path / "run"
    )
    assert result.final_answer == "fake response: 2+2"
    assert result.final_answer != result.workflow_result.output.agent_result.final_text
    agents = [
        step.output if step.role == "solver" else step.output.agent_result
        for step in result.workflow_result.steps
    ]
    assert result.model_calls == 2
    assert result.prompt_tokens == sum(
        turn.generation_response.usage["prompt_tokens"] for agent in agents for turn in agent.turns
    )
    assert result.completion_tokens == sum(
        turn.generation_response.usage["completion_tokens"]
        for agent in agents
        for turn in agent.turns
    )
    assert len(result.trajectory_path.read_text().splitlines()) == 2


def test_empty_event_collector_receives_events(tmp_path):
    class EventCollector(list):
        def __call__(self, event):
            self.append(event)

    config = parse_run_config(_run_mapping(tmp_path))
    events = EventCollector()
    result = execute_problem(
        config,
        task_id="public",
        problem="1+1",
        output_dir=tmp_path / "completed",
        event_observer=events,
    )
    assert result.status == "completed"
    assert [event["kind"] for event in events] == ["generation_completed", "turn_completed"]


def test_falsey_control_can_stop_dispatch(tmp_path):
    class FalseyRunControl(RunControl):
        def __bool__(self):
            return False

    config = parse_run_config(_run_mapping(tmp_path))
    control = FalseyRunControl()

    def stop_after_generation(event):
        if event["kind"] == "generation_completed":
            control.cancel()

    with pytest.raises(StopRequested):
        execute_problem(
            config,
            task_id="stopped",
            problem="1+1",
            output_dir=tmp_path / "stopped",
            event_observer=stop_after_generation,
            control=control,
        )


@pytest.mark.parametrize("binding", ["scoring", "task_payload", "samples", "limit"])
def test_private_or_repeated_bindings_fail_before_dispatch(tmp_path, monkeypatch, binding):
    config = parse_run_config(_run_mapping(tmp_path))
    if binding == "scoring":
        config = replace(config, scoring=ScoringConfig(dataset_root=tmp_path, source_id="aime"))
    elif binding == "task_payload":
        config = replace(
            config, dataset=replace(config.dataset, task_payload_path=tmp_path / "private.jsonl")
        )
    else:
        config = replace(config, execution=replace(config.execution, **{binding: 2}))
    monkeypatch.setattr(
        runtime, "_build_backend", lambda *a, **k: pytest.fail("dispatched invalid input")
    )
    with pytest.raises(ConfigError):
        execute_problem(config, task_id="p", problem="public", output_dir=tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_output_replay_and_cancellation_fail_before_resource_creation(tmp_path, monkeypatch):
    config = parse_run_config(_run_mapping(tmp_path))
    output = tmp_path / "run"
    output.mkdir()
    (output / "original.txt").write_text("historical evidence")
    monkeypatch.setattr(runtime, "_build_backend", lambda *a, **k: pytest.fail("resource acquired"))
    with pytest.raises(ValueError, match="empty directory"):
        execute_problem(config, task_id="p", problem="public", output_dir=output)
    assert (output / "original.txt").read_text() == "historical evidence"
    control = RunControl()
    control.cancel()
    with pytest.raises(StopRequested):
        execute_problem(
            config,
            task_id="p",
            problem="public",
            output_dir=tmp_path / "cancelled",
            control=control,
        )


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_generation_failure_preserves_type_and_closes_owned_backend(
    tmp_path, monkeypatch, error_type
):
    config = parse_run_config(_run_mapping(tmp_path))
    closed = []

    def fail(*args):
        raise error_type("diagnostic failure")

    monkeypatch.setattr(runtime._FakeBackend, "generate_batch", fail)
    monkeypatch.setattr(runtime._FakeBackend, "close", lambda backend: closed.append(backend))
    with pytest.raises(error_type, match="diagnostic failure"):
        execute_problem(config, task_id="p", problem="public", output_dir=tmp_path / "run")
    assert len(closed) == 1


def test_pure_execution_does_not_import_dataset_or_formal_evaluator(tmp_path):
    raw = _run_mapping(tmp_path)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(raw))
    code = """
import importlib.abc
import sys
from pathlib import Path
blocked = (
    "alphadiana.data_preprocess", "alphadiana.scorer.formal.registry",
    "alphadiana.scorer.bio",
    "alphadiana.scorer.integer",
    "alphadiana", "alphahebe",
)
class Forbid(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == prefix or fullname.startswith(prefix + ".") for prefix in blocked):
            raise AssertionError("evaluation import: " + fullname)
sys.meta_path.insert(0, Forbid())
from alphaapollo.execution import load_run_config, execute_problem
result = execute_problem(
    load_run_config(sys.argv[1]), task_id="public-only", problem="public text",
    output_dir=Path(sys.argv[2]),
)
assert result.final_answer == "fake response: public text"
assert not any(
    any(name == prefix or name.startswith(prefix + ".") for prefix in blocked)
    for name in sys.modules
)
"""
    run = subprocess.run(
        [sys.executable, "-c", code, str(config_path), str(tmp_path / "run")],
        text=True,
        capture_output=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr


def test_caller_owned_tool_executor_serves_a_provided_recipe(tmp_path, monkeypatch):
    from alphacore.generation.base import GenerationResponse, ToolCall

    from alphaapollo.execution import tool_environment_binding
    from alphaapollo.tool_execution.tools.base import ToolResponse

    from .test_environment_binding import IDENTITY, SPEC
    from .test_environment_binding import config as provided_config

    class Executor:
        def __init__(self):
            self.requests = []

        def execute(self, request, context):
            self.requests.append(request)
            return ToolResponse(
                call_id=request.call_id,
                tool_id=request.tool_id,
                stdout=f"caller observed {request.arguments['value']}" + "." * 4000 + "END",
            )

    class Backend:
        def __init__(self):
            self.requests = []

        def generate_batch(self, requests):
            out = []
            for request in requests:
                self.requests.append(request)
                first = len(self.requests) == 1
                if not first:
                    assert any(
                        m["role"] == "tool"
                        and "caller observed 7" in m["content"]
                        and "END" in m["content"]
                        for m in request.messages
                    )
                out.append(
                    GenerationResponse(
                        request_id=request.request_id,
                        group_id=request.group_id,
                        sample_id=request.sample_id,
                        content="" if first else "done: 7",
                        tool_calls=(ToolCall("echo-1", SPEC.tool_id, '{"value":7}'),)
                        if first
                        else (),
                        finish_reason="tool_calls" if first else "stop",
                    )
                )
            return out

        def close(self):
            pass

    monkeypatch.setattr(runtime, "_build_backend", lambda *a, **kw: Backend())
    executor = Executor()
    cfg = provided_config(tmp_path, tools=(SPEC.tool_id,), max_turns=3)
    binding = tool_environment_binding(
        executor, tool_specs=(SPEC,), identity=IDENTITY, max_observation_stream_bytes=8192
    )
    result = execute_problem(
        cfg,
        task_id="public-tools",
        problem="Use the tool.",
        output_dir=tmp_path / "run",
        environment_binding=binding,
    )
    assert result.status == "completed"
    assert result.final_answer == "done: 7"
    assert result.tool_calls == 1
    assert [(r.call_id, r.tool_id, r.arguments) for r in executor.requests] == [
        ("echo-1", SPEC.tool_id, {"value": 7})
    ]

    with pytest.raises(TypeError, match="ToolExecutor"):
        tool_environment_binding(object(), tool_specs=(SPEC,), identity=IDENTITY)
    for bad in ({"max_tool_calls": 0}, {"max_observation_stream_bytes": 0}):
        with pytest.raises(ValueError):
            tool_environment_binding(executor, tool_specs=(SPEC,), identity=IDENTITY, **bad)


def test_documented_diana_solver_recipe_parses_as_a_provided_tool_recipe(monkeypatch):
    from pathlib import Path

    from alphaapollo.execution import load_run_config

    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    recipe = Path(__file__).resolve().parents[3] / "examples/bio/configs/diana_solver.yaml"
    config = load_run_config(recipe)
    assert config.environment.type == "provided"
    assert dict(config.environment.options["identity"]) == {
        "provider": "alphadiana.mcp_tool_session",
        "version": 1,
    }
    solver = config.runtimes["solver"]
    assert solver.type == "alphaapollo"
    assert solver.options["backend"]["options"]["base_url"] == "http://127.0.0.1:9/v1"
    assert solver.options["backend"]["options"]["api_key"] == "EMPTY"
    assert tuple(config.workflow.roles[0].tools) == ("state_predict",)
