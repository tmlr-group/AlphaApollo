"""Explicit ordinary injection preserves the existing Workflow ownership path."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.tool_execution.control import RunControl, StopRequested
from alphaapollo.tool_execution.environments.base import (
    BaseEnvironment,
    EnvironmentInitResult,
    EnvironmentTransition,
)
from alphaapollo.tool_execution.tools.base import ToolSpec
from alphaapollo.workflows.config import ConfigError, ResourceConfig, parse_run_config
from alphaapollo.workflows.records import WorkflowInput
from alphaapollo.workflows.resources import WorkflowEnvironmentBinding, compose_resources
from alphaapollo.workflows.run import run_workflow
from alphaapollo.workflows.setup.resources import runtime

from .test_main import _run_mapping

IDENTITY = {"kind": "caller-fixture", "revision": "one"}
SPEC = ToolSpec(
    "bounded_echo",
    "Return a bounded integer.",
    {
        "type": "object",
        "properties": {"value": {"type": "integer", "minimum": 0, "maximum": 10}},
        "required": ["value"],
        "additionalProperties": False,
    },
)


class Environment(BaseEnvironment):
    def __init__(self, *, init_error=None, close_error=None):
        self.contexts = []
        self.actions = []
        self.closes = 0
        self.init_error = init_error
        self.close_error = close_error

    def init(self, context):
        self.contexts.append(context)
        if self.init_error:
            raise self.init_error
        return EnvironmentInitResult("public observation")

    def step(self, action):
        self.actions.append(action)
        return EnvironmentTransition("", 0, True, termination_reason="model_output")

    def close(self):
        self.closes += 1
        if self.close_error:
            raise self.close_error


def config(tmp_path, *, tools=(), max_turns=1):
    raw = _run_mapping(tmp_path)
    raw["runtimes"]["solver"]["options"]["max_turns"] = max_turns
    raw["environment"] = {"type": "provided", "options": {"identity": IDENTITY}}
    raw["workflow"]["roles"][0]["tools"] = list(tools)
    return parse_run_config(raw, base_dir=tmp_path)


def binding(env, *, tools=()):
    return WorkflowEnvironmentBinding.for_environment(env, tool_specs=tools, identity=IDENTITY)


def execute(cfg, selected):
    return run_workflow(
        cfg,
        inputs=[WorkflowInput("public-task", "A public instruction")],
        environment_binding=selected,
    )


def test_public_injection_runs_persists_identity_and_closes_once(tmp_path):
    env = Environment()
    cfg = config(tmp_path)
    result = execute(cfg, binding(env))
    assert len(result) == 1
    assert env.closes == 1 and len(env.actions) == 1
    assert env.contexts[0].user_prompt == "A public instruction"
    assert not env.contexts[0].task_payload
    trajectory = json.loads((tmp_path / "output/trajectories.jsonl").read_text())
    assert "environment_binding" in json.dumps(trajectory)
    assert "caller-fixture" in json.dumps(trajectory)
    assert not cfg.dataset.path.exists()


@pytest.mark.parametrize("failure", ["missing", "wrong-type", "old-type", "identity", "options"])
def test_conflicting_binding_refuses_before_acquisition(tmp_path, monkeypatch, failure):
    cfg = config(tmp_path)
    env = Environment()
    selected = binding(env)
    if failure == "missing":
        selected = None
    elif failure == "wrong-type":
        selected = object()
    elif failure == "old-type":
        cfg = replace(cfg, environment=ResourceConfig("text_only", {}))
    elif failure == "identity":
        cfg = replace(cfg, environment=ResourceConfig("provided", {"identity": {"other": 1}}))
    else:
        cfg = replace(
            cfg, environment=ResourceConfig("provided", {"identity": IDENTITY, "extra": 1})
        )
    monkeypatch.setattr(runtime, "_build_backend", lambda *a, **kw: pytest.fail("backend acquired"))
    with pytest.raises(ConfigError):
        execute(cfg, selected)
    assert not env.contexts and env.closes == 0


@pytest.mark.parametrize("failure", ["implicit-input", "private-input", "private-dataset"])
def test_provided_inputs_never_load_or_project_private_payload(tmp_path, monkeypatch, failure):
    cfg = config(tmp_path)
    env = Environment()
    inputs = [WorkflowInput("public", "question")]
    if failure == "implicit-input":
        inputs = None
    elif failure == "private-input":
        inputs = [WorkflowInput("public", "question", task_payload={"answer": "PRIVATE"})]
    else:
        cfg = replace(
            cfg, dataset=replace(cfg.dataset, task_payload_path=tmp_path / "private.jsonl")
        )
    monkeypatch.setattr(runtime, "_build_backend", lambda *a, **kw: pytest.fail("backend acquired"))
    with pytest.raises(ConfigError):
        run_workflow(cfg, inputs=inputs, environment_binding=binding(env))
    assert not env.contexts and env.closes == 0


def test_unknown_role_tool_refuses_before_acquisition(tmp_path, monkeypatch):
    env = Environment()
    monkeypatch.setattr(runtime, "_build_backend", lambda *a, **kw: pytest.fail("backend acquired"))
    with pytest.raises(ConfigError, match="unknown|unavailable|tool"):
        execute(config(tmp_path, tools=("unregistered",)), binding(env, tools=(SPEC,)))
    assert env.closes == 0


def test_reused_single_instance_does_not_reset_or_reopen(tmp_path):
    env = Environment()
    selected = binding(env)
    execute(config(tmp_path / "first"), selected)
    with pytest.raises(RuntimeError, match="already been acquired"):
        execute(config(tmp_path / "second"), selected)
    assert len(env.contexts) == 1 and env.closes == 1


@pytest.mark.parametrize("error", [RuntimeError("init failed"), KeyboardInterrupt("cancelled")])
def test_partial_initialization_preserves_error_and_closes(tmp_path, error):
    env = Environment(init_error=error)
    with pytest.raises(type(error)) as raised:
        execute(config(tmp_path), binding(env))
    assert raised.value is error
    assert env.closes == 1


def test_close_failure_is_reported(tmp_path):
    env = Environment(close_error=RuntimeError("cleanup failed"))
    with pytest.raises(RuntimeError, match="cleanup failed"):
        execute(config(tmp_path), binding(env))
    assert env.closes == 1


def test_pre_cancelled_run_does_not_acquire_environment(tmp_path):
    env = Environment()
    control = RunControl()
    control.cancel()
    with pytest.raises(StopRequested):
        run_workflow(
            config(tmp_path),
            inputs=[WorkflowInput("p", "public")],
            environment_binding=binding(env),
            execution_control=control,
        )
    assert env.closes == 0 and not env.contexts


@pytest.mark.parametrize(
    "name,value,error", [("other", 1, PermissionError), ("bounded_echo", 11, ValueError)]
)
def test_forged_or_invalid_calls_are_refused_before_domain_dispatch(name, value, error):
    env = Environment()
    selected = binding(env, tools=(SPEC,))
    owned = selected.owned_factory()(AgentTask("task", "system", "public", tools=(SPEC.tool_id,)))
    response = SimpleNamespace(
        content="",
        tool_calls=[
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps({"value": value})},
            }
        ],
    )
    try:
        with pytest.raises(error):
            owned.project_response(response)
        assert not env.actions
    finally:
        owned.close()
    assert env.closes == 1


def test_duplicate_tools_and_mutable_identity_are_validated():
    env = Environment()
    with pytest.raises(ValueError, match="duplicate"):
        binding(env, tools=(SPEC, SPEC))
    identity = {"kind": "ordinary", "nested": {"revision": 1}}
    selected = WorkflowEnvironmentBinding(lambda task: env, (SPEC,), identity)
    identity["nested"]["revision"] = 2
    assert selected.identity["nested"]["revision"] == 1


def test_supplied_environment_cannot_silently_use_external_native_tools(tmp_path):
    raw = _run_mapping(tmp_path)
    raw["environment"] = {"type": "provided", "options": {"identity": IDENTITY}}
    raw["runtimes"]["solver"] = {
        "type": "external",
        "options": {"agent": "fake", "model": "offline", "workspace_root": str(tmp_path / "work")},
    }
    with pytest.raises(ConfigError, match="provided|Environment|environment"):
        compose_resources(parse_run_config(raw), environment_binding=binding(Environment()))


def test_granted_tool_result_reaches_next_model_request(tmp_path, monkeypatch):
    from alphaapollo.reasoning.agents.model.base import GenerationResponse, ToolCall

    class ToolEnvironment(Environment):
        def step(self, action):
            self.actions.append(action)
            message = action["choices"][0]["message"]
            if message.get("tool_calls"):
                call = message["tool_calls"][0]
                assert json.loads(call["function"]["arguments"]) == {"value": 7}
                return EnvironmentTransition(
                    "observed bounded value: 7",
                    0,
                    False,
                    metadata={"tool_request": {"call_id": call["id"]}},
                )
            assert message["content"] == "The observed value is 7."
            return EnvironmentTransition("", 0, True, termination_reason="model_output")

    class Backend:
        def __init__(self):
            self.requests = []
            self.closes = 0

        def generate_batch(self, requests):
            responses = []
            for request in requests:
                self.requests.append(request)
                assert [s["function"]["name"] for s in request.tools] == ["bounded_echo"]
                first = len(self.requests) == 1
                if not first:
                    assert any(
                        message["role"] == "tool"
                        and message["tool_call_id"] == "echo-1"
                        and message["content"] == "observed bounded value: 7"
                        for message in request.messages
                    )
                responses.append(
                    GenerationResponse(
                        request_id=request.request_id,
                        group_id=request.group_id,
                        sample_id=request.sample_id,
                        content="" if first else "The observed value is 7.",
                        tool_calls=(ToolCall("echo-1", "bounded_echo", '{"value":7}'),)
                        if first
                        else (),
                        finish_reason="tool_calls" if first else "stop",
                    )
                )
            return responses

        def close(self):
            self.closes += 1

    backend = Backend()
    monkeypatch.setattr(runtime, "_build_backend", lambda *a, **kw: backend)
    env = ToolEnvironment()
    result = execute(
        config(tmp_path, tools=(SPEC.tool_id,), max_turns=3), binding(env, tools=(SPEC,))
    )
    assert result[0].status == "completed"
    assert len(backend.requests) == len(env.actions) == 2
    assert backend.closes == env.closes == 1
