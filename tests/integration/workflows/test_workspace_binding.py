"""Ordinary project hooks reuse external Runtime ownership and persistence."""

import json
from dataclasses import replace

import pytest

from alphaapollo.reasoning.agents import external
from alphaapollo.reasoning.agents.external_agent_runtime import ExternalRunOutcome
from alphaapollo.tool_execution.control import RunControl, StopRequested
from alphaapollo.workflows import WorkflowInput, WorkflowWorkspaceBinding, run_workflow
from alphaapollo.workflows.config import ConfigError, MemoryConfig, ResourceConfig, parse_run_config
from alphaapollo.workflows.setup.composition import compose_external_runtime

from .test_main import _run_mapping

IDENTITY = {"kind": "software-files", "revision": "one"}


def config(tmp_path):
    raw = _run_mapping(tmp_path)
    raw["environment"] = {"type": "none", "options": {}}
    raw["runtimes"]["solver"] = {
        "type": "external",
        "options": {
            "agent": "fake",
            "model": "offline",
            "workspace_root": str(tmp_path / "workspaces"),
            "workspace_binding_identity": IDENTITY,
        },
    }
    return parse_run_config(raw, base_dir=tmp_path)


class Session:
    def __init__(self):
        self.calls = 0
        self.closed = 0
        self.workspace = None

    def run(self, task, *, workspace):
        self.calls += 1
        self.workspace = workspace
        assert not task.task_payload
        assert (workspace / "arithmetic.py").read_text() == "def add(a,b): return a-b\n"
        (workspace / "arithmetic.py").write_text("def add(a,b): return a+b\n")
        return ExternalRunOutcome("Fixed executable Python.")

    def close(self):
        self.closed += 1


@pytest.fixture
def session(monkeypatch):
    created = []

    def fresh_session():
        value = Session()
        created.append(value)
        return value

    monkeypatch.setattr(external, "session_factory", lambda *a, **kw: fresh_session)
    return created


def prepare(task, workspace):
    assert task.prompt == "Repair addition."
    (workspace / "arithmetic.py").write_text("def add(a,b): return a-b\n")


def execute(cfg, binding, **kwargs):
    return run_workflow(
        cfg,
        inputs=[WorkflowInput("repair", "Repair addition.")],
        workspace_binding=binding,
        **kwargs,
    )


def test_hooks_seed_and_capture_actual_workspace_then_runtime_removes_it(tmp_path, session):
    observed = []

    def observe(task, workspace):
        observed.append((task.task_id, (workspace / "arithmetic.py").read_text()))

    selected = WorkflowWorkspaceBinding("solver", IDENTITY, prepare, observe)
    results = execute(config(tmp_path), selected)
    assert results[0].status == "completed"
    assert len(observed) == 1 and observed[0][1] == "def add(a,b): return a+b\n"
    assert all(item.closed == 1 for item in session)
    session = session[-1]
    assert session.calls == session.closed == 1
    assert not session.workspace.exists()
    assert not (tmp_path / "prepared.jsonl").exists()
    durable = json.loads((tmp_path / "output/workflow_results.jsonl").read_text())
    assert durable["output"]["final_text"] == "Fixed executable Python."


def test_public_single_problem_preserves_workspace_delivery_and_cleanup(tmp_path, session):
    from alphaapollo.execution import EXECUTION_API_VERSION, execute_problem

    result = execute_problem(
        config(tmp_path),
        task_id="repair",
        problem="Repair addition.",
        output_dir=tmp_path / "single-problem",
        workspace_binding=WorkflowWorkspaceBinding("solver", IDENTITY, prepare),
    )

    assert EXECUTION_API_VERSION == 1
    assert result.status == "completed"
    assert result.final_answer == "Fixed executable Python."
    assert result.trajectory_path.is_file()
    assert session[-1].calls == session[-1].closed == 1
    assert not session[-1].workspace.exists()


def test_public_single_problem_refuses_unbound_files_before_acquisition(tmp_path, monkeypatch):
    from alphaapollo.execution import execute_problem

    monkeypatch.setattr(
        external, "session_factory", lambda *a, **kw: pytest.fail("resource acquired")
    )
    output = tmp_path / "single-problem"
    with pytest.raises(ConfigError, match="identity"):
        execute_problem(
            config(tmp_path),
            task_id="repair",
            problem="Repair addition.",
            output_dir=output,
            workspace_binding=WorkflowWorkspaceBinding("solver", {"kind": "wrong"}, prepare),
        )
    assert not output.exists()


@pytest.mark.parametrize(
    "failure",
    [
        "missing",
        "wrong-type",
        "undeclared",
        "identity",
        "native",
        "environment",
        "memory",
        "private",
    ],
)
def test_conflicts_refuse_before_external_resources(tmp_path, monkeypatch, failure):
    cfg = config(tmp_path)
    selected = WorkflowWorkspaceBinding("solver", IDENTITY, prepare)
    if failure == "missing":
        selected = None
    elif failure == "wrong-type":
        selected = object()
    elif failure in {"undeclared", "identity", "native"}:
        options = dict(cfg.runtimes["solver"].options)
        if failure == "undeclared":
            options.pop("workspace_binding_identity")
        elif failure == "identity":
            options["workspace_binding_identity"] = {"revision": "other"}
        cfg = replace(
            cfg,
            runtimes={
                "solver": ResourceConfig(
                    "alphaapollo" if failure == "native" else "external", options
                )
            },
        )
    elif failure == "environment":
        cfg = replace(cfg, environment=ResourceConfig("text_only", {}))
    elif failure == "memory":
        cfg = replace(cfg, memory=MemoryConfig())
    else:
        cfg = replace(
            cfg, dataset=replace(cfg.dataset, task_payload_path=tmp_path / "private.jsonl")
        )
    monkeypatch.setattr(
        external, "session_factory", lambda *a, **kw: pytest.fail("resource acquired")
    )
    with pytest.raises(ConfigError):
        execute(cfg, selected)


@pytest.mark.parametrize(
    "inputs", [None, [WorkflowInput("p", "public", task_payload={"answer": "hidden"})]]
)
def test_binding_requires_explicit_public_inputs(tmp_path, monkeypatch, inputs):
    monkeypatch.setattr(
        external, "session_factory", lambda *a, **kw: pytest.fail("resource acquired")
    )
    with pytest.raises(ConfigError):
        run_workflow(
            config(tmp_path),
            inputs=inputs,
            workspace_binding=WorkflowWorkspaceBinding("solver", IDENTITY, prepare),
        )


@pytest.mark.parametrize("stage", ["prepare", "observe"])
@pytest.mark.parametrize("error", [RuntimeError("hook failed"), KeyboardInterrupt("cancelled")])
def test_hook_failure_preserves_error_and_cleans_owned_session_workspace(
    tmp_path, session, stage, error
):
    workspaces = []

    def fail(task, workspace):
        workspaces.append(workspace)
        if stage == "prepare":
            prepare(task, workspace)
        raise error

    selected = WorkflowWorkspaceBinding(
        "solver",
        IDENTITY,
        fail if stage == "prepare" else prepare,
        fail if stage == "observe" else None,
    )
    with pytest.raises(type(error)) as raised:
        execute(config(tmp_path), selected)
    assert raised.value is error
    assert all(item.closed == 1 for item in session)
    session = session[-1]
    assert session.calls == int(stage == "observe")
    assert session.closed == 1
    assert len(workspaces) == 1 and not workspaces[0].exists()


def test_pre_cancelled_run_never_prepares_or_runs_agent(tmp_path, session):
    control = RunControl()
    control.cancel()
    selected = WorkflowWorkspaceBinding(
        "solver", IDENTITY, lambda *a: pytest.fail("prepare called")
    )
    with pytest.raises(StopRequested):
        execute(config(tmp_path), selected, execution_control=control)
    assert all(item.closed == 1 for item in session)
    session = session[-1]
    assert session.calls == 0 and session.closed == 1
    assert not list((tmp_path / "workspaces").iterdir())


def test_standalone_composer_cannot_silently_ignore_workspace_declaration(tmp_path):
    with pytest.raises(ConfigError, match="Workflow composition"):
        compose_external_runtime(config(tmp_path).runtimes["solver"])
