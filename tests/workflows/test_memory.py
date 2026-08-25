"""Configured Workflow memory writes verifier judgments and recalls by task."""

from __future__ import annotations

import json
from collections.abc import Sequence
from types import SimpleNamespace

import pytest

from alphaapollo.evolving.memory import MemoryBackendRegistry, MemoryScope, WorkingMemory
from alphaapollo.evolving.memory.scratchpad import SCRATCHPAD_FILE_CAP
from alphaapollo.reasoning.runtime import AgentResult, AgentRuntime, AgentTask
from alphaapollo.reasoning.verification import (
    VerificationRequest,
    VerificationResult,
    Verifier,
)
from alphaapollo.workflows.config import MemoryConfig, parse_workflow_config
from alphaapollo.workflows.executor import WorkflowExecutor
from alphaapollo.workflows.memory import (
    WORKFLOW_MEMORY_HEADER,
    WORKFLOW_SCRATCHPAD_HEADER,
    WorkflowMemorySession,
)
from alphaapollo.workflows.records import Workflow, WorkflowInput


class RecordingRuntime(AgentRuntime):
    def __init__(self) -> None:
        self.tasks: list[AgentTask] = []

    def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
        self.tasks.extend(tasks)
        return [
            AgentResult(
                task_id=task.task_id,
                final_text=f"candidate for {task.metadata['workflow_input_id']}",
                metadata=task.metadata,
            )
            for task in tasks
        ]


class RejectingVerifier(Verifier):
    def verify_batch(self, requests: Sequence[VerificationRequest]) -> list[VerificationResult]:
        return [
            VerificationResult(
                request_id=request.request_id,
                verdict="fail",
                candidate=request.candidate,
                candidate_ref=request.candidate_ref,
                feedback=f"repair only {request.request_id.split(':', 1)[0]}",
            )
            for request in requests
        ]


def _workflow() -> Workflow:
    return Workflow.from_config(
        parse_workflow_config(
            {
                "version": 1,
                "name": "aime_memory_smoke",
                "roles": [
                    {"id": "solver", "target": "solver", "system_prompt": "solve"},
                    {
                        "id": "judge",
                        "target": "judge",
                        "system_prompt": "judge",
                        "input_template": "{problem}\n{candidate}",
                        "output_format": "verdict-line",
                    },
                ],
                "steps": [
                    {"id": "propose", "kind": "agent", "role": "solver"},
                    {"id": "verify", "kind": "verifier", "role": "judge"},
                    {
                        "id": "revise",
                        "kind": "agent",
                        "role": "solver",
                        "input_template": "{problem}\n{candidate}\n{feedback}",
                        "output": True,
                    },
                ],
                "entry_step": "propose",
                "transitions": [
                    {"source": "propose", "target": "verify"},
                    {"source": "verify", "target": "revise"},
                ],
            }
        )
    )


def test_workflow_memory_injects_only_same_task_verified_judgments(tmp_path) -> None:
    runtime = RecordingRuntime()
    journal = tmp_path / "workflow-memory.jsonl"
    memory = WorkflowMemorySession(
        MemoryConfig(top_k=3),
        workflow_name="aime_memory_smoke",
        run_id="run-1",
        journal_path=journal,
    )
    executor = WorkflowExecutor(
        _workflow(),
        runtimes={"solver": runtime},
        verifiers={"judge": RejectingVerifier()},
        memory=memory,
    )

    executor.run_batch(
        (
            WorkflowInput(input_id="aime-one", problem="first problem"),
            WorkflowInput(input_id="aime-two", problem="second problem"),
        )
    )

    propose, propose_two, revise, revise_two = runtime.tasks
    assert WORKFLOW_MEMORY_HEADER not in propose.prompt
    assert WORKFLOW_MEMORY_HEADER not in propose_two.prompt
    assert "repair only aime-one" in revise.prompt
    assert "candidate for aime-one" in revise.prompt
    assert "aime-two" not in revise.prompt
    assert "repair only aime-two" in revise_two.prompt
    assert "candidate for aime-two" in revise_two.prompt
    assert "aime-one" not in revise_two.prompt

    events = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    assert [event["kind"] for event in events].count("write_committed") == 2
    retrieves = [event for event in events if event["kind"] == "memory_retrieve"]
    assert len(retrieves) == 2
    assert all(WORKFLOW_MEMORY_HEADER in event["rendered_context"] for event in retrieves)


def test_persistent_workflow_memory_uses_registered_backend(tmp_path) -> None:
    captured: dict[str, object] = {}
    registry = MemoryBackendRegistry()

    def build_example(config):
        captured["config"] = dict(config)
        backend = WorkingMemory()
        captured["backend"] = backend
        return backend

    registry.register("example-framework", build_example)
    session = WorkflowMemorySession(
        MemoryConfig(
            mode="persistent",
            persistent_backend="example-framework",
            persistent_config={"endpoint": "memory.example"},
        ),
        workflow_name="aime_memory_smoke",
        run_id="run-1",
        journal_path=tmp_path / "workflow-memory.jsonl",
        backends=registry,
    )
    workflow_input = WorkflowInput(input_id="aime-one", problem="problem ERR42")
    session.observe_verification(
        workflow_input,
        branch_index=0,
        step_id="verify",
        result=VerificationResult(
            request_id="verify-1",
            verdict="fail",
            candidate="candidate ERR42",
            candidate_ref="candidate-ref",
            feedback="repair ERR42 exactly",
        ),
    )

    prompt = session.augment_prompt(
        workflow_input,
        branch_index=0,
        step_id="revise",
        prompt="fix ERR42",
    )

    assert captured["config"] == {"endpoint": "memory.example"}
    assert "repair ERR42 exactly" in prompt
    backend = captured["backend"]
    assert isinstance(backend, WorkingMemory)
    scope = MemoryScope(
        namespace_id="workflow:aime_memory_smoke",
        task_id="aime-one:branch-0",
        run_id="run-1",
    )
    assert len(backend.snapshot(reader=scope)) == 1


def test_workflow_memory_skips_a_verifier_without_a_bound_candidate(tmp_path) -> None:
    session = WorkflowMemorySession(
        MemoryConfig(),
        workflow_name="verifier_entry",
        run_id="run-1",
        journal_path=tmp_path / "memory.jsonl",
    )
    workflow_input = WorkflowInput(input_id="aime-one", problem="problem")
    result = VerificationResult(
        request_id="verify-1",
        verdict="inconclusive",
        candidate="problem",
        feedback="no candidate was produced",
    )

    assert (
        session.observe_verification(
            workflow_input,
            branch_index=0,
            step_id="verify",
            result=result,
        )
        is None
    )
    assert not session.journal_path.exists()


def test_full_profile_recovers_memory_and_branch_scratchpad(tmp_path) -> None:
    journal = tmp_path / "memory.jsonl"
    config = MemoryConfig(profile="full")
    workflow_input = WorkflowInput(input_id="aime-one", problem="problem ERR42")
    session = WorkflowMemorySession(
        config,
        workflow_name="workflow",
        run_id="run-1",
        journal_path=journal,
    )
    result = VerificationResult(
        request_id="verify-1",
        verdict="fail",
        candidate="candidate ERR42",
        candidate_ref="candidate-ref",
        feedback="repair ERR42 exactly",
    )
    session.observe_verification(
        workflow_input,
        branch_index=0,
        step_id="verify",
        result=result,
    )
    session.sync_scratchpad(
        input_id="aime-one",
        branch_index=0,
        step_id="revise",
        content="## Failed approach\nDo not repeat ERR42",
    )

    recovered = WorkflowMemorySession(
        config,
        workflow_name="workflow",
        run_id="run-1",
        journal_path=journal,
    )
    prompt = recovered.augment_prompt(
        workflow_input,
        branch_index=0,
        step_id="finalize",
        prompt="fix ERR42",
    )

    assert WORKFLOW_MEMORY_HEADER in prompt
    assert WORKFLOW_SCRATCHPAD_HEADER in prompt
    assert "repair ERR42 exactly" in prompt
    assert "Do not repeat ERR42" in prompt
    retrieves = [
        json.loads(line)
        for line in journal.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["kind"] == "memory_retrieve"
    ]
    assert retrieves[-1]["tiers"] == ["semantic", "lexical"]


def test_full_profile_mirrors_external_agent_workspace(tmp_path) -> None:
    session = WorkflowMemorySession(
        MemoryConfig(profile="full"),
        workflow_name="workflow",
        run_id="run-1",
        journal_path=tmp_path / "memory.jsonl",
    )
    session.sync_scratchpad(
        input_id="aime-one",
        branch_index=0,
        step_id="propose",
        content="## Facts\nx=7",
    )
    task = SimpleNamespace(
        metadata={
            "actor": "solver",
            "workflow_input_id": "aime-one",
            "workflow_step_id": "revise",
            "branch_index": 0,
        }
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    session.prepare_agent_workspace(task, workspace)
    scratchpad = workspace / ".alphaapollo" / "scratchpad.md"
    assert scratchpad.read_text(encoding="utf-8") == "## Facts\nx=7"
    scratchpad.write_text("## Facts\nx=8", encoding="utf-8")
    session.observe_agent_workspace(task, workspace)

    assert session.scratchpad_content(input_id="aime-one", branch_index=0).endswith("x=8")


def test_external_agent_scratchpad_rejects_symlinks_without_reading_target(tmp_path) -> None:
    journal = tmp_path / "memory.jsonl"
    session = WorkflowMemorySession(
        MemoryConfig(profile="full"),
        workflow_name="workflow",
        run_id="run-1",
        journal_path=journal,
    )
    task = SimpleNamespace(
        metadata={
            "actor": "solver",
            "workflow_input_id": "aime-one",
            "workflow_step_id": "revise",
            "branch_index": 0,
        }
    )
    workspace = tmp_path / "workspace"
    notes = workspace / ".alphaapollo"
    notes.mkdir(parents=True)
    target = tmp_path / "outside-secret.txt"
    target.write_text("must-not-enter-memory", encoding="utf-8")
    (notes / "scratchpad.md").symlink_to(target)

    with pytest.raises(ValueError, match="symlink"):
        session.observe_agent_workspace(task, workspace)

    assert session.scratchpad_content(input_id="aime-one", branch_index=0) == ""
    assert not journal.exists()


def test_external_agent_scratchpad_is_read_with_a_hard_size_bound(tmp_path) -> None:
    session = WorkflowMemorySession(
        MemoryConfig(profile="full"),
        workflow_name="workflow",
        run_id="run-1",
        journal_path=tmp_path / "memory.jsonl",
    )
    task = SimpleNamespace(
        metadata={
            "actor": "solver",
            "workflow_input_id": "aime-one",
            "workflow_step_id": "revise",
            "branch_index": 0,
        }
    )
    scratchpad = tmp_path / "workspace" / ".alphaapollo" / "scratchpad.md"
    scratchpad.parent.mkdir(parents=True)
    scratchpad.write_text("x" * (SCRATCHPAD_FILE_CAP + 1), encoding="utf-8")

    with pytest.raises(ValueError, match="exceeds"):
        session.observe_agent_workspace(task, tmp_path / "workspace")


def test_workflow_recovery_ignores_only_a_torn_final_journal_record(tmp_path) -> None:
    journal = tmp_path / "memory.jsonl"
    config = MemoryConfig(profile="full")
    session = WorkflowMemorySession(
        config,
        workflow_name="workflow",
        run_id="run-1",
        journal_path=journal,
    )
    session.sync_scratchpad(
        input_id="aime-one",
        branch_index=0,
        step_id="revise",
        content="durable notes",
    )
    with journal.open("ab") as handle:
        handle.write(b'{"version":1,"kind":')

    recovered = WorkflowMemorySession(
        config,
        workflow_name="workflow",
        run_id="run-1",
        journal_path=journal,
    )

    assert recovered.scratchpad_content(input_id="aime-one", branch_index=0) == "durable notes"


def test_workflow_recovery_rejects_corruption_before_the_final_record(tmp_path) -> None:
    journal = tmp_path / "memory.jsonl"
    journal.write_text("{}\nnot-json\n{}\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="line 2"):
        WorkflowMemorySession(
            MemoryConfig(),
            workflow_name="workflow",
            run_id="run-1",
            journal_path=journal,
        )
