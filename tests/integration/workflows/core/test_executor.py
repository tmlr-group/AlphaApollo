from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence

import pytest

from alphaapollo.prompts import prompt_digest
from alphaapollo.reasoning.agents import (
    AgentResult,
    AgentRuntime,
    AgentTask,
)
from alphaapollo.reasoning.verification import (
    AgentVerifier,
    AgentVerifierConfig,
    Lean4RunResult,
    Lean4Verifier,
    VerificationRequest,
    VerificationResult,
    Verifier,
)
from alphaapollo.records.workflow import StepResult, WorkflowInput, WorkflowResumeStep
from alphaapollo.workflows.config import parse_workflow_config
from alphaapollo.workflows.executor import WorkflowExecutionError, WorkflowExecutor
from alphaapollo.workflows.plans import WorkflowPlan as Workflow


class FakeRuntime(AgentRuntime):
    def __init__(self, answer: Callable[[AgentTask], str]) -> None:
        self.answer = answer
        self.batches: list[tuple[AgentTask, ...]] = []

    def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
        batch = tuple(tasks)
        self.batches.append(batch)
        return [
            AgentResult(
                task_id=task.task_id,
                final_text=self.answer(task),
                termination_reason="final",
                metadata=task.metadata,
            )
            for task in batch
        ]


class FakeVerifier(Verifier):
    def __init__(self, verdict: Callable[[VerificationRequest], str]) -> None:
        self.verdict = verdict
        self.batches: list[tuple[VerificationRequest, ...]] = []

    def verify_batch(self, requests: Sequence[VerificationRequest]) -> list[VerificationResult]:
        batch = tuple(requests)
        self.batches.append(batch)
        return [
            VerificationResult(
                request_id=request.request_id,
                verdict=self.verdict(request),
                candidate=request.candidate,
                candidate_ref=request.candidate_ref,
                feedback=f"feedback:{request.candidate}",
            )
            for request in batch
        ]


class FakeMemory:
    def render_context(self, *args, **kwargs):
        return ""

    def task_metadata(self, *args, **kwargs):
        return {}

    def observe_output(self, *args, **kwargs):
        pass

    def is_complete(self, *args, **kwargs):
        return False

    def provenance_steps(self, *args, **kwargs):
        return ()

    def finalize_output(self, *args, output, **kwargs):
        return output


def _independent_workflow():
    return Workflow.from_config(
        parse_workflow_config(
            {
                "version": 1,
                "name": "independent",
                "roles": [
                    {"id": "solver", "target": "runtime", "system_prompt": "solve"},
                    {"id": "judge", "target": "judge"},
                ],
                "steps": [
                    {"id": "solve", "kind": "agent", "role": "solver"},
                    {"id": "check", "kind": "verifier", "role": "judge", "output": True},
                ],
                "entry_step": "solve",
                "transitions": [{"source": "solve", "target": "check"}],
            }
        )
    )


def test_independent_fast_input_is_scored_before_slow_generation_finishes():
    scored = threading.Event()

    def answer(task):
        if task.metadata["workflow_input_id"] == "slow":
            assert scored.wait(3), "fast scoring was blocked behind slow generation"
        return task.prompt

    def verdict(request):
        if request.metadata["workflow_input_id"] == "fast":
            scored.set()
        return "pass"

    executor = WorkflowExecutor(
        _independent_workflow(), {"runtime": FakeRuntime(answer)}, {"judge": FakeVerifier(verdict)}
    )
    results = executor.run_independent(
        [WorkflowInput("slow", "slow"), WorkflowInput("fast", "fast")], concurrency=2
    )
    assert [r.input_id for r in results] == ["slow", "fast"]


def test_independent_verification_never_overlaps():
    active = 0
    maximum = 0
    lock = threading.Lock()

    def verdict(request):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return "pass"

    executor = WorkflowExecutor(
        _independent_workflow(),
        {"runtime": FakeRuntime(lambda t: t.prompt)},
        {"judge": FakeVerifier(verdict)},
    )
    results = executor.run_independent(
        [WorkflowInput(str(i), str(i)) for i in range(6)], concurrency=6
    )
    assert len(results) == 6
    assert maximum == 1


def test_independent_failure_does_not_cancel_other_input_steps():
    records = []

    def answer(task):
        if task.metadata["workflow_input_id"] == "bad":
            raise RuntimeError("generation failed")
        return task.prompt

    executor = WorkflowExecutor(
        _independent_workflow(),
        {"runtime": FakeRuntime(answer)},
        {"judge": FakeVerifier(lambda r: "pass")},
        step_observer=records.append,
    )
    with pytest.raises(WorkflowExecutionError, match="'bad'") as error:
        executor.run_independent(
            [WorkflowInput("bad", "bad"), WorkflowInput("good", "good")], concurrency=2
        )
    assert str(error.value.__cause__) == "generation failed"
    assert any(record.step_id == "check" for record in records)


def test_independent_feedback_revision_does_not_wait_for_slow_input():
    revised = threading.Event()

    def answer(task):
        if task.metadata["workflow_input_id"] == "slow" and ":propose:" in task.task_id:
            assert revised.wait(3), "fast input could not revise before slow input finished"
        if task.metadata["workflow_input_id"] == "fast" and ":repaired:" in task.task_id:
            assert "feedback:" in task.prompt
            revised.set()
        return "candidate"

    executor = WorkflowExecutor(
        Workflow.from_config(parse_workflow_config(_branching_config())),
        {"runtime": FakeRuntime(answer)},
        {"judge": FakeVerifier(lambda request: "fail")},
    )
    assert (
        len(
            executor.run_independent(
                [WorkflowInput("slow", "slow"), WorkflowInput("fast", "fast")], concurrency=2
            )
        )
        == 2
    )


def _single_agent_config(step_id="solve"):
    return {
        "version": 1,
        "name": "single-agent",
        "roles": [{"id": "solver", "target": "runtime", "system_prompt": "solve"}],
        "steps": [{"id": step_id, "kind": "agent", "role": "solver", "output": True}],
        "entry_step": step_id,
        "transitions": [],
    }


def _branching_config() -> dict[str, object]:
    return {
        "version": 1,
        "name": "branching",
        "roles": [
            {"id": "solver", "target": "runtime", "system_prompt": "propose"},
            {
                "id": "judge",
                "target": "judge",
                "system_prompt": "verify",
                "input_template": "{problem}\n{candidate}",
                "output_format": "json",
            },
            {"id": "accept", "target": "runtime", "system_prompt": "accept"},
            {"id": "repair", "target": "runtime", "system_prompt": "repair"},
        ],
        "steps": [
            {
                "id": "propose",
                "kind": "agent",
                "role": "solver",
                "input_template": "{problem}",
            },
            {"id": "verify", "kind": "verifier", "role": "judge"},
            {
                "id": "accepted",
                "kind": "agent",
                "role": "accept",
                "input_template": "accepted:{candidate}",
                "output": True,
            },
            {
                "id": "repaired",
                "kind": "agent",
                "role": "repair",
                "input_template": "repaired:{candidate}:{feedback}",
            },
        ],
        "entry_step": "propose",
        "transitions": [
            {"source": "propose", "target": "verify"},
            {"source": "verify", "target": "accepted", "condition": "passed"},
            {"source": "verify", "target": "repaired", "condition": "not_passed"},
            {"source": "repaired", "target": "accepted"},
        ],
    }


def test_batch_branching_routing_and_input_order() -> None:
    workflow = Workflow.from_config(parse_workflow_config(_branching_config()))
    runtime = FakeRuntime(
        lambda task: (
            f"candidate:{task.prompt}"
            if task.system == "propose"
            else f"{task.system}:{task.prompt}"
        )
    )
    verifier = FakeVerifier(
        lambda request: "pass" if request.problem.startswith("pass") else "fail"
    )
    executor = WorkflowExecutor(
        workflow, runtimes={"runtime": runtime}, verifiers={"judge": verifier}
    )

    results = executor.run_batch(
        [
            WorkflowInput(input_id="second", problem="fail problem"),
            WorkflowInput(input_id="first", problem="pass problem"),
        ]
    )

    assert [result.input_id for result in results] == ["second", "first"]
    assert [step.step_id for step in results[0].steps] == [
        "propose",
        "verify",
        "repaired",
        "accepted",
    ]
    assert [step.step_id for step in results[1].steps] == [
        "propose",
        "verify",
        "accepted",
    ]
    assert len(runtime.batches[0]) == 2
    assert all(task.metadata["actor"] == "solver" for task in runtime.batches[0])
    assert [task.metadata["role"] for task in runtime.batches[0]] == ["solver", "solver"]
    assert len(verifier.batches) == 1
    assert [request.problem for request in verifier.batches[0]] == [
        "fail problem",
        "pass problem",
    ]
    assert results[0].status == results[1].status == "completed"


def test_executor_owned_metadata_overrides_conflicting_input_identity() -> None:
    workflow = Workflow.from_config(parse_workflow_config(_single_agent_config()))
    runtime = FakeRuntime(lambda _task: "answer")

    WorkflowExecutor(workflow, runtimes={"runtime": runtime}, verifiers={}).run(
        WorkflowInput(
            input_id="metadata-conflict",
            problem="P",
            metadata={"actor": "caller", "role": "caller-role", "source": "fixture"},
        )
    )

    metadata = runtime.batches[0][0].metadata
    assert metadata["actor"] == "solver"
    assert metadata["role"] == "solver"
    assert metadata["source"] == "fixture"


@pytest.mark.parametrize("rendered_context", ["", "workflow context"])
def test_memory_context_replaces_caller_value_only_when_rendered(rendered_context: str) -> None:
    class Memory(FakeMemory):
        def render_context(self, *args, **kwargs):
            return rendered_context

    workflow = Workflow.from_config(parse_workflow_config(_single_agent_config()))
    runtime = FakeRuntime(lambda _task: "answer")
    executor = WorkflowExecutor(
        workflow, runtimes={"runtime": runtime}, verifiers={}, memory=Memory()
    )
    executor.run(
        WorkflowInput(
            input_id="input", problem="P", metadata={"agent_memory_context": "caller context"}
        )
    )

    assert runtime.batches[0][0].metadata["agent_memory_context"] == (
        rendered_context or "caller context"
    )


@pytest.mark.parametrize("stop_after", [1, 2])
def test_stop_condition_preserves_real_outputs_without_running_later_nodes(
    stop_after: int,
) -> None:
    class RecordingMemory(FakeMemory):
        def __init__(self) -> None:
            self.outputs: list[AgentResult | VerificationResult] = []

        def observe_output(self, _workflow_input, *, output, **_kwargs) -> None:
            self.outputs.append(output)

    workflow = Workflow.from_config(parse_workflow_config(_branching_config()))
    runtime = FakeRuntime(lambda _task: "actual candidate")
    verifier = FakeVerifier(lambda _request: "pass")
    memory = RecordingMemory()
    result = WorkflowExecutor(
        workflow,
        runtimes={"runtime": runtime},
        verifiers={"judge": verifier},
        memory=memory,
        stop_condition=lambda: len(memory.outputs) >= stop_after,
    ).run(WorkflowInput(input_id="stop", problem="P"))

    assert [step.step_id for step in result.steps] == ["propose", "verify"][:stop_after]
    assert result.status == "incomplete"
    assert result.output is result.steps[-1].output is memory.outputs[-1]
    assert result.selected_step_id == result.steps[-1].step_id
    assert result.selected_step_id != workflow.output_step_id
    assert result.selected_branch_index == 0
    assert result.trajectory_refs == ("stop:branch-0:propose:iteration-1",)
    assert result.steps[0].output.final_text == "actual candidate"
    assert len(runtime.batches) == 1
    assert len(verifier.batches) == stop_after - 1


@pytest.mark.parametrize("stop_mode", ["none", "never", "at_output"])
def test_stop_condition_keeps_normal_completion_when_output_node_is_reached(
    stop_mode: str,
) -> None:
    workflow = Workflow.from_config(parse_workflow_config(_branching_config()))
    runtime = FakeRuntime(lambda task: task.prompt)
    verifier = FakeVerifier(lambda _request: "pass")
    checked_steps: list[int] = []

    def stop_condition() -> bool:
        executions = len(runtime.batches) + len(verifier.batches)
        checked_steps.append(executions)
        return stop_mode == "at_output" and executions == 3

    result = WorkflowExecutor(
        workflow,
        runtimes={"runtime": runtime},
        verifiers={"judge": verifier},
        stop_condition=None if stop_mode == "none" else stop_condition,
    ).run(WorkflowInput(input_id="complete", problem="P"))

    assert result.status == "completed"
    assert [step.step_id for step in result.steps] == ["propose", "verify", "accepted"]
    assert result.selected_step_id == workflow.output_step_id == "accepted"
    assert result.output is result.steps[-1].output
    assert checked_steps == ([] if stop_mode == "none" else [1, 2, 3])


def test_stop_condition_exception_propagates_without_running_later_nodes() -> None:
    workflow = Workflow.from_config(parse_workflow_config(_branching_config()))
    runtime = FakeRuntime(lambda task: task.prompt)
    verifier = FakeVerifier(lambda _request: "pass")
    failure = RuntimeError("controller state unavailable")

    def stop_condition() -> bool:
        raise failure

    executor = WorkflowExecutor(
        workflow,
        runtimes={"runtime": runtime},
        verifiers={"judge": verifier},
        stop_condition=stop_condition,
    )
    with pytest.raises(RuntimeError) as caught:
        executor.run(WorkflowInput(input_id="failed", problem="P"))

    assert caught.value is failure
    assert len(runtime.batches) == 1
    assert not verifier.batches


def test_stop_condition_rejects_multiple_inputs_before_running() -> None:
    workflow = Workflow.from_config(parse_workflow_config(_branching_config()))
    runtime = FakeRuntime(lambda task: task.prompt)
    verifier = FakeVerifier(lambda _request: "pass")
    executor = WorkflowExecutor(
        workflow,
        runtimes={"runtime": runtime},
        verifiers={"judge": verifier},
        stop_condition=lambda: True,
    )

    with pytest.raises(ValueError, match="single Workflow input"):
        executor.run_batch(
            [WorkflowInput(input_id="one", problem="P"), WorkflowInput(input_id="two", problem="P")]
        )

    assert not runtime.batches
    assert not verifier.batches


def test_stop_condition_rejects_ensemble_before_running() -> None:
    raw = {**_branching_config(), "ensemble": {"replicas": 2, "strategy": "first"}}
    runtime = FakeRuntime(lambda task: task.prompt)
    verifier = FakeVerifier(lambda _request: "pass")

    with pytest.raises(ValueError, match="does not support Workflow ensembles"):
        WorkflowExecutor(
            Workflow.from_config(parse_workflow_config(raw)),
            runtimes={"runtime": runtime},
            verifiers={"judge": verifier},
            stop_condition=lambda: True,
        )

    assert not runtime.batches
    assert not verifier.batches


def test_stateful_verifier_can_select_a_prior_branch_candidate() -> None:
    class ChampionSelectingVerifier(FakeVerifier):
        def __init__(self) -> None:
            super().__init__(lambda _request: "pass")
            self.champion_ref: str | None = None

        def select_candidate_ref(self, request: VerificationRequest) -> str | None:
            if request.metadata["workflow_step_id"] == "finish":
                return self.champion_ref
            return request.candidate_ref

        def verify_batch(self, requests: Sequence[VerificationRequest]) -> list[VerificationResult]:
            for request in requests:
                if request.metadata["workflow_step_id"] == "evaluate":
                    self.champion_ref = request.candidate_ref
            return super().verify_batch(requests)

    raw = {
        "version": 1,
        "name": "select_prior_candidate",
        "roles": [
            {"id": "solver", "target": "runtime", "system_prompt": "solve"},
            {"id": "judge", "target": "judge", "system_prompt": "judge"},
        ],
        "steps": [
            {"id": "propose", "kind": "agent", "role": "solver"},
            {"id": "evaluate", "kind": "verifier", "role": "judge"},
            {"id": "revise", "kind": "agent", "role": "solver"},
            {"id": "finish", "kind": "verifier", "role": "judge", "output": True},
        ],
        "entry_step": "propose",
        "transitions": [
            {"source": "propose", "target": "evaluate"},
            {"source": "evaluate", "target": "revise"},
            {"source": "revise", "target": "finish"},
        ],
    }
    candidates = iter(("public champion", "later regression"))
    verifier = ChampionSelectingVerifier()

    result = WorkflowExecutor(
        Workflow.from_config(parse_workflow_config(raw)),
        runtimes={"runtime": FakeRuntime(lambda _task: next(candidates))},
        verifiers={"judge": verifier},
    ).run(WorkflowInput(input_id="select", problem="P"))

    assert isinstance(result.output, VerificationResult)
    assert result.output.candidate == "public champion"
    assert result.output.candidate_ref == verifier.champion_ref
    assert [batch[0].candidate for batch in verifier.batches] == [
        "public champion",
        "public champion",
    ]


def test_stateful_verifier_cannot_select_outside_branch_history() -> None:
    class UnknownCandidateVerifier(FakeVerifier):
        def select_candidate_ref(self, request: VerificationRequest) -> str | None:
            del request
            return "another-branch:agent-result"

    raw = {
        "version": 1,
        "name": "reject_unknown_candidate",
        "roles": [
            {"id": "solver", "target": "runtime", "system_prompt": "solve"},
            {"id": "judge", "target": "judge", "system_prompt": "judge"},
        ],
        "steps": [
            {"id": "propose", "kind": "agent", "role": "solver"},
            {"id": "finish", "kind": "verifier", "role": "judge", "output": True},
        ],
        "entry_step": "propose",
        "transitions": [{"source": "propose", "target": "finish"}],
    }
    executor = WorkflowExecutor(
        Workflow.from_config(parse_workflow_config(raw)),
        runtimes={"runtime": FakeRuntime(lambda _task: "candidate")},
        verifiers={"judge": UnknownCandidateVerifier(lambda _request: "pass")},
    )

    with pytest.raises(WorkflowExecutionError, match="outside the current Workflow branch"):
        executor.run(WorkflowInput(input_id="select", problem="P"))


def test_shared_prompt_provenance_reaches_the_agent_task() -> None:
    raw = _single_agent_config("solve")
    raw["roles"][0].pop("system_prompt")
    raw["roles"][0].update({"prompt_ref": "roles.model_default"})
    workflow = Workflow.from_config(parse_workflow_config(raw))
    runtime = FakeRuntime(lambda task: "answer")

    WorkflowExecutor(workflow, runtimes={"runtime": runtime}, verifiers={}).run(
        WorkflowInput(input_id="one", problem="2 + 2")
    )

    task = runtime.batches[0][0]
    assert task.system == ""
    assert task.prompt == "2 + 2"
    assert task.metadata["prompt_ref"] == "roles.model_default"
    assert task.metadata["prompt_version"] == 1
    assert task.metadata["prompt_digest"] == prompt_digest("", "2 + 2")


def test_selected_replica_preserves_identity_and_abstention_before_global_voting() -> None:
    raw = {
        **_branching_config(),
        "ensemble": {"replicas": 3, "strategy": "majority_vote"},
    }
    runtime = FakeRuntime(lambda _task: "")
    verifier = FakeVerifier(lambda _request: "pass")
    result = WorkflowExecutor(
        Workflow.from_config(parse_workflow_config(raw)),
        runtimes={"runtime": runtime},
        verifiers={"judge": verifier},
        stop_condition=lambda: True,
        branch_index=2,
    ).run(WorkflowInput(input_id="isolated", problem="P"))

    assert result.status == "incomplete"
    assert result.selected_branch_index == 2
    assert isinstance(result.output, AgentResult)
    assert result.output.final_text == ""
    assert result.trajectory_refs == ("isolated:branch-2:propose:iteration-1",)
    assert runtime.batches[0][0].metadata["branch_index"] == 2
    assert runtime.batches[0][0].sample_id == 2
    assert len(runtime.batches) == 1
    assert not verifier.batches


@pytest.mark.parametrize("branch_index", [-1, 2, True, "1"])
def test_invalid_replica_is_rejected_before_running(branch_index: object) -> None:
    raw = {**_branching_config(), "ensemble": {"replicas": 2, "strategy": "first"}}
    runtime = FakeRuntime(lambda task: task.prompt)
    verifier = FakeVerifier(lambda _request: "pass")
    with pytest.raises(ValueError, match="existing Workflow replica"):
        WorkflowExecutor(
            Workflow.from_config(parse_workflow_config(raw)),
            runtimes={"runtime": runtime},
            verifiers={"judge": verifier},
            branch_index=branch_index,
        )
    assert not runtime.batches


def test_bounded_revise_loop_uses_fallback_after_budget() -> None:
    raw = {
        "version": 1,
        "name": "revise",
        "roles": [
            {"id": "solver", "target": "runtime", "system_prompt": "solve"},
            {
                "id": "judge",
                "target": "judge",
                "system_prompt": "judge",
                "input_template": "{problem}:{candidate}",
                "output_format": "json",
            },
        ],
        "steps": [
            {"id": "propose", "kind": "agent", "role": "solver"},
            {"id": "verify", "kind": "verifier", "role": "judge"},
            {
                "id": "revise",
                "kind": "agent",
                "role": "solver",
                "input_template": "{candidate}:{feedback}",
            },
            {
                "id": "final",
                "kind": "agent",
                "role": "solver",
                "input_template": "{candidate}",
                "output": True,
            },
        ],
        "entry_step": "propose",
        "transitions": [
            {"source": "propose", "target": "verify"},
            {"source": "verify", "target": "final", "condition": "passed"},
            {
                "source": "verify",
                "target": "revise",
                "condition": "not_passed",
                "max_iterations": 2,
            },
            {"source": "verify", "target": "final", "condition": "not_passed"},
            {"source": "revise", "target": "verify"},
        ],
    }
    runtime = FakeRuntime(lambda task: f"answer:{task.prompt}")
    verifier = FakeVerifier(lambda _request: "fail")
    executor = WorkflowExecutor(
        Workflow.from_config(parse_workflow_config(raw)),
        runtimes={"runtime": runtime},
        verifiers={"judge": verifier},
    )

    result = executor.run(WorkflowInput(input_id="loop", problem="problem"))

    counts = Counter(step.step_id for step in result.steps)
    assert counts == {"propose": 1, "verify": 3, "revise": 2, "final": 1}
    assert [step.iteration for step in result.steps if step.step_id == "verify"] == [1, 2, 3]
    assert result.status == "completed"


def test_explicit_empty_step_template_is_not_replaced_by_a_default() -> None:
    raw = _single_agent_config("answer")
    raw["roles"][0].update({"input_template": "role:{problem}"})
    raw["steps"][0].update({"input_template": ""})
    runtime = FakeRuntime(lambda task: f"prompt={task.prompt!r}")

    result = WorkflowExecutor(
        Workflow.from_config(parse_workflow_config(raw)),
        runtimes={"runtime": runtime},
        verifiers={},
    ).run(WorkflowInput(input_id="empty", problem="must not leak"))

    assert runtime.batches[0][0].prompt == ""
    assert isinstance(result.output, AgentResult)
    assert result.output.final_text == "prompt=''"


def test_verifier_target_routes_to_configured_implementation() -> None:
    raw = _branching_config()
    raw["roles"][1]["target"] = "lean"  # type: ignore[index]
    workflow = Workflow.from_config(parse_workflow_config(raw))
    runtime = FakeRuntime(lambda task: task.prompt)
    unused = FakeVerifier(lambda _request: "fail")
    lean = FakeVerifier(lambda _request: "pass")

    result = WorkflowExecutor(
        workflow,
        runtimes={"runtime": runtime},
        verifiers={"judge": unused, "lean": lean},
    ).run(WorkflowInput(input_id="route", problem="P"))

    assert not unused.batches
    assert len(lean.batches) == 1
    assert [step.step_id for step in result.steps] == ["propose", "verify", "accepted"]


def test_generic_verifier_step_interchanges_agent_and_lean4_implementations() -> None:
    raw = _branching_config()
    raw["roles"][1]["model"] = "test-judge-model"  # type: ignore[index]
    workflow = Workflow.from_config(parse_workflow_config(raw))
    role = workflow.get_role("judge")
    assert role.input_template is not None
    assert role.model is not None
    assert role.output_format is not None

    agent_runtime = FakeRuntime(lambda _task: '{"verdict":"pass","feedback":"agent accepted"}')
    agent_verifier = AgentVerifier(
        agent_runtime,
        AgentVerifierConfig(
            system_prompt=role.system_prompt,
            input_template=role.input_template,
            role=role.id,
            model=role.model,
            tools=role.tools,
            output_format=role.output_format,
        ),
    )

    class RecordingLeanRunner:
        def __init__(self) -> None:
            self.sources: list[str] = []

        def run(self, source: str) -> Lean4RunResult:
            self.sources.append(source)
            return Lean4RunResult(0, stdout="accepted")

    lean_runner = RecordingLeanRunner()
    lean_verifier = Lean4Verifier(lean_runner, checker_id="test.lean4")
    workflow_input = WorkflowInput(input_id="swap", problem="theorem swap : True := {{proof}}")

    def execute_with(verifier: Verifier):
        runtime = FakeRuntime(lambda task: f"{task.system}:{task.prompt}")
        return WorkflowExecutor(
            workflow,
            runtimes={"runtime": runtime},
            verifiers={"judge": verifier},
        ).run(workflow_input)

    agent_result = execute_with(agent_verifier)
    lean_result = execute_with(lean_verifier)
    agent_judgment = next(step.output for step in agent_result.steps if step.step_id == "verify")
    lean_judgment = next(step.output for step in lean_result.steps if step.step_id == "verify")

    expected_request_id = "swap:branch-0:verify:iteration-1"
    assert type(agent_judgment) is type(lean_judgment) is VerificationResult
    assert agent_judgment.request_id == lean_judgment.request_id == expected_request_id
    assert agent_judgment.verdict == lean_judgment.verdict == "pass"
    expected_candidate_ref = "swap:branch-0:propose:iteration-1"
    assert agent_judgment.candidate_ref == lean_judgment.candidate_ref == expected_candidate_ref
    assert agent_judgment.candidate_sha256 == lean_judgment.candidate_sha256
    assert [step.step_id for step in agent_result.steps] == ["propose", "verify", "accepted"]
    assert [step.step_id for step in lean_result.steps] == ["propose", "verify", "accepted"]
    assert agent_runtime.batches[0][0].task_id == expected_request_id
    assert agent_judgment.agent_result is not None
    assert agent_judgment.agent_result.task_id == expected_request_id
    assert lean_judgment.agent_result is None
    expected_candidate = f"propose:{workflow_input.problem}"
    assert len(lean_runner.sources) == 1
    assert expected_candidate in lean_runner.sources[0]
    assert agent_runtime.batches[0][0].prompt == (f"{workflow_input.problem}\n{expected_candidate}")


def test_ensemble_selection_is_stable_and_preserves_branch_steps() -> None:
    raw = _single_agent_config("answer")
    raw["steps"][0].update({"input_template": "{problem}:{branch_index}"})
    raw["ensemble"] = {"replicas": 3, "strategy": "majority_vote"}
    runtime = FakeRuntime(lambda task: "A" if task.metadata["branch_index"] in (0, 2) else "B")
    result = WorkflowExecutor(
        Workflow.from_config(parse_workflow_config(raw)),
        runtimes={"runtime": runtime},
        verifiers={},
    ).run(WorkflowInput(input_id="ensemble-input", problem="P"))

    assert isinstance(result.output, AgentResult)
    assert result.output.final_text == "A"
    assert result.selected_branch_index == 0
    assert [step.branch_index for step in result.steps] == [0, 1, 2]
    assert len(runtime.batches) == 1
    assert len(runtime.batches[0]) == 3


def test_diverged_branches_keep_their_own_outputs_and_their_own_step_groups() -> None:
    """Once branches route differently, each output must return to its own branch.

    A scheduling round matches a group's outputs back to its slots by
    ``(input_index, branch_index)``. This is the case where that matters: branch 0
    is at ``accepted`` while branch 1 is at ``repaired``, so two groups run in the
    same round and a mismatched key would splice one branch's answer into the
    other's history rather than failing.

    It also pins the current batching contract: two slots of the same input, at
    different steps, on the same runtime, are two separate ``run_batch`` calls.
    """

    raw = {**_branching_config(), "ensemble": {"replicas": 2, "strategy": "first"}}
    runtime = FakeRuntime(lambda task: f"{task.system}:{task.metadata['branch_index']}")
    verifier = FakeVerifier(
        lambda request: "pass" if request.metadata["branch_index"] == 0 else "fail"
    )

    result = WorkflowExecutor(
        Workflow.from_config(parse_workflow_config(raw)),
        runtimes={"runtime": runtime},
        verifiers={"judge": verifier},
    ).run(WorkflowInput(input_id="diverging", problem="P"))

    by_branch: dict[int, list[str]] = {0: [], 1: []}
    for step in result.steps:
        by_branch[step.branch_index].append(step.step_id)
    assert by_branch[0] == ["propose", "verify", "accepted"]
    assert by_branch[1] == ["propose", "verify", "repaired", "accepted"]
    assert all(
        step.output.final_text.endswith(f":{step.branch_index}")
        for step in result.steps
        if isinstance(step.output, AgentResult)
    )
    # Round 3 splits: `accepted` for branch 0 and `repaired` for branch 1 reach the
    # same runtime as two calls, because the group key includes the step id.
    branch_groups = [
        sorted(task.metadata["branch_index"] for task in batch) for batch in runtime.batches
    ]
    assert branch_groups == [[0, 1], [0], [1], [1]]


def test_agent_ensemble_votes_on_declared_answer_and_empty_answers_abstain() -> None:
    raw = _single_agent_config("answer")
    raw["steps"][0].update({"input_template": "{branch_index}"})
    raw["ensemble"] = {
        "replicas": 3,
        "strategy": "majority_vote",
        "selection_key": "declared_answer",
    }
    outputs = {
        0: "wrong reasoning\nFinal answer: 7",
        1: "method A\nFinal answer: 42",
        2: "method B\nThe final answer is 42.0",
    }
    runtime = FakeRuntime(lambda task: outputs[task.sample_id])
    result = WorkflowExecutor(
        Workflow.from_config(parse_workflow_config(raw)),
        runtimes={"runtime": runtime},
        verifiers={},
    ).run(WorkflowInput(input_id="vote-answer", problem="P"))

    assert isinstance(result.output, AgentResult)
    assert result.output.final_text == outputs[1]
    assert result.selected_branch_index == 1
    assert [task.branch_id for task in runtime.batches[0]] == [
        "branch-0",
        "branch-1",
        "branch-2",
    ]
    assert [task.round_index for task in runtime.batches[0]] == [0, 0, 0]
    assert [task.sample_id for task in runtime.batches[0]] == [0, 1, 2]
    assert len({task.routing_key for task in runtime.batches[0]}) == 1

    empty_runtime = FakeRuntime(
        lambda task: (
            "Final answer: valid"
            if task.sample_id == 2
            else (r"\boxed{}" if task.sample_id == 0 else "Final answer: ***")
        )
    )
    empty_result = WorkflowExecutor(
        Workflow.from_config(parse_workflow_config(raw)),
        runtimes={"runtime": empty_runtime},
        verifiers={},
    ).run(WorkflowInput(input_id="vote-empty", problem="P"))
    assert isinstance(empty_result.output, AgentResult)
    assert empty_result.output.final_text == "Final answer: valid"
    assert empty_result.selected_branch_index == 2

    all_empty = WorkflowExecutor(
        Workflow.from_config(parse_workflow_config(raw)),
        runtimes={
            "runtime": FakeRuntime(
                lambda task: (
                    r"\boxed{}"
                    if task.sample_id == 0
                    else ("Final answer: ." if task.sample_id == 1 else "")
                )
            )
        },
        verifiers={},
    )
    with pytest.raises(WorkflowExecutionError, match="non-abstaining"):
        all_empty.run(WorkflowInput(input_id="vote-all-empty", problem="P"))


def test_terminal_verifier_ensemble_only_votes_on_passed_candidates() -> None:
    class BranchVerifier(Verifier):
        def verify_batch(self, requests: Sequence[VerificationRequest]) -> list[VerificationResult]:
            outcomes = {
                0: ("fail", "first rejection"),
                1: ("fail", "second rejection"),
                2: ("pass", "accepted"),
            }
            return [
                VerificationResult(
                    request_id=request.request_id,
                    verdict=outcomes[request.metadata["branch_index"]][0],
                    candidate=request.candidate,
                    candidate_ref=request.candidate_ref,
                    feedback=outcomes[request.metadata["branch_index"]][1],
                )
                for request in requests
            ]

    raw = {
        "version": 1,
        "name": "verifier_ensemble",
        "ensemble": {
            "replicas": 3,
            "strategy": "majority_vote",
            "selection_key": "declared_answer",
        },
        "roles": [
            {"id": "solver", "target": "solver", "system_prompt": "solve"},
            {
                "id": "judge",
                "target": "judge",
                "system_prompt": "judge",
                "input_template": "{problem}\n{candidate}",
                "output_format": "json",
            },
        ],
        "steps": [
            {"id": "solve", "kind": "agent", "role": "solver"},
            {"id": "verify", "kind": "verifier", "role": "judge", "output": True},
        ],
        "entry_step": "solve",
        "transitions": [{"source": "solve", "target": "verify"}],
    }
    candidates = {
        0: "Rejected reasoning 1. Final answer: WRONG",
        1: "Unverified reasoning. Final answer: WRONG",
        2: "Accepted reasoning. Final answer: RIGHT",
    }
    result = WorkflowExecutor(
        Workflow.from_config(parse_workflow_config(raw)),
        runtimes={"solver": FakeRuntime(lambda task: candidates[task.sample_id])},
        verifiers={"judge": BranchVerifier()},
    ).run(WorkflowInput(input_id="vote", problem="P"))

    assert isinstance(result.output, VerificationResult)
    assert result.output.verdict == "pass"
    assert result.output.feedback == "accepted"
    assert result.output.candidate == candidates[2]
    assert result.selected_branch_index == 2


def test_terminal_verifier_ensemble_fails_when_every_judgment_abstains() -> None:
    class RejectingVerifier(Verifier):
        def verify_batch(self, requests: Sequence[VerificationRequest]) -> list[VerificationResult]:
            return [
                VerificationResult(
                    request_id=request.request_id,
                    verdict="fail" if index == 0 else "inconclusive",
                    candidate=request.candidate,
                    candidate_ref=request.candidate_ref,
                )
                for index, request in enumerate(requests)
            ]

    raw = {
        "version": 1,
        "name": "verifier_abstention",
        "ensemble": {
            "replicas": 2,
            "strategy": "majority_vote",
            "selection_key": "declared_answer",
        },
        "roles": [
            {"id": "solver", "target": "solver", "system_prompt": "solve"},
            {"id": "judge", "target": "judge", "system_prompt": "judge"},
        ],
        "steps": [
            {"id": "solve", "kind": "agent", "role": "solver"},
            {"id": "verify", "kind": "verifier", "role": "judge", "output": True},
        ],
        "entry_step": "solve",
        "transitions": [{"source": "solve", "target": "verify"}],
    }
    executor = WorkflowExecutor(
        Workflow.from_config(parse_workflow_config(raw)),
        runtimes={"solver": FakeRuntime(lambda task: f"Final answer: {task.sample_id}")},
        verifiers={"judge": RejectingVerifier()},
    )

    with pytest.raises(WorkflowExecutionError, match="non-abstaining"):
        executor.run(WorkflowInput(input_id="all-rejected", problem="P"))


def test_executor_rejects_runtime_reordering() -> None:
    class ReorderingRuntime(FakeRuntime):
        def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
            return list(reversed(super().run_batch(tasks)))

    raw = _single_agent_config("answer")
    executor = WorkflowExecutor(
        Workflow.from_config(parse_workflow_config(raw)),
        runtimes={"runtime": ReorderingRuntime(lambda task: task.prompt)},
        verifiers={},
    )

    with pytest.raises(WorkflowExecutionError, match="changed task identity"):
        executor.run_batch(
            [
                WorkflowInput(input_id="a", problem="A"),
                WorkflowInput(input_id="b", problem="B"),
            ]
        )


def test_task_payload_reaches_runtime_dedicated_field_but_not_prompt_or_result() -> None:
    raw = _single_agent_config("answer")
    raw["roles"][0].update({"input_template": "{problem}\npublic={metadata}"})
    runtime = FakeRuntime(lambda task: task.prompt)
    executor = WorkflowExecutor(
        Workflow.from_config(parse_workflow_config(raw)),
        runtimes={"runtime": runtime},
        verifiers={},
    )

    result = executor.run(
        WorkflowInput(
            input_id="robot-one",
            problem="pick up the cup",
            metadata={"source": "public"},
            task_payload={"scene_seed": 42},
        )
    )

    task = runtime.batches[0][0]
    assert "scene_seed" not in task.prompt
    assert task.task_payload == {"scene_seed": 42}
    assert "task_payload" not in task.metadata
    assert task.metadata["source"] == "public"
    assert isinstance(result.output, AgentResult)
    assert "task_payload" not in result.output.metadata
    assert "scene_seed" not in result.output.metadata


def test_task_payload_does_not_reach_verifier_request() -> None:
    raw = {
        "version": 1,
        "name": "private-payload-verification",
        "roles": [
            {"id": "solver", "target": "runtime", "system_prompt": "solve"},
            {
                "id": "judge",
                "target": "judge",
                "system_prompt": "judge",
                "input_template": "{problem}\n{candidate}",
                "output_format": "json",
            },
        ],
        "steps": [
            {"id": "solve", "kind": "agent", "role": "solver"},
            {"id": "verify", "kind": "verifier", "role": "judge", "output": True},
        ],
        "entry_step": "solve",
        "transitions": [{"source": "solve", "target": "verify"}],
    }
    runtime = FakeRuntime(lambda _task: "public candidate")
    verifier = FakeVerifier(lambda _request: "pass")
    executor = WorkflowExecutor(
        Workflow.from_config(parse_workflow_config(raw)),
        runtimes={"runtime": runtime},
        verifiers={"judge": verifier},
    )

    executor.run(
        WorkflowInput(
            input_id="private-one",
            problem="public problem",
            task_payload={"answer": "PRIVATE-VERIFIER-CANARY"},
        )
    )

    request = verifier.batches[0][0]
    assert "PRIVATE-VERIFIER-CANARY" not in repr(request)
    assert "task_payload" not in request.metadata


def test_workflow_result_retains_agent_and_verifier_trajectory_ids() -> None:
    class ProvenanceVerifier(FakeVerifier):
        def verify_batch(self, requests: Sequence[VerificationRequest]) -> list[VerificationResult]:
            self.batches.append(tuple(requests))
            return [
                VerificationResult(
                    request_id=request.request_id,
                    verdict="pass",
                    candidate=request.candidate,
                    candidate_ref=request.candidate_ref,
                    agent_result=AgentResult(
                        task_id=request.request_id,
                        final_text='{"verdict":"pass"}',
                    ),
                )
                for request in requests
            ]

    workflow = Workflow.from_config(parse_workflow_config(_branching_config()))
    runtime = FakeRuntime(lambda task: task.prompt)
    result = WorkflowExecutor(
        workflow,
        runtimes={"runtime": runtime},
        verifiers={"judge": ProvenanceVerifier(lambda _request: "pass")},
    ).run(WorkflowInput(input_id="trace", problem="P"))

    assert result.trajectory_refs == tuple(dict.fromkeys(result.trajectory_refs))
    assert len(result.trajectory_refs) == 3
    assert any(":verify:" in task_id for task_id in result.trajectory_refs)


def test_memory_completion_hook_must_return_bool() -> None:
    class InvalidCompletionMemory(FakeMemory):
        def is_complete(self, *_args: object, **_kwargs: object) -> str:
            return "yes"

    executor = WorkflowExecutor(
        Workflow.from_config(parse_workflow_config(_branching_config())),
        runtimes={"runtime": FakeRuntime(lambda _task: "answer")},
        verifiers={"judge": FakeVerifier(lambda _request: "pass")},
        memory=InvalidCompletionMemory(),  # type: ignore[arg-type]
    )

    with pytest.raises(WorkflowExecutionError, match="is_complete.*bool"):
        executor.run(WorkflowInput(input_id="one", problem="problem"))


def test_memory_resume_cannot_change_configured_execution_identity() -> None:
    class MismatchedResumeMemory:
        def resume_steps(
            self,
            *_args: object,
            **_kwargs: object,
        ) -> tuple[WorkflowResumeStep, ...]:
            return (
                WorkflowResumeStep(
                    step_id="solve",
                    iteration=1,
                    output=AgentResult(task_id="different", final_text="invented"),
                ),
            )

        def provenance_steps(self, *_args: object, **_kwargs: object) -> tuple[()]:
            return ()

    raw = _single_agent_config("solve")
    workflow = Workflow.from_config(parse_workflow_config(raw))
    executor = WorkflowExecutor(
        workflow,
        runtimes={"runtime": FakeRuntime(lambda _task: "answer")},
        verifiers={},
        memory=MismatchedResumeMemory(),  # type: ignore[arg-type]
    )

    with pytest.raises(WorkflowExecutionError, match="output identity"):
        executor.run(WorkflowInput(input_id="one", problem="problem"))


def test_memory_finalizer_cannot_invent_an_output_outside_workflow_history() -> None:
    class InventingMemory(FakeMemory):
        def finalize_output(self, *_args: object, **_kwargs: object) -> AgentResult:
            return AgentResult(task_id="unrelated", final_text="invented")

    raw = _single_agent_config("solve")
    workflow = Workflow.from_config(parse_workflow_config(raw))
    executor = WorkflowExecutor(
        workflow,
        runtimes={"runtime": FakeRuntime(lambda _task: "answer")},
        verifiers={},
        memory=InventingMemory(),  # type: ignore[arg-type]
    )

    with pytest.raises(WorkflowExecutionError, match="does not match Workflow history"):
        executor.run(WorkflowInput(input_id="one", problem="problem"))


def test_memory_provenance_cannot_impersonate_a_configured_step() -> None:
    class ImpersonatingMemory(FakeMemory):
        def provenance_steps(
            self,
            workflow_input: WorkflowInput,
            *,
            branch_index: int,
        ) -> tuple[StepResult, ...]:
            return (
                StepResult(
                    input_id=workflow_input.input_id,
                    step_id="solve",
                    role="solver",
                    iteration=2,
                    branch_index=branch_index,
                    output=AgentResult(task_id="invented", final_text="invented"),
                ),
            )

    raw = _single_agent_config("solve")
    workflow = Workflow.from_config(parse_workflow_config(raw))
    executor = WorkflowExecutor(
        workflow,
        runtimes={"runtime": FakeRuntime(lambda _task: "answer")},
        verifiers={},
        memory=ImpersonatingMemory(),  # type: ignore[arg-type]
    )

    with pytest.raises(WorkflowExecutionError, match="must not impersonate"):
        executor.run(WorkflowInput(input_id="one", problem="problem"))


def test_file_submission_champion_survives_workspace_revision(tmp_path) -> None:
    import hashlib

    from alphaapollo.reasoning.agents.external import FakeExternalSession
    from alphaapollo.reasoning.agents.external_agent_runtime import ExternalAgentRuntime

    sources = ["int main() { return 0; }\n", "int main() { return 1; }\n"]
    written = []

    class WritingSession(FakeExternalSession):
        def run(self, task, *, workspace):
            if written:
                assert (workspace / "solution.cpp").read_text() == sources[0]
            (workspace / "solution.cpp").write_text(sources[len(written)])
            written.append(workspace)
            return super().run(task, workspace=workspace)

    class SelectingVerifier(FakeVerifier):
        def __init__(self):
            super().__init__(lambda request: "pass")
            self.first_ref = None

        def select_candidate_ref(self, request):
            if request.metadata["workflow_step_id"] == "finish":
                return self.first_ref
            self.first_ref = request.candidate_ref
            return request.candidate_ref

    raw = {
        "version": 1,
        "name": "file_submission",
        "roles": [
            {"id": "solver", "target": "runtime", "system_prompt": "Write solution.cpp."},
            {"id": "judge", "target": "judge"},
        ],
        "steps": [
            {"id": "propose", "kind": "agent", "role": "solver"},
            {"id": "evaluate", "kind": "verifier", "role": "judge"},
            {"id": "revise", "kind": "agent", "role": "solver"},
            {"id": "finish", "kind": "verifier", "role": "judge", "output": True},
        ],
        "entry_step": "propose",
        "transitions": [
            {"source": "propose", "target": "evaluate"},
            {"source": "evaluate", "target": "revise"},
            {"source": "revise", "target": "finish"},
        ],
    }
    runtime = ExternalAgentRuntime(
        lambda: WritingSession(answer="Done."),
        agent="fake",
        model="test",
        workspace_root=tmp_path,
        reuse_workspace=True,
        candidate_file="solution.cpp",
    )
    verifier = SelectingVerifier()
    try:
        result = WorkflowExecutor(
            Workflow.from_config(parse_workflow_config(raw)),
            runtimes={"runtime": runtime},
            verifiers={"judge": verifier},
        ).run(WorkflowInput(input_id="file", problem="P"))
        assert result.output.candidate == sources[0]
        for batch in verifier.batches:
            assert batch[0].candidate == sources[0]
            assert (
                batch[0].metadata["candidate_artifact"]["sha256"]
                == hashlib.sha256(sources[0].encode()).hexdigest()
            )
    finally:
        runtime.close()
    assert written[0] == written[1]
