"""MathMemory candidate lifecycle and canonical-result selection."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest

import alphaapollo.workflows.memory.math as math_memory
from alphaapollo.reasoning.agents import AgentResult, AgentRuntime, AgentTask, AgentTurn
from alphaapollo.reasoning.agents.model import (
    GenerationRequest,
    GenerationResponse,
    SamplingOptions,
)
from alphaapollo.records.workflow import WorkflowInput
from alphaapollo.tool_execution.environments.base import (
    EnvironmentInitResult,
    EnvironmentTransition,
)
from alphaapollo.workflows.config import MemoryConfig, parse_workflow_config
from alphaapollo.workflows.executor import WorkflowExecutor
from alphaapollo.workflows.memory.math import MathMemorySession
from alphaapollo.workflows.plans import WorkflowPlan as Workflow


@dataclass
class FakeProgram:
    id: str
    solution: str
    language: str = "python"
    metrics: dict[str, object] = field(default_factory=dict)
    iteration_found: int = 0
    parent_id: str | None = None
    other_context_ids: list[str] | None = None
    parent_info: tuple[str, str] | None = None
    context_info: list[tuple[str, str]] | None = None
    metadata: dict[str, object] = field(default_factory=dict)
    artifacts: dict[str, object] = field(default_factory=dict)
    prompts: dict[str, object] | None = None
    generation: int = 0


class FakeDatabase:
    def __init__(self, search_name: str) -> None:
        self.search_name = search_name
        self.programs: dict[str, FakeProgram] = {}
        self.added: list[tuple[FakeProgram, int | None, str | None, int | None]] = []
        self.saved: list[int] = []
        self.sample_calls = 0

    def add(
        self,
        program: FakeProgram,
        iteration: int | None = None,
        parent_id: str | None = None,
        target_island: int | None = None,
        **_kwargs: object,
    ) -> str:
        self.programs[program.id] = program
        self.added.append((program, iteration, parent_id, target_island))
        return program.id

    def sample(self, num_context_programs: int = 4, **_kwargs: object):
        self.sample_calls += 1
        ranked = sorted(
            self.programs.values(),
            key=lambda program: float(program.metrics["combined_score"]),
            reverse=True,
        )
        parent = ranked[0]
        contexts = [program for program in ranked[1:] if program.id != parent.id]
        return {"explore deliberately": parent}, {"supporting": contexts[:num_context_programs]}

    def get_best_program(self) -> FakeProgram | None:
        if not self.programs:
            return None
        return max(
            self.programs.values(),
            key=lambda program: float(program.metrics["combined_score"]),
        )

    def save(self, path: str | None = None, iteration: int = 0) -> None:
        del path
        self.saved.append(iteration)


class FakeAdaDatabase(FakeDatabase):
    def __init__(self, search_name: str) -> None:
        super().__init__(search_name)
        self.num_islands = 2
        self.end_calls: list[int] = []
        self.use_paradigm_breakthrough = True
        self.paradigm_uses = 0

    def get_island_size(self, island_idx: int) -> int:
        if island_idx == 0:
            return sum(
                1
                for program in self.programs.values()
                if "seeded_to_island" not in program.metadata
            )
        return sum(
            1
            for program in self.programs.values()
            if program.metadata.get("seeded_to_island") == island_idx
        )

    def is_paradigm_stagnating(self) -> bool:
        return False

    def has_active_paradigm(self) -> bool:
        return True

    def get_current_paradigm(self) -> dict[str, str]:
        return {"name": "new geometry", "description": "change the construction family"}

    def use_paradigm(self) -> None:
        self.paradigm_uses += 1

    def get_children(self, parent_id: str, limit: int = 5) -> list[FakeProgram]:
        return [program for program in self.programs.values() if program.parent_id == parent_id][
            :limit
        ]

    def end_iteration(self, iteration: int) -> None:
        self.end_calls.append(iteration)


class RejectingFakeDatabase(FakeDatabase):
    def add(
        self,
        program: FakeProgram,
        iteration: int | None = None,
        parent_id: str | None = None,
        target_island: int | None = None,
        **_kwargs: object,
    ) -> str:
        if self.programs:
            self.added.append((program, iteration, parent_id, target_island))
            return program.id
        return super().add(
            program,
            iteration=iteration,
            parent_id=parent_id,
            target_island=target_island,
        )


class StagnatingFakeAdaDatabase(FakeAdaDatabase):
    def __init__(self) -> None:
        super().__init__("adaevolve")
        self.paradigms: list[dict[str, str]] = []

    def is_paradigm_stagnating(self) -> bool:
        return True

    def has_active_paradigm(self) -> bool:
        return bool(self.paradigms)

    def get_program_proxy_score(self, program: FakeProgram) -> float:
        return float(program.metrics["combined_score"])

    def get_previously_tried_ideas(self) -> list[str]:
        return []

    def get_paradigm_num_to_generate(self) -> int:
        return 1

    def set_paradigms(self, paradigms: list[dict[str, str]]) -> None:
        self.paradigms = paradigms

    def get_current_paradigm(self) -> dict[str, str] | None:
        return self.paradigms[0] if self.paradigms else None


def _result(task_id: str, reward: float, *, success: bool = True) -> AgentResult:
    return _result_with_raw_response(task_id, reward, success=success)


def _result_with_raw_response(
    task_id: str,
    reward: float,
    *,
    success: bool = True,
    raw_response: str | None = None,
    changes_summary: str | None = None,
) -> AgentResult:
    executed_action = f"<program>def run_packing():\n    return {reward!r}</program>"
    final_text = executed_action if raw_response is None else raw_response
    metadata: dict[str, object] = {
        "combined_score": reward,
        "sum_radii": reward * 2.635,
        "validity": 1.0 if success else 0.0,
    }
    if changes_summary is not None:
        metadata["math_changes_summary"] = changes_summary
    transition = EnvironmentTransition(
        observation=f"score={reward}",
        reward=reward,
        done=True,
        success=success,
        response_format_valid=success,
        env_action_valid=success,
        termination_reason="success" if success else "invalid_packing",
        metadata=metadata,
        executed_action=executed_action,
    )
    return AgentResult(
        task_id=task_id,
        final_text=final_text,
        turns=(
            AgentTurn(
                index=0,
                generation_request=GenerationRequest(
                    request_id=task_id,
                    model="test-model",
                    messages=({"role": "user", "content": "test"},),
                    sampling=SamplingOptions(temperature=0.0, max_tokens=32),
                ),
                generation_response=GenerationResponse(
                    request_id=task_id,
                    content=final_text,
                    finish_reason="stop",
                ),
                environment_transition=transition,
            ),
        ),
    )


class FakeEnvironment:
    def init(self, _context: object) -> EnvironmentInitResult:
        return EnvironmentInitResult(observation="initial")

    def step(self, action: object) -> EnvironmentTransition:
        return EnvironmentTransition(
            observation="score=0.5",
            reward=0.5,
            done=True,
            success=True,
            termination_reason="success",
            metadata={
                "combined_score": 0.5,
                "sum_radii": 1.3175,
                "validity": 1.0,
            },
            executed_action=action,
        )

    def close(self) -> None:
        return None


class FakePromptBuilder:
    def build_prompt(self, current_program: object, context: object) -> dict[str, str]:
        assert isinstance(current_program, dict)
        label, program = next(iter(current_program.items()))
        return {
            "system": math_memory._CIRCLE_PACKING_SYSTEM_PROMPT,
            "user": (
                f"Official search policy parent label: {label}\n"
                f"candidate_id: {program.id}\n"
                f"{program.solution}\n"
                f"context: {context!r}\n"
                "Return SEARCH/REPLACE blocks."
            ),
        }


def _session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    workflow_name: str = "math_topk",
    database: FakeDatabase | None = None,
    budget: int = 10,
    runtime: object | None = None,
    evaluator_timeout_s: float | None = None,
) -> tuple[MathMemorySession, FakeDatabase]:
    selected = database or FakeDatabase(workflow_name.removeprefix("math_"))

    def load_database(search_name: str, _options: object, _path: Path):
        assert search_name == selected.search_name
        return selected, FakeProgram

    monkeypatch.setattr(
        "alphaapollo.workflows.memory.math._load_skydiscover_database",
        load_database,
    )
    monkeypatch.setattr(
        "alphaapollo.workflows.memory.math._load_skydiscover_prompt_builder",
        lambda *_args, **_kwargs: FakePromptBuilder(),
    )
    initial_program_path = tmp_path / "initial_program.py"
    initial_program_path.write_text(
        "def run_packing():\n    return 0.5\n",
        encoding="utf-8",
    )
    session = MathMemorySession(
        MemoryConfig(
            adapter="math",
            options={
                "candidate_budget": budget,
                "initial_program_path": str(initial_program_path),
                "num_context_programs": 4,
                "random_seed": 7,
                "retry_times": 3,
            },
        ),
        workflow_name=workflow_name,
        run_id="run-1",
        journal_path=tmp_path / "workflow-memory.jsonl",
        environment_factory=lambda _task: FakeEnvironment(),
        runtime=object() if runtime is None else runtime,
        **({} if evaluator_timeout_s is None else {"evaluator_timeout_s": evaluator_timeout_s}),
    )
    return session, selected


def test_math_memory_evaluates_initial_program_then_uses_typed_sample_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, database = _session(tmp_path, monkeypatch, budget=3)
    item = WorkflowInput(input_id="packing", problem="pack circles")

    initial_context = session.render_context(
        item,
        branch_index=0,
        step_id="evolve",
        prompt="first",
    )
    assert "initial-program" in initial_context
    assert "Return SEARCH/REPLACE blocks" in initial_context
    first = _result_with_raw_response(
        "candidate-1",
        0.8,
        changes_summary="Increase the inner-circle radii",
    )
    session.observe_output(item, branch_index=0, step_id="evolve", output=first)

    first_program = database.programs["candidate-1"]
    assert first_program.metadata["changes"] == "Increase the inner-circle radii"
    assert first_program.metadata["parent_metrics"] == {
        "combined_score": 0.5,
        "sum_radii": 1.3175,
        "validity": 1.0,
    }

    context = session.render_context(
        item,
        branch_index=0,
        step_id="evolve",
        prompt="next",
    )

    assert "explore deliberately" in context
    assert "candidate-1" in context
    assert "def run_packing" in context
    second = _result("candidate-2", 0.9)
    session.observe_output(item, branch_index=0, step_id="evolve", output=second)

    assert database.added[2][0].parent_id == "candidate-1"
    assert database.added[2][0].parent_info == ("explore deliberately", "candidate-1")


def test_math_checkpoint_path_is_isolated_by_run_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_paths: list[Path] = []
    databases: dict[Path, FakeDatabase] = {}

    def load_database(search_name: str, _options: object, path: Path):
        checkpoint_paths.append(path)
        return databases.setdefault(path, FakeDatabase(search_name)), FakeProgram

    monkeypatch.setattr(
        "alphaapollo.workflows.memory.math._load_skydiscover_database",
        load_database,
    )
    monkeypatch.setattr(
        "alphaapollo.workflows.memory.math._load_skydiscover_prompt_builder",
        lambda *_args, **_kwargs: FakePromptBuilder(),
    )
    initial_program_path = tmp_path / "initial_program.py"
    initial_program_path.write_text(
        "def run_packing():\n    return 0.5\n",
        encoding="utf-8",
    )
    config = MemoryConfig(
        adapter="math",
        options={
            "initial_program_path": str(initial_program_path),
            "candidate_budget": 1,
        },
    )
    item = WorkflowInput(input_id="packing", problem="pack circles")

    for run_id in ("first-run", "second-run", "first-run"):
        session = MathMemorySession(
            config,
            workflow_name="math_topk",
            run_id=run_id,
            journal_path=tmp_path / "workflow-memory.jsonl",
            environment_factory=lambda _task: FakeEnvironment(),
            runtime=object(),
        )
        session.render_context(
            item,
            branch_index=0,
            step_id="evolve",
            prompt="next",
        )

    assert checkpoint_paths[0] != checkpoint_paths[1]
    assert checkpoint_paths[0] == checkpoint_paths[2]


def test_math_checkpoint_resume_replays_history_and_continues_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_session, database = _session(tmp_path, monkeypatch, budget=2)
    item = WorkflowInput(input_id="packing", problem="pack circles")
    first_session.render_context(
        item,
        branch_index=0,
        step_id="seed",
        prompt="first",
    )
    first = _result("packing:branch-0:seed:iteration-1", 0.9)
    first_session.observe_output(
        item,
        branch_index=0,
        step_id="seed",
        output=first,
    )

    resumed_session = MathMemorySession(
        first_session.config,
        workflow_name="math_topk",
        run_id="run-1",
        journal_path=first_session.journal_path,
        environment_factory=lambda _task: FakeEnvironment(),
        runtime=object(),
    )
    emitted: list[AgentResult] = []

    class Runtime(AgentRuntime):
        def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
            assert [task.task_id for task in tasks] == ["packing:branch-0:final:iteration-1"]
            results = [_result(tasks[0].task_id, 0.8)]
            emitted.extend(results)
            return results

    workflow = Workflow.from_config(
        parse_workflow_config(
            {
                "version": 1,
                "name": "math_topk",
                "roles": [
                    {
                        "id": "optimizer",
                        "target": "solver",
                        "system_prompt": "write code",
                    }
                ],
                "steps": [
                    {"id": "seed", "kind": "agent", "role": "optimizer"},
                    {
                        "id": "final",
                        "kind": "agent",
                        "role": "optimizer",
                        "output": True,
                    },
                ],
                "entry_step": "seed",
                "transitions": [{"source": "seed", "target": "final"}],
            }
        )
    )

    result = WorkflowExecutor(
        workflow,
        runtimes={"solver": Runtime()},
        verifiers={},
        memory=resumed_session,
    ).run(item)

    assert len(emitted) == 1
    assert result.output is not None
    assert result.output.task_id == first.task_id
    assert result.selected_step_id == "seed"
    assert [step.step_id for step in result.steps] == [
        "initial_program",
        "seed",
        "final",
    ]
    assert result.steps[1].output == first
    assert database.saved

    completed_session = MathMemorySession(
        first_session.config,
        workflow_name="math_topk",
        run_id="run-1",
        journal_path=first_session.journal_path,
        environment_factory=lambda _task: FakeEnvironment(),
        runtime=object(),
    )

    class UnexpectedRuntime(AgentRuntime):
        def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
            raise AssertionError(f"completed checkpoint reran tasks: {tasks!r}")

    completed = WorkflowExecutor(
        workflow,
        runtimes={"solver": UnexpectedRuntime()},
        verifiers={},
        memory=completed_session,
    ).run(item)
    assert completed.output is not None
    assert completed.output.task_id == first.task_id
    assert completed.steps == result.steps
    selected = [
        json.loads(line)
        for line in first_session.journal_path.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["kind"] == "math_candidate_selected"
    ]
    assert len(selected) == 1


def test_math_checkpoint_resume_reuses_an_unobserved_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_session, database = _session(tmp_path, monkeypatch, budget=2)
    item = WorkflowInput(input_id="packing", problem="pack circles")

    first_context = first_session.render_context(
        item,
        branch_index=0,
        step_id="seed",
        prompt="first",
    )
    assert database.sample_calls == 1

    resumed_session = MathMemorySession(
        first_session.config,
        workflow_name="math_topk",
        run_id="run-1",
        journal_path=first_session.journal_path,
        environment_factory=lambda _task: FakeEnvironment(),
        runtime=object(),
    )
    with pytest.raises(RuntimeError, match="configured Workflow cursor"):
        resumed_session.render_context(
            item,
            branch_index=0,
            step_id="final",
            prompt="wrong cursor",
        )
    resumed_context = resumed_session.render_context(
        item,
        branch_index=0,
        step_id="seed",
        prompt="first",
    )

    assert resumed_context == first_context
    assert database.sample_calls == 1


def test_math_checkpoint_is_bound_to_the_full_workflow_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_session, _database = _session(tmp_path, monkeypatch, budget=2)
    first_session.render_context(
        WorkflowInput(input_id="packing", problem="pack circles"),
        branch_index=0,
        step_id="seed",
        prompt="first",
    )
    resumed_session = MathMemorySession(
        first_session.config,
        workflow_name="math_topk",
        run_id="run-1",
        journal_path=first_session.journal_path,
        environment_factory=lambda _task: FakeEnvironment(),
        runtime=object(),
    )

    with pytest.raises(RuntimeError, match="configuration binding"):
        resumed_session.render_context(
            WorkflowInput(input_id="packing", problem="a different packing task"),
            branch_index=0,
            step_id="seed",
            prompt="first",
        )


def test_math_checkpoint_resume_advances_an_interrupted_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_session, database = _session(tmp_path, monkeypatch, budget=2)
    item = WorkflowInput(input_id="packing", problem="pack circles")
    first_session.render_context(
        item,
        branch_index=0,
        step_id="evolve",
        prompt="first",
    )
    first_session.observe_output(
        item,
        branch_index=0,
        step_id="evolve",
        output=_result("packing:branch-0:evolve:iteration-1", 0.0, success=False),
    )

    resumed_session = MathMemorySession(
        first_session.config,
        workflow_name="math_topk",
        run_id="run-1",
        journal_path=first_session.journal_path,
        environment_factory=lambda _task: FakeEnvironment(),
        runtime=object(),
    )
    resumed_session.render_context(
        item,
        branch_index=0,
        step_id="evolve",
        prompt="retry",
    )

    sampled = [
        json.loads(line)
        for line in resumed_session.journal_path.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["kind"] == "math_candidate_sampled"
    ]
    assert database.sample_calls == 1
    assert sampled[-1]["candidate_index"] == 1
    assert sampled[-1]["logical_iteration"] == 1
    assert sampled[-1]["attempt_number"] == 2
    assert sampled[-1]["selection_reused"] is True


def test_math_checkpoint_fails_closed_when_database_is_ahead_of_journal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_session, _database = _session(tmp_path, monkeypatch, budget=2)
    item = WorkflowInput(input_id="packing", problem="pack circles")
    first_session.render_context(
        item,
        branch_index=0,
        step_id="seed",
        prompt="first",
    )
    first_session.observe_output(
        item,
        branch_index=0,
        step_id="seed",
        output=_result("packing:branch-0:seed:iteration-1", 0.9),
    )
    records = [
        json.loads(line)
        for line in first_session.journal_path.read_text(encoding="utf-8").splitlines()
    ]
    records = [record for record in records if record["kind"] != "math_candidate_observed"]
    first_session.journal_path.write_text(
        "".join(f"{json.dumps(record, sort_keys=True)}\n" for record in records),
        encoding="utf-8",
    )

    resumed_session = MathMemorySession(
        first_session.config,
        workflow_name="math_topk",
        run_id="run-1",
        journal_path=first_session.journal_path,
        environment_factory=lambda _task: FakeEnvironment(),
        runtime=object(),
    )

    with pytest.raises(RuntimeError, match="without canonical journal evidence"):
        resumed_session.render_context(
            item,
            branch_index=0,
            step_id="seed",
            prompt="first",
        )


def test_math_checkpoint_fails_closed_when_journal_is_ahead_of_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_session, database = _session(tmp_path, monkeypatch, budget=2)
    item = WorkflowInput(input_id="packing", problem="pack circles")
    first_session.render_context(
        item,
        branch_index=0,
        step_id="seed",
        prompt="first",
    )
    database.programs.clear()

    resumed_session = MathMemorySession(
        first_session.config,
        workflow_name="math_topk",
        run_id="run-1",
        journal_path=first_session.journal_path,
        environment_factory=lambda _task: FakeEnvironment(),
        runtime=object(),
    )

    with pytest.raises(RuntimeError, match="initial checkpoint"):
        resumed_session.render_context(
            item,
            branch_index=0,
            step_id="seed",
            prompt="first",
        )


def test_math_checkpoint_restores_a_valid_candidate_rejected_by_search_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = RejectingFakeDatabase("topk")
    first_session, _database = _session(
        tmp_path,
        monkeypatch,
        database=database,
        budget=1,
    )
    item = WorkflowInput(input_id="packing", problem="pack circles")
    first_session.render_context(
        item,
        branch_index=0,
        step_id="seed",
        prompt="first",
    )
    candidate = _result("packing:branch-0:seed:iteration-1", 0.9)
    first_session.observe_output(
        item,
        branch_index=0,
        step_id="seed",
        output=candidate,
    )

    resumed_session = MathMemorySession(
        first_session.config,
        workflow_name="math_topk",
        run_id="run-1",
        journal_path=first_session.journal_path,
        environment_factory=lambda _task: FakeEnvironment(),
        runtime=object(),
    )

    assert [step.output.task_id for step in resumed_session.resume_steps(item, branch_index=0)] == [
        candidate.task_id
    ]
    assert candidate.task_id not in database.programs


def test_invalid_solution_consumes_budget_but_does_not_enter_population(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, database = _session(tmp_path, monkeypatch, budget=2)
    item = WorkflowInput(input_id="packing", problem="pack circles")

    session.render_context(item, branch_index=0, step_id="seed", prompt="first")
    invalid = _result("invalid", 0.0, success=False)
    session.observe_output(item, branch_index=0, step_id="seed", output=invalid)
    session.render_context(item, branch_index=0, step_id="final", prompt="again")
    valid = _result("valid", 0.7)
    session.observe_output(item, branch_index=0, step_id="final", output=valid)

    assert [program.id for program, *_rest in database.added] == [
        database.added[0][0].id,
        "valid",
    ]
    assert database.sample_calls == 1
    assert (
        session.finalize_output(
            item,
            branch_index=0,
            output=valid,
        )
        is valid
    )


def test_finalization_returns_original_best_result_at_candidate_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, _database = _session(tmp_path, monkeypatch, budget=3)
    item = WorkflowInput(input_id="packing", problem="pack circles")
    results = [_result("one", 0.6), _result("two", 1.1), _result("three", 0.9)]

    session.render_context(item, branch_index=0, step_id="seed", prompt="first")
    session.observe_output(item, branch_index=0, step_id="seed", output=results[0])

    for result in results[1:]:
        session.render_context(item, branch_index=0, step_id="evolve", prompt="next")
        session.observe_output(item, branch_index=0, step_id="evolve", output=result)

    assert session.finalize_output(item, branch_index=0, output=results[-1]) is results[1]
    with pytest.raises(RuntimeError, match="budget of 3"):
        session.render_context(item, branch_index=0, step_id="extra", prompt="too many")


def test_adaevolve_runs_island_paradigm_and_end_iteration_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = FakeAdaDatabase("adaevolve")
    session, _ = _session(
        tmp_path,
        monkeypatch,
        workflow_name="math_adaevolve",
        database=database,
        budget=2,
    )
    item = WorkflowInput(input_id="packing", problem="pack circles")

    session.render_context(item, branch_index=0, step_id="seed", prompt="first")
    first = _result("candidate-1", 0.8)
    session.observe_output(item, branch_index=0, step_id="seed", output=first)
    context = session.render_context(item, branch_index=0, step_id="final", prompt="next")
    second = _result("candidate-2", 0.9)
    session.observe_output(item, branch_index=0, step_id="final", output=second)

    assert [target for _program, _iteration, _parent, target in database.added].count(1) == 1
    assert database.paradigm_uses == 2
    assert "new geometry" in context
    assert database.end_calls == [1, 2]


@pytest.mark.parametrize("timeout_s", [None, 30, 2.5])
def test_adaevolve_stagnation_generates_and_journals_paradigm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timeout_s: float | None,
) -> None:
    database = StagnatingFakeAdaDatabase()

    class Runtime:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def generate_auxiliary(self, **kwargs: object) -> object:
            self.calls.append(dict(kwargs))
            return SimpleNamespace(
                content='{"paradigms": [{"name": "new geometry"}]}',
                usage={"total_tokens": 12},
                backend_metadata={"backend": "fake"},
            )

    class ParadigmGenerator:
        def __init__(self, *, llm_pool: object, **_kwargs: object) -> None:
            assert _kwargs["eval_timeout"] == (600.0 if timeout_s is None else timeout_s)
            self.llm_pool = llm_pool

        async def generate(self, **_kwargs: object) -> list[dict[str, str]]:
            response = await self.llm_pool.generate(  # type: ignore[attr-defined]
                "paradigm system",
                [{"role": "user", "content": "find a new construction family"}],
                response_format={"type": "json_object"},
            )
            assert response.text.startswith('{"paradigms"')
            return [{"name": "new geometry", "description": "change the family"}]

    runtime = Runtime()
    monkeypatch.setattr(
        math_memory,
        "_load_ada_paradigm_generator",
        lambda: ParadigmGenerator,
    )
    session, _ = _session(
        tmp_path,
        monkeypatch,
        workflow_name="math_adaevolve",
        database=database,
        budget=1,
        runtime=runtime,
        evaluator_timeout_s=timeout_s,
    )

    context = session.render_context(
        WorkflowInput(input_id="packing", problem="pack circles"),
        branch_index=0,
        step_id="final",
        prompt="improve",
    )

    assert len(runtime.calls) == 1
    assert runtime.calls[0]["response_format"] == {"type": "json_object"}
    assert database.paradigms == [{"name": "new geometry", "description": "change the family"}]
    assert "new geometry" in context
    kinds = [
        json.loads(line)["kind"]
        for line in session.journal_path.read_text(encoding="utf-8").splitlines()
    ]
    assert "math_ada_paradigm_generation" in kinds
    assert "math_ada_paradigms_set" in kinds


def test_search_state_is_isolated_by_input_and_branch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    databases: list[FakeDatabase] = []

    def load_database(search_name: str, _options: object, _path: Path):
        database = FakeDatabase(search_name)
        databases.append(database)
        return database, FakeProgram

    monkeypatch.setattr(
        "alphaapollo.workflows.memory.math._load_skydiscover_database",
        load_database,
    )
    monkeypatch.setattr(
        "alphaapollo.workflows.memory.math._load_skydiscover_prompt_builder",
        lambda *_args, **_kwargs: FakePromptBuilder(),
    )
    initial_program_path = tmp_path / "initial_program.py"
    initial_program_path.write_text(
        "def run_packing():\n    return 0.5\n",
        encoding="utf-8",
    )
    session = MathMemorySession(
        MemoryConfig(
            adapter="math",
            options={
                "candidate_budget": 1,
                "initial_program_path": str(initial_program_path),
            },
        ),
        workflow_name="math_topk",
        run_id="run-1",
        journal_path=tmp_path / "workflow-memory.jsonl",
        environment_factory=lambda _task: FakeEnvironment(),
        runtime=object(),
    )

    for input_id, branch_index in (("a", 0), ("a", 1), ("b", 0)):
        item = WorkflowInput(input_id=input_id, problem="pack circles")
        session.render_context(item, branch_index=branch_index, step_id="final", prompt="one")
        session.observe_output(
            item,
            branch_index=branch_index,
            step_id="final",
            output=_result(f"{input_id}-{branch_index}", 0.5),
        )

    assert len(databases) == 3
    assert [len(database.programs) for database in databases] == [2, 2, 2]


def test_executor_stops_when_math_candidate_budget_is_reached(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, _database = _session(tmp_path, monkeypatch, budget=1)
    emitted: list[AgentResult] = []

    class Runtime(AgentRuntime):
        def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
            results = [
                _result_with_raw_response(
                    task.task_id,
                    1.2,
                    raw_response=("<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE"),
                )
                for task in tasks
            ]
            emitted.extend(results)
            return results

    workflow = Workflow.from_config(
        parse_workflow_config(
            {
                "version": 1,
                "name": "math_topk",
                "roles": [{"id": "solver", "target": "solver", "system_prompt": "write code"}],
                "steps": [
                    {"id": "seed", "kind": "agent", "role": "solver"},
                    {
                        "id": "final",
                        "kind": "agent",
                        "role": "solver",
                        "output": True,
                    },
                ],
                "entry_step": "seed",
                "transitions": [{"source": "seed", "target": "final"}],
            }
        )
    )

    result = WorkflowExecutor(
        workflow,
        runtimes={"solver": Runtime()},
        verifiers={},
        memory=session,
    ).run(WorkflowInput(input_id="packing", problem="pack circles"))

    assert len(emitted) == 1
    assert result.output is not None
    assert result.output.task_id == emitted[0].task_id
    assert result.selected_step_id == "seed"
    assert [step.step_id for step in result.steps] == ["initial_program", "seed"]
    selected = [
        json.loads(line)
        for line in session.journal_path.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["kind"] == "math_candidate_selected"
    ]
    assert selected[0]["evaluated_candidates"] == 1
    assert selected[0]["termination_reason"] == "candidate_budget"


def test_executor_finalizes_when_workflow_ends_before_candidate_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, _database = _session(tmp_path, monkeypatch, budget=3)
    emitted: list[AgentResult] = []

    class Runtime(AgentRuntime):
        def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
            rewards = (1.2, 0.7)
            results = [
                _result_with_raw_response(
                    task.task_id,
                    rewards[len(emitted) + index],
                    raw_response=("<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE"),
                )
                for index, task in enumerate(tasks)
            ]
            emitted.extend(results)
            return results

    workflow = Workflow.from_config(
        parse_workflow_config(
            {
                "version": 1,
                "name": "math_topk",
                "roles": [{"id": "solver", "target": "solver", "system_prompt": "write code"}],
                "steps": [
                    {"id": "seed", "kind": "agent", "role": "solver"},
                    {
                        "id": "final",
                        "kind": "agent",
                        "role": "solver",
                        "output": True,
                    },
                ],
                "entry_step": "seed",
                "transitions": [{"source": "seed", "target": "final"}],
            }
        )
    )

    result = WorkflowExecutor(
        workflow,
        runtimes={"solver": Runtime()},
        verifiers={},
        memory=session,
    ).run(WorkflowInput(input_id="packing", problem="pack circles"))

    assert len(emitted) == 2
    assert result.output is not emitted[0]
    assert result.output.task_id == emitted[0].task_id
    assert result.output.final_text == emitted[0].turns[-1].environment_transition.executed_action
    assert result.selected_step_id == "seed"
    selected = [
        json.loads(line)
        for line in session.journal_path.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["kind"] == "math_candidate_selected"
    ]
    assert selected[0]["evaluated_candidates"] == 2
    assert selected[0]["termination_reason"] == "workflow"


def test_executor_finalizes_after_invalid_last_candidate_with_retries_remaining(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, database = _session(tmp_path, monkeypatch, budget=3)
    emitted: list[AgentResult] = []

    class Runtime(AgentRuntime):
        def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
            results = [_result(task.task_id, 0.0, success=False) for task in tasks]
            emitted.extend(results)
            return results

    workflow = Workflow.from_config(
        parse_workflow_config(
            {
                "version": 1,
                "name": "math_topk",
                "roles": [{"id": "solver", "target": "solver", "system_prompt": "write code"}],
                "steps": [
                    {
                        "id": "final",
                        "kind": "agent",
                        "role": "solver",
                        "output": True,
                    }
                ],
                "entry_step": "final",
                "transitions": [],
            }
        )
    )
    item = WorkflowInput(input_id="packing", problem="pack circles")

    result = WorkflowExecutor(
        workflow,
        runtimes={"solver": Runtime()},
        verifiers={},
        memory=session,
    ).run(item)

    assert len(emitted) == 1
    assert result.output is not None
    assert result.output.task_id.startswith("packing:branch-0:initial-program:")
    selected = [
        json.loads(line)
        for line in session.journal_path.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["kind"] == "math_candidate_selected"
    ]
    assert selected[0]["evaluated_candidates"] == 1
    assert selected[0]["termination_reason"] == "workflow"

    resumed = MathMemorySession(
        session.config,
        workflow_name="math_topk",
        run_id="run-1",
        journal_path=session.journal_path,
        environment_factory=lambda _task: FakeEnvironment(),
        runtime=object(),
    )
    assert resumed.finalize_output(item, branch_index=0, output=emitted[0]) == result.output
    assert database.sample_calls == 1


def test_executor_finalizes_to_the_canonical_initial_program(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, _database = _session(tmp_path, monkeypatch, budget=2)
    emitted: list[AgentResult] = []

    class Runtime(AgentRuntime):
        def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
            rewards = (0.4, 0.3)
            results = [
                _result_with_raw_response(
                    task.task_id,
                    rewards[len(emitted) + index],
                    raw_response=("<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE"),
                )
                for index, task in enumerate(tasks)
            ]
            emitted.extend(results)
            return results

    workflow = Workflow.from_config(
        parse_workflow_config(
            {
                "version": 1,
                "name": "math_topk",
                "roles": [{"id": "solver", "target": "solver", "system_prompt": "write code"}],
                "steps": [
                    {"id": "seed", "kind": "agent", "role": "solver"},
                    {
                        "id": "final",
                        "kind": "agent",
                        "role": "solver",
                        "output": True,
                    },
                ],
                "entry_step": "seed",
                "transitions": [{"source": "seed", "target": "final"}],
            }
        )
    )

    result = WorkflowExecutor(
        workflow,
        runtimes={"solver": Runtime()},
        verifiers={},
        memory=session,
    ).run(WorkflowInput(input_id="packing", problem="pack circles"))

    assert len(emitted) == 2
    assert result.output is not None
    assert result.output.task_id.startswith("packing:branch-0:initial-program:")
    assert result.output.final_text == "<program>\ndef run_packing():\n    return 0.5\n\n</program>"
    assert result.selected_step_id == "initial_program"
    assert [step.step_id for step in result.steps] == ["initial_program", "seed", "final"]
    assert result.trajectory_refs[0] == result.output.task_id


@pytest.mark.parametrize(
    "workflow_name",
    [
        "math_topk",
        "math_best_of_n",
        "math_beam_search",
        "math_openevolve_native",
        "math_adaevolve",
    ],
)
def test_pinned_skydiscover_database_executes_real_two_candidate_lifecycle(
    tmp_path: Path,
    workflow_name: str,
) -> None:
    pytest.importorskip("skydiscover")
    initial_program_path = tmp_path / "initial_program.py"
    initial_program_path.write_text(
        "def run_packing():\n    return 0.5\n",
        encoding="utf-8",
    )
    session = MathMemorySession(
        MemoryConfig(
            adapter="math",
            options={
                "candidate_budget": 2,
                "initial_program_path": str(initial_program_path),
                "random_seed": 3,
                "database": ({"num_islands": 2} if workflow_name.endswith("adaevolve") else {}),
            },
        ),
        workflow_name=workflow_name,
        run_id="real-upstream",
        journal_path=tmp_path / workflow_name / "workflow-memory.jsonl",
        environment_factory=lambda _task: FakeEnvironment(),
        runtime=object(),
    )
    item = WorkflowInput(input_id="packing", problem="pack circles")
    first = _result(f"{workflow_name}-one", 0.8)
    second = _result(f"{workflow_name}-two", 0.9)

    initial_context = session.render_context(
        item,
        branch_index=0,
        step_id="evolve",
        prompt="first",
    )
    assert "SEARCH" in initial_context
    session.observe_output(item, branch_index=0, step_id="evolve", output=first)
    resumed_session = MathMemorySession(
        session.config,
        workflow_name=workflow_name,
        run_id="real-upstream",
        journal_path=session.journal_path,
        environment_factory=lambda _task: FakeEnvironment(),
        runtime=object(),
    )
    assert [step.output.task_id for step in resumed_session.resume_steps(item, branch_index=0)] == [
        first.task_id
    ]
    context = resumed_session.render_context(
        item,
        branch_index=0,
        step_id="final",
        prompt="next",
    )
    resumed_session.observe_output(item, branch_index=0, step_id="final", output=second)

    assert "SEARCH" in context
    if workflow_name == "math_best_of_n":
        sampled = [
            json.loads(line)
            for line in resumed_session.journal_path.read_text(encoding="utf-8").splitlines()
            if json.loads(line)["kind"] == "math_candidate_sampled"
        ]
        assert sampled[0]["parent_id"] == sampled[1]["parent_id"]
    assert resumed_session.finalize_output(item, branch_index=0, output=second) == second


def test_pinned_skydiscover_prompt_reports_the_recorded_change_and_outcome(
    tmp_path: Path,
) -> None:
    pytest.importorskip("skydiscover")
    initial_program_path = tmp_path / "initial_program.py"
    initial_program_path.write_text(
        "def run_packing():\n    return 0.5\n",
        encoding="utf-8",
    )
    session = MathMemorySession(
        MemoryConfig(
            adapter="math",
            options={
                "candidate_budget": 2,
                "initial_program_path": str(initial_program_path),
                "random_seed": 3,
            },
        ),
        workflow_name="math_topk",
        run_id="prompt-semantics",
        journal_path=tmp_path / "workflow-memory.jsonl",
        environment_factory=lambda _task: FakeEnvironment(),
        runtime=object(),
    )
    item = WorkflowInput(input_id="packing", problem="pack circles")
    session.render_context(item, branch_index=0, step_id="evolve", prompt="first")
    session.observe_output(
        item,
        branch_index=0,
        step_id="evolve",
        output=_result_with_raw_response(
            "candidate-low",
            0.4,
            changes_summary="Shrink the boundary circles",
        ),
    )

    context = session.render_context(
        item,
        branch_index=0,
        step_id="final",
        prompt="next",
    )

    assert "Changes: Shrink the boundary circles" in context
    assert "Outcome: Regression in combined_score" in context
