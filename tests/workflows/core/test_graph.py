from __future__ import annotations

from collections.abc import Sequence

import pytest

from alphaapollo.reasoning.runtime import AgentResult, AgentRuntime, AgentTask
from alphaapollo.reasoning.verification import (
    VerificationRequest,
    VerificationResult,
    Verifier,
)
from alphaapollo.workflows.auto import compile_auto_plan, validate_plan
from alphaapollo.workflows.config import ConfigError, RetryConfig, RoleConfig, parse_workflow_config
from alphaapollo.workflows.executor import WorkflowExecutionError, WorkflowExecutor
from alphaapollo.workflows.graph import GraphNode, compile_graph, validate_graph
from alphaapollo.workflows.view import mermaid, text_diagram
from alphaapollo.workflows.workflow import Workflow, WorkflowInput


class Runtime(AgentRuntime):
    def __init__(self) -> None:
        self.tasks: list[AgentTask] = []

    def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
        self.tasks.extend(tasks)
        return [
            AgentResult(task_id=task.task_id, final_text=f"answer:{task.prompt}") for task in tasks
        ]


class FlakyVerifier(Verifier):
    def __init__(self) -> None:
        self.calls = 0

    def verify_batch(self, requests: Sequence[VerificationRequest]) -> list[VerificationResult]:
        self.calls += 1
        verdict = "fail" if self.calls == 1 else "pass"
        return [
            VerificationResult(
                request_id=request.request_id,
                verdict=verdict,
                feedback=f"attempt:{self.calls}",
            )
            for request in requests
        ]


def _roles() -> tuple[RoleConfig, ...]:
    return (
        RoleConfig(id="solver", target="runtime", system_prompt="solve"),
        RoleConfig(id="judge", target="judge", system_prompt="judge"),
        RoleConfig(id="synthesis", target="runtime", system_prompt="combine"),
    )


def test_static_fan_in_and_bounded_retry_use_one_executor() -> None:
    config = compile_graph(
        (
            GraphNode(id="left", role="solver", task="left view"),
            GraphNode(id="right", role="solver", task="right view"),
            GraphNode(
                id="draft",
                role="synthesis",
                task="merge",
                depends_on=("left", "right"),
            ),
            GraphNode(
                id="check",
                role="judge",
                kind="verifier",
                depends_on=("draft",),
                candidate_from="draft",
                retry=RetryConfig(steps=("draft",), max_iterations=1),
            ),
            GraphNode(
                id="final",
                role="synthesis",
                task="finalize",
                depends_on=("draft", "check"),
                output=True,
            ),
        ),
        roles=_roles(),
    )
    runtime = Runtime()
    verifier = FlakyVerifier()
    result = WorkflowExecutor(
        Workflow.from_config(config),
        runtimes={"runtime": runtime},
        verifiers={"judge": verifier},
    ).run(WorkflowInput(input_id="p", problem="problem"))

    assert result.status == "completed"
    assert [step.step_id for step in result.steps] == [
        "left",
        "right",
        "draft",
        "check",
        "draft",
        "check",
        "final",
    ]
    assert verifier.calls == 2
    assert sum(task.metadata["workflow_step_id"] == "draft" for task in runtime.tasks) == 2
    assert "left" in next(task.prompt for task in runtime.tasks if "merge" in task.prompt)


def test_graph_rejects_cycle_unknown_role_and_unbounded_shapes() -> None:
    verdict = validate_graph(
        (
            GraphNode(id="a", role="missing", depends_on=("b",)),
            GraphNode(id="b", role="missing", depends_on=("a",)),
        ),
        role_ids=("solver",),
    )
    assert not verdict.ok
    assert any("cycle" in error for error in verdict.errors)
    with pytest.raises(ConfigError, match="invalid static graph"):
        compile_graph(verdict.nodes, roles=_roles())

    retrying_non_ancestor = validate_graph(
        (
            GraphNode(id="draft", role="solver"),
            GraphNode(id="other", role="solver"),
            GraphNode(
                id="check",
                role="judge",
                kind="verifier",
                depends_on=("draft",),
                retry=RetryConfig(steps=("other",)),
            ),
        ),
        role_ids=("solver", "judge"),
    )
    assert not retrying_non_ancestor.ok
    assert any("ancestors" in error for error in retrying_non_ancestor.errors)

    stranded_output = validate_graph(
        (
            GraphNode(id="used", role="solver"),
            GraphNode(id="unused", role="solver"),
            GraphNode(id="final", role="solver", depends_on=("used",), output=True),
        ),
        role_ids=("solver",),
    )
    assert not stranded_output.ok
    assert any("cannot reach output" in error for error in stranded_output.errors)


def test_auto_plan_compiles_to_static_dsl() -> None:
    raw = """```json
    [
      {"id":"algebra","task":"solve algebraically","depends_on":[]},
      {"id":"check","task":"independent check","depends_on":[]}
    ]
    ```"""
    assert validate_plan(raw, max_agents=4, max_depth=2).ok
    config = compile_auto_plan(
        raw,
        solver_role=_roles()[0],
        synthesis_role=_roles()[2],
        max_agents=4,
        max_depth=2,
    )
    assert [step.id for step in config.steps] == ["algebra", "check", "synthesis"]
    assert config.steps[-1].depends_on == ("algebra", "check")
    assert config.steps[-1].output


def test_static_dag_round_trips_through_strict_mapping_parser() -> None:
    config = parse_workflow_config(
        {
            "version": 1,
            "name": "parsed_graph",
            "roles": [
                {"id": "solver", "target": "runtime", "system_prompt": "solve"},
                {"id": "judge", "target": "judge", "system_prompt": "judge"},
            ],
            "steps": [
                {"id": "draft", "kind": "agent", "role": "solver"},
                {
                    "id": "check",
                    "kind": "verifier",
                    "role": "judge",
                    "depends_on": ["draft"],
                    "candidate_from": "draft",
                    "retry": {"steps": ["draft"], "max_iterations": 2},
                },
                {
                    "id": "final",
                    "kind": "agent",
                    "role": "solver",
                    "depends_on": ["draft", "check"],
                    "output": True,
                },
            ],
            "entry_step": "draft",
            "transitions": [],
        }
    )
    assert config.steps[1].retry == RetryConfig(steps=("draft",), max_iterations=2)


def test_view_is_derived_from_executable_config() -> None:
    config = compile_graph(
        (
            GraphNode(id="draft", role="solver"),
            GraphNode(
                id="final",
                role="synthesis",
                depends_on=("draft",),
                output=True,
            ),
        ),
        roles=_roles(),
    )
    assert "draft --> step_final" in mermaid(config)
    assert text_diagram(config)[-1].endswith("-> OUTPUT")


def test_retry_uses_previous_attempt_and_stops_after_its_budget() -> None:
    class AlwaysFail(Verifier):
        def verify_batch(self, requests: Sequence[VerificationRequest]) -> list[VerificationResult]:
            return [
                VerificationResult(
                    request_id=request.request_id,
                    verdict="fail",
                    feedback="repair this attempt",
                )
                for request in requests
            ]

    config = compile_graph(
        (
            GraphNode(
                id="draft",
                role="solver",
                input_template="previous={previous_output}; feedback={feedback}",
            ),
            GraphNode(id="polish", role="solver", depends_on=("draft",)),
            GraphNode(
                id="check",
                role="judge",
                kind="verifier",
                depends_on=("polish",),
                candidate_from="polish",
                retry=RetryConfig(steps=("draft",), max_iterations=2),
            ),
            GraphNode(
                id="final",
                role="synthesis",
                depends_on=("polish", "check"),
                output=True,
            ),
        ),
        roles=_roles(),
    )
    runtime = Runtime()
    result = WorkflowExecutor(
        Workflow.from_config(config),
        runtimes={"runtime": runtime},
        verifiers={"judge": AlwaysFail()},
    ).run(WorkflowInput(input_id="retry", problem="problem"))

    counts = {
        step_id: sum(step.step_id == step_id for step in result.steps)
        for step_id in ("draft", "polish", "check", "final")
    }
    assert counts == {"draft": 3, "polish": 3, "check": 3, "final": 1}
    draft_prompts = [
        task.prompt for task in runtime.tasks if task.metadata["workflow_step_id"] == "draft"
    ]
    assert draft_prompts[0] == "previous=; feedback="
    assert draft_prompts[1].startswith("previous=answer:previous=; feedback=")
    assert draft_prompts[1].endswith("feedback=repair this attempt")
    assert result.status == "completed"


def test_retry_atomically_invalidates_a_ready_sibling_from_the_same_wave() -> None:
    config = compile_graph(
        (
            GraphNode(id="draft", role="solver"),
            GraphNode(
                id="check",
                role="judge",
                kind="verifier",
                depends_on=("draft",),
                candidate_from="draft",
                retry=RetryConfig(steps=("draft",), max_iterations=1),
            ),
            GraphNode(id="critique", role="solver", depends_on=("draft",)),
            GraphNode(
                id="final",
                role="synthesis",
                depends_on=("check", "critique"),
                output=True,
            ),
        ),
        roles=_roles(),
    )
    runtime = Runtime()
    result = WorkflowExecutor(
        Workflow.from_config(config),
        runtimes={"runtime": runtime},
        verifiers={"judge": FlakyVerifier()},
    ).run(WorkflowInput(input_id="wave", problem="problem"))

    critique_tasks = [
        task for task in runtime.tasks if task.metadata["workflow_step_id"] == "critique"
    ]
    assert len(critique_tasks) == 2
    assert [task.metadata["iteration"] for task in critique_tasks] == [1, 2]
    assert [step.step_id for step in result.steps].count("critique") == 2


def test_static_dag_batch_preserves_input_order_and_batches_each_wave() -> None:
    config = compile_graph(
        (
            GraphNode(id="draft", role="solver"),
            GraphNode(id="final", role="synthesis", depends_on=("draft",), output=True),
        ),
        roles=_roles(),
    )
    runtime = Runtime()
    results = WorkflowExecutor(
        Workflow.from_config(config),
        runtimes={"runtime": runtime},
        verifiers={},
    ).run_batch(
        (
            WorkflowInput(input_id="second", problem="B"),
            WorkflowInput(input_id="first", problem="A"),
        )
    )

    assert [result.input_id for result in results] == ["second", "first"]
    assert [task.metadata["workflow_input_id"] for task in runtime.tasks[:2]] == [
        "second",
        "first",
    ]


def test_static_dag_rejects_backend_cardinality_violation() -> None:
    class MissingRuntime(AgentRuntime):
        def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
            return []

    config = compile_graph(
        (
            GraphNode(id="draft", role="solver"),
            GraphNode(id="final", role="synthesis", depends_on=("draft",), output=True),
        ),
        roles=_roles(),
    )
    executor = WorkflowExecutor(
        Workflow.from_config(config),
        runtimes={"runtime": MissingRuntime()},
        verifiers={},
    )

    with pytest.raises(WorkflowExecutionError, match="returned 0 results for 1 tasks"):
        executor.run(WorkflowInput(input_id="broken", problem="problem"))


@pytest.mark.parametrize(
    "node",
    (
        GraphNode(id=[], role="solver"),  # type: ignore[arg-type]
        GraphNode(id="a", role={}, output=True),  # type: ignore[arg-type]
        GraphNode(id="a", role="solver", depends_on=None),  # type: ignore[arg-type]
        GraphNode(id="a", role="solver", kind=[]),  # type: ignore[arg-type]
        GraphNode(id="a", role="solver", task=None),  # type: ignore[arg-type]
        GraphNode(id="a", role="solver", candidate_from=[]),  # type: ignore[arg-type]
        GraphNode(id="a", role="solver", retry=object()),  # type: ignore[arg-type]
        GraphNode(id="a", role="solver", output="yes"),  # type: ignore[arg-type]
    ),
)
def test_graph_validation_is_total_for_malformed_node_fields(node: GraphNode) -> None:
    verdict = validate_graph((node,), role_ids=("solver",))
    assert not verdict.ok
    assert verdict.errors


def test_auto_plan_rejects_duplicate_dependencies() -> None:
    verdict = validate_plan(
        '[{"id":"a","task":"first","depends_on":[]},'
        '{"id":"b","task":"second","depends_on":["a","a"]}]',
        max_agents=4,
        max_depth=4,
    )
    assert not verdict.ok
    assert any("duplicate" in error for error in verdict.errors)
