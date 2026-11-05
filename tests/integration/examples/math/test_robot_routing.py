"""Robot-routing problem, Verifier, and recorded-replay tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections import deque
from pathlib import Path

from alphaapollo.reasoning.agents import AgentResult, AgentRuntime, AgentTask
from alphaapollo.reasoning.verification import VerificationRequest
from alphaapollo.records.workflow import WorkflowInput
from alphaapollo.workflows.config import load_workflow_config
from alphaapollo.workflows.executor import WorkflowExecutor
from alphaapollo.workflows.plans import WorkflowPlan as Workflow
from examples.math.robot_routing.problem import (
    GENERATOR_VERSION,
    Agent,
    GridCase,
    MapfDataError,
    WarehouseInstance,
    demo_payload,
    generate_instance,
    load_suite,
    parse_and_score_candidate,
    score_plan,
)
from examples.math.robot_routing.verifier import (
    MapfFeedbackVerifier,
    initialize_agent_workspace,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
TASK_ROOT = REPOSITORY_ROOT / "examples" / "math" / "robot_routing"
INSTANCE_PATH = TASK_ROOT / "instances" / "suite.json"
WORKFLOW_PATH = TASK_ROOT / "workflow.yaml"
PUBLISHED_DATA_PATH = (
    REPOSITORY_ROOT
    / "examples"
    / "basic"
    / "replay"
    / "bundles"
    / "math"
    / "warehouse-mapf"
    / "run-data.js"
)


def _request(number: int) -> VerificationRequest:
    return VerificationRequest(
        request_id=f"round-{number}",
        problem="plan",
        candidate=f"agent summary {number}",
        metadata={"workflow_step_id": "evaluate"},
    )


def _round_budget() -> int:
    workflow = load_workflow_config(WORKFLOW_PATH)
    revision = next(
        transition
        for transition in workflow.transitions
        if transition.source == "evaluate" and transition.target == "revise"
    )
    assert revision.max_iterations is not None
    return revision.max_iterations + 1


def _empty_path_planner() -> str:
    return """import json
import sys
from pathlib import Path

problem = json.load(sys.stdin)
Path("evaluation-marker.json").write_text(json.dumps(problem))
print(json.dumps({
    "algorithm": "all robots wait",
    "cases": [
        {"id": case["id"], "paths": ["" for _ in case["agents"]]}
        for case in problem["cases"]
    ],
}))
"""


class WarehouseMapfTests(unittest.TestCase):
    def test_suite_declares_training_and_three_heldout_seeds_per_scale(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        self.assertEqual(suite.generator_version, GENERATOR_VERSION)
        self.assertEqual(
            [case.agent_count for case in suite.training_cases],
            [100, 300, 1000],
        )
        self.assertEqual(
            [case.agent_count for case in suite.display_cases],
            [100, 300, 1000],
        )
        self.assertEqual(len(suite.evaluation_cases), 9)
        for agent_count in (100, 300, 1000):
            self.assertEqual(
                sum(case.agent_count == agent_count for case in suite.evaluation_cases),
                3,
            )

    def test_generator_is_deterministic_connected_and_has_disjoint_endpoints(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        for case in suite.cases:
            first = generate_instance(case)
            self.assertEqual(first, generate_instance(case))
            self.assertEqual(len(first.agents), case.agent_count)
            starts = {agent.start for agent in first.agents}
            goals = {agent.goal for agent in first.agents}
            self.assertEqual(len(starts), case.agent_count)
            self.assertEqual(len(goals), case.agent_count)
            self.assertFalse(starts.intersection(goals))
            self.assertTrue(starts.isdisjoint(first.obstacles))
            self.assertTrue(goals.isdisjoint(first.obstacles))

    def test_simulator_counts_vertex_and_head_on_collisions(self) -> None:
        case = GridCase(
            id="two-robot",
            width=15,
            height=15,
            agent_count=2,
            seed=1,
            max_steps=30,
            split="evaluation",
            display=True,
        )
        swap_instance = WarehouseInstance(
            case=case,
            obstacles=frozenset(),
            agents=(
                Agent(start=(0, 0), goal=(1, 0)),
                Agent(start=(1, 0), goal=(0, 0)),
            ),
        )
        swap = score_plan(
            swap_instance,
            iteration=1,
            label="swap",
            paths=("R", "L"),
        )
        self.assertEqual(swap.edge_swaps, 1)
        self.assertEqual(swap.vertex_collisions, 0)
        self.assertFalse(swap.feasible)

        vertex_instance = WarehouseInstance(
            case=case,
            obstacles=frozenset(),
            agents=(
                Agent(start=(0, 0), goal=(1, 0)),
                Agent(start=(2, 0), goal=(1, 0)),
            ),
        )
        vertex = score_plan(
            vertex_instance,
            iteration=1,
            label="vertex",
            paths=("R", "L"),
        )
        self.assertEqual(vertex.vertex_collisions, 1)
        self.assertEqual(vertex.edge_swaps, 0)

    def test_parser_rejects_unknown_moves(self) -> None:
        case = load_suite(INSTANCE_PATH).evaluation_cases[0]
        paths = ["" for _ in range(case.agent_count)]
        paths[0] = "X"
        payload = {
            "algorithm": "bad move",
            "cases": [{"id": case.id, "paths": paths}],
        }
        with self.assertRaisesRegex(MapfDataError, "unknown moves"):
            parse_and_score_candidate((case,), payload, iteration=1)

    def test_independent_shortest_paths_are_legal_but_collide(self) -> None:
        case = load_suite(INSTANCE_PATH).training_cases[0]
        instance = generate_instance(case)

        def shortest_path(start: tuple[int, int], goal: tuple[int, int]) -> str:
            frontier = deque([start])
            parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
            move_to: dict[tuple[int, int], str] = {}
            moves = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0)}
            while frontier:
                current = frontier.popleft()
                if current == goal:
                    break
                for move, (delta_x, delta_y) in moves.items():
                    neighbor = current[0] + delta_x, current[1] + delta_y
                    if (
                        0 <= neighbor[0] < case.width
                        and 0 <= neighbor[1] < case.height
                        and neighbor not in instance.obstacles
                        and neighbor not in parent
                    ):
                        parent[neighbor] = current
                        move_to[neighbor] = move
                        frontier.append(neighbor)
            reversed_moves = []
            current = goal
            while parent[current] is not None:
                reversed_moves.append(move_to[current])
                previous = parent[current]
                assert previous is not None
                current = previous
            return "".join(reversed(reversed_moves))

        paths = tuple(shortest_path(agent.start, agent.goal) for agent in instance.agents)
        score = score_plan(
            instance,
            iteration=1,
            label="independent shortest paths",
            paths=paths,
        )
        self.assertEqual(score.invalid_moves, 0)
        self.assertEqual(score.unfinished_agents, 0)
        self.assertGreater(score.collisions, 100)

    def test_workflow_is_a_ten_call_feedback_loop(self) -> None:
        workflow = load_workflow_config(WORKFLOW_PATH)
        transitions = {(item.source, item.target): item for item in workflow.transitions}
        self.assertEqual(transitions[("evaluate", "revise")].max_iterations, 9)
        revise = next(step for step in workflow.steps if step.id == "revise")
        self.assertIn("{feedback}", revise.input_template or "")
        self.assertTrue(next(step for step in workflow.steps if step.id == "finish").output)

    def test_feedback_workflow_executes_ten_agent_calls(self) -> None:
        class FixedWorkspaceRuntime(AgentRuntime):
            def __init__(self) -> None:
                self.tasks: list[AgentTask] = []

            def run_batch(self, tasks):  # type: ignore[no-untyped-def]
                self.tasks.extend(tasks)
                return [
                    AgentResult(
                        task_id=task.task_id,
                        final_text=f"summary for {task.task_id}",
                        turns=(),
                        termination_reason="final",
                    )
                    for task in tasks
                ]

        suite = load_suite(INSTANCE_PATH)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "workspace"
            initialize_agent_workspace(suite, workspace)
            verifier = MapfFeedbackVerifier(
                suite,
                workspace=workspace,
                algorithm_versions=root / "versions",
                round_budget=_round_budget(),
                timeout_s=5.0,
            )
            runtime = FixedWorkspaceRuntime()
            executor = WorkflowExecutor(
                Workflow.from_config(load_workflow_config(WORKFLOW_PATH)),
                runtimes={"solver": runtime},
                verifiers={"robot_routing_verifier": verifier},
            )

            result = executor.run(WorkflowInput(suite.task_id, suite.statement))

            self.assertEqual(result.status, "completed")
            self.assertEqual(len(runtime.tasks), _round_budget())
            self.assertEqual(len(verifier.rounds), _round_budget())
            self.assertIn("Verifier feedback", runtime.tasks[1].prompt)

    def test_verifier_scores_infeasible_paths_and_retains_best_after_failure(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "workspace"
            initialize_agent_workspace(suite, workspace)
            verifier = MapfFeedbackVerifier(
                suite,
                workspace=workspace,
                algorithm_versions=root / "versions",
                round_budget=_round_budget(),
                timeout_s=5.0,
            )

            first = verifier.verify(_request(1))
            self.assertEqual(first.verdict, "fail")
            self.assertTrue(all(result.best is None for result in verifier.rounds[0].cases))

            (workspace / "planner.py").write_text(
                _empty_path_planner(),
                encoding="utf-8",
            )
            second = verifier.verify(_request(2))
            self.assertEqual(second.verdict, "pass")
            self.assertTrue(all(result.status == "improved" for result in verifier.rounds[1].cases))
            self.assertTrue(
                all(
                    result.candidate is not None
                    and result.candidate.unfinished_agents > 0
                    and not result.candidate.feasible
                    for result in verifier.rounds[1].cases
                )
            )
            self.assertFalse((workspace / "evaluation-marker.json").exists())

            (workspace / "planner.py").write_text(
                "raise RuntimeError('boom')\n",
                encoding="utf-8",
            )
            third = verifier.verify(_request(3))
            self.assertEqual(third.verdict, "fail")
            self.assertTrue(
                all(
                    current.best == previous.best
                    for current, previous in zip(
                        verifier.rounds[2].cases,
                        verifier.rounds[1].cases,
                        strict=True,
                    )
                )
            )

            payload = demo_payload(
                suite,
                rounds=verifier.rounds,
                provenance={"run_id": "constructed-test"},
            )
            self.assertEqual(len(payload["cases"]), 3)
            self.assertEqual(len(payload["cases"][0]["solutions"]), 4)
            self.assertIsNone(payload["cases"][0]["solutions"][-1]["candidate"])

    def test_published_run_replays_to_trusted_metrics(self) -> None:
        prefix = "window.MAPF_SCALE_RUN="
        javascript = PUBLISHED_DATA_PATH.read_text(encoding="utf-8")
        self.assertTrue(javascript.startswith(prefix))
        self.assertTrue(javascript.endswith(";\n"))
        payload = json.loads(javascript[len(prefix) : -2])

        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["source"], "alphaapollo_feedback_loop_external_codex")
        self.assertEqual(payload["run"]["agent_invocations"], 10)
        self.assertEqual(len(payload["run"]["iterations"]), 10)
        self.assertEqual(len(payload["run"]["trajectory_refs"]), 10)

        suite = load_suite(INSTANCE_PATH)
        display_cases = {case.id: case for case in suite.display_cases}
        cases_by_scale = {case["agent_count"]: case for case in payload["cases"]}
        self.assertEqual(set(cases_by_scale), {100, 300, 1000})

        metric_names = (
            "invalid_moves",
            "unfinished_agents",
            "vertex_collisions",
            "edge_swaps",
            "collisions",
            "makespan",
            "total_cost",
            "move_steps",
            "wait_steps",
        )
        for published_case in payload["cases"]:
            case = display_cases[published_case["id"]]
            instance = generate_instance(case)
            self.assertEqual(
                published_case["obstacles"],
                [list(cell) for cell in sorted(instance.obstacles)],
            )
            self.assertEqual(
                published_case["agents"],
                [
                    {"start": list(agent.start), "goal": list(agent.goal)}
                    for agent in instance.agents
                ],
            )
            self.assertEqual(len(published_case["solutions"]), 11)

            previous_best_key: tuple[float, ...] | None = None
            previous_display_best: tuple[int, ...] | None = None
            for frame in published_case["solutions"][1:]:
                for plan_name in ("candidate", "best"):
                    published_plan = frame[plan_name]
                    self.assertIsNotNone(published_plan)
                    assert published_plan is not None
                    replayed = score_plan(
                        instance,
                        iteration=frame["iteration"],
                        label=plan_name,
                        paths=tuple(published_plan["paths"]),
                    )
                    for metric_name in metric_names:
                        expected = (
                            replayed.collisions
                            if metric_name == "collisions"
                            else getattr(replayed, metric_name)
                        )
                        self.assertEqual(published_plan[metric_name], expected)
                    self.assertEqual(published_plan["feasible"], replayed.feasible)
                    self.assertAlmostEqual(
                        published_plan["makespan_ratio"],
                        replayed.makespan / replayed.lower_bound_makespan,
                    )
                    self.assertAlmostEqual(
                        published_plan["total_cost_ratio"],
                        replayed.total_cost / replayed.lower_bound_total_cost,
                    )

                display_best = score_plan(
                    instance,
                    iteration=frame["iteration"],
                    label="best",
                    paths=tuple(frame["best"]["paths"]),
                ).quality_key
                if previous_display_best is not None:
                    self.assertLessEqual(display_best, previous_display_best)
                previous_display_best = display_best

                aggregate_best = frame["aggregate_best"]
                self.assertIsNotNone(aggregate_best)
                assert aggregate_best is not None
                aggregate_key = (
                    float(aggregate_best["invalid_moves"]),
                    float(aggregate_best["unfinished_agents"]),
                    float(aggregate_best["collisions"]),
                    float(aggregate_best["mean_makespan_ratio"] or float("inf")),
                    float(aggregate_best["mean_total_cost_ratio"] or float("inf")),
                )
                if previous_best_key is not None:
                    self.assertLessEqual(aggregate_key, previous_best_key)
                previous_best_key = aggregate_key

        hundred = cases_by_scale[100]["solutions"]
        three_hundred = cases_by_scale[300]["solutions"]
        thousand = cases_by_scale[1000]["solutions"]
        self.assertEqual(hundred[4]["aggregate"]["feasible_cases"], 3)
        self.assertEqual(three_hundred[8]["aggregate"]["collisions"], 3)
        self.assertEqual(thousand[1]["aggregate"]["collisions"], 100_825)
        self.assertEqual(thousand[8]["aggregate"]["collisions"], 1_454)
        self.assertEqual(thousand[9]["aggregate"]["collisions"], 4_156)
        self.assertEqual(thousand[10]["aggregate_best"]["collisions"], 1_454)


if __name__ == "__main__":
    unittest.main()
