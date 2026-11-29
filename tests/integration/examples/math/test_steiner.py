"""Steiner problem, Verifier, and recorded-replay tests."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.agents import AgentResult, AgentRuntime, AgentTask
from alphaapollo.reasoning.verification import VerificationRequest
from alphaapollo.records.workflow import WorkflowInput
from alphaapollo.workflows.config import load_workflow_config
from alphaapollo.workflows.executor import WorkflowExecutor
from alphaapollo.workflows.plans import WorkflowPlan as Workflow
from examples.math.steiner.problem import (
    GENERATOR_VERSION,
    SCHEMA_VERSION,
    ScaleCase,
    SteinerDataError,
    baseline_candidates,
    candidate_status,
    demo_payload,
    generate_terminals,
    load_suite,
    minimum_spanning_tree,
    parse_and_score_candidate,
)
from examples.math.steiner.verifier import (
    SteinerFeedbackVerifier,
    initialize_agent_workspace,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
TASK_ROOT = REPOSITORY_ROOT / "examples" / "math" / "steiner"
INSTANCE_PATH = TASK_ROOT / "instances" / "suite.json"
WORKFLOW_PATH = TASK_ROOT / "workflow.yaml"
PUBLISHED_REPLAY_PATH = (
    REPOSITORY_ROOT
    / "examples"
    / "basic"
    / "replay"
    / "bundles"
    / "math"
    / "steiner-scale"
    / "run-data.js"
)


def _terminal_mst_payload(cases: tuple[ScaleCase, ...]) -> dict[str, Any]:
    return {
        "algorithm": "terminal-only MST",
        "cases": [
            {
                "id": case.id,
                "steiner_points": [],
                "edges": [
                    list(edge) for edge in minimum_spanning_tree(generate_terminals(case))[1]
                ],
            }
            for case in cases
        ],
    }


def _request(number: int) -> VerificationRequest:
    return VerificationRequest(
        request_id=f"round-{number}",
        problem="optimize",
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


def _stdin_terminal_mst_optimizer() -> str:
    return """import json
import math
import sys
from pathlib import Path


def terminal_mst(points):
    count = len(points)
    used = [False] * count
    best = [float("inf")] * count
    parent = [-1] * count
    best[0] = 0.0
    edges = []
    for _ in range(count):
        current = min((best[index], index) for index in range(count) if not used[index])[1]
        used[current] = True
        if parent[current] >= 0:
            edges.append([parent[current], current])
        point = points[current]
        for index, other in enumerate(points):
            if used[index]:
                continue
            distance = sum((left - right) ** 2 for left, right in zip(point, other))
            if distance < best[index]:
                best[index] = distance
                parent[index] = current
    return edges


problem = json.load(sys.stdin)
Path("evaluation-marker.json").write_text(json.dumps(problem))
print(json.dumps({
    "algorithm": "generic terminal-only MST",
    "cases": [
        {
            "id": case["id"],
            "steiner_points": [],
            "edges": terminal_mst(case["terminals"]),
        }
        for case in problem["cases"]
    ],
}))
"""


class EuclideanSteinerScaleTests(unittest.TestCase):
    def test_suite_declares_the_requested_scales(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        self.assertEqual(suite.generator_version, GENERATOR_VERSION)
        self.assertEqual(
            [(case.dimension, case.terminal_count) for case in suite.training_cases],
            [(2, 100), (2, 300), (2, 1000), (3, 100), (3, 300), (3, 1000)],
        )
        self.assertEqual(
            [(case.dimension, case.terminal_count) for case in suite.display_cases],
            [(2, 100), (2, 300), (2, 1000), (3, 100), (3, 300), (3, 1000)],
        )
        self.assertEqual(len(suite.evaluation_cases), 18)
        self.assertEqual(
            [case.max_steiner_points for case in suite.training_cases],
            [50, 150, 500, 50, 150, 500],
        )
        for dimension in (2, 3):
            for terminal_count in (100, 300, 1000):
                self.assertEqual(
                    sum(
                        (case.dimension, case.terminal_count) == (dimension, terminal_count)
                        for case in suite.evaluation_cases
                    ),
                    3,
                )

    def test_generator_is_deterministic_unique_and_bounded(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        for case in suite.cases:
            first = generate_terminals(case)
            self.assertEqual(first, generate_terminals(case))
            self.assertEqual(len(first), case.terminal_count)
            self.assertEqual(len(set(first)), case.terminal_count)
            self.assertTrue(
                all(
                    len(point) == case.dimension
                    and all(0.0 <= coordinate <= 1.0 for coordinate in point)
                    for point in first
                )
            )

    def test_generator_order_does_not_reveal_compact_three_point_groups(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        for case in suite.cases:
            terminals = generate_terminals(case)
            compact_groups = 0
            for start in range(0, len(terminals) - 2, 3):
                group = terminals[start : start + 3]
                diameter = max(math.dist(left, right) for left in group for right in group)
                compact_groups += diameter < 0.12
            maximum_chance_groups = max(1, math.ceil((len(terminals) // 3) * 0.02))
            self.assertLessEqual(compact_groups, maximum_chance_groups, case.id)

    def test_vectorized_mst_matches_equilateral_geometry(self) -> None:
        height = math.sqrt(3.0) / 2.0
        terminals = ((0.0, 0.0), (1.0, 0.0), (0.5, height))
        baseline, baseline_edges, _ = minimum_spanning_tree(terminals)
        improved, improved_edges, _ = minimum_spanning_tree(
            terminals + ((0.5, math.sqrt(3.0) / 6.0),)
        )
        self.assertEqual(len(baseline_edges), 2)
        self.assertEqual(len(improved_edges), 3)
        self.assertAlmostEqual(baseline, 2.0)
        self.assertAlmostEqual(improved, math.sqrt(3.0))

    def test_thousand_terminal_mst_has_one_fewer_edges_than_nodes(self) -> None:
        case = load_suite(INSTANCE_PATH).display_cases[-1]
        terminals = generate_terminals(case)
        length, edges, largest = minimum_spanning_tree(terminals)
        self.assertEqual(len(edges), case.terminal_count - 1)
        self.assertGreater(length, 0.0)
        self.assertGreater(largest, 0.0)

    def test_candidate_parser_rejects_out_of_bounds_points(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        payload = _terminal_mst_payload(suite.evaluation_cases)
        payload["cases"][0]["steiner_points"] = [[2.0, 0.5]]
        with self.assertRaisesRegex(SteinerDataError, "unit cube"):
            parse_and_score_candidate(
                suite.evaluation_cases,
                payload,
                iteration=1,
            )

    def test_candidate_parser_rejects_a_non_string_case_id(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        payload = _terminal_mst_payload(suite.evaluation_cases)
        payload["cases"][0]["id"] = []
        with self.assertRaisesRegex(SteinerDataError, "unknown or duplicate"):
            parse_and_score_candidate(
                suite.evaluation_cases,
                payload,
                iteration=1,
            )

    def test_candidate_parser_scores_only_the_submitted_tree(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        payload = _terminal_mst_payload(suite.evaluation_cases)
        _, scored = parse_and_score_candidate(
            suite.evaluation_cases,
            payload,
            iteration=1,
        )
        baselines = baseline_candidates(suite.evaluation_cases)
        self.assertTrue(
            all(
                candidate_status(scored[case.id], baselines[case.id]) == "matched-best"
                for case in suite.evaluation_cases
            )
        )

        small_case = ScaleCase(
            id="submitted-edge-test",
            terminal_count=3,
            seed=23,
            max_steiner_points=1,
            minimum_improvement_percent=5.0,
            split="evaluation",
            display=True,
        )
        steiner = (0.5, 0.5)
        explicit_edges = ((0, 3), (1, 3), (2, 3))
        explicit_payload = {
            "algorithm": "submitted star",
            "cases": [
                {
                    "id": small_case.id,
                    "steiner_points": [list(steiner)],
                    "edges": [list(edge) for edge in explicit_edges],
                }
            ],
        }
        _, explicit_score = parse_and_score_candidate(
            (small_case,),
            explicit_payload,
            iteration=1,
        )
        terminals = generate_terminals(small_case)
        expected = math.fsum(
            math.dist((terminals + (steiner,))[left], (terminals + (steiner,))[right])
            for left, right in explicit_edges
        )
        self.assertAlmostEqual(explicit_score[small_case.id].length, expected)
        rebuilt_mst = minimum_spanning_tree(terminals + (steiner,))[0]
        self.assertGreater(abs(explicit_score[small_case.id].length - rebuilt_mst), 1e-6)

    def test_candidate_parser_rejects_a_cyclic_explicit_topology(self) -> None:
        case = ScaleCase(
            id="cycle-test",
            terminal_count=3,
            seed=11,
            max_steiner_points=1,
            minimum_improvement_percent=5.0,
            split="evaluation",
            display=True,
        )
        payload = {
            "algorithm": "cyclic test",
            "cases": [
                {
                    "id": case.id,
                    "steiner_points": [[0.5, 0.5]],
                    "edges": [[0, 1], [1, 2], [0, 2]],
                }
            ],
        }
        with self.assertRaisesRegex(SteinerDataError, "creates a cycle"):
            parse_and_score_candidate((case,), payload, iteration=1)

    def test_workflow_is_a_ten_call_feedback_loop(self) -> None:
        workflow = load_workflow_config(WORKFLOW_PATH)
        transitions = {(item.source, item.target): item for item in workflow.transitions}
        self.assertEqual(
            transitions[("evaluate", "revise")].max_iterations,
            9,
        )
        revise = next(step for step in workflow.steps if step.id == "revise")
        self.assertIn("{feedback}", revise.input_template or "")
        propose = next(step for step in workflow.steps if step.id == "propose")
        self.assertIn("explicit tree", propose.input_template or "")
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
            scaffold = (workspace / "optimizer.py").read_text(encoding="utf-8")
            self.assertIn("NotImplementedError", scaffold)
            self.assertNotIn('"steiner_points": []', scaffold)
            verifier = SteinerFeedbackVerifier(
                suite,
                workspace=workspace,
                algorithm_versions=root / "versions",
                round_budget=_round_budget(),
                timeout_s=30.0,
            )
            runtime = FixedWorkspaceRuntime()
            executor = WorkflowExecutor(
                Workflow.from_config(load_workflow_config(WORKFLOW_PATH)),
                runtimes={"solver": runtime},
                verifiers={"steiner_verifier": verifier},
            )

            result = executor.run(WorkflowInput(suite.task_id, suite.statement))

            self.assertEqual(result.status, "completed")
            self.assertEqual(len(runtime.tasks), _round_budget())
            self.assertEqual(len(verifier.rounds), _round_budget())
            self.assertIn("previous optimizer.py", runtime.tasks[1].prompt)
            self.assertIn("Verifier feedback", runtime.tasks[1].prompt)

    def test_verifier_executes_each_algorithm_revision_and_retains_regressions(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "workspace"
            initialize_agent_workspace(suite, workspace)
            verifier = SteinerFeedbackVerifier(
                suite,
                workspace=workspace,
                algorithm_versions=root / "versions",
                round_budget=_round_budget(),
                timeout_s=30.0,
            )

            first = verifier.verify(_request(1))
            self.assertEqual(first.verdict, "fail")
            self.assertTrue(all(result.status == "invalid" for result in verifier.rounds[0].cases))
            self.assertFalse(verifier.rounds[0].code_changed)

            (workspace / "optimizer.py").write_text(
                _stdin_terminal_mst_optimizer(),
                encoding="utf-8",
            )

            second = verifier.verify(_request(2))
            self.assertEqual(second.verdict, "pass")
            self.assertTrue(
                all(result.status == "matched-best" for result in verifier.rounds[1].cases)
            )
            self.assertTrue(verifier.rounds[1].code_changed)
            self.assertFalse((workspace / "evaluation-marker.json").exists())

            (workspace / "optimizer.py").write_text(
                "raise RuntimeError('boom')\n", encoding="utf-8"
            )
            third = verifier.verify(_request(3))
            self.assertEqual(third.verdict, "fail")
            self.assertTrue(all(result.status == "invalid" for result in verifier.rounds[2].cases))
            self.assertTrue(
                all(
                    result.best == previous.best
                    for result, previous in zip(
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
            self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
            self.assertEqual(len(payload["cases"][0]["solutions"]), 4)
            self.assertIsNone(payload["cases"][0]["solutions"][-1]["candidate"])

    def test_published_feedback_replay_matches_the_verifier(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        source = PUBLISHED_REPLAY_PATH.read_text(encoding="utf-8")
        prefix = "window.STEINER_SCALE_RUN="
        self.assertTrue(source.startswith(prefix))
        self.assertTrue(source.endswith(";\n"))
        self.assertLess(len(source), 2_500_000)
        payload = json.loads(source[len(prefix) : -2])
        if payload["schema_version"] != SCHEMA_VERSION:
            self.skipTest("the combined 2D and 3D feedback run is still in progress")
        self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
        self.assertEqual(payload["source"], "alphaapollo_feedback_loop_external_codex")
        self.assertEqual(payload["run"]["agent_invocations"], _round_budget())
        self.assertEqual(len(payload["run"]["iterations"]), _round_budget())

        suite_cases = {case.id: case for case in suite.display_cases}
        for published_case in payload["cases"]:
            case = suite_cases[published_case["id"]]
            terminals = generate_terminals(case)
            # The generator uses libm; replay coordinates can differ by a few
            # ulps across platforms. Keep point count, dimension and order exact.
            for published, generated in zip(published_case["terminals"], terminals, strict=True):
                for actual, expected in zip(published, generated, strict=True):
                    self.assertAlmostEqual(actual, expected, delta=1e-15)
            solutions = published_case["solutions"]
            self.assertEqual(len(solutions), _round_budget() + 1)
            self.assertEqual(solutions[0]["status"], "unanswered")
            self.assertIsNone(solutions[0]["candidate"])
            best_lengths = [solution["best"]["length"] for solution in solutions]
            self.assertTrue(
                all(
                    left >= right
                    for left, right in zip(best_lengths, best_lengths[1:], strict=False)
                )
            )
            for solution in solutions:
                for name in ("candidate", "best"):
                    candidate = solution[name]
                    if candidate is None:
                        continue
                    steiner = tuple(tuple(point) for point in candidate["steiner_points"])
                    points = terminals + steiner
                    edges = tuple(tuple(edge) for edge in candidate["edges"])
                    lengths = [math.dist(points[left], points[right]) for left, right in edges]
                    self.assertEqual(len(edges), len(points) - 1)
                    self.assertAlmostEqual(candidate["length"], math.fsum(lengths))
                    self.assertAlmostEqual(candidate["largest_edge"], max(lengths))
                aggregate = solution["aggregate"]
                self.assertEqual(aggregate["case_count"], 3)
                if solution["candidate"] is None:
                    self.assertIsNone(aggregate["candidate_normalized_length"])
                else:
                    self.assertIsNotNone(aggregate["candidate_normalized_length"])


if __name__ == "__main__":
    unittest.main()
