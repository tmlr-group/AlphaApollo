"""Non-obtuse mesh problem, Verifier, and recorded-replay tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from alphaapollo.reasoning.verification import VerificationRequest
from examples.math.non_obtuse_mesh.problem import (
    GENERATOR_VERSION,
    MeshDataError,
    _public_agent_summary,
    baseline_meshes,
    candidate_status,
    generate_geometry,
    load_suite,
    parse_and_score_candidate,
    score_mesh,
)
from examples.math.non_obtuse_mesh.verifier import (
    EXPERIMENT_HISTORY_FILENAME,
    MeshFeedbackVerifier,
    _assert_experiment_history_unchanged,
    _experiment_record,
    _feedback,
    _initial_experiment_history,
    _needs_structure_hint,
    _repeated_algorithm_origin,
    _strategy_exit_required,
    _strategy_family,
    initialize_agent_workspace,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
TASK_ROOT = REPOSITORY_ROOT / "examples" / "math" / "non_obtuse_mesh"
INSTANCE_PATH = TASK_ROOT / "instances" / "suite.json"


class NonObtuseMeshTests(unittest.TestCase):
    def test_public_agent_summary_removes_local_link_target(self) -> None:
        summary = "Updated [optimizer.py](/home/user/run/optimizer.py). Hypothesis follows."
        self.assertEqual(
            _public_agent_summary(summary),
            "Updated optimizer.py. Hypothesis follows.",
        )

    def test_workspace_starts_with_empty_verifier_experiment_history(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "agent-workspace"
            initialize_agent_workspace(suite, workspace)
            actual = json.loads(
                (workspace / EXPERIMENT_HISTORY_FILENAME).read_text(encoding="utf-8")
            )
        self.assertEqual(actual, _initial_experiment_history(suite))
        self.assertEqual(actual["rounds"], [])

    def test_verifier_experiment_history_rejects_agent_changes(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        expected = _initial_experiment_history(suite)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / EXPERIMENT_HISTORY_FILENAME
            path.write_text(json.dumps({**expected, "rounds": [{"fake": True}]}))
            with self.assertRaisesRegex(MeshDataError, "Verifier-owned"):
                _assert_experiment_history_unchanged(path, expected)

    def test_experiment_record_preserves_outcome_and_detects_exact_repeat(self) -> None:
        earlier = SimpleNamespace(iteration=2, algorithm_sha256="same")
        current = SimpleNamespace(
            iteration=3,
            agent_summary="try a different cavity rule",
            algorithm="cavity rule",
            algorithm_sha256="same",
            code_changed=True,
            error=None,
            cases=(
                SimpleNamespace(status="improved"),
                SimpleNamespace(status="regressed"),
            ),
        )
        repeated_from = _repeated_algorithm_origin(current, [earlier])
        record = _experiment_record(
            current,
            [{"point_count": 100, "best_mean_obtuse": 4.0}],
            feedback="trusted score",
            repeated_from_round=repeated_from,
        )
        self.assertEqual(repeated_from, 2)
        self.assertEqual(record["outcome"], "mixed")
        self.assertEqual(record["repeated_algorithm_from_round"], 2)
        self.assertEqual(record["case_status_counts"]["improved"], 1)

    def test_plateau_exhausts_one_strategy_family_but_not_a_new_family(self) -> None:
        def round_with(algorithm: str, count: int):
            return SimpleNamespace(
                algorithm=algorithm,
                cases=(
                    SimpleNamespace(
                        status="improved",
                        best=SimpleNamespace(obtuse_count=count),
                    ),
                ),
            )

        midpoint_rounds = [
            round_with("longest-edge midpoint repair", count) for count in (100, 99, 98)
        ]
        switched_rounds = [
            *midpoint_rounds[:2],
            round_with("global warped-row reconstruction", 98),
        ]
        self.assertEqual(_strategy_family(midpoint_rounds[0]), "local-edge-refinement")
        self.assertEqual(_strategy_family(switched_rounds[-1]), "global-row-reconstruction")
        self.assertTrue(_strategy_exit_required(midpoint_rounds))
        self.assertFalse(_strategy_exit_required(switched_rounds))

        latest = midpoint_rounds[-1]
        latest.iteration = 3
        latest.code_changed = True
        latest.error = None
        feedback = _feedback(
            latest,
            [
                {
                    "point_count": 100,
                    "case_count": 1,
                    "raw_mean_obtuse": 98.0,
                    "raw_mean_added": 4.0,
                    "raw_mean_angle_excess": 8.0,
                    "feasible_count": 0,
                    "best_mean_obtuse": 98.0,
                    "best_mean_added": 4.0,
                    "best_max_angle": 101.0,
                    "statuses": {
                        "improved": 1,
                        "matched-best": 0,
                        "regressed": 0,
                        "invalid": 0,
                    },
                }
            ],
            history=midpoint_rounds,
        )
        self.assertIn("MANDATORY STRATEGY EXIT", feedback)
        self.assertIn("whole-row reconstruction", feedback)

    def test_verifier_injects_full_history_and_recovers_from_tampering(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        optimizer = """#!/usr/bin/env python3
import json
import sys

problem = json.load(sys.stdin)
print(json.dumps({
    "algorithm": "submit no points",
    "cases": [{"id": case["id"], "added_points": []} for case in problem["cases"]],
}))
"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "agent-workspace"
            initialize_agent_workspace(suite, workspace)
            (workspace / "optimizer.py").write_text(optimizer, encoding="utf-8")
            verifier = MeshFeedbackVerifier(
                suite,
                workspace=workspace,
                algorithm_versions=root / "algorithm-versions",
                round_budget=2,
                timeout_s=30,
            )
            first = verifier.verify_batch(
                [
                    VerificationRequest(
                        "round-1",
                        suite.statement,
                        "first hypothesis",
                        metadata={"workflow_step_id": "evaluate"},
                    )
                ]
            )[0]
            self.assertEqual(first.verdict, "pass")
            self.assertIn("COMPLETE EXPERIMENT MEMORY", first.feedback)
            self.assertIn('"iteration":1', first.feedback)

            history_path = workspace / EXPERIMENT_HISTORY_FILENAME
            history_path.write_text('{"agent":"tampered"}\n', encoding="utf-8")
            second = verifier.verify_batch(
                [
                    VerificationRequest(
                        "round-2",
                        suite.statement,
                        "second hypothesis",
                        metadata={"workflow_step_id": "evaluate"},
                    )
                ]
            )[0]
            recovered = json.loads(history_path.read_text(encoding="utf-8"))

        self.assertEqual(second.verdict, "fail")
        self.assertIn("Verifier-owned", second.feedback)
        self.assertEqual(verifier.experiment_history_rounds, 2)
        self.assertEqual([record["iteration"] for record in recovered["rounds"]], [1, 2])
        self.assertEqual(recovered["rounds"][1]["outcome"], "invalid")

    def test_structure_hint_requires_two_non_improving_rounds(self) -> None:
        matched = SimpleNamespace(
            cases=(SimpleNamespace(status="matched-best", best=SimpleNamespace(obtuse_count=100)),)
        )
        improved = SimpleNamespace(
            cases=(SimpleNamespace(status="improved", best=SimpleNamespace(obtuse_count=50)),)
        )
        self.assertFalse(_needs_structure_hint([matched]))
        self.assertFalse(_needs_structure_hint([matched, improved]))
        self.assertTrue(_needs_structure_hint([matched, matched]))

    def test_structure_hint_detects_low_relative_gain(self) -> None:
        def round_with(count: int):
            result = SimpleNamespace(status="improved", best=SimpleNamespace(obtuse_count=count))
            return SimpleNamespace(cases=(result,))

        self.assertTrue(_needs_structure_hint([round_with(100), round_with(99), round_with(98)]))
        self.assertFalse(_needs_structure_hint([round_with(100), round_with(80), round_with(60)]))
        self.assertFalse(_needs_structure_hint([round_with(10), round_with(2), round_with(0)]))

    def test_suite_has_three_scales_and_held_out_cases(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        self.assertEqual(suite.generator_version, GENERATOR_VERSION)
        self.assertEqual([case.point_count for case in suite.training_cases], [100, 300, 1000])
        self.assertEqual([case.point_count for case in suite.display_cases], [100, 300, 1000])
        self.assertEqual(len(suite.evaluation_cases), 9)

    def test_generator_is_deterministic_unique_and_bounded(self) -> None:
        for case in load_suite(INSTANCE_PATH).cases:
            geometry = generate_geometry(case)
            self.assertEqual(geometry, generate_geometry(case))
            self.assertEqual(len(geometry.fixed_points), case.point_count)
            self.assertEqual(len(set(geometry.fixed_points)), case.point_count)
            self.assertTrue(
                all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in geometry.fixed_points)
            )
            self.assertTrue(set(geometry.domain_polygon).issubset(geometry.fixed_points))

    def test_warped_instances_have_private_zero_obtuse_completions(self) -> None:
        for case in load_suite(INSTANCE_PATH).cases:
            geometry = generate_geometry(case)
            points = geometry.fixed_points
            self.assertEqual(
                len(geometry.completion_certificate),
                case.scaffold_shape[0] * case.scaffold_shape[1] - case.point_count,
            )
            certificate = score_mesh(
                points,
                iteration=1,
                label="private certificate",
                added_points=geometry.completion_certificate,
            )
            self.assertEqual(certificate.obtuse_count, 0)
            self.assertGreater(len({round(point[0], 10) for point in points}), 0.9 * len(points))
            self.assertGreater(len({round(point[1], 10) for point in points}), 0.65 * len(points))

    def test_zero_added_points_match_the_trusted_baseline(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        payload = {
            "algorithm": "submit no points",
            "cases": [{"id": case.id, "added_points": []} for case in suite.evaluation_cases],
        }
        _, scored = parse_and_score_candidate(suite.evaluation_cases, payload, iteration=1)
        baselines = baseline_meshes(suite.evaluation_cases)
        self.assertTrue(
            all(
                candidate_status(scored[case.id], baselines[case.id]) == "matched-best"
                for case in suite.evaluation_cases
            )
        )

    def test_parser_rejects_points_outside_the_square(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        payload = {
            "algorithm": "invalid",
            "cases": [
                {"id": case.id, "added_points": [[1.1, 0.5]]} for case in suite.evaluation_cases
            ],
        }
        with self.assertRaisesRegex(MeshDataError, "unit square"):
            parse_and_score_candidate(suite.evaluation_cases, payload, iteration=1)

    def test_parser_accepts_freely_placed_points_inside_the_hull(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        cases = suite.evaluation_cases
        payload = {
            "algorithm": "place one centroid",
            "cases": [
                {
                    "id": case.id,
                    "added_points": [
                        [
                            sum(point[0] for point in generate_geometry(case).fixed_points)
                            / case.point_count,
                            sum(point[1] for point in generate_geometry(case).fixed_points)
                            / case.point_count,
                        ]
                    ],
                }
                for case in cases
            ],
        }
        _, scored = parse_and_score_candidate(cases, payload, iteration=1)
        self.assertEqual(set(scored), {case.id for case in cases})

    def test_parser_rejects_points_outside_the_original_hull(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        payload = {
            "algorithm": "invalid",
            "cases": [
                {"id": case.id, "added_points": [[0.0, 0.0]]} for case in suite.evaluation_cases
            ],
        }
        with self.assertRaisesRegex(MeshDataError, "original hull"):
            parse_and_score_candidate(suite.evaluation_cases, payload, iteration=1)

    def test_published_replay_is_real_when_present(self) -> None:
        replay = (
            REPOSITORY_ROOT
            / "examples"
            / "basic"
            / "replay"
            / "bundles"
            / "math"
            / "non-obtuse-mesh"
            / "run-data.js"
        )
        if not replay.exists():
            self.skipTest("real feedback run has not been published yet")
        prefix = "window.MESH_SCALE_RUN="
        text = replay.read_text(encoding="utf-8")
        payload = json.loads(text.removeprefix(prefix).removesuffix(";\n"))
        self.assertEqual(payload["schema_version"], 7)
        self.assertEqual(payload["source"], "alphaapollo_feedback_loop_external_codex")
        self.assertEqual(payload["run"]["agent_invocations"], 12)
        self.assertEqual(payload["run"]["experiment_memory"]["recorded_rounds"], 12)
        self.assertTrue(all("repair_candidates" not in case for case in payload["cases"]))


if __name__ == "__main__":
    unittest.main()
