"""Job-shop problem and recorded-replay tests."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from examples.math.jobshop.problem import (
    GENERATOR_VERSION,
    ScheduleDataError,
    baseline_schedule,
    candidate_status,
    generate_jobs,
    generate_release_times,
    load_suite,
    parse_and_score_candidate,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
TASK_ROOT = REPOSITORY_ROOT / "examples" / "math" / "jobshop"
INSTANCE_PATH = TASK_ROOT / "instances" / "suite.json"


def _baseline_payload(cases):
    return {
        "algorithm": "sequential first-fit baseline",
        "cases": [
            {
                "id": case.id,
                "assignments": [
                    {
                        "job": item.job,
                        "operation": item.operation,
                        "machine": item.machine,
                        "start": item.start,
                    }
                    for item in baseline_schedule(case).assignments
                ],
            }
            for case in cases
        ],
    }


class JobShopTests(unittest.TestCase):
    def test_suite_scales_by_operations_without_excess_machine_rows(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        self.assertEqual(suite.generator_version, GENERATOR_VERSION)
        self.assertEqual(
            [(case.operation_count, case.machine_count) for case in suite.training_cases],
            [(100, 10), (300, 20), (1000, 40)],
        )
        self.assertEqual(len(suite.evaluation_cases), 9)

    def test_generator_is_deterministic_and_has_exact_operation_counts(self) -> None:
        for case in load_suite(INSTANCE_PATH).cases:
            jobs = generate_jobs(case)
            self.assertEqual(jobs, generate_jobs(case))
            self.assertEqual(sum(len(job) for job in jobs), case.operation_count)
            self.assertTrue(all(len(operation.eligible) == 4 for job in jobs for operation in job))
            releases = generate_release_times(case)
            self.assertEqual(releases, generate_release_times(case))
            self.assertEqual(len(releases), len(jobs))

    def test_baseline_round_trip_is_valid_and_matches_itself(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        payload = _baseline_payload(suite.evaluation_cases)
        _, scored = parse_and_score_candidate(suite.evaluation_cases, payload, iteration=1)
        for case in suite.evaluation_cases:
            self.assertEqual(
                candidate_status(scored[case.id], baseline_schedule(case)), "matched-best"
            )

    def test_parser_rejects_machine_overlap(self) -> None:
        suite = load_suite(INSTANCE_PATH)
        cases = (suite.evaluation_cases[0],)
        payload = _baseline_payload(cases)
        assignments = payload["cases"][0]["assignments"]
        first = assignments[0]
        jobs = generate_jobs(cases[0])
        target = next(
            item
            for item in assignments[1:]
            if first["machine"] in dict(jobs[item["job"]][item["operation"]].eligible)
        )
        target["machine"] = first["machine"]
        target["start"] = first["start"]
        with self.assertRaisesRegex(ScheduleDataError, "overlap|precedence"):
            parse_and_score_candidate(cases, payload, iteration=1)

    def test_published_replay_is_real_when_present(self) -> None:
        replay = (
            REPOSITORY_ROOT
            / "examples"
            / "basic"
            / "replay"
            / "bundles"
            / "math"
            / "jobshop"
            / "run-data.js"
        )
        if not replay.exists():
            self.skipTest("real feedback run has not been published yet")
        text = replay.read_text(encoding="utf-8")
        payload = json.loads(text.removeprefix("window.JOBSHOP_SCALE_RUN=").removesuffix(";\n"))
        self.assertEqual(payload["source"], "alphaapollo_feedback_loop_external_codex")
        self.assertEqual(payload["run"]["agent_invocations"], 10)


if __name__ == "__main__":
    unittest.main()
