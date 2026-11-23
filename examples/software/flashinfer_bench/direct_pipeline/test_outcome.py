import json
import unittest

from outcome import classify


class OutcomeTests(unittest.TestCase):
    def test_complete_candidate_error_does_not_become_official_score(self):
        report = {
            "scorable": False,
            "category": "candidate_format_error",
            "candidate_error": "empty source",
        }
        kind, feedback = classify({"metadata": {"flashinfer": report}})
        self.assertEqual(kind, "candidate_failure")
        self.assertEqual(feedback["search_reward"], 0)
        self.assertFalse(report["scorable"])

    def test_missing_evidence_and_infrastructure_block(self):
        report = {
            "scorable": False,
            "workloads": [{"status": "RUNTIME_ERROR"}],
            "expected_workloads": 1,
            "observed_traces": 1,
            "counts": {},
        }
        with self.assertRaises(RuntimeError):
            classify({"metadata": {"flashinfer": report}})
        result = {
            "metadata": {"flashinfer": report},
            "workspace_file_contents": {
                "flashinfer/traces.json": json.dumps(
                    [{"evaluation": {"log": "CUDA out of memory"}}]
                )
            },
        }
        with self.assertRaises(RuntimeError):
            classify(result)
