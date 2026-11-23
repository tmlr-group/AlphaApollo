import tempfile
import unittest
from pathlib import Path

from runner import run
from test_direct_config import CONFIG

TASK = {
    "task_id": "t",
    "metadata": {"flashinfer": {"definition": {"inputs": {"x": {"dtype": "float16"}}}}},
}
RESULT = {
    "correct": True,
    "metadata": {
        "flashinfer": {
            "scorable": True,
            "category": "valid",
            "workloads": [{"speedup_factor": 0.5}],
            "counts": {"passed": 1},
        }
    },
}


class RunnerTests(unittest.TestCase):
    def test_resume_avoids_regeneration_and_rejects_changed_config(self):
        calls = []

        def gen(config, request, folder):
            calls.append(request["prompt"])
            return dict(raw_output="x=1", finish_reason="stop", wall_time_sec=1)

        config = dict(
            CONFIG, rounds=2, timing_protocol={"warmup_runs": 3, "iterations": 100, "num_trials": 5}
        )
        with tempfile.TemporaryDirectory() as d:
            run(config, TASK, d, generate_call=gen, score_call=lambda *a: RESULT)
            run(config, TASK, d, generate_call=gen, score_call=lambda *a: RESULT)
            self.assertEqual(len(calls), 2)
            self.assertIn("x=1", calls[1])
            with self.assertRaises(ValueError):
                run(dict(config, seed=1), TASK, d)
            (Path(d) / "rounds/round-01/candidate.py").write_text("corrupt")
            with self.assertRaises(ValueError):
                run(config, TASK, d)


class ContinuationTests(unittest.TestCase):
    def test_candidate_zero_advances_with_error_feedback(self):
        import json

        prompts = []
        failed = {
            "metadata": {
                "flashinfer": {
                    "scorable": False,
                    "category": "candidate_format_error",
                    "candidate_error": "empty candidate",
                }
            }
        }
        outcomes = iter([failed, RESULT])

        def gen(c, r, f):
            prompts.append(r["prompt"])
            return dict(raw_output="x=1", finish_reason="stop", wall_time_sec=1)

        config = dict(CONFIG, rounds=2, timing_protocol={})
        with tempfile.TemporaryDirectory() as d:
            run(config, TASK, d, generate_call=gen, score_call=lambda *a: next(outcomes))
            row = json.loads((Path(d) / "rounds/round-01/result.json").read_text())
            self.assertFalse(row["official_valid"])
            self.assertEqual(row["search_reward"], 0)
            self.assertIn("empty candidate", prompts[1])
