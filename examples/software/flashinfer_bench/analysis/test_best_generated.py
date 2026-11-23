import unittest

from best_generated import summarize


def row(seed, number, speed, good=True):
    return dict(
        method="m",
        task="t",
        seed=seed,
        record={
            "round": number,
            "official_valid": good,
            "feedback": {
                "all_workloads_correct": good,
                "workload_metrics": [
                    {
                        "uuid": "w",
                        "status": "PASSED",
                        "reference_latency_ms": speed,
                        "latency_ms": 1,
                    }
                ],
            },
        },
    )


class StatisticsTests(unittest.TestCase):
    def test_no_floor_sample_std_and_carry_incumbent(self):
        rows = [row(0, 1, 0.5), row(0, 2, 0.1, False), row(1, 1, 0.6), row(2, 1, 0.7)]
        points, cells = summarize(
            rows, methods=["m"], tasks=["t"], seeds=[0, 1, 2], rounds=10, baselines={}
        )
        self.assertEqual(points[1]["best_generated_speedup"], 0.5)
        self.assertAlmostEqual(cells[0]["avg"], 0.6)
        self.assertAlmostEqual(cells[0]["std"], 0.1)
        self.assertFalse(cells[0]["complete"])

    def test_missing_seed_is_not_a_final_zero_score(self):
        _, cells = summarize(
            [row(0, 1, 0.5)], methods=["m"], tasks=["t"], seeds=[0, 1, 2], rounds=10, baselines={}
        )
        self.assertIsNone(cells[0]["avg"])
