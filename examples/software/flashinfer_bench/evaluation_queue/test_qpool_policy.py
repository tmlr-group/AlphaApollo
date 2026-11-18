import os
import unittest

os.environ.setdefault("FLASHINFER_QPOOL_REASON", "constructed-test-run")
from qpool_worker import REASON, USER, acquisition_decision, owned_holds
from queue_state import eligible_gpu


class PolicyTests(unittest.TestCase):
    def test_gpu_shape_is_fail_closed(self):
        self.assertTrue(eligible_gpu({"name": "NVIDIA A100-PCIE-40GB", "memory_total": 40960}))
        for name, memory in [
            ("NVIDIA A800", 40960),
            ("NVIDIA A100-PCIE-40GB", 81920),
            ("NVIDIA A100-PCIE-40GB", 0),
        ]:
            self.assertFalse(eligible_gpu({"name": name, "memory_total": memory}))

    def setUp(self):
        self.host = {"gpus": []}
        self.mine = {"gpus": []}

    def test_empty_never_releases_or_requests(self):
        self.assertEqual(acquisition_decision([], self.host, self.mine, {}, 1000), "idle_keep_hold")

    def test_single_request(self):
        self.assertEqual(acquisition_decision([1], self.host, self.mine, {}, 1000), "request")

    def test_ambiguous_inflight_not_reissued(self):
        self.assertEqual(
            acquisition_decision(
                [1], self.host, self.mine, {"request_pending": {"time": 900}}, 1000
            ),
            "reconcile_request",
        )

    def test_other_request_not_overwritten(self):
        self.assertEqual(
            acquisition_decision([1], self.host, {"gpus": [2]}, {}, 1000), "wait_existing_request"
        )

    def test_only_owned_reason(self):
        g = {"uuid": "a", "hold": {"user": USER, "reason": REASON}}
        self.host["gpus"] = [g]
        self.assertEqual(acquisition_decision([1], self.host, self.mine, {}, 1000), "reuse")
        self.assertEqual(acquisition_decision([], self.host, self.mine, {}, 1000), "idle_keep_hold")
        g["hold"]["reason"] = "another experiment"
        self.assertEqual(owned_holds(self.host), [])

    def test_reserved_or_foreign_not_claimed(self):
        self.host["gpus"] = [
            {"hold": {"user": USER, "reason": REASON}, "reserved": {"by": "someone"}},
            {"hold": {"user": "another", "reason": REASON}},
        ]
        self.assertEqual(owned_holds(self.host), [])


if __name__ == "__main__":
    unittest.main()
