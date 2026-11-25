"""Cache contract tests without a GPU or candidate execution."""

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE = Path(__file__).parent / "runtime" / "reference_cache.py"
spec = importlib.util.spec_from_file_location("reference_cache_test_target", MODULE)
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)


class CacheTests(unittest.TestCase):
    def test_identity_miss_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            key = {"workload": "one", "gpu": "A100", "config": {"trials": 3}}
            self.assertIsNone(cache.read_entry(tmp, key))
            cache.write_entry(tmp, key, 1.2)
            self.assertEqual(cache.read_entry(tmp, key)["latency_ms"], 1.2)
            self.assertIsNone(cache.read_entry(tmp, {**key, "gpu": "A800"}))
            for invalid in (0, -1, float("inf"), float("nan")):
                with self.assertRaises(RuntimeError):
                    cache.write_entry(tmp, key, invalid)
            path = Path(tmp) / (cache.digest(key) + ".json")
            value = json.loads(path.read_text())
            value["latency_ms"] = True
            path.write_text(json.dumps(value))
            with self.assertRaises(RuntimeError):
                cache.read_entry(tmp, key)

    def test_gpu_uuid_is_provenance_not_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            key = {"gpu": "NVIDIA A100-PCIE-40GB", "workload": "one"}
            with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "card-a"}):
                cache.write_entry(tmp, key, 1.2)
            with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "card-b"}):
                result = cache.read_entry(tmp, key)
            self.assertEqual(result["source_gpu_uuid"], "card-a")
            self.assertEqual(result["latency_ms"], 1.2)

    def test_content_hash_changes_for_input_and_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "inputs.safetensors"
            p.write_bytes(b"first")
            before = cache.tree_digest(tmp)
            p.write_bytes(b"other")
            self.assertNotEqual(before, cache.tree_digest(tmp))

    def test_hit_recomputes_reference_outputs_and_injects_only_latency(self):
        class Model:
            profile_baseline = True

            def model_dump(self, **kw):
                return {"profile_baseline": self.profile_baseline, "num_trials": 3}

            def model_copy(self, update):
                value = Model()
                value.__dict__.update(update)
                return value

        calls = []

        class Worker:
            def run_ref(self, definition, workload, cfg, root):
                calls.append(cfg.model_dump())
                self._baselines = {"h": types.SimpleNamespace(outputs=["fresh"], mean_latency_ms=0)}
                return "h"

        fake = types.ModuleType("flashinfer_bench.bench.runner.isolated_runner")
        fake.SubprocessWorker = Worker
        with (
            patch.dict(sys.modules, {fake.__name__: fake}),
            patch.object(cache, "read_entry", return_value={"latency_ms": 2.5}),
            patch.object(cache, "Path") as paths,
        ):
            cache.install({"gpu": "A100"})
            worker = Worker()
            self.assertEqual(worker.run_ref(Model(), Model(), Model()), "h")
            self.assertEqual(calls, [{"profile_baseline": False, "num_trials": 3}])
            self.assertEqual(worker._baselines["h"].outputs, ["fresh"])
            self.assertEqual(worker._baselines["h"].mean_latency_ms, 2.5)
            paths.assert_called()
        # An absent cache in candidate mode must not silently change the scoring denominator.
        with patch.object(cache, "read_entry", return_value=None):
            with self.assertRaises(RuntimeError):
                worker.run_ref(Model(), Model(), Model())
        self.assertEqual(len(calls), 1)

    def test_candidate_mount_is_read_only(self):
        from worker_sandbox import command

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = {
                k: "/frozen/" + k
                for k in ("python", "envlibs", "modellibs", "diana", "core", "official", "dataset")
            }
            for script, expected in [
                ("score_one.py", "--ro-bind"),
                ("prepare_reference.py", "--bind"),
            ]:
                args = command(root, root, None, assets, script, "/trusted-cache")
                idx = args.index("/trusted-cache")
                self.assertEqual(
                    args[idx - 1 : idx + 2], [expected, "/trusted-cache", "/reference-cache"]
                )


if __name__ == "__main__":
    unittest.main()
