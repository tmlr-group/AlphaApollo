import hashlib
import tempfile
import unittest
from pathlib import Path

from package_probe import package


class PackagingTests(unittest.TestCase):
    def test_exact_prefix_and_explicit_readonly_oracle(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "candidate.py"
            raw = b"def run(x): return x\n"
            source.write_bytes(raw)
            payload = dict(
                original_sha256=hashlib.sha256(raw).hexdigest(),
                reference_sha256=hashlib.sha256(raw).hexdigest(),
                definition=dict(reference=raw.decode()),
                resolved_eval_config=dict(warmup_runs=3, iterations=100, num_trials=5),
                task="t",
                method="m",
                seed=0,
                round=1,
            )
            output = source.with_name("probe.py")
            with self.assertRaises(ValueError):
                package(source, payload, output)
            payload["reference_reads_inputs_only"] = True
            result = package(source, payload, output)
            self.assertTrue(output.read_bytes().startswith(raw))
            self.assertFalse(result["timing_valid"])
            with self.assertRaises(FileExistsError):
                package(source, payload, output)
