import json
import tempfile
import unittest
from pathlib import Path

from collect import IDENTITY, PREFIX, collect


class CoverageTests(unittest.TestCase):
    def test_missing_failed_and_conflicting_records(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "log"
            identity = dict(zip(IDENTITY, ["t", "m", 0, 1, "a" * 64, "b" * 64], strict=True))
            manifest = dict(
                **identity,
                workload_uuids=["w"],
                numerical_protocol=dict(atol=0.01),
                logs=[dict(path=str(log), workload_uuid="w")],
            )
            records = [
                dict(
                    **identity,
                    native_trial_slot=s,
                    observed_call=c,
                    timing_valid=False,
                    atol=0.01,
                    status="passed",
                )
                for s in range(1, 6)
                for c in (5, 104)
            ]

            def write(items):
                log.write_text("\n".join(PREFIX + json.dumps(r) for r in items))

            write(records[:-1])
            self.assertEqual(collect(manifest)["status"], "incomplete")
            write(records)
            self.assertEqual(collect(manifest)["status"], "passed")
            records[-1]["status"] = "incorrect"
            write(records)
            self.assertEqual(collect(manifest)["status"], "failed")
            write(records + [{**records[-1], "status": "passed"}])
            with self.assertRaises(ValueError):
                collect(manifest)
