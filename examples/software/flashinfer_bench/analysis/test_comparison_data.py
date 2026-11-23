import json
import tempfile
import unittest
from pathlib import Path

from comparison_data import load_sources


class SnapshotTests(unittest.TestCase):
    def test_explicit_seed_identity_and_duplicate_sources(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "snapshot.json"
            p.write_text(
                json.dumps(
                    {
                        "chains": [
                            {
                                "task": "t",
                                "seed": 2,
                                "rows": [
                                    {"round": 1, "source_sha256": "a" * 64, "official_valid": True}
                                ],
                            }
                        ]
                    }
                )
            )
            spec = {"path": str(p), "method": "Direct", "tasks": ["t"]}
            rows, provenance = load_sources([spec])
            self.assertEqual(rows[0]["seed"], 2)
            self.assertEqual(len(provenance[0]["sha256"]), 64)
            with self.assertRaises(ValueError):
                load_sources([spec, spec])
