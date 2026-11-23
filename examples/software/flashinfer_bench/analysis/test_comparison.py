import json
import tempfile
import unittest
from pathlib import Path

from comparison import build
from test_best_generated import row


class ExportTests(unittest.TestCase):
    def test_partial_export_preserves_subunit_speedups_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / "snapshot.json"
            chains = []
            for seed in range(3):
                record = row(seed, 1, 0.5)["record"]
                record["source_sha256"] = "a" * 64
                chains.append(dict(task="t", seed=seed, rows=[record]))
            snapshot.write_text(json.dumps(dict(chains=chains)))
            config = dict(
                sources=[dict(path=str(snapshot), method="m", tasks=["t"])],
                methods=["m"],
                tasks=["t"],
                seeds=[0, 1, 2],
                rounds=10,
                reference_tasks=["t"],
                protocol_note="Archived reference denominator.",
            )
            points, cells = build(config, root / "output")
            self.assertEqual(cells[0]["avg"], 0.5)
            self.assertEqual(len(points), 3)
            self.assertIn("partial", (root / "output/comparison.md").read_text())
            with self.assertRaises(FileExistsError):
                build(config, root / "output")
