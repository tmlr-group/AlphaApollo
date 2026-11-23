import json
import tempfile
import unittest
from pathlib import Path

from prepare_grid import prepare


class GridTests(unittest.TestCase):
    def test_unique_nine_and_no_overwrite(self):
        config = json.loads(Path(__file__).with_name("config.example.json").read_text())
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "grid"
            rows = prepare(config, root)
            self.assertEqual(len({(r["task_id"], r["seed"]) for r in rows}), 9)
            with self.assertRaises(FileExistsError):
                prepare(config, root)

    def test_custom_gemm_does_not_relax_other_tasks(self):
        import json
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            config = json.loads(Path(__file__).with_name("config.example.json").read_text())
            chains = prepare(config, Path(directory) / "grid", custom_gemm=True)
            for chain in chains:
                saved = json.loads(Path(chain["config"]).read_text())
                self.assertEqual(
                    "numerical_protocol" in saved, chain["task_id"] == "gemm_n128_k2048"
                )
