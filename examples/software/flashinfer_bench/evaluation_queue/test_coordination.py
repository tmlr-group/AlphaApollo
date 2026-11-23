import json
import tempfile
import unittest
from pathlib import Path

import coordination


class CoordinationTests(unittest.TestCase):
    def test_group_membership_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "group.json"
            config = {"directory": d, "members": [{"queue": d + "/q", "reason": "experiment"}]}
            p.write_text(json.dumps(config))
            self.assertEqual(coordination.load(p, d + "/q", "experiment"), config)
            with self.assertRaises(ValueError):
                coordination.load(p, d + "/other", "experiment")
            config["members"] *= 2
            p.write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                coordination.load(p, d + "/q", "experiment")
            self.assertIsNone(coordination.load(None, d, "any"))
