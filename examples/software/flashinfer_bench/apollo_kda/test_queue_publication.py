"""Exercise competing queue deliveries and owned-temporary cleanup on CPU."""

import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from queue_profile import publish_request


class QueuePublicationTests(unittest.TestCase):
    def race(self, path, requests):
        ready = threading.Barrier(len(requests), timeout=5)

        def publish(request):
            ready.wait()
            try:
                publish_request(path, request)
                return True
            except ValueError:
                return False

        with ThreadPoolExecutor(max_workers=len(requests)) as pool:
            return list(pool.map(publish, requests))

    def test_concurrent_identical_deliveries_share_one_complete_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ("a" * 32 + ".json")
            request = {"id": path.stem, "harness_source": "测" * 10000}
            self.assertEqual(self.race(path, [request] * 8), [True] * 8)
            self.assertEqual(json.loads(path.read_text()), request)
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_conflicting_publishers_have_exactly_one_winner(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ("b" * 32 + ".json")
            requests = [{"id": path.stem, "harness_source": str(i)} for i in range(8)]
            outcomes = self.race(path, requests)
            self.assertEqual(sum(outcomes), 1)
            self.assertEqual(json.loads(path.read_text()), requests[outcomes.index(True)])
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_failed_publish_removes_only_its_own_temporary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ("c" * 32 + ".json")
            retained = path.with_suffix(".tmp")
            retained.write_text("old interrupted delivery evidence")
            with patch("queue_profile.os.link", side_effect=OSError("fixture link failure")):
                with self.assertRaisesRegex(OSError, "fixture link failure"):
                    publish_request(path, {"id": path.stem})
            self.assertEqual(list(Path(tmp).iterdir()), [retained])
            self.assertEqual(retained.read_text(), "old interrupted delivery evidence")
            publish_request(path, {"id": path.stem})
            self.assertEqual(json.loads(path.read_text()), {"id": path.stem})
            self.assertTrue(retained.exists())


if __name__ == "__main__":
    unittest.main()
