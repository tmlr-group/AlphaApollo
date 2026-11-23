import hashlib
import unittest

from prompts import history_entry, render


class PromptTests(unittest.TestCase):
    def test_actual_templates_retain_code_and_feedback(self):
        task = {
            "metadata": {
                "flashinfer": {
                    "definition": {"name": "example", "inputs": {"x": {"dtype": "float16"}}}
                }
            }
        }
        source = "def run(x): return x\n"
        row = {
            "round": 1,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "feedback": {"speedup": 0.5},
        }
        prompt = render(task, [history_entry(1, source, row)])
        self.assertIn(source, prompt)
        self.assertIn("0.5", prompt)
        self.assertNotIn("file-editing tools", prompt)
        self.assertNotIn("brief status", prompt)
        self.assertIn("complete updated implementation as Python source", prompt)
        self.assertNotIn("available file-editing tools", render(task, []))
        with self.assertRaises(ValueError):
            history_entry(1, "changed", row)
