import dataclasses
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from generate import extract_code, generate
from test_direct_config import CONFIG


@dataclasses.dataclass
class Response:
    raw_output: str = "```python\nx = 1\n```"
    finish_reason: str = "stop"


class Agent:
    calls = 0

    def setup(self, config):
        self.config = config

    def solve(self, task):
        Agent.calls += 1
        return Response()


class GenerateTests(unittest.TestCase):
    def test_native_single_call_and_source(self):
        Agent.calls = 0
        with tempfile.TemporaryDirectory() as d:
            generate(
                CONFIG,
                {"task_id": "t", "prompt": "p"},
                d,
                agent_factory=Agent,
                task_factory=SimpleNamespace,
                tokenizer=lambda c, p: 10,
            )
            self.assertEqual(Agent.calls, 1)
            self.assertEqual((Path(d) / "candidate.py").read_text(), "x = 1\n")
            self.assertTrue((Path(d) / "response.json").exists())

    def test_does_not_extract_reasoning_or_partial_fence(self):
        self.assertEqual(extract_code(""), "")
        self.assertIn("```", extract_code("```python\nx=1"))
