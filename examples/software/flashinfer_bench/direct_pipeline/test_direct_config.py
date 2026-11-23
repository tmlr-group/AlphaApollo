import unittest

from direct_config import native_config

CONFIG = dict(
    seed=0,
    rounds=10,
    context_limit=131072,
    top_k=20,
    temperature=1,
    top_p=0.95,
    thinking="medium",
    model="test",
    api_base="http://localhost/v1",
    run_id="test",
)


class ConfigTests(unittest.TestCase):
    def test_native_budget_and_sampling(self):
        c = native_config(CONFIG, 100)
        self.assertEqual(c["max_tokens"], 130972)
        self.assertEqual(c["extra_body"], {"seed": 0, "top_k": 20, "reasoning_effort": "medium"})
        self.assertEqual(c["max_retries"], 0)

    def test_refuses_invalid_budget_and_secret(self):
        for count in (0, True, 131072):
            with self.assertRaises(ValueError):
                native_config(CONFIG, count)
        with self.assertRaises(ValueError):
            native_config(dict(CONFIG, api_key="secret"), 10)
