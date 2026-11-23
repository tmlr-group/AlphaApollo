import unittest
from types import SimpleNamespace

from runtime.evaluation_policy import apply_policy
from runtime.reference_cache import identity


class Config:
    def __init__(self, values):
        self.values = values

    def model_dump(self, **kwargs):
        return self.values.copy()

    @classmethod
    def model_validate(cls, values):
        return cls(values)


class NumericalPolicyTests(unittest.TestCase):
    def test_explicit_override_changes_cache_identity_without_changing_defaults(self):
        base = dict(timeout_seconds=30, atol=0.01, rtol=0.01, required_matched_ratio=1.0)
        default = SimpleNamespace(config=Config(base))
        custom = SimpleNamespace(config=Config(base))
        apply_policy(default)
        report = apply_policy(
            custom,
            dict(
                task_id="gemm_n128_k2048",
                numerical_protocol=dict(atol=0.0625, rtol=0.01, required_matched_ratio=1.0),
            ),
        )
        self.assertEqual(default.config.values["atol"], 0.01)
        self.assertEqual(custom.config.values["atol"], 0.0625)
        self.assertEqual(report["numerical_policy"], "custom-gemm-atol-0.0625")
        self.assertNotEqual(
            identity({}, Config({}), Config({}), default.config),
            identity({}, Config({}), Config({}), custom.config),
        )
        with self.assertRaises(ValueError):
            apply_policy(
                default,
                dict(
                    task_id="other",
                    numerical_protocol=dict(atol=0.0625, rtol=0.01, required_matched_ratio=1.0),
                ),
            )
