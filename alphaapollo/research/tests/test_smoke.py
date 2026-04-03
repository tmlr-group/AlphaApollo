"""End-to-end smoke tests for Phase 1.

These tests require:
- Docker daemon running
- Qwen2.5-7B serving via ray_serve_llm.py at localhost:8000
- pip install swebench terminal-bench

Run with:
    pytest alphaapollo/research/tests/test_smoke.py -v -m smoke
"""
import pytest


def test_smoke_test_module_importable():
    """smoke_test.py module is importable without any services running."""
    from alphaapollo.research.sandbox import smoke_test  # noqa: F401
    assert smoke_test is not None


def test_splits_module_importable():
    """splits.py module is importable."""
    from alphaapollo.research.sandbox.splits import generate_split
    assert generate_split is not None


@pytest.mark.smoke
def test_swebench_smoke_test():
    """Full SWE-bench end-to-end smoke test. Requires Docker + vLLM."""
    pytest.skip("not implemented yet — requires Docker + vLLM + swebench package")


@pytest.mark.smoke
def test_terminalbench_smoke_test():
    """Full TerminalBench end-to-end smoke test. Requires Docker + vLLM."""
    pytest.skip("not implemented yet — requires Docker + vLLM + terminal-bench package")
