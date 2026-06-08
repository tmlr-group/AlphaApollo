"""Tests for TerminalBenchEnv.

These tests require terminal-bench package and Docker daemon. Run with:
    pytest alphaapollo/research/tests/test_terminalbench_env.py -v -m terminalbench

To skip:
    pytest alphaapollo/research/tests/ -v -m "not terminalbench"
"""
import pytest


def _skip_if_no_terminal_bench():
    """Skip if terminal-bench is not installed."""
    try:
        import terminal_bench  # noqa: F401
    except ImportError:
        pytest.skip("terminal-bench not installed")


def test_import_terminalbench_env():
    """TerminalBenchEnv class is importable regardless of terminal-bench installation."""
    from alphaapollo.research.sandbox.terminalbench_env import TerminalBenchEnv
    assert TerminalBenchEnv is not None


def test_import_error_without_package(monkeypatch):
    """_import_terminal_bench raises ImportError with helpful message when package missing."""
    import builtins
    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == "terminal_bench":
            raise ImportError("No module named 'terminal_bench'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", mock_import)

    from alphaapollo.research.sandbox.terminalbench_env import _import_terminal_bench
    with pytest.raises(ImportError, match="terminal-bench"):
        _import_terminal_bench()


@pytest.mark.terminalbench
def test_execute_returns_env_result():
    """execute() returns an EnvResult when terminal-bench is available."""
    _skip_if_no_terminal_bench()
    pytest.skip("Requires live TerminalBench task — run manually")


@pytest.mark.terminalbench
def test_reset_works():
    """reset() does not raise when terminal-bench is available."""
    _skip_if_no_terminal_bench()
    pytest.skip("Requires live TerminalBench task — run manually")


@pytest.mark.terminalbench
def test_get_state_returns_state_snapshot():
    """get_state() returns a StateSnapshot when terminal-bench is available."""
    _skip_if_no_terminal_bench()
    pytest.skip("Requires live TerminalBench task — run manually")
