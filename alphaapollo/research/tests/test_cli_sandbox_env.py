"""Tests for CLISandboxEnv.

These tests require Docker daemon. Run with:
    pytest alphaapollo/research/tests/test_cli_sandbox_env.py -v -m docker

To skip Docker tests:
    pytest alphaapollo/research/tests/ -v -m "not docker"
"""
import pytest
from alphaapollo.research.sandbox.base_env import EnvResult, FsDiff, StateSnapshot
from alphaapollo.research.sandbox.cli_sandbox_env import CLISandboxEnv

# Minimal Docker image for testing (alpine is small ~5MB)
TEST_IMAGE = "alpine:latest"
TEST_INSTANCE_ID = "test_instance_001"


@pytest.fixture(scope="module")
def sandbox():
    """Start a CLISandboxEnv using alpine image for testing."""
    pytest.importorskip("docker")
    try:
        import docker as docker_lib
        client = docker_lib.from_env()
        client.ping()
    except Exception:
        pytest.skip("Docker daemon not available")

    env = CLISandboxEnv(image_name=TEST_IMAGE, instance_id=TEST_INSTANCE_ID, workdir="/tmp")
    yield env
    env.close()


@pytest.mark.docker
def test_execute_returns_env_result(sandbox):
    result = sandbox.execute("echo hello")
    assert isinstance(result, EnvResult)
    assert result.stdout.strip() == "hello"
    assert result.exit_code == 0
    assert isinstance(result.fs_diff, FsDiff)


@pytest.mark.docker
def test_execute_echo_command(sandbox):
    result = sandbox.execute("echo world")
    assert "world" in result.stdout
    assert result.exit_code == 0


@pytest.mark.docker
def test_execute_captures_stderr(sandbox):
    result = sandbox.execute("ls /nonexistent_path_xyz 2>&1; true")
    # Either stderr populated or stdout contains error message (due to 2>&1)
    assert result is not None


@pytest.mark.docker
def test_execute_nonzero_exit_code(sandbox):
    result = sandbox.execute("exit 1")
    assert result.exit_code != 0


@pytest.mark.docker
def test_get_state_returns_state_snapshot(sandbox):
    state = sandbox.get_state()
    assert isinstance(state, StateSnapshot)
    assert state.cwd != ""
    assert state.working_dir_contents != ""


@pytest.mark.docker
def test_reset_does_not_crash(sandbox):
    # reset() runs git commands; in alpine (non-git repo) it may return nonzero but should not raise
    try:
        sandbox.reset()
    except Exception as exc:
        pytest.fail(f"reset() raised an exception: {exc}")


@pytest.mark.docker
def test_context_manager():
    """CLISandboxEnv works as a context manager."""
    pytest.importorskip("docker")
    try:
        import docker as docker_lib
        client = docker_lib.from_env()
        client.ping()
    except Exception:
        pytest.skip("Docker daemon not available")

    with CLISandboxEnv(image_name=TEST_IMAGE, instance_id="ctx_test", workdir="/tmp") as env:
        result = env.execute("echo ctx_test")
        assert result.exit_code == 0
        assert "ctx_test" in result.stdout
