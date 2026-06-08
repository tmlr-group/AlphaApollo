"""Real-Docker smoke test for CLISandboxTrainingEnv (D-04).

Standalone proof that the cli_sandbox RL training env constructs, resets, and
steps correctly against a REAL Docker daemon — returning well-formed
BaseTextEnvStepOutput (non-empty observations, float reward, done flag) — and
that the underlying container is started and torn down cleanly with no leak.

This harness is intentionally NOT wired into the GPU RL main loop (D-04 is
scoped to the standalone env contract: CLISandboxTrainingEnv.reset/step/close
wrapping CLISandboxEnv per alphaapollo/core/environments/cli_sandbox/env.py).

Skips cleanly (does not fail) when the Docker daemon is unavailable, so the
file stays import-safe in the GPU-free regression net.

Run with Docker up:
    pytest alphaapollo/research/tests/test_cli_sandbox_docker_smoke.py -x -q -m docker
"""
from __future__ import annotations

import logging

import pytest

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level Docker availability gate — skip cleanly if daemon is down.
# ---------------------------------------------------------------------------
try:
    import docker as _docker_lib

    _docker_client = _docker_lib.from_env()
    _docker_client.ping()
except Exception as _exc:  # noqa: BLE001 — any failure means "Docker unavailable"
    pytest.skip(f"docker daemon unavailable: {_exc}", allow_module_level=True)

from alphaapollo.core.environments.cli_sandbox.env import CLISandboxTrainingEnv  # noqa: E402

DOCKER_IMAGE = "python:3.11-slim"
TASK_ID = "smoke-1"


def _running_container_ids() -> set[str]:
    """Snapshot the set of currently running container ids."""
    return {c.id for c in _docker_client.containers.list()}


@pytest.mark.docker
def test_cli_sandbox_reset_step_and_no_leak():
    """CLISandboxTrainingEnv constructs, resets, runs ~3 steps with well-formed
    output under real Docker, and leaves no leaked container behind close()."""
    pre_running = _running_container_ids()

    env = CLISandboxTrainingEnv(env_config={})
    try:
        # --- reset() must complete without raising and lazily build the sandbox ---
        env.reset(extras={
            "question": "print hello",
            "docker_image": DOCKER_IMAGE,
            "task_id": TASK_ID,
            "max_steps": 4,
        })
        assert env._sandbox is not None, "reset() must lazily construct the Docker sandbox"

        # --- step 1: bash command, well-formed non-terminal observation ---
        out1 = env.step("<bash_command>echo hi</bash_command>")
        assert out1["done"] is False
        assert out1["reward"] == 0.0
        assert isinstance(out1["observations"], list) and len(out1["observations"]) > 0
        msg1 = out1["observations"][0]
        assert "content" in msg1 and isinstance(msg1["content"], str) and msg1["content"]
        assert "hi" in msg1["content"], f"expected echo output 'hi' in observation, got: {msg1['content']!r}"
        logger.debug("step 1 observation: %s", msg1["content"])

        # --- step 2: another bash command, well-formed non-terminal observation ---
        out2 = env.step("<bash_command>pwd</bash_command>")
        assert out2["done"] is False
        assert out2["reward"] == 0.0
        assert isinstance(out2["observations"], list) and len(out2["observations"]) > 0
        msg2 = out2["observations"][0]
        assert "content" in msg2 and isinstance(msg2["content"], str) and msg2["content"]
        logger.debug("step 2 observation: %s", msg2["content"])

        # --- step 3: terminal answer, done True + float reward ---
        out3 = env.step("<answer>done</answer>")
        assert out3["done"] is True
        assert isinstance(out3["reward"], float)
        assert out3["reward"] in (0.0, 1.0)
        logger.debug("terminal reward: %s", out3["reward"])
    finally:
        env.close()

    # --- no leaked container: the set of running containers returns to baseline ---
    post_running = _running_container_ids()
    leaked = post_running - pre_running
    assert not leaked, f"env.close() left leaked running container(s): {leaked}"
