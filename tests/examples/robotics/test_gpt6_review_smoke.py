"""The real-service probe has a deterministic local contract check."""

import argparse
import json

import pytest

from alphaapollo.common.execution.robotics import RobotAction
from alphaapollo.common.generation.vla import VLAResult
from examples.robotics.diagnostics import gpt6_review_smoke as probe
from tests.common.execution.robotics.test_hybrid_pose_vla import _ImagePoseEnv, _png
from tests.common.execution.robotics.test_libero_backend import _Suite, _task


@pytest.mark.parametrize("policy_steps", [21, 41, 44])
def test_probe_checks_real_runner_ledger_with_constructed_dependencies(
    monkeypatch, tmp_path, policy_steps
):
    native = _ImagePoseEnv(succeeds_after=1000)
    closed = []

    class Backend(probe._CountingBackend):
        def __init__(self, **options):
            options.pop("record_dir")
            super().__init__(
                **options,
                suite_loader=lambda *args: _Suite(),
                env_factory=lambda *args, **kwargs: native,
                image_encoder=_png,
            )

    class Policy:
        def __init__(self, **kwargs):
            pass

        def close(self):
            closed.append("policy")

    class Adapter:
        action_layout = probe.LiberoOpenPIAdapter.action_layout

        def __init__(self, **kwargs):
            pass

        def infer(self, *, observation, prompt):
            return VLAResult(
                actions=tuple(
                    RobotAction(kind="continuous", arguments={"values": [0.01, 0, 0, 0, 0, 0, 1]})
                    for _ in range(10)
                ),
                provider="constructed-local-test",
                model="fixture",
            )

    monkeypatch.setattr(probe, "_CountingBackend", Backend)
    monkeypatch.setattr(probe, "OpenPIClientPolicy", Policy)
    monkeypatch.setattr(probe, "LiberoOpenPIAdapter", Adapter)
    task_path = tmp_path / "task.json"
    task_path.write_text(json.dumps(_task().to_dict()))
    output = tmp_path / "probe"
    summary = probe.run(
        argparse.Namespace(
            task_json=str(task_path),
            output_dir=str(output),
            asset_root=str(tmp_path),
            openpi_host="127.0.0.1",
            openpi_port=8000,
            checkpoint_identity="fixture",
            initial_state_index=0,
            simulator_seed=7,
            policy_steps=policy_steps,
        )
    )
    assert summary["status"] == "passed"
    assert summary["benchmark_score"] is None
    assert summary["planner"] == "scripted diagnostic; not GPT"
    assert summary["policy_steps"] == policy_steps
    assert summary["eef_actions"] == summary["backend_reset_calls"] == 1
    assert native.steps == policy_steps + 10
    assert closed == ["policy"]
    assert (output / "planner.jsonl").is_file()
    assert (output / "trajectory.json").is_file()
