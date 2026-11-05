"""Native harness policy conversion and Apollo's thin transport/evidence boundary."""

import numpy as np
import pytest

from alphaapollo.domains.robotics.policy.serving.robodojo_server import (
    CountedPolicy,
    checkpoint_identity,
)


def test_native_predictor_receives_observation_without_a_second_preprocessor():
    from vla_eval.model_servers.robodojo_pi05 import RoboDojoPi05ModelServer

    calls = []

    class Policy:
        def infer(self, obs):
            calls.append(obs)
            return {"actions": np.zeros((50, 14), np.float32)}

    model = RoboDojoPi05ModelServer.__new__(RoboDojoPi05ModelServer)
    model._policy = Policy()
    model._warmup()
    wrapper = CountedPolicy(model, {"checkpoint_sha256": "a" * 64})
    images = {
        name: np.full((480, 640, 3), i, np.uint8)
        for i, name in enumerate(("cam_head", "cam_left_wrist", "cam_right_wrist"))
    }
    for index in range(2):
        result = wrapper.infer(dict(images=images, state=np.arange(14), prompt="build the tower"))
        assert result["actions"].shape == (50, 14)
        assert result["policy_identity"]["inference_index"] == index
    assert len(calls) == 3
    assert calls[0]["prompt"] == "warmup"
    assert calls[1]["prompt"] == "build the tower"
    assert calls[1]["state"].dtype == np.float32
    assert calls[1]["images"]["cam_high"].shape == (3, 480, 640)


def test_checkpoint_content_identity_includes_normalizer(tmp_path):
    (tmp_path / "params").mkdir()
    (tmp_path / "params/weights").write_bytes(b"weights")
    norm = tmp_path / "assets/arx_x5_sim/norm_stats.json"
    norm.parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="norm_stats"):
        checkpoint_identity(tmp_path)
    norm.write_text("{}")
    first = checkpoint_identity(tmp_path)
    norm.write_text('{"changed": true}')
    assert checkpoint_identity(tmp_path)["checkpoint_sha256"] != first["checkpoint_sha256"]
