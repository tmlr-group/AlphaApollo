"""Native harness policy conversion and Apollo's thin transport/evidence boundary."""

import numpy as np
import pytest

from alphaapollo.domains.robotics.policy.serving.robodojo_server import (
    CountedPolicy,
    checkpoint_identity,
)


def test_native_predictor_receives_observation_without_a_second_preprocessor():
    pytest.importorskip("vla_eval")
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


@pytest.mark.parametrize(
    "options, max_batch, policy_name, buckets",
    [
        ({}, 3, "power_of_two", [1, 2, 3]),
        ({"fixed_max_batch": False}, 3, "power_of_two", [1, 2, 3]),
        ({"fixed_max_batch": True}, 2, "fixed_max_batch", [2]),
        ({"fixed_max_batch": True}, 5, "fixed_max_batch", [5]),
    ],
)
def test_shared_serve_records_the_actual_sampler_configuration(
    monkeypatch, tmp_path, options, max_batch, policy_name, buckets
):
    import json
    import sys
    from types import SimpleNamespace

    from alphaapollo.domains.robotics.policy.serving import robodojo_server

    model_policy = SimpleNamespace(_sample_kwargs={}, _rng=None)
    identity = {"checkpoint_sha256": "a" * 64}
    monkeypatch.setattr(robodojo_server, "checkpoint_identity", lambda _: identity)
    monkeypatch.setattr(
        robodojo_server.harness,
        "resolve",
        lambda *args: lambda **kwargs: SimpleNamespace(_policy=model_policy),
    )
    seen = []

    class Service:
        def __init__(self, engine, *, metadata, **kwargs):
            self.metadata = {**metadata, "service_id": "fixture", "max_batch": max_batch}
            seen.append((engine, self.metadata))

        def serve_forever(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "alphaapollo.domains.robotics.policy.serving.harness",
        SimpleNamespace(SharedPolicyService=Service),
    )
    output = tmp_path / "identity.json"
    robodojo_server.serve(
        checkpoint="fixture",
        identity_output=output,
        shared=True,
        port=18001,
        harness_port=18002,
        max_batch=max_batch,
        **options,
    )
    engine, metadata = seen[0]
    assert engine.buckets == buckets
    assert engine.sampler_bucket_policy == policy_name
    assert metadata["sampler_bucket_policy"] == policy_name
    assert metadata["sampler_buckets"] == buckets
    assert metadata["warmup_inferences"] == 1
    assert json.loads(output.read_text()) == metadata
