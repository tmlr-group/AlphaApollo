"""CPU JAX with a constructed sampler; no checkpoint/GPU numerical parity claim."""

from types import SimpleNamespace

import numpy as np
import pytest

from alphaapollo.domains.robotics.policy.serving.openpi_batch import OpenPIBatchPolicy


def test_rng_and_per_sample_transforms_match_serial_across_batch_shapes(openpi_policy):
    policy = openpi_policy
    serial = OpenPIBatchPolicy(policy, max_batch=1, checkpoint_sha256="a" * 64)
    batched = OpenPIBatchPolicy(policy, max_batch=4, checkpoint_sha256="a" * 64)
    reference = [serial.new_session() for _ in range(3)]
    sessions = [batched.new_session() for _ in range(3)]
    observations = [{"state": [i, i + 1]} for i in range(3)]
    for order in ([0, 1, 2], [2], [1, 2, 0]):
        expected = [serial.predict_batch([(reference[i], observations[i])])[0] for i in order]
        actual = batched.predict_batch([(sessions[i], observations[i]) for i in order])
        for position, (left, right) in enumerate(zip(expected, actual, strict=True)):
            np.testing.assert_array_equal(left["actions"], right["actions"])
            # Sessions differ by construction; everything else about the producer matches.
            identity = {k: v for k, v in right["policy_identity"].items() if k != "session_id"}
            assert identity == {
                k: v for k, v in left["policy_identity"].items() if k != "session_id"
            }
            assert right["policy_identity"]["session_id"] == sessions[order[position]].id
            assert right["batch_timing"]["bucket_size"] == (4 if len(order) == 3 else 1)
    assert sessions[0].index == sessions[1].index == 2 and sessions[2].index == 3
    # Every new session restarts from the post-warmup RNG, like a fresh serial server.
    fresh = batched.new_session()
    first = batched.predict_batch([(fresh, observations[0])])[0]
    expected_rng, noise_rng = policy.jax.random.split(policy._rng)
    state = np.asarray([0, 2], np.float32)
    expected = (np.asarray(policy.jax.random.normal(noise_rng, (1, 3, 2)))[0] + state) + state
    np.testing.assert_array_equal(first["actions"], expected)
    np.testing.assert_array_equal(
        policy.jax.random.key_data(fresh.rng), policy.jax.random.key_data(expected_rng)
    )


def test_one_model_call_per_padded_batch_and_no_session_commit_on_failure(openpi_policy):
    policy = openpi_policy
    calls = []
    policy._sample_actions = lambda rng, obs, *, noise: calls.append(noise.shape) or noise
    engine = OpenPIBatchPolicy(policy, max_batch=4)
    sessions = [engine.new_session() for _ in range(3)]
    request = [(session, {"state": [0, 0]}) for session in sessions]
    assert len(engine.predict_batch(request)) == 3
    assert calls == [(4, 3, 2)]
    policy._sample_actions = lambda *a, **kw: np.full((4, 3, 2), np.nan)
    with pytest.raises(ValueError, match="invalid actions"):
        engine.predict_batch(request)
    assert all(session.index == 1 for session in sessions)
    with pytest.raises(ValueError, match="one inference"):
        engine.predict_batch([request[0], request[0]])
    with pytest.raises(ValueError, match="outside the configured range"):
        engine.predict_batch([(engine.new_session(), {"state": [0, 0]}) for _ in range(5)])


def test_pytorch_is_rejected_before_jax_access():
    with pytest.raises(ValueError, match="JAX"):
        OpenPIBatchPolicy(SimpleNamespace(_is_pytorch_model=True), max_batch=2)
