"""Optional trajectory diagnostics; these are not benchmark acceptance criteria."""

import numpy as np
import pytest

from alphaapollo.domains.robotics.policy.serving.direct_openpi import (
    DirectOpenPIBatchPolicy as OpenPIBatchPolicy,
)


def test_episode_rng_survives_reconnect_reordering_and_fixed_shape_padding(openpi_policy):
    engine = OpenPIBatchPolicy(openpi_policy, max_batch=2, rng_mode="episode", fixed_batch=True)
    policy = openpi_policy
    calls = []
    sample = policy._sample_actions

    def capture(*args, **kwargs):
        calls.append(np.asarray(kwargs["noise"]))
        return sample(*args, **kwargs)

    policy._sample_actions = capture

    def request(key, index):
        return (
            engine.new_session(),
            {
                "state": [0, 1],
                "alphaapollo_sampling": {"protocol": "episode_v1", "key": key * 64, "index": index},
            },
        )

    a, b = request("a", 5), request("b", 0)
    reference = engine.predict_batch([a])[0]
    engine.predict_batch([request("f", 123)])  # unrelated worker traffic
    actual = engine.predict_batch([b, request("a", 5)])[1]
    np.testing.assert_array_equal(reference["actions"], actual["actions"])
    np.testing.assert_array_equal(calls[0][0], calls[2][1])
    assert all(noise.shape == (2, 3, 2) for noise in calls)
    assert reference["alphaapollo_sampling"] == actual["alphaapollo_sampling"]
    assert not np.array_equal(calls[2][0], calls[2][1])


@pytest.mark.parametrize(
    "receipt", [None, {}, {"protocol": "episode_v1", "key": "a" * 64, "index": True}]
)
def test_episode_mode_fails_closed_without_valid_coordinates(openpi_policy, receipt):
    engine = OpenPIBatchPolicy(openpi_policy, max_batch=2, rng_mode="episode")
    session = engine.new_session()
    with pytest.raises(ValueError, match="episode_v1"):
        engine.predict_batch([(session, {"state": [0, 0], "alphaapollo_sampling": receipt})])
    assert session.index == 0


def test_failed_replay_output_does_not_advance_any_session(openpi_policy):
    engine = OpenPIBatchPolicy(openpi_policy, max_batch=2, rng_mode="episode")
    sessions = [engine.new_session(), engine.new_session()]
    requests = [
        (
            session,
            {
                "state": [0, 1],
                "alphaapollo_sampling": {
                    "protocol": "episode_v1",
                    "key": "a" * 64,
                    "index": index,
                },
            },
        )
        for index, session in enumerate(sessions)
    ]
    calls = []
    transform = openpi_policy._output_transform

    def fail_second(output):
        calls.append(output)
        if len(calls) == 2:
            raise RuntimeError("output transform failed")
        return transform(output)

    openpi_policy._output_transform = fail_second
    with pytest.raises(RuntimeError, match="output transform failed"):
        engine.predict_batch(requests)
    for session, request in requests:
        assert session.index == 0
        np.testing.assert_array_equal(
            openpi_policy.jax.random.key_data(session.rng),
            openpi_policy.jax.random.key_data(openpi_policy._rng),
        )
        assert "alphaapollo_sampling" in request
