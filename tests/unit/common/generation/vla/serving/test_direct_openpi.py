"""Direct sampling compatibility and explicit replay delegation."""

import numpy as np
import pytest

from alphaapollo.domains.robotics.policy.serving.direct_openpi import (
    DirectOpenPIBatchPolicy as OpenPIBatchPolicy,
)


@pytest.mark.parametrize("fixed", [False, True])
def test_connection_rng_does_not_load_replay(openpi_policy, monkeypatch, fixed):
    import builtins

    original_import = builtins.__import__

    def without_replay(name, *args, **kwargs):
        if name.endswith("openpi_replay"):
            pytest.fail("Normal inference must not load trajectory diagnostics")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_replay)
    engine = OpenPIBatchPolicy(openpi_policy, max_batch=2, fixed_batch=fixed)
    session = engine.new_session()
    result = engine.predict_batch([(session, {"state": [0, 1]})])[0]
    assert result["actions"].shape == (3, 2)
    assert "alphaapollo_sampling" not in result
    with pytest.raises(ValueError, match="Episode sampling requested"):
        engine.predict_batch(
            [(session, {"state": [0, 1], "alphaapollo_sampling": {"protocol": "episode_v1"}})]
        )
    assert session.index == 1


def test_new_segment_session_restarts_noise_instead_of_continuing_task(openpi_policy):
    """Reset-prefix replay cannot reproduce inference draws from prior episodes."""
    policy = openpi_policy
    engine = OpenPIBatchPolicy(policy, max_batch=2)
    serial_session = engine.new_session()
    observation = {"state": [0, 0]}
    serial = [engine.predict_batch([(serial_session, observation)])[0]["actions"] for _ in range(6)]
    segment_session = engine.new_session()
    segment = [
        engine.predict_batch([(segment_session, observation)])[0]["actions"] for _ in range(3)
    ]
    # The second segment starts at rollout 3 but its connection starts at draw 0.
    for index, actions in enumerate(segment):
        np.testing.assert_array_equal(actions, serial[index])
        assert not np.array_equal(actions, serial[index + 3])


def test_fixed_shape_keeps_connection_rng_and_original_requests(openpi_policy):
    regular = OpenPIBatchPolicy(openpi_policy, max_batch=4)
    fixed = OpenPIBatchPolicy(openpi_policy, max_batch=4, fixed_batch=True)
    left, right = regular.new_session(), fixed.new_session()
    observation = {"state": [0, 1]}
    for _ in range(2):
        expected = regular.predict_batch([(left, observation)])[0]
        actual = fixed.predict_batch([(right, observation)])[0]
        np.testing.assert_array_equal(expected["actions"], actual["actions"])
        assert actual["batch_timing"] == {"batch_size": 1, "bucket_size": 4}
        assert "alphaapollo_sampling" not in actual
    assert right.index == 2
    assert observation == {"state": [0, 1]}
