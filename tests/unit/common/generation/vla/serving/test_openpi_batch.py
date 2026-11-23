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


@pytest.mark.parametrize("fixed_max_batch", [False, True])
def test_one_model_call_per_padded_batch_and_no_session_commit_on_failure(
    openpi_policy, fixed_max_batch
):
    policy = openpi_policy
    calls = []
    policy._sample_actions = lambda rng, obs, *, noise: calls.append(noise.shape) or noise
    engine = OpenPIBatchPolicy(policy, max_batch=4, fixed_max_batch=fixed_max_batch)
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


@pytest.mark.parametrize(
    "max_batch, expected", [(1, [1]), (2, [1, 2]), (3, [1, 2, 3]), (5, [1, 2, 4, 5])]
)
def test_omitted_and_false_preserve_default_sampler_buckets(max_batch, expected):
    policy = SimpleNamespace(_sample_kwargs={}, _rng=None)
    implicit = OpenPIBatchPolicy(policy, max_batch=max_batch)
    explicit = OpenPIBatchPolicy(policy, max_batch=max_batch, fixed_max_batch=False)
    fixed = OpenPIBatchPolicy(policy, max_batch=max_batch, fixed_max_batch=True)
    assert implicit.buckets == explicit.buckets == expected
    assert implicit.sampler_bucket_policy == explicit.sampler_bucket_policy == "power_of_two"
    assert fixed.buckets == [max_batch]
    assert fixed.sampler_bucket_policy == "fixed_max_batch"


@pytest.mark.parametrize("value", [None, 0, 1, "false", [], {}])
def test_fixed_max_batch_rejects_non_booleans_before_policy_access(value):
    with pytest.raises(ValueError, match="fixed_max_batch must be a boolean"):
        OpenPIBatchPolicy(object(), max_batch=2, fixed_max_batch=value)


@pytest.mark.parametrize("max_batch", [2, 3, 5])
def test_fixed_sampler_same_index_is_bitwise_identical_across_dispatch_shapes(
    openpi_policy, max_batch
):
    """Real CPU JAX constructed sampler, including singleton and true batch2."""
    assert {device.platform for device in openpi_policy.jax.devices()} == {"cpu"}
    sampled_shapes = []
    sample = openpi_policy._sample_actions

    def record_shape(*args, noise, **kwargs):
        sampled_shapes.append(noise.shape[0])
        return sample(*args, noise=noise, **kwargs)

    openpi_policy._sample_actions = record_shape
    engine = OpenPIBatchPolicy(
        openpi_policy, max_batch=max_batch, checkpoint_sha256="a" * 64, fixed_max_batch=True
    )
    sessions = [engine.new_session() for _ in range(5)]
    observation = {"state": [0.25, -0.5]}
    by_index = {0: [], 1: []}
    dispatch_sizes = []
    for index, order in enumerate(([0, 1, 2, 3, 4], [4, 2, 0, 3, 1])):
        groups = [[order[0]]] + [
            order[start : start + max_batch] for start in range(1, len(order), max_batch)
        ]
        for group in groups:
            replies = engine.predict_batch([(sessions[i], observation) for i in group])
            dispatch_sizes.append(len(group))
            for position, reply in enumerate(replies):
                by_index[index].append(reply["actions"].tobytes())
                assert reply["policy_identity"] == {
                    "checkpoint_sha256": "a" * 64,
                    "session_id": sessions[group[position]].id,
                    "inference_index": index,
                    "sampler_bucket_policy": "fixed_max_batch",
                }
                assert reply["batch_timing"]["bucket_size"] == max_batch
                assert reply["batch_timing"]["batch_size"] == len(group)
    assert all(len(arrays) == 5 and len(set(arrays)) == 1 for arrays in by_index.values())
    assert 1 in dispatch_sizes
    if max_batch == 2:
        assert 2 in dispatch_sizes
    assert set(sampled_shapes) == {max_batch}
    assert len({session.id for session in sessions}) == 5
    assert all(session.index == 2 for session in sessions)


@pytest.mark.parametrize("canonical, legacy", [(False, True), (True, False)])
def test_conflicting_fixed_options_fail_before_policy_access(canonical, legacy):
    with pytest.raises(ValueError, match="conflicts"):
        OpenPIBatchPolicy(
            SimpleNamespace(_sample_kwargs={}),
            max_batch=4,
            fixed_max_batch=canonical,
            fixed_batch=legacy,
        )


@pytest.mark.parametrize("fixed", [False, True])
def test_existing_fixed_alias_matches_the_shared_sampler(openpi_policy, fixed):
    canonical = OpenPIBatchPolicy(openpi_policy, max_batch=3, fixed_max_batch=fixed)
    legacy = OpenPIBatchPolicy(openpi_policy, max_batch=3, fixed_batch=fixed)
    observation = {"state": [0, 1]}
    left, right = canonical.new_session(), legacy.new_session()
    for _ in range(3):
        expected = canonical.predict_batch([(left, observation)])[0]
        actual = legacy.predict_batch([(right, observation)])[0]
        assert actual["actions"].tobytes() == expected["actions"].tobytes()
        assert actual["batch_timing"]["batch_size"] == expected["batch_timing"]["batch_size"]
        assert actual["batch_timing"]["bucket_size"] == expected["batch_timing"]["bucket_size"]
    assert left.index == right.index == 3
    assert canonical.buckets == legacy.buckets
