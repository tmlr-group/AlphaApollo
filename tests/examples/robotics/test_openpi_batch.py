"""CPU JAX contracts for one real batched sampler call with synthetic weights.

Run with the pinned optional OpenPI environment. No checkpoint is loaded.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from examples.robotics.services.openpi_batch import Batch, Prepared

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
Policy = pytest.importorskip("openpi.policies.policy").Policy


@pytest.fixture
def policy():
    calls = []

    def transform(obs):
        state = obs["state"]
        state[0] += 1
        return {
            "state": state,
            "image": {
                name: obs["image"]
                for name in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
            },
            "image_mask": {
                name: np.bool_(True)
                for name in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
            },
            "tokenized_prompt": np.zeros(4, np.int32),
            "tokenized_prompt_mask": np.ones(4, np.bool_),
        }

    def sample(rng, observation, *, noise=None, **kwargs):
        if noise is None:
            noise = jax.random.normal(rng, (observation.state.shape[0], 10, 32))
        calls.append({"batch": observation.state.shape[0], "noise": np.asarray(noise)})
        return noise + observation.state[:, None, :] * 0.25

    def output(value):
        return {"state": value["state"], "actions": value["actions"][:, :7] * 2.0}

    return SimpleNamespace(
        _is_pytorch_model=False,
        _model=SimpleNamespace(
            pi05=True, deterministic=True, action_horizon=10, action_dim=32, max_token_len=4
        ),
        _input_transform=transform,
        _output_transform=output,
        _sample_actions=sample,
        _sample_kwargs={},
        _rng=jax.random.key(0),
        calls=calls,
    )


def observation(value):
    return {
        "state": np.full(32, value, dtype=np.float32),
        "image": np.zeros((224, 224, 3), np.uint8),
    }


def test_batch_matches_real_policy_scalar_wrapper_and_calls_once(policy):
    batch = Batch(policy)
    observations = [observation(1), observation(7)]
    keys = [jax.random.key(0), jax.random.key(93)]
    expected = []
    for obs, key in zip(observations, keys, strict=True):
        policy._rng = key
        expected.append(Policy.infer(policy, copy.deepcopy(obs)))
    scalar_noise = [item["noise"] for item in policy.calls]
    original_key = jax.random.key_data(policy._rng).copy()
    policy.calls.clear()

    prepared = [batch.prepare(obs, key) for obs, key in zip(observations, keys, strict=True)]
    actual = batch.infer(prepared)

    assert len(policy.calls) == 1
    assert policy.calls[0]["batch"] == 2
    np.testing.assert_array_equal(policy.calls[0]["noise"], np.concatenate(scalar_noise))
    np.testing.assert_array_equal(jax.random.key_data(policy._rng), original_key)
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_allclose(got["actions"], want["actions"], rtol=0, atol=0)
        np.testing.assert_array_equal(got["state"], want["state"])
        assert got["actions"].shape == (10, 7)
        assert got["actions"].dtype == want["actions"].dtype
        assert np.isfinite(got["actions"]).all()
        assert got["policy_timing"]["infer_ms"] >= 0


def test_session_noise_is_independent_of_order_neighbors_and_next_batch(policy):
    batch = Batch(policy)
    first = batch.prepare(observation(3))
    neighbor = batch.prepare(observation(9), jax.random.key(71))
    alone = batch.infer([first])[0]
    grouped = batch.infer([neighbor, first])[1]
    np.testing.assert_array_equal(alone["actions"], grouped["actions"])

    following = batch.prepare(observation(3), first.key)
    grouped_next = batch.infer([following, neighbor])[0]
    policy._rng = first.key
    scalar_next = Policy.infer(policy, observation(3))
    np.testing.assert_array_equal(grouped_next["actions"], scalar_next["actions"])
    np.testing.assert_array_equal(
        jax.random.key_data(following.key), jax.random.key_data(policy._rng)
    )
    assert not np.array_equal(alone["actions"], grouped_next["actions"])


def test_prepare_copies_inputs_and_does_not_advance_key_on_error(policy):
    batch = Batch(policy)
    obs = observation(2)
    before = copy.deepcopy(obs)
    key = jax.random.key(5)
    key_before = jax.random.key_data(key).copy()
    first = batch.prepare(obs, key)
    np.testing.assert_array_equal(obs["state"], before["state"])
    np.testing.assert_array_equal(obs["image"], before["image"])
    np.testing.assert_array_equal(jax.random.key_data(key), key_before)
    invalid = observation(2)
    invalid["state"][4] = np.nan
    with pytest.raises(ValueError, match="finite"):
        batch.prepare(invalid, first.key)
    again = batch.prepare(obs, key)
    np.testing.assert_array_equal(jax.random.key_data(first.key), jax.random.key_data(again.key))


@pytest.mark.parametrize(
    "field,value",
    [
        ("_is_pytorch_model", True),
        ("_is_pytorch_model", None),
        ("_sample_actions", None),
        ("_sample_kwargs", {"noise": 1}),
        ("_sample_kwargs", {"num_steps": 0}),
    ],
)
def test_batch_rejects_unsupported_policy_contract(policy, field, value):
    setattr(policy, field, value)
    with pytest.raises(ValueError):
        Batch(policy)


@pytest.mark.parametrize(
    "field,value",
    [("pi05", False), ("deterministic", False), ("action_dim", 7), ("action_horizon", 50)],
)
def test_batch_rejects_unreviewed_model(policy, field, value):
    setattr(policy._model, field, value)
    with pytest.raises(ValueError, match="deterministic pi05_libero"):
        Batch(policy)


@pytest.mark.parametrize("shape", [(1, 10, 7), (2, 10, 32)])
def test_batch_rejects_wrong_model_shape(policy, shape):
    policy._sample_actions = lambda *args, **kwargs: np.zeros(shape, np.float32)
    batch = Batch(policy)
    with pytest.raises(ValueError, match="invalid batched"):
        batch.infer([batch.prepare(observation(0))])


def test_batch_rejects_nonfinite_model_output(policy):
    policy._sample_actions = lambda *args, **kwargs: np.full((1, 10, 32), np.nan)
    batch = Batch(policy)
    with pytest.raises(ValueError, match="invalid batched"):
        batch.infer([batch.prepare(observation(0))])


@pytest.mark.parametrize(
    "actions", [np.zeros((10, 6)), np.zeros((10, 7), dtype=np.int32), np.full((10, 7), np.inf)]
)
def test_batch_rejects_invalid_wire_actions(policy, actions):
    policy._output_transform = lambda result: {"actions": actions}
    batch = Batch(policy)
    with pytest.raises(ValueError, match="finite floating actions"):
        batch.infer([batch.prepare(observation(0))])


def test_empty_batch_does_not_infer_and_unprepared_is_rejected(policy):
    batch = Batch(policy)
    assert batch.infer([]) == []
    assert policy.calls == []
    with pytest.raises(ValueError, match="Prepared"):
        batch.infer([object()])
    assert policy.calls == []


def test_prepared_keys_follow_scalar_split_order(policy):
    prepared = Batch(policy).prepare(observation(0))
    next_key, sample_key = jax.random.split(jax.random.key(0))
    assert type(prepared) is Prepared
    np.testing.assert_array_equal(jax.random.key_data(prepared.key), jax.random.key_data(next_key))
    np.testing.assert_array_equal(
        jax.random.key_data(prepared.rng), jax.random.key_data(sample_key)
    )


@pytest.mark.parametrize(
    "malformed", ["rgba", "actions", "mask", "tokens", "float_tokens", "camera"]
)
def test_malformed_request_is_rejected_before_neighbor_batch(policy, malformed):
    transform = policy._input_transform

    def corrupt(obs):
        value = transform(obs)
        if obs.get("bad"):
            if malformed == "rgba":
                value["image"]["base_0_rgb"] = np.zeros((224, 224, 4), np.uint8)
            elif malformed == "actions":
                value["actions"] = np.zeros((10, 32), np.float32)
            elif malformed == "mask":
                value["image_mask"]["base_0_rgb"] = np.ones(1, np.bool_)
            elif malformed == "tokens":
                value["tokenized_prompt"] = np.zeros(3, np.int32)
            elif malformed == "float_tokens":
                value["tokenized_prompt"] = np.zeros(4, np.float32)
            elif malformed == "camera":
                value["image"]["unexpected"] = value["image"]["base_0_rgb"]
        return value

    policy._input_transform = corrupt
    batch = Batch(policy)
    good = batch.prepare(observation(2))
    with pytest.raises(ValueError, match="Transformed"):
        batch.prepare({**observation(9), "bad": True})
    assert policy.calls == []
    result = batch.infer([good])
    assert len(policy.calls) == len(result) == 1
    assert policy.calls[0]["batch"] == 1
