"""Small CPU OpenPI policy for batch adaptation contracts; no checkpoint or GPU claim."""

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def direct_loopback(monkeypatch):
    for key in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(key, "127.0.0.1,localhost,::1", prepend=",")


@pytest.fixture
def openpi_policy(monkeypatch):
    jax = pytest.importorskip("jax")
    model_module = ModuleType("openpi.models.model")
    model_module.Observation = SimpleNamespace(from_dict=lambda value: value)
    monkeypatch.setitem(sys.modules, "openpi.models.model", model_module)

    def sample(rng, observation, *, noise):
        return noise + observation["state"][:, None, :]

    initial_rng = jax.random.split(jax.random.key(0))[0]  # native harness warmup
    return SimpleNamespace(
        _rng=initial_rng,
        _sample_kwargs={},
        _model=SimpleNamespace(action_horizon=3, action_dim=2),
        _input_transform=lambda obs: {"state": np.asarray(obs["state"], np.float32) * 2},
        _output_transform=lambda output: {"actions": output["actions"] + output["state"]},
        _sample_actions=jax.jit(sample),
        jax=jax,
    )
