"""Pinned harness with a constructed native environment; no Isaac simulation."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("vla_eval")
from alphaapollo.common.execution.robotics.backends.robodojo.protocol import (
    Benchmark,
    NativeEnvironment,
)


class Native:
    def __init__(self):
        self.observations = 0
        self.resets = []
        self.actions = []
        self.end_flag = [False]
        self.success = [False]
        self.failure = None
        self._stream_vision = object()

    def reset(self, *, seed):
        self.resets.append(seed)
        if self.failure:
            raise self.failure

    def get_obs(self):
        self.observations += 1
        return {"sample": len(self.actions)}

    def take_action(self, action):
        self.actions.append(action)
        if self.failure:
            raise self.failure
        self.end_flag[0] = self.success[0] = len(self.actions) == 2

    def is_episode_end(self):
        pytest.fail("native take_action already evaluates termination")


@pytest.fixture
def session():
    native = Native()
    benchmark = Benchmark(env=native, task="build_tower", seed=0)
    return SimpleNamespace(native=native, benchmark=benchmark, env=NativeEnvironment(benchmark))


def test_fixed_layout_is_reset_once_and_actions_use_harness_order(session):
    initial = session.env.reset(seed=[5])
    assert session.native.resets == [[5]]
    assert session.native.observations == 1
    assert session.env.get_obs() is initial
    assert session.env.get_obs() is initial
    assert session.native.observations == 1
    action = {
        "left_arm_joint_state": np.arange(6),
        "left_ee_joint_state": [0.2],
        "right_arm_joint_state": np.arange(6) + 6,
        "right_ee_joint_state": [0.8],
    }
    assert not session.env.take_action(action).done
    result = session.env.take_action(action)
    assert result.done and result.info["success"]
    assert result.obs == {"sample": 2}
    count = session.native.observations
    assert session.env.get_obs() is result.obs
    assert session.env.get_obs() is result.obs
    assert session.native.observations == count
    for key in action:
        np.testing.assert_allclose(session.native.actions[0][key], action[key])
    with pytest.raises(RuntimeError, match="terminal"):
        session.env.take_action(action)
    with pytest.raises(RuntimeError, match="retried"):
        session.env.reset(seed=[6])
    assert len(session.native.actions) == 2


def test_unstable_layout_propagates_without_replacement_or_replay(session):
    class UnStableError(Exception):
        pass

    failure = UnStableError("layout failed")
    session.native.failure = failure
    with pytest.raises(UnStableError) as error:
        session.env.reset(seed=[4])
    assert error.value is failure
    assert session.native.resets == [[4]]
    with pytest.raises(RuntimeError, match="retried"):
        session.env.reset(seed=[5])
    with pytest.raises(RuntimeError, match="unavailable"):
        session.benchmark.step({"actions": [0] * 14})
    assert not session.native.actions


def test_uncertain_motion_is_never_replayed(session):
    session.env.reset(seed=[0])
    session.native.failure = RuntimeError("physics failed after motion")
    with pytest.raises(RuntimeError, match="physics failed"):
        session.benchmark.step({"actions": [0] * 14})
    with pytest.raises(RuntimeError, match="unavailable"):
        session.benchmark.step({"actions": [0] * 14})
    assert len(session.native.actions) == 1


def test_native_session_recording_override_reaches_actual_environment(session):
    def callback(*args):
        pass

    session.env._stream_vision = callback
    assert session.native._stream_vision is callback
