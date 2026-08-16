"""RoboCasa backend contracts (CPU-only; the simulator is faked at the seams)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from alphaapollo.common.execution.robotics.backends.robocasa import (
    ACTION_SIGNATURES,
    RoboCasaBackend,
    configure_render_backend,
)
from alphaapollo.common.execution.robotics.schemas import (
    RobotAction,
    RobotEpisodeSpec,
)

_PICK_PLACE = RobotAction("pick_place", {"object": "bowl", "location": "cabinet"})


class _FakeGymEnv:
    def __init__(self) -> None:
        self.reset_seeds: list[int | None] = []

    def reset(self):
        self.reset_seeds.append(getattr(self, "seed", None))
        return {"robot0_eef_pos": np.array([0.1, 0.2, 0.3])}


def _fake_backend() -> RoboCasaBackend:
    backend = object.__new__(RoboCasaBackend)
    backend.robots = "PandaOmron"
    backend.camera_names = ["robot0_agentview_left", "robot0_eye_in_hand"]
    backend._create_options = {}
    backend.env = None
    backend._signature = None
    backend._last_observation = None
    return backend


def test_configure_render_backend_validates_and_sets() -> None:
    with pytest.raises(ValueError, match="render backend"):
        configure_render_backend("vulkan")
    configure_render_backend("egl")


def test_backend_reuses_scene_for_same_signature_and_reseeds() -> None:
    backend = _fake_backend()
    created: list[_FakeGymEnv] = []

    def make(spec, seed):
        del spec, seed
        env = _FakeGymEnv()
        created.append(env)
        return env

    backend._create_env = make
    spec = RobotEpisodeSpec(task_name="coffee", layout_id=1, style_id=2, scene_seed=11)
    first = backend.reset(spec)
    second = backend.reset(
        RobotEpisodeSpec(task_name="coffee", layout_id=1, style_id=2, scene_seed=22)
    )

    assert len(created) == 1
    assert created[0].reset_seeds == [11, 22]
    assert first.observation.task_name == "coffee"
    assert "end-effector" in first.observation.text
    assert second.observation.text.startswith("task=coffee")

    backend.reset(RobotEpisodeSpec(task_name="coffee", layout_id=3, style_id=2, scene_seed=33))
    assert len(created) == 2
    assert created[1].reset_seeds == [33]


def test_backend_observation_assembles_images_and_state() -> None:
    backend = _fake_backend()
    backend._signature = ("coffee", None, None)
    observation = backend._observe(
        {
            "robot0_agentview_left_image": np.zeros((4, 4, 3)),
            "robot0_eye_in_hand_image": np.ones((4, 4, 3)),
            "robot0_eef_pos": np.array([0.1, 0.2, 0.3]),
        }
    )
    assert set(observation.images) == {
        "robot0_agentview_left",
        "robot0_eye_in_hand",
    }
    assert observation.state["robot0_eef_pos"] == [0.1, 0.2, 0.3]
    assert "task=coffee" in observation.text


def test_backend_execute_reports_steps_and_updates_cached_observation(monkeypatch) -> None:
    backend = _fake_backend()
    backend.env = _FakeGymEnv()
    backend._signature = ("coffee", 1, 1)
    executed: list[RobotAction] = []

    def fake_skill(inner_env, action):
        del inner_env
        executed.append(action)
        return 5, True, None, {"robot0_eef_pos": np.array([9.0, 9.0, 9.0])}, {"success": True}

    monkeypatch.setattr(
        "alphaapollo.common.execution.robotics.backends.robocasa._execute_skill",
        fake_skill,
    )

    transition = backend.execute(_PICK_PLACE)

    assert executed == [_PICK_PLACE]
    assert transition.done is True and transition.success is True
    assert transition.termination_reason == "success"
    assert transition.steps_used == 5
    assert transition.info["action_is_effective"] is True
    # get_observation must reflect the post-execution state, not the reset.
    assert backend.get_observation().state["robot0_eef_pos"] == [9.0, 9.0, 9.0]


def test_backend_rejects_unknown_command_and_uninitialized_use() -> None:
    backend = _fake_backend()
    with pytest.raises(RuntimeError, match="must be reset"):
        backend.execute(_PICK_PLACE)
    with pytest.raises(RuntimeError, match="must be reset"):
        backend.get_observation()

    backend.env = _FakeGymEnv()
    with pytest.raises(ValueError, match="Unknown RoboCasa skill"):
        backend.execute(RobotAction("teleport", {}))


@pytest.mark.skipif(
    importlib.util.find_spec("robocasa") is not None,
    reason="the import guard is only observable without the robocasa runtime",
)
def test_backend_import_error_is_actionable() -> None:
    with pytest.raises(ImportError, match="docs/environments/robotic.md"):
        RoboCasaBackend()


def test_action_signatures_cover_the_pick_place_family() -> None:
    assert ACTION_SIGNATURES == {
        "pick_place": ("object", "location"),
        "grasp": ("object",),
        "place": ("location",),
    }
