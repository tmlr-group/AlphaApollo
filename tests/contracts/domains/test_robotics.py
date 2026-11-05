"""Typed numeric scenes retain actual step evidence and the existing Workflow loop."""

import json
from pathlib import Path

import pytest
from alphacore.environments.robotics.mujoco import MujocoScene
from alphacore.environments.robotics.schemas import (
    PublicRobotObservation,
    PublicRobotProprioception,
    PublicRobotResetResult,
    PublicRobotTransition,
    RobotEpisodeStatus,
)

import alphaapollo.workflows.setup.domains.robotics as composition
from alphaapollo.domains.robotics import mujoco_identity
from alphaapollo.workflows.setup.domains.robotics import run_mujoco

from ._tools import recipe, use_backend

SCENE = Path(__file__).resolve().parents[3] / "examples/robotics/custom_mujoco/slider.xml"


def scene():
    return MujocoScene(SCENE.read_text(), "slider", (0.0,), 100, 400)


class Episode:
    def __init__(self, *, failure=None, wrong_count=False):
        self.steps = self.closed = self.resets = 0
        self.failure, self.wrong_count = failure, wrong_count
        self.actions = []

    def status(self):
        return RobotEpisodeStatus(
            False, self.steps >= 400, None, "max_steps" if self.steps >= 400 else None, self.steps
        )

    def observe(self):
        return PublicRobotObservation(
            proprioception=PublicRobotProprioception(
                end_effector_position_m=(0.25 if self.steps else 0, 0, 0)
            )
        )

    def reset(self):
        self.resets += 1
        if self.failure:
            raise self.failure
        return PublicRobotResetResult(self.observe(), self.status())

    def execute(self, action):
        self.actions.append(action)
        self.steps += 400
        return PublicRobotTransition(self.observe(), 1 if self.wrong_count else 400, self.status())

    def close(self):
        self.closed += 1


def test_typed_action_public_observation_and_no_post_terminal_execution(tmp_path, monkeypatch):
    selected = scene()
    episode = Episode()
    monkeypatch.setattr(composition, "MujocoEpisode", lambda s: episode)
    backend = use_backend(monkeypatch, [("mujoco_control", {"controls": [0.25]})] * 2)
    result = run_mujoco(
        recipe(tmp_path, mujoco_identity(selected), ("mujoco_control",), turns=4),
        task_id="robot",
        instruction="Move to x=.25.",
        scene=selected,
    )
    assert len(episode.actions) == 1 and episode.actions[0].kind == "mujoco_control"
    assert episode.actions[0].arguments["controls"] == (0.25,)
    assert episode.resets == episode.closed == 1 and backend.closed == 1
    assert [o.episode_steps_used for o in result.observations] == [0, 400]
    assert result.observations[-1].position_m == (0.25, 0, 0)
    assert result.observations[-1].truncated and result.observations[-1].success is None
    assert any(
        "episode_done" in m["content"] for m in backend.requests[-1].messages if m["role"] == "tool"
    )


@pytest.mark.parametrize("failure", [RuntimeError("reset failed"), KeyboardInterrupt()])
def test_partial_reset_failure_closes_owned_episode(tmp_path, monkeypatch, failure):
    selected = scene()
    episode = Episode(failure=failure)
    monkeypatch.setattr(composition, "MujocoEpisode", lambda s: episode)
    use_backend(monkeypatch, [])
    with pytest.raises(type(failure)):
        run_mujoco(
            recipe(tmp_path, mujoco_identity(selected), ("mujoco_control",)),
            task_id="robot",
            instruction="Move",
            scene=selected,
        )
    assert episode.closed == 1


def test_inconsistent_cumulative_steps_fail_and_close(tmp_path, monkeypatch):
    selected = scene()
    episode = Episode(wrong_count=True)
    monkeypatch.setattr(composition, "MujocoEpisode", lambda s: episode)
    use_backend(monkeypatch, [("mujoco_control", {"controls": [0.25]})])
    result = run_mujoco(
        recipe(tmp_path, mujoco_identity(selected), ("mujoco_control",)),
        task_id="robot",
        instruction="Move",
        scene=selected,
    )
    assert episode.closed == 1
    assert len(result.observations) == 1  # inconsistent transition was never retained
    trace = json.loads((tmp_path / "output/trajectories.jsonl").read_text())
    assert "environment_internal_error" in json.dumps(trace)
    assert "internal_error" in json.dumps(trace)


def test_real_mujoco_scene_through_public_workflow(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    selected = scene()
    use_backend(monkeypatch, [("mujoco_control", {"controls": [0.25]})] * 4)
    result = run_mujoco(
        recipe(tmp_path, mujoco_identity(selected), ("mujoco_control",), turns=6),
        task_id="robot",
        instruction="Move to x=.25.",
        scene=selected,
    )
    assert [o.episode_steps_used for o in result.observations] == [0, 100, 200, 300, 400]
    assert result.observations[-1].position_m[0] == pytest.approx(0.25, abs=0.001)
    assert result.observations[-1].success is None
