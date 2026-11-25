"""Opt-in native LIBERO-Pro checks using the pinned published asset snapshot."""

from __future__ import annotations

import io
import os
from dataclasses import replace
from pathlib import Path

import pytest

from alphaapollo.domains.robotics.runtime.backends.libero.runtime import LIBEROPRO_SUITES

pytestmark = pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_RUN_LIBEROPRO_SMOKE") != "1",
    reason="requires an explicitly enabled LIBERO-Pro source and published asset runtime",
)


@pytest.mark.parametrize("suite", LIBEROPRO_SUITES)
@pytest.mark.parametrize("render_mode", ["native", "single_sample"])
def test_published_pro_cell_prepares_renders_steps_and_reuses_environment(
    tmp_path, suite, render_mode
):
    from alphacore.environments.robotics.protocol import RobotProtocolError
    from alphacore.environments.robotics.schemas import (
        EpisodeResetContext,
        RobotAction,
        RobotTask,
        to_public_robot_observation,
    )
    from alphadiana.data_preprocess import read_prepared
    from alphadiana.data_preprocess.robotics.prepare_liberopro import prepare
    from libero.libero.envs.bddl_utils import get_problem_info
    from PIL import Image

    from alphaapollo.domains.robotics.runtime.backends.libero import LiberoBackend
    from alphaapollo.tool_execution.workspace import ArtifactStore

    asset_root = Path(os.environ["ALPHAAPOLLO_LIBEROPRO_ASSETS"])
    prepare(asset_root=asset_root, suite=suite, output_root=tmp_path / "data")
    rows = read_prepared(suite, "v2", root=tmp_path / "data", split="test")
    assert len(rows) == 10
    row = rows[0]
    metadata = dict(row.env_payload)
    bddl = asset_root / metadata["asset_bddl_path"]
    assert row.statement == get_problem_info(str(bddl))["language_instruction"]
    task = RobotTask(
        task_id=row.task_uid,
        benchmark=metadata.pop("benchmark"),
        environment_version=metadata.pop("environment_version"),
        instruction=row.statement,
        backend_metadata=metadata,
    )
    store = ArtifactStore(tmp_path / "artifacts")
    backend = LiberoBackend(artifact_store=store, asset_root=asset_root, render_mode=render_mode)
    try:
        reset = backend.reset(task, EpisodeResetContext(f"{suite}-0", 0, 7))
        assert reset.info["runtime_provenance"]["asset_revision"]
        assert reset.info["initial_states_available"] >= 50
        assert reset.observation.backend_metadata["environment"]["instruction_source"] == (
            "verified_published_bddl"
        )
        assert reset.observation.state["instruction"] == task.instruction
        observation = to_public_robot_observation(reset.observation)
        assert observation.proprioception is not None
        assert len(observation.rgb_views) == 2
        for image in observation.rgb_views:
            with Image.open(io.BytesIO(store.get(image.artifact_ref))) as frame:
                assert frame.size == (256, 256)
        action = RobotAction(kind="continuous", arguments={"values": [0.05] + [0.0] * 5 + [-1.0]})
        backend.preview_actions([action])
        assert backend.steps_used == 0
        transition = backend.execute(action)
        assert transition.steps_used == backend.steps_used == 1
        assert backend.observe() is transition.observation
        assert transition.observation.state != reset.observation.state
        reset_next = backend.reset(task, EpisodeResetContext(f"{suite}-1", 1, 7))
        assert reset_next.info["seed_lifecycle"]["environment_reused"] is True
        if render_mode == "single_sample":
            for result in (reset, reset_next):
                environment = result.observation.backend_metadata["environment"]
                assert environment["rendering"]["offscreen_samples"] == 0
                assert environment["rendering"]["renderer"]
                assert environment["diagnostic_only"]
        assert backend.steps_used == 0
        neutral = backend.execute(RobotAction(kind="continuous", arguments={"values": [0.0] * 7}))
        assert neutral.steps_used == backend.steps_used == 1
        with pytest.raises(RobotProtocolError, match="verified published BDDL"):
            backend.reset(
                replace(task, instruction=f"{task.instruction} tampered"),
                EpisodeResetContext(f"{suite}-forged", 2, 7),
            )
    finally:
        backend.close()
    with pytest.raises(RuntimeError, match="closed"):
        backend.observe()
