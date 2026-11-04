# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Read pinned track data and verify source provenance without creating scenes."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from alphadiana.data_preprocess.robotics.protocols.vlabench_track import (
    read_track as read_track,
)
from alphadiana.data_preprocess.robotics.protocols.vlabench_track import (
    verify_checkout as verify_checkout,
)

from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import RobotTask
from alphaapollo.common.execution.robotics.sources import source


def episode(task: RobotTask, index: int) -> dict[str, Any]:
    """Resolve the evaluator's rollout index against measured pinned track bytes."""
    checkout = source("vlabench")
    verify_checkout(checkout)
    module = importlib.import_module("VLABench")
    if Path(module.__file__).resolve() != checkout / "VLABench/__init__.py":
        raise RobotEvidenceError("VLABench import is outside the pinned checkout")
    mujoco = importlib.import_module("mujoco")
    if mujoco.__version__ != "3.2.2":
        raise RobotEvidenceError("VLABench requires MuJoCo 3.2.2")
    track, horizons, digest = read_track(checkout)
    metadata = task.backend_metadata
    name = metadata["task_name"]
    if (
        list(track)[metadata["task_index"]] != name
        or metadata["track_sha256"] != digest
        or metadata["max_episode_steps"] != horizons[name]
    ):
        raise RobotEvidenceError("prepared VLABench task disagrees with the official track")
    if type(index) is not int or not 0 <= index < 50:
        raise RobotProtocolError("VLABench rollout index must be in [0, 50)")
    return {"name": name, "episode_config": track[name][index], "horizon": horizons[name]}
