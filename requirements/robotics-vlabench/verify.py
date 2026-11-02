#!/usr/bin/env python3
"""Verify VLABench image provenance; optionally run one unscored GPU episode."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

from alphaapollo.common.execution.robotics.backends import VLABenchBackend
from alphaapollo.common.execution.robotics.backends.vlabench import runtime
from alphaapollo.common.execution.robotics.backends.vlabench.contracts import (
    ACTION_FORMAT,
    ENVIRONMENT_VERSION,
    OPENPI_REVISION,
    REVISION,
    TRACK,
)
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotTask,
)
from alphaapollo.common.execution.robotics.sources import source
from alphaapollo.common.execution.workspace import ArtifactStore


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--artifacts", type=Path)
    args = parser.parse_args(argv)
    if args.smoke and args.artifacts is None:
        parser.error("--smoke requires --artifacts")
    checkout = source("vlabench")
    runtime.verify_checkout(checkout)
    track, horizons, digest = runtime.read_track(checkout)
    name = next(iter(track))
    task = RobotTask(
        name,
        "vlabench",
        name,
        ENVIRONMENT_VERSION,
        {
            "suite": TRACK,
            "protocol": "openpi",
            "source_revision": REVISION,
            "action_format": ACTION_FORMAT,
            "task_index": 0,
            "task_order_index": 0,
            "task_name": name,
            "max_episode_steps": horizons[name],
            "track_sha256": digest,
        },
    )
    runtime.episode(task, 0)
    from alphaapollo.common.execution.robotics.backends.vlabench.protocol import Benchmark

    Benchmark().cleanup()
    distribution = importlib.metadata.distribution("openpi-client")
    origin = json.loads(distribution.read_text("direct_url.json") or "{}")
    if origin.get("vcs_info", {}).get("commit_id") != OPENPI_REVISION:
        raise RuntimeError("openpi-client does not match the pinned VLABench fork")
    result = {
        "source_revision": REVISION,
        "track_sha256": digest,
        "task_count": len(track),
        "configured_episodes": sum(map(len, track.values())),
        "smoke": "not_requested",
        "score_claim": False,
        "assets_verified": False,
    }
    if args.smoke:
        from scipy.spatial.transform import Rotation

        backend = VLABenchBackend(artifact_store=ArtifactStore(args.artifacts))
        try:
            reset = backend.reset(task, EpisodeResetContext("vlabench-smoke", 0, 7))
            proprio = reset.observation.state["proprio"]
            # This is a short interface smoke, never a policy success-rate run.
            from alphaapollo.common.execution.robotics.backends.vlabench.contracts import (
                ROBOT_FRAME_OFFSET,
            )

            values = [
                pos - offset
                for pos, offset in zip(proprio["eef_pos"], ROBOT_FRAME_OFFSET, strict=True)
            ]
            values += Rotation.from_quat(proprio["eef_quat"]).as_euler("xyz").tolist() + [0.1]
            transition = backend.execute(RobotAction("continuous", {"values": values}))
            result.update(
                smoke="passed",
                consumed_steps=transition.steps_used,
                observed_success=transition.success,
                image_count=len(transition.observation.artifact_refs),
            )
        finally:
            backend.close()
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
