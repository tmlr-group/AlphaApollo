"""RoboDojo backend motion declaration and reset-return checks; no native physics."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from alphaapollo.domains.robotics.runtime import BackendRobotEpisode, EpisodeResetContext
from alphaapollo.domains.robotics.runtime.backends.robodojo import RoboDojoBackend
from alphaapollo.domains.robotics.runtime.backends.robodojo.motion_policy import (
    capture_reset_reference,
    reset_return_checks,
    reset_return_routes,
)
from alphaapollo.domains.robotics.runtime.motion_intent import MotionIntentError
from alphaapollo.tool_execution.workspace import ArtifactStore
from tests.unit.common.execution.robotics.test_robodojo_backend import task
from tests.unit.common.execution.tools.test_named_arm_primitives import ServoRPC


class PublicGeometryRPC(ServoRPC):
    def request(self, op, **arguments):
        reply = super().request(op, **arguments)
        if op == "teacher_observation":
            reply["camera_calibration"] = {"fixed_camera": {}}
            reply["metric_depth_cameras"] = ["fixed_camera"]
        return reply


def _create(tmp_path):
    rpc = PublicGeometryRPC()
    store = ArtifactStore(tmp_path / "artifacts")
    backend = RoboDojoBackend(client=rpc, artifact_store=store)
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("CPU-fake", 3, 7)
    )
    episode.reset()
    return SimpleNamespace(rpc=rpc, backend=backend, episode=episode)


def test_backend_captures_reset_zero_pose_and_exposes_motion_declaration(tmp_path):
    f = _create(tmp_path)
    try:
        declaration = f.episode.motion_declaration()
        assert set(declaration.contract.profiles) == {"free", "approach", "precise"}
        assert declaration.contract.until_kinds == {"reached", "max_steps"}
        assert declaration.contract.homes == {}
        assert len(declaration.scoped_home_routes) == 2
        assert {next(iter(r.waypoints[0])) for r in declaration.scoped_home_routes} == {
            "left",
            "right",
        }
        for route in declaration.scoped_home_routes:
            assert route.frame == "environment_origin" and route.control_point == "eef_link"
            assert (
                "reset" in route.semantics
                and "not a configured or globally safe home" in route.semantics
            )
        reference = f.backend._motion_reset_reference
        with pytest.raises(TypeError):
            reference.poses["left"] = reference.poses["right"]
    finally:
        f.episode.close()


def test_reset_scope_unknown_measurement_and_declaration_bindings_fail_honestly(tmp_path):
    f = _create(tmp_path)
    try:
        reference = f.backend._motion_reset_reference
        route = reset_return_routes(reference)[0]
        observation = f.episode.observe()
        unavailable = SimpleNamespace(arms={})
        evidence = reset_return_checks(
            reference,
            generation=reference.generation,
            route=route,
            observation=unavailable,
            native_step=0,
        )
        assert evidence.checks["bounded_reset_return"] is None
        assert evidence.checks["other_effectors_at_reset"] is None
        stale = reset_return_checks(
            reference, generation="new-reset", route=route, observation=observation, native_step=0
        )
        assert stale.checks["same_reset_generation"] is False
        declaration = f.episode.motion_declaration()
        with pytest.raises(MotionIntentError):
            replace(declaration, scoped_home_routes=(route, route))
        with pytest.raises(MotionIntentError):
            replace(declaration, scoped_home_routes=(replace(route, frame="world"),))
        assert (
            capture_reset_reference(
                f.backend.observe(),
                generation="new",
                geometry=f.backend.grasp_geometry(),
                native_step=1,
            )
            is None
        )
    finally:
        f.episode.close()
