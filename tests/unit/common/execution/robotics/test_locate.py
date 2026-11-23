"""Geometry, public-observation ownership and failure contracts; no simulator/model."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from alphacore.artifacts.schemas import ArtifactRef
from alphacore.environments.robotics.schemas import (
    PublicRobotObservation,
    PublicRobotRGBView,
    RobotGroundedPoint,
)

from alphaapollo.domains.robotics.runtime.locate_geometry import (
    CameraCalibration,
    depth_point,
    depth_region,
    project_point,
    triangulate,
)
from alphaapollo.domains.robotics.runtime.scene_ref import SceneRefRegistry, observation_digest
from alphaapollo.domains.robotics.tools.locate import LocateService
from alphaapollo.domains.robotics.tools.perception import PerceptionResult


def calibration(camera="a", x=0.0):
    pose = np.eye(4)
    pose[0, 3] = x
    return CameraCalibration(
        camera, 101, 81, [[100, 0, 50], [0, 100, 40], [0, 0, 1]], pose, "test_world"
    )


def observation(timestamp="t0", artifact="image-a"):
    return PublicRobotObservation(
        rgb_views=tuple(
            PublicRobotRGBView(
                name=n,
                role="fixed_camera",
                artifact_ref=ArtifactRef(id=artifact + n, type="image/png"),
                orientation="upright",
            )
            for n in ["a", "b"]
        ),
        observation_timestamp=timestamp,
    )


def test_point_reuses_core_optical_z_and_rigid_pose():
    result = depth_point(calibration(x=0.2), 2.0, (60, 35))
    assert result.point_m == pytest.approx([0.4, -0.1, 2.0])
    assert project_point(calibration(x=0.2), result.point_m) == pytest.approx([60, 35])
    assert result.method == "point_depth" and result.uncertainty_m > 0


@pytest.mark.parametrize("depth", [0, -1, float("nan"), float("inf"), True, 2000.0, "1"])
def test_invalid_depth_and_unconverted_millimetres_rejected(depth):
    with pytest.raises(ValueError):
        depth_point(calibration(), depth, (50, 40))


@pytest.mark.parametrize(
    "change",
    [
        {"depth_unit": "mm"},
        {"intrinsics": [[0, 0, 0], [0, 1, 0], [0, 0, 1]]},
        {"camera_to_world": np.diag([2, 1, 1, 1])},
        {"depth_noise_m": float("nan")},
    ],
)
def test_bad_calibration_rejected(change):
    with pytest.raises(ValueError):
        replace(calibration(), **change)


def test_depth_region_shape_mask_and_partial_coverage():
    c = calibration()
    d = np.full((81, 101), 2.0)
    mask = np.zeros(d.shape, dtype=bool)
    mask[39:42, 49:52] = True
    d[40, 50] = np.nan
    r = depth_region(c, d, mask=mask)
    assert (r.sample_count, r.valid_count, r.invalid_count) == (9, 8, 1)
    assert r.method == "mask_surface" and r.point_m == pytest.approx([0, 0, 2])
    assert depth_region(c, np.full(d.shape, 2.0), box=(49, 39, 51, 41)).method == "box_surface"
    with pytest.raises(ValueError):
        depth_region(c, d[:-1], mask=mask)
    with pytest.raises(ValueError):
        depth_region(c, d, mask=mask.astype(int))
    with pytest.raises(ValueError):
        depth_region(c, np.full(d.shape, np.nan), mask=mask)


def test_two_view_metric_point_and_noise_sensitivity():
    a, b = calibration("a", -0.1), calibration("b", 0.1)
    result = triangulate(a, (55, 40), b, (45, 40))
    assert result.point_m == pytest.approx([0, 0, 2], abs=1e-12)
    assert result.reprojection_error_px < 1e-10 and result.ray_gap_m < 1e-10
    assert result.uncertainty_m > 0


def test_two_view_rejects_parallel_bad_match_behind_and_frame_mismatch():
    a, b = calibration("a", -0.1), calibration("b", 0.1)
    for first, second in [((50, 40), (50, 40)), ((55, 20), (45, 60)), ((45, 40), (55, 40))]:
        with pytest.raises(ValueError):
            triangulate(a, first, b, second)
    with pytest.raises(ValueError):
        triangulate(a, (55, 40), replace(b, frame="other"), (45, 40))


def test_ref_is_server_owned_current_and_monotonic_expiring():
    now = [10.0]
    registry = SceneRefRegistry(clock=lambda: now[0])
    o = observation()
    ref = registry.issue(
        observation=o,
        frame="test_world",
        point_m=[0, 0, 2],
        issued_step=0,
        uncertainty_m=0.002,
        cameras=["a"],
        method="point_depth",
        ttl_s=1,
    )
    assert registry.resolve(ref.ref_id, o)["point_m"] == (0.0, 0.0, 2.0)
    with pytest.raises(ValueError):
        registry.resolve("agent-forged-inline-xyz", o)
    for changed in [observation("t1"), observation(artifact="image-changed")]:
        assert observation_digest(changed) != observation_digest(o)
        with pytest.raises(ValueError):
            registry.resolve(ref.ref_id, changed)
    now[0] = 11.0
    with pytest.raises(ValueError):
        registry.resolve(ref.ref_id, o)
    registry.clear()
    with pytest.raises(ValueError):
        registry.resolve(ref.ref_id, o)


def test_ref_rejects_bad_units_numbers_camera_and_capacity():
    r = SceneRefRegistry(max_refs=1)
    kw = dict(
        observation=observation(),
        frame="test_world",
        point_m=[0, 0, 1],
        issued_step=0,
        uncertainty_m=0.001,
        cameras=["a"],
        method="point_depth",
    )
    for update in [
        {"point_m": [float("nan"), 0, 1]},
        {"uncertainty_m": -1},
        {"cameras": ["private_camera"]},
        {"method": "segmentation_from_point"},
        {"ttl_s": 0},
    ]:
        with pytest.raises(ValueError):
            r.issue(**{**kw, **update})
    first = r.issue(**kw)
    with pytest.raises(RuntimeError):
        r.issue(**kw)
    replacement = r.issue(**{**kw, "issued_step": 1})
    assert r.resolve(replacement.ref_id, kw["observation"])["issued_step"] == 1
    with pytest.raises(ValueError):
        r.resolve(first.ref_id, kw["observation"])


class Episode:
    def __init__(self):
        self.current = observation()
        self.invalid = set()
        self.changed_sample = False

    def observe(self):
        return self.current

    def status(self):
        return SimpleNamespace(episode_steps_used=0)

    def camera_metadata(self):
        return {
            n: {
                "width": 101,
                "height": 81,
                "intrinsics": calibration().intrinsics,
                "extrinsics": calibration(n, x).camera_to_world,
            }
            for n, x in [("a", -0.1), ("b", 0.1)]
        }

    def back_project(self, *, camera, pixel_x, pixel_y):
        if (pixel_x, pixel_y) in self.invalid:
            raise ValueError("invalid depth")
        return RobotGroundedPoint(
            camera=camera,
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            image_width=101,
            image_height=81,
            depth_m=2.0,
            world_xyz=[
                (pixel_x - 50) * 0.02 + (-0.1 if camera == "a" else 0.1),
                (pixel_y - 40) * 0.02,
                2.0,
            ],
            steps_used=0,
            observation_timestamp="stale"
            if self.changed_sample
            else self.current.observation_timestamp,
        )


def service():
    e = Episode()
    return LocateService(e, SceneRefRegistry(), "test_world", 0.002)


def test_actual_service_point_box_registry_and_two_view():
    s = service()
    r = s.point(camera="a", pixel=(50, 40))
    assert s.references.resolve(r["reference"]["ref_id"], s.episode.observe())["point_m"] == (
        -0.1,
        0.0,
        2.0,
    )
    assert s.box(camera="a", box=(49, 39, 51, 41))["reference"]["method"] == "box_surface"
    assert s.two_view(
        first_camera="a", first_pixel=(55, 40), second_camera="b", second_pixel=(45, 40)
    )["reference"]["point_m"] == pytest.approx([0, 0, 2])
    s.episode.changed_sample = True
    with pytest.raises(ValueError):
        s.point(camera="a", pixel=(50, 40))


def test_segmentation_requires_provider_mask_not_point_or_centroid():
    s = service()
    with pytest.raises(RuntimeError):
        s.segment(camera="a", query="visible shape", point=(0.5, 0.5))
    s.provider = SimpleNamespace(
        inspect=lambda request: PerceptionResult(
            items=({"centroid_pixel": [50, 40]},),
            provider="CPU_fixture",
            metadata=provider_metadata(s),
        )
    )
    with pytest.raises(ValueError, match="actual mask grounding pixels"):
        s.segment(camera="a", query="visible shape", point=(0.5, 0.5))
    s.provider = SimpleNamespace(
        inspect=lambda request: PerceptionResult(
            items=({"grounding_pixels": [[49, 40], [50, 40], [51, 40]], "label": "visible shape"},),
            provider="CPU_fixture",
            metadata=provider_metadata(s),
        )
    )
    r = s.segment(camera="a", query="visible shape")[0]
    assert r["reference"]["method"] == "mask_surface" and r["measurement"]["valid_count"] == 3


def test_scene_ref_schema_matches_actual_serialized_contract():
    import json
    from pathlib import Path

    from pydantic import TypeAdapter

    from alphaapollo.domains.robotics.runtime.scene_ref import SceneRef

    path = (
        Path(__file__).resolve().parents[5]
        / "alphaapollo/domains/robotics/runtime/scene_ref.schema.json"
    )
    assert json.loads(path.read_text()) == TypeAdapter(SceneRef).json_schema()


def test_named_arm_public_measurement_changes_reference_digest():
    from alphacore.environments.robotics.schemas import PublicRobotArmState

    arm = PublicRobotArmState(
        joint_positions_rad=[0.0],
        end_effector_position_m=[0.0, 0.0, 1.0],
        end_effector_quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
        gripper_opening=0.5,
    )
    before = replace(observation(), arms={"named_arm": arm})
    after = replace(before, arms={"named_arm": replace(arm, gripper_opening=0.4)})
    assert observation_digest(before) != observation_digest(after)


def test_depth_allowance_covers_both_pixel_axes_with_skew():
    c = replace(
        calibration(),
        intrinsics=[[100.0, 35.0, 50.0], [0.0, 90.0, 40.0], [0.0, 0.0, 1.0]],
        depth_noise_m=0.0,
    )
    measured = depth_point(c, 2.0, (50, 40))
    inverse = np.linalg.inv(np.asarray(c.intrinsics))
    nominal = inverse @ [50.0, 40.0, 1.0] * 2.0
    errors = [
        np.linalg.norm(inverse @ [50.0 + x, 40.0 + y, 1.0] * 2.0 - nominal)
        for x in [-0.5, 0.5]
        for y in [-0.5, 0.5]
    ]
    assert measured.uncertainty_m == pytest.approx(max(errors))
    assert measured.uncertainty_m > 2.0 * 0.5 / 90.0


def test_production_scene_ref_includes_pixel_sensitivity_allowance():
    result = service().point(camera="a", pixel=(50, 40))
    assert result["reference"]["uncertainty_m"] > 0.002 + 2.0 * 0.5 / 100.0


def provider_metadata(s):
    from alphacore.environments.robotics.orientation import planner_image_transform

    view = next(v for v in s.episode.observe().rgb_views if v.name == "a")
    return {
        "source_artifact_id": view.artifact_ref.id,
        "camera": "a",
        "pixel_frame": "planner_visible",
        "input_transform": planner_image_transform(view.orientation).value,
        "frame": {"width": 101, "height": 81},
    }


@pytest.mark.parametrize(
    "change",
    [
        {"source_artifact_id": "another_image"},
        {"camera": "b"},
        {"pixel_frame": "stored"},
        {"input_transform": "another_transform"},
        {"frame": {"width": 81, "height": 101}},
    ],
)
def test_mask_reply_cannot_mint_reference_for_another_observation(change):
    s = service()
    metadata = {**provider_metadata(s), **change}
    s.provider = SimpleNamespace(
        inspect=lambda request: PerceptionResult(
            items=({"grounding_pixels": [[49, 40], [50, 40], [51, 40]]},),
            provider="CPU_fixture",
            metadata=metadata,
        )
    )
    with pytest.raises(ValueError):
        s.segment(camera="a", query="visible shape")


def test_unknown_camera_is_rejected_before_perception_provider_call():
    s = service()

    def fail_if_called(request):
        raise AssertionError("provider should not receive a private camera")

    s.provider = SimpleNamespace(inspect=fail_if_called)
    with pytest.raises(ValueError):
        s.segment(camera="private-camera", query="visible shape")


def test_segment_does_not_rebind_old_mask_to_next_observation_between_items():
    s = service()
    metadata = provider_metadata(s)
    item = {"grounding_pixels": [[49, 40], [50, 40], [51, 40]]}
    s.provider = SimpleNamespace(
        inspect=lambda request: PerceptionResult(
            items=(item, item), provider="CPU_fixture", metadata=metadata
        )
    )
    calls = [0]

    def changing_observation():
        calls[0] += 1
        if calls[0] == 5:
            s.episode.current = observation("new-frame")
        return s.episode.current

    s.episode.observe = changing_observation
    with pytest.raises(ValueError, match="mask observation changed"):
        s.segment(camera="a", query="visible shape")
