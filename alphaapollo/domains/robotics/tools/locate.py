"""Explicit opt-in locate service; no default grants or hidden simulator state.

Depth uses the existing episode boundary. Semantic masks use the existing
PerceptionProvider contract; a point prompt alone is never a segmentation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import median
from typing import Any

from alphacore.environments.robotics.orientation import (
    planner_image_transform,
    transform_stored_visible_pixel,
)

from alphaapollo.domains.robotics.runtime.locate_geometry import (
    CameraCalibration,
    SurfaceEstimate,
    depth_point,
    triangulate,
)
from alphaapollo.domains.robotics.runtime.scene_ref import SceneRefRegistry, observation_digest
from alphaapollo.domains.robotics.tools.perception import PerceptionProvider, PerceptionRequest


@dataclass
class LocateService:
    """Server-side measurement entry point consumed by explicit tool bindings.

    ``frame`` is supplied by the qualified backend composition, never by the
    evaluated agent. ``depth_uncertainty_m`` is a disclosed sensor allowance.
    The owning Environment clears ``references`` on reset and close.
    """

    episode: Any
    references: SceneRefRegistry
    frame: str
    depth_uncertainty_m: float
    provider: PerceptionProvider | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.frame, str) or not self.frame.strip():
            raise ValueError("qualified backend frame must be explicit")
        if (
            isinstance(self.depth_uncertainty_m, bool)
            or not math.isfinite(self.depth_uncertainty_m)
            or self.depth_uncertainty_m < 0
        ):
            raise ValueError("depth_uncertainty_m must be finite and nonnegative")

    def _ground(
        self,
        camera: str,
        pixels: Sequence[tuple[int, int]],
        method: str,
        *,
        ttl_s: float,
        expected_observation: str | None = None,
    ) -> Mapping[str, Any]:
        before = self.episode.observe()
        if expected_observation is not None and observation_digest(before) != expected_observation:
            raise ValueError("mask observation changed before depth grounding")
        step = self.episode.status().episode_steps_used
        if camera not in {v.name for v in before.rgb_views}:
            raise ValueError("camera must be a current public view")
        if not pixels or len(pixels) > 64 or len(set(pixels)) != len(pixels):
            raise ValueError("measurement requires 1 to 64 distinct pixels")
        metadata = self.episode.camera_metadata()[camera]
        calibration = CameraCalibration(
            camera=camera,
            width=metadata["width"],
            height=metadata["height"],
            intrinsics=metadata["intrinsics"],
            camera_to_world=metadata["extrinsics"],
            frame=self.frame,
            depth_noise_m=self.depth_uncertainty_m,
        )
        orientation = next(v.orientation for v in before.rgb_views if v.name == camera)
        points = []
        allowances = []
        invalid = 0
        for x, y in pixels:
            if type(x) is not int or type(y) is not int or min(x, y) < 0:
                raise ValueError("pixels must contain nonnegative integer x/y")
            try:
                point = self.episode.back_project(camera=camera, pixel_x=x, pixel_y=y)
            except Exception:  # Invalid depth is explicit coverage, never an invented zero point.
                invalid += 1
                continue
            if (point.steps_used, point.observation_timestamp) != (
                step,
                before.observation_timestamp,
            ):
                raise ValueError("depth sample belongs to another observation or step")
            if (
                not math.isfinite(point.depth_m)
                or point.depth_m <= 0
                or any(not math.isfinite(v) for v in point.world_xyz)
            ):
                invalid += 1
                continue
            stored_pixel = transform_stored_visible_pixel(
                pixel_x=x,
                pixel_y=y,
                image_width=metadata["width"],
                image_height=metadata["height"],
                orientation=orientation,
            )
            estimate = depth_point(calibration, point.depth_m, stored_pixel)
            if math.dist(estimate.point_m, point.world_xyz) > 1e-5:
                raise ValueError(
                    "backend geometry and current calibration disagree; pixel model unsupported"
                )
            allowances.append(estimate.uncertainty_m)
            points.append(tuple(point.world_xyz))
        if observation_digest(self.episode.observe()) != observation_digest(before):
            raise ValueError("observation changed during locate")
        required = 1 if method == "point_depth" else 3
        if len(points) < required:
            raise ValueError(f"insufficient valid depth samples: {len(points)}/{len(pixels)}")
        center = tuple(median(p[i] for p in points) for i in range(3))
        spread = max(math.dist(p, center) for p in points)
        estimate = SurfaceEstimate(
            center,
            spread + max(allowances),
            self.frame,
            method,
            len(pixels),
            len(points),
            invalid,
        )
        ref = self.references.issue(
            observation=before,
            frame=self.frame,
            point_m=estimate.point_m,
            issued_step=step,
            uncertainty_m=estimate.uncertainty_m,
            cameras=(camera,),
            method=method,
            ttl_s=ttl_s,
        )
        return {
            "reference": ref.to_dict(),
            "measurement": estimate.to_dict(),
            "interpretation": (
                "visible_surface; not object_center, grasp_pose, reachability "
                "or collision clearance"
            ),
        }

    def point(
        self, *, camera: str, pixel: tuple[int, int], ttl_s: float = 5.0
    ) -> Mapping[str, Any]:
        return self._ground(camera, [pixel], "point_depth", ttl_s=ttl_s)

    def box(
        self, *, camera: str, box: tuple[int, int, int, int], ttl_s: float = 5.0
    ) -> Mapping[str, Any]:
        if len(box) != 4 or any(type(v) is not int for v in box):
            raise ValueError("box requires integer x0,y0,x1,y1")
        x0, y0, x1, y1 = box
        meta = self.episode.camera_metadata()[camera]
        if not 0 <= x0 < x1 < meta["width"] or not 0 <= y0 < y1 < meta["height"]:
            raise ValueError("box must be inside the calibrated public image")
        xs = sorted({x0, (x0 + x1) // 2, x1})
        ys = sorted({y0, (y0 + y1) // 2, y1})
        return self._ground(camera, [(x, y) for y in ys for x in xs], "box_surface", ttl_s=ttl_s)

    def segment(
        self,
        *,
        camera: str,
        query: str,
        point: tuple[float, float] | None = None,
        ttl_s: float = 5.0,
    ) -> list[Mapping[str, Any]]:
        if self.provider is None:
            raise RuntimeError("segmentation provider unsupported; a point is not a segmentation")
        observation = self.episode.observe()
        view = next((v for v in observation.rgb_views if v.name == camera), None)
        if view is None:
            raise ValueError("camera must be a current public view")
        result = self.provider.inspect(
            PerceptionRequest(
                operation="segment",
                observation=observation,
                query=query,
                point=point,
                camera=camera,
            )
        )
        if observation_digest(self.episode.observe()) != observation_digest(observation):
            raise ValueError("observation changed during segmentation")
        self._validate_segment_result(observation, result, camera)
        grounded = []
        for item in result.items:
            pixels = item.get("grounding_pixels")
            if not isinstance(pixels, (tuple, list)) or not 3 <= len(pixels) <= 64:
                raise ValueError(
                    "provider must return actual mask grounding pixels; "
                    "centroid or point alone is insufficient"
                )
            if item.get("camera", camera) != camera:
                raise ValueError("mask belongs to another camera")
            if any(not isinstance(p, (tuple, list)) or len(p) != 2 for p in pixels):
                raise ValueError("mask grounding pixels must contain x/y pairs")
            measurement = dict(
                self._ground(
                    camera,
                    [tuple(p) for p in pixels],
                    "mask_surface",
                    ttl_s=ttl_s,
                    expected_observation=observation_digest(observation),
                )
            )
            measurement["segmentation"] = {
                "provider": result.provider,
                "model": result.model,
                "label": item.get("label"),
                "score": item.get("score"),
            }
            grounded.append(measurement)
        return grounded

    def _validate_segment_result(self, observation, result, camera):
        view = next((v for v in observation.rgb_views if v.name == camera), None)
        if view is None:
            raise ValueError("camera must be a current public view")
        expected = {
            "source_artifact_id": view.artifact_ref.id,
            "camera": camera,
            "pixel_frame": "planner_visible",
            "input_transform": planner_image_transform(view.orientation).value,
        }
        if any(result.metadata.get(name) != value for name, value in expected.items()):
            raise ValueError("mask provider did not bind the requested image/camera/pixel frame")
        dimensions = self.episode.camera_metadata()[camera]
        if result.metadata.get("frame") != {
            "width": dimensions["width"],
            "height": dimensions["height"],
        }:
            raise ValueError("mask dimensions do not match the calibrated public image")

    def two_view(
        self,
        *,
        first_camera: str,
        first_pixel: tuple[int, int],
        second_camera: str,
        second_pixel: tuple[int, int],
        ttl_s: float = 5.0,
    ) -> Mapping[str, Any]:
        observation = self.episode.observe()
        step = self.episode.status().episode_steps_used
        views = {v.name: v for v in observation.rgb_views}
        metadata = self.episode.camera_metadata()
        calibrations = []
        stored_pixels = []
        for camera, pixel in [(first_camera, first_pixel), (second_camera, second_pixel)]:
            if camera not in views or camera not in metadata:
                raise ValueError("two_view requires current public calibrated camera views")
            meta = metadata[camera]
            calibrations.append(
                CameraCalibration(
                    camera=camera,
                    width=meta["width"],
                    height=meta["height"],
                    intrinsics=meta["intrinsics"],
                    camera_to_world=meta["extrinsics"],
                    frame=self.frame,
                )
            )
            stored_pixels.append(
                transform_stored_visible_pixel(
                    pixel_x=pixel[0],
                    pixel_y=pixel[1],
                    image_width=meta["width"],
                    image_height=meta["height"],
                    orientation=views[camera].orientation,
                )
            )
        estimate = triangulate(calibrations[0], stored_pixels[0], calibrations[1], stored_pixels[1])
        if observation_digest(self.episode.observe()) != observation_digest(observation):
            raise ValueError("observation changed during triangulation")
        ref = self.references.issue(
            observation=observation,
            frame=estimate.frame,
            point_m=estimate.point_m,
            issued_step=step,
            uncertainty_m=estimate.uncertainty_m,
            cameras=(first_camera, second_camera),
            method="two_view",
            ttl_s=ttl_s,
        )
        return {
            "reference": ref.to_dict(),
            "measurement": estimate.to_dict(),
            "correspondence": "caller_supplied; no semantic match inferred",
        }
