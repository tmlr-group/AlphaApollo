"""Locate execution (two-view triangulation, outlines, single-view depth) and HTTP service client."""

# ruff: noqa: E501 - model-facing error messages keep reviewed wording.
from __future__ import annotations

import base64
import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from alphaapollo.domains.robotics.tools._default_toolset.constants import (
    CAMERAS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    LOCATE_MAX_PAIRS,
    OUTLINE_MAX_HEIGHT_SPREAD_M,
    SINGLE_VIEW_FAULTS_KEPT,
    SINGLE_VIEW_HEALTH_TIMEOUT_S,
    SINGLE_VIEW_MAX_XY_M,
    SINGLE_VIEW_MIN_TIMEOUT_S,
    SINGLE_VIEW_TIMEOUT_S,
    SINGLE_VIEW_Z_RANGE_M,
    TABLE_HEIGHT_M,
    _fmt,
)
from alphaapollo.domains.robotics.tools._default_toolset.geometry import (
    _mark_image,
    _mark_image_many,
    _rounded,
    _visible_pixel,
    auto_correct_marks,
    outline_from_points,
    triangulate_marks,
)
from alphaapollo.domains.robotics.tools._default_toolset.specs import (
    ToolsetResponse,
    _ModelError,
)


@dataclass
class _Marked:
    camera: str
    pixel: tuple[int, int]


def _triangulate_pair(
    pair_marks: Sequence[_Marked],
    views: Mapping[str, Any],
    metadata: Mapping[str, Mapping[str, Any]],
    *,
    frame: str,
    auto_correct: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None, tuple[int, int] | None]:
    """Triangulate one two-camera mark pair, applying L1 auto-correction when enabled.

    Returns ``(result, original, suggestion)`` where ``original`` is the pre-correction
    triangulation result when auto-correction replaced it (else ``None``) and ``suggestion``
    is the visible pixel in ``pair_marks[1]``'s camera for the green ring (else ``None``).
    """

    from alphacore.environments.robotics.orientation import transform_stored_visible_pixel

    from alphaapollo.domains.robotics.runtime.locate_geometry import (
        CameraCalibration,
        _ray,
        project_point,
    )

    calibrations, stored = [], []
    for mark in pair_marks:
        view_name = CAMERAS[mark.camera]
        if view_name not in views or view_name not in metadata:
            raise RuntimeError(f"camera {mark.camera} has no current calibrated image")
        meta = metadata[view_name]
        if (meta["width"], meta["height"]) != (IMAGE_WIDTH, IMAGE_HEIGHT):
            raise RuntimeError("camera size differs from the published image size")
        calibrations.append(
            CameraCalibration(
                camera=view_name,
                width=meta["width"],
                height=meta["height"],
                intrinsics=meta["intrinsics"],
                camera_to_world=meta["extrinsics"],
                frame=frame,
            )
        )
        stored.append(
            transform_stored_visible_pixel(
                pixel_x=mark.pixel[0],
                pixel_y=mark.pixel[1],
                image_width=meta["width"],
                image_height=meta["height"],
                orientation=views[view_name].orientation,
            )
        )
    result = triangulate_marks(calibrations, stored, _ray, project_point)
    original = None
    if auto_correct and not result["valid"] and result.get("suggestion") is not None:
        corrected = auto_correct_marks(calibrations, stored, result["suggestion"])
        if corrected is not None:
            original, result = result, corrected
    second = pair_marks[1]
    second_meta = metadata[CAMERAS[second.camera]]
    second_view = views[CAMERAS[second.camera]]
    suggestion = None
    if original is not None:
        suggestion = _visible_pixel(result["mark"], second_meta, second_view.orientation)
    elif not result["valid"] and result.get("suggestion") is not None:
        suggestion = _visible_pixel(result["suggestion"], second_meta, second_view.orientation)
    return result, original, suggestion


def _points_count_message(*, several: bool, has_single_view: bool, max_sv: int) -> str:
    if several and has_single_view:
        return (
            f"points must list 1 to {max_sv} marks in one camera or one to "
            f"{LOCATE_MAX_PAIRS} pairs of marks"
        )
    if several:
        return f"points must list one to {LOCATE_MAX_PAIRS} pairs of marks"
    if has_single_view:
        return "points must list one or two marks"
    return "points must list exactly two marks"


def _parse_locate_args(toolset: Any, request: Any) -> tuple[list[_Marked], bool, bool, int]:
    """Validate ``locate`` arguments, pairing constraints, and view freshness."""

    points = request.arguments.get("points")
    several = toolset.behavior.locate_several
    has_single_view = toolset._single_view is not None
    max_sv = 2 * LOCATE_MAX_PAIRS if several else 1
    count_error = _points_count_message(
        several=several, has_single_view=has_single_view, max_sv=max_sv
    )
    if not isinstance(points, list) or not points:
        raise _ModelError("bad_argument", count_error)
    outline = request.arguments.get("outline", False) if several else False
    if type(outline) is not bool:
        raise _ModelError("bad_argument", "outline must be true or false")
    marks = []
    for index, point in enumerate(points):
        if not isinstance(point, Mapping):
            raise _ModelError("bad_argument", f"points[{index}] must be an object")
        camera = point.get("camera")
        if camera not in CAMERAS:
            raise _ModelError(
                "bad_argument", f"points[{index}].camera must be one of {list(CAMERAS)}"
            )
        for axis, size in (("x", IMAGE_WIDTH), ("y", IMAGE_HEIGHT)):
            value = point.get(axis)
            if type(value) is not int:
                raise _ModelError("bad_argument", f"points[{index}].{axis} must be an integer")
            if not 0 <= value < size:
                side = "width" if axis == "x" else "height"
                raise _ModelError(
                    "bad_argument",
                    f"points[{index}].{axis} = {value} is outside the image {side} "
                    f"(0 to {size - 1}).",
                )
        marks.append(_Marked(camera, (point["x"], point["y"])))
    same_camera = len({mark.camera for mark in marks}) == 1
    single_view_batch = has_single_view and (
        len(marks) == 1 or (several and same_camera and len(marks) <= max_sv)
    )
    if not single_view_batch:
        allowed = (
            tuple(range(2, 2 * LOCATE_MAX_PAIRS + 1, 2))
            if several
            else ((1, 2) if has_single_view else (2,))
        )
        if len(marks) not in allowed:
            raise _ModelError("bad_argument", count_error)
    if outline and (single_view_batch or len(marks) < 4):
        raise _ModelError("bad_argument", "outline needs two or more pairs of marks")
    if not single_view_batch:
        if len(marks) == 2 and marks[0].camera == marks[1].camera:
            raise _ModelError("bad_argument", "the two marks must be in two different cameras")
        if len(marks) > 2:
            for pair in range(0, len(marks), 2):
                if marks[pair].camera == marks[pair + 1].camera:
                    raise _ModelError(
                        "bad_argument",
                        f"points[{pair}] and points[{pair + 1}] must be in two different cameras",
                    )
    step = toolset._steps_used()
    for mark in marks:
        if toolset._delivered.get(mark.camera) != step:
            raise _ModelError(
                "stale_image",
                f"the {mark.camera} image is from before the last action. Call observe, "
                "then mark the point in the new image.",
            )
    return marks, outline, single_view_batch, step


def _record_locate_repeat(toolset: Any, step: int, marks: Sequence[_Marked]) -> int:
    key = (step, tuple((mark.camera, mark.pixel) for mark in marks))
    repeats = (
        toolset._last_locate[1] + 1
        if toolset._last_locate and toolset._last_locate[0] == key
        else 0
    )
    toolset._last_locate = (key, repeats)
    return repeats


def _build_two_view_response(
    toolset: Any,
    request: Any,
    marks: Sequence[_Marked],
    views: Mapping[str, Any],
    *,
    result: Mapping[str, Any],
    original: Mapping[str, Any] | None,
    suggestion: tuple[int, int] | None,
    repeats: int,
) -> ToolsetResponse:
    """Build the receipt and marked camera images for one two-view triangulation."""

    receipt: dict[str, Any] = {"valid": result["valid"]}
    if result["valid"]:
        receipt["point"] = _rounded(result["point"], 4)
    errors = result["reprojection_error_px"]
    # Tool results must be finite JSON; a ray that misses a camera has no pixel error.
    if all(math.isfinite(v) for v in errors):
        receipt["reprojection_error_px"] = [round(v, 1) for v in errors]
    if original is not None:
        # L1: measured with the suggestion; the model's own result is kept beside it.
        receipt["corrected"] = True
        receipt["correction_m"] = round(result["correction_m"], 4)
        receipt["suggestion"] = {
            "camera": marks[1].camera,
            "x": suggestion[0],
            "y": suggestion[1],
        }
        receipt["original"] = {"valid": False, "reason": original["reason"]}
        if all(math.isfinite(v) for v in original["reprojection_error_px"]):
            receipt["original"]["reprojection_error_px"] = [
                round(v, 1) for v in original["reprojection_error_px"]
            ]
    if not result["valid"]:
        receipt["reason"] = result["reason"]
        if suggestion is not None:
            receipt["suggestion"] = {
                "camera": marks[1].camera,
                "x": suggestion[0],
                "y": suggestion[1],
            }
        else:
            first, second = marks[0].camera, marks[1].camera
            receipt["reason"] += (
                f"; the line of sight of the {first} mark does not cross the {second} image, "
                f"so the {second} camera cannot see that point. Mark it in a camera that sees "
                "it, or move an arm so that its wrist camera sees it, then observe."
            )
    if toolset._single_view is not None:
        receipt["method"] = "two_view"
    if repeats:
        receipt["repeated"] = repeats
        receipt["note"] = (
            "Same marks on the same images as your previous locate call, so the result is "
            "the same. Change a mark or the camera, or act and observe first."
        )
    annotated = []
    for index, mark in enumerate(marks):
        view = views[CAMERAS[mark.camera]]
        extra = suggestion if index == 1 else None
        annotated.append(
            (
                f"{mark.camera.upper()} (MARKED)",
                _mark_image(toolset._load_view(view), mark.pixel, extra),
            )
        )
    return ToolsetResponse(request, receipt, annotated=annotated)


def execute_locate(
    toolset: Any, request: Any, *, deadline: float | None, remaining_steps: int | None
) -> ToolsetResponse:
    """Validate and execute one ``locate`` call (two-view, multi-pair outline, or single-view)."""

    marks, outline, single_view_batch, step = _parse_locate_args(toolset, request)
    if single_view_batch and len(marks) > 1:
        observation = toolset.episode.observe()
        views = {view.name: view for view in observation.rgb_views}
        metadata = toolset.episode.camera_metadata()
        return _locate_single_view_many(toolset, request, marks, views, metadata, step, deadline)
    if len(marks) > 2:
        return _locate_pairs(toolset, request, marks, outline=outline)
    repeats = _record_locate_repeat(toolset, step, marks)
    observation = toolset.episode.observe()
    views = {view.name: view for view in observation.rgb_views}
    metadata = toolset.episode.camera_metadata()
    if len(marks) == 1:
        return _locate_single_view(
            toolset, request, marks[0], views, metadata, step, repeats, deadline
        )
    result, original, suggestion = _triangulate_pair(
        marks,
        views,
        metadata,
        frame=toolset.frame,
        auto_correct=toolset.behavior.locate_auto_correct,
    )
    return _build_two_view_response(
        toolset,
        request,
        marks,
        views,
        result=result,
        original=original,
        suggestion=suggestion,
        repeats=repeats,
    )


def _locate_pairs(
    toolset: Any, request: Any, marks: Sequence[_Marked], *, outline: bool
) -> ToolsetResponse:
    """v1.2.4: measure each mark pair as a two-view point; the outline on request."""

    observation = toolset.episode.observe()
    views = {view.name: view for view in observation.rgb_views}
    metadata = toolset.episode.camera_metadata()
    drawn: dict[str, list] = {}
    results, valid = [], []
    for pair in range(0, len(marks), 2):
        pair_marks = marks[pair : pair + 2]
        result, original, ring = _triangulate_pair(
            pair_marks,
            views,
            metadata,
            frame=toolset.frame,
            auto_correct=toolset.behavior.locate_auto_correct,
        )
        entry: dict[str, Any] = {"valid": result["valid"]}
        if result["valid"]:
            entry["point"] = _rounded(result["point"], 4)
            valid.append(result["point"])
        else:
            entry["reason"] = result["reason"]
        second = pair_marks[1]
        if original is not None:
            entry.update(corrected=True, correction_m=round(result["correction_m"], 4))
        if ring is not None:
            entry["suggestion"] = {"camera": second.camera, "x": ring[0], "y": ring[1]}
        label = str(pair // 2 + 1)
        drawn.setdefault(pair_marks[0].camera, []).append((pair_marks[0].pixel, None, label))
        drawn.setdefault(second.camera, []).append((second.pixel, ring, label))
        results.append(entry)
    receipt: dict[str, Any] = {"points": results}
    if toolset._single_view is not None:
        receipt["method"] = "two_view"
    if outline:
        if len(valid) < len(results):
            receipt["outline_error"] = "every pair must be valid; mark the invalid ones again"
        else:
            heights = [point[2] for point in valid]
            spread = max(heights) - min(heights)
            if spread > OUTLINE_MAX_HEIGHT_SPREAD_M:
                receipt["outline_error"] = (
                    f"the points differ by {spread:.3f} m in height, more than "
                    f"{_fmt(OUTLINE_MAX_HEIGHT_SPREAD_M)} m: they are not on one flat top face"
                )
            else:
                receipt["outline"] = outline_from_points(valid)
    annotated = [
        (
            f"{camera.upper()} (MARKED)",
            _mark_image_many(toolset._load_view(views[CAMERAS[camera]]), items),
        )
        for camera, items in drawn.items()
    ]
    return ToolsetResponse(request, receipt, annotated=annotated)


def _locate_single_view_many(
    toolset: Any,
    request: Any,
    marks: Sequence[_Marked],
    views: Mapping[str, Any],
    metadata: Mapping[str, Mapping[str, Any]],
    step: int,
    deadline: float | None = None,
) -> ToolsetResponse:
    """Measure 2..2*LOCATE_MAX_PAIRS marks from one camera in a single call."""

    from alphacore.environments.robotics.orientation import transform_stored_visible_pixel

    camera = marks[0].camera
    view_name = CAMERAS[camera]
    if view_name not in views or view_name not in metadata:
        raise RuntimeError(f"camera {camera} has no current calibrated image")
    view, meta = views[view_name], metadata[view_name]
    if toolset._load_artifact is None:
        raise RuntimeError("locate needs the episode artifact loader")
    image_png = toolset._load_artifact(view.artifact_ref)
    results: list[dict[str, Any]] = []
    drawn: list[tuple[tuple[int, int], tuple[int, int] | None, str]] = []
    audit = toolset.single_view_audit
    batch_deadline = time.monotonic() + SINGLE_VIEW_TIMEOUT_S
    if deadline is not None:
        batch_deadline = min(deadline, batch_deadline)
    aborted_fault: str | None = None
    for idx, mark in enumerate(marks, 1):
        stored = transform_stored_visible_pixel(
            pixel_x=mark.pixel[0],
            pixel_y=mark.pixel[1],
            image_width=meta["width"],
            image_height=meta["height"],
            orientation=view.orientation,
        )
        remaining = batch_deadline - time.monotonic()
        timeout_s = max(SINGLE_VIEW_MIN_TIMEOUT_S, min(SINGLE_VIEW_TIMEOUT_S, remaining))
        if aborted_fault is not None:
            point, reason, fault = None, "", aborted_fault
        elif remaining <= 0:
            point, reason, fault = None, "", "batch timeout exhausted"
            aborted_fault = fault
        else:
            try:
                result = toolset._single_view(
                    image_png=image_png,
                    intrinsics=meta["intrinsics"],
                    extrinsics=meta["extrinsics"],
                    pixel=[int(stored[0]), int(stored[1])],
                    table_height_m=TABLE_HEIGHT_M,
                    cache_key=f"{camera}@{step}",
                    timeout_s=timeout_s,
                )
            except Exception as error:  # noqa: BLE001 - service fault reported per point
                if not toolset._single_view_faults:
                    raise
                status = getattr(error, "code", None)
                point, reason = None, ""
                fault = (
                    f"HTTP status {status}"
                    if isinstance(status, int)
                    else f"no usable answer ({type(error).__name__})"
                )
            else:
                point, reason, fault = _single_view_point(result)
                if fault is not None and not toolset._single_view_faults:
                    raise RuntimeError(f"single-view depth service failed: {fault}")
            audit["calls"] += 1
            if fault is not None:
                aborted_fault = fault
                audit["service_faults"] += 1
                if len(audit["faults"]) < SINGLE_VIEW_FAULTS_KEPT:
                    audit["faults"].append(
                        {
                            "step": step,
                            "camera": camera,
                            "fault": fault,
                            "timeout_s": round(timeout_s, 1),
                        }
                    )
            elif point is not None:
                audit["measured"] += 1
            else:
                audit["not_measured"] += 1
        entry: dict[str, Any] = {"valid": point is not None}
        if point is not None:
            entry["point"] = _rounded(point, 4)
        elif fault is None:
            entry["reason"] = reason
        else:
            entry["error"] = "service_fault"
            entry["reason"] = (
                f"the single-view depth service failed: {fault}. No measurement was made; "
                "mark the same point in two cameras to locate it now."
            )
        results.append(entry)
        drawn.append((mark.pixel, None, str(idx)))
    receipt: dict[str, Any] = {"method": "single_view", "points": results}
    annotated = [(f"{camera.upper()} (MARKED)", _mark_image_many(toolset._load_view(view), drawn))]
    return ToolsetResponse(request, receipt, annotated=annotated)


def _locate_single_view(
    toolset: Any,
    request: Any,
    mark: _Marked,
    views: Mapping[str, Any],
    metadata: Mapping[str, Mapping[str, Any]],
    step: int,
    repeats: int,
    deadline: float | None = None,
) -> ToolsetResponse:
    from alphacore.environments.robotics.orientation import transform_stored_visible_pixel

    view_name = CAMERAS[mark.camera]
    if view_name not in views or view_name not in metadata:
        raise RuntimeError(f"camera {mark.camera} has no current calibrated image")
    view, meta = views[view_name], metadata[view_name]
    stored = transform_stored_visible_pixel(
        pixel_x=mark.pixel[0],
        pixel_y=mark.pixel[1],
        image_width=meta["width"],
        image_height=meta["height"],
        orientation=view.orientation,
    )
    if toolset._load_artifact is None:
        raise RuntimeError("locate needs the episode artifact loader")
    receipt: dict[str, Any] = {"method": "single_view"}
    timeout_s = SINGLE_VIEW_TIMEOUT_S
    if deadline is not None:
        timeout_s = max(SINGLE_VIEW_MIN_TIMEOUT_S, min(timeout_s, deadline - time.monotonic()))
    image_png = toolset._load_artifact(view.artifact_ref)
    try:
        # The stored image and pixel, with the calibration of the stored frame.
        result = toolset._single_view(
            image_png=image_png,
            intrinsics=meta["intrinsics"],
            extrinsics=meta["extrinsics"],
            pixel=[int(stored[0]), int(stored[1])],
            table_height_m=TABLE_HEIGHT_M,
            cache_key=f"{mark.camera}@{step}",
            timeout_s=timeout_s,
        )
    except Exception as error:  # noqa: BLE001 - a service fault, reported and recorded
        status = getattr(error, "code", None)
        point, reason = None, ""
        fault = (
            f"HTTP status {status}"
            if isinstance(status, int)
            else f"no usable answer ({type(error).__name__})"
        )
    else:
        point, reason, fault = _single_view_point(result)
    audit = toolset.single_view_audit
    audit["calls"] += 1
    receipt["valid"] = point is not None
    if point is not None:
        audit["measured"] += 1
        receipt["point"] = _rounded(point, 4)
    elif fault is None:
        audit["not_measured"] += 1
        receipt["reason"] = reason
    else:
        audit["service_faults"] += 1
        if len(audit["faults"]) < SINGLE_VIEW_FAULTS_KEPT:
            audit["faults"].append(
                {
                    "step": step,
                    "camera": mark.camera,
                    "fault": fault,
                    "timeout_s": round(timeout_s, 1),
                }
            )
        receipt["error"] = "service_fault"
        receipt["reason"] = (
            f"the single-view depth service failed: {fault}. No measurement was made; "
            "this is not caused by your mark. Mark the same point in two cameras to "
            "locate it now."
        )
    if repeats:
        receipt["repeated"] = repeats
        receipt["note"] = (
            "Same mark on the same image as your previous locate call, so the result is "
            "the same. Change the mark or the camera, or act and observe first."
        )
    marked = _mark_image(toolset._load_view(view), mark.pixel, None)
    return ToolsetResponse(
        request, receipt, annotated=[(f"{mark.camera.upper()} (MARKED)", marked)]
    )


# ---------------------------------------------------------------------------
# Single-view depth service HTTP client & reply validation
# ---------------------------------------------------------------------------


def _single_view_point(result: Any) -> tuple[list[float] | None, str, str | None]:
    """``(point, reason, fault)`` of a single-view service reply.

    The reply comes from another process. An object with ``valid`` true and three
    finite coordinates inside the workspace box is a point; ``valid`` false with a
    reason, or a point outside the box, is a measurement that failed (``reason``).
    Anything else breaks the protocol: ``fault`` says how, and the call is a service
    fault, not a measurement.
    """

    if not isinstance(result, Mapping):
        return None, "", "a reply that is not a JSON object"
    valid = result.get("valid")
    if valid is False:
        reason = result.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            return None, "", "a failed measurement without a reason"
        return None, reason, None
    if valid is not True:
        return None, "", "a reply without valid true or false"
    point = result.get("point")
    if (
        not isinstance(point, (list, tuple))
        or len(point) != 3
        or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for v in point
        )
    ):
        return None, "", "a valid reply without a finite 3D point"
    low, high = SINGLE_VIEW_Z_RANGE_M
    if max(abs(point[0]), abs(point[1])) > SINGLE_VIEW_MAX_XY_M or not low <= point[2] <= high:
        return (
            None,
            "the single-view depth result lies outside the workspace, so it is not a "
            "measurement of this point; use two cameras",
            None,
        )
    return [float(v) for v in point], "", None


class SingleViewClient:
    """HTTP client of a single-view locate service (``examples/robotics/services``).

    The service receives one RGB image with its calibration, one pixel and the table
    height, and returns the world point on the line of sight of that pixel. It sees
    nothing else of the episode.
    """

    def __init__(self, url: str, *, timeout_s: float = SINGLE_VIEW_TIMEOUT_S) -> None:
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise ValueError("the single-view locate service needs an http(s) URL")
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s

    def __call__(
        self,
        *,
        image_png: Any,
        intrinsics: Any,
        extrinsics: Any,
        pixel: Any,
        table_height_m: Any,
        cache_key: Any,
        timeout_s: float | None = None,
    ) -> Any:
        """``timeout_s`` (the episode's remaining time) only shortens the client's own."""

        import urllib.request

        body = json.dumps(
            {
                "image_png_b64": base64.b64encode(image_png).decode("ascii"),
                "intrinsics": np.asarray(intrinsics, dtype=float).tolist(),
                "extrinsics": np.asarray(extrinsics, dtype=float).tolist(),
                "pixel": list(pixel),
                "table_height_m": float(table_height_m),
                "cache_key": cache_key,
            }
        ).encode()
        request = urllib.request.Request(
            self.url + "/locate", data=body, headers={"Content-Type": "application/json"}
        )
        timeout = self.timeout_s if timeout_s is None else min(self.timeout_s, timeout_s)
        # The service is addressed directly: an http_proxy in the environment must not
        # receive the image, and cannot reach a loopback service anyway.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=timeout) as response:
            return json.loads(response.read())

    def health(self, *, timeout_s: float = SINGLE_VIEW_HEALTH_TIMEOUT_S) -> dict[str, str]:
        """The service's model identity from ``GET /health``; raise if it has none.

        Checked at run start (the identity goes into the method identity, the URL does
        not) and at every episode start (an episode against a dead or swapped service is
        infrastructure-invalid, not a model failure).
        """

        import urllib.request

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(self.url + "/health", timeout=timeout_s) as response:
                reply = json.loads(response.read())
        except Exception as error:
            raise SingleViewServiceError(
                f"single-view locate service {self.url} did not answer /health: "
                f"{type(error).__name__}: {error}"
            ) from error
        return service_identity(reply, url=self.url)


class SingleViewServiceError(RuntimeError):
    """The single-view locate service is unreachable or does not speak its protocol."""


_SHA256 = re.compile(r"[0-9a-f]{64}")


def service_identity(reply: Any, *, url: str = "the single-view locate service") -> dict[str, str]:
    """``{model, weights_sha256, code_sha256}`` of a ``/health`` reply, or raise."""

    if not isinstance(reply, Mapping) or reply.get("ok") is not True:
        raise SingleViewServiceError(f"{url} /health is not ok: {reply!r:.200}")
    model = reply.get("model")
    if not isinstance(model, str) or not model.strip():
        raise SingleViewServiceError(f"{url} /health names no model")
    identity = {"model": model}
    for key in ("weights_sha256", "code_sha256"):
        value = reply.get(key)
        if not isinstance(value, str) or not _SHA256.fullmatch(value):
            raise SingleViewServiceError(f"{url} /health has no {key} (64 hex digits)")
        identity[key] = value
    return identity
