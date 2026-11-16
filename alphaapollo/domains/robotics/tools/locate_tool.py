"""Explicit locate grant, episode lifetime authority and public tool receipts."""

from __future__ import annotations

import json
import math
import time
import traceback
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace

from alphaapollo.domains.robotics.runtime.evidence import record_handler
from alphaapollo.domains.robotics.runtime.scene_ref import SceneRefRegistry, observation_digest
from alphaapollo.domains.robotics.tools._shared import object_schema
from alphaapollo.domains.robotics.tools.locate import LocateService
from alphaapollo.domains.robotics.tools.perception import PerceptionRequest, PerceptionResult
from alphaapollo.tool_execution.tools.base import ToolError, ToolResponse, ToolSpec
from alphaapollo.tool_execution.tools.registry import ToolCatalog

_PIXEL = {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 2, "maxItems": 2}
LOCATE_SPEC = ToolSpec(
    tool_id="locate",
    source="Experimental episode-owned visible-surface measurement",
    description=(
        "Measure the current visible surface and return an opaque SceneRef usable by act. "
        "point uses one pixel; box samples an image rectangle without claiming segmentation; "
        "segment uses a real bound mask provider; two_view requires corresponding pixels "
        "in two calibrated cameras. A surface is not an object center or a grasp pose. "
        "Ambiguous segments return candidates until instance_index selects one. "
        "Reference lifetime/frame are operator-owned; references expire when the observation "
        "or step changes. This read-only tool advances no native steps."
    ),
    parameters=object_schema(
        {
            "method": {"type": "string", "enum": ["point", "box", "segment", "two_view"]},
            "camera": {"type": "string"},
            "pixel": _PIXEL,
            "box": {
                "type": "array",
                "items": {"type": "integer", "minimum": 0},
                "minItems": 4,
                "maxItems": 4,
            },
            "query": {
                "type": "string",
                "description": "Nonempty text query, at most 256 characters",
            },
            "instance_index": {"type": "integer", "minimum": 0, "maximum": 9},
            "second_camera": {"type": "string"},
            "second_pixel": _PIXEL,
        },
        required=("method", "camera"),
    ),
)


@dataclass(frozen=True, slots=True)
class LocatePolicy:
    """Operator declaration; never decoded from model-controlled tool arguments.

    Paused step-locked worlds can use the original deadline without an extra
    age cap. Live worlds require an explicit age allowance. Neither policy
    relaxes current step/observation/episode ownership or extends the deadline.
    """

    frame: str
    depth_uncertainty_m: float
    max_reference_uncertainty_m: float
    motion_model: str
    max_age_s: float | None = None
    methods: tuple[str, ...] = ("point", "box", "two_view")

    def __post_init__(self):
        if not isinstance(self.frame, str) or not self.frame.strip():
            raise ValueError("locate policy requires a qualified public frame")
        for name in ("depth_uncertainty_m", "max_reference_uncertainty_m"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.max_reference_uncertainty_m <= 0:
            raise ValueError("max_reference_uncertainty_m must be positive")
        if self.motion_model not in {"step_locked", "live"}:
            raise ValueError("motion_model must be operator-declared step_locked or live")
        if self.motion_model == "live" and self.max_age_s is None:
            raise ValueError("live references require an explicit operator age allowance")
        if self.max_age_s is not None and (
            isinstance(self.max_age_s, bool)
            or not isinstance(self.max_age_s, (int, float))
            or not math.isfinite(self.max_age_s)
            or self.max_age_s <= 0
        ):
            raise ValueError("max_age_s must be finite and positive when declared")
        methods = tuple(self.methods)
        if (
            not methods
            or len(set(methods)) != len(methods)
            or set(methods) - {"point", "box", "segment", "two_view"}
        ):
            raise ValueError("locate methods must be a distinct supported nonempty subset")
        object.__setattr__(self, "methods", methods)

    @property
    def requires_metric_depth(self) -> bool:
        return any(method != "two_view" for method in self.methods)


def locate_spec(policy: LocatePolicy) -> ToolSpec:
    # ToolSpec contains frozen nested JSON; use the canonical thaw at the boundary.
    from alphaapollo.domains.robotics.tools._shared import thaw_json

    parameters = thaw_json(LOCATE_SPEC.parameters)
    parameters["properties"]["method"]["enum"] = list(policy.methods)
    return replace(LOCATE_SPEC, parameters=parameters)


class LocateResponse(ToolResponse):
    __slots__ = ("public_receipt",)

    def __init__(self, request, payload, *, failed=False, private_error=""):
        super().__init__(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=json.dumps(payload, sort_keys=True),
            exit_code=int(failed),
            stdout_format="json",
            stderr=private_error,
        )
        object.__setattr__(self, "public_receipt", deepcopy(payload))


class _EpisodeReferences(SceneRefRegistry):
    def __init__(self, episode, policy, deadline, clock, cancelled):
        super().__init__(clock=clock)
        self.episode, self.policy, self.deadline = episode, policy, deadline
        self.cancelled = cancelled

    def check_episode(self):
        if self.cancelled():
            raise ValueError("cancelled")
        if self._clock() >= self.deadline:
            raise ValueError("episode_deadline")
        if self.episode.status().done:
            raise ValueError("episode_terminal")

    def issue(self, **kwargs):
        self.check_episode()
        if kwargs["issued_step"] != self.episode.status().episode_steps_used:
            raise ValueError("reference_step_changed")
        kwargs["ttl_s"] = min(kwargs["ttl_s"], self.deadline - self._clock())
        return super().issue(**kwargs)

    def resolve(self, ref_id, current_public_observation):
        self.check_episode()
        ref = super().resolve(ref_id, current_public_observation)
        if ref["issued_step"] != self.episode.status().episode_steps_used:
            raise ValueError("reference_step_changed")
        if ref["uncertainty_m"] > self.policy.max_reference_uncertainty_m:
            raise ValueError("reference_uncertainty_exceeds_operator_allowance")
        return ref


class _ReadOnlyGeometry:
    def __init__(self, episode, guard):
        self.episode, self.guard = episode, guard

    def _read(self, name, **kwargs):
        self.guard()
        result = getattr(self.episode, name)(**kwargs)
        self.guard()
        return result

    def observe(self):
        return self._read("observe")

    def status(self):
        return self._read("status")

    def camera_metadata(self):
        return self._read("camera_metadata")

    def back_project(self, **kwargs):
        return self._read("back_project", **kwargs)


class _SelectedMaskResult:
    """One real forward, then a selected instance of that same acknowledged result."""

    def __init__(self, result):
        self.result = result

    def inspect(self, request):
        return self.result


class LocateTools:
    """One episode's authorized measurement/ref authority; close clears its refs."""

    def __init__(
        self,
        episode,
        *,
        policy: LocatePolicy,
        deadline_monotonic: float,
        provider=None,
        capabilities=None,
        clock: Callable[[], float] = time.monotonic,
        cancelled: Callable[[], bool] | None = None,
        owns_provider=True,
    ):
        if not isinstance(policy, LocatePolicy):
            raise TypeError("locate requires LocatePolicy")
        if (
            isinstance(deadline_monotonic, bool)
            or not isinstance(deadline_monotonic, (int, float))
            or not math.isfinite(deadline_monotonic)
        ):
            raise ValueError("locate requires the original absolute episode deadline")
        if "segment" in policy.methods and provider is None:
            raise ValueError("locate segment method requires a real perception provider")
        self.episode, self.policy, self.provider = episode, policy, provider
        self.capabilities = capabilities
        self.clock, self.cancelled = clock, cancelled or (lambda: False)
        self.owns_provider = owns_provider
        self.references = _EpisodeReferences(
            episode, policy, deadline_monotonic, clock, self.cancelled
        )
        # Environment owns initialization; binding must not inspect an unreset episode.
        self.spec = locate_spec(policy)
        self._catalog = ToolCatalog((self.spec,))
        self._tool_deadline = None
        self._closed = False
        self._before_steps = None

    def resolve(self, ref_id, current_public_observation):
        if self._closed:
            raise ValueError("reference_owner_closed")
        return self.references.resolve(ref_id, current_public_observation)

    def _guard(self):
        if self._closed:
            raise ValueError("reference_owner_closed")
        self.references.check_episode()
        if self._tool_deadline is not None and self.clock() >= self._tool_deadline:
            raise ValueError("tool_timeout")

    def _progress(self):
        if self._before_steps is None:
            return {"simulator_steps_executed": 0}
        try:
            after = self.episode.status().episode_steps_used
            if type(after) is not int or after < self._before_steps:
                raise ValueError("invalid step counter")
            return {"simulator_steps_executed": after - self._before_steps}
        except Exception:
            return {"progress_uncertain": True}

    def _reply(self, request, payload):
        self._guard()
        progress = self._progress()
        if progress.get("progress_uncertain") or progress.get("simulator_steps_executed") != 0:
            return LocateResponse(
                request,
                {
                    "status": "rejected",
                    "code": "read_only_progress_invalid",
                    "reference": None,
                    **progress,
                },
                failed=True,
            )
        return LocateResponse(request, {**payload, **progress})

    @record_handler
    def execute(self, request, context):
        try:
            invalid = self._catalog.resolve(request)
            if isinstance(invalid, ToolError):
                raise ValueError("invalid_arguments")
            self._before_steps = self.episode.status().episode_steps_used
            timeout = context.effective_timeout_s()
            self._tool_deadline = (
                min(self.references.deadline, self.clock() + timeout)
                if timeout is not None
                else self.references.deadline
            )
            self._guard()
            args = request.arguments
            method = args["method"]
            required = {
                "point": {"method", "camera", "pixel"},
                "box": {"method", "camera", "box"},
                "segment": {"method", "camera", "query"},
                "two_view": {"method", "camera", "pixel", "second_camera", "second_pixel"},
            }[method]
            optional = {"instance_index"} if method == "segment" else set()
            if not required <= set(args) or set(args) - required - optional:
                raise ValueError("invalid_arguments")
            if self.capabilities is not None:
                self.capabilities.validate_selection(point=None, camera=args["camera"])
                if method == "two_view":
                    self.capabilities.validate_selection(point=None, camera=args["second_camera"])
            if method == "segment" and (not args["query"].strip() or len(args["query"]) > 256):
                raise ValueError("invalid_arguments")
            before = self.episode.observe()
            before_digest = observation_digest(before)
            geometry = _ReadOnlyGeometry(self.episode, self._guard)
            service = LocateService(
                geometry, self.references, self.policy.frame, self.policy.depth_uncertainty_m
            )
            ttl = (
                self.policy.max_age_s
                if self.policy.max_age_s is not None
                else self.references.deadline - self.clock()
            )
            if method == "point":
                result = service.point(
                    camera=args["camera"], pixel=tuple(map(int, args["pixel"])), ttl_s=ttl
                )
            elif method == "box":
                result = service.box(
                    camera=args["camera"], box=tuple(map(int, args["box"])), ttl_s=ttl
                )
            elif method == "two_view":
                result = service.two_view(
                    first_camera=args["camera"],
                    first_pixel=tuple(map(int, args["pixel"])),
                    second_camera=args["second_camera"],
                    second_pixel=tuple(map(int, args["second_pixel"])),
                    ttl_s=ttl,
                )
            else:
                if args["camera"] not in {v.name for v in before.rgb_views}:
                    raise ValueError("unknown_public_camera")
                inspected = self.provider.inspect(
                    PerceptionRequest(
                        operation="segment",
                        observation=before,
                        query=args["query"],
                        camera=args["camera"],
                        timeout_s=max(1e-9, self._tool_deadline - self.clock()),
                    )
                )
                self._guard()
                if observation_digest(self.episode.observe()) != before_digest:
                    raise ValueError("observation_changed")
                if not isinstance(inspected, PerceptionResult) or len(inspected.items) > 10:
                    raise ValueError("invalid_perception_result")
                service._validate_segment_result(before, inspected, args["camera"])
                matches = []
                for i, item in enumerate(inspected.items):
                    score = item.get("score")
                    box = item.get("box")
                    if (
                        isinstance(score, bool)
                        or not isinstance(score, (int, float))
                        or not math.isfinite(score)
                        or not 0 <= score <= 1
                    ):
                        score = None
                    if (
                        not isinstance(box, (list, tuple))
                        or len(box) != 4
                        or any(
                            isinstance(v, bool)
                            or not isinstance(v, (int, float))
                            or not math.isfinite(v)
                            for v in box
                        )
                    ):
                        box = None
                    matches.append(
                        {"index": i, "score": score, "box": None if box is None else list(box)}
                    )
                if not matches:
                    return self._reply(
                        request, {"status": "not_found", "reference": None, "matches": []}
                    )
                if len(matches) > 1 and "instance_index" not in args:
                    return self._reply(
                        request, {"status": "ambiguous", "reference": None, "matches": matches}
                    )
                index = int(args.get("instance_index", 0))
                if index >= len(matches):
                    raise ValueError("instance_index_out_of_range")
                selected = replace(inspected, items=(inspected.items[index],))
                service.provider = _SelectedMaskResult(selected)
                result = service.segment(camera=args["camera"], query=args["query"], ttl_s=ttl)[0]
                result.pop("segmentation", None)
                result = {
                    **result,
                    "matches": matches,
                    "selected_index": index,
                    "query": args["query"],
                }
            self._guard()
            if observation_digest(self.episode.observe()) != before_digest:
                raise ValueError("observation_changed")
            # The registry enforces expiry. Its absolute clock can reveal the episode deadline.
            result["reference"].pop("expires_at_monotonic")
            return self._reply(request, {"status": "measured", **result})
        except Exception as exc:
            # No raw worker/provider exception strings enter planner feedback.
            code = (
                str(exc)
                if isinstance(exc, ValueError)
                and str(exc)
                in {
                    "cancelled",
                    "episode_deadline",
                    "episode_terminal",
                    "tool_timeout",
                    "invalid_arguments",
                    "observation_changed",
                    "unknown_public_camera",
                    "instance_index_out_of_range",
                    "reference_owner_closed",
                }
                else "measurement_unavailable"
            )
            return LocateResponse(
                request,
                {"status": "rejected", "code": code, "reference": None, **self._progress()},
                failed=True,
                private_error=traceback.format_exc(),
            )
        finally:
            self._tool_deadline = None
            self._before_steps = None

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.references.clear()
        if self.owns_provider:
            close = getattr(self.provider, "close", None)
            if callable(close):
                close()
