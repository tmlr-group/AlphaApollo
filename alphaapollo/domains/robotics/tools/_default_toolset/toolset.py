"""Episode-bound DefaultToolset handler, VLA delegation, turn projection, and image selection."""

# ruff: noqa: E501 - model-facing error messages keep reviewed wording.
from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from alphaapollo.domains.robotics.runtime.evidence import record_handler
from alphaapollo.domains.robotics.tools._default_toolset.constants import (
    ARMS,
    BASE_BEHAVIOR,
    CAMERAS,
    CONTACT_MIN_OPENING_M,
    GRIPPER_MAX_OPENING_M,
    MODEL_IMAGE_FORMATS,
    PROVENANCE_PROVIDER,
    VLA_DEFAULT_ACTIONS,
    VLA_GRIP_CLOSING_FRACTION,
    VLA_HOLD_CHECK_ACTIONS,
    VLA_HOLD_LIFT_M,
    VLA_MAX_ACTIONS,
    VLA_STALL_SEGMENT_M,
    VLA_STALL_SEGMENTS,
    VLA_TOOL_ID,
    ToolBehavior,
)
from alphaapollo.domains.robotics.tools._default_toolset.geometry import (
    _blocks,
    _rounded,
    site_pose,
)
from alphaapollo.domains.robotics.tools._default_toolset.locate import execute_locate
from alphaapollo.domains.robotics.tools._default_toolset.motion import (
    _within_reach as _motion_within_reach,
)
from alphaapollo.domains.robotics.tools._default_toolset.motion import (
    execute_grasp,
    execute_move,
    execute_release,
    execute_wait,
)
from alphaapollo.domains.robotics.tools._default_toolset.specs import (
    ToolsetResponse,
    _EpisodeEnded,
    _ModelError,
)
from alphaapollo.tool_execution.tools.base import (
    ExecutionContext,
    ToolRequest,
    ToolResponse,
)


class DefaultToolset:
    """One episode's tool handler, turn projection and image selection."""

    def __init__(
        self,
        episode: Any,
        *,
        frame: str = "environment_origin",
        single_view: Callable[..., Mapping[str, Any]] | None = None,
        single_view_faults: bool = True,
        provider: str = PROVENANCE_PROVIDER,
        vla: Any | None = None,
        vla_task_instruction: str | None = None,
        behavior: ToolBehavior | None = None,
        image_format: str = "png",
    ) -> None:
        self.episode = episode
        self.frame = frame
        self.behavior = BASE_BEHAVIOR if behavior is None else behavior
        if image_format not in MODEL_IMAGE_FORMATS:
            raise ValueError(f"image_format must be one of {list(MODEL_IMAGE_FORMATS)}")
        # How camera and marked images are encoded for the model (not for the record).
        self.image_format = image_format
        # The toolset family recorded as the provenance of every action it sends.
        self.provider = provider
        # Single-view depth client (opt-in); None keeps locate two-view only.
        self._single_view = single_view
        self._single_view_faults = bool(single_view_faults)
        # vla_act: the common vla_act executor (a ToolExecutor bound to the deployed
        # policy) and the task's own policy instruction, never shown to the model.
        if (vla is None) != (vla_task_instruction is None):
            raise ValueError("vla and vla_task_instruction are given together")
        if vla_task_instruction is not None and (
            not isinstance(vla_task_instruction, str) or not vla_task_instruction.strip()
        ):
            raise ValueError("vla_task_instruction must be a non-empty string")
        self._vla = vla
        self._vla_task_instruction = vla_task_instruction
        self._home: dict[str, list[float]] = {}
        self._closed: dict[str, bool] = {}
        # Opening fraction (0 closed .. 1 open) an arm keeps after release(opening_m=...),
        # until that arm is grasped or fully released.
        self._partial: dict[str, float] = {}
        # Episode step at which each camera's image last reached the model.
        self._delivered: dict[str, int] = {}
        # (step, marks) of the last locate call and how often it was repeated unchanged.
        self._last_locate: tuple[Any, int] | None = None
        # Single-view calls of this episode. A service fault (no answer, or an answer
        # that is not the protocol) is not a measurement: it is counted here so that the
        # episode can be found and judged, never passed off as a two-view episode.
        self.single_view_audit: dict[str, Any] = {
            "calls": 0,
            "measured": 0,
            "not_measured": 0,
            "service_faults": 0,
            "faults": [],
        }
        self._closed_flag = False
        # Predicted residual (m) of each arm at the current move target.
        self._reach_residual: dict[str, float] = {}
        # Arms whose last action was a release and that have not moved since.
        self._released: set[str] = set()

    def _start(self) -> None:
        """Record home poses and gripper intent at the first post-reset use."""

        if self._home:
            return
        observation = self.episode.observe()
        self._home = {arm: self._arm_pose(observation, arm) for arm in ARMS}
        # Boolean gripper intent per arm, initialised from the measured opening.
        self._closed = {arm: float(observation.arms[arm].gripper_opening) < 0.5 for arm in ARMS}

    # -- ToolExecutor -------------------------------------------------------
    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        if self._closed_flag:
            raise RuntimeError("default toolset is closed")
        if request.tool_id == VLA_TOOL_ID and self._vla is not None:
            try:
                max_actions = self._vla_max_actions(request)
            except _ModelError as error:
                # Refused here, before the common executor: this toolset is the handler.
                return self._refuse_vla_arguments(request, context, error=error)
            # The common vla_act executor reads the step and time bounds from the context.
            # It is a handler itself, after its pre-handler action capability check, so the
            # call's accounting parents stay those of a direct vla_act call.
            self._start()
            return self._vla_act(request, context, max_actions)
        if request.tool_id not in self._HANDLERS:
            raise ValueError(f"the default toolset does not serve {request.tool_id!r}")
        return self._execute_tool(request, context)

    _HANDLERS = {
        "observe": "_observe",
        "locate": "_locate",
        "move": "_move",
        "grasp": "_grasp",
        "release": "_release",
        "wait": "_wait",
    }

    # The handler occurrence is the parent the accounting contract requires for every
    # public action a toolset tool dispatches, as for the primitive tool executors.
    @record_handler
    def _execute_tool(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        handler = getattr(self, self._HANDLERS[request.tool_id])
        self._start()
        timeout_s = getattr(context, "timeout_s", None)
        deadline = None if timeout_s is None else time.monotonic() + float(timeout_s)
        max_steps = getattr(context, "max_steps", None)
        try:
            return handler(request, deadline=deadline, remaining_steps=max_steps)
        except _ModelError as error:
            return ToolsetResponse(request, {"executed": False, "error": str(error)}, failed=True)
        except _EpisodeEnded:
            # Every sending loop reports this itself; a finished episode must never
            # become a tool crash, whichever handler asked for one more step.
            return ToolsetResponse(request, {"executed": False, "stop_reason": "episode_ended"})

    def close(self) -> None:
        if self._closed_flag:
            return
        self._closed_flag = True
        close = getattr(self._vla, "close", None)
        if callable(close):
            close()

    # -- state ---------------------------------------------------------------
    @staticmethod
    def _arm_pose(observation: Any, arm: str) -> list[float]:
        state = observation.arms[arm]
        if state.end_effector_frame != "environment_origin":
            raise RuntimeError(f"{arm} arm pose is not in the environment_origin frame")
        return site_pose(state.end_effector_position_m, state.end_effector_quaternion_xyzw)

    @staticmethod
    def _opening(observation: Any, arm: str) -> float:
        value = float(observation.arms[arm].gripper_opening)
        return min(GRIPPER_MAX_OPENING_M, max(0.0, value * GRIPPER_MAX_OPENING_M))

    def _arms_block(self, observation: Any, *, home: bool = False) -> dict[str, Any]:
        block = {}
        for arm in ARMS:
            entry = {
                "pose": _rounded(self._arm_pose(observation, arm)),
                "opening_m": round(self._opening(observation, arm), 4),
            }
            if home:
                entry["home_pose"] = _rounded(self._home[arm])
            block[arm] = entry
        return block

    def _steps_used(self) -> int:
        return int(self.episode.status().episode_steps_used)

    def _episode_over(self) -> bool:
        return bool(getattr(self.episode.status(), "done", False))

    @staticmethod
    def _action_cameras(arms: Sequence[str]) -> list[str]:
        return ["head", *(f"{arm}_wrist" for arm in ARMS if arm in arms)]

    def _action_receipt(
        self,
        observation: Any,
        *,
        executed: bool,
        stop_reason: str,
        steps_used: int,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        receipt: dict[str, Any] = {
            "executed": executed,
            "stop_reason": stop_reason,
            "arms": self._arms_block(observation),
            "steps_used": steps_used,
        }
        if extra:
            receipt.update(extra)
        return receipt

    # -- observe ---------------------------------------------------------------
    def _observe(
        self, request: ToolRequest, *, deadline: float | None, remaining_steps: int | None
    ) -> ToolsetResponse:
        cameras = request.arguments.get("cameras") or list(CAMERAS)
        if not isinstance(cameras, list) or any(c not in CAMERAS for c in cameras):
            raise _ModelError("bad_argument", f"cameras must be a list drawn from {list(CAMERAS)}")
        if len(set(cameras)) != len(cameras):
            raise _ModelError("bad_argument", "cameras contains duplicates")
        observation = self.episode.observe()
        receipt = {"arms": self._arms_block(observation, home=True)}
        return ToolsetResponse(request, receipt, cameras=cameras)

    # -- delegated locate & motion tools --------------------------------------
    def _locate(
        self, request: ToolRequest, *, deadline: float | None, remaining_steps: int | None
    ) -> ToolsetResponse:
        return execute_locate(self, request, deadline=deadline, remaining_steps=remaining_steps)

    def _move(
        self, request: ToolRequest, *, deadline: float | None, remaining_steps: int | None
    ) -> ToolsetResponse:
        return execute_move(self, request, deadline=deadline, remaining_steps=remaining_steps)

    def _grasp(
        self, request: ToolRequest, *, deadline: float | None, remaining_steps: int | None
    ) -> ToolsetResponse:
        return execute_grasp(self, request, deadline=deadline, remaining_steps=remaining_steps)

    def _release(
        self, request: ToolRequest, *, deadline: float | None, remaining_steps: int | None
    ) -> ToolsetResponse:
        return execute_release(self, request, deadline=deadline, remaining_steps=remaining_steps)

    def _wait(
        self, request: ToolRequest, *, deadline: float | None, remaining_steps: int | None
    ) -> ToolsetResponse:
        return execute_wait(self, request, deadline=deadline, remaining_steps=remaining_steps)

    def _within_reach(self, arm: str, pose: Any) -> bool:
        return _motion_within_reach(self, arm, pose)

    _load_artifact: Callable[[Any], bytes] | None = None

    def bind_artifact_loader(self, load_artifact: Callable[[Any], bytes]) -> None:
        self._load_artifact = load_artifact

    def _load_view(self, view: Any) -> bytes:
        from alphaapollo.domains.robotics.environment.projection import upright_png

        if self._load_artifact is None:
            raise RuntimeError("locate needs the episode artifact loader")
        data = self._load_artifact(view.artifact_ref)
        corrected = upright_png(data, view.orientation)
        return corrected if corrected is not None else data

    # -- vla_act -----------------------------------------------------------------
    _VLA_STOP_REASONS = {
        "action_limit": "max_actions",
        "step_limit": "no_steps_left",
        "episode_terminal": "episode_ended",
        "timeout": "timeout",
    }

    @staticmethod
    def _vla_max_actions(request: ToolRequest) -> int:
        args = request.arguments
        if args.get("instruction") is not None:
            raise _ModelError(
                "bad_argument",
                "vla_act takes no instruction in this toolset; the policy always gets the "
                "task's own instruction",
            )
        max_actions = args.get("max_actions", VLA_DEFAULT_ACTIONS)
        if type(max_actions) is not int or not 1 <= max_actions <= VLA_MAX_ACTIONS:
            raise _ModelError(
                "bad_argument",
                f"max_actions = {max_actions!r} must be an integer from 1 to {VLA_MAX_ACTIONS}",
            )
        return max_actions

    @record_handler
    def _refuse_vla_arguments(
        self, request: ToolRequest, context: ExecutionContext, *, error: _ModelError
    ) -> ToolsetResponse:
        return ToolsetResponse(request, {"executed": False, "error": str(error)}, failed=True)

    @record_handler
    def _finish_vla_without_dispatch(
        self,
        request: ToolRequest,
        context: ExecutionContext,
        *,
        observation: Any,
        reason: str,
    ) -> ToolsetResponse:
        receipt = self._action_receipt(
            observation, executed=False, stop_reason=reason, steps_used=0
        )
        return ToolsetResponse(request, receipt, cameras=list(CAMERAS))

    def _vla_act(
        self, request: ToolRequest, context: ExecutionContext, max_actions: int
    ) -> ToolsetResponse:
        assert self._vla_task_instruction is not None
        return self._vla_hold_act(request, context, self._vla_task_instruction, max_actions)

    def _vla_hold_act(
        self,
        request: ToolRequest,
        context: ExecutionContext,
        instruction: str,
        max_actions: int,
    ) -> ToolsetResponse:
        total_timeout = (
            context.effective_timeout_s()
            if hasattr(context, "effective_timeout_s")
            else getattr(context, "timeout_s", None)
        )
        step_budget = (
            context.effective_max_steps()
            if hasattr(context, "effective_max_steps")
            else getattr(context, "max_steps", None)
        )
        deadline = None if total_timeout is None else time.monotonic() + float(total_timeout)
        observation = self.episode.observe()
        if self._episode_over():
            return self._finish_vla_without_dispatch(
                request, context, observation=observation, reason="episode_ended"
            )
        used, reason, holding = 0, "max_actions", None
        dispatched = False
        lowest: dict[str, float] = {}
        self._note_holds(observation, lowest)
        hands = {arm: tuple(observation.arms[arm].end_effector_position_m) for arm in ARMS}
        still = 0
        while used < max_actions:
            rem_steps = None if step_budget is None else step_budget - used
            if rem_steps is not None and rem_steps <= 0:
                reason = "no_steps_left"
                break
            rem_timeout = None if deadline is None else deadline - time.monotonic()
            if rem_timeout is not None and rem_timeout <= 0:
                reason = "timeout"
                break
            segment = min(VLA_HOLD_CHECK_ACTIONS, max_actions - used)
            if rem_steps is not None:
                segment = min(segment, rem_steps)
            sub = ToolRequest(
                call_id=request.call_id,
                tool_id=VLA_TOOL_ID,
                arguments={"instruction": instruction, "max_actions": segment},
            )
            sub_context = context
            if isinstance(context, ExecutionContext):
                sub_context = replace(
                    context,
                    timeout_s=rem_timeout if deadline is not None else context.timeout_s,
                    max_steps=rem_steps if step_budget is not None else context.max_steps,
                )
            dispatched = True
            response = self._vla.execute(sub, sub_context)
            try:
                raw = json.loads(response.stdout or "{}")
            except ValueError:
                raw = {}
            raw = raw if isinstance(raw, Mapping) else {}
            if response.exit_code != 0:
                steps = raw.get("actions_executed", raw.get("simulator_steps_executed"))
                steps_valid = type(steps) is int and steps >= 0
                error = str(raw.get("error") or "the policy call failed").splitlines()[0][:200]
                if (
                    used > 0
                    and not raw.get("progress_uncertain")
                    and (steps is None or (steps_valid and steps == 0))
                    and deadline is not None
                    and (
                        "timeout budget exhausted" in error.lower()
                        or (time.monotonic() >= deadline and "timeout" in error.lower())
                    )
                ):
                    reason = "timeout"
                    break
                observation = self.episode.observe()
                receipt: dict[str, Any] = {
                    "error": f"policy_failed: {error}",
                    "arms": self._arms_block(observation),
                }
                if raw.get("progress_uncertain") or not steps_valid:
                    receipt["executed"] = "unknown"
                    receipt["note"] = "Some policy steps may have run. Observe before acting again."
                else:
                    receipt["executed"] = used + steps > 0
                    receipt["steps_used"] = used + steps
                if receipt["executed"] is not False:
                    self._resync_gripper_intent(observation)
                return ToolsetResponse(
                    request,
                    receipt,
                    failed=True,
                    cameras=list(CAMERAS),
                    private_error=response.stdout or response.stderr or "",
                )
            raw_steps = raw.get("actions_executed")
            steps = raw_steps if type(raw_steps) is int and raw_steps >= 0 else 0
            used += steps
            raw_reason = raw.get("stop_reason")
            sub_reason = (
                raw_reason if isinstance(raw_reason, str) and raw_reason else "action_limit"
            )
            observation = self.episode.observe()
            if sub_reason in {"episode_terminal", "episode_ended"} or self._episode_over():
                reason = "episode_ended"
                break
            holding = self._note_holds(observation, lowest)
            if holding is not None:
                reason = "holding"
                break
            if sub_reason != "action_limit" or steps < segment:
                reason = self._VLA_STOP_REASONS.get(sub_reason, sub_reason)
                break
            if steps == VLA_HOLD_CHECK_ACTIONS:
                now = {arm: tuple(observation.arms[arm].end_effector_position_m) for arm in ARMS}
                moved = max(math.dist(now[arm], hands[arm]) for arm in ARMS)
                hands = now
                still = still + 1 if moved < VLA_STALL_SEGMENT_M else 0
                if still >= VLA_STALL_SEGMENTS:
                    reason = "no_motion"
                    break
        if not dispatched:
            return self._finish_vla_without_dispatch(
                request, context, observation=observation, reason=reason
            )
        observation = self.episode.observe()
        self._resync_gripper_intent(observation)
        receipt = self._action_receipt(
            observation, executed=used > 0, stop_reason=reason, steps_used=used
        )
        if holding is not None:
            receipt["holding_arm"] = holding
        return ToolsetResponse(request, receipt, cameras=list(CAMERAS))

    def _native_gripper_state(self) -> tuple[dict[str, float], dict[str, Any]] | None:
        try:
            commands = dict(self.episode.native_gripper_commands())
            specs = {spec.end_effector: spec for spec in self.episode.gripper_command_specs()}
        except Exception:  # noqa: BLE001 - optional native gripper telemetry
            return None
        return commands, specs

    def _note_holds(self, observation: Any, lowest: dict[str, float]) -> str | None:
        state = self._native_gripper_state()
        if state is None:
            return None
        commands, specs = state
        held = None
        for arm in ARMS:
            fraction = self._command_fraction(specs.get(arm), commands.get(arm))
            closed = fraction is not None and fraction < VLA_GRIP_CLOSING_FRACTION
            if not closed or self._opening(observation, arm) <= CONTACT_MIN_OPENING_M:
                lowest.pop(arm, None)
                continue
            z = float(observation.arms[arm].end_effector_position_m[2])
            lowest[arm] = min(lowest.get(arm, z), z)
            if held is None and z - lowest[arm] >= VLA_HOLD_LIFT_M:
                held = arm
        return held

    @staticmethod
    def _command_fraction(spec: Any, value: float | None) -> float | None:
        if spec is None or value is None or not getattr(spec, "fractional", False):
            return None
        span = spec.raw_open - spec.raw_closed
        return None if span == 0 else (float(value) - spec.raw_closed) / span

    def _resync_gripper_intent(self, observation: Any | None = None) -> None:
        """Keep each gripper as the policy last commanded it, for later move calls.

        The last acknowledged native gripper command decides; without one, the
        measured opening does (the same rule as at the start of the episode). A
        partial opening set by release no longer applies after the policy ran,
        unless ``vla_keep_policy_grip`` preserves a partial close commanded by the
        policy.
        """

        state = self._native_gripper_state()
        commands, specs = state if state is not None else ({}, {})
        if observation is None:
            observation = self.episode.observe()
        for arm in ARMS:
            spec, value = specs.get(arm), commands.get(arm)
            if spec is not None and value is not None:
                self._closed[arm] = abs(value - spec.raw_closed) < abs(value - spec.raw_open)
            else:
                self._closed[arm] = float(observation.arms[arm].gripper_opening) < 0.5
            self._partial.pop(arm, None)
            if self.behavior.vla_keep_policy_grip:
                # Keep a partial close the policy commanded, so later moves hold it as is.
                fraction = self._command_fraction(spec, value)
                if fraction is not None and 0 < fraction < VLA_GRIP_CLOSING_FRACTION:
                    self._closed[arm] = True
                    self._partial[arm] = fraction

    # -- turn projection (called by RobotEnvironment) --------------------------
    def initial_text(self, observation: Any, payload: Mapping[str, Any]) -> dict[str, Any]:
        """The first state the model reads: the result of a full observe."""

        self._start()
        return {
            "arms": self._arms_block(observation, home=True),
            "steps_remaining": payload.get("remaining_steps"),
            "seconds_remaining": payload.get("remaining_time_s"),
        }

    def project(self, payload: Mapping[str, Any], outcome: Any) -> dict[str, Any]:
        """Reduce the environment payload to the state block the model reads."""

        text: dict[str, Any] = {}
        tool = payload.get("tool")
        if isinstance(outcome, ToolsetResponse):
            text.update(outcome.public_receipt)
        elif isinstance(tool, Mapping) and tool.get("advisory"):
            text["finish"] = "recorded"
        elif (
            isinstance(tool, Mapping)
            and not tool.get("isError")
            and isinstance(tool.get("result"), Mapping)
            and "text" in tool["result"]
        ):
            # An episode-workspace file tool (read, ls, grep, find, write) answered.
            text["result"] = tool["result"]["text"]
        elif outcome is not None:
            text["executed"] = False
            message = getattr(outcome, "message", None)
            code = getattr(outcome, "code", None)
            if code == "invalid_arguments" and message:
                text["error"] = f"bad_argument: {message}"
            elif isinstance(tool, Mapping) and tool.get("error"):
                text["error"] = str(tool["error"])
            else:
                text["error"] = "the call failed; nothing is known to have moved"
        text["steps_remaining"] = payload.get("remaining_steps")
        text["seconds_remaining"] = payload.get("remaining_time_s")
        if payload.get("environment_terminated"):
            text["episode_ended"] = True
        return text

    def image_blocks(
        self, observation: Any, outcome: Any, load_artifact: Callable[[Any], bytes]
    ) -> tuple:
        """Images for this turn: tool-drawn images, or the named current cameras."""

        self._start()
        step = self._steps_used()
        if isinstance(outcome, ToolsetResponse) and outcome.annotated:
            for label, _ in outcome.annotated:
                camera = label.split(" ", 1)[0].lower()
                if camera in CAMERAS:
                    self._delivered[camera] = step
            return tuple(
                block
                for label, data in outcome.annotated
                for block in _blocks(label, data, self.image_format)
            )
        if outcome is None:
            cameras = list(CAMERAS)
        elif isinstance(outcome, ToolsetResponse):
            cameras = list(outcome.cameras)
        else:
            cameras = []
        return self.camera_blocks(observation, cameras, load_artifact, step)

    def camera_blocks(
        self,
        observation: Any,
        cameras: Sequence[str],
        load_artifact: Callable[[Any], bytes],
        step: int | None = None,
    ) -> tuple:
        from alphaapollo.domains.robotics.environment.projection import upright_png

        if step is None:
            step = self._steps_used()
        views = {view.name: view for view in observation.rgb_views}
        blocks: list[Mapping[str, Any]] = []
        for camera in cameras:
            view = views.get(CAMERAS[camera])
            if view is None:
                continue
            data = load_artifact(view.artifact_ref)
            corrected = upright_png(data, view.orientation)
            blocks.extend(
                _blocks(
                    camera.upper(),
                    corrected if corrected is not None else data,
                    self.image_format,
                )
            )
            self._delivered[camera] = step
        return tuple(blocks)
