"""Explicit, public-fact-only L0–L5 robotics prompt composition.

No benchmark names, task implementation, evaluator outcomes or robot constants
are facts here. Schemas, declared action layouts and public observations remain
owned by their production producers. Missing facts are represented as UNKNOWN.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from alphaapollo.domains.robotics.robodojo_requirements import DETAIL_DESCRIPTION_SHA256
from alphaapollo.domains.robotics.runtime import (
    PublicRobotObservation,
    read_robot_action_capabilities,
)
from alphaapollo.domains.robotics.tools._shared import thaw_json
from alphaapollo.tool_execution.tools.base import ToolSpec

VERSION = "robotics-prompt-layers-v1"
UNKNOWN = "UNKNOWN"
L0 = """You operate a robot within one simulated episode. Read the public task,
robot card, current observation, tool schemas and remaining budget. Select one
tool at a time and inspect its receipt before choosing the next action. All
granted tools are peers. Select them by the current need and measured progress.
Execution completion does not establish a grasp or task success. Distinguish
requested motion from measured motion; missing evidence is unknown. Repeated
unverified progress is a reason to reconsider the current target, approach or
tool, while warnings remain advisory. All actions, including verification lifts
and holds, share the episode's steps and original time budget. Tool calls and
read-only queries also consume their declared call/time budgets. Only the
Environment reports episode termination; remain within its lifecycle and limits.
Do not invent coordinate frames, units, gripper meanings or hidden task conditions.
Use only declared public observations and the tools actually granted in this run."""

_SKILLS = {
    "grasping.md": (
        "Plan, execute and verify a grasp using public evidence.",
        (
            "Use current public observations and the declared control point. "
            "Inspect the current tool schema before requesting motion. Distinguish "
            "a commanded close from measured opening, and both from held evidence. "
            "Any verification lift and hold consumes the same motion/time budget. "
            "Missing retention evidence remains uncertain."
        ),
    ),
    "placing.md": (
        "Place an object and verify the public result.",
        (
            "Use a current public target and the reported coordinate frame. "
            "Separate reaching the target, commanding release and verifying the "
            "resulting scene. A completed command alone does not establish a public"
            " task requirement. Do not infer hidden success predicates."
        ),
    ),
    "recovery.md": (
        "Reassess stalled or refused actions without inventing a safe route.",
        (
            "Read the execution receipt and current observation. Distinguish "
            "refusal, partial acknowledged motion and uncertain execution. Do not "
            "replay an action with unknown completion. Home routes and collision "
            "clearance are unavailable unless explicitly declared. Repeated-call "
            "warnings do not revoke an authorized tool."
        ),
    ),
    "using-vla.md": (
        "Use the granted learned-policy tool within its actual schema.",
        (
            "The published instruction constraint, per-call step limit and "
            "replanning facts belong to this run. Use the instruction accepted by "
            "that schema. Read the returned step count and fresh observation before"
            " the next call. A policy chunk is not a new episode or a separate "
            "budget."
        ),
    ),
    "locating.md": (
        "Ground current public image evidence within declared observation permissions.",
        (
            "Use only current public images and calibrated metric evidence when "
            "available. A text label or mask is a model hypothesis, not simulator "
            "truth. Check the returned frame, timestamp and source binding. Missing"
            " depth or ambiguous association remains unknown. Old references are "
            "not fresh scene authority."
        ),
    ),
}

_OFFICIAL_SHA256 = frozenset(DETAIL_DESCRIPTION_SHA256.values())


def normalize(options):
    if options is None:
        return None
    if not isinstance(options, Mapping) or set(options) - {
        "version",
        "levels",
        "public_requirements",
    }:
        raise ValueError("prompt_layers requires version, levels and optional public_requirements")
    if options.get("version") != VERSION:
        raise ValueError("unsupported prompt layer version")
    levels = options.get("levels")
    if (
        not isinstance(levels, (list, tuple))
        or not levels
        or len(set(levels)) != len(levels)
        or set(levels) - {f"L{i}" for i in range(6)}
    ):
        raise ValueError("prompt layers must be distinct L0..L5 values")
    result = {"version": VERSION, "levels": sorted(levels)}
    if "public_requirements" in options:
        rows = options["public_requirements"]
        if "L2" not in levels or not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= 256:
            raise ValueError(
                "public requirements require L2 and bounded task/instruction-scoped declarations"
            )
        result["public_requirements"] = []
        seen = set()
        for value in rows:
            if not isinstance(value, Mapping) or set(value) != {
                "task_uid",
                "instruction_sha256",
                "text",
                "source_sha256",
            }:
                raise ValueError(
                    "public requirement fields require actual task/instruction "
                    "and public source binding"
                )
            if not isinstance(value["task_uid"], str) or not 1 <= len(value["task_uid"]) <= 512:
                raise ValueError("public requirement task_uid must be bounded")
            if not isinstance(value["text"], str) or not 1 <= len(value["text"]) <= 2048:
                raise ValueError("public requirement text must be bounded")
            for key in ("source_sha256", "instruction_sha256"):
                sha = value[key]
                if (
                    not isinstance(sha, str)
                    or len(sha) != 64
                    or any(c not in "0123456789abcdef" for c in sha)
                ):
                    raise ValueError(
                        "public requirements need task instruction and declared source SHA256"
                    )
            if hashlib.sha256(value["text"].encode("utf-8")).hexdigest() != value["source_sha256"]:
                raise ValueError("public requirement text does not match its source_sha256")
            if value["source_sha256"] not in _OFFICIAL_SHA256:
                raise ValueError(
                    "public requirement source_sha256 is not an official RoboDojo Detail "
                    "Description; render it with robodojo_requirements.render_requirement"
                )
            selection = (value["task_uid"], value["instruction_sha256"])
            if selection in seen:
                raise ValueError("duplicate public task requirement selection")
            seen.add(selection)
            result["public_requirements"].append(dict(value))

    return result


def enabled(options, level):
    return options is not None and level in options["levels"]


def identity(options):
    return {
        "options": options,
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "template_sha256": hashlib.sha256(
            json.dumps({"version": VERSION, "L0": L0, "skills": _SKILLS}, sort_keys=True).encode()
        ).hexdigest(),
    }


def skills(granted):
    granted = set(granted)
    motion = granted & {"act", "control_arm", "move_to", "retreat", "rotate_wrist", "execute_grasp"}
    names = []
    if "execute_grasp" in granted or (motion and "set_gripper" in granted):
        names += ["grasping.md", "placing.md"]
    if motion:
        names += ["recovery.md"]
    if "vla_act" in granted:
        names += ["using-vla.md"]
    if granted & {"segment", "detect_objects", "back_project", "inspect_image"}:
        names += ["locating.md"]
    return {name: {"summary": _SKILLS[name][0], "document": _SKILLS[name][1]} for name in names}


def check_skill_grant(options, granted):
    """Fail closed unless L4 and the read_robotics_skill grant agree.

    An L4 grant whose other tools select no skill would publish an empty enum.
    """

    granted = tuple(granted)
    if enabled(options, "L4") != ("read_robotics_skill" in granted):
        raise ValueError("L4 requires exactly the explicit read_robotics_skill grant")
    if enabled(options, "L4") and not skills(granted):
        raise ValueError("L4 requires granted tools that select at least one robotics skill")


def skill_spec(granted):
    names = list(skills(granted))
    if not names:
        raise ValueError("L4 requires granted tools that select at least one robotics skill")
    return ToolSpec(
        tool_id="read_robotics_skill",
        source="Versioned server-owned public robotics skills",
        description=(
            "Read one named generic skill document. No filesystem access and no "
            "simulator steps; one ordinary tool call."
        ),
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string", "enum": names}},
            "required": ["name"],
            "additionalProperties": False,
        },
    )


def system_prompt(original, options, granted):
    if not enabled(options, "L0"):
        return original
    catalog = skills(granted) if enabled(options, "L4") else {}
    return L0 + (
        "\nSkills (read with read_robotics_skill when useful):\n"
        + "\n".join(f"{name}: {doc['summary']}" for name, doc in catalog.items())
        if catalog
        else ""
    )


def task_requirements(options, task_uid, instruction):
    digest = hashlib.sha256(instruction.encode()).hexdigest()
    return next(
        (
            row["text"]
            for row in options.get("public_requirements", ())
            if row["task_uid"] == task_uid and row["instruction_sha256"] == digest
        ),
        UNKNOWN,
    )


def _public_state(state):
    return {
        key: getattr(state, key, None) if getattr(state, key, None) is not None else UNKNOWN
        for key in (
            "joint_positions_rad",
            "end_effector_position_m",
            "end_effector_quaternion_xyzw",
            "end_effector_frame",
            "gripper_opening",
        )
    } | {
        key: getattr(state, key)
        for key in (
            "base_position_m",
            "base_quaternion_xyzw",
            "torso_joint_positions_m",
            "torso_joint_limits_m",
            "gripper_joint_positions_m",
            "gripper_joint_limits_m",
        )
        if getattr(state, key, None) is not None
    }


def robot_card(episode, observation):
    if not isinstance(observation, PublicRobotObservation):
        raise TypeError("robot card requires the public reset observation")
    card = {
        "frames_and_axes_in_images": UNKNOWN,
        "robot_base_poses_m": UNKNOWN,
        "workspace_m": UNKNOWN,
        "table_height_m": UNKNOWN,
        "control_frequency_hz": UNKNOWN,
        "metric_gripper_range_m": UNKNOWN,
        "control_points": UNKNOWN,
        "qualified_geometry": UNKNOWN,
        "initial_measured_state": {
            name: _public_state(state) for name, state in observation.arms.items()
        },
        "gripper_opening_unit": "normalized public observation; not metres or a native command",
        "camera_names": [view.name for view in observation.rgb_views],
        "camera_calibration": UNKNOWN,
        "action_capabilities": UNKNOWN,
        "native_gripper_command_declarations": UNKNOWN,
    }
    if observation.proprioception is not None:
        card["initial_measured_state"] = {
            "single_end_effector": _public_state(observation.proprioception)
        }
    try:
        caps = read_robot_action_capabilities(episode)
    except Exception:
        caps = None
    if caps is not None:
        card["action_capabilities"] = caps.to_dict()
    # Reuse the same qualified public boundaries as PR742; no arbitrary callback
    # dataclass or generic camera metadata may be promoted into model context.
    if caps is not None and callable(getattr(episode, "grasp_geometry", None)):
        try:
            from alphaapollo.domains.robotics.runtime.grasp_geometry import read_grasp_geometry

            geometry = read_grasp_geometry(episode, observation=observation)
        except (ImportError, ValueError, TypeError, RuntimeError, AttributeError):
            geometry = None
        if geometry is not None:
            card["qualified_geometry"] = {
                key: thaw_json(getattr(geometry, key))
                for key in (
                    "profile_id",
                    "arm_names",
                    "camera",
                    "tool_point_local_m",
                    "approach_axis_local",
                    "jaw_axis_local",
                    "up_world",
                    "preferred_forward_world",
                    "span_limits_m",
                )
            }
            card["control_points"] = {
                "eef_link": [0, 0, 0],
                "grasp_control_point": list(geometry.tool_point_local_m),
            }
    if callable(getattr(episode, "motion_declaration", None)):
        try:
            from alphaapollo.domains.robotics.runtime.motion_declaration import (
                read_motion_declaration,
            )

            declaration = read_motion_declaration(episode)
        except (ImportError, ValueError, TypeError, RuntimeError, AttributeError):
            declaration = None
        if declaration is not None:
            card["control_points"] = {
                name: {"frame": point.frame, "tool_point_local_m": list(point.tool_point_local_m)}
                for name, point in declaration.control_points.items()
            }
    read = getattr(episode, "gripper_command_specs", None)
    if caps is not None and callable(read):
        try:
            from alphaapollo.domains.robotics.runtime.gripper_commands import GripperCommandSpec

            specs = tuple(read())
            if all(isinstance(spec, GripperCommandSpec) for spec in specs):
                card["native_gripper_command_declarations"] = [
                    asdict(spec) for spec in specs
                ] or UNKNOWN
        except (ImportError, ValueError, TypeError, RuntimeError, AttributeError):
            pass
    card["camera_calibration"] = _cameras(episode, observation) or UNKNOWN
    return card


def tool_spec(spec):
    limits = {}

    def collect(schema, path=""):
        if not isinstance(schema, Mapping):
            return
        facts = {
            key: thaw_json(schema[key])
            for key in (
                "minimum",
                "maximum",
                "exclusiveMinimum",
                "exclusiveMaximum",
                "default",
                "minItems",
                "maxItems",
                "enum",
            )
            if key in schema
        }
        if facts:
            limits[path or "$root"] = facts
        for key, item in schema.get("properties", {}).items():
            collect(item, path + "." + key)
        if "items" in schema:
            collect(schema["items"], path + "[]")
        for key in ("oneOf", "anyOf", "allOf"):
            for i, item in enumerate(schema.get(key, ())):
                collect(item, f"{path}.{key}[{i}]")

    collect(spec.parameters)
    purpose = {
        "vla_act": (
            "Run the learned policy on its accepted language instruction from the "
            "current observation."
        ),
        "control_arm": "Request the declared end-effector pose and gripper command.",
        "act": "Move a declared control point through bounded pose waypoints.",
        "control_body": "Request the declared mobile-base and body command.",
        "move_to": "Move a selected end effector toward an absolute position.",
        "set_gripper": "Command the selected gripper while holding the declared other state.",
        "retreat": "Request a measured-frame retreat of the selected end effector.",
        "rotate_wrist": "Request a relative measured-frame wrist rotation.",
        "navigate_to": "Request movement toward a public navigation target.",
        "inspect_image": "Read an existing public image or crop without moving.",
        "review_history": (
            "Revisit public observations and their preceding actions from this episode."
        ),
        "view_env_state": "Read public robot state and step counters without moving.",
        "view_camera_meta": "Read declared public camera calibration without moving.",
        "back_project": "Convert a current public pixel using available calibrated depth.",
        "segment": "Request public image segmentation matching the selected query.",
        "detect_objects": "Request visible image detections matching the selected query.",
        "read_robotics_skill": (
            "Read a named server-owned generic document without filesystem access or motion."
        ),
        "finish": "Submit an advisory stop request to the Environment.",
    }.get(spec.tool_id, "Run this granted operation.")
    description = (
        f"{spec.tool_id}: {purpose}\n"
        "Numeric bounds and choices below are generated from this run's exact schema; "
        "remaining budgets may shorten a call.\n"
        + json.dumps(limits, sort_keys=True, separators=(",", ":"))
        + "\nReturns an execution receipt; task completion is decided by the Environment."
    )
    return replace(spec, description=description)


class PublicReceiptHints:
    def __init__(self):
        self.previous = None
        self.repeated = 0

    def reset(self):
        """Clear history only when a fresh episode is reset."""
        self.previous = None
        self.repeated = 0

    def update(self, payload, request):
        tool = payload.get("tool", {})
        result = tool.get("result", {})
        stop = result.get("stop_reason") if isinstance(result, Mapping) else None
        signature = (
            (request.tool_id, json.dumps(thaw_json(request.arguments), sort_keys=True))
            if request is not None
            else None
        )
        unverified = (
            isinstance(result, Mapping)
            and result.get("reached") is False
            and result.get("criterion_satisfied") is not True
            and stop in {"stalled", "step_limit", "target_not_reached"}
        )
        # A refresh projects the existing receipt for another Workflow stage.
        # It is not another request and must neither count nor erase history.
        if request is not None:
            self.repeated = (
                self.repeated + 1 if signature == self.previous and unverified else int(unverified)
            )
            self.previous = signature
        return {
            "version": VERSION,
            "execution_stop_reason": stop
            if stop
            in {
                "stalled",
                "step_limit",
                "target_not_reached",
                "target_reached",
                "command_completed",
                "cancelled",
                "timeout",
                "unsupported_action_capabilities",
            }
            else UNKNOWN,
            "task_outcome": UNKNOWN,
            "possible_cause": (
                "Target was not verified reached; inspect current public geometry and limits."
            )
            if unverified
            else UNKNOWN,
            "remaining_steps": payload.get("remaining_steps", UNKNOWN),
            "remaining_calls": payload.get("remaining_calls", UNKNOWN),
            "repeat_warning": (
                "Repeated same request without verified target completion; reconsider "
                "current evidence. Advisory only."
            )
            if self.repeated >= 2
            else None,
        }


# Public camera projection helpers shared semantically with PR742 (fa5a863).
def _unknown() -> dict[str, str]:
    return {"status": "unknown"}


def _known(value: Any) -> dict[str, Any]:
    return {"status": "known", "value": value}


def _number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _matrix(value: object, size: int) -> dict[str, Any]:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        return _unknown()
    if any(
        not isinstance(row, (list, tuple))
        or len(row) != size
        or any(not _number(item) for item in row)
        for row in value
    ):
        return _unknown()
    return _known([list(row) for row in value])


def _cameras(episode: object, observation: PublicRobotObservation) -> list[dict[str, Any]]:
    # Resolve only observed public view names. No artifact handle or backend key
    # belongs in this context, even when the metadata reader returns extra rows.
    metadata: Mapping[str, Any] = {}
    reader = getattr(episode, "camera_metadata", None)
    if observation.rgb_views and callable(reader):
        try:
            value = reader()
            if isinstance(value, Mapping):
                metadata = value
        except Exception:  # noqa: BLE001 - optional facts must not publish native exceptions
            pass
    result = []
    for view in observation.rgb_views:
        raw = metadata.get(view.name)
        raw = raw if isinstance(raw, Mapping) else {}
        result.append(
            {
                "name": view.name,
                "role": view.role.value,
                "width": _known(raw["width"])
                if type(raw.get("width")) is int and raw["width"] > 0
                else _unknown(),
                "height": _known(raw["height"])
                if type(raw.get("height")) is int and raw["height"] > 0
                else _unknown(),
                "intrinsics": _matrix(raw.get("intrinsics"), 3),
                "extrinsics": _matrix(raw.get("extrinsics"), 4),
            }
        )
    return result
