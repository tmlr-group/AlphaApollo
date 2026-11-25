"""Explicit gripper command units; raw intent is separate from measured aperture.

The adapter declares each end effector's native channel and endpoint semantics.
No boolean intent or width calibration is inferred from observed finger motion.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from alphacore.environments.robotics.schemas import RobotAction, RobotActionLayout

NUMERIC_GRIPPER_COMMAND_ACTION = "gripper.command.named.v1"
NUMERIC_GRIPPER_EEF_ACTION = "eef_pose.named_gripper_commands.v1"
NUMERIC_GRIPPER_EEF_KIND = "eef_pose_gripper_command"
NUMERIC_GRIPPER_PROTOCOL = "named_gripper_command.v1"


class GripperCommandUnavailable(ValueError):
    """A public, bounded precondition failure; never a native error projection."""

    def __init__(self, code: str, end_effector: str | None = None):
        self.code = code
        self.end_effector = end_effector
        super().__init__(code if end_effector is None else f"{code}: {end_effector}")


def _number(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("gripper command requires a finite number")
    return float(value)


@dataclass(frozen=True, slots=True)
class GripperCommandSpec:
    """One adapter's explicit native encoding, not measured gripper state.

    ``fractional`` declares an affine opening-fraction command between the two
    native endpoints. ``width_m_bounds`` additionally declares an affine target
    aperture calibration; a geometry maximum alone does not establish it.
    """

    end_effector: str
    component_name: str
    raw_closed: float
    raw_open: float
    fractional: bool
    width_m_bounds: tuple[float, float] | None = None

    def __post_init__(self):
        if any(not isinstance(v, str) or not v for v in (self.end_effector, self.component_name)):
            raise ValueError("gripper spec requires named end effector and channel")
        closed, opened = _number(self.raw_closed), _number(self.raw_open)
        if closed == opened or type(self.fractional) is not bool:
            raise ValueError("gripper endpoints must differ and fractional must be boolean")
        object.__setattr__(self, "raw_closed", closed)
        object.__setattr__(self, "raw_open", opened)
        if self.width_m_bounds is not None:
            if not isinstance(self.width_m_bounds, (tuple, list)) or len(self.width_m_bounds) != 2:
                raise ValueError("width calibration requires two meter endpoints")
            low, high = (_number(v) for v in self.width_m_bounds)
            if not self.fractional or not 0 <= low < high:
                raise ValueError("width calibration requires increasing nonnegative meters")
            object.__setattr__(self, "width_m_bounds", (low, high))


def gripper_channels(
    layout: RobotActionLayout, specs: Sequence[GripperCommandSpec]
) -> dict[str, tuple[GripperCommandSpec, int, tuple[float, float]]]:
    """Resolve declared channel names by cumulative widths, without dimension assumptions."""
    if not isinstance(layout, RobotActionLayout):
        raise GripperCommandUnavailable("gripper_command_unsupported")
    if isinstance(specs, (str, bytes)) or not isinstance(specs, Sequence):
        raise GripperCommandUnavailable("gripper_command_unsupported")
    specs = tuple(specs)
    if not specs or any(not isinstance(x, GripperCommandSpec) for x in specs):
        raise GripperCommandUnavailable("gripper_command_unsupported")
    names = [s.end_effector for s in specs]
    if len(set(names)) != len(names) or set(names) != set(layout.end_effector_ids):
        raise ValueError("gripper specs must cover each declared end effector exactly once")
    if len({s.component_name for s in specs}) != len(specs):
        raise ValueError("gripper specs cannot share a native channel")
    offsets = {}
    offset = 0
    for component in layout.components:
        offsets[component.name] = (component, offset)
        offset += component.width
    result = {}
    for spec in specs:
        item = offsets.get(spec.component_name)
        if item is None or item[0].width != 1 or item[0].value_range is None:
            raise GripperCommandUnavailable(
                "gripper_channel_mapping_unsupported", spec.end_effector
            )
        component, offset = item
        if component.representation == "binary_close_positive" and (
            not spec.raw_closed > 0 > spec.raw_open or spec.fractional
        ):
            raise ValueError("gripper spec conflicts with binary_close_positive layout")
        if component.representation == "binary_close_01" and (
            spec.raw_closed != 1 or spec.raw_open != 0 or spec.fractional
        ):
            raise ValueError("gripper spec conflicts with binary_close_01 layout")
        if component.representation == "continuous_opening" and spec.raw_open <= spec.raw_closed:
            raise ValueError("gripper spec conflicts with continuous_opening layout")
        low, high = component.value_range
        if not all(low <= v <= high for v in (spec.raw_closed, spec.raw_open)):
            raise ValueError("declared gripper endpoints exceed the native channel bounds")
        result[spec.end_effector] = (spec, offset, (low, high))
    return result


def native_gripper_commands(
    action: RobotAction | None, layout: RobotActionLayout, specs: Sequence[GripperCommandSpec]
) -> dict[str, float]:
    """Decode only the last acknowledged action; unknown actions invalidate history."""
    channels = gripper_channels(layout, specs)
    if action is None:
        return {}
    values = None
    if action.kind == layout.action_kind:
        raw = action.arguments.get("values")
        if (
            isinstance(raw, (str, bytes))
            or not isinstance(raw, Sequence)
            or len(raw) != layout.dimensions
        ):
            return {}
        values = {name: raw[offset] for name, (_, offset, _) in channels.items()}
    elif action.kind == NUMERIC_GRIPPER_EEF_KIND:
        targets = action.arguments.get("targets")
        if isinstance(targets, Mapping) and set(targets) == set(channels):
            values = {
                name: target.get("gripper_command") if isinstance(target, Mapping) else None
                for name, target in targets.items()
            }
    elif action.kind == "eef_pose":
        targets = action.arguments.get("targets")
        if isinstance(targets, Mapping) and set(targets) == set(channels):
            values = {}
            for name, (spec, _, _) in channels.items():
                target = targets[name]
                closed = target.get("gripper_closed") if isinstance(target, Mapping) else None
                if type(closed) is not bool:
                    return {}
                values[name] = spec.raw_closed if closed else spec.raw_open
        elif len(channels) == 1 and type(action.arguments.get("gripper_closed")) is bool:
            name, (spec, _, _) = next(iter(channels.items()))
            values = {
                name: spec.raw_closed if action.arguments["gripper_closed"] else spec.raw_open
            }
    if values is None:
        return {}
    try:
        numeric = {name: _number(value) for name, value in values.items()}
    except ValueError:
        return {}
    if any(
        not channels[name][2][0] <= value <= channels[name][2][1] for name, value in numeric.items()
    ):
        return {}
    return numeric


@dataclass(frozen=True, slots=True)
class ResolvedGripperCommands:
    raw_commands: Mapping[str, float]
    requested_modes: Mapping[str, str]
    requested_values: Mapping[str, Any]

    def __post_init__(self):
        for name in ("raw_commands", "requested_modes", "requested_values"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))


@dataclass
class GripperCommandResolver:
    episode: Any

    def resolve(self, commands: Mapping[str, Mapping[str, Any]]) -> ResolvedGripperCommands:
        from alphacore.environments.robotics.protocol import read_robot_action_capabilities

        if not isinstance(commands, Mapping):
            raise ValueError("gripper_commands must be a named command mapping")
        capabilities = read_robot_action_capabilities(self.episode)
        if capabilities is None or not (
            {NUMERIC_GRIPPER_COMMAND_ACTION, NUMERIC_GRIPPER_EEF_ACTION}
            & capabilities.semantic_actions
        ):
            raise GripperCommandUnavailable("gripper_command_unsupported")
        read_specs = getattr(self.episode, "gripper_command_specs", None)
        specs = read_specs() if callable(read_specs) else ()
        channels = gripper_channels(capabilities.native_layout, specs)
        if set(commands) - set(channels):
            raise ValueError("gripper command names an undeclared end effector")
        read = getattr(self.episode, "native_gripper_commands", None)
        known = read() if callable(read) else {}
        resolved, modes, requested = {}, {}, {}
        for name, (spec, _, bounds) in channels.items():
            command = commands.get(name, {"mode": "hold_command"})
            if not isinstance(command, Mapping) or command.get("mode") not in {
                "hold_command",
                "opening_fraction",
                "width_m",
                "binary_closed",
            }:
                raise ValueError("unknown gripper command mode")
            mode = command["mode"]
            if set(command) != ({"mode"} if mode == "hold_command" else {"mode", "value"}):
                raise ValueError("gripper command fields do not match its mode")
            value = command.get("value")
            if mode == "hold_command":
                if name not in known:
                    raise GripperCommandUnavailable("gripper_command_unknown", name)
                raw = _number(known[name])
            elif mode == "binary_closed":
                if type(value) is not bool:
                    raise ValueError("binary_closed requires a boolean value")
                raw = spec.raw_closed if value else spec.raw_open
            else:
                value = _number(value)
                if mode == "opening_fraction":
                    if not 0 <= value <= 1:
                        raise ValueError("opening_fraction must be in [0,1]")
                    if not spec.fractional and value not in (0, 1):
                        raise GripperCommandUnavailable("gripper_fraction_unsupported", name)
                    fraction = value
                else:
                    if spec.width_m_bounds is None:
                        raise GripperCommandUnavailable("gripper_width_mapping_unsupported", name)
                    low, high = spec.width_m_bounds
                    if not low <= value <= high:
                        raise ValueError("width_m exceeds the declared aperture calibration")
                    fraction = (value - low) / (high - low)
                raw = spec.raw_closed + fraction * (spec.raw_open - spec.raw_closed)
            if not bounds[0] <= raw <= bounds[1]:
                raise ValueError("resolved gripper command exceeds native channel limits")
            resolved[name], modes[name], requested[name] = raw, mode, value
        return ResolvedGripperCommands(resolved, modes, requested)


def gripper_command_receipt(episode: Any, resolved: ResolvedGripperCommands) -> dict[str, Any]:
    """Keep requested command, last acknowledged command and measured meters distinct.

    A match does not assert that this request dispatched a new action or that an
    object is held. The caller's action/step receipt owns dispatch accounting.
    """
    read = getattr(episode, "jaw_openings_m", None)
    measured = read() if callable(read) else {}
    measured = measured if isinstance(measured, Mapping) else {}
    read_command = getattr(episode, "native_gripper_commands", None)
    known = read_command() if callable(read_command) else {}
    known = known if isinstance(known, Mapping) else {}
    commands = {}
    for name, requested in resolved.raw_commands.items():
        raw = known.get(name)
        raw = float(raw) if type(raw) in (int, float) and math.isfinite(raw) else None
        commands[name] = {
            "raw_command": raw,
            "requested_raw_command": requested,
            "requested_mode": resolved.requested_modes[name],
            "requested_value": resolved.requested_values[name],
            "matches_last_acknowledged_command": None if raw is None else raw == requested,
        }
    return {
        "commanded_grippers": commands,
        "measured_jaw_openings_m": {
            name: float(measured[name])
            if name in measured
            and type(measured[name]) in (int, float)
            and math.isfinite(measured[name])
            and measured[name] >= 0
            else None
            for name in resolved.raw_commands
        },
    }
