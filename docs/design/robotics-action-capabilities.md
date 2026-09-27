# Robotics action capabilities

This document describes the B-02 boundary between action consumers and robot
implementations. The contract compares action meaning, not only vector width.
It does not add a controller, convert native actions, or change any tool
description.

## Ownership and flow

`RobotActionCapabilities` is the policy-free public fact supplied by a reset
robot. `RobotActionRequirements` is the requirement supplied by a tool or VLA
adapter. `match_action_capabilities` is the only compatibility rule.

Action records and match results live in `execution/robotics/schemas.py`.
The optional capability interface, reader, and shared matcher live in
`execution/robotics/protocol.py`, which Direct and tools both consume.
Tool requirements live beside their implementations in `primitives.py` and
`control_arm.py`; adapter layouts remain beside their VLA adapters. The tool
executor owns requirement binding and the combination used by reviewed control.
The existing Robotics and Robotics tool package exports retain their names.

The optional `action_capabilities()` extension is deliberately absent from the
five required `RobotEpisode` methods. Existing third-party Episodes remain
structurally valid. When an implementation does not publish the extension, an
enabled action preflight returns `robot_action_capabilities_unavailable`.

The common tool builder attaches requirements to its immutable bindings.
`RoboticsToolExecutor(..., enforce_action_capabilities=True)` resolves the
reset-scoped episode facts before entering the selected action handler. Direct
evaluation exposes `DirectEvaluationMethod.validate_action_capabilities()` and
uses the same matcher. The C integration owns enabling these checks at its
composition points and recording their rejection stage.

## Compared facts

A native vector layout includes:

- action kind, controller type, and delta/absolute control mode;
- ordered components, total width, representation, unit, frame, and range;
- robot identities and end-effector identities, whose tuple lengths also state
  the required counts.

Semantic actions use versioned tokens. `control_arm` currently requires
`eef_pose.world_m.quaternion_xyzw.gripper_closed_bool.v1`, which states the
meaning of the `eef_pose` arguments without assuming a native action width.

The matcher compares every declared field. A seven-channel vector in a robot
base frame therefore cannot satisfy the primitive tools' seven-channel
world-frame requirement.

## Current requirement matrix

| Consumer | Native layout requirement | Semantic requirement | Result when unknown |
| --- | --- | --- | --- |
| `set_gripper`, `retreat`, `move_to`, `rotate_wrist` | One primary robot and EEF; continuous 7-D OSC pose delta; world-frame normalized XYZ and axis-angle delta; close-positive normalized gripper | None | Reject before handler |
| `vla_act` | The layout semantics declared by its provider/adapter | None | Reject when the adapter or robot declaration is absent |
| Reviewed `vla_act` | The VLA adapter layout | None | Same as `vla_act` |
| Ordinary `control_arm` | None | World-meter absolute pose, XYZW quaternion, boolean closed gripper | Reject before handler |
| Reviewed `control_arm` | The VLA adapter layout, because the handler previews the proposal | The same semantic pose action used for corrections | Reject if either part is unsupported |
| Direct | The concrete adapter layout | None | Reject in Direct preflight before inference/action |

The two current OpenPI adapters publish separate layouts:

- LIBERO: continuous 7-D single-arm OSC delta actions;
- RoboCasa365: the official 12-D wrapper order of position delta, axis-angle
  delta, close-01 gripper, base/torso motion, and control mode.

These declarations describe adapter output requirements. A combination becomes
executable only after A publishes matching reset-scoped robot facts and C runs
the preflight. This document does not claim that a declaration alone verifies a
live controller.

## Stable refusal codes

| Code | Meaning |
| --- | --- |
| `action_requirements_unavailable` | The action consumer did not declare what it emits. |
| `robot_action_capabilities_unavailable` | The Episode did not publish robot action facts. |
| `robot_action_capabilities_invalid` | Reading the optional Episode capability failed or returned an invalid value. |
| `robot_action_capability_mismatch` | One or more declared semantic fields differ or a semantic action is unsupported. |

Mismatch text names each field and its expected and actual value. The matcher
never pads, truncates, selects a similar controller, or guesses from a robot
brand. Existing handler checks remain responsible for per-request bounds,
stale observations, live controller state, and execution progress.

## Native facts and execution preflight

LIBERO reads the reset environment's single robot, gripper and live OSC
controller. RoboCasa validates the native named composite slices and the pinned
Gym decoder's 12-channel layout. Both reuse the existing OSC frame/scaling
validator; an unsupported live mode fails instead of publishing guessed facts.
`BackendRobotEpisode` and `ControllerBackendProxy` forward those facts.

C enables two call sites:

1. Forward the optional facts through the controller-owned Agent attachment and
   construct its `RoboticsToolExecutor` with
   capability checking when the backend publishes the optional contract.
   Ordinary Workflow enables it for the built-in LIBERO and RoboCasa backends.
2. After reset and legal settling, call
   `DirectEvaluationMethod.validate_action_capabilities()` before the first
   Direct inference or policy action.

C records these as pre-handler or pre-driver refusals with zero policy/tool
actions. Reset and legal settling evidence remain separate and must not be
reported as if the backend was never entered.

The existing execution journal stores `capability_check` occurrences with
`boundary=pre_handler|pre_driver`, `compatible`, and the stable refusal `code`.
Accounting validates their ancestry and treats a completed pre-handler refusal
as zero handler entries, rather than an uninstrumented dispatch. Old third-party
backends without the optional interface retain their existing evaluation path.
