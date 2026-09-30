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
   Built-in LIBERO/Pro and RoboCasa task streams use controller-owned evaluation
   episodes. The ordinary resource contract remains available for generic
   task-owned backends (see the [path audit](robotics-path-audit.md)).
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

## Ordinary Workflow MCP policy binding

`execution.mode: workflow` with `environment.type: robotics` retains the
per-task Environment contract and may call an operator-owned MCP policy service.
It does not produce the controller-owned evaluation evidence or promise that
multiple stages share one physical Episode. Use `robotics_evaluation` for those
requirements (see the [path audit](robotics-path-audit.md)).

After the harness migration in #585, built-in LIBERO and LIBERO-Pro accept
prepared task streams, which the ordinary task composer rejects because each
task cannot independently reset the stream. Run those datasets through
`robotics_evaluation`; operator-owned MCP providers can also be injected into a
controller-owned episode session through the Python API. The generic remote
and custom task-owned Environment contracts remain separate.

An MCP policy used with native action capability checking must declare its
`action_layout`. The ordinary provider configuration parses the declaration into
the canonical `RobotActionLayout` and rejects malformed keys or component widths
before resource acquisition. Native semantics are available only after reset,
so the shared matcher compares the layout against the live controller before
entering the VLA handler. A mismatch makes no policy inference call and executes
no policy action.

For a service that actually emits the LIBERO OpenPI 7-D convention, the VLA
provider declaration below describes those semantics; it is not a complete
ordinary LIBERO run recipe:

```yaml
providers:
  vla:
    type: mcp
    options:
      endpoint: http://127.0.0.1:8000/mcp
      provider: operator-owned-libero-policy
      action_layout:
        layout_id: openpi_libero_osc_7d.v1
        action_kind: continuous
        controller_type: osc_pose
        control_mode: delta_achieved_goal
        robot_ids: [primary]
        end_effector_ids: [primary]
        components:
          - name: position
            width: 3
            representation: delta_xyz
            unit: normalized_command
            frame: world
            value_range: [-1, 1]
          - name: rotation
            width: 3
            representation: axis_angle_delta
            unit: normalized_command
            frame: world
            value_range: [-1, 1]
          - name: gripper
            width: 1
            representation: binary_close_positive
            unit: normalized_command
            frame: gripper
            value_range: [-1, 1]
```

This is an operator declaration about the selected service, not service identity
verification. Confirm its emitted action convention before copying the example;
neither the provider name nor a seven-value vector proves those semantics.
There is no automatic LIBERO default and no adaptation of mismatched vectors.
LIBERO/Pro and RoboCasa task streams require `robotics_evaluation`; adding a
layout does not make their old task-owned execution paths valid.
The optional `dimensions` field, when supplied, must equal the component sum.
Python callers can supply a `RobotActionLayout` directly to `MCPVLAProvider`.
The declaration remains optional for callers on the existing unchecked fake or
third-party backend path; this change does not claim those backends publish
native capability evidence. An unused configured MCP provider needs no layout,
but a malformed explicitly configured layout is always rejected.

Regression coverage lives in `tests/workflows/test_robotics_mcp_actions.py`:
constructed ordinary backends accept matching semantics, reject a different
frame even with the same width, and close their resources. A separate assertion
rejects harness task rows before the ordinary composer acquires a backend.
The real LIBERO/local MCP test uses one Controller-owned episode and checks
single reset/close ownership. Run it in the installed
Robotics environment with its renderer and assets configured:

```bash
ALPHAAPOLLO_RUN_LIBERO_MCP_SMOKE=1 python -m pytest -q -s \
  tests/workflows/test_robotics_mcp_actions.py -k real_libero
```

That opt-in test uses scripted policy actions, not a real model. It checks one
simulator action and one service call for a compatible binding, and zero of each
for an incompatible binding. It is execution/cleanup evidence, not a task-success
or model-quality measurement.
