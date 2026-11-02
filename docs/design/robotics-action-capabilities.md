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
base frame therefore cannot satisfy the primitive tools' legacy seven-channel
world-frame requirement; it must use a supported semantic pose path instead.

## Current requirement matrix

| Consumer | Native layout requirement | Semantic requirement | Result when unknown |
| --- | --- | --- | --- |
| `set_gripper`, `retreat`, `move_to`, `rotate_wrist` | Legacy fallback: single-arm, continuous 7-D OSC delta; world-frame normalized XYZ/axis-angle and close-positive gripper | Preferred: world-meter absolute pose, XYZW quaternion, boolean closed gripper | Reject before handler if neither path matches |
| `vla_act` | The layout semantics declared by its provider/adapter | None | Reject when the adapter or robot declaration is absent |
| Reviewed `vla_act` | The VLA adapter layout | None | Same as `vla_act` |
| `navigate_to` | None | Mobile body command, with measured world-frame base XY and quaternion at execution | Reject unsupported body control or missing pose |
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

## Bounded manipulation tools

`PrimitiveTools` selects the semantic pose path from the reset-scoped capabilities
at execution time. Construction remains valid before reset. The capability gate
uses the same resolver as execution; the legacy `PRIMITIVE_ACTION_REQUIREMENTS`
constant continues to describe only the seven-channel fallback. This lets
RoboCasa use the existing mobile-controller pose mapping, which keeps base and
torso commands zero and selects arm mode, instead of reinterpreting LIBERO vectors.

`move_to` and `retreat` close on position while correcting full orientation drift.
`rotate_wrist` composes the relative world-z rotation with the starting quaternion
and corrects XYZ drift. Semantic steps target at most 0.03 m and 0.125 rad from the
latest pose. These are local feedback controllers, **not collision avoidance**.
Named-arm robots must use explicit `control_arm` targets instead.

Movement now preserves the last validated single-arm gripper command by default.
`BackendRobotEpisode` retains the last successful action across all producers,
including VLA, `control_arm`, `control_body`, and primitives. It decodes only
declared gripper representations. Unknown actions, neutral commands, and a fresh
episode provide no known grip intent: the model must supply
`hold_gripper_closed: true/false` or run `set_gripper` first. Measured finger width
is never treated as evidence of an intended open/close command or a successful
grasp. Custom episode implementations without this optional accessor must also
receive explicit grip arguments. Existing explicit booleans keep their meaning;
omission intentionally no longer means open.

All actions retain native-step accounting and the caller's deadline. A dispatched
action is allowed to return before checking the deadline; loss of its response
still reports uncertain progress. `retreat` now exposes `max_steps` (default 60,
maximum 200), rather than silently selecting a short distance-derived budget.
Movement stops after 20 native steps without at least 0.05 improvement in the
maximum tolerance-normalized position/orientation error. This conservative stall
heuristic may stop slow contact motion; the caller can inspect and select another
target instead of silently spending its entire budget.

The model-visible result includes `stop_reason` (`target_reached`, `stalled`,
`step_limit`, `timeout`, `episode_terminal`, or `command_completed` for gripper
duration), `simulator_steps_executed`, and cumulative `episode_steps_used`.
`reached` for movement requires both final position and orientation tolerances.
`error` retains its scalar role with an explicit `error_unit`; separate
`position_error_m` and `orientation_error_rad` expose both constraints.
For rotation, `max_position_drift_m` measures the whole call and
`position_hold_satisfied` checks that maximum, so recovery does not conceal a
transient hold violation. Gripper `reached` means its requested duration ran,
not verified grasp success. No internal task-progress oracle is exposed.

Regression coverage uses deterministic disturbed/blocked controllers, episode
handoffs, capability enforcement, model-result projection, and the pinned
RoboCasa adapter with a constructed native controller. It does not establish
physical simulator success rates or obstacle safety.

`control_arm` and `control_body` also expose `stop_reason` and
`command_completed`. The latter means the requested number of native steps ran,
not that a pose was reached or navigation succeeded. Step-budget truncation and
partial timeout remain successful tool responses containing actual counters;
failure before any action and uncertain dispatch retain the existing failure
envelope. These fields survive the model-visible projection.

An ordinary `vla_act` caller can request `stop_on_gripper_change` on a
supported binary gripper layout. The tool executes through the first matching
edge, discards the unused chunk suffix, and reports the reason for returning.
The transition describes commanded direction. Verify the object and grasp in
the resulting observation before selecting the next skill.

For real-simulator validation, run `python -m
examples.robotics.diagnostics.primitive_smoke --dataset <prepared-dataset>
--output <new-output-directory>` inside each benchmark's pinned runtime, with
the existing source/asset environment and an external process timeout. The
probe performs bounded movements, records a JSON summary, exits nonzero on
unreached primitive targets or tool failures, and closes the episode in `finally`.
It uses no planner or policy server and does not measure task success.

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

## Dedicated Robotics MCP policy binding

The independent Robotics application accepts operator-owned MCP services through
top-level `policy` in diagnostic runs. The old task-owned general Workflow route
is removed. Native task streams, generic remote backends and provider-free
Workflows all use controller-owned episodes through the same application.
See the [migration contract](robotics-application.md).

An MCP policy used with native action capability checking must declare its
`action_layout`. The Robotics policy configuration parses the declaration into
the canonical `RobotActionLayout` and rejects malformed keys or component widths
before resource acquisition. Native semantics are available only after reset,
so the shared matcher compares the layout against the live controller before
entering the VLA handler. A mismatch makes no policy inference call and executes
no policy action.

For a service that actually emits the LIBERO OpenPI 7-D convention, the VLA
provider declaration below describes those semantics; it is not a complete
complete LIBERO run recipe:

```yaml
policy:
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
LIBERO/Pro and RoboCasa task streams require the dedicated Robotics application; adding a
layout does not make their old task-owned execution paths valid.
The optional `dimensions` field, when supplied, must equal the component sum.
Python callers can supply a `RobotActionLayout` directly to `MCPVLAProvider`.
The declaration remains optional for callers on the existing unchecked fake or
third-party backend path; this change does not claim those backends publish
native capability evidence. A malformed explicitly configured layout is rejected before acquisition.

Regression coverage lives in `tests/workflows/test_robotics_mcp_actions.py`:
composition and native sessions accept matching semantics, reject a different
frame even with the same width, and close their resources.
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
