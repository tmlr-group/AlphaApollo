# Typed gripper command contract

This experimental runtime interface keeps a commanded scalar separate from a measured jaw aperture. It adds no default tool grant and does not change the legacy boolean `move_to` or `set_gripper` behavior. A continuous native value is never converted to a boolean by a threshold.

## Adapter declaration

An adapter must declare `gripper.command.named.v1` (or the numeric EEF semantic action described below), a complete native action layout, and a `GripperCommandSpec` for each named end effector. Numeric named-EEF dispatch additionally requires `eef_pose.named_gripper_commands.v1`. Each specification names a scalar layout component, its raw closed and open endpoints, and whether intermediate opening fractions are supported. Channel offsets are calculated from component widths; the resolver assumes neither two arms nor a 14-element action.

An optional `width_m_bounds` declares an affine target-aperture calibration in meters. The absence of this calibration makes `width_m` unsupported, even if measured jaw aperture or a maximum grasp width is available. A measured aperture is not a calibration and does not establish the last commanded value.

The RoboDojo worker advertises `named_gripper_command.v1` and provides a separate numeric EEF RPC. Its declared ARX X5 command endpoints are zero closed and one open. This adapter does not currently claim a calibrated `width_m` mapping. An older worker without the protocol declaration does not grant the new capability.

## Requests and command history

`GripperCommandResolver.resolve` accepts a mapping from end-effector name to exactly one tagged request:

- `{"mode": "hold_command"}` preserves the last acknowledged action's raw command.
- `{"mode": "opening_fraction", "value": 0.75}` maps a fraction in `[0, 1]` through the declared endpoints.
- `{"mode": "width_m", "value": 0.02}` requires the explicit aperture calibration.
- `{"mode": "binary_closed", "value": false}` uses the declared open endpoint; `true` uses the closed endpoint.

An omitted end effector uses `hold_command`. After initialization, or after an action whose gripper channel cannot be recovered from its declared layout, hold is unknown and rejected. A previous physical gap or public normalized opening cannot fill that gap. Intermediate fractions on a binary-only adapter, unknown channels, invalid fields, nonfinite values, and out-of-range values are rejected before execution. Values are never silently clamped.

`BackendRobotEpisode` remembers an action only after the backend transition and action accounting validate. A lost acknowledgement after possible simulator progress poisons the episode instead of retaining an apparently safe command. Native encoding may use float32; an acknowledgement must match that encoding. Holding preserves the logical raw command and therefore the same native encoding.

## Numeric motion and receipts

The numeric EEF action kind is `eef_pose_gripper_command`. Targets carry `position`, `quaternion_xyzw`, and `gripper_command` for each declared end effector. The adapter must implement this semantic action; a generic executor must not patch the final element of an arbitrary native vector or reuse a boolean conversion path.

`gripper_command_receipt` reports the requested raw command, the last acknowledged command, their equality when known, and measured jaw aperture in meters when available. Equality alone does not mean a new action was dispatched. The caller's action and step receipt owns that accounting. None of these fields establishes that an object is held; that conclusion requires separate evidence.

The resolver does not dispatch actions, own a deadline, or implement cancellation. A motion executor must check cancellation and the shared step/time limits before each dispatch. The original boolean path retains its safe refusal when its boolean command is unknown. A future public typed tool must explicitly grant the new capability and integrate the same executor budget and cancellation rules.

## Opt-in `act` integration

The legacy `ACT_SPEC` and all default tool grants stay unchanged. After reset, an explicitly granted `act` tool gains `gripper_commands` only when its adapter declares the numeric capability and complete named mappings. The model and Environment validation use the same reset-qualified names. Supplying numeric commands together with either legacy gripper field is rejected.

The model-facing schema uses separately typed value fields because the pinned argument validator does not implement union types or schema-valued `additionalProperties`. For example:

```json
{
  "left": {"mode": "hold_command"},
  "right": {"mode": "opening_fraction", "opening_fraction": 0.75}
}
```

For `width_m`, the value field is `width_m`; for `binary_closed`, it is `binary_closed`. Exactly the mode and its matching value field are accepted, except that hold has only the mode. The handler translates this public form to the resolver's internal `mode`/`value` form.

Both the selected and other gripper commands are resolved once before dispatch, then preserved across all waypoints. Other arms retain their admission poses. The numeric motion path builds named EEF targets directly or composes an explicitly qualified single-arm OSC vector by declared component names and order. It never passes a continuous scalar through the legacy `values[-1] > 0` conversion. A pose no-op still dispatches one action for a new explicit command; an unchanged known hold can use zero actions. All waypoints share the original step and time grants, and cancellation is checked before each dispatch.

Receipts distinguish requested command, last acknowledged command, and measured aperture. After an uncertain dispatch they omit command and measured receipts that could incorrectly imply a fresh acknowledgement. A single-arm adapter's metric metadata is available only under the explicit numeric mapping; unsupported legacy adapters retain their previous projection.

For RoboDojo RGB and calibrated RGB runs, the receipt reports physical jaw aperture as unknown. The native standard gripper channel carries the previous control command. The extra finger-slider measurements are available only in the calibrated simulator-depth diagnostic.

Pi's argument normalization is an additional boundary: the installed SDK can coerce JSON booleans to numeric values for number fields (for example `true` to `1`). The Python handler rejects direct boolean values for fractional requests, but this does not imply strict rejection of the original JSON type across every SDK path. A fractional history value such as `0.99867` is never inferred to be a binary command. Explicit binary commands still use the adapter's declared endpoints.

CPU tests cover the combined Environment/catalog/executor/controller path. Separate physical component checks of numeric commands and measured-pose `act` do not establish that this combined candidate has passed a new physical run; that requires its own frozen source and bounded integration validation.
