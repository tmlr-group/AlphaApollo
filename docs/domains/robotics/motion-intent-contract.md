# Declared motion intent helpers

`runtime.motion_intent` is a pure CPU planning/bookkeeping library. It does not
register tools, change `act`, call a model, sample physics, dispatch an action,
reset a robot, or advertise a new native capability. Existing native
`action_capabilities` checks remain required before a consumer executes a plan.
No real backend is automatically qualified by importing this module.

Backend-owned `ControlPointContract`, `SemanticAxes`, `MotionContract` and
`ServoLimits` supply frames, local tool axes, control-point offsets, metric step
limits, completion tolerances and explicitly supported predicates. Missing
contracts or profile/predicate declarations raise `MotionIntentError` with stable
codes; no arm count, native vector width, frequency, table height or controller
scale is inferred. Declarations are Python provider objects, not an agent JSON
configuration or new serialized component schema. A consumer must not construct
these objects from tool arguments. `MotionContract.declaration_id` identifies the
operator/backend qualification and is intended for the eventual admitted-plan
receipt; it is not evidence that an action has executed.

## Semantic orientation

`resolve_orientation(arguments, measured=ToolOrientation(...), contract=...)`
returns a `ResolvedOrientation` containing tool axes in the declared frame:

- `{"kind": "keep"}` retains the supplied measured orientation.
- `{"kind": "approach_yaw", "approach": [x,y,z], "yaw_deg": angle}` normalizes the
  actual approach direction. The declared heading-zero/up basis defines the
  planar yaw reference. Project that heading into the plane normal to approach
  to obtain the lateral/jaw axis. A parallel reference refuses with
  `orientation_reference_degenerate`, rather than silently choosing an axis.
- `{"kind": "delta_yaw", "delta_yaw_deg": angle}` rotates the measured axes about
  the declared up direction. It does not hold an explicit approach fixed.

The receipt-worthy `planar_heading_frame` and resolved lateral axis are distinct
for tilted approaches. Do not label the unprojected heading as achieved. Mixed
semantic/quaternion forms, nonfinite values, degenerate input and undeclared
geometry refuse. The existing qualified geometry adapter maps the resolved basis
to its quaternion using its canonical converter; this module adds no duplicate
quaternion converter or IK loop. Degrees are input units, radians internal.

`resolve_profile(name, contract=...)` returns only a declared profile.
`ServoLimits.next_position` and `bounded_rotation` perform norm-bounded metric
step expansion. They do not normalize native action channels; the actual
LIBERO/RoboCasa OSC converter still owns its live scales, named reordering and
base mode. No profile name implies collision clearance or contact sensing.
Missing `approach`/`precise` declarations are unavailable, not invented aliases.
The returned vectors are immutable tuples; the integration consumer must convert
them to JSON lists when constructing Core action/tool DTOs. Core strict JSON
validation is retained, not weakened to accommodate planning objects.

## Until and budgets

`MotionBudget` holds the original per-plan native cap and absolute monotonic deadline.
`native_steps` in the budget/until evaluator is consumption within that plan,
while `episode_step` and physical evidence use the absolute Episode native counter.
Both are explicit; a second plan cannot compare its used=2 to an absolute step=102.
The caller supplies monotonic time; the helper never starts a new clock. The
same object can be carried through waypoints, settling samples and recovery.

`admit_until` accepts only backend-advertised `reached`, `max_steps` or
`gripper_done`. A `gripper_done` declaration requires a measured completion ID.
Its `GripperCompletionEvidence` must identify that provider and the current
native step. An ACK or measured width without a qualified completion predicate
is not enough; none of these predicates proves object retention.

`evaluate_until` evaluates one atomic boundary and returns a `StopDecision` or
None when another bounded step may be required. Primary stop precedence is:
uncertain ACK; native grant violation; backend terminal; cancellation; deadline;
satisfied predicate; exhausted step cap. Measured pose arrival is independent
from criterion satisfaction. A late ACK is kept, not discarded or replayed.
Unknown ACKs have no fabricated exact counters, final pose-arrival boolean or
criterion result: these fields are None, not false. Missing/stale physical
evidence likewise has an unknown criterion, not a measured failure. A separate
expectation/attempt ledger must not count unknown as failed or infer task
success from the control stop criterion.

`reached` additionally requires the new/held gripper command to be acknowledged.
An unchanged known command at the target can finish with zero actions. Until
`max_steps` continues after early arrival, then reports the cap as satisfied;
that does not mean the pose or task succeeded. Physical sampling for gripper
settling spends the same original native budget. Missing/stale physical evidence
and unavailable pose measurements get named stop decisions.

These are proposed explicit-until semantics. They have not been wired into the
739 servo loop. The integration owner must review stop-order compatibility,
forward the same absolute deadline, and check guards before every real dispatch.
The helpers do not turn preconditions-only `check_only` into native reachability,
joint-margin or collision certification.

## Episode-owned recovery bookkeeping

`RecoveryState` belongs to one episode owner and a `RecoveryBinding` containing
its generation, robot and geometry identities, frame, control point, effectors
and motion domain. Its binding is read-only outside `reset`. This state is not
shared across episodes or exposed as model-editable history.

1. After admission, `begin(binding, measured_poses)` captures a pending immutable
   pose map. It does not yet change `previous`.
2. Only `acknowledge(admission, native_steps_executed=positive_delta)` publishes the first
   acknowledged non-recovery admission pose. Further microstep ACKs do not move
   the bookmark. No-dispatch/check-only/rejected/cancel-before-first calls never
   replace it. Recovery calls use `recovery=True` and do not flip the bookmark.
3. Call `finish(admission)` in cleanup. It is idempotent after a clear/reset/close
   so it does not hide the original failure, but cannot close another active
   admission. One episode owner serializes operations. Reentry is rejected; this is not a
   replacement for the execution owner's thread/process lock.
4. `clear_unknown` removes pending and previous state and blocks new admissions
   and recovery. Only an explicit server-side `resynchronize` after a fresh
   validated backend state, or a new generation `reset`, clears that block.
   Neither method reads or resets the actual robot. `close` also refuses later
   admission until the owner starts a new generation.

`resolve("previous", ...)` expands the pre-motion bookmark into an immutable
`RecoveryPlan`; it is not the preceding microstep. `resolve("home", ...)` needs a
qualified `HomeRoute` matching the motion domain, frame, control point, geometry
identity and requested effectors. Required native feasibility-check IDs must be
supplied by the trusted preflight owner; agent-provided flags are not evidence.
`qualification_id` is carried into the plan for receipts. No all-zero joints,
teleportation, reset, saved action replay or automatic retry is implemented.

The caller provides current validated raw gripper commands for every declared
effector. They are carried unchanged. Unknown commands refuse; the helper does
not infer them from metric aperture and does not restore an old opening from a
bookmark. Typed gripper resolution remains with its existing owner. The same
`MotionBudget` object is retained; recovery cannot renew time or native steps.
Native-terminal, closed, mismatched or unknown-state recovery refuses.

## Validation boundary

The dedicated tests bind the 24 reviewed design cases to executable test
functions, including differently oriented local axes, singular headings,
profiles, stop precedence, zero-action/new-command completion, measured gripper
predicate freshness, exact/uncertain progress, recovery ownership and three named
effectors. Constructed consumer tests invoke the existing geometry converter,
actual LIBERO OSC conversion and RoboCasa composite mapping; the latter checks
that arm-only motion leaves base/torso still. These tests use fake environments,
not hardware. They do not certify native profile values, physical completion,
recovery trajectories, new tool wiring, full P1 or benchmark gains.
