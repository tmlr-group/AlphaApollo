# Backend-declared act policies

This experimental programmatic consumer adds declared profiles, final-waypoint
completion conditions, and recovery to the semantic-orientation act slice.
Enable `act_motion_policies=True` in both `build_robotics_tool_executors` and
`RobotEnvironment`, with an explicit `act` grant. The flag defaults to false;
the existing default catalog and legacy ActTools remain unchanged. The builder's
optional `act_episode_deadline_monotonic` receives the original episode deadline.
It can shorten the ordinary context timeout and never starts a new episode clock.

Policy mode requires a valid reset-scoped `MotionDeclaration`; an absent
declaration is refused during schema qualification instead of advertising an
unusable policy tool. Legacy act remains available with this opt-in flag off.
The schema is generated after reset from `MotionDeclaration`. No pre-reset
Episode reads occur during handler construction. Unsupported profiles,
completion conditions, and home routes are not advertised. Their omission is
not replaced by robot-specific constants or a guessed control frequency.

## Profiles and completion

Only backend-declared `free`, `approach`, and `precise` profiles are available.
Each `ServoLimits` supplies metric translation and angular target increments,
pose tolerances, and an optional native-step stall window. These are bounds on
commanded targets, not a claim about physical velocity, contact safety or
measured trajectory bounds. The existing native action/IK conversion and channel
limits remain authoritative. An agent can tighten a profile's tolerances, but
cannot loosen them. Profiles do not require semantic orientation axes when the
existing controller can already consume the requested pose.

`until` applies to the final waypoint; intermediate waypoints still require
declared pose arrival. The supported conditions are:

- `reached`: the declared pose tolerances are satisfied with acknowledged command
  intent. It is the default condition.
- `max_steps`: hold or continue toward the target until the original admitted
  native-step grant is consumed. Arrival does not stop this condition early.
- `gripper_done`: a backend-qualified measured completion provider reports true
  for its declared completion ID at the current absolute native Episode step.
  A command ACK alone is insufficient.

The latter two require an explicit declared profile. A missing, stale, malformed
or unavailable physical completion reading produces `criterion_satisfied: null`;
it does not become a false physical outcome. `check_only` validates prerequisites
and targets with zero native actions and does not claim predicate completion,
physical reachability or collision clearance.

Receipts keep `reached` and `criterion_satisfied` separate. For example,
`max_steps` may be satisfied while the pose remains unreached. Task success is
still unknown to this controller. Native termination, cancellation, the original
deadline and protocol faults take precedence over a completion condition. A
successful earlier waypoint cannot hide cancellation during a later waypoint.

## Recovery

`recover: previous` restores the selected control point's measured admission
pose from the most recent non-recovery call that obtained a validated positive
native ACK. It is not the preceding microstep. A no-op or check-only call cannot
publish a new bookmark, and recovery does not flip the bookmark back and forth.
Gripper commands always hold the current validated raw native commands for all
declared effectors; historical commands and measured apertures are not used to
guess command intent.

Recovery is exclusive with agent-supplied waypoints and gripper overrides. It
uses the same original time and native-step budgets, controller, measured pose
and cancellation path as other act calls. It never teleports, resets a task,
replays an unknown action, or grants an additional budget. Another tool's native
progress invalidates an old bookmark. Reset/generation changes, close and unknown
ACKs clear recovery state. After unknown execution, only a trusted operator may
explicitly resynchronize from fresh valid backend state; resynchronization is
neither a model tool nor an automatic retry.

`recover: home` additionally requires a backend-qualified `HomeRoute` bound to
the current frame, geometry and control point. Routes are declared data rather
than arbitrary model-authored coordinates. When online checks are required,
`RecoveryCheckEvidence` must bind the route qualification ID, geometry identity,
frame, control point and current absolute native step. Values are strictly
`true`, `false` or unknown; a negative map is not coerced into a set of passes.
Failed checks refuse motion, and missing/stale/untyped required evidence refuses
qualification. A qualified route is not a blanket claim of collision checking.

The current consumer moves one selected effector and retains the existing
controller's hold behavior for other effectors. Home routes that require multiple
effectors to move together are unsupported. One episode has one serial motion
admission; concurrent policy requests are refused without disturbing the active
request's counters or bookmark.

## Accounting and current limits

Every returned native ACK is checked against the Episode's authoritative counter
and the one-action/one-native-step contract. Waypoints and all recovery segments
share the same grant. Unknown/mismatched ACKs preserve unknown pose/completion
outcomes and omit fabricated exact counters. Admission and measurement providers
must not advance native state; unexpected progress aborts the call and is retained
as a protocol fault rather than silently disappearing from accounting.

Scene-reference resolution retains
`resolve(ref_id, current_public_observation)`. All references use the same trusted
admission observation before the first action; the resolver still owns its
observation/step/deadline/uncertainty checks.

The separate [RoboDojo declaration candidate](robodojo-motion-policy-candidate.md)
supplies target-step profiles and explicitly reset-scoped EEF-return data in an
isolated candidate; its new native qualification remains pending. It supplies
no measured gripper-completion provider. Constructed CPU single-arm OSC and named-arm
backend contracts demonstrate routing, counting and refusal behavior; they do
not establish physical profile accuracy, home safety, grasp retention, benchmark
benefit or completion of P1. General reachability, nearest-reachable, joint-margin
and collision providers, multi-effector recovery and native physical policy
qualification remain separate acceptance work.

## Standard evaluation CLI opt-in

For an Agent recipe, set `driver.options.act_motion_policies: true` and explicitly
include `act` in that runtime's `tools` grant. The option must be a boolean; it
never adds a tool grant. The standard CLI carries it through the normalized
Workflow and Episode session to both the policy executor and the Environment's
reset-qualified catalog, using the original episode deadline.

The option defaults to false. Omission and explicit false preserve the existing
method identity and tool behavior. Enabled runs record `act_motion_policies:
true` in the method identity. This selects the already declared profile, until
and recovery contracts; it does not enable VLA review, prompt layers, memory or
other experimental options. Robot-specific declarations and their physical
qualification remain separate from this configuration entry point.
