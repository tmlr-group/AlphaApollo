# Opt-in semantic orientation in act

This experimental consumer connects the motion-intent orientation helper to the
existing measured-pose `act` executor. It uses backend-owned local tool axes,
pose-frame up and heading-zero directions, a declared control point, and the
backend's existing qualified orientation converter. It does not add another IK
implementation or replace the existing native action-capability checks.

Enable `act_motion_intent=True` in both `build_robotics_tool_executors(...)` and
`RobotEnvironment(...)`, while explicitly granting `act`. These flags default
to false. Construction reads no unreset Episode state. After reset, the public
schema adds a waypoint `orientation` only when the backend supplies a valid
`MotionDeclaration`; an unsupported backend retains its ordinary act schema.
The same Environment catalog validates incoming requests before the handler.

For example, a waypoint may use:

```json
{
  "mode": "relative",
  "offset_m": [0, 0, 0.01],
  "orientation": {"kind": "delta_yaw", "delta_yaw_deg": 5}
}
```

The forms are `keep`, `delta_yaw` with `delta_yaw_deg`, and `approach_yaw` with an
actual `approach` vector and `yaw_deg`. Keep and delta yaw start from the measured
orientation for the first waypoint, then the preceding resolved waypoint's
orientation. Yaw is about the declared pose-frame up direction, with the
declared heading-zero vector. Approach-yaw projects that planar heading into
the plane perpendicular to the approach direction; a degenerate projection is
refused. These forms are mutually exclusive with `quaternion_xyzw` within the
same waypoint. No fixed robot, arm count, action dimension or control frequency
is assumed by this consumer.

Targets and references resolve once using one trusted admission observation,
before the first native action. A reference resolver keeps the signature
`resolve(ref_id, current_public_observation)` and remains responsible for
ownership, observation/step binding, uncertainty and expiration. A model cannot
provide that trusted observation. The optional
`act_episode_deadline_monotonic` builder argument supplies the original episode
deadline; it can only shorten the ordinary tool context deadline. Callers retain
their original Runtime watchdog and in-flight cancellation responsibilities.

The existing executor retains native step accounting, per-action cancellation,
small steps, explicit gripper commands, measured convergence and uncertain-ACK
handling. `check_only` resolves and validates without native actions; physical
reachability and collision clearance remain unknown. The typed public receipt
adds the backend declaration ID and the requested orientation forms, alongside
the existing resolved targets and measured pose. Command acknowledgment is not
object holding or task success.

The current RoboDojo declaration reuses its already qualified grasp geometry and
converter. It declares no new servo profiles, home routes or gripper-completion
predicate; reading it dispatches no motion and does not change native action
capability metadata. The generic consumer also supports other declared axes,
subject to the existing pose executor's controller/frame restrictions.

This slice does not execute `profile`, `until` or `recover`; those policy fields
are explicitly refused. The independent helper's profile/completion/recovery
contracts are not evidence that those policies are physically qualified or
connected to this production executor. Existing aliases and legacy defaults are
unchanged. CPU fake-controller contracts establish serialization and routing,
not physical orientation accuracy, benchmark effectiveness, or completion of P1.
