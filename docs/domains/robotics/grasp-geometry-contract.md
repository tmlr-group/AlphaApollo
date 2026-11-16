# Experimental calibrated grasp geometry

## Evaluation setting: simulator-depth ablation

`back_project`, `grasp_plan` and `execute_grasp` read metric depth and camera
calibration from the simulator (`enable_depth`, `enable_calibration`). That
observation is not available to an RGB-only policy, so a run granting any of
these tools is an ablation outside the compliant main evaluation setting. Its
method identity records `grounded_grasp_ablation` with the granted tools and
`observation: simulator_metric_depth`; report such runs separately from main
results.

The same grants select the grounded primitive contract: the extended
`move_to` (`quaternion_xyzw`, `tool_point_local_m`, `mode`, and for named arms
`profile` and `grasp_axes`), the scalar `other_gripper_closed` for two-arm
robots, the grasp-oriented `set_gripper` description, measured `arm`,
`gripper_opening_normalized`, `jaw_opening_m`, `initial_eef_pos` and
`eef_delta_m` primitive result fields, and `jaw_opening_m` rows in opt-in
`vla_act` receipts. Without these grants the primitive and `vla_act` schemas and
results are unchanged.

## Contract

`grasp_plan` and `execute_grasp` require an explicit tool grant. They are absent
from `RobotEnvironment`'s legacy default catalog. An explicit grant on an
unsupported episode fails initialization before the model runs; it is not
silently removed or replaced with a robot-specific fallback.

A backend advertises `grasp:calibrated_parallel_jaw.v1` alongside the named-arm
EEF pose capability and implements the optional `grasp_geometry()` getter. The
required Core backend/episode protocols and dependency pins are unchanged.
`ParallelJawGraspGeometry` describes uniformly equipped, explicitly named arms,
the calibrated camera, the local grasp control point and tool axes, and the
qualified approach policy. Direction vectors are expressed in the named EEF
command frame, `environment_origin`; local tool axes are expressed in the
measured EEF pose frame. The descriptor is immutable and contains no task state,
object truth, native scores, or success labels.

The public episode translates backend camera keys into the same aliases used by
RGB views and depth sampling. Initialization narrows the authoritative tool
schemas to the observed arm names and calibrated camera. Agent runtimes consume
this Environment-owned catalog after reset. Both planning and execution check
the capability; a cached plan also checks the current profile, observation
identity and step count before any motion.

After reset, the model and Environment validation catalog publish one gripper
command form for the qualified robot. Exactly two arms require the scalar
`other_gripper_closed: boolean`; `False` is a valid explicit command that keeps
the non-selected gripper open, and `True` commands it closed. The two-arm public
catalog does not expose `other_grippers_closed`. Robots with more than two arms
require `other_grippers_closed`, naming a boolean command for every non-selected
arm. Single-arm execution may omit the override or supply an empty map. Missing
required commands fail schema validation before the tool handler or motion.

The underlying handler retains its existing scalar/map transport compatibility.
That compatibility does not grant the map form through a two-arm public catalog;
model and Environment validation reject it. No opposite-arm gripper command is
inferred from a measured opening. All stages and the one optional empty-close
retry share the original step and time budget. An uncertain motion acknowledgement
consumes the plan and is never replayed.

The receipt counts an attempt when its first motion is dispatched. A timeout
before the first dispatch reports zero attempts. If a stage acknowledges motion
and the next episode status read fails, execution stops with `status_read_failed`.
The receipt retains every acknowledged stage and its step count through that point.

The RoboDojo adapter owns the existing X5 pad, axes, opening and approach values.
It advertises this capability only when the current worker reports both metric
depth and calibration; calibration alone is insufficient. Older workers that do
not report available depth do not advertise it. This does not qualify another
robot or benchmark automatically. Native requalification of this discovery path,
perception accuracy, and held/empty classification remain separate from CPU
contract tests and from task-level paired effectiveness.

The experimental edge-rejection stop reason is now
`edge_geometry_outside_grasp_range`. Consumers should inspect `edge_check` and
the measured span; the old X5-specific stop-reason spelling is replaced.

An inline `execute_grasp.target` request measures and plans internally, so its
tool grant does not require exposing `grasp_plan`. Keep `back_project` and
calibrated depth enabled; the backend geometry and action-capability checks still
apply. Grant `grasp_plan` as well when the agent needs to compare candidates
before choosing a `candidate_id`.

This foundation adds no planner mode, benchmark-specific prompt recipe, new scheduler,
paired action-image encoding or RGB-only triangulation. Existing defaults remain
unchanged. An operator can explicitly grant back_project plus execute_grasp on a
qualified calibrated-depth backend; grasp_plan remains optional for candidate comparison.
