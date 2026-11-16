# RoboDojo target-step and reset-return candidate

This candidate adds actual RoboDojo declarations consumed by the existing explicit
`act_motion_policies=True` mode. It is separate from the frozen semantic/previous
foundation. Physical qualification of these new declarations is pending a new
bounded native component; previous CPU or native results are not its evidence.

Plain `act` with `eef_link` can execute with RGB and standard robot state. In this revision, named target-step profiles and reset-return routes require the adapter’s calibrated grasp geometry, which is declared only in the simulator-depth diagnostic. The pose checks use robot state. A formal RGB-only configuration would need a separately verified motion declaration independent of the depth flag.

The profile names describe target-step policy, not velocity, physical frequency,
contact sensing or collision avoidance:

| Profile | Translation target cap | Rotation target cap | Arrival tolerances | Source |
| --- | --- | --- | --- | --- |
| free | 0.03 m | 0.125 rad | 0.01 m / 0.02 rad | Existing standard primitive |
| approach | 0.01 m | 0.05 rad | 0.005 m / 0.02 rad | Existing precision primitive |
| precise | 0.01 m | 0.05 rad | 0.005 m / 0.02 rad | Existing precision primitive |

Approach and precise deliberately share the existing precision limits. Their
names do not assert a different contact or safety controller. The existing
20-native-step stall window is retained when pose error remains outside arrival
tolerance. Native IK, its joint-step limits, actual soft limits, cancellation and
the original time/step grants remain authoritative. A caller may tighten a
profile tolerance but cannot loosen it.

`until: max_steps` requires an explicit profile and consumes only the original
remaining native-step grant, even if the pose is already reached. Its criterion
can be true while pose/task success is false. Native termination, cancellation,
unknown progress and the original absolute deadline still stop execution.
Measured `gripper_done` is not declared.

## What home means here

This is **reset-scoped measured EEF return**, not a configured global home or a
certified safe route. Immediately after a verified reset, at native step zero,
the adapter captures each arm's public measured EEF position and orientation in
`environment_origin`. It never derives this reference from object state, guessed
joint configuration or a later tool admission. Failure to capture valid frame,
pose or geometry leaves this capability absent. A new reset owns a new reference;
close or uncertain backend state cannot reuse it.

Each server-owned route explicitly names exactly one effector, `eef_link`, the
frame and geometry, and a reset-bound qualification identifier. No multi-arm
route is silently projected to one arm. The consumer selects the exact admitted
binding before applying the existing recovery accounting and controller.

Admission requires the selected EEF to be within 0.03 m and 0.125 rad of its reset
reference. Every other declared effector must be within 0.005 m and 0.02 rad of
its own reset reference. These are explicit candidate operating constraints;
they are not inferred collision clearance. Measurements that are missing or
invalid stay unknown, a known failed precondition refuses motion, and required
unknown evidence also refuses motion. These checks bind the current absolute
native step. A different control point or missing route is unsupported.

Home holds all current validated raw gripper commands. It does not restore reset
gripper commands, open fingers, teleport, reset the task or add a budget. Before
the first known command it refuses with zero native actions. This home-specific
admission domain does not gate `recover: previous`, which retains its own
bookmark and original-budget semantics.

The real Environment/tool/adapter CPU path uses clearly labelled fake RPC in
the new tests. It cannot establish native profile realization, retention,
collision safety, general reachability, benchmark improvement or completion of
the broader P1 goal. A new native component must freeze this exact candidate,
its targets/tolerances, original horizon, bounded budget and owned cleanup before
any GPU execution.
