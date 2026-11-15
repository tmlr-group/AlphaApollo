# Experimental measured-pose act

This first vertical slice requires an explicit `act` grant. It is absent from
`ROBOTICS_EXECUTABLE_SPECS`, `ROBOTICS_TOOL_SPECS` and default executor bindings.
A caller supplies `ACT_SPEC` from `alphaapollo.domains.robotics.tools.act` in its
Environment catalog and uses `build_robotics_tool_executors(tool_ids=("act",),
episode=episode)`. Existing `move_to` remains available. No existing evaluation
recipe is changed by this candidate.

One request supplies frame, control_point, waypoints and max_steps. A waypoint
uses exactly one form: absolute position_m; relative offset_m from the preceding
resolved target (the first starts at the measured control point); or a server
ref_id with offset_m. Optional quaternion_xyzw is absolute in the declared pose
frame and defaults to retaining the preceding orientation. Target vectors use
metres. eef_link is the measured link origin. grasp_control_point requires
backend-qualified grasp geometry and its declared local tool point. It does not
identify an object's centre. Unsupported frames, control points and capability /
request-shape combinations refuse before motion.

The injected ref_resolver(ref_id, current_public_observation) validates server
ownership, observation identity and expiry. Its returned Mapping contains point_m
and frame. Resolve all targets once at admission and freeze them for this call.
A reference is not collision clearance or proof of retention. The separate
locate slice owns SceneRef creation; this candidate does not let agent XYZ mint
references. Missing resolvers, rejected references and frame mismatches refuse.

One native-step allowance and one absolute monotonic deadline span every waypoint.
Cancellation and deadline are checked immediately before dispatching each action.
Already sent actions are acknowledged rather than replayed. A lost acknowledgement
produces execution_uncertain, omits fabricated exact counters, and omits a stale
measured pose. These checks do not interrupt an already blocking native RPC.
Zero-action waypoints may confirm arrival after the final action consumed the
exact allowance. A remaining distant target returns step_limit.

Hold intent uses the existing explicit boolean contract. Unknown intent refuses
with gripper_command_required and required_parameters, including after continuous
policy output without a typed ABI. Finger width never becomes command intent.
Explicit other_grippers_closed holds every non-selected arm at its measured pose.
The separate numeric gripper slice is not integrated here.

check_only applies the same schema, capability, measured-pose and command-intent
preconditions and dispatches zero actions. Unknown commands still refuse for
check_only. An accepted check has reached=false, reachability=unknown and
collision_clearance=unknown; it is not a physical feasibility check. Typed public
receipts contain resolved requested poses, measured pose when available, stage
results, stop_reason, and exact counters when known. Arbitrary stdout cannot opt
into the trusted public receipt projection.

Remaining P1 work includes semantic approach plus yaw; free/approach/precise
profiles; until conditions; native reachability, nearest-reachable, joint-margin
and collision evidence; recover(home/previous); typed numeric gripper integration;
real SceneRef producer-consumer qualification; and additional robot qualifications.
This is not complete P1, M2, or evidence of benchmark improvement.
