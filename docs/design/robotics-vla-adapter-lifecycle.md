# Robotics VLA transforms and lifecycle

This document records the two OpenPI combinations currently wired into
`demo/robotics`. The adapter modules remain the executable authority; this table
names their inputs, outputs, identities, and state ownership so a later native
backend change has an explicit review surface.

## Supported transforms

| Boundary | LIBERO / `pi05_libero` | RoboCasa365 / `pi05_pretrain_human300` |
| --- | --- | --- |
| Raw to public | A maps simulator fields to public fixed and wrist RGB roles plus world EEF pose and two gripper joints. Images are content addressed PNG artifacts marked `raw`. | A maps left agent view to fixed, eye in hand to wrist, right agent view to the sole auxiliary role, plus base relative EEF pose, base pose, and two gripper joints. Images are content addressed PNG artifacts marked `raw`. |
| Public to model state | `[eef_xyz_m(3), eef_axis_angle_rad(3), gripper_joint_m(2)]`, exactly 8 finite values. XYZW EEF quaternion must be unit length before the pinned quaternion to axis angle conversion. | `[eef_in_base_xyz_m(3), eef_in_base_xyzw(4), base_xyz_m(3), base_xyzw(4), gripper_joint_m(2)]`, exactly 16 finite values. Both XYZW quaternions must be unit length. |
| Camera slots | Fixed to `observation/image`; wrist to `observation/wrist_image`. Each 256 square raw frame rotates 180 degrees, resizes with padding to 224 square, converts to uint8, and becomes C contiguous. | Fixed left agent view to `observation/image`; eye in hand to `observation/wrist_image`; the sole auxiliary right agent view to `observation/right_image`. The official Gym wrapper already supplies upright 256 square frames, so the adapter preserves orientation, resizes with padding to 224 square, converts to uint8, and makes the result C contiguous. |
| Normalization | The adapter does not normalize state or actions. The pinned OpenPI service owns checkpoint normalization. Its expected and server reported provenance must match the adapter's source revision and policy config; checkpoint and normalization identities remain declarations unless their verification field says otherwise. | Same ownership rule, using the RoboCasa fork policy config and normalization assets. |
| Model output | A finite float action array with exact shape `10 x 7`; the adapter copies all seven channels into `continuous` public actions. | A finite float action array with exact shape `50 x 12`; the adapter copies all twelve channels unchanged. The official Gym wrapper, rather than the adapter, applies its `0.5` thresholds while decoding gripper channel 6 and control mode channel 11. |
| Adapter to backend | Direct preserves all 10 actions in its decision. Agent calls expose at most the configured replan prefix; `VLAActTool` executes only the returned prefix and re observes before another prediction. The LIBERO backend requires the native continuous 7 channel layout. | Direct preserves all 50 actions in its decision, while the evaluator executes the official five-action replan prefix before requesting another prediction. Agent calls expose at most the same five-action prefix and the remaining tool budget. The RoboCasa backend validates a finite continuous 12-channel wrapper action and forwards it through the harness to the official Gym decoder. Unexecuted actions are discarded rather than cached. |
| Identity | `LIBERO_OPENPI_ADAPTER_IDENTITY` records adapter, image transform, action extraction, OpenPI revision, policy config, source and policy image sizes, action width, and native chunk size. Each action also carries the complete inference evidence and policy provenance. | `ROBOCASA_OPENPI_ADAPTER_IDENTITY` records the same fields plus the state transform revision. Each action carries the complete inference evidence and policy provenance. |

The CPU contract fixtures use constructed policies and captured transform facts.
They verify exact state values, camera slot ordering, pixel orientation, action
shape, discrete conversion, and identity propagation. They do not prove real
checkpoint quality or remote model execution.

## State and cleanup ownership

| State | Owner and lifecycle |
| --- | --- |
| Simulator and Episode | The controller owns reset, retry, result persistence, and close. A Workflow stage borrows the same Episode, so stage changes do not reset the simulator. A retry constructs a new interaction and Episode. |
| OpenPI policy and transport | Run scoped Workflow resources own the policy/client and close it once. Public observation adapters are stateless views over that policy and expose no reset method. Direct and Agent method views never close the borrowed policy. A fatal Agent inference quarantines the run scoped adapter through the existing callback. |
| Native action chunk | The adapter returns one complete fixed chunk. Direct places that chunk in one decision. Agent exposes a prefix and discards the unexposed tail; the next prediction observes current state. Neither path caches a tail across calls, stages, Episodes, or retries. |
| Reviewed proposal | One `ReviewedVLAControl` instance owns at most one proposal for one Episode. A new proposal is refused while it is live. Observation or step drift invalidates it; the first dispatched action consumes it; close discards it. A new Episode receives a new control instance. |
| Agent stage context | The Workflow runtime owns role messages for one stage. The shared robot Environment and its Episode remain continuous across stage transitions. No model action chunk or reviewed proposal is transferred through stage text. |
| Persistent memory | Workflow memory owns persisted entries and C owns acceptance after result persistence. It is separate from policy, chunk, and proposal state. |

The pinned RoboCasa profile follows the official task stream: one seed-7 native
environment is reused for consecutive episode resets within a task, while each
evaluation row still receives a new public Episode state. Changing task or
closing the backend disposes that native environment. Action tails and reviewed
proposals never cross those Episode resets; the official profile permits no
invalid-episode retry.

Late completion after an Agent timeout cannot be reused: `AgenticVLAProvider`
latches a fatal error, quarantines the adapter, and refuses later predictions.
Borrowers have detach only `close()` methods; the run resource owner performs
transport cleanup even when an Episode or stage fails.
