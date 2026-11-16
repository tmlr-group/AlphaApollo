# Experimental locate and SceneRef foundation

`runtime/locate_geometry.py` owns calibrated optical-z geometry. It reuses Core's
`ground_metric_depth`, accepts metres and integer pixel centres, and rejects
unknown units, malformed calibration and mismatched depth dimensions. Regions
return median **visible-surface** points with valid/invalid sample counts and
surface-spread uncertainty. A box is a box measurement; it is not segmentation.
Neither a surface estimate nor a triangulated point is an object centre,
a grasp pose, reachability, collision clearance or evidence of task success.

`tools/locate.py` owns an explicit `LocateService`. It uses the episode's existing
`back_project` boundary, calibration and planner/stored orientation conversion.
`segment` requires an injected existing `PerceptionProvider`, including its
actual mask-interior `grounding_pixels`, with matching source-image, camera,
planner-pixel-frame, transform and image-dimension acknowledgements. Cached
results for another frame cannot mint references. A supplied point or centroid does not
satisfy that contract. The existing SAM3 service can supply these pixels, but
its deployment, weights and real inference must be separately qualified. An
interface or CPU provider fixture does not establish model integration.
Two-view measurement consumes explicitly corresponding pixels. It provides
no automatic semantic matching or persistent object tracking. Degenerate rays,
behind-camera intersections and inconsistent correspondences are rejected.

`runtime/scene_ref.py` owns the episode-local bounded `SceneRefRegistry` and
`observation_digest`. The owner supplies the qualified coordinate frame and
sensor uncertainty. References use opaque server-issued ids, metric `point_m`,
frame, cameras, measurement method, public-observation digest/timestamp, issued
step, uncertainty and monotonic expiry. The digest covers public RGB artifact
identities/orientation, public proprioception/arms and timestamp. It does not
claim to read the image bytes. Artifact resolution remains the existing CAS
boundary. The adjacent schema is generated from `TypeAdapter(SceneRef)`.

An action consumer accepts `ref_id` and metric offset, resolves through the
server-owned registry against its current public observation **before motion**,
checks its declared frame/control point and uncertainty allowance, and freezes
the resolved target for that bounded action. It does not accept agent-provided
coordinates as an owned measurement. The Environment owns the registry and
clears it on reset/close. Observation changes and monotonic expiry require a
new measurement; they do not authorize an action replay.

Pixel uncertainty bounds both axes through the inverse intrinsic matrix; two-view
ray allowances add. It does not include an unmeasured camera-pose error.
Library reference methods default to `ttl_s=5.0`; this short-lived default is
not a qualified production policy for planners that may think for minutes.
An explicit tool binding must take lifetime policy from the operator/backend,
not from an agent-supplied TTL. A step-locked paused simulator may permit a
longer lifetime within the original remaining episode budget; real-time robots
need a suitably short policy. Neither choice extends that budget or relaxes
observation binding. The action consumer must also compare `issued_step` with
its actual episode step and preserve episode ownership. `resolve` itself sees
the public observation, which has no separate native-step field. Production
wiring must test long model waits without a step change, actual stale steps,
changed observations and expiry before advertising planner usability.

Uncertainty is a disclosed sensitivity/spread allowance, not a calibrated
statistical confidence interval. Invalid depth coverage remains explicit.
An empty segmentation does not establish absence. Cross-frame instance numbers
are not object identities and cannot establish retention after a lift.

This foundation is opt-in and changes no default tool catalog or grant. It is
not a claim of successful LIBERO-Pro or RoboCasa migration: those integrations
remain unsupported by this candidate until separately qualified against their
own native RGB-D/calibration and local VLA baselines. Component inputs and
post-hoc privileged labels remain outside evaluated agent contexts. Research
success rates, native predicates and evaluation budgets are unchanged.
