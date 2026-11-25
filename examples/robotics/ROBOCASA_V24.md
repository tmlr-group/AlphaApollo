# RoboCasa365 with the v24 four-tool Agent

`configs/runs/robocasa365_openpi_pi05_v24.yaml` selects the existing native
RoboCasa365 profile and OpenPI adapter with exactly `vla_act`, `view_env_state`,
`segment`, and `detect_objects`. It preserves the supplied v24 system prompt:
complete instruction first, decomposition only after progress stalls. The
existing two-tool `robocasa365_openpi_pi05_agentic.yaml` remains available.

## Services and inputs

Set these environment variables before composing the recipe:

- `ALPHAAPOLLO_ROBOCASA_DATASET`: prepared dataset root with public/private parquet.
- `ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT`: shared image artifact root accessible to
  both the evaluator and SAM3. Use the same directory in SAM3's `--artifact-root`.
- `ALPHAAPOLLO_ROBOTICS_RUN_DIR`: a new output directory for this run.
- `ALPHAAPOLLO_AGENT_BASE_URL` and `ALPHAAPOLLO_AGENT_MODEL`: existing Qwen
  OpenAI-compatible endpoint and served model name.
- `ALPHAAPOLLO_AGENT_API_KEY`: optional endpoint credential, supplied out of band.
- `ALPHAAPOLLO_SAM3_ENDPOINT`: reachable SAM3 MCP endpoint.
- `ALPHAAPOLLO_ROBOCASA_CKPT_IDENTITY`: identity advertised by the independently
  launched RoboCasa OpenPI service. The inherited deployment expects loopback
  port 18102; reserve it before launch or explicitly configure another port.

The VLA must use `pi05_pretrain_human300` and its own normalization statistics,
not a LIBERO checkpoint. The existing RoboCasa adapter supplies three images,
16-D proprioception, a 50-action prediction chunk, and the 12-D environment
action conversion. The profile controls the replanning interval and native
per-task horizon; `max_vla_actions=100` is a per-call ceiling, not that horizon.

The recipe selects all scenarios in all three target50 subsets. With the
profile's 50 rollouts/task, coverage is 900 atomic-seen, 800 composite-seen,
and 800 composite-unseen episodes. Use a separate diagnostic coverage for
smoke tests; never combine smoke outcomes into the scored denominator.

## Public observations and geometry

`view_env_state` preserves the canonical robot-only mobile state fields:
`base_position_m`, `base_quaternion_xyzw`, `end_effector_position_in_base_m`,
and `end_effector_quaternion_in_base_xyzw`. World and base-relative fields
remain explicitly named. Private object positions and simulator metadata
remain outside the Agent's allowlist.

The recipe enables backend metric depth. `segment` grounds mask-interior samples through
the episode camera alias/orientation conversion and RoboCasa calibration.
Missing depth/calibration produces `grounding_valid=false` and null geometry,
not fabricated coordinates. Perception remains read-only and cannot certify
task success. Evaluation runs attach through `ControllerBackendProxy`, which
must forward grounding as well as actions. The proxy validates the raw point's
step count and timestamp before translating to policy steps; the public Episode
owns camera aliases and pixel orientation. A test that wraps the raw backend
directly does not exercise this evaluation boundary.

The regression tests cover both attachment paths, with asymmetric depth rows,
a moving camera pose, nonzero settling, and a later policy action. They assert
that perception consumes no simulator steps, reports the current timestamp and
policy-relative step count, and preserves the 2D detection when depth is
disabled. RoboCasa and SAM3 need the same image artifact root; the RoboCasa
environment must also be able to import `robosuite.utils.camera_utils` and its
`h5py` dependency. Installing it only in the separate SAM3 environment does not
enable simulator depth conversion.

The SAM3 HF service accepts an existing public `camera` name, defaulting to
`fixed_camera`. `segment` reports a median over up to 64 valid-depth queries
inside each mask (at least three must succeed), with counts and observation
time. Its numbered overlay replaces that camera's Agent image for the current
turn without changing VLA RGB inputs. Missing objects may require another
already-published camera; selecting a camera does not move the robot.
`detect_objects`
uses query-conditioned segmentation (default query `object`), not an automatic
semantic class inventory. Labels echo the query.

For a live grounding check, pass real SAM3 detections through the evaluation
attachment, then compare their `world_xyz`, timestamp, and step count with the
median of the corresponding mask samples' `back_project` results before and after an action. Use an object
visible in the fixed-camera image. A task may name an object inside a drawer
or on another counter; an empty query result does not test depth conversion
and does not establish that the object is absent from the environment.

## Method identity and validation boundary

The perception descriptions clarify camera selection, mask grounding, and
query-label semantics; record the rendered tool catalog when comparing runs
against the original PR #438 wording. The VLA description
emphasizes passing the complete instruction verbatim and keeping the default
action budget. Narrowed schemas state the run's enforced default/maximum using
that same version's wording. The system prompt remains the supplied v24 prompt.
Shared tool wording is visible to other Agent recipes; numeric action ceilings,
execution and Direct inference behavior are unchanged.

The Agent keeps 60 turns and image history 2. Sampling follows the
[shared settings](../../docs/domains/shared_setting.md): `medium` thinking,
temperature 1, top-p 0.95, seed 0, and a 131,072-token context with output from
the remaining context. Runs before 2026-11-18 used temperature 0, top-p 1, seed 7,
2048 output tokens and the server's default thinking. There is no `finish`, primitive arm
tool, or cross-episode memory. Long tasks may exhaust the Agent turn budget
before the native horizon. Long conversations can still exceed the planner's
context window. RoboCasa emits three images per observation, so the planner
service must accept at least six images per request for two retained snapshots
(vLLM: `--limit-mm-per-prompt '{"image":6}'`). This does not alter the model's
context limit.

Contract tests use constructed simulator/policy/perception outputs. Before a
full campaign, validate live RoboCasa resets across multiple consecutive
episodes, real OpenPI base/gripper/mode actions, and SAM3 depth grounding in
at least an atomic and a composite scene. Passing contracts alone is not a
measured RoboCasa success rate or a full GPU-policy validation.
