# Robotics Environment

`RobotEnvironment` owns episode lifecycle and budgets. `projection.py` owns
planner-visible text and upright image loading. `_environment/observation_tools.py` keeps
bounded public observation references and resolves inspection/history requests;
it has no backend access. Tool schemas live in
`alphaapollo/domains/robotics/tools/observations.py`.

## Module responsibilities

| Module | Owns |
| --- | --- |
| `__init__.py` | Package overview and public exports (`RobotEnvironment` and projection entry points). |
| `environment.py` | Thin stable facade re-exporting `RobotEnvironment` from `_environment/`. |
| `_environment/core.py` | `RobotEnvironment` class surface, configuration hooks, runtime projection, and session/budget helpers. |
| `_environment/setup.py` | Construction-time validation and catalog/extension wiring (workspace, harness, relay, prompt layers). |
| `_environment/lifecycle.py` | Episode `init()` reset/opening-context assembly, `current_input()` handoff projection, and `close()` cleanup. |
| `_environment/step.py` | `ProgramActionResult` and the single-turn normalization, budget, dispatch, workflow-control, and terminal pipeline. |
| `_environment/dispatch.py` | Request authorization, schema/expectation checks, local tool handlers (`read_feedback`, `read_robotics_skill`, observation tools), and bridge dispatch. |
| `_environment/feedback.py` | `PendingActionFeedback` and `TurnFeedback`, observation payloads, budget context, images, and action feedback. |
| `_environment/transitions.py` | Input/turn metadata and running, terminal, internal-failure, and post-program `EnvironmentTransition` builders. |
| `_environment/evidence.py` | `ExecutionTurnLedger` owns published turn rows, numbering, and locking; environment evidence adds boundary and harness records. |
| `_environment/observation_tools.py` | Bounded public observation history and read-only image requests. |
| `_environment/workspace.py` | Optional rootless Podman workspace routing and lifecycle bridge. |
| `projection.py` | Thin stable facade re-exporting public projection APIs from `_projection/`. |
| `_projection/messages.py` | Model action normalization and multimodal turn/continuation message assembly. |
| `_projection/observation.py` | Public observation allowlist, direct-pose proprioception, action-feedback attachment, and JSON formatting. |
| `_projection/tool_results.py` | Fail-closed tool-result allowlists, failure redaction, payload byte budgeting, review proposal and overlay checks. |
| `_projection/images.py` | Image artifact loading, decode-bomb limits, orientation correction, cropping, and inline/aggregate size budgets. |
| `_harness_journal.py` | Writes an episode's public record into its workspace as the episode runs. |
| `_recording.py` | Event payloads and isolation of recording failures. |
| `action_feedback.py` | Opt-in public action feedback (no task verdict, scene truth, or admission policy). |
| `feedback_budget.py` | Opt-in public feedback budgets (no backend or host-file access). |
| `physical_form_routing.py` | Opening physical-form routing from task instruction text alone. |
| `robot_relay.py` | Lets a program in the episode container call the robot through `RobotEnvironment`. |
| `script_requests.py` | Bounded script-request routing through `RobotEnvironment`. |
| `workflow_control.py` | Thin stable facade re-exporting workflow-control config, capability profiling, controller, and V4 orchestrator APIs from `_workflow_control/`. |
| `_workflow_control/config.py` | Protocol versions (V3.2 / V4), package implementation digest, tuned thresholds, `WorkflowControlConfig`, and `parse_workflow_control_config`. |
| `_workflow_control/capability.py` | Two-axis capability-driven task profiling (`symbolic_p1_only`, `opening_vla`, `precision_contact_hybrid`, `rigid_p1_with_severe_fallback`) for V4 orchestration. |
| `_workflow_control/state.py` | Pure pose/angle geometry, receipt status checks, `ArmState`, telemetry ingestion, and arm window expiry. |
| `_workflow_control/clusters.py` | `RegionFaultTracker` time-windowed XY fault clustering, progress resets, and DEFER cooldown gating. |
| `_workflow_control/messages.py` | Token-bounded Push payload formatters for all workflow-control anomaly events. |
| `_workflow_control/moves.py` | Decomposed post-move evaluation pipeline (empty-carry, grip-slip, unreachable, stalled, reached progress, and empty-transit). |
| `_workflow_control/controller.py` | `WorkflowTelemetryController` episode lifecycle, `before_tool`/`after_tool` routing, and non-move tool handlers. |
| `_workflow_control/planning.py` | V4 active orchestration planners (`plan_vla_escalation`, `plan_stall_recovery`, `plan_active_orchestration`). |
| `_workflow_control/transitions.py` | Pure observation parsing, arm displacement, and terminal/handback transition-merging helpers for V4 orchestration. |
| `_workflow_control/orchestrator.py` | `WorkflowV4Environment` opt-in active closed-loop wrapper for bounded VLA escalation/handback and stall/singularity safe-retreat recovery. |

`step()` follows one pipeline: normalize the action, check existing budgets,
validate and dispatch a structured request, snapshot the Episode, select feedback,
then return a running or terminal transition. Dispatch returns a tool outcome;
it cannot observe, terminate, or construct the Environment transition. Planner
text follows the same observation path without consuming a structured tool turn.

The turn's request and outcome are local values passed to transition and metadata
construction. A completed feedback snapshot retains the matching call ID and
preloaded images for Runtime continuation and the last public tool result for
stage handoff. It is not an execution-state authority. In particular,
`current_input()` projects the live Episode for a new stage without replacing
feedback awaiting continuation. The Episode status owns the consumed step count
and task verdict; over-budget execution still invalidates an otherwise successful
backend result, while success exactly at the limit remains valid.

## Private evaluation outcomes

Model-facing feedback signals episode termination and whether another action is
required. Its legacy `environment_success` key is always `null`, including after
native termination, budget exhaustion and an accepted `finish` claim. It does not provide a task-verdict
query or native score. Identical public observations and step counts produce
identical feedback when only the private task verdict changes.

The authoritative three-valued success, reward and termination reason remain in
`EnvironmentTransition`, evaluator evidence and operator-owned records. Masking
model feedback does not alter native success criteria, step accounting, or
success-rate grading. Agent workspaces and memory inputs must use the public
projection, not private transition/record payloads.

The external tool socket also applies `project_termination_reason` to errors for
calls made after termination. Robotics and its evaluation adapter always return
`environment_terminated` there, so a rejected observation query cannot reveal
a native success/failure label. The original reason remains in operator records
and terminal callbacks; there is no public switch that disables this projection.

Raw tool errors, exception text, tracebacks and state-capture errors also stay
private. Model feedback retains fixed failure/rejection messages, validated
execution counters and `progress_uncertain`. Schema rejections echo only the
submitted public arguments. Full tool responses remain in transition metadata
and trajectory captures; internal failures additionally retain `internal_error`
in private transition metadata and the failed event.


## VLA action receipts

Receipts are opt-in: set `driver.options.vla_action_receipts: true` on a
single-Agent method that grants `vla_act` (not with `vla_review`). The option
is recorded in method identity. When it is off, the raw and public `vla_act`
results are unchanged and `stop_reason` appears only for a
`stop_on_gripper_change` request.

With receipts enabled, for a confirmed `vla_act` segment, `tool.result`
includes the requested and effective action limits and the cumulative steps before and after execution.
Their difference equals `simulator_steps_executed`. The stop reason is
`episode_terminal`, a requested gripper command transition, `timeout` after
partial execution, `step_limit` for a narrower environment allowance, or
`action_limit` for the call's own cap. The environment owns the task verdict.

Each `measured_motion` row gives the arm, coordinate frame and net end-effector
translation in metres between the two endpoint observations. Named arms
report normalized gripper opening (0 closed, 1 open); legacy single-arm
observations report finger joint positions in metres. Gripper readings are
ordered before/after. Missing readings are null and missing or incompatible
arm pairs have no row; endpoint positions of different lengths report a null
`eef_delta_m`, and an unreadable endpoint pair omits `measured_motion`
without failing the executed segment. When the public receipt exceeds the feedback limit,
`measured_motion_truncated` counts the omitted trailing rows. Step counts and
the stop reason remain available. Net translation does not measure path length, object
motion or grasp success. A lost backend response retains the existing
`progress_uncertain` error without an inferred endpoint.

With the opt-in `driver.options.min_vla_actions` (positive integer, at most
`max_vla_actions`; requires `vla_act` without `vla_review`), a `vla_act`
request below the floor is raised to it and the result carries
`min_vla_actions`. With `vla_action_receipts` enabled, `requested_max_actions`
keeps the Agent's request and `effective_max_actions` reports the raised limit.

With the opt-in `driver.options.idle_fallback`
(`{max_idle_turns, min_steps_per_turn}`), every Agent turn that advanced the
native Environment by fewer than `min_steps_per_turn` steps counts as idle and
any other turn resets the count. When `max_idle_turns` consecutive idle turns
accumulate, the harness runs `vla_act` with the original instruction and
`max_vla_actions` per chunk through the same Environment path until the
Episode terminates (native terminal or step limit), the Episode deadline has
passed (stop `idle_fallback_deadline`), or a chunk advances no step (stop
`idle_fallback_no_progress`). An in-flight prediction can finish after the
deadline, but its actions are discarded. The Agent's triggering
turn is returned as terminal, so no further Agent turn runs, and the episode
evidence records `idle_fallback` (Agent turn index, steps at handoff, chunks,
final steps and stop). Each chunk is an Environment turn and counts toward
`max_turns` when one is configured. The same handoff also runs when an external
Agent returns a final or truncated generation while the Episode is still live
(for example, a final turn with no tool call) and before the deadline. Its audit records
`trigger: agent_exit` with the Agent's exit reason, or `skipped: deadline`.
Both options are recorded in method identity only when set; without them tool
schemas, results, evidence and identity are unchanged.

With the opt-in `driver.options.vla_stall_policy`
(`{window_replans, min_ee_motion_m}`; requires `vla_act` without
`vla_review`, independent of `vla_action_receipts`), the result always carries
`stop_reason` and `chunk_motion`: the number of executed policy chunks and,
for the trailing chunks, each chunk's action count and, per arm, the net
end-effector translation (metres) across the chunk, the last commanded
gripper state at call start/end (`gripper_closed`) and the number of command
changes inside the chunk. When every arm stays within `min_ee_motion_m` of
its window-start position for `window_replans` consecutive re-predictions,
the call stops early with stop reason `no_motion`. Only proprioceptive
positions and commands are used; unknown positions or frame changes never
trigger the stop. The option is recorded in method identity; without it the
tool schema, result and identity are unchanged.

## Observation tool grants

Opt in through an evaluation Agent runtime's existing grants:

```yaml
runtimes:
  agent:
    options:
      tools: [vla_act, inspect_image, review_history]
```

This is a configuration fragment for a custom Agent runtime, not a complete
evaluation recipe. Existing runtime defaults remain `[vla_act, finish]`.
These tools do not require a perception service or a new model. They work with
the same public RGB artifact loader used by LIBERO and RoboCasa observations.
The ordinary robotics workflow also filters these Environment-owned tools by
the task's grants before constructing the catalog. Direct Python compositions
must likewise pass a catalog containing only authorized observation tools:
the provider bridge's allowlist cannot guard tools executed by the Environment.

## Inspect a view

Each observation message publishes an episode-local `observation_id` when either
tool is granted. Choose an exact camera name from `observation.visible_views`:

```json
{"observation_id": 0, "camera": "wrist_camera", "bbox": [0.25, 0.25, 0.75, 0.75]}
```

Call `inspect_image` with this object. Omit `bbox` to view the whole camera image.
The optional box uses normalized `[left, top, right, bottom]` coordinates in the
**upright planner-visible image for that ID**. Bounds round outwards to pixels;
crops are resized to a 512-pixel long edge while preserving aspect ratio. This
does not add sensor detail. Agent-selected boxes or detection results must refer
to this same observation and coordinate system; raw detector pixel boxes are
not directly interchangeable with normalized boxes.

## Review action boundaries

Call `review_history` with `{}` to list retained IDs, then request images:

```json
{"observation_ids": [0, 1], "camera": "fixed_camera"}
```

The result contains labeled images, absolute episode step counts and preceding
tool names. It does not infer progress or success. It retains the latest 32
observations at distinct environment step counts (initial reset and post-action
boundaries), not a video of the intermediate steps. Each request selects at most
four distinct IDs and one camera; stale IDs and missing cameras return errors.
Read-only calls and rejected calls do not evict action history. Histories are
episode-local and cleared on close; artifact lifetime remains owned by the run's
artifact store. Missing/expired artifacts produce visible tool errors.

## Runtime behavior and limits

When an already exhausted episode budget blocks an incoming tool call, the
terminal transition retains its `tool_request` identity for Runtime binding.
The refusal does not dispatch the tool, consume another tool turn or simulator
action, or fabricate a `tool_response`. Planner text does not acquire a tool
identity. The existing budget termination reason remains authoritative.

Both tools consume one tool turn and zero simulator actions. Successful image
requests replace the automatic current-camera images **for that response** with
the requested, labeled images; current status and budgets still appear in the
text feedback. Ordinary action responses continue to show current views.
History listings and observation-tool errors return text only. These tools load
only the requested artifacts, so an expired current-camera frame cannot prevent
reviewing an available older frame or turn an image error into episode failure.
Images use the existing continuation-message path, also consumed by external
runtime bridges. No backend metadata, hidden object state, new camera render,
or changed VLA input is introduced. Existing per-image and aggregate model
content size limits apply. Image processing uses the existing Pillow dependency.

The tests use constructed RGB fixtures and a deterministic backend to check
orientation, crop coordinates, history retention, grants, errors, cleanup and
actual continuation images. These checks do not measure policy success-rate
improvements or certify a live GPU/model rollout.

A live `qwen3-vl-plus` API smoke test also exercised the real Environment tool
and continuation path with constructed frames: the model called `inspect_image`
and `review_history`, received one crop and two historical images, and correctly
reported the object's color and displacement. The tools left the environment's
step count unchanged. This is a multimodal integration check, not a LIBERO-Pro
or RoboCasa policy rollout or a benchmark result.
