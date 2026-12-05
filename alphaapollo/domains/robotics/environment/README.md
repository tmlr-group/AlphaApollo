# Robotics Environment

The robotics Environment runs one episode for a planner: it owns the episode
lifecycle and budgets, turns each model action into a backend call, and returns
only public feedback to the model.

- `RobotEnvironment` owns the episode lifecycle and budgets.
- `projection.py` owns planner-visible text and upright image loading.
- `_environment/observation_tools.py` keeps bounded public observation
  references and resolves inspection/history requests; it has no backend
  access.
- Tool schemas live in `alphaapollo/domains/robotics/tools/observations.py`.

## Module map

### Environment core

| Module | Owns |
| --- | --- |
| `__init__.py` | Package overview and public exports (`RobotEnvironment` and projection entry points). |
| `environment.py` | Thin stable facade re-exporting `RobotEnvironment` from `_environment/`. |
| `_environment/robot_environment.py` | `RobotEnvironment` class surface, configuration hooks, runtime projection, and session/budget helpers. |
| `_environment/construction.py` | Construction-time validation and catalog/extension wiring (workspace, harness, relay, prompt layers). |
| `_environment/lifecycle.py` | Episode `init()` reset/opening-context assembly, `current_input()` handoff projection, and `close()` cleanup. |
| `_environment/step.py` | `ProgramActionResult` and the single-turn normalization, budget, dispatch, workflow-control, and terminal pipeline. |
| `_environment/dispatch.py` | Request authorization, schema/expectation checks, local tool handlers (`read_feedback`, `read_robotics_skill`, observation tools), and bridge dispatch. |
| `_environment/feedback.py` | `PendingActionFeedback` and `TurnFeedback`, observation payloads, budget context, images, and action feedback. |
| `_environment/transitions.py` | Input/turn metadata and running, terminal, internal-failure, and post-program `EnvironmentTransition` builders. |
| `_environment/evidence.py` | `ExecutionTurnLedger` owns published turn rows, numbering, and locking; environment evidence adds boundary and harness records. |
| `_environment/observation_tools.py` | Bounded public observation history and read-only image requests. |
| `_environment/workspace.py` | Optional rootless Podman workspace routing and lifecycle bridge. |
| `_harness_journal.py` | Writes an episode's public record into its workspace as the episode runs. |
| `_recording.py` | Event payloads and isolation of recording failures. |

### Projection (what the model sees)

| Module | Owns |
| --- | --- |
| `projection.py` | Thin stable facade re-exporting public projection APIs from `_projection/`. |
| `_projection/messages.py` | Model action normalization and multimodal turn/continuation message assembly. |
| `_projection/observation.py` | Public observation allowlist, direct-pose proprioception, action-feedback attachment, and JSON formatting. |
| `_projection/tool_results.py` | Fail-closed tool-result allowlists, failure redaction, payload byte budgeting, review proposal and overlay checks. |
| `_projection/images.py` | Image artifact loading, decode-bomb limits, orientation correction, cropping, and inline/aggregate size budgets. |

### Opt-in feedback and routing

| Module | Owns |
| --- | --- |
| `action_feedback.py` | Opt-in public action feedback (no task verdict, scene truth, or admission policy). |
| `feedback_budget.py` | Opt-in public feedback budgets (no backend or host-file access). |
| `physical_form_routing.py` | Opening physical-form routing from task instruction text alone. |
| `robot_relay.py` | Lets a program in the episode container call the robot through `RobotEnvironment`. |
| `script_requests.py` | Bounded script-request routing through `RobotEnvironment`. |

### Workflow control

`workflow_control.py` is a thin stable facade that re-exports the
workflow-control config, capability profiling, controller, and closed-loop
orchestrator APIs from `_workflow_control/`. It covers two protocols:
non-blocking workflow hints and the closed-loop workflow.

| Module | Owns |
| --- | --- |
| `_workflow_control/config.py` | Protocol names (`WORKFLOW_HINTS_PROTOCOL` for non-blocking hints, `WORKFLOW_CLOSED_LOOP_PROTOCOL` for closed-loop orchestration), package implementation digest, tuned thresholds, `WorkflowControlConfig`, and `parse_workflow_control_config`. |
| `_workflow_control/capability.py` | Two-axis capability-driven task profiling (`symbolic_p1_only`, `opening_vla`, `precision_contact_hybrid`, `rigid_p1_with_severe_fallback`) for closed-loop orchestration. |
| `_workflow_control/state.py` | Pure pose/angle geometry, receipt status checks, `ArmState`, telemetry ingestion, and arm window expiry. |
| `_workflow_control/clusters.py` | `RegionFaultTracker` time-windowed XY fault clustering, progress resets, and DEFER cooldown gating. |
| `_workflow_control/messages.py` | Token-bounded Push payload formatters for all workflow-control anomaly events. |
| `_workflow_control/moves.py` | Decomposed post-move evaluation pipeline (empty-carry, grip-slip, unreachable, stalled, reached progress, and empty-transit). |
| `_workflow_control/controller.py` | `WorkflowTelemetryController` episode lifecycle, `before_tool`/`after_tool` routing, and non-move tool handlers. |
| `_workflow_control/planning.py` | Closed-loop orchestration planners (`plan_vla_escalation`, `plan_stall_recovery`, `plan_active_orchestration`). |
| `_workflow_control/transitions.py` | Pure observation parsing, arm displacement, and terminal/handback transition-merging helpers for closed-loop orchestration. |
| `_workflow_control/orchestrator.py` | `ClosedLoopWorkflowEnvironment` opt-in active closed-loop wrapper for bounded VLA escalation/handback and stall/singularity safe-retreat recovery. |

## Step pipeline

Every `step()` runs the same pipeline:

1. Normalize the action.
2. Check existing budgets.
3. Validate and dispatch a structured request.
4. Snapshot the Episode.
5. Select feedback.
6. Return a running or terminal transition.

Ownership rules:

- Dispatch returns a tool outcome only. It cannot observe, terminate, or
  construct the Environment transition.
- Planner text follows the same observation path but does not consume a
  structured tool turn and does not acquire a tool identity.
- The turn's request and outcome are local values passed to transition and
  metadata construction.
- A completed feedback snapshot keeps the matching call ID and preloaded images
  for Runtime continuation, and the last public tool result for stage handoff.
  It is not an execution-state authority.
- `current_input()` projects the live Episode for a new stage without replacing
  feedback that is awaiting continuation.
- The Episode status owns the consumed step count and the task verdict.
  Over-budget execution still invalidates an otherwise successful backend
  result; success exactly at the limit remains valid.

When an already exhausted episode budget blocks an incoming tool call, the
terminal transition keeps its `tool_request` identity for Runtime binding. The
refusal does not dispatch the tool, consume another tool turn or simulator
action, or fabricate a `tool_response`. The existing budget termination reason
remains authoritative.

## Private evaluation outcomes

The model never sees the task verdict.

- **Model feedback** signals episode termination and whether another action is
  required. Its `environment_success` key is always `null`, including after
  native termination, budget exhaustion, and an accepted `finish` claim. There
  is no task-verdict query or native score. Identical public observations and
  step counts produce identical feedback when only the private verdict changes.
- **Authoritative outcome**: the three-valued success, reward, and termination
  reason stay in `EnvironmentTransition`, evaluator evidence, and
  operator-owned records. Masking model feedback does not change native success
  criteria, step accounting, or success-rate grading. Agent workspaces and
  memory inputs must use the public projection, never private transition or
  record payloads.
- **Calls after termination**: the external tool socket applies
  `project_termination_reason` to their errors. Robotics and its evaluation
  adapter always return `environment_terminated`, so a rejected observation
  query cannot reveal a native success/failure label. The original reason stays
  in operator records and terminal callbacks; no public switch disables this
  projection.
- **Errors**: raw tool errors, exception text, tracebacks, and state-capture
  errors stay private. Model feedback keeps fixed failure/rejection messages,
  validated execution counters, and `progress_uncertain`. Schema rejections
  echo only the submitted public arguments. Full tool responses stay in
  transition metadata and trajectory captures; internal failures also keep
  `internal_error` in private transition metadata and the failed event.

## VLA driver options

All four options are opt-in `driver.options` keys on a single-Agent method
that grants `vla_act` without `vla_review`. Each is recorded in method identity
only when set; without it, tool schemas, results, evidence, and identity are
unchanged.

| Option | Value | Effect |
| --- | --- | --- |
| `vla_action_receipts` | `true` | Adds step accounting, stop reason, and measured end-effector motion to `vla_act` results. |
| `min_vla_actions` | positive integer, at most `max_vla_actions` | Raises any smaller `vla_act` request to this floor. |
| `idle_fallback` | `{max_idle_turns, min_steps_per_turn}`, each a positive integer at most 1000 | Hands the episode to `vla_act` after consecutive idle Agent turns. |
| `vla_stall_policy` | `{window_replans, min_ee_motion_m}`; `window_replans` at most 50, `min_ee_motion_m` positive and at most 1.0 | Stops a `vla_act` call early when no arm moves. |

### Action receipts (`vla_action_receipts`)

When off, raw and public `vla_act` results are unchanged and `stop_reason`
appears only for a `stop_on_gripper_change` request. When on, a confirmed
`vla_act` segment's `tool.result` includes:

- the requested and effective action limits;
- the cumulative steps before and after execution (their difference equals
  `simulator_steps_executed`);
- the stop reason, one of: `episode_terminal`, a requested gripper command
  transition, `timeout` after partial execution, `step_limit` for a narrower
  environment allowance, or `action_limit` for the call's own cap;
- `measured_motion`, one row per arm (see below).

Each `measured_motion` row gives the arm, coordinate frame, and net
end-effector translation in metres between the two endpoint observations, plus
before/after gripper readings:

- Named arms report normalized gripper opening (0 closed, 1 open); legacy
  single-arm observations report finger joint positions in metres.
- Missing readings are `null`. Missing or incompatible arm pairs have no row.
  Endpoint positions of different lengths report a `null` `eef_delta_m`.
- An unreadable endpoint pair omits `measured_motion` without failing the
  executed segment.
- When the public receipt exceeds the feedback limit,
  `measured_motion_truncated` counts the omitted trailing rows; step counts and
  the stop reason remain.
- Net translation does not measure path length, object motion, or grasp
  success. A lost backend response keeps the existing `progress_uncertain`
  error without an inferred endpoint.

The environment still owns the task verdict.

### Minimum action floor (`min_vla_actions`)

A `vla_act` request below the floor is raised to it, and the result carries
`min_vla_actions`. With receipts enabled, `requested_max_actions` keeps the
Agent's request and `effective_max_actions` reports the raised limit.

### Idle fallback (`idle_fallback`)

An Agent turn that advanced the native Environment by fewer than
`min_steps_per_turn` steps counts as idle; any other turn resets the count.
After `max_idle_turns` consecutive idle turns, the harness runs `vla_act` with
the original instruction and `max_vla_actions` per chunk, through the same
Environment path, until one of:

- the Episode terminates (native terminal or step limit);
- the Episode deadline has passed (termination reason
  `idle_fallback_deadline`);
- a chunk advances no step (termination reason `idle_fallback_no_progress`).

Details:

- An in-flight prediction can finish after the deadline, but its actions are
  discarded.
- The Agent's triggering turn is returned as terminal, so no further Agent turn
  runs.
- Each chunk is an Environment turn and counts toward `max_turns` when one is
  configured.
- Episode evidence records `idle_fallback`: Agent turn index, steps at handoff,
  chunks, final steps, and stop.
- The same handoff also runs when an external Agent returns a final or
  truncated generation while the Episode is still live (for example, a final
  turn with no tool call) and before the deadline. Its audit records
  `trigger: agent_exit` with the Agent's exit reason, or `skipped: deadline`.

### Stall policy (`vla_stall_policy`)

Independent of `vla_action_receipts`. With this option, the `vla_act` result
always carries `stop_reason` and `chunk_motion`:

- the number of executed policy chunks;
- for the trailing chunks: each chunk's action count and, per arm, the net
  end-effector translation (metres) across the chunk, the last commanded
  gripper state at call start/end (`gripper_closed`), and the number of command
  changes inside the chunk.

When every arm stays within `min_ee_motion_m` of its window-start position for
`window_replans` consecutive re-predictions, the call stops early with stop
reason `no_motion`. Only proprioceptive positions and commands are used;
unknown positions or frame changes never trigger the stop.

## Direct arm control options

`driver.options.control_arm_limits` sets the per-call bounds of `control_arm` for a
run. It requires the `control_arm` grant and cannot be combined with `vla_review` or a
toolset. The tool's description and schema state the configured values, and the option
is recorded in method identity only when set; without it the tool's text, its checks
and the identity are unchanged.

| Key | Default | Meaning |
| --- | --- | --- |
| `max_steps` | `10` | Largest `steps` of one call |
| `max_distance_m` | `0.05` | Largest distance from the measured EEF position to the target |
| `max_rotation_rad` | `0.35` | Largest rotation from the measured EEF orientation to the target |

Widen them where one native step of the Backend covers more than a short control tick.
RoboPaint executes one straight move per step, so its recipe allows a target anywhere
on the table.

## Hand-in at `finish`

A Backend that scores only what the Agent hands in declares the semantic action
`episode.hand_in.v1` (`runtime.episode.HAND_IN_ACTION`) in `action_capabilities()`.
When the Agent calls `finish`, the claim is recorded as for every Backend and one
`RobotAction` of that kind is then executed: the Backend ends the episode and its
terminal status carries its verdict. The claim stays advisory and the verdict is not
shown to the Agent. Backends that do not declare the action are unaffected.

## Observation tools

`inspect_image` and `review_history` let the Agent look at public camera
frames again. They need no perception service or new model and use the same
public RGB artifact loader as other robotics observations.

### Granting the tools

Opt in through an evaluation Agent runtime's existing grants:

```yaml
runtimes:
  agent:
    options:
      tools: [vla_act, inspect_image, review_history]
```

This is a configuration fragment for a custom Agent runtime, not a complete
evaluation recipe. Runtime defaults remain `[vla_act, finish]`.

The ordinary robotics workflow filters these Environment-owned tools by the
task's grants before constructing the catalog. Direct Python compositions must
likewise pass a catalog that contains only authorized observation tools: the
provider bridge's allowlist cannot guard tools executed by the Environment.

### Inspect a view (`inspect_image`)

When either tool is granted, each observation message publishes an
episode-local `observation_id`. Pick an exact camera name from
`observation.visible_views`:

```json
{"observation_id": 0, "camera": "wrist_camera", "bbox": [0.25, 0.25, 0.75, 0.75]}
```

- Omit `bbox` to view the whole camera image.
- `bbox` uses normalized `[left, top, right, bottom]` coordinates in the
  **upright planner-visible image for that ID**. Bounds round outwards to
  pixels.
- Crops are resized to a 512-pixel long edge, preserving aspect ratio. This
  does not add sensor detail.
- Agent-selected boxes or detection results must refer to the same observation
  and coordinate system; raw detector pixel boxes are not interchangeable with
  normalized boxes.

### Review action boundaries (`review_history`)

Call `review_history` with `{}` to list retained IDs, then request images:

```json
{"observation_ids": [0, 1], "camera": "fixed_camera"}
```

- The result contains labeled images, absolute episode step counts, and
  preceding tool names. It does not infer progress or success.
- History keeps the latest 32 observations at distinct environment step counts
  (initial reset and post-action boundaries), not a video of intermediate
  steps.
- Each request selects at most four distinct IDs and one camera; stale IDs and
  missing cameras return errors.
- Read-only and rejected calls do not evict action history.
- Histories are episode-local and cleared on close. Artifact lifetime is owned
  by the run's artifact store; missing or expired artifacts produce visible
  tool errors.

### Behaviour and limits

- Both tools consume one tool turn and zero simulator actions.
- A successful image request replaces the automatic current-camera images
  **for that response** with the requested, labeled images. Current status and
  budgets still appear in the text feedback. Ordinary action responses keep
  showing current views.
- History listings and observation-tool errors return text only.
- Only the requested artifacts are loaded, so an expired current-camera frame
  cannot block review of an available older frame or turn an image error into
  episode failure.
- Images use the existing continuation-message path, which external runtime
  bridges also consume.
- No backend metadata, hidden object state, new camera render, or changed VLA
  input is introduced. Existing per-image and aggregate model content size
  limits apply. Image processing uses the existing Pillow dependency.

## Test coverage

Tests use constructed RGB fixtures and a deterministic backend to check
orientation, crop coordinates, history retention, grants, errors, cleanup, and
actual continuation images. They do not measure policy success-rate
improvements or certify a live GPU/model rollout.
