# Experimental public robotics prompt layers

This default-off option implements the L0–L5 structure in the optimization plan.
Each enabled layer changes the method identity; it does not grant motion tools,
change action schemas or limits, alter success evaluation, reset an episode timer,
or enable Pi builtin filesystem tools, skills, or context-file discovery.

```yaml
driver:
  type: agent
  options:
    runtime: robot_agent
    system_prompt: "Original system prompt, preserved unless L0 is selected."
    prompt_layers:
      version: robotics-prompt-layers-v1
      levels: [L0, L1, L2, L3, L4, L5]
```

L4 additionally requires the explicit `read_robotics_skill` runtime tool grant.
Without that layer the grant is rejected, as is an L4 grant whose other tools
select no skill (it would publish an empty skill choice). This tool reads only named,
server-owned generic documents, consumes the ordinary call/time budget, and
executes zero simulator steps. It never accepts a path. Its catalog is limited
to skills relevant to the other granted tool families.

- L0 replaces the configured system text with a versioned generic decision loop
  and, with L4, an applicable skill directory. All action tools remain peers.
- L1 adds a robot card to the actual Environment initial message: public measured
  state, declared action layout/units, optional qualified control points, camera
  calibration and actual configured VLA execution facts. Undeclared frequency,
  workspace, bases, table height and metric gripper range remain `UNKNOWN`.
  A normalized opening is never relabeled as metres or a native command.
- L2 preserves the original task instruction and shows the actual step/call and
  original time budget. Optional public requirements must be operator-declared
  with exact task UID, instruction SHA256, text and source SHA256. The text must
  be an official RoboDojo Detail Description: its UTF-8 SHA256 must equal
  `source_sha256`, and that digest must be listed in
  `alphaapollo/domains/robotics/robodojo_requirements.py` (digests only, from
  <https://robodojo-benchmark.com/leaderboard/detail-description>, retrieved
  2026-11-16). Any other text is rejected at configuration time. The canonical
  text is `render_requirement(description, scoring)`: the verbatim description,
  then, if scoring bullets exist, `"\n\nScoring:\n"` and one `"- " + bullet`
  line per bullet joined by `"\n"`, with no trailing newline. Only the matching
  text is shown to the model; a missing match is `UNKNOWN`. Benchmark/task
  implementation code and private predicates are never consulted.
- L3 renders neutral tool descriptions and numeric bounds/defaults/choices from
  each run's final granted schema. Parameters and handlers stay unchanged. No
  simulation frequency or duration is inferred from a step count.
- L4 offers generic grasping, placing, recovery, VLA and locating documents on
  demand, according to the granted tool families. These are not learned or
  cross-episode memory, benchmark recipes, collision certificates or home routes.
- L5 appends public execution/budget feedback. Repeated identical requests with
  explicitly unverified measured targets can produce an advisory warning.
  A VLA chunk reaching its step limit alone does not establish lack of progress.
  Warnings never reject execution, and unknown task outcome stays unknown.

The controller owns the original wall deadline, measured from before reset.
The Agent option `driver.options.public_time_budget: true` exposes
`remaining_time_s`. Enabling prompt layers alone keeps the countdown private. Remaining time decreases through initialization,
recall, model queueing, tools and reads. A future diagnostic source that pauses
model time must explicitly bind its different clock semantics rather than reuse
this standard wall-clock declaration silently.

Layers can be selected independently for ablations; L4 has the explicit grant
requirement above. Omitting the option preserves the old model input, tool
schemas/descriptions and method identity. Prompt-only L0–L3, robot card, public
requirements, skills and receipt feedback are separate experimental changes;
none has an efficacy claim from CPU construction checks. A lifecycle appendix
alone is not the full layered condition. No study launch is part of this feature.

## Source composition and current limits

This candidate targets main `579a2a9f3cc8687ed82996b7ab39466c26867b6e`.
PR742 (`fa5a86369f56f48993a654ae38c80bdb4ba4cffe`) already provides
opt-in public robot facts with a different L0/L1/L2 naming scheme. The camera
and geometry projection boundaries here reuse its public allowlist semantics.
Do not enable two robot-card renderers without declaring that composition.

Future semantic-motion and backend-policy source combinations need their own
producer/consumer qualification: this main-only card does not yet render
semantic control-point axes, declared profiles, until criteria or scoped reset
home routes. An act-only grant does not currently qualify the grasp/place skill
directory; unsupported facts stay unknown rather than implying a capability.
Preferred forward direction is copied only from a qualified geometry contract.
Single-arm and mobile capability fixtures prove public projection, not native
Libero/RoboCasa runtime, reachability, collision freedom or task performance.

## Shared Workflow episodes

The same `driver.options.prompt_layers` option is supported for an explicit
public `workflow` graph. Its existing required `max_turns` remains the total
Environment call budget; runtime/role tool grants remain explicit. L0 prepends
the generic loop to each role while retaining that role's authored instructions.
The shared session passes the same layers, public task identity and original
wall deadline to its single Environment. Subsequent stages borrow its current
input, including the original robot card/task declarations and accumulated
advisory history. Refreshing an observation neither counts a request nor clears
that history; a fresh successful episode reset clears it. A satisfied public
motion criterion is not a repeated failure merely because its stop is a step
limit. None of these warnings reject a tool call or extend a budget.
