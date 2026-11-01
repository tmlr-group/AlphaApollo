# Verifier-guided robotic recovery experiment

This diagnostic compares an Agent that revises its own actions with the same
Agent receiving an independent verifier diagnosis. A diagnosis must change a
concrete, executable recovery plan to affect robot behavior. The experiment does
not change Direct VLA or the single-node Agent default.

## Execution contract

Both arms use one shared Workflow episode and the same actor roles:

1. The planner proposes the first bounded phase.
2. The executor applies zero to two grounded `control_arm` corrections, resumes
   `vla_act` once with the original instruction, then uses `finish` to end its stage.
3. In the independent-review arm, the verifier diagnoses the observed effects.
4. The reviser produces the next executable plan. Without an independent
   verifier, it performs this diagnosis itself from the same public evidence.
5. The executor applies the plan and the next phase supplies fresh evidence.

Only the executor has tools: `control_arm`, `vla_act`, and `finish`. The planner,
reviser, and verifier have none. Runtime-level grants must remain empty because
they are merged into every role using that runtime. The reviser returns a JSON
object as text with `diagnosis`, `corrections`, and `continuation`; each correction
names `control_arm`, supplies concrete schema-valid `arguments`, and gives an
`expected_observation`. These plans are consumed by the executor prompt, not by
a new scheduler or automatic JSON-to-action dispatcher.

For LIBERO's single arm, the arguments are absolute `position` in meters,
`quaternion_xyzw`, `gripper_closed`, `steps`, `episode_steps_used`, and `reason`.
The tool enforces targets within 0.05 m and 0.35 radians of measured EEF pose,
1–10 native steps per call, and a current step counter. An intended target is
not proof the robot reached it. The executor compares measured pose and images
after each call, refreshes the step counter, and skips stale or unsupported
subsequent targets. When a second correction depends on an unknown first result,
prefer a single correction and replan from fresh evidence in the next phase.

Zero to two corrections, one VLA call, and one tool call per response are prompt
policies. The ordinary tools validate their own arguments and the controller
enforces budgets; these presets do not enforce a new experiment-specific action
sequence. Record actual compliance, rejected calls, and whether a diagnosis was
adopted rather than assuming a plan was executed. Do not silently repair a plan
or relabel a noncompliant phase as compliant.

The independent reviewer receives current public observations and bounded public
execution history. Execution facts include requested arguments, disposition,
measured counters, and returned observations. Model audits and hypotheses remain
explicitly unverified. No private task predicates, object-state queries, reset,
or prior-episode memory are available. A diagnosis describes evidence,
uncertainty, a bounded correction, and its expected visible effect; the reviser
must turn useful feedback into actual tool arguments.

## Ending an episode

There is no model soft stop in these presets. Both graphs route every review
outcome to revision while the episode is live. `stop_review: true` retains the
robotics controller check and preserves raw model feedback/details as unverified
hypotheses for revision. A visual success claim, an actor's claim of exhausted
budget, low expected success, or an `unrecoverable` diagnosis cannot establish
success or stop this loop. The controller owns environment termination and the
physical action budget. `finish` ends only the current executor stage.

The following limits are distinct:

| Limit | Matched diagnostic setting | Meaning |
| --- | --- | --- |
| Physical horizon | 1220 native actions | All VLA and recovery actions share this budget; 10 settling actions are excluded. |
| VLA call cap | 100 actions | One requested VLA chunk; the remaining episode budget may shorten it. |
| Recovery call cap | 1–10 native steps | Existing `control_arm` contract, with up to two calls per phase requested by the prompt. |
| Per-stage runtime | 6 turns | Allows two corrections, VLA, finish, and bounded handling of rejected calls. |
| Shared Environment budget | 200 turns | Whole episode, including text/finish submissions and verifier submissions. |
| Workflow revision edge | 100 traversals | Last graph safeguard, not a physical budget or evidence of success. |

Even a noncompliant executor that calls only finish needs one Environment turn,
and the reviser needs another. Traversing 100 revision edges therefore needs
at least 200 turns, plus the initial planner/executor and graph-summary turns:
the self-revision fallback requires at least 203 turns. The shared 200-turn
limit stops first regardless of VLA compliance. Independent review only adds
turns, so the same limit protects both arms.
This bound does not guarantee consumption of all physical actions: invalid calls,
empty phases, transport errors, and runtime limits must be reported separately.
Do not raise the total turn limit past the graph safeguard without also
reconsidering the graph bound. The graph's `budget_summary` output identifies
an iteration limit and an incomplete physical experiment; it does not certify a
normal terminal task result. A method-budget stop before physical termination
must be reported as method-limited, not pooled with ordinary horizon failures.

## Matched run configuration

The packaged presets are `robotics/preset@workflow: plan_execute_review` and
`robotics/preset@workflow: plan_execute_self_revise`. The concrete paired examples
are [the independent-review run](../../examples/robotics/configs/runs/libero_openpi_pi05_workflow.yaml)
and [the self-revision run](../../examples/robotics/configs/runs/libero_openpi_pi05_self_revise.yaml).
They use the same actor resource, sampling, stage limit, action cap, and total
Environment-turn limit. The independent-review binding is:

```yaml
verifiers:
  phase_reviewer:
    type: agent
    options:
      runtime: robot_agent
      stop_review: true
```

The self-revision arm uses `verifiers: {}`. An independent invocation can use the
same model/runtime recipe; independence here means a separate diagnostic role,
not necessarily a different model. Keep actor model and sampling identical
across arms. Report the additional verifier calls, tokens, and latency separately:
equal tools and physical budget do not mean equal compute cost. If compute-matched
causal attribution is needed, predeclare a third arm with equivalent additional
self-review computation instead of presenting this two-arm test as compute-equal.

For the LIBERO-Pro H1220 pilot, derive both run files from the same resolved
configuration. Select `/robotics/profiles@evaluation_profile: liberopro_native_v1`
and apply these common overrides in each run:

```yaml
evaluation_profile:
  profile_id: liberopro_spatial_recovery_h1220_v1
  authority_revision: alphaapollo_recovery_diagnostic_v1
  suites:
    - name: libero_spatial_task
      task_count: 10
      policy_horizon: 1220
    - name: libero_spatial_swap
      task_count: 10
      policy_horizon: 1220
  rollouts_per_task: 1

runtimes:
  robot_agent:
    options:
      tools: []
      max_turns: 6
      sampling:
        temperature: 0.0
        top_p: 1.0
        max_tokens: 2048
        seed: 7
        provider_options:
          extra_body:
            chat_template_kwargs:
              enable_thinking: false
      backend:
        options:
          max_retries: 0

driver:
  type: agent
  options:
    max_turns: 200
    max_vla_actions: 100

execution:
  scope: diagnostic
  concurrency: 1
  resume: false
  coverage:
    suites: [libero_spatial_task, libero_spatial_swap]
    # The prepared dataset must contain only task indices 0-3 from each suite.
    tasks: all
    rollouts: [0]
```

This is a composition fragment; retain the dataset, deployment, environment,
output, endpoint, model, and run ID fields of the concrete example. Use a unique
run ID/output directory for each arm. The thinking option is specific to a
compatible Qwen serving configuration; validate the resolved request against the
selected provider and record it. The benchmark profile retains NumPy/reset seed
7, 256×256 cameras, 10 settling steps, prediction horizon 10, and replanning every
5 actions. Verify and record the actual initial-state asset/index 0 for every
case; the native profile uses a seeded task stream, so a rollout label alone is
not proof of the selected asset index. Do not rename this extended-horizon
profile to the reserved native profile or report H1220 as the native Spatial
benchmark horizon (220).

Pin and record the same code, Pro task/assets manifest, model weights, policy
checkpoint, serving options, and effective profile in both arms. Use fresh
Agent/history state for every episode and no memory. The initial policy RNG
state must be reset equivalently; if using a fresh policy process per episode,
keep that practice in both arms and do not insert warm-up inference in only one.
The deployment recipe does not itself guarantee a per-episode RNG reset, so
record and verify how the launcher supplies it. Never assume equal seeds imply
identical realized action prefixes.

Prepare and freeze a dataset containing only task indices 0, 1, 2, and 3 from
each of the two suites, then run all eight cases in both arms (16 episodes).
`coverage.tasks` accepts prepared task UID strings, not numeric indices. If
using a larger dataset instead, replace `tasks: all` with the eight exact task
UIDs from its manifest and verify that the planned coverage is eight cases. The first task in
each suite can form a four-episode infrastructure smoke batch, followed by the
remaining 12 with unchanged settings. Failed infrastructure attempts remain
separate and any retry policy is fixed before reading outcomes. A later larger
study should predeclare additional initial states and preserve all cases rather
than selecting only failures from this pilot.

Recovery actions consume the same H1220 physical budget as VLA actions. Thus
review checkpoints follow executed phases, not a guaranteed 100-action grid:
a phase may include correction steps, and the last VLA chunk may be shortened.
Record actual counters at each diagnosis and do not compare reviews merely by
ordinal index.

## Evidence and interpretation

For every planned episode retain its validity/termination category, oracle
outcome, physical action count, method-turn count, actual tool arguments and
returns, raw diagnosis, revised plan, expected/observed changes, and model cost.
Keep actor and verifier calls/tokens/time separate, including failed requests.
Preserve public images and action evidence needed to audit the causal chain:
diagnosis → concrete revised arguments → executed correction → observed effect
→ subsequent diagnosis. Missing evidence and parse/transport errors are not
ordinary task failures or zero cost.

Report success rates and method-limited/invalid counts by arm and by case, plus
correction usage, rejection/compliance rates, and whether expected effects were
observed. Successful recovery is established by the environment oracle, not
by a reviewer `pass` or a plan describing success. An improvement in this small
pilot is preliminary; a lack of improvement may reflect unhelpful diagnoses,
non-executable revisions, ignored plans, or policy continuation undoing a repair.
Separate those mechanisms using the recorded chain before changing prompts.

Compare action prefixes before attributing action differences to the independent
diagnosis. If paths already diverge, fewer actions or an earlier stop is not a
measured saving on the same physical trace. Extra verifier cost is observed
cost; hypothetical omitted actions and wall-clock savings are different claims.
This document specifies the new recovery experiment; it does not report a new
real-model or simulator run.
