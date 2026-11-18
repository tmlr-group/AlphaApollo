# RoboDojo P0 development conditions

These opt-in recipes implement a small, controlled starting point for
[the harness plan](../../docs/domains/robotics/plans/robotics-harness-optimization-plan.md)
and #676. They select one **group-0 development scene**, T5 / layout 0.
They do not run the ten-episode group-1 Fast Subset or establish M2.

| Recipe under `configs/runs/` | Changed variable |
| --- | --- |
| `robodojo_p0_c0_vla.yaml` | Pi with `vla_act` as its only tool |
| `robodojo_p0_c1_default.yaml` | Add the existing default tools; retain the C0 prompt |
| `robodojo_p0_c2a_l0.yaml` | Change only L0 text from C1 |

The P0 C0 entry is a **Pi-mediated `vla_act`-only tool ablation**. Pi still
chooses segment lengths and consumes model time. It is distinct from the direct
VLA controller in `configs/runs/robodojo_pi05_direct.yaml`. Retain that direct,
native-horizon VLA-only reference for primary harness gains; use the Pi control
to isolate the effect of adding tools. Report both when their outcomes differ.

C0/C1 retain the planner text from the Claude Code recipe at main `0e654075`.
The runtime is explicitly Pi/Qwen, so results must not be attributed to Claude
or substituted for a historical scoreboard row. C2a gives tools equal standing,
asks the planner to judge measured progress, and discourages interrupting an
ongoing grasp. It changes no tool descriptions, schemas, limits, receipts,
observations or execution. It is **only the L0 component of C2**: robot cards,
public task requirements, generated tool descriptions and skills remain future
conditions. The historical [LIBERO C2 prompt](C2_VLA_FIRST.md) is a separate
experiment with different tools and assumptions.

## Operator configuration

First provision the separate RoboDojo simulator/policy environments and frozen
group-0 dataset using [ROBODOJO.md](ROBODOJO.md). Reuse an existing verified
Pi **0.85.1** installation. Set the same dataset, checkpoint, GPU allocation and
output/artifact locations for matched conditions, with fresh output directories.

Create an isolated `PI_CODING_AGENT_DIR` **outside the agent workspace**. Copy
`configs/pi/p0-settings.json` there as `settings.json`, and
`configs/pi/p0-models.template.json` as `models.json`. Replace only the template's
base URL with the authorized model endpoint; retain the API key environment
reference. Supply `OPENAI_API_KEY` in the caller environment. Do not put keys in
YAML, task text or the agent workspace. Set `ALPHAAPOLLO_EPISODE_SESSION_ID` to
a unique value for this episode and retain it for its entire conversation.

The templates declare image input and the Qwen model alias. Verify the actual
weights, backend, context, images, tools and reasoning handling before evaluation.
`ALPHAAPOLLO_AGENT_MODEL`, `ALPHAAPOLLO_PI_PROVIDER` and `ALPHAAPOLLO_PI_CLI` can
select a separately recorded, verified model/provider/CLI. A model substitution
is a different experiment. Pi's zero default cost rates are placeholders, not
billing evidence.

Create `ALPHAAPOLLO_PI_AUDIT_DIR` as an existing private directory (mode 0700).
Keep provider audit records outside the agent workspace. The runtime disables
native tools and discovery and exposes only the declared robotics tools.
The templates follow the [shared settings](../../docs/domains/shared_setting.md):
compaction reserves 16,384 tokens and keeps 20,000 recent tokens, with at most
three transient retries and zero SDK retries. The run requests `medium`,
temperature 1, top-p 0.95, generation seed 0, four image-bearing messages and a
131,072-token context (`context_limit` and the model's `contextWindow`). Output
tokens come from the remaining context. Verify
the actual request parameters and tokenizer acknowledgements in the audit.

With those prerequisites set, run one condition:

```sh
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_p0_c0_vla.yaml
```

Each episode retains the native step horizon, the profile's VLA prediction and
replan settings, a 50-action `vla_act` ceiling, and a 6,000-second episode clock
including initialization, model queueing, retries, tools and compaction. Budget
exhaustion is a failure; these recipes add no episode reruns or excluded time.
Use a new frozen configuration and run ID for every declared batch or repetition.

## Model-input privacy gate

Before claiming a protocol-compliant evaluation, audit the actual provider
messages, including Pi's system prompt and terminal continuations. Legacy
Environment feedback exposed native verdicts and raw errors; Pi also appended
the host working directory to caller system text. The isolation fixes are
tracked in [#728](https://github.com/tmlr-group/AlphaApollo/pull/728) and
[#729](https://github.com/tmlr-group/AlphaApollo/pull/729).

Verify that the integrated candidate includes those boundaries and that its
actual requests contain no native scores/verdicts, private host paths or raw
tracebacks. Until that gate passes, keep invocations as diagnostic evidence;
do not treat successful wiring or native task outcomes as compliant research
acceptance. Private operator audits must remain outside the agent workspace.

## Evidence and extension boundaries

Record code/dependency SHAs, actual loaded model/checkpoint identities, resolved
configuration, scene/seed manifest, prompt hashes, permissions, run ID, timings,
usage, failures and replay evidence. Compare native success and each task's
native score, with broken/rescued pairs against C0. Missing or invalid outcomes
remain visible; process measures and partial scores do not establish M2.

Keep the shipped one-scene scope for a wiring check. Before a larger batch,
freeze the complete manifest and regression rule and reconcile native layout
stream/reset semantics, independent episode state, seeds and service ownership.
These files do not provide an Agent scheduler or shared VLA service. Parallel
runs need distinct simulator ports, workspaces, outputs and stable per-episode
conversation IDs, a qualified shared VLA with isolated sessions, and a joint
capacity test. A multi-episode invocation must not reuse one static conversation
header across episodes. Do not infer a concurrency limit from this diagnostic
recipe's `concurrency: 1`, or use it to bypass the capacity test for ten Fast
episodes. Group 1 is for frozen stage candidates; group 2 remains reserved.
