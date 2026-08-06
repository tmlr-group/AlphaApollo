# Text optimization real-endpoint evidence

This directory contains non-secret, checked-in records for the bounded GEPA
and SkillOpt AIME runs cited by the PR. The production task evaluator exercised
here is single-turn, text-only, and no-tool. Each task call still runs through
`AgentRuntime.run(AgentTask)` and persists a Common trajectory before scoring.

The resolved configs use the same five AIME 2024 rows for training and
validation on purpose: these are integration/effect demonstrations, not
held-out generalization measurements. A result is scoreable only when the
runtime terminates `final` and the complete persisted session survives
`TrajectoryQuery(exclude_contaminated=True)` unchanged.

From the repository root, run either backend with:

```bash
python -m alphaapollo.workflows.text_opt \
  --config docs/evidence/text_opt/gepa_aime5.yaml \
  --out text_opt_runs/evidence/gepa/result.json \
  --workdir text_opt_runs/evidence/gepa/runtime

python -m alphaapollo.workflows.text_opt \
  --config docs/evidence/text_opt/skillopt_aime5.yaml \
  --out text_opt_runs/evidence/skillopt/result.json \
  --workdir text_opt_runs/evidence/skillopt/runtime
```

The endpoint URL is the loopback address used on the evidence host. No API
credential is committed. The `*.resolved.yaml` launch records preserve every
resolved setting from the cited runs while replacing only the credential with
`REDACTED`; substitute the endpoint credential before replaying them. The
shorter configs use `api_key: EMPTY` and are directly runnable against an
unauthenticated local vLLM server.

The accompanying `*_result.json` records are bound to an exact Git commit.
They contain per-example termination and fitness summaries, aggregate call
counts, prompts, and SHA-256 references to the retained raw results/trajectory
bundle without checking model outputs or credentials into Git. The retained
raw artifacts are needed to independently recompute the hashes; the checked-in
records are sufficient to audit the resolved non-secret settings and reported
sample outcomes.
