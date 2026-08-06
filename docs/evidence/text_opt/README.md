# Text optimization real-endpoint evidence

This directory contains non-secret, checked-in records for bounded TextGrad,
GEPA, and SkillOpt AIME runs at code/config commit
`1fcb4f3701acd5a971cd718717b50c0c41e0ae7d`. The production task evaluator
exercised here is single-turn, text-only, and no-tool. Each task call still runs
through `AgentRuntime.run(AgentTask)` and persists a Common trajectory before
scoring.

The resolved configs use the same five AIME 2024 rows for training and
validation on purpose: these are integration/effect demonstrations, not
held-out generalization measurements. A result is scoreable only when the
runtime terminates `final` and the complete persisted session survives
`TrajectoryQuery(exclude_contaminated=True)` unchanged.

The observed validation changes were:

| Backend | Official dependency | Seed | Optimized | Trajectories |
| --- | --- | ---: | ---: | ---: |
| TextGrad | 0.1.8 | 0.0 | 0.8 | 12 |
| GEPA | 0.1.3 | 0.0 | 1.0 | 14 |
| SkillOpt | 0.2.0 at `e4ea6a6771e797ef820cdd8bfea64c57e0481065` | 0.0 | 1.0 | 12 |

From the repository root, run each backend with its official dependency source
on `PYTHONPATH`:

```bash
python -m alphaapollo.workflows.text_opt \
  --config docs/evidence/text_opt/textgrad_aime5.resolved.yaml \
  --out text_opt_runs/evidence/textgrad/result.json \
  --workdir text_opt_runs/evidence/textgrad/runtime

python -m alphaapollo.workflows.text_opt \
  --config docs/evidence/text_opt/gepa_aime5.resolved.yaml \
  --out text_opt_runs/evidence/gepa/result.json \
  --workdir text_opt_runs/evidence/gepa/runtime

python -m alphaapollo.workflows.text_opt \
  --config docs/evidence/text_opt/skillopt_aime5.resolved.yaml \
  --out text_opt_runs/evidence/skillopt/result.json \
  --workdir text_opt_runs/evidence/skillopt/runtime
```

The `*.resolved.yaml` files are the exact launch configs used against the
unauthenticated loopback vLLM endpoint; no credential or environment expansion
was involved. The server exposed Qwen3.5-27B with a 262,144-token model context.

The accompanying `*_result.json` records are bound to an exact Git commit.
They contain per-example termination and fitness summaries, aggregate call
counts, prompts, and SHA-256 references to the retained raw results and
trajectory bundles without checking model outputs into Git. The records also
confirm that every persisted event and referenced artifact survived the Common
`exclude_contaminated=True` filter. The retained raw artifacts are needed to
independently recompute the hashes; the checked-in records are sufficient to
audit the resolved settings and reported sample outcomes.
