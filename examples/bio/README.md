# Apollo-Bio example

This directory is reserved for local inputs and outputs used by the current
STATE-backed gene-discovery demo. Generated data and model artifacts must stay
out of Git.

## Run the current demo

The demo requires a real Replogle STATE checkpoint, compatible basal-control
cells, and the prepared PerturbHD-derived task inputs described by the CLI:

```bash
python examples/bio/run_gene_discovery.py --help
```

Run at least five evolution rounds and write a `demo_run.json` manifest:

```bash
python examples/bio/run_gene_discovery.py \
  --state-model-dir /path/to/state-checkpoint \
  --perturbhd-parquet /path/to/perturbhd.parquet \
  --out runs/bio/gene-demo \
  --rounds 5
```

Then inspect the evidence trail in the read-only UI:

```bash
python examples/bio/run_ui.py --runs runs/bio
```

The Agent is granted only `state_predict` in the minimum demo. It must analyze
STATE evidence, emit a complete ranking, and revise that ranking from aggregate
validation feedback. Hidden measured responses are owned by the isolated
evaluator and never enter the Agent context.

This is a compatibility demo, not the final VC loop. `run_state_inference` runs
once on the bare-metal host before the Agent starts, and `state_predict` serves
the same precomputed effects to each proposal round. It also returns a
`response_manifest_artifact_id` and `predicted_cells_artifact_id`; later Bio
tools can accept the manifest ID and resolve the full predicted-cell H5AD
without asking the model for a host path. The Agent changes a ranking; it does
not yet select a new perturbation and trigger a new sandboxed VC response.

The example is the composition root: every proposal runs through the shared
`WorkflowExecutor`, while reusable evolution, STATE execution, evaluation, and
MCP contracts remain under `alphaapollo/common/`. A run where every external
proposal fails raises an error instead of publishing a locked seed as a result.

## Pathway tool model-call smoke

The experimental pathway slice can be exercised with one real model call:

```bash
python -m examples.bio.pathway_enrich_smoke \
  --out /tmp/apollo-bio-pathway-smoke \
  --model gpt-5.6-sol
```

The model receives only the ID of a preceding differential-expression artifact
and `top_n`; gene sets and analysis policy remain task-bound on the trusted side.
The command writes `model_result.json`, including the exact tool-call arguments
and final interpretation. Its input is a deliberately constructed gene-level DE
fixture, so this validates model/MCP/tool callability but is not captured VC
evidence and does not replace Ruiqiu's sandbox receipt or the full BIO-PR-21
acceptance trace.

```text
run_gene_discovery.py
→ prepare_gene_discovery_inputs
→ run_state_inference on host, once
→ load and cache gene-discovery evidence
→ WorkflowExecutor / ExternalAgentRuntime / Bio MCP state_predict
→ return cached effects to each ranking-proposal round
→ protected validation / evolution
→ demo_run.json
```

## Interpretation

The current 76-candidate compatibility-filtered run proves that the real model,
model/tool transport, five-round ranking loop, sandboxed aggregate evaluation,
rollback, provenance, and UI compose. It does not prove sandboxed VC or an
observation-driven perturbation loop, and it is not a PerturbHD leaderboard result. Formal G1
claims require the frozen official task units, checkpoint-leakage audit, pinned
evaluator reproduction, and registered baselines documented in
`docs/apollo-bio/plan.md`.
