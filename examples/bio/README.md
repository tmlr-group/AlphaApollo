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

## Interpretation

The current 76-candidate compatibility-filtered run proves that the real model,
five-round control loop, sandboxed aggregate evaluation, rollback, provenance,
and UI compose end to end. It is not a PerturbHD leaderboard result. Formal G1
claims require the frozen official task units, checkpoint-leakage audit, pinned
evaluator reproduction, and registered baselines documented in
`docs/apollo-bio/plan.md`.
