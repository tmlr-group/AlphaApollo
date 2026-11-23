# Reproducible comparison exports

Run `python comparison.py CONFIG NEW_DIRECTORY` (requires matplotlib), or add
`--no-plot` for JSON/CSV/Markdown only. Existing output directories are refused.

Configuration fields:

- `methods`, `tasks`, `seeds`, `rounds`: explicit grid and expected coverage;
- `sources`: entries with `method`, `path`, `tasks`. Dictionary-shaped snapshots
  also require `chains: [{"key": "pi-s0", "task": "TASK", "seed": 0}]`;
- `reference_tasks`: tasks using each archived workload's reference latency;
- `baseline_snapshot`: complete, correct FlashInfer baseline for other tasks;
- `protocol_note`: required disclosure of denominator, timing, numerical
  tolerances, GPU/software environment differences, inference budgets and audit
  status. Method display names must distinguish different protocols.

Each curve is the historical best **correct model-generated** speedup. Values
below one are retained. Before any correct candidate there is no incumbent;
failed completed rounds do not improve it. Missing rounds are not drawn or
invented. An entirely missing seed makes the table cell pending. A seed with
completed rounds but no correct candidate contributes zero. Table cells give
mean ± sample standard deviation across seed bests and their maximum. Partial
cells disclose completed rounds per seed and are not a final ranking.

The denominator must match the candidate workload UUID set exactly. Input
snapshots require candidate SHA256, explicit validity, unique seed/round
identities, and contiguous completed rounds. `provenance.json` hashes all input
snapshots and preserves the selection configuration. This is an exporter of
recorded evidence, not a correctness verifier or an equal-budget experiment.
