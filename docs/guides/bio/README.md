# Apollo-Bio

Apollo-Bio is a tool-using perturbation hit-discovery workflow. An agent calls Arc Institute STATE
virtual-cell inference, biological analysis, database/literature retrieval, and knowledge-graph
tools, synthesizes typed evidence artifacts, and produces candidate rankings that an isolated
benchmark grader evaluates.

To run it, start with the quickstart and environment setup in
[examples/bio/README.md](../../../examples/bio/README.md).

```text
reasoning model -> choose and call granted tools -> STATE + analysis/retrieval/KG artifacts
                -> synthesize evidence -> produce gene or drug ranking
                -> isolated protected evaluation -> aggregate metrics
```

Isolation guarantees:

- Every tool call passes through the shared `ToolSpec`, `ToolBridge`, and `BioToolSandbox`
  contracts.
- Large cellular-response matrices stay in the artifact store as content-addressed files. The
  model receives bounded evidence summaries and artifact IDs, never host paths.
- Protected labels and measured outcomes stay inside digest-pinned evaluator containers and never
  enter agent context.

## Scientific tasks

Task definitions, splits, labels, and metrics stay under external benchmark authority.

| Task | Description |
| --- | --- |
| **G1: Gene hit discovery** | CRISPRi perturbation hit discovery on [PerturbHD](https://github.com/snap-stanford/perturb-hd) across K562, RPE1, HepG2, and Jurkat, scored with Recall@Budget and Recall@FDR. Uses public Replogle STATE checkpoints and optional analysis/retrieval tools. |
| **D1: Drug perturbation reliability and hit discovery** | Query-conditioned compound-dose ranking using public [Tahoe](https://huggingface.co/collections/arcinstitute/state) virtual-cell predictions and sandboxed RDKit chemistry tools. |

Scope limits:

- STATE inference covers only perturbations supported by public Arc Institute
  [STATE checkpoints](https://huggingface.co/collections/arcinstitute/state): Replogle gene
  perturbations and Tahoe compound-dose conditions.
- Natural language is used for hypotheses and rationale.
- Arbitrary SMILES generation, combinations, and STATE weight fine-tuning are out of scope.

## Documentation index

| Document | Scope |
| --- | --- |
| [examples/bio/README.md](../../../examples/bio/README.md) | Quickstart, environment setup, primary run configs, container builds, and sub-experiments |
| [design.md](design.md) | System architecture, trust boundaries, evolution contracts, and benchmark gates |
| [perturbhd-and-state.md](perturbhd-and-state.md) | Canonical PerturbHD freeze, STATE checkpoint eligibility, resident GPU runtime, and research rounds |
| [tool-catalog.md](tool-catalog.md) | Model-visible Bio tools, upstream survey, readiness, `bio_kg_query` / GraphRAG, and Tahoe drug-perturbation tools |
| [eval_setting.md](../../domains/bio/eval_setting.md) | Runnable Bio profiles, Dev10 and full-test evaluation sets, and shared protocol settings |

Related repository references:

- [Installation guide](../../INSTALL.md)
- [Canonical package layout](../../architecture/layout.md)
- [External evaluation artifacts](../../domains/bio/artifacts/README.md)

## Package layout

```text
alphaapollo/configs/domains/bio/  # Experiment profiles, STATE bindings, prompts, grader recipe
alphaapollo/domains/bio/          # Bio environment, STATE runtime, evolution, and scientific tools
examples/bio/                     # Runnable launchers, configs, container builders, and sub-studies
examples/basic/replay/            # Shared read-only replay adapters and UI
```

Task preparation and grading live in the separately installed AlphaDiana package (see the
[installation guide](../../INSTALL.md)):

```text
alphadiana/data_preprocess/bio/   # PerturbHD / drug task preparation and snapshot builders
alphadiana/scorer/bio/            # Protected aggregate-only grader and evaluator sandbox
```

`examples/bio/run_ui.py` is a thin entry point that delegates to
`examples.basic.replay.ui.app`; replay rendering and serving live in `examples/basic/replay/`.
