# Apollo-Bio

Apollo-Bio is a tool-using perturbation hit-discovery workflow. An agent calls Arc Institute STATE virtual-cell inference, biological analysis, database/literature retrieval, and knowledge-graph tools, synthesizes typed evidence artifacts, and produces candidate rankings evaluated against an isolated benchmark grader.

```text
reasoning model -> choose and call granted tools -> STATE + analysis/retrieval/KG artifacts
                -> synthesize evidence -> produce gene or drug ranking
                -> isolated protected evaluation -> aggregate metrics
```

Every tool call passes through the shared `ToolSpec`, `ToolBridge`, and `BioToolSandbox` contracts. Large cellular-response matrices stay in the artifact store as content-addressed files; the model receives bounded evidence summaries and artifact IDs rather than host paths. Protected labels and measured outcomes remain isolated inside digest-pinned evaluator containers and never enter agent context.

## Scientific tasks

Apollo-Bio keeps task definitions, splits, labels, and metrics under external benchmark authority:

- **G1 (Gene hit discovery)**: CRISPRi perturbation hit discovery on [PerturbHD](https://github.com/snap-stanford/perturb-hd) across K562, RPE1, HepG2, and Jurkat using Recall@Budget and Recall@FDR, with public Replogle STATE checkpoints and optional analysis/retrieval tools.
- **D1 (Drug perturbation reliability and hit discovery)**: Query-conditioned compound-dose ranking using public [Tahoe](https://huggingface.co/collections/arcinstitute/state) virtual-cell predictions and sandboxed RDKit chemistry tools.

Only perturbations supported by public Arc Institute [STATE checkpoints](https://huggingface.co/collections/arcinstitute/state) (Replogle gene perturbations, Tahoe compound-dose conditions) are in scope for STATE inference. Natural language is used for hypotheses and rationale; arbitrary SMILES generation, combinations, and STATE weight fine-tuning are outside current scope.

## Documentation index

| Document | Scope |
| --- | --- |
| [design.md](design.md) | System architecture, trust boundaries, evolution contracts, and benchmark gates |
| [tool-catalog.md](tool-catalog.md) | Model-visible Bio tools, upstream capability survey, execution classes, and readiness |
| [perturbhd.md](perturbhd.md) | Canonical PerturbHD reconstruction, Ready freeze contract, trust boundaries, and commands |
| [state-eligibility.md](state-eligibility.md) | Offline STATE checkpoint vs. PerturbHD compatibility and leakage audit |
| [state-resident-runtime.md](state-resident-runtime.md) | Resident GPU worker execution, CUDA Graph mode, memory guards, and runtime benchmark |
| [research-protocol.md](research-protocol.md) | Evidence-checked multi-round STATE hypothesis, allocation, and interpretation protocol |
| [knowledge-graphs.md](knowledge-graphs.md) | Task-bound `bio_kg_query`, MCP wiring, and GraphRAG / RRS path ranking |
| [drug-perturbation.md](drug-perturbation.md) | Tahoe compound-dose failure retrieval task, sandboxed RDKit tools, and smoke tests |
| [eval_setting.md](../../domains/bio/eval_setting.md) | Runnable Bio profiles, Dev10 and full-test evaluation sets, and shared protocol settings |
| [examples/bio/README.md](../../../examples/bio/README.md) | Quickstart, source installation, primary run configs, container builds, and sub-experiments |

Related repository references:

- [Installation guide](../../INSTALL.md) and [approved package combinations](../environments/package-combinations.md)
- [Canonical package layout](../../architecture/layout.md)
- [External evaluation artifacts](../../domains/bio/artifacts/README.md) and [reference manifests](../../domains/bio/references/README.md)

## Package layout

```text
alphadiana/data_preprocess/bio/   # PerturbHD / drug task preparation and snapshot builders
alphadiana/scorer/bio/            # Protected aggregate-only grader and evaluator sandbox
alphaapollo/configs/domains/bio/  # Experiment profiles, STATE bindings, prompts, grader recipe
alphaapollo/domains/bio/          # Bio environment, STATE runtime, evolution, and scientific tools
examples/bio/                     # Runnable launchers, configs, container builders, and sub-studies
examples/basic/replay/            # Shared read-only replay adapters and UI
```

The historical `examples/bio/run_ui.py` entry point delegates to `examples.basic.replay.ui.app`; replay rendering and serving live in `examples/basic/replay/`.
