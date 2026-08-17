# Apollo-Bio architecture

Apollo-Bio follows the same ownership pattern as the Robotics workflows: data
preparation, domain execution, tools, workflow composition, and runnable
examples live in separate layers. `workflows/bio/` owns only the scientific
Agent loop and its presentation.

## Module map

```text
alphaapollo/
├── data_preprocess/
│   └── bio/
│       ├── __init__.py
│       ├── task_package.py              # Frozen public index and STATE compatibility.
│       └── prepare_gene_discovery.py     # Real Replogle/PerturbHD preparation.
├── common/
│   ├── environment/
│   │   └── bio/
│   │       ├── __init__.py
│   │       └── environment.py            # Tool grants and DefaultEnvironment binding.
│   └── execution/
│       ├── bio/
│       │   ├── __init__.py
│       │   ├── schemas.py                # CandidateKey shared execution schema.
│       │   └── evaluation/
│       │       ├── __init__.py            # Supported evaluator import surface.
│       │       ├── models.py             # Exact-index ranking submissions.
│       │       ├── metrics.py            # PerturbHD aggregate metrics.
│       │       ├── sandbox.py            # One-way Podman evaluator runner.
│       │       ├── validator.py          # Proposal-to-ranking validation adapter.
│       │       ├── ledger.py             # Validation budget and test-once claim.
│       │       └── bundle.py             # Atomic initial/final/control evaluation.
│       └── tools/
│           └── bio/
│               ├── __init__.py
│               └── scientific.py         # STATE ToolSpecs and typed executor.
├── reasoning/
│   └── runtime/                           # Generic AgentRuntime implementations.
└── workflows/
    └── bio/
        ├── __init__.py                    # Workflow package boundary.
        ├── agent.py                       # External-Agent proposal composition.
        ├── tool_bridge.py                 # Bio MCP stdio composition.
        ├── evolution.py                   # Immutable revisions and accepted head.
        ├── strategy_evaluation.py         # Strategy → scientific tool chain.
        ├── gene_discovery.py              # Five-round task composition.
        └── ui/
            ├── __init__.py                # Lazy UI import surface.
            ├── run_view.py                # demo_run.json → stable view model.
            ├── discovery_view.py          # Evolution projection.
            ├── components.py              # Read-only HTML components.
            ├── app.py                     # HTTP server composition.
            └── state.py                   # Root-constrained run selection.

examples/bio/
├── README.md
├── run_gene_discovery.py                  # Real model/data demo entrypoint.
└── run_ui.py                              # Evidence UI entrypoint.
```

## Dependency direction

```text
data_preprocess/bio ───────────────┐
                                  v
common/execution/bio + tools/bio → workflows/bio → examples/bio
              common/environment/bio ────────┘
reasoning/runtime ────────────────────────────┘
```

- `common/` never imports `workflows/` or `reasoning/`.
- Data preparation may depend on public execution schemas, but never on Agent or
  UI code.
- Protected labels belong only to trusted preparation and
  `common/execution/bio/evaluation/`; they never enter tools, Agent prompts,
  evolution state, artifacts granted to the Agent, or UI projections.
- `workflows/bio/` composes existing contracts. It does not define a second
  ToolSpec, evaluator, task package, or Agent runtime.
- `examples/bio/` contains operator-facing entrypoints, not reusable logic.

The current execution path is:

```text
prepare frozen task
→ start ExternalAgentRuntime with Bio MCP grant
→ call STATE and store typed evidence
→ emit a complete RankingStrategy
→ validate in the protected evaluator
→ accept or roll back the revision
→ render demo_run.json
```
