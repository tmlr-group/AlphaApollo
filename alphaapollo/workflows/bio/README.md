# Apollo-Bio package

Apollo-Bio owns task-specific composition for STATE-backed gene and drug hit
discovery. Generic Agent sessions, tool contracts, environments, artifacts,
sandboxes, and trajectory primitives remain in their existing AlphaApollo
packages.

## Module map

```text
bio/
├── task_package.py          # Frozen public candidate index and STATE compatibility.
├── scientific_tools.py      # Bio ToolSpecs, typed artifacts, grants, and adapters.
├── external_bridge.py       # Runtime-local Bio tools exposed over MCP stdio.
├── agent_runtime.py         # External-Agent ranking-proposal composition.
├── evolve.py                # Immutable ranking revisions and accepted-head decisions.
├── state_evolve_client.py   # Strategy evaluation through the granted scientific tools.
├── gene_demo.py             # Reproducible real-STATE gene-demo composition.
├── evaluation/              # Protected exact-index metrics, sandbox, and test-once ledger.
├── ui/
│   ├── run_view.py          # Stable manifest dispatcher; refuses ambiguous directories.
│   ├── discovery_view.py    # Current ranking-evolution manifest projection.
│   ├── legacy_view.py       # Historical response-scoring summary projection.
│   ├── components.py        # Read-only HTML rendering.
│   ├── app.py               # HTTP composition and lifecycle.
│   └── state.py             # Run selection constrained to the configured root.
├── legacy/                  # Superseded single-candidate response-scoring prototype.
│   ├── task.py
│   ├── vc.py
│   ├── score.py
│   └── loop.py
├── task.py                  # Compatibility facade over legacy/task.py.
├── vc.py                    # Compatibility facade over legacy/vc.py.
├── score.py                 # Compatibility facade over legacy/score.py.
└── loop.py                  # Compatibility facade over legacy/loop.py.
```

## Canonical dependency paths

Current discovery:

```text
TaskPackage
→ ExternalAgentRuntime + Bio MCP
→ scientific tool artifacts
→ complete RankingStrategy revision
→ protected aggregate validation
→ accepted-head update or rollback
→ read-only discovery view
```

Historical compatibility:

```text
root facade → legacy implementation → historical scripts/tests only
```

New code must not import `bio.legacy` or the four compatibility facades. The
current discovery view reads only `demo_run.json`; the legacy view reads only
`summary.json`. A directory containing both is rejected rather than resolved by
precedence.

Protected labels belong only to `evaluation/`. Scientific tools, Agent prompts,
evolution state, UI views, and artifacts must never import or receive them.
