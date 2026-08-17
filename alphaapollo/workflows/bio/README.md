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
│   ├── run_view.py          # Finds and projects current demo_run.json manifests.
│   ├── discovery_view.py    # Current ranking-evolution manifest projection.
│   ├── components.py        # Read-only HTML rendering.
│   ├── app.py               # HTTP composition and lifecycle.
│   └── state.py             # Run selection constrained to the configured root.
└── __init__.py              # Package boundary only.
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

The discovery view reads only `demo_run.json`. New work must extend the typed
task, tool, evolution, evaluation, and view contracts above rather than add a
second loop or manifest format.

Protected labels belong only to `evaluation/`. Scientific tools, Agent prompts,
evolution state, UI views, and artifacts must never import or receive them.
