# AlphaApollo Architecture Foundation

This branch is a clean reconstruction base for AlphaApollo. It intentionally
does not carry the legacy v2/v3 product implementations.

Implemented by Architecture Group 0:

- `alphaapollo.common.environment`: minimal `init/step/close` environment
  contract derived from the v2 behavior;
- `alphaapollo.common.generation`: backend-neutral generation records and a
  lazy OpenAI-compatible API transport;
- `alphaapollo.schema`: minimum Phase-compatible persistent contracts and JSON
  Schema drift snapshots;
- `alphaapollo.common.execution.ArtifactStore`: SHA-256 large-object storage;
- `alphaapollo.common.trajectory`: append-only JSONL audit persistence and
  neutral event export for owner adapters.

Reasoning, Learning, Evolving, Tool/Sandbox/Workspace, and Workflows are migrated
later by their owning groups from main, v2, or Phase branches. Their README-only
directories are ownership anchors, not implementations.

## Install

```bash
python -m pip install -e .

# API client support
python -m pip install -e ".[api]"

# Local tests and lint
python -m pip install -e ".[dev]"
```

Pydantic v2 and NumPy are the mandatory non-stdlib dependencies. The foundation
has no eager torch, Ray, verl, vLLM, or SGLang dependency.

## Validate

```bash
python -m pytest -q
python -c "import alphaapollo; import alphaapollo.common"
```

Read the [architecture design](docs/design/refactor/ARCHITECTURE.md) and then the
[group merge guide](docs/design/refactor/MERGE-GUIDE.md) before adding or moving
code. These are the only canonical refactor documents.
