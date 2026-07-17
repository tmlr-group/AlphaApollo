# AlphaApollo Architecture Foundation

This branch is a clean reconstruction base for AlphaApollo. It intentionally
does not carry the legacy v2/v3 product implementations.

Implemented by Architecture Group 0:

- `alphaapollo.common.environment`: minimal `init/step/close` environment
  contract derived from the v2 behavior;
- `alphaapollo.common.generation`: backend-neutral generation records and a
  lazy OpenAI-compatible API transport.

Reasoning, Learning, Evolving, Execution, Trajectory, Schema, and Workflows are
migrated later by their owning groups from main, v2, or Phase branches. Their
README-only directories are ownership anchors, not implementations.

## Install

```bash
python -m pip install -e .

# API client support
python -m pip install -e ".[api]"

# Local tests and lint
python -m pip install -e ".[dev]"
```

The foundation has no torch, Ray, verl, vLLM, or SGLang dependency.

## Validate

```bash
python -m pytest -q
python -c "import alphaapollo; import alphaapollo.common"
```

Start with the [canonical Architecture RFC](docs/design/refactor/ARCHITECTURE-RFC.md)
and [migration documentation](docs/design/refactor/README.md) before adding or
moving code.
