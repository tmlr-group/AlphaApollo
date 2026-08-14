# Workflows

This package owns configuration-driven orchestration above Reasoning. A
`WorkflowConfig` is topology only; a `RunConfig` binds that topology to a
prepared dataset, runtimes, verifiers, an Environment, and an output directory.

Run the no-tool AIME 2026 baseline from the repository root:

```bash
bash examples/workflows/run_aime26_vanilla.sh
```

The shell file is only a convenience wrapper for the canonical entry point:

```bash
python -m alphaapollo.workflows.main \
  --config examples/workflows/configs/aime26_vanilla.yaml
```

Two real-endpoint variants exercise the canonical tool-capable Environment
while retaining the same vanilla solver-and-verifier topology and prompts:

```bash
# Native OpenAI-compatible bash function call.
bash examples/workflows/run_aime26_tool.sh \
  --set runtimes.solver.options.backend.options.base_url=http://127.0.0.1:8000/v1 \
  --set runtimes.solver.options.model=served-model

# Text-protocol <python_code> compatibility path.
bash examples/workflows/run_aime26_cli.sh \
  --set runtimes.solver.options.backend.options.base_url=http://127.0.0.1:8000/v1 \
  --set runtimes.solver.options.model=served-model
```

The native-tool endpoint must expose OpenAI-compatible tool calls and use the
model's matching tool-call parser. The native variant grants `bash` through the
solver Runtime options; the compatibility variant enables `<python_code>` in
the Environment. Both retain tool exchanges in the Workflow trajectory.

The preset in `presets/vanilla_reasoning.yaml` contains no dataset, backend,
Environment, or persistence settings. The example run recipe supplies those
application concerns. The launchers build the prepared dataset before invoking
the Workflow, and the configured evaluation block scores the persisted results.
