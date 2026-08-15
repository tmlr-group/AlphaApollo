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
# Text-protocol <python_code> compatibility path.
bash examples/workflows/run_aime26_tool.sh \
  --set runtimes.solver.options.backend.options.base_url=http://127.0.0.1:8000/v1 \
  --set runtimes.solver.options.model=served-model

# Native OpenAI-compatible bash command-line tool.
bash examples/workflows/run_aime26_cli.sh \
  --set runtimes.solver.options.backend.options.base_url=http://127.0.0.1:8000/v1 \
  --set runtimes.solver.options.model=served-model
```

The CLI endpoint must expose OpenAI-compatible tool calls and use the model's
matching tool-call parser. The CLI variant grants `bash` through the solver
Runtime options; the tool variant enables `<python_code>` in the Environment.
Both retain tool exchanges in the Workflow trajectory.

The preset in `presets/vanilla_reasoning.yaml` contains no dataset, backend,
Environment, or persistence settings. The example run recipe supplies those
application concerns. The launchers build the prepared dataset before invoking
the Workflow. A configured evaluation block delegates execution to the established
resumable batch evaluator, which writes per-cell trajectories/results plus the
aggregate JSON and Markdown reports.

Role prompts are referenced by stable IDs such as `roles.proposer` and resolved
from `alphaapollo.common.prompts`. Inline `system_prompt` and `input_template`
remain supported for compatibility, but a role cannot combine them with
`prompt_ref`. Use `roles.model_default` to send no system message and rely on the
model provider's native chat template. Native tool descriptions remain separate
structured schemas under `alphaapollo.common.execution.tools`.
