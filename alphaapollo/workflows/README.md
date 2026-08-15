# Workflows

This package owns configuration-driven orchestration above Reasoning. A
`WorkflowConfig` defines roles, steps, and transitions; a `RunConfig` binds that
preset to prepared data, runtimes, verifiers, an Environment, and persistence.

Run the no-tool AIME 2026 baseline from the repository root:

```bash
bash examples/aime/run_aime26_vanilla.sh
```

The shell file is only a convenience wrapper for the canonical entry point:

```bash
python -m alphaapollo.workflows.main \
  --config examples/aime/configs/aime26_vanilla.yaml
```

Two real-endpoint variants exercise the canonical tool-capable Environment
while retaining the same vanilla solver-and-verifier preset and prompts:

```bash
# Text-protocol <python_code> compatibility path.
bash examples/aime/run_aime26_tool.sh \
  --set runtimes.solver.options.backend.options.base_url=http://127.0.0.1:8000/v1 \
  --set runtimes.solver.options.model=served-model

# Native OpenAI-compatible bash command-line tool.
bash examples/aime/run_aime26_cli.sh \
  --set runtimes.solver.options.backend.options.base_url=http://127.0.0.1:8000/v1 \
  --set runtimes.solver.options.model=served-model
```

The CLI endpoint must expose OpenAI-compatible tool calls and use the model's
matching tool-call parser. The CLI variant grants `bash` through the solver
Runtime options; the tool variant enables `<python_code>` in the Environment.
Both retain tool exchanges in the Workflow trajectory.

The packaged Hydra root `alphaapollo/configs/workflow.yaml` composes the generic
dataset, runtime, verifier, Environment, and Workflow preset groups. Each runnable
config under `examples/aime/configs/` inherits that root and directly overrides
only its dataset, runtime, tool, scoring, and output differences; examples do not
add task-specific config groups or intermediate inheritance files. Composition
is resolved before strict `RunConfig` validation, and standalone JSON/YAML
recipes remain supported.

The launchers build the prepared dataset before invoking the Workflow. The
unified runner executes a Workflow once by default; `execution` adds repeated
samples, concurrency, limits, and resume policy, while optional `scoring` joins
private gold only after execution. Repeated runs write isolated per-cell
trajectories/results plus aggregate JSON and Markdown reports.

Role prompts are referenced by stable IDs such as `roles.proposer` and resolved
from `alphaapollo.common.prompts`. Inline `system_prompt` and `input_template`
remain supported for compatibility, but a role cannot combine them with
`prompt_ref`, and a step cannot override a referenced role's user template. Use
`roles.model_default` to send no system message; it does not guarantee that the
provider supplies a semantic default instruction. Native tool descriptions
remain separate structured schemas under `alphaapollo.common.execution.tools`.
