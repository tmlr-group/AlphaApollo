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

## Apollo-Bio

`bio/` composes an LLM proposer with a Virtual Cell model: propose a perturbation,
validate it, predict it, score the prediction against real single cells, feed the
result back. Two tasks share the same loop — CRISPRi gene knockdown and small
molecule at a dose — and the loop knows about neither.

What is implemented is the loop itself: `task.py`, `score.py`, `vc.py`, `loop.py`,
driven by `scripts/run_bio_loop.py` (batch) or `scripts/probe_bio_agent.py`
(one round at a time, so an external agent can be the proposer).

```bash
python scripts/run_bio_loop.py --task gene \
  --adata examples/bio/data/k562_real_mini.h5ad \
  --model-dir /path/to/ST-HVG-Replogle/fewshot/k562 \
  --vc real --proposer external --rounds 3
```

`ui/` is the Workbench: a read-only two-column view of the runs already on disk,
served from the standard library by `scripts/run_bio_ui.py --runs runs/bio`. It
starts nothing and changes nothing — every number on the page came out of a
`summary.json`, refusals included, which is what stops a screenshot from claiming
more than the run did. `ui/run_view.py` is the only module that reads the run
format.

Everything here is implemented; there are no stub modules. The v2 layer — the
seven tools, the reviewer role, `cell-eval`, Evo 2 — lives in
`docs/apollo-bio/README.md` §3 with its completion criteria, not as files full of
`NotImplementedError`. An empty module reads as progress, imports, and has to be
maintained; a document does not.
