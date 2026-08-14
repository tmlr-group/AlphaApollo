# Workflows

This package owns configuration-driven orchestration above Reasoning. A
`WorkflowConfig` is topology only; a `RunConfig` binds that topology to a
prepared dataset, runtimes, verifiers, an Environment, and an output directory.

Run the packaged offline AIME example from the repository root:

```bash
bash examples/reasoning/run_aime24_vanilla.sh
```

The shell file is only a convenience wrapper for the canonical entry point:

```bash
python -m alphaapollo.workflows.main \
  --config examples/reasoning/configs/aime24_vanilla.yaml
```

The preset in `presets/vanilla_reasoning.yaml` contains no dataset, backend,
Environment, or persistence settings. The example run recipe supplies those
application concerns. Inputs are assumed to be already prepared; this command
does not preprocess or score a dataset.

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
  --vc real --proposer claude --rounds 3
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
