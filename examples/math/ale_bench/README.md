# ALE-Bench adapter

This package maps ALE-Bench tasks and official judge results onto
AlphaApollo's `WorkflowInput` and `Verifier` contracts. It does not vendor or
automatically download any upstream source, task archive, generated instance,
or judge image. Manually provisioned official inputs stay in ignored directories
inside this package.

## Repository-local official inputs

Use the [official ALE-Bench dataset](https://huggingface.co/datasets/SakanaAI/ALE-Bench)
as an explicit `data_dir`. The dataset is CC BY-ND 4.0, so the loader preserves
each English statement verbatim and reads the official `problem_ids.txt` and
`<task_id>.zip` files in place. The unchanged statement remains
`WorkflowInput.problem`; the official sample input/output, statement image
members, and tools README are carried separately as `public_assets` and rendered
by `workflow.yaml`. Inputs record a temporary public-asset location plus each
image's relative path, media type, size, and SHA-256. During resource setup, the
Verifier copies only those declared images into that directory before the Solver
starts. A tool-capable solver can inspect the public files without copying binary
data into its token context or gaining access to the source archive. Each
Verifier owns and removes only its directories on shutdown. A canonical
asset-bundle hash plus hashes of the catalog, statement, and task archive are
recorded in every input. Private seeds and judge data never enter
model-accessible files.

From the AlphaApollo repository root, clone the official evaluator into this
package's ignored `upstream/` directory. The adapter targets release `v1.6.1`,
commit `f7d927906dc1dcd860ee086e4560d576438b1354` (Apache-2.0):

```bash
git clone https://github.com/SakanaAI/ALE-Bench.git \
  examples/math/ale_bench/upstream
git -C examples/math/ale_bench/upstream checkout --detach \
  f7d927906dc1dcd860ee086e4560d576438b1354
python -m pip install -e examples/math/ale_bench/upstream
```

Download the official dataset directly into the ignored package-local
`data/` directory:

```bash
hf download SakanaAI/ALE-Bench --repo-type dataset \
  --local-dir examples/math/ale_bench/data
```

Real scoring also requires Docker and the judge images documented upstream.
The configured `upstream_root` is required to be a clean Git checkout at the
pinned commit above, and the imported `ale_bench.__file__` must resolve under
that checkout's `src/ale_bench/` directory. Both conditions are checked before
and after scoring. The configured `data_dir` must already contain the selected
full or lite catalog and every referenced task archive; this adapter never
fills missing files or creates a package-owned cache. Each verification creates
one official session in a disposable cache and removes it after either a result
or an error. Only `ale_bench.data` is redirected to that cache while a session
starts; the process-wide Python temporary-directory setting is never changed.
The archive is rehashed before and after every score so mutated seeds, tools,
or standings cannot be reported under stale provenance.

## Select, preflight, and run

Both official one-shot and iterative verification enter through the canonical
`math.ale_bench` registry name. Its unified factory routes explicitly on
`mode: official` (the backward-compatible default) or `mode: iterative`. The
former `math.ale_bench_feedback` name remains a compatibility alias for existing
configs.

Inspect the official task metadata or preflight one selected task before any
solver is created:

```bash
python -m examples.math.ale_bench.main --list
python -m examples.math.ale_bench.main --list --lite
python -m examples.math.ale_bench.main --task-id ahc027 --preflight
```

The preflight starts and closes an official session without submitting a
candidate. It checks the pinned source and archive, imported toolkit, task
identity, and judge startup. Run one selected public task through the native
Workflow with:

```bash
python -m examples.math.ale_bench.main --task-id ahc027 --model gpt-5.6-sol
```

Each invocation selects exactly one task and writes to a distinct output
directory unless `--output-directory` is supplied. Use
`--evaluation-split private` only for an isolated final-only run; private
evaluation is consumed even when setup or evaluation fails.

## Programmatic use

`load_tasks(data_dir)` loads the full catalog; `load_catalog(...,
catalog_filename="problem_ids_lite.txt")` selects the official lite catalog.
Register `math.ale_bench` and inject selected tasks into the native runner from
the repository root:

```python
from pathlib import Path

from alphaapollo.workflows.config import load_run_config
from alphaapollo.workflows.run import run_workflow
from examples.math.ale_bench import load_tasks
from examples.math.registry import register_math_verifiers

data_dir = Path("examples/math/ale_bench/data").resolve()
register_math_verifiers()
config = load_run_config("examples/math/ale_bench/config.yaml")
result = run_workflow(config, inputs=(load_tasks(data_dir)[0],))[0]
```

The config's missing `injected-inputs.jsonl` is an explicit schema placeholder:
official `WorkflowInput` objects supplied above are the task authority.

Public evaluation exposes the official absolute score and may be repeated for
iterative improvement. Private evaluation exposes official estimated
leaderboard performance and is final-only: one attempt per task is accepted in
each `AleBenchVerifier` lifecycle, including failed attempts. AlphaApollo
reports a higher-is-better `score` (negating minimizing objectives); invalid
submissions have `score=None`, with the complete judge diagnostics retained in
`metrics`.

The adapter prevents private scoring from becoming an in-workflow feedback
oracle, but it does not sandbox an outer Solver process. Benchmark-comparable
private runs therefore require an outer execution environment that cannot read
the task archives, private seeds, standings, or session internals. The default
recipe selects `evaluation_split: public`; switch to `private` only for the
single final submission inside such an isolated environment.

## Iterative public-feedback workflow

`workflow_iterative.yaml` and `math.ale_bench` with `mode: iterative` add the
long-horizon loop the one-shot adapter deliberately does not own:

```text
propose -> public evaluate -> revise -> ... -> finish
        -> Verifier checks the retained champion -> one optional private evaluation
```

This follows the official ALE-Bench Self-Refine boundary: revision sees public
judge results only, candidate selection uses the direction-normalized public
score, and private evaluation is reserved for the retained final candidate.
The implementation uses AlphaApollo's native bounded transition and stateful
custom Verifier rather than running the upstream LLM harness beside Apollo.

Run one task from the repository root after provisioning the official package,
dataset, and Docker judge images:

```bash
python -m examples.math.ale_bench.run_iterative ahc027 \
  --model gpt-5.6-sol --round-budget 4 --n-public-cases 5 \
  --num-workers 8 --private-final
```

The default development recipe uses the first five public seeds from the full
catalog. This keeps all 40 tasks selectable while avoiding 50 judge executions
after every edit. Use `--full-public` for an official 50-public-case iteration;
always label sampled and full results separately. `--no-private-final` is useful
for a cheap workflow smoke, but it is not a complete benchmark result.

Each task run gets an isolated persistent workspace. The agent edits
`solution.cpp` and must return the same complete source, so every public result
is bound to the evaluated artifact. The Verifier snapshots all rounds, writes a
compact `last_evaluation.json`, and stores each new champion separately in
`best_solution.cpp`. An invalid, tied, or regressing revision remains in
`solution.cpp`, allowing a change that needs several rounds to continue; the
next Agent sees the latest public feedback, both source files, the public-only
`evaluation_history.json`, and every source snapshot under `history/`, then
chooses whether to continue or roll back. At `finish`, the
stateful Verifier selects the producing `AgentResult` for the retained champion
by `candidate_ref`. `WorkflowExecutor` resolves that reference from the current
branch history, so the final request, privately evaluated source, returned
candidate, and trajectory reference all identify the same program. No extra
Agent step runs between public selection and private evaluation.

`--round-budget 1` uses the direct `propose -> evaluate -> finish` topology;
larger budgets add the bounded revision cycle. Every Agent invocation receives
the official statement and public metadata, and every revision also receives
the latest feedback. The recipe enables the shared external Runtime's
`reuse_session` option, so all Agent steps for this task branch resume the same
Codex thread as well as the same workspace. Other branches receive independent
sessions, and providers without verified continuation support are rejected.

The native runner refuses to reuse a non-empty Apollo output directory. It also
writes one atomic `workflow-step-NNNNNN.json` checkpoint before advancing to the
next step. A public-judge timeout therefore leaves the pending source and its
Codex trajectory on disk even though no completed Workflow result is claimed.

The stateful workflow intentionally runs one task/branch at a time. Parallelize
at the outer run level with independent run roots; do not share one Verifier or
workspace across tasks. Keep `reuse_containers=false` for comparable final
evaluation unless cross-case writable state has been audited.

### Evaluation evidence

Every run records:

- every submitted C++ version and SHA-256;
- public validity, aggregate score, per-case metrics, and champion decision;
- the retained public champion and round;
- the producing Agent result reference selected for final evaluation;
- final private result when enabled; and
- model/runtime usage and AlphaApollo trajectory references.

Private seeds and inputs are never written into the agent workspace or feedback.

See [VALIDATION.md](VALIDATION.md) for the supported-path and failure-category
matrix. The complete current task, tool, feedback, history, and incumbent path
is documented in
[`docs/reasoning/math-information-flow.md`](../../../docs/reasoning/math-information-flow.md).
