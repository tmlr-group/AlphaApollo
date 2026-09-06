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

## Use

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
