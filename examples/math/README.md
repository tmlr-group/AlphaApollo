# Math Workflows and benchmark adapters

This directory owns both iterative mathematical optimization examples and
single-submission adapters for external Math benchmarks.

## Iterative Workflows

These four examples use AlphaApollo to improve an algorithm from measured
Verifier feedback over multiple rounds:

| CLI task | Problem | Calls | Primary objective |
| --- | --- | ---: | --- |
| `steiner` | Connect 2D/3D points with a short tree | 10 | Total edge length |
| `robot-routing` | Route robots on a shared grid | 10 | Collisions, then completion time |
| `non-obtuse-mesh` | Repair a triangular mesh | 12 | Obtuse triangles, then added points |
| `jobshop` | Schedule jobs on eligible machines | 10 | Makespan |

Each first call starts from an unimplemented scaffold. Later calls receive the
Verifier's aggregate held-out measurements and revise the same source file in a
reused workspace. Held-out instances never enter the model prompt or workspace.

## External benchmarks

Three one-shot adapters project external benchmark catalogs and official scores
onto AlphaApollo's native `WorkflowInput` and `Verifier` contracts:

| Package | Tasks | Verification | Higher-is-better score |
| --- | ---: | --- | --- |
| [`horizon_math/`](horizon_math/) | 136 | Official numeric/baseline/construction evaluator | Matching digits or direction-normalized objective |
| [`ale_bench/`](ale_bench/) | 40 | Official public/private Docker judge | Direction-normalized public score or private performance |
| [`algotune/`](algotune/) | 154 | Correctness-gated official timing harness | Speedup over the reference |

Each package contains `problem.py`, `verifier.py`, `config.yaml`,
`workflow.yaml`, and one README. `load_tasks()` reads separately provisioned,
pinned official inputs from the package's ignored `upstream/` or `data/`
directory; no official suite, generated data, or runtime cache is vendored. The
package README gives the exact revision and one-task command.

All three results expose validity, benchmark success, raw metrics, a
higher-is-better task score, evaluator settings, and provenance. Evaluator
scratch directories are removed after success, failure, or timeout. HorizonMath
and AlgoTune still execute candidate Python on the host, so use trusted code or
an external sandbox.

## Set up

From the repository root:

```bash
python -m pip install -e ".[math-demo]"
```

SciPy is needed by the mesh example. NumPy and the AlphaApollo Workflow runtime
come from the base package. A live run also requires an authenticated `codex`
CLI on `PATH`.

Live runs execute Agent-produced candidate programs as bounded local Python
subprocesses. Their environment excludes credential variables, but this is not
a container security boundary; run live evolution only on a machine where
executing generated code is acceptable. Viewing the checked-in replay does not
execute candidate Python.

Validate any complete RunConfig without calling the model:

```bash
python -m examples.math.main steiner --validate-only --no-publish
python -m examples.math.main robot-routing --validate-only --no-publish
python -m examples.math.main non-obtuse-mesh --validate-only --no-publish
python -m examples.math.main jobshop --validate-only --no-publish
```

## Run

Run one task with the Codex CLI's configured default model:

```bash
python -m examples.math.main steiner
```

Pass `--model MODEL` to select a model explicitly. By default, a successful run
also replaces that task's replay data under `demo/bundles/math/`. Use
`--no-publish` to preserve the checked-in demo, or `--publish PATH` to write a
different replay bundle.

Every run gets a unique directory under `runs/math/TASK/RUN_ID/` containing:

- `apollo/workflow_results.jsonl` and `apollo/trajectories.jsonl`, written by
  the standard Workflow runner;
- `verification.json`, the full per-round task measurements;
- `algorithm-versions/`, the candidate source captured after each round;
- `workspaces/`, when `--keep-workspaces` is enabled (the default).

## Architecture boundary

AlphaApollo core provides only two generic additions used here:

- `reuse_workspace: true` preserves one isolated external-agent workspace for
  the same Workflow input and ensemble branch across calls;
- `verifier.type: custom` selects an explicitly registered Verifier factory.

Problem generation, baselines, metrics, held-out suites, best-so-far logic,
source snapshots, and replay conversion remain under `examples/math/`. The
animation and charts remain under `demo/`. The iterative entry point binds a
unique run directory and calls the native `alphaapollo.workflows.run.run(config)`
path. External benchmark packages reuse the same record and Verifier contracts
without changing that CLI or its replay behavior.
