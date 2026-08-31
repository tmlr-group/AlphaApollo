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

Three task-owned adapters project official benchmark catalogs and evaluators
onto AlphaApollo's existing `WorkflowInput` and `Verifier` contracts:

| Package | Tasks | Official evaluation | Common score |
| --- | ---: | --- | --- |
| [`horizon_math/`](horizon_math/) | 136 | Matching digits, validator plus baseline, or construction validity | Matching digits, direction-normalized objective, or binary validity |
| [`ale_bench/`](ale_bench/) | 40 | Official ALE Session public/private judge | Direction-normalized public score or private leaderboard performance |
| [`algotune/`](algotune/) | 154 | Correctness-gated official timing harness | Runtime speedup over the reference |

Every package exposes `load_tasks(Path) -> tuple[WorkflowInput, ...]` and
`create_verifier(config) -> Verifier`. Verification results retain the same
core fields in `details`: `valid`, `benchmark_success`, `raw_score`, `score`,
`score_direction`, `metrics`, `source_revision`, and `evaluation_settings`.
`score` is higher-is-better within a task; it is not normalized for aggregation
across unrelated tasks.

The adapters load full official catalogs from separately obtained, pinned
upstream checkouts or datasets. AlphaApollo does not vendor those task suites,
their generated data, or their optional dependency stacks. The package-local
README or `UPSTREAM.md` records the audited revision, license boundary, setup,
and evaluator requirements. Imports and catalog inspection remain lightweight;
official evaluation dependencies are loaded only when a candidate is scored.

ALE-Bench delegates candidate execution to its official Docker judge. The
HorizonMath and AlgoTune evaluators execute candidate Python on the host; their
filtered environment and timeout are not a security sandbox. Use trusted
candidates for those two adapters or place the entire evaluator process inside
an external sandbox.

These are single-submission adapters, not additional replay demos and not a
second execution loop. A caller can pass the returned inputs to the native
Workflow runner and select the lazy custom Verifiers registered as
`math.horizon_math`, `math.ale_bench`, and `math.algotune`.

### Register and run an adapter

Custom Verifier registration is process-local. Every worker process must call
`register_math_verifiers()` before it builds a config that names one of the
Math Verifiers. This complete HorizonMath example registers the factory,
parses the native RunConfig, loads one official task, and lets the Workflow
runner build and use the Verifier:

```python
from pathlib import Path

from alphaapollo.workflows.config import parse_run_config
from alphaapollo.workflows.run import run_workflow
from examples.math.horizon_math import load_tasks
from examples.math.registry import register_math_verifiers

upstream_root = Path("/opt/HorizonMath").resolve()
register_math_verifiers()

config = parse_run_config(
    {
        "version": 1,
        "workflow": {
            "version": 1,
            "name": "horizon-math-single",
            "roles": [
                {
                    "id": "solver",
                    "target": "solver",
                    "system_prompt": (
                        "Return only a Python program defining proposed_solution()."
                    ),
                },
                {"id": "judge", "target": "benchmark_verifier"},
            ],
            "steps": [
                {"id": "solve", "kind": "agent", "role": "solver"},
                {
                    "id": "verify",
                    "kind": "verifier",
                    "role": "judge",
                    "output": True,
                },
            ],
            "entry_step": "solve",
            "transitions": [{"source": "solve", "target": "verify"}],
        },
        # This path remains part of RunConfig even when inputs are injected below.
        "dataset": {
            "path": str(upstream_root / "data" / "problems_full.json"),
            "format": "json",
            "input_key": "prompt",
            "id_key": "id",
        },
        "runtimes": {
            "solver": {
                "type": "external",
                "options": {
                    "agent": "codex",
                    "model": "default",
                    "session": {"sandbox": "workspace-write", "timeout_s": 900},
                },
            }
        },
        "verifiers": {
            "benchmark_verifier": {
                "type": "custom",
                "options": {
                    "name": "math.horizon_math",
                    "config": {"upstream_root": str(upstream_root)},
                },
            }
        },
        "environment": {"type": "none"},
        "output": {"directory": "runs/math/horizon-math", "format": "jsonl"},
    },
    base_dir=Path.cwd(),
)

task = load_tasks(upstream_root)[0]
[result] = run_workflow(config, inputs=(task,))
print(result.output.details)
```

The same registration call exposes all three external IDs. Replace the task
loader and custom-Verifier block with the package-local configuration described
in [`horizon_math/`](horizon_math/), [`ale_bench/`](ale_bench/), or
[`algotune/`](algotune/); no benchmark import or registration side effect is
required elsewhere in AlphaApollo core.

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
