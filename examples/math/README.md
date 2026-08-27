# Math Workflows

These five examples use AlphaApollo to improve an algorithm or control policy from measured
Verifier feedback over multiple rounds:

| CLI task | Problem | Calls | Primary objective |
| --- | --- | ---: | --- |
| `steiner` | Connect 2D/3D points with a short tree | 10 | Total edge length |
| `robot-routing` | Route robots on a shared grid | 10 | Collisions, then completion time |
| `non-obtuse-mesh` | Repair a triangular mesh | 12 | Obtuse triangles, then added points |
| `jobshop` | Schedule jobs on eligible machines | 10 | Makespan |
| `cgal-remeshing` | Rebalance a fixed-budget surface mesh | 8 | Sampled error, then triangle quality |

Each first call starts from an unimplemented scaffold. Later calls receive the
Verifier's aggregate held-out measurements and revise the same source file in a
reused workspace. Held-out instances never enter the model prompt or workspace.

## Set up

From the repository root:

```bash
python -m pip install -e ".[math-demo]"
```

SciPy is needed by the mesh example. NumPy and the AlphaApollo Workflow runtime
come from the base package. A live run also requires an authenticated `codex`
CLI on `PATH`.

## Add a Math task

The unified entry point discovers repository-owned tasks by convention. Add one
direct package under `examples/math/` with these files; no central task or
Verifier list needs editing:

```text
examples/math/my_task/
├── task.json               # opt-in name and default replay bundle
├── config.yaml             # exactly one input and one custom Verifier
├── workflow.yaml
├── problem.py              # write_demo_javascript(payload, path)
├── verifier.py             # create_verifier(config)
└── instances/tasks.jsonl
```

`task.json` is deliberately small and strict:

```json
{
  "version": 1,
  "name": "my-task",
  "replay_bundle": "my-task"
}
```

Discovery derives the input id and Verifier resource from the validated
RunConfig. It imports only the fixed `examples.math.my_task.verifier` and
`examples.math.my_task.problem` modules after the task is selected. Arbitrary
module paths in JSON/YAML, recursive plugin scanning, and external tool-provider
discovery are intentionally unsupported; external engines remain behind their
repository-owned Verifier until a separate trusted-provider contract exists.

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
python -m examples.math.main cgal-remeshing --validate-only --no-publish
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
animation and charts remain under `demo/`. The entry point registers the five
Math Verifiers, binds a unique run directory, and then calls the native
`alphaapollo.workflows.run.run(config)` path for execution and persistence.

## CGAL runtime

The CGAL task uses the same native Workflow entry point and a registered custom
Verifier. Codex edits only `strategy.json` in its reused workspace. The Verifier
downloads the checksum-pinned Stanford Armadillo fixture, invokes CGAL 6.1.1,
checks the exact 50,000-face and topology invariants, and retains or rolls back
each measured candidate. Build its isolated GPL executable before a live run:

```bash
podman build --tag alphaapollo-cgal-remesh:6.1.1 \
  examples/math/cgal_remeshing/tool
python -m examples.math.main cgal-remeshing --no-publish
```

The sampled symmetric-distance metric is explicitly approximate; the demo does
not hard-code or promise the illustrative `4.8 -> 2.1 mm` sequence. Fixture and
GPL boundary details are documented in `cgal_remeshing/README.md`.
