# robot-routing iterative workflow

Route robots on a shared grid. The model revises one candidate program over several calls;
the trusted verifier (`verifier.py`) scores it on held-out instances
(`instances/`) that never enter the model's workspace. `problem.py` defines the
task, `workflow.yaml` and `config.yaml` the run.

From the repository root:

```bash
python -m examples.math.main robot-routing --validate-only --no-publish   # no model call
python -m examples.math.main robot-routing --no-publish                   # live run
```

A live run uses an authenticated `codex` CLI on `PATH` and executes candidate
code as local subprocesses, so run it inside a disposable sandbox. See
[Math workflows](../README.md#iterative-workflows) for setup, outputs and the
security boundary.
