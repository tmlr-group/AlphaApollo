# knot-simplification iterative workflow

Simplify a Regina knot diagram. Each model call submits a structured Regina move
certificate through the `regina_inspect` and `regina_propose_or_apply` tools; the
trusted verifier (`verifier.py`) replays it and keeps only replayed results.
`problem.py` defines the task, `instances/` the public demo case, and
`workflow.yaml` and `config.yaml` the run.

This task needs the `math-regina` extra (`pip install -e ".[math-regina]"`); see
[Regina knot runtime](../README.md#regina-knot-runtime).

From the repository root:

```bash
python -m examples.math.main knot-simplification --validate-only --no-publish   # no model call
python -m examples.math.main knot-simplification --no-publish                   # live run
```

A live run uses an authenticated `codex` CLI on `PATH`. See
[Math workflows](../README.md#iterative-workflows) for setup, outputs and the
security boundary.
