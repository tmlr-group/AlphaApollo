# Portable FlashInfer experiment additions

The additions in `direct_pipeline`, `evaluation_queue`, `analysis`, and
`correctness_audit` are scoped to this example. They do not change shared Apollo
agents, other domains, dependency pins, or canonical benchmark tolerances.
Queue coordination is opt-in; an explicit group defines the queues allowed to
share same-user qpool grants. Each GPU is fenced through evaluation. Priority
applies to waiting jobs, not preemption, and successful grants are not throttled
by the failed-request cooldown. Idle grants are not proactively released.

## Validation and deployment boundary

Run these from `examples/software/flashinfer_bench` in an environment with NumPy:

```sh
python -m unittest discover -s direct_pipeline -p 'test_*.py'
python -m unittest discover -s evaluation_queue -p 'test_*.py'
python -m unittest discover -s analysis -p 'test_*.py'
python -m unittest discover -s correctness_audit -p 'test_*.py'
python correctness_audit/verify_cpu_observer.py
```

These checks cover fake-provider generation, inheritance, replay, failure
classification/recovery, queue coordination, per-GPU exclusion, prioritization,
cache identity, statistics, partial exports, and diagnostic coverage. They do
not constitute fresh live-model, qpool, or GPU validation of this portable code.
An archived 39-round Direct snapshot was exported alongside Pi/Apollo snapshots
and reproduced the earlier table to three decimals, using explicit source
selections and without changing archived results.

Before deployment, freeze the environment and dataset, adapt only the
operator-owned sandbox/relay paths, verify the native Diana and official scorer
APIs, and run an isolated task. Reference-only preparation and candidate
execution must remain separate. No running experiment is upgraded by importing
these files. Keep old attempt directories and protocol manifests intact.

The reference cache records environment/config identity. Changing software,
workload definitions, or numerical settings cannot silently reuse a different
identity. Correctness and candidate timing still run for every candidate.
Reports must disclose any cross-machine baseline reuse and unequal generation
budgets. Diagnostic observer timings must never enter speedup calculations.

Task-branch delivery is separate from review/validation required for integration
into main. No experiment artifacts, generated kernels, credentials, host-local
paths, qpool holds, or model services are published by these examples.

Validation record (2026-11-23, Python 3.13): the four commands above passed
13 / 25 / 4 / 2 tests respectively (44 total). The separate fake-tensor observer
contract passed. Ruff checks and `git diff --check` passed for the changed Python
modules. Matplotlib rendered the archived comparison in PNG/PDF/SVG, and its
statistics matched the archived table to three decimals. The repository-wide
CPU suite and fresh live-model/GPU checks were not run: these additions are
example-local, and active GPU experiments were left on their frozen code.
