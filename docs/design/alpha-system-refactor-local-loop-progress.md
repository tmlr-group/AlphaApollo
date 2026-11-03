# Durable local improvement acceptance

## Implemented slice

`WorkflowArtifactAdapter` now accepts an optional canonical Hebe
`RunRepository` and `run_id`. The existing in-memory behavior remains the
default. With persistence enabled, Apollo serializes and validates Workflow
content while Hebe owns content storage, version IDs, lineage, idempotent
proposal records and selection. Reads verify repository membership, payload
codec and actual content digest. The execution binding remains explicitly
caller-owned: a Workflow artifact does not authorize different models, tools,
datasets or resource limits.

`scripts/check_improvement_loop.py` exercises the existing TextGrad search,
Core HTTP generation/storage, Apollo Workflow execution, formal Diana integer
scorer and Hebe controller/history/export/restart journals. One frozen synthetic
development task and two disjoint holdout tasks limit the run to one candidate.
The script saves its execution binding, component identities, dependency
versions, caller-measured model identity, trajectories and selection evidence.
Its exclusive lock prevents simultaneous ownership of the same run.

After selection, a fresh repository and config reader explicitly loads the
selected Workflow and executes a distinct next task. The acceptance receipt
records the loaded Workflow digest, execution digest, version, actual request
trajectory hash, answer, usage and scorer result. A separate process restart
reuses completed journal results without additional model requests or duplicate
versions, executions or selections. Pending dispatches retain Hebe's explicit
reconciliation requirement.

## Checks performed

- Four durable-adapter cases exercised actual SQLite/CAS reconstruction,
  explicit execution rebinding, idempotent materialization, changed-dispatch
  rejection, stale patches, wrong-run/forged versions and corrupt blob refusal.
- The deterministic HTTP-provider test ran the real search and promotion path:
  holdout score 0 to 1, selected candidate loaded, next answer 23. Reflection
  requests contained no holdout problems or ground-truth fields. A second
  isolated Python process resumed with zero additional HTTP requests.
- Python 3.13.18 optimization regression with exact GEPA revision
  `0632cdb5dcc052e690eab439e1b4a7e3e9cfe407`: **197 passed, 1 skipped** in 8.46 s.
  The skip requires the pinned official AFlow checkout. Five warnings report
  GEPA's standard-pickle fallback because optional cloudpickle is absent.
- Evidence label: `durable-actual-process-restart`, started
  `2026-11-03T20:55:14Z`; package/test source remained unchanged during the check.
  Dependencies: Core combined `3ee2c0fe`, Diana `5c4c3967`, Hebe `9c9a401a`,
  TextGrad 0.1.8 and OpenAI 2.54.0. Later combined revisions require revalidation.

Initial harness failures were corrected rather than counted as acceptance: an
unsupported `candidates` compute-budget key, a test assumption that Hebe had no
baseline selection, and invoking package measurement from a source-directory
test process whose local egg-info shadowed installed metadata. The acceptance
now runs the script with `python -I` from outside the checkout and verifies the
installed distribution's actual package origin.

## Open P10 gates

Real local-model improvement/tie/regression and costs, failure injection,
reconciliation after process crash, cancellation/resume, final installed-wheel
combination and remaining platform gates are pending. Synthetic arithmetic
scores establish control flow, not a research improvement claim. This slice
does not accept the entire P10 phase or authorize main integration by itself.
