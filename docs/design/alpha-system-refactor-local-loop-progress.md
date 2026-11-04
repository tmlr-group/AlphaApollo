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

## Real local model and costs

The cached Qwen3-4B Q4_K_M model completed the entire installed path on Mac
arm64 Python 3.13.18 with Apollo `9e92dae3`, Core `7416c7d9`, Diana `2d41e330`
and Hebe `e891b0a7`. Model SHA-256 is
`7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`;
llama.cpp b11960 server SHA-256 is
`3d81b7997317e5ffd13ed3ba32436658e0f4067172cea3674b4215b39d4635be`.
OpenAI 2.54.0 and TextGrad 0.1.8 used local HTTP only. The fixed profile had one
candidate, 4,096 context tokens, task completion limit 128, reflection limit
1,024, seed 0, one server slot and four CPU threads; model thinking was disabled.

The candidate and incumbent both scored 0 on the two frozen holdout tasks. The
controller recorded `tie`, retained the incumbent, explicitly loaded its stored
Workflow digest `4c573bacdf1d9ccabb90648eda81e908916eb792397a0ae3ee28579f8503d73a`,
and the next execution returned the incumbent's incorrect answer 0. This is a
valid retention outcome, not evidence of quality improvement. The deterministic
provider separately establishes successful candidate promotion and actual load.

The first process made 11 observed generation dispatches: three search task
calls, three reflections, four holdout calls and one next execution. Known usage
was 2,706 prompt tokens and 793 completion tokens, including 2,341/747 for the
reflections. No paid endpoint was used. The fresh resume process made zero new
generation dispatches. First execution took 33.38 seconds, resume 1.46 seconds;
the owned model server exited normally. Source fingerprints were unchanged.
Evidence: `apollo-loop/20261103T211116621467Z-real-local-improvement-1024` and
`apollo-loop/real-local-9e92dae3`, including raw reflection responses, receipts,
trajectories, component file identities, complete launch argv and usage summary.

An earlier independent 256-token reflection profile failed on a truncated
completion. It remains recorded at `apollo-loop/real-local-7bc96fc2`; it was not
overwritten or promoted. Rejected generation responses now retain their text,
finish reason and token usage. That launcher originally counted an HTTP marker
which this server does not emit; `counter-correction.json` records the actual
three generation dispatches and invalidates the zero HTTP count. The successful
profile counts server generation dispatches and asserts a positive first count.

The successful run's search summary inherited 300-second endpoint defaults even
though actual injected providers used task timeout 30 and reflection timeout 60.
An additive `evidence-summary.json` corrects those reporting fields without
altering the original result. The script now derives task metadata from its
actual runtime binding and records the separate reflection model/timeout in its
identity and search recipe. The real HTTP promotion/resume test verifies these
reported values. Existing saved identities are not silently rebound.

## Failure and recovery checks

The installed four-package fault matrix passed all 13 cases in 57.39 seconds
(`apollo-loop/20261103T212044174086Z-p10-final-installed-fault-matrix`). It covers
real HTTP timeout/disconnect, invalid candidate, judge failure, truncated
reflection, concurrent duplicate dispatch, process exit and SIGINT after durable
candidate evidence, actual atomic journal replacement failure, final-summary
write failure, and missing next-stage journals with surviving execution or
acceptance evidence. Completed model work is not repeated; missing evidence
that cannot be safely reconciled fails closed.

These checks exposed two actual recovery defects. The next-stage journal could
not be resumed if a crash occurred before its first creation; first creation is
now allowed only without prior next-stage evidence. Hebe also converted a durable
write failure into candidate failure and selected the incumbent, contradicting
recovered canonical evidence. Hebe `e891b0a7` propagates a typed persistence
error at its storage boundaries before selection. Provider/judge `OSError`
continues to mean failed execution evidence. Its affected control/history tests
and actual Pi transport passed 332 cases. The fault injector's descriptor-relative
`os.replace` keyword handling was corrected separately; it did not change the
production storage implementation.

## Remaining acceptance

The final combined Apollo/Core/Diana/Hebe revisions still require the installed
regression and compatibility registration. These fixed synthetic tasks establish
control flow, recovery and truthful costs only. Native GPU/distributed/simulator
acceptance remains separate. These slices alone do not accept the entire P10
phase or satisfy the independent human review required for main integration.
