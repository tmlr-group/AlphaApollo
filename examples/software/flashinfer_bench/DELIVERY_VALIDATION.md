# Experiment-tools consolidation validation

Repository: AlphaApollo-v3-dev. Base: `7579aeb80`.
Verified implementation: `280be5a0c259c24ddeb2d9080857afede0311097`.
The follow-up commits document this implementation and normalize the tuner
template trailing blank line; the same 35 checks passed again on the final content.

The initial delivery was a focused branch. All changed paths are under
`examples/software/flashinfer_bench/`; no shared Apollo, Diana, biology, robotics
or math code is changed. This range is treated as **class B** for main integration:
it includes experiment timing selection, artifact serialization and authenticated
remote queue transport. Keeping it in an example directory does not waive those
checks. Main integration requires the repository's independent human-review gate.
This record describes the initial branch validation. Subsequent main integration
and checks are recorded separately; main integration does not deploy the code.

## Executed checks

On macOS, Python 3.13, Node 22 and installed Pi 1.5.0:

- **35 passed, no skips**: existing `diana_pipeline/test_runner.py`,
  `diana_pipeline/test_native_bridge.py`, `evaluation_queue/test_qpool_policy.py`,
  `evaluation_queue/test_reference_cache.py`, `evaluation_queue/test_route_queue.py`,
  plus twelve local consolidation regressions. Tests remain outside the committed
  diff as requested; existing repository tests are unchanged.
- Native bridge fixture ran the real Diana bridge and Pi SDK against a scripted
  local streaming provider: two model calls, actual file writes, native turn cap,
  remaining-context budget and sampling fields. Diana source: `f830c018`.
- Independent chains inherit exact prior code and workload feedback; unique seed
  roots/request identities; legacy seed-zero relay behavior; explicit seeds 0/1/2;
  prompt text matches the deployed adaptation apart from trailing blank lines.
- Legacy timing unchanged when omitted; explicit timing accepted only as 3/100/5.
  Reference preparation and candidate scoring both consume the job protocol.
- Nonfinite artifacts serialize with explicit sidecars, do not mutate input traces
  or the shared scorer class, and retain official numerical-failure classification.
  Infinite speedup is not promoted to a valid pass. The actual Diana
  `summarize_traces` function was exercised with these failure fixtures.
- Real localhost HTTPS bridge/puller protocol: certificate verification,
  authorization denial, immutable identity checks, duplicate result delivery,
  conflict/unknown-job rejection and malformed envelopes. No remote service altered.
- Baseline queue construction retains task bindings and timing, verifies pinned
  source files, and is restartable without replacing conflicting manifests.
- Curve output recomputed from the retained real three-task snapshot and compared
  row-for-row with its published CSV at relative tolerance `1e-12`; all matched.
  PNG/PDF/SVG were rendered using the existing matplotlib analysis environment.
  Duplicate rounds, nonpositive timing, empty observations and conflicting chain
  roots are rejected. Existing round-zero anchors are read, never regenerated.
- Ruff check and format check passed on changed Python paths and evaluator runtime.
  AST parsing, `git diff --check`, path-scope checks and private path/token-pattern
  inspection passed. No test files, credentials, generated results or figures added.

Example command structure (substitute local environment paths):

```sh
PYTHONPATH=examples/software/flashinfer_bench/diana_pipeline:examples/software/flashinfer_bench/evaluation_queue:<diana-source> \
ALPHADIANA_PI_BIN=<installed-pi-1.5.0> \
python -m pytest -q --confcutdir=examples/software/flashinfer_bench \
  examples/software/flashinfer_bench/diana_pipeline/test_runner.py \
  examples/software/flashinfer_bench/diana_pipeline/test_native_bridge.py \
  examples/software/flashinfer_bench/evaluation_queue/test_qpool_policy.py \
  examples/software/flashinfer_bench/evaluation_queue/test_reference_cache.py \
  examples/software/flashinfer_bench/evaluation_queue/test_route_queue.py \
  <local-regression-file>
```

## Limits

No new live model generation, qpool allocation, remote deployment or GPU benchmark
was performed for this consolidation. Existing live experiments retain their
frozen code. CPU fixtures and historical measurement replay validate the tools;
they do not certify this new branch's GPU deployment or establish model efficacy.
The full unrelated Bio/Robotics/Math suites were not run because no code outside
the FlashInfer example was changed. Remote main post-merge checks must run on the actual integration SHA; this
pre-integration record does not itself claim they have passed.
