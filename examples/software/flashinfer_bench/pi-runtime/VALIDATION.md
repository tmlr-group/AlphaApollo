# Pi 1.5.0 upgrade validation — 2026-11-18

This is the historical pre-main integration record. See the
[current integration validation](../../../../docs/domains/software/pi150_integration.md)
for the merged candidate and replacement of the custom workflow/sampling APIs.

Implementation candidate: `d80760496` (the four commits after `01277ef967`).
This record and the pinned Math documentation link are subsequent prose-only changes.
Class B: shared execution and native-agent budget/request behavior. Published to
`feat/flashinfer-pi-evolving`; no merge to main or human review claimed.

## Local checks

Environment: macOS, Python3.13.5, pytest9.0.3, Node22.22.0, Pi1.5.0 from the
adjacent exact npm lockfile. Core source16435f677648fb8239fe5eb8738fde25d385a419
and Diana76ebef988e303a236bd5683de5343cd65d4cc47c were provided on PYTHONPATH.
Optional plugins were disabled with PYTEST_DISABLE_PLUGIN_AUTOLOAD=1.
ALPHAAPOLLO_TEST_PI_CLI pointed to the actual installed Pi1.5.0 CLI and
ALPHAAPOLLO_PI_AGENT_LOOP_PATH to its actual SDK loop module.

Affected tests: **411 passed, 1 skipped** (58.81s):

```sh
python -m pytest -q \
  tests/unit/reasoning/runtime/test_pi_turn_budget.py \
  tests/unit/reasoning/runtime/test_external_pi_compaction.py \
  tests/unit/reasoning/runtime/test_external_pi.py \
  tests/unit/reasoning/runtime/test_pi_continuation.py \
  tests/unit/reasoning/runtime/test_external_agent_runtime.py \
  tests/integration/workflows/core/test_executor.py \
  tests/integration/workflows/test_external_runtime.py \
  tests/unit/domains/software/test_flashinfer.py
```

The skipped test requires the generic live Pi CLI/credentials opt-in. Actual
Pi1.5.0 with a local scripted HTTP provider ran: two native generations, no third
request after the turn budget, and exact top_k/reasoning_effort/sampling on the wire.
Native compaction ran against the local provider and attested its requested versus
remaining-context-limited output budget. Workflow tests cover independent progress,
serialized verification, failure isolation, and fresh sessions inheriting code/feedback.

Broader `tests/integration/workflows` plus the same runtime/software unit files:
**1798 passed, 199 skipped, 10 failed** (139.48s). The same ten failing node IDs
were rerun against untouched base01277ef967 and **all ten also failed**. These
include missing optional Core CLI/GUI distributions/cold-import dependencies,
MCP integration and Robotics stale-error expectations in this local environment.
They remain failures; the broad suite is not advertised as passing.

`python examples/software/flashinfer_bench/evaluation_queue/test_qpool_policy.py`:
**6 passed**. Ruff check, Ruff format --check on changed Python files, and
`git diff --check` passed. Python3.10 and optional Robotics/Learning hardware
suites were not run; no complete cross-platform certification is claimed.

## Remote deployment witness

A fresh agent executed the documented CPU deployment check verbatim: exit0,
six qpool policy tests, PI_ISOLATION_PASS, KDA5_CPU_PASS (324 workloads),
PI_VERSION_PASS1.5.0, KDA5_DEPLOYMENT_CPU_PASS. This is not a GPU scoring pass.

A separate Pi1.5.0 run then launched five independent task streams. The first
wire snapshot contained eight real generation requests: three complete, five
streaming, zero recorded transport errors. All explicitly carried model
qwen3.8-27b-fp8, temperature1, top_p0.95, top_k20, seed0, reasoning_effort medium,
enable_thinking true and a computed remaining-context output limit. No new GPU
score existed at that snapshot. Full ten-round effectiveness remains pending.

The prior Pi0.85 run was stopped only after recording current owned process
identities, its active scoring attempt and queue state. All old artifacts remain;
none count as Pi1.5.0 results. The qpool hold was not released, and acquisition
intent was retained. A running scorer was interrupted for the authorized protocol
switch; its incomplete attempt is preserved, not counted as a valid evaluation.

Private host paths, credentials, prompts and provider captures are excluded from
Git. Raw logs are retained in the operator's run directories; content hashes below
bind this summary to those logs.

- `affected-tests-final.log`: SHA256 `66e7d87e661ff47888d3e99c317244f6d654768cab6ced415cc30f1738a0aee3`
- `cpu-tests-repo-cwd.log`: SHA256 `319d18ae1b8f64bb5ebb4ad03afeae4cecd799dc5993b72121786b704ef84586`
- `baseline-failures.log`: SHA256 `cc921e2cd2f40739c8a68c1e51224af63b9595da53bb5bfce6ffdb1ed8eb71b9`
