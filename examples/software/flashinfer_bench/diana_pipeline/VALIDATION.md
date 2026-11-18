# Diana execution-line validation — 2026-11-18

Implementation `03b64a1f0102fc76382379c55a070ca576d16ad9`; Diana provider
`5d88d3f7453688619298c0b7650a26a4efa17097`, Pi1.5.0. No shared Apollo PiSession,
Pi extension or Workflow executor/run/setup changes remain relative to main.

Local `pytest -q examples/software/flashinfer_bench/diana_pipeline`: four passed,
including installed Pi1.5 and unmodified Diana bridge with a scripted provider.
The native fixture enforces a two-turn cap, writes a source file, validates
remaining-context output budgeting and exact sampling on the upstream wire.
Production configuration is128 turns/round,10 rounds,5 KDA definitions,128K context.

Existing software/Pi regression files:121 passed,25 skipped. Those skips include
optional live/Pi fixture opt-ins not enabled in that command; the separate native
Diana fixture above was enabled and passed. Ruff check/format and diff checks pass.

A fresh agent executed the documented A100-1 CPU invocation verbatim and reported
exit0, PI_ISOLATION_PASS, four passed in1.84s, DIANA_PIPELINE_CPU_PASS. One harmless
pytest cache warning came from its read-only source mount. No GPU evaluation or
upstream model generation was part of that scripted-provider validation.

The first deployment witness failed because its isolation-probe command omitted
the Python executable. It was corrected in the deployment script, with the
failed log preserved; a new fresh witness passed. A partial archive unpack during
transfer is also preserved. Neither preparation failure is a benchmark result.

The new protocol uses Diana's budget reminders, fresh conversations and dynamic
context/compaction policy. Old run evidence stays under its original identity;
no old candidates count as new128-turn results. Candidate errors may receive zero
search reward and continue while retaining official invalidity; infrastructure
failures block that task. qpool evaluation remains serial, with no proactive hold
release on empty queue. CPU acceptance does not establish benchmark effectiveness.


## Main synchronization and provider repair — 2026-11-18

Apollo candidate `fb99add5b6211ad35c047c60211d5ec88b2fbf94` includes main
`2b339a207` with its new ALE configuration and archived mathematics evidence
intact. Diana provider runtime candidate `07be321ef74ea533da1a1931645be293f719c25c`
includes main `b92cd1ee` and the remote FlashInfer supported-set changes. See
[Diana validation](https://github.com/tmlr-group/AlphaDiana/blob/feat/flashinfer-bench-148/docs/benchmarks/flashinfer-bench-sync-20261118.md).
Subsequent commits record validation only. Publication is to feature branches;
no main merge or experimental effectiveness is claimed.

Checks ran on macOS, Python 3.13.5, pytest 9.0.3, Node 22.22.0 and installed Pi
1.5.0. Core source `16435f677648fb8239fe5eb8738fde25d385a419`, its CLI, Diana and
Apollo were on PYTHONPATH; pytest plugin autoload was disabled.

```sh
python -m pytest -q -ra tests/unit/domains/software/test_flashinfer.py \
 tests/contracts/installation/test_software_endpoint_recipe.py \
 examples/software/flashinfer_bench/diana_pipeline \
 examples/software/flashinfer_bench/evaluation_queue
```

**40 passed**, enabling ALPHADIANA_PI_BIN and ALPHAAPOLLO_PI_SDK_ROOT for the
installed Pi SDK. This includes real native Pi against a scripted provider,
independent rounds, inheritance, evaluation queue and failure classification.

```sh
python -m pytest -q -ra tests/unit/reasoning/runtime/test_external_pi.py \
 tests/unit/reasoning/runtime/test_external_pi_compaction.py \
 tests/unit/reasoning/runtime/test_external_pi_tokenize_retry.py \
 tests/unit/reasoning/runtime/test_external_agent_runtime.py
```

**260 passed, 26 skipped** in the initial invocation without native fixture
opt-ins. Re-running the last three files with ALPHAAPOLLO_TEST_PI_CLI and
ALPHAAPOLLO_PI_AGENT_LOOP_PATH enabled produced **174 passed**. The credentialed
live-provider test was not run. Counts overlap and must not be added together.

Ruff check/format passes for the software module, preparation workflow,
Diana pipeline, evaluation queue and software tests; `git diff --check` passes.
The shared Apollo Pi runtime and Workflow execution implementation still match
main. No running server experiment was changed by this branch synchronization.
New GPU, Python 3.10, clean-wheel and full-repository qualification were not run.
Diana's broader suite has one reproduced main-baseline MCP cleanup test failure;
its focused consumer suite passes. This is not an all-green full-stack claim.

Raw logs are retained outside Git, with SHA-256:

- `sync-apollo-20261118.log`: `8acdf1ef8529c26725b6179317606c4cd9838563070cd71b80ce51c5823005be`
- `sync-apollo-pi-20261118.log`: `3f4442aa9a76b9cff3bb4e2ef3e13f99497344ffe22a59f6f5317ef14c20343d`
- `sync-apollo-native-20261118.log`: `b4674d51dfdcf345b22d07253970361f861a7a6f43c890577e654df00198f59b`

Final pre-push refresh also includes main `ded36aa15d18a517bc7834459a712573040c317b`
(two ALE documentation commits). The refresh changes only
`docs/domains/math/ale.md`; runtime and tests are unchanged from the candidate
above. The documentation diff and whitespace checks pass, so the recorded
runtime checks apply unchanged.
