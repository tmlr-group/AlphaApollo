# Integration evidence — 2026-11-19

Base: Apollo main `468dfcd22`. Scope: this opt-in FlashInfer example only;
shared runtime, workflow, tools, scorer and running experiment remain unchanged.
The independent example is Class A; successful GPU profiling is a separate,
separate acceptance condition, not an inferred pass from unit tests.
The later operator-controlled profiling witness below supersedes the initial
permission failure only for that isolated invocation.

Completed checks:

- Eight local regression checks passed, including real stdio MCP initialization,
  tool discovery/calls, source identity rejection, missing-worker timeout,
  and explicit operator-preflight failure (no numerical score).
- Real Pi 1.5.0 RPC discovered both original skills with automatic skill discovery
  disabled and explicit paths supplied. Neither upstream SKILL.md was edited.
- Real Pi 1.5.0 SDK loaded Apollo's actual MCP extension and our actual stdio
  server; active tool names include both `ncu_profile` and `ncu_report`.
  This regression covers an observed first-attempt failure: listing only the
  builtin tools filtered out the registered NCU tools. The explicit allowlist
  now includes both extension names. This SDK check makes no model request.
- Independent agent executed the documented remote CPU environment witness:
  exit0, `APOLLO_KDA_CPU_ENV_PASS`; actual Apollo runtime/session construction,
  skill git identities, explicit argv and absence of CUDA devices checked.
- Linux memory guard checks: normal exit, intentional 96MiB allocation against
  a32MiB reactive limit (`runtime_oom_na`), and deadline (`runtime_timeout_na`).
  These are explicit failures, not zero scores. Production smoke limit is32GiB.
- A two-round regression preserves the same runtime scope and serializes the
  structured Diana feedback into the next prompt. This uses recorded-shape
  fixtures, not a claim that a real two-round GPU experiment completed.
- Ruff check/format and diff whitespace checks pass.

Initial hardware limitation: a qpool-owned idle A100 PCIe40GB ran a seeded CUDA
operation successfully, but NCU2025.1.1 returned `ERR_NVGPUCTRPERM` because GPU
performance counters require administrator access. No driver setting was changed.
The tool reports this real preflight failure with an evidence hash. No candidate
profile or profiler-guided speedup is claimed.

The first generation attempt was stopped after discovering the tool allowlist
issue, before official scoring. Its inputs, raw model responses and stop reason
are preserved. The corrected attempt uses a new identity and fresh workspace.
Neither attempt belongs to the existing three-task, three-seed result set.
A completed one-task official score will be recorded separately; this document
is not evidence that generation or official evaluation has finished.

Local regression scripts and raw machine-specific deployment evidence are kept
outside the repository, following the user's preference not to publish tests,
credentials or machine paths. No tests were disabled to obtain these results.

## Operator-controlled counter access witness

After explicit authorization, an A100 with driver 610.43.02 and NCU 2025.1.1
produced a real report from the unchanged Pi-submitted Triton profiling harness.
The normal-user and CAP_PERFMON-only probes still returned ERR_NVGPUCTRPERM.
The working path used an isolated mount/PID/network/IPC/UTS sandbox, then dropped
to the ordinary user with only CAP_SYS_ADMIN retained for profiling. A seccomp
filter rejected mount, namespace switching, kernel-module operations and ptrace.
Only the qpool-assigned GPU device and the private output directory were exposed.
The driver restriction remained RmProfilingAdminOnly=1; no global module setting,
sudoers entry, binary file capability or model service was changed.

The unchanged harness completed with exit 0, about 1.10 GB peak process-tree RSS
under a 32 GiB reactive limit, and 10.71 seconds wall time under a 120 second
limit. NCU collected the fused RMSNorm kernel over ten passes; its 96,400-byte
report was successfully imported and contained actual counter metrics.
Harness SHA256: `8a858df09cd750d65e08f3c633a67c00da92eeabb95ef739403bb273cdffa5e6`.
Report SHA256: `cb852f992600e4ab26701a7da8902fd059f98ffd6c3732b106d040991e7fef0c`.

This diagnostic replay used Python 3.10 / Torch 2.11+cu130, not the frozen official
scorer environment. It is evidence of counter access and profiling, not an official
speed score or proof of evolving improvement. The original failed tool responses
remain unchanged. Automatic MCP-worker activation is separate from this manual,
operator-supervised invocation; Pi itself was not granted elevated privileges.

## Profiling integration v2 — 2026-11-20

Base: `d13ebdf1a` (current main when implementation started). Scope: only this
example directory; no shared Apollo/Pi code, model/scoring/budget changes or live
experiment deployment. Class A independent opt-in example integration under
DEVELOPMENT.md; old runs remain pinned. New manifests must identify guard use.

Implementation split: candidate packaging; complete report transport/pagination;
repetition protection; transport regressions; Pi contract and operating guidance.

Observed local checks: Python3.12 stdlib unittest9 tests passed; Node built-in
runner2 tests passed; actual installed Pi1.5.0 loader/ExtensionRunner witness
`PI_1_5_GUARD_CONTRACT_PASS`; Ruff0.15.6 affected-directory check and format.
Tests cover frozen imports from a separate cwd, real inspect source, symlink and
size rejection, Unicode reports over24k through worker→queue→MCP, old summaries,
invalid offsets, caching invalidation and infrastructure retry, repeated reads,
changed files, distinct pages, read-only shell inspection and batch-stop signals.

The first plain `uv run` attempted project dependency resolution and failed on
existing mutually incompatible Robotics transformer extras. No product dependency
or lockfile was changed; checks use `uv run --no-project` with pinned Ruff and
stdlib unittest. Full repository/Robotics suites and GPU profiling were not run:
the changed example has no shared imports into those domains, and the current
GPU experiment must remain undisturbed. CPU fixture success is not a claimed
new real-GPU or research-effectiveness result.

## Python API integration — 2026-11-20

Class A independent example, based on e909e3f92. Removed the repeat-guard
extension and diagnostic cache; removed full-text paging and its model guidance.
The minimal main.py/skills/NCU invocation instructions and existing task budget
remain. Upstream skills/helpers are unchanged. New operator parser invokes the
NVIDIA Python API and upstream dump_all_metrics for all launches; structured
queries select launch and metric names/globs. No shared modules were edited.

Local Python unittest9 checks and affected-directory Ruff pass. The independent
A100-2 CPU doc witness passed with real Pi1.5.0 and no repeat extension. An
existing raw seeded Triton NCU report parsed successfully into5 actions. This
is a real parser witness, not evidence that a new model task has completed.
NCU2025.1.1 lacks rule_results_as_dicts; missing rule support is explicitly
reported and never replaced by invented diagnostics or a full-text fallback.
New GPU witness and one-task smoke are tracked separately in the private
flashinfer-apollo-kda-api-20261120 run; old experiments remain unchanged.

Single-task acceptance subsequently passed: independent A10040GB seeded Triton
profile parsed by NVIDIA Python API, then RMSNorm seed0 one round, official7/7
correctness. Native evidence:14 assistant calls,3 profiling jobs,5 structured
metric queries; no offset pagination. Two queries omitted action and returned
explicit parameter errors before the model corrected them; failures retained.
The original NCU skill was read. Ten local tests and Ruff passed. This establishes
integration only, not better evolving performance. Runtime files were SHA256
matched to7103eb286 before acceptance; only this evidence paragraph changed after.

## Diagnostic reliability checks — 2026-11-23

The sections above are historical witnesses, including superseded cache/guard
designs and the earlier decision to keep local tests outside the repository.
Current CPU regressions are committed beside this example. Use README.md for
the current operator contract; do not interpret historical test counts or
profiling witnesses as validation of a later candidate.

Baseline: `73aa1445406204b544640ca90a0e4f94e5b41bbe` on
`feat/flashinfer-apollo-kda`. Source/test candidate:
`756ab0b4ac3fc49f66a05d3f9d96a62a15198da1`; the subsequent README update changes
guidance only. Scope is NCU input/discovery validation, diagnostic queue delivery
and responses, worker STOP boundaries, and bounded summary reads. No runtime
skill content or pins, multi-round prompts, scorer, GPU lease/memory guard, or
active experiment was changed by this diagnostic patch series.

Class B for argument/error contracts and diagnostic stopping/identity behavior.
Delivery is to the feature branch; this record does not claim main integration
or independent human approval.

Observed environment: macOS ARM64, Python 3.13.18, CPU-only. Checks from the
repository root, using an existing test environment:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover \
  -s examples/software/flashinfer_bench/apollo_kda -p 'test_*.py'
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
  -q -ra -p no:cacheprovider examples/software/flashinfer_bench/apollo_kda --tb=short
ruff check examples/software/flashinfer_bench/apollo_kda
ruff format --check examples/software/flashinfer_bench/apollo_kda
```

Observed results: 51 unittest tests passed; pytest reported 51 tests and 59
subtests passed. Ruff check and format passed for all 22 Python files. The stdlib
unittest command needs no Apollo/Diana installation; pytest and Ruff are optional
test-environment tools, not new runtime dependencies.

Coverage includes real CPU launcher and stdio subprocesses, exact UTF-8 byte
limits, deterministic fractional polling deadlines, eight competing inbox
publishers, malformed/identity-mismatched responses, late response evidence,
operator-preflight worker stopping, and bounded reads that retain raw log bytes.
Profiling remains independent for repeated model calls. Parser tests use fixtures;
they do not establish compatibility with a native NVIDIA parser installation.

Not run: GPU profiling, official benchmark scoring, native NVIDIA report parsing,
live Pi/model integration, or Python 3.10. No GPU/server access was available in
this local check. These results establish CPU behavior only; they do not measure
kernel speedup, evolving quality, or Apollo-versus-Pi performance. New runtime
acceptance still needs an isolated deployment and the corresponding GPU/model
witnesses; preserve existing experiment identities and evidence.
