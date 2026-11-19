# Integration evidence — 2026-11-19

Base: Apollo main `468dfcd22`. Scope: this opt-in FlashInfer example only;
shared runtime, workflow, tools, scorer and running experiment remain unchanged.
The independent example is Class A; successful GPU profiling is a separate,
currently unmet acceptance condition, not an inferred pass from unit tests.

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

Real hardware limitation: a qpool-owned idle A100 PCIe40GB ran a seeded CUDA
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
