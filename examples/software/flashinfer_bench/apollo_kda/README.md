# Apollo Pi with upstream KDA skills (experimental)

This independent entry point uses Apollo's ExternalAgentRuntime and PiSession.
It does not modify the Diana Pi pipeline or any running experiment. All additions
are local to the FlashInfer example. Keep experiment artifacts outside the checkout.

`skills.lock.json` records the exact two gitlinks from NVlabs/kda. `skills.py ROOT`
fetches their original trees, including licenses and helper scripts, without editing
SKILL.md. It never installs skills globally. Review upstream scripts before execution.
The upstream hardware scope remains explicit: KernelWiki is Blackwell/Hopper-focused;
ncu-report-skill targets B200. Successful loading is not proof of A100 compatibility.

Pi's explicit `--skill PATH` loading works alongside disabled automatic discovery.
Only the two verified paths are passed. No Humanize dependency is introduced.

## Composition and isolation

`session.make_runtime(config)` composes existing Apollo `ExternalAgentRuntime`
and `PiSession`, with one retained workspace/conversation, explicit sampling,
context and turn limits. Pi retains its standard file/shell tools; the Apollo
Pi MCP extension additionally exposes `ncu_profile` and `ncu_report`. Skills are
explicitly loaded with `--skill` while automatic discovery remains disabled.
No global tool registry, shared runtime or other domain is modified.

`run_one.py CONFIG` consumes an operator-prepared single task (`task_id`,
`problem`, `metadata`), freezes `main.py`, and uses the existing Diana queue
client and feedback classification. By default, revisions continue the same Pi conversation. Set `reuse_session`
to `false` for a new Pi session each round while retaining the workspace. Set
`prompt_profile` to `official-baseline-pi-3x100x5-v1` to reuse the existing
Proposer/Tuner templates and provide prior candidate code and measured feedback. Official scoring remains external. This runner does not
provide a security boundary itself: launch it under the existing outer sandbox
and provide a nested sandboxed Pi executable. The Pi sandbox must exclude
benchmark data, reference solutions, operator credentials and the official
scoring queue. Do not point `pi_cli` at an unrestricted host process.

Prepare task metadata using the scorer's frozen dataset and its sandbox paths
(including `/dataset` for `dataset_root` in the current worker), not the host
location of that dataset. The worker compares the complete frozen binding and
rejects mismatches before evaluating the candidate. Preserve such failures and
use a new scoring request identity after correcting a path mapping; reuse the
exact candidate bytes rather than generating another candidate.

The runtime configuration supplies `run_id`, `rounds`, `model`, `provider`,
`thinking`, `max_turns`, `context_limit`, `sampling`, `system`, `pi_cli`,
`skills_directory`, `audit_directory`, `workspace_root`, `ncu_config`,
`output_directory`, `task_file`, `queue_directory`, and the existing explicit
`timing_protocol`. Optional `environment` overrides belong to the isolated Pi
process. Keep paths and credentials in private deployment configuration.

## NCU tools

The MCP server uses the stdio protocol supported by Apollo Pi, with no additional
Python MCP dependency. `ncu_profile(harness_source, question, kernel_name=None)` freezes a standalone
Python profiling harness, then calls an operator-configured launcher. The model
cannot choose launcher commands or GPU identifiers. An optional `kernel_name`
filter is retained in the immutable request for the operator launcher; it must
be passed as an argv value, never interpolated into a shell command. `ncu_report(run_id)` returns
the retained status and a bounded summary. Neither tool returns an official score.

For CPU-only agents, configure `ncu_mcp.py --config FILE` with:

```json
{
  "report_root": "/agent/reports",
  "launcher": ["python3", "/tools/queue_profile.py", "--queue", "/profile-queue"]
}
```

Mount only the diagnostic inbox writable and outbox read-only in the agent.
Run `profile_worker.py CONFIG` outside the agent sandbox. Its configuration has
`queue`, private `report_root`, and `launcher_config`. The latter configures
`ncu_launcher.py` with `report_root`, a `lease_check` argv, `sandbox_argv`,
`memory_bytes` and `timeout_seconds`. `{run}` in the sandbox argv resolves to
one operator-owned attempt directory. Bind that directory at `/output`, run NCU
with output `/output/report`, and run the supplied harness inside the isolated
GPU sandbox. Raw `.ncu-rep` and logs remain in that attempt directory.

The operator must fence an eligible qpool GPU and check that no foreign process
is present before and during profiling. The launcher checks the declared lease
command, enforces a deadline and a reactive process-tree RSS limit, and preserves
OOM, timeout, lost-lease and NCU errors as explicit failures. It does not acquire
cards itself. The guard is not a hard cgroup limit; use a hard cgroup when available.
Profile and officially time candidates in separate processes, never concurrently
on one card. This worker never consumes or rewrites official evaluation jobs.

If a real preflight proves profiling unavailable, worker config may instead
supply `unavailable_evidence` and `unavailable_reason`. The tool returns
`profiling_unavailable`, `stage=operator_preflight` and the evidence hash without
running the candidate. This must not be reported as a successful candidate profile.
An absent worker produces `profiling_queue_timeout`, not zero performance.

## Scope of the first witness

The first test is one RMSNorm task, one generation round and unchanged official
Diana scoring. It tests integration, not evolving effectiveness. Cross-round
conversation support is composed from Apollo's existing implementation, but a
one-round run alone cannot validate the feedback-continuation path. Keep this
new attempt separate from the existing three-task, three-seed experiment.

## Profiling integration v2 (new runs only)

These options are scoped to this FlashInfer example. Do not upgrade the checkout
or configuration of an in-flight experiment. Use a new run identity and record
these flags in its manifest; loop termination changes the search trajectory.
Existing settings continue to work without enabling the new guard or snapshot.

In the NCU MCP configuration, enable:

```json
{
  "snapshot_candidate": true,
  "deduplicate_profiles": true
}
```

Keep the existing `report_root` and `launcher`. The MCP process inherits Pi's
workspace working directory. Each request freezes **only `main.py`** (no directory
mount or recursive upload), rejects symlinks/nonregular files, records its SHA256,
and packages it with the harness. The combined encoded harness is limited to
1 MiB. Inside the GPU sandbox, `import main` and `inspect.getsource` work against
real temporary `.py` files. The model should not copy/base64 the candidate or use
absolute workspace imports. Additional local modules are intentionally unsupported.
The existing sandbox, qpool fencing, RSS/wall limits and official scorer remain
operator-owned; this packaging does not grant the model more host access.

With deduplication enabled, an identical packaged candidate/harness/kernel filter
reuses its completed diagnostic within that MCP process. The reply explicitly
sets `reused: true`; it is not a new measurement. Changing only the question does
not rerun identical code. Changes to candidate/harness/filter generate a new job.
Infrastructure, queue and GPU-availability failures are not cached. This cache
is diagnostic-only and is never used for official scoring or baseline timing.

Full textual reports are retained by `ncu_launcher.py`, transported unchanged by
`profile_worker.py` and `queue_profile.py`, and paged by:

```text
ncu_report(run_id, offset=0, limit=12000)
```

Follow `next_offset` until it is null. Offsets count Unicode characters; pages are
limited to24,000 characters. `full_report_available: false` honestly identifies
legacy summary-only artifacts; no missing text can be recovered from those alone.
The raw `.ncu-rep` stays in operator storage. The launcher defaults to
`ncu --import {report} --page details`; set operator-only `report_import_argv` if
NCU import must run inside a diagnostic container. It is an argv list, never a
model-selected command. Import failures remain explicit. Workerless deployments
and private dispatchers must adopt the same complete `report_text` response field;
updating only the MCP consumer cannot recover text discarded by an old worker.

In the FlashInfer runtime configuration, enable `repeat_guard: true`. This loads
only the adjacent `repeat_guard.mjs`, through Pi1.5's existing extension API.
After three identical tool results with unchanged candidate/harness files, the
next identical read/report/profile request is blocked with an actionable message.
Three ignored guard warnings request Pi's native tool-batch termination; Pi stops
only when all finalized tools in that batch request termination. Existing
`max_turns` is unchanged; blocked calls grant no extra budget and fabricate no
score. The candidate still must pass normal submission and official evaluation.
A different report offset or changed file is permitted. Simple literal
head/tail/cat/wc inspections of `.py` files are guarded too; arbitrary shell
commands are not cached or blocked based on their output. This is a bounded
repetition heuristic, not a guarantee of model improvement or a security boundary.

CPU regression checks (from repository root):

```bash
python3 -m unittest discover -s examples/software/flashinfer_bench/apollo_kda -p 'test_*.py'
node --test examples/software/flashinfer_bench/apollo_kda/test_repeat_guard.mjs
node examples/software/flashinfer_bench/apollo_kda/verify_pi_guard.mjs /path/to/installed/pi-coding-agent
```

The last command verifies actual Pi1.5 extension loading and tool-hook semantics
without model or GPU requests. The CPU transport tests use a synthetic NCU importer;
they verify lossless transport, not real GPU counter availability or effectiveness.
