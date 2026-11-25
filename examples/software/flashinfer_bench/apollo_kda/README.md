# Apollo Pi with upstream KDA skills (experimental)

This independent entry point uses Apollo's ExternalAgentRuntime and PiSession.
It does not modify the Diana Pi pipeline or any running experiment. All additions
are local to the FlashInfer example. Keep experiment artifacts outside the checkout.

For an opt-in Jev choice between retained and fresh conversations, see
[Jev selection for the KDA loop](JEV.md). Jev is invoked only through that new
entry point. Fresh follow-up rounds include the public task and previous frozen
candidate alongside evaluation feedback.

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

For fresh sessions without a prompt profile, each revision includes the public
task, previous frozen source, and official feedback. Retained conversations
continue to receive only the new feedback. With the official prompt profile,
`"history_window": 2` enables the same recent-plus-best context policy as the
[Diana pipeline](../diana_pipeline/README.md#multi-round-context-and-stopping).
It requires `"reuse_session": false`; retaining a conversation would preserve
the older messages and defeat the intended bound. The default omits this option
and keeps all history. Each `input.json` records `metadata.history_rounds`.
This experimental option has CPU contract coverage; model quality and latency
need the separate comparison in [MULTIROUND.md](../MULTIROUND.md).

## NCU tools

The MCP server uses the stdio protocol supported by Apollo Pi, with no additional
Python MCP dependency. `ncu_profile(harness_source, question, kernel_name=None)` freezes a standalone
Python profiling harness, then calls an operator-configured launcher. The model
cannot choose launcher commands or GPU identifiers. An optional `kernel_name`
filter is retained in the immutable request for the operator launcher; it must
be passed as an argv value, never interpolated into a shell command. `ncu_report(run_id)` returns
the retained status and a bounded summary. Neither tool returns an official score.
Malformed JSON, non-object messages and envelopes missing a valid version or
method return JSON-RPC errors while the stdio server continues serving subsequent
messages. Valid notifications remain silent; tool failures continue to use the
existing `isError` response.

Tool discovery advertises the existing input bounds: `question` is 1–4,096
characters, an optional `kernel_name` is 1–256 characters, and a report ID is
exactly 32 lowercase hexadecimal characters. The harness limit is **1 MiB of
UTF-8 bytes**, not characters; candidate snapshot packaging must fit the same
limit. `launcher` must be an argv array of nonempty strings, as shown below.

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
The launcher scans log text in bounded chunks, preserving the same last 24,000
characters in `summary.txt`. Permission errors are detected anywhere in the log,
including across chunk boundaries; the original `ncu.log` is retained unchanged.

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
The CPU queue client's `--wait-seconds` must be finite and positive (default
600 seconds). Invalid bounds are rejected before publishing a diagnostic job.
Before publication, the client also checks the frozen harness SHA256 and 1 MiB
limit without normalizing line endings. A changed harness is rejected locally;
the worker independently verifies the same source identity on receipt.

### Queue delivery and recovery

The client publishes a complete inbox request without replacing an existing
request at that ID. Delivering the identical frozen request again preserves the
original file; conflicting contents are rejected. This is transport idempotence:
each new `ncu_profile` call still creates a fresh ID and independently runs the
profile. There is no result cache or repeated-call suppression. The inbox
filesystem must support same-directory hard links for atomic publication; a
publication error fails the launcher rather than falling back to overwrite.

Worker responses must carry the matching `id` and harness `sha256`, a `result`
object with a nonempty string `status`, an optional string `summary`, and optional
object-or-null `analysis`. The client validates these fields before writing its
local response artifacts. Missing summary and analysis remain supported. Extra
result fields and explicit failure statuses are preserved. An invalid response
remains in the outbox for diagnosis; it is not converted into a successful profile.

`--wait-seconds` bounds client polling and its final sleep; it does not cancel a
queued or running GPU job. A response arriving after the client exits does not
automatically update that attempt's retained timeout. Preserve both records when
diagnosing a late response. Scheduling and filesystem latency can still delay
process exit beyond the requested polling interval.

To stop the diagnostic worker, create `STOP` in **its diagnostic queue**. It
finishes the current job and checks the marker before starting another; remaining
requests stay in the inbox. This is separate from official evaluation stopping
and from the launcher's running-job deadline or lease checks.

Worker and MCP summary readers consume at most 24,000 characters, replacing
invalid UTF-8 only in the displayed diagnostic text. Raw files and structured
metrics remain unchanged. With the supplied launcher, this summary is already
the last 24,000 characters of `ncu.log`; custom launchers should produce a bounded
summary too, since downstream consumers keep only its first 24,000 characters.

## Scope of the first witness

The first test is one RMSNorm task, one generation round and unchanged official
Diana scoring. It tests integration, not evolving effectiveness. Cross-round
conversation support is composed from Apollo's existing implementation, but a
one-round run alone cannot validate the feedback-continuation path. Keep this
new attempt separate from the existing three-task, three-seed experiment.

## Python API integration (new runs only)

These changes are scoped to this FlashInfer example. Do not upgrade an in-flight
experiment. Use a new run identity; removing a loop guard changes its trajectory.

In the NCU MCP configuration, enable:

```json
{
  "snapshot_candidate": true
}
```

Keep the existing `report_root` and `launcher`. The MCP process inherits Pi's
workspace working directory. Each request freezes **only `main.py`** (no directory
mount or recursive upload), rejects symlinks/nonregular files, records its SHA256,
and packages it with the harness. The combined encoded harness is limited to
1 MiB. Inside the GPU sandbox, `import main` and `inspect.getsource` work against
real temporary `.py` files. Additional local modules are intentionally unsupported.
The existing sandbox, qpool fencing, RSS/wall limits and official scorer remain
operator-owned; this packaging does not grant the model more host access.

The repeated-call extension and profiling result cache are removed. Each model
request runs independently within the existing Pi call budget. Frozen earlier
experiments keep their original copied code and settings.

NCU reports are parsed by NVIDIA's `ncu_report` Python API, using the pinned
upstream `ncu_utils.dump_all_metrics` helper unchanged for every kernel launch.
The upstream key-metric list is retained; unavailable metrics remain null and
are not inferred from other hardware. Raw `.ncu-rep` and all-metric JSON remain
archived. The model receives structured data, not CLI text pages:

```text
ncu_report(run_id)                               # launch overview
ncu_report(run_id, action=0)                     # upstream key metrics + rules
ncu_report(run_id, action=0, metric="dram__*")    # collected matching metrics
```

Configure the operator-only `report_analysis_argv` with Python, `ncu_analysis.py`,
`--report {report}`, `--output {output}`, `--helpers <pinned-skill>/helpers`, and
`--api <ncu>/extras/python`. Parsing runs without GPU permission. A failed parser
is recorded as `report_analysis_error`; execution errors are preserved even when
partial reports can be parsed. No fallback silently sends the full CLI report.
The worker/queue transport carries `analysis` JSON plus the diagnostic harness
log. Private dispatchers must implement this producer contract before deployment.

CPU regression checks (from repository root):

```bash
python3 -m unittest discover -s examples/software/flashinfer_bench/apollo_kda -p 'test_*.py'
```

These tests cover transport and query behavior. A real `.ncu-rep` Python API
witness and independent model-task smoke are required for runtime acceptance.

The launcher passes `analysis.pending.json` through the configured `{output}`
placeholder and publishes `analysis.json` only after a successful parser exit
and JSON-object validation. A timeout, launch error or invalid output is retained
as `report_analysis_error` without replacing the profiling status or exit code.
Partial output stays in `analysis.pending.json` for diagnosis and is not returned
as available analysis. Operators must honor `{output}` rather than hard-code an
analysis filename. The raw report and parser log remain available.
