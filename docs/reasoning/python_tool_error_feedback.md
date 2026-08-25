# Python tool error feedback and code repair (Issue #170)

This document records the v2 comparison, the standardized v3 model-facing
contract, and the evaluation plan for issue #170. It does not claim that this
change has already improved repair quality; that conclusion requires the matched
real-model experiment described below.

## V2 and pre-change V3 behavior reviewed

AlphaApollo v2's `execute_python_code()` returns `stdout`, `stderr`,
`returncode`, and `run_status` (`Finished`, `Timeout`, or `Error`). The tool
wrapper serializes those fields inside `<tool_response>`, and the Environment
appends the response as the next user message. The default environment budget is
three model steps, so a failed first attempt can be followed by a corrected
second attempt.

The v2 implementation also has known ambiguities: timeout uses `returncode=-1`,
syntax errors can be classified as forbidden imports, and the outer exception
path does not preserve the full result schema.

Before this change, v3 already forwarded a canonical Python `ToolResponse` with
raw `stdout`, `stderr`, and `exit_code`, and a failed result could already be sent
back to the model for another turn. The gap was narrower: production and offline
formatting did not expose one stable model-facing failure classification, there
were no matched generic/missing feedback controls, and reports could not
distinguish a successful next tool attempt from abandoning the tool and later
answering correctly. This change standardizes those pieces; it does not describe
the previous v3 behavior as a wholly missing repair loop.

## V3 contract

The shared production-default `differentiated` payload contains:

```json
{
  "ok": false,
  "status": "failed",
  "call_id": "call-1",
  "tool_id": "python",
  "stdout": "",
  "stderr": "Traceback ...",
  "exit_code": 1,
  "error": {
    "stage": "execute",
    "code": "nonzero_exit",
    "attempted": true
  }
}
```

The stable attempted-failure codes are:

| Stage | Code | Meaning |
| --- | --- | --- |
| `execute` | `nonzero_exit` | Python ran and returned a non-zero exit code |
| `timeout` | `execution_timeout` | The configured execution limit was reached |
| `execute` | `execution_cancelled` | The process was cancelled |
| `parse` / `policy` / `acquire` | existing typed code | The call was rejected before execution |

The observation is non-terminal. The runtime sends it to the next model turn,
while the audit metadata retains the complete canonical response. Production and
offline Python Environments use the same serializer, and host exception details
remain sanitized by the existing Environment capture boundary.

The `generic` and `missing` modes are experimental Python-only projections of
that canonical result. They never relabel or redact Bash, read, or another public
tool's failure; those tools retain the production `differentiated` payload in all
three Python feedback arms. Configuration also rejects a Python feedback arm
with `generic` or `missing` redaction unless an effective solver or LLM-verifier
role is actually granted the internal `python_code` tool.

## Retry policy

`tools.max_tool_calls` is the per-role, per-episode tool-attempt budget. In the
Python-only experiment it is therefore the Python attempt budget. It counts valid
and malformed tool calls, but not an over-budget refusal. A failed call does not
automatically execute the same code again: the model must revise the code in the
next turn. This keeps backend retry behavior separate from model repair behavior.

## Evaluation arms

The same tool, prompt, timeout, and attempt budget can be run under three
feedback conditions:

- `python_code`: differentiated feedback (production default)
- `python_code_generic_feedback`: Python failure details are redacted and replaced
  by the fixed message `Python execution failed`
- `python_code_missing_feedback`: the failure identity is retained but actionable
  Python failure details are withheld

`no_tool` is not a feedback ablation: it removes the tool and is therefore a
separate capability baseline. For the feedback experiment, use identical model,
problem, seed, decoding, and budget settings across the three Python conditions.
Report Python repair success for observed failed Python attempts, repair success by
failure type, attempts used, token cost, latency, and budget exhaustion. A Python
repair success requires the next Python attempt after a failed Python call to execute
successfully; an unrelated public-tool transition is not a repair. Merely producing
a final answer after a failure is reported separately as task correctness and is not
counted as code repair. The supplied AIME config measures naturally
occurring failures; a benchmark that deliberately supplies broken starter code
must be configured separately and is not silently simulated by the runtime.

Batch result ledgers carry an explicit `result_schema_version`. A pre-#170
`result.json` has no Python-only repair counters and is intentionally rerun rather
than silently treating the missing values as zero; this boundary is covered by a
resume regression test.

Cost-shaped result columns are also a materialized view of `traj.jsonl`. Every newly
persisted trajectory event carries `trajectory_schema_version`, while `result.json`
records that version together with a SHA-256 `trajectory_digest` and a separate
`metrics_reducer_version`. Resume and final-report generation always re-reduce the
digest-bound trajectory, so even a current-version `result.json` cannot silently
override the authoritative cost metrics. If only the materialized metrics or reducer
version are stale, Apollo repairs tool calls, failures, Python repairs, and token usage
without calling the model. Missing/old event evidence or a digest mismatch reruns the
cell rather than inventing unavailable measurements. Repairs are reduced within one
branch/role/round/tool stream, so a success in another vanilla round or a separate
graph replay remains a new invocation rather than an intra-agent Python repair.

Typed-error rows use the same reducer. If a later backend call fails, every earlier
completed model response and tool exchange is retained, and `result.json` records
`metrics_evidence_status: partial` because the failing call has no provider usage
response. Final-report generation still validates and re-reduces that trajectory;
it publishes the proven costs as lower bounds. A row whose evidence cannot be reduced
is marked `unavailable` and the final report refuses it instead of publishing zeros.

Evidence loss is reported, never assumed away. `DefaultEnvironment` deliberately does not
let a trajectory write failure abort a live run -- the model work is real and must not be
discarded -- so it records the failure on its CLOSED event instead. The reducer reads that
signal: a run that finished cleanly over a ledger with a reported lost event is published
as `partial` with a `metrics_evidence_gaps` list, never as `complete`, and resume reruns
the cell rather than reusing the lower bound. For the same reason each role's Environment
sink is tracked separately, so a production verifier can never suppress the only writer of
an offline solver's tool events.

A `ToolFailed` event without a canonical `tool_id` is accepted only when ingress
explicitly records a pre-execution parse rejection (`stage: parse`, `attempted: false`,
`canonicalization_status: rejected_before_resolution`). An execute-stage failure with
no tool identity is corrupt evidence and forces a rerun/report rejection rather than
being silently downgraded to a generic failure.

## Requirement checklist for PR #170

1. **V2/V3 review:** documented above and linked to the v2 tool, wrapper, and
   Environment path.
2. **Failure-feedback definition:** existing raw model-visible fields are
   standardized with `status`, `stage`, `code`, and `attempted` by a shared
   serializer used by production and offline Python Environments.
3. **Usefulness evaluation:** the three feedback arms are now expressible by
   configuration; a real model run is required before claiming a measured gain.
4. **Scope and tests:** taxonomy, budget semantics, sanitization boundary, unit
   tests, and the failed-then-repaired runtime test are specified here and in the
   corresponding test modules.
