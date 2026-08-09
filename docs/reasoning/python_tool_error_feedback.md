# Python tool error feedback and code repair (Issue #170)

This document records the v2 comparison, the v3 model-facing contract, and the
evaluation plan for restoring the Python code-repair loop.

## V2 behavior reviewed

AlphaApollo v2's `execute_python_code()` returns `stdout`, `stderr`,
`returncode`, and `run_status` (`Finished`, `Timeout`, or `Error`). The tool
wrapper serializes those fields inside `<tool_response>`, and the Environment
appends the response as the next user message. The default environment budget is
three model steps, so a failed first attempt can be followed by a corrected
second attempt.

The v2 implementation also has known ambiguities: timeout uses `returncode=-1`,
syntax errors can be classified as forbidden imports, and the outer exception
path does not preserve the full result schema. V3 therefore adopts the behavior
of model-visible differentiated feedback without copying those ambiguities.

## V3 contract

The default `differentiated` feedback payload contains:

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
while the audit metadata retains the complete canonical response. Host exception
details are sanitized by the existing Environment capture boundary.

## Retry policy

`tools.max_tool_calls` is the per-episode Python attempt budget. It counts valid
and malformed tool calls, but not an over-budget refusal. A failed call does not
automatically execute the same code again: the model must revise the code in the
next turn. This keeps backend retry behavior separate from model repair behavior.

## Evaluation arms

The same tool, prompt, timeout, and attempt budget can be run under three
feedback conditions:

- `python_code`: differentiated feedback (production default)
- `python_code_generic_feedback`: a generic failure message with details redacted
- `python_code_missing_feedback`: the failure identity is retained but actionable
  details are withheld

`no_tool` is not a feedback ablation: it removes the tool and is therefore a
separate capability baseline. For the feedback experiment, use identical model,
problem, seed, decoding, and budget settings across the three Python conditions.
Report repair success for observed failed attempts, repair success by failure
type, attempts used, token cost, latency, and budget exhaustion. A repair success
requires the next tool attempt after a failure to execute successfully; merely
producing a final answer after a failure is reported separately as task correctness
and is not counted as code repair. The supplied AIME config measures naturally
occurring failures; a benchmark that deliberately supplies broken starter code
must be configured separately and is not silently simulated by the runtime.

## Requirement checklist for PR #170

1. **V2/V3 review:** documented above and linked to the v2 tool, wrapper, and
   Environment path.
2. **Model-visible failures:** implemented by the shared tool-response payload
   and used by both production and offline Python Environments.
3. **Usefulness evaluation:** the three feedback arms are now expressible by
   configuration; a real model run is required before claiming a measured gain.
4. **Scope and tests:** taxonomy, budget semantics, sanitization boundary, unit
   tests, and the failed-then-repaired runtime test are specified here and in the
   corresponding test modules.
