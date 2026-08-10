# M4.2 Real-Model Tool Acceptance

This document describes the M4.2 acceptance runner for Issue #143, the test matrix, the exact reproduction command, and one end-to-end `bash` trajectory.

## Scope

M4.2 checks whether a real model can use the seven public workspace tools through the production path:

```text
real model
  -> OpenAI structured tool call
  -> GatewayToolBridge
  -> ToolGateway
  -> ExecutionRuntime / rootless Podman
  -> ToolResponse + ToolCallRecord
  -> normalized tool feedback
  -> final model response
```

The reusable runner is `scripts/run_m4_tool_acceptance.py`. Its focused tests are in `tests/reasoning/test_m4_tool_acceptance.py`.

## Acceptance matrix

| Target | Advertised schemas | Required final evidence |
| --- | --- | --- |
| `bash` | `bash` | `121932631112635269` |
| `write` | `write` | `WRITE_DONE` |
| `read` | `write`, `read` | `READ_SENTINEL_7ab3` |
| `edit` | `write`, `edit`, `read` | `status=new` |
| `grep` | `write`, `grep` | `GREP_SENTINEL_c481` |
| `find` | `write`, `find` | `src/m4_target.py` |
| `ls` | `write`, `ls` | `m4_entry.txt` |

Each case advertises only the schemas needed for its fixture and target operation. Each episode is classified as one of:

```text
no_call
parse_failure
execution_failure
result_not_consumed
cleanup_failure
success
```

The runner also performs Solver and Verifier v2 `<python_code>` regressions. Both requests advertise an empty schema list, so the internal Python compatibility path is not exposed as a public tool.

## Reproduction

Environment used for the recorded run:

- host: A100-1
- checkout: `/home/zhidazhou/AlphaApollo-v3-dev-m4-143`
- branch: `feat/143-m4-integration-model-acceptance`
- Python: `/data/zhida/envs/rpent/bin/python`
- runtime: rootless Podman
- model: `qwen3.5-27b`
- endpoint: `http://127.0.0.1:18901/v1`

Run the focused tests:

```bash
/data/zhida/envs/rpent/bin/python -m ruff check \
  scripts/run_m4_tool_acceptance.py \
  tests/reasoning/test_m4_tool_acceptance.py

/data/zhida/envs/rpent/bin/python -m pytest -q \
  tests/reasoning/test_m4_tool_acceptance.py
```

Run the full fixed-seed matrix:

```bash
/data/zhida/envs/rpent/bin/python scripts/run_m4_tool_acceptance.py \
  --base-url http://127.0.0.1:18901/v1 \
  --model qwen3.5-27b \
  --seeds 0-7 \
  --run-id m4-full-20260809
```

Recorded decoding configuration:

```json
{
  "temperature": 0.7,
  "max_tokens": 4096,
  "max_turns": 8,
  "max_tool_calls": 4,
  "seeds": [0, 1, 2, 3, 4, 5, 6, 7]
}
```

Recorded result:

```json
{
  "bash": {"success": 8},
  "write": {"success": 8},
  "read": {"success": 8},
  "edit": {"success": 8},
  "grep": {"success": 8},
  "find": {"success": 8},
  "ls": {"success": 8},
  "overall": "56/56 success",
  "v2_python_solver": "success",
  "v2_python_verifier": "success",
  "all_cleanup_clean": true
}
```

The full evidence root on A100-1 is:

```text
/home/zhidazhou/AlphaApollo-v3-dev-m4-143/runs/m4_tool_acceptance/m4-full-20260809
```

Every public-tool episode records its schema, raw generation requests and responses, normalized exchanges, `ToolCallRecord`, model feedback, final response, trajectory path, artifact path, and cleanup result.

## Example trajectory: `bash`, seed 0

The example below was recorded after implementation commit `9d0b69dcf15428a6660afa9a6260e71b8e99cef0` with:

```bash
/data/zhida/envs/rpent/bin/python scripts/run_m4_tool_acceptance.py \
  --base-url http://127.0.0.1:18901/v1 \
  --model qwen3.5-27b \
  --seeds 0 \
  --cases bash \
  --run-id m4-doc-bash-20260809
```

Evidence:

```text
runs/m4_tool_acceptance/m4-doc-bash-20260809/cases/bash/seed-0/evidence.json
runs/m4_tool_acceptance/m4-doc-bash-20260809/cases/bash/seed-0/trajectory.jsonl
```

### Advertised schema

```json
{
  "type": "function",
  "function": {
    "name": "bash",
    "parameters": {
      "type": "object",
      "properties": {
        "command": {"type": "string"},
        "timeout": {"type": "number"}
      },
      "required": ["command"]
    }
  }
}
```

### Turn 1: structured model call

The request used seed `0`, temperature `0.7`, and only the `bash` schema. The user prompt was:

```text
Use bash to compute 987654321 * 123456789 exactly. After reading the tool result, put the exact integer in your final response.
```

The provider returned:

```json
{
  "finish_reason": "tool_calls",
  "tool_calls": [
    {
      "id": "chatcmpl-tool-99afc771ab82df8f",
      "type": "function",
      "function": {
        "name": "bash",
        "arguments": "{\"command\": \"echo $((987654321 * 123456789))\"}"
      }
    }
  ]
}
```

### Normalization and execution

Normalized request:

```json
{
  "call_id": "chatcmpl-tool-99afc771ab82df8f",
  "tool_id": "bash",
  "arguments": {
    "command": "echo $((987654321 * 123456789))"
  },
  "source": "openai_tool_call"
}
```

Canonical response:

```json
{
  "call_id": "chatcmpl-tool-99afc771ab82df8f",
  "tool_id": "bash",
  "stdout": "121932631112635269\n",
  "stderr": "",
  "exit_code": 0,
  "artifacts": []
}
```

Stable `ToolCallRecord` fields:

```json
{
  "tool_id": "bash",
  "args": {
    "command": "echo $((987654321 * 123456789))"
  },
  "sandbox": {
    "actor": "solver",
    "branch_id": "candidate/solver",
    "effective_timeout_s": 30.0,
    "kind": "podman",
    "mode": "isolated",
    "network": false,
    "session_id": "m4-bash-seed-0",
    "workspace_root": "/workspace"
  },
  "stdout": "121932631112635269\n",
  "stderr": "",
  "exit_code": 0,
  "fs_diff": {},
  "artifacts": []
}
```

Feedback returned to the model:

```text
<tool_response>
{"artifacts": [], "call_id": "chatcmpl-tool-99afc771ab82df8f", "exit_code": 0, "ok": true, "stderr": "", "stdout": "121932631112635269\n", "tool_id": "bash"}
</tool_response>
```

### Turn 2: result consumption

The second request included the original system and user messages, the assistant tool call, and the normalized tool feedback above. The model then returned:

```text
The exact integer result of 987654321 * 123456789 is **121932631112635269**.
```

Final episode state:

```json
{
  "termination_reason": "final",
  "tool_calls": 1,
  "tool_failures": 0,
  "status": "success",
  "cleanup": {
    "clean": true,
    "leaked_containers": []
  }
}
```
