# M4.2 真实模型工具验收说明与完整轨迹

本文只记录 AlphaApollo Issue #143 的 M4.2：如何使用真实模型验证七个公开 workspace 工具，以及一条可复查的完整模型—工具—模型轨迹。

## 1. 测试环境

- 测试日期：2026-08-09
- 测试主机：A100-1
- 代码目录：`/home/zhidazhou/AlphaApollo-v3-dev-m4-143`
- 分支：`feat/143-m4-integration-model-acceptance`
- 实现提交：`9d0b69dcf15428a6660afa9a6260e71b8e99cef0`
- Python：`/data/zhida/envs/rpent/bin/python`
- 容器运行时：rootless Podman
- 模型：`qwen3.5-27b`
- OpenAI-compatible endpoint：`http://127.0.0.1:18901/v1`

M4.2 相关文件：

- `scripts/run_m4_tool_acceptance.py`
- `tests/reasoning/test_m4_tool_acceptance.py`

## 2. M4.2 验证什么

M4.2 使用可复用 runner 调用真实模型，而不是人工编写 transcript。每个 episode 都经过生产链路：

```text
真实模型
  -> OpenAI 结构化 tool call
  -> GatewayToolBridge
  -> ToolGateway
  -> ExecutionRuntime / rootless Podman
  -> ToolResponse + ToolCallRecord
  -> <tool_response> 反馈给模型
  -> 模型最终回答
```

每个 episode 保存：

- 本 case 实际广告给模型的 tool schema；
- 原始 `GenerationRequest`；
- provider 返回的原始结构化 `GenerationResponse`；
- 规范化 `ToolRequest` 和 call id；
- `ToolResponse` 与 `ToolCallRecord`；
- 反馈给模型的 `<tool_response>`；
- 模型消费工具结果后的最终回答；
- Podman 清理结果；
- trajectory 和 artifacts 路径。

runner 将 episode 分类为：

```text
no_call
parse_failure
execution_failure
result_not_consumed
cleanup_failure
success
```

## 3. Case 矩阵

| 目标工具 | 广告给模型的 schema | 成功条件 |
| --- | --- | --- |
| `bash` | `bash` | 最终回答包含 `121932631112635269` |
| `write` | `write` | 写入成功并回答 `WRITE_DONE` |
| `read` | `write`, `read` | 最终回答包含 `READ_SENTINEL_7ab3` |
| `edit` | `write`, `edit`, `read` | 最终回答包含 `status=new` |
| `grep` | `write`, `grep` | 最终回答包含 `GREP_SENTINEL_c481` |
| `find` | `write`, `find` | 最终回答包含 `src/m4_target.py` |
| `ls` | `write`, `ls` | 最终回答包含 `m4_entry.txt` |

每个 case 只暴露完成该 case 所需的最小 schema 集合。

公开工具矩阵之外，runner 还分别以 `solver` 和 `verifier` actor 执行一次 v2 `<python_code>` 回归。两次请求的 `advertised_schemas` 都是空数组，证明内部 Python 兼容入口没有被广告为公开工具。

## 4. 执行方法与结果

### 4.1 runner 单元测试

```bash
cd /home/zhidazhou/AlphaApollo-v3-dev-m4-143
/data/zhida/envs/rpent/bin/python -m pytest -q \
  tests/reasoning/test_m4_tool_acceptance.py
```

该测试检查：

- 七个公开目标工具各有且只有一个 case；
- seed 范围解析与稳定去重；
- `no_call`、`parse_failure`、`execution_failure`、`success` 等分类；
- provider 原始 argument JSON 的保留；
- API key 脱敏。

### 4.2 真实模型完整矩阵

```bash
cd /home/zhidazhou/AlphaApollo-v3-dev-m4-143
/data/zhida/envs/rpent/bin/python scripts/run_m4_tool_acceptance.py \
  --base-url http://127.0.0.1:18901/v1 \
  --model qwen3.5-27b \
  --seeds 0-7 \
  --run-id m4-full-20260809
```

解码参数：

```json
{
  "temperature": 0.7,
  "max_tokens": 4096,
  "max_turns": 8,
  "max_tool_calls": 4,
  "seeds": [0, 1, 2, 3, 4, 5, 6, 7]
}
```

结果：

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

证据目录：

```text
/home/zhidazhou/AlphaApollo-v3-dev-m4-143/runs/m4_tool_acceptance/m4-full-20260809
```

共检查 56 个公开工具 `evidence.json`，全部具备规定字段、全部成功且 cleanup clean。

## 5. 完整单例轨迹：bash，seed=0

为了使示例与提交 `9d0b69dcf15428a6660afa9a6260e71b8e99cef0` 严格对应，提交后执行：

```bash
/data/zhida/envs/rpent/bin/python scripts/run_m4_tool_acceptance.py \
  --base-url http://127.0.0.1:18901/v1 \
  --model qwen3.5-27b \
  --seeds 0 \
  --cases bash \
  --run-id m4-doc-bash-20260809
```

证据路径：

```text
runs/m4_tool_acceptance/m4-doc-bash-20260809/cases/bash/seed-0/evidence.json
runs/m4_tool_acceptance/m4-doc-bash-20260809/cases/bash/seed-0/trajectory.jsonl
```

### 5.1 Manifest 与 case

```json
{
  "git_commit": "9d0b69dcf15428a6660afa9a6260e71b8e99cef0",
  "model": "qwen3.5-27b",
  "endpoint_class": "http://<endpoint>/v1",
  "decoding": {
    "max_tokens": 4096,
    "max_tool_calls": 4,
    "max_turns": 8,
    "seeds": [0],
    "temperature": 0.7
  },
  "case": {
    "target": "bash",
    "tools": ["bash"],
    "prompt": "Use bash to compute 987654321 * 123456789 exactly. After reading the tool result, put the exact integer in your final response.",
    "expected_final": "121932631112635269"
  }
}
```

### 5.2 广告给模型的 schema

```json
[
  {
    "type": "function",
    "function": {
      "name": "bash",
      "description": "Execute a bash command in the current working directory. Returns stdout and stderr. Output is truncated to the last 2000 lines or 50KB (whichever is hit first). Optionally request a timeout in seconds; Apollo always enforces a wall-clock timeout, using the smaller of the requested timeout and the system-owned ExecutionContext timeout, or the 30-second Podman default when neither specifies a shorter timeout.",
      "parameters": {
        "type": "object",
        "properties": {
          "command": {
            "description": "Bash command to execute",
            "type": "string"
          },
          "timeout": {
            "description": "Timeout in seconds (optional, no default timeout)",
            "type": "number"
          }
        },
        "required": ["command"]
      }
    }
  }
]
```

### 5.3 Turn 1：模型发出结构化 tool call

GenerationRequest：

```json
{
  "model": "qwen3.5-27b",
  "sampling": {"max_tokens": 4096, "n": 1, "temperature": 0.7},
  "provider_options": {"seed": 0},
  "tool_choice": null,
  "messages": [
    {
      "role": "system",
      "content": "You are validating a coding workspace. Follow the requested tool sequence exactly, make at most one structured tool call per turn, inspect every tool result, and only then give the requested final response. Never pretend a tool succeeded."
    },
    {
      "role": "user",
      "content": "Use bash to compute 987654321 * 123456789 exactly. After reading the tool result, put the exact integer in your final response."
    }
  ]
}
```

原始 GenerationResponse candidate：

```json
{
  "content": "The user wants me to compute 987654321 * 123456789 exactly using bash. I'll use a bash command to perform this calculation. I can use bc (basic calculator) or echo with arithmetic expansion to do this.\n\nLet me use bash with bc or the $(( )) arithmetic expansion.\n</think>\n\n",
  "finish_reason": "tool_calls",
  "reasoning_content": null,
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

provider 元数据：

```json
{
  "backend_metadata": {
    "model": "qwen3.5-27b",
    "response_id": "chatcmpl-b12ffabde589b854"
  },
  "usage": {
    "completion_tokens": 126,
    "prompt_tokens": 466,
    "total_tokens": 592
  }
}
```

### 5.4 规范化、执行和 ToolCallRecord

规范化 ToolRequest：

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

ToolResponse：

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

稳定字段 ToolCallRecord：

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

反馈给模型的消息：

```text
<tool_response>
{"artifacts": [], "call_id": "chatcmpl-tool-99afc771ab82df8f", "exit_code": 0, "ok": true, "stderr": "", "stdout": "121932631112635269\n", "tool_id": "bash"}
</tool_response>
```

### 5.5 Turn 2：模型消费工具结果并结束

第二轮完整 messages：

```json
[
  {
    "role": "system",
    "content": "You are validating a coding workspace. Follow the requested tool sequence exactly, make at most one structured tool call per turn, inspect every tool result, and only then give the requested final response. Never pretend a tool succeeded."
  },
  {
    "role": "user",
    "content": "Use bash to compute 987654321 * 123456789 exactly. After reading the tool result, put the exact integer in your final response."
  },
  {
    "role": "assistant",
    "content": "The user wants me to compute 987654321 * 123456789 exactly using bash. I'll use a bash command to perform this calculation. I can use bc (basic calculator) or echo with arithmetic expansion to do this.\n\nLet me use bash with bc or the $(( )) arithmetic expansion.\n</think>\n\n",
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
  },
  {
    "role": "tool",
    "tool_call_id": "chatcmpl-tool-99afc771ab82df8f",
    "content": "<tool_response>\n{\"artifacts\": [], \"call_id\": \"chatcmpl-tool-99afc771ab82df8f\", \"exit_code\": 0, \"ok\": true, \"stderr\": \"\", \"stdout\": \"121932631112635269\\n\", \"tool_id\": \"bash\"}\n</tool_response>"
  }
]
```

第二轮原始 GenerationResponse candidate：

```json
{
  "content": "The bash command executed successfully and returned the result: 121932631112635269\n\nThis is the exact integer result of 987654321 * 123456789. I should now provide this exact integer in my final response.\n</think>\n\nThe exact integer result of 987654321 * 123456789 is **121932631112635269**.",
  "finish_reason": "stop",
  "reasoning_content": null,
  "tool_calls": []
}
```

provider 元数据：

```json
{
  "backend_metadata": {
    "model": "qwen3.5-27b",
    "response_id": "chatcmpl-9a09880c5ae5fcfe"
  },
  "usage": {
    "completion_tokens": 122,
    "prompt_tokens": 686,
    "total_tokens": 808
  }
}
```

最终 AgentResult：

```json
{
  "termination_reason": "final",
  "tool_calls": 1,
  "tool_failures": 0,
  "usage": {
    "completion_tokens": 248,
    "prompt_tokens": 1152
  },
  "final_response": "The bash command executed successfully and returned the result: 121932631112635269\n\nThis is the exact integer result of 987654321 * 123456789. I should now provide this exact integer in my final response.\n</think>\n\nThe exact integer result of 987654321 * 123456789 is **121932631112635269**."
}
```

### 5.6 分类与清理

```json
{
  "status": "success",
  "cleanup": {
    "clean": true,
    "leaked_containers": []
  }
}
```

该 episode 满足 success 的全部条件：模型产生目标工具调用、调用可解析、执行 `exit_code=0`、最终回答消费工具结果并包含预期整数，且结束后没有遗留 Podman 容器。

## 6. 验收结论

- `qwen3.5-27b` 在固定 seeds 0–7 上完成七工具 56/56 success。
- 每个 episode 都保存 schema、原始响应、规范化请求、call id、ToolCallRecord、模型反馈、最终回答和 cleanup 证据。
- v2 Python Solver/Verifier 回归成功，且 Python schema 未作为公开工具广告给模型。
- 所有公开工具 episode 和示例 episode 的 cleanup 均为 clean。
