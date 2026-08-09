# M4.1 与 M4.2 测试说明及完整轨迹

本文记录 AlphaApollo Issue #143 的 M4.1 与 M4.2 如何测试、如何复现，以及各自一条完整的端到端轨迹。

## 1. 测试对象与环境

- 测试日期：2026-08-09
- 测试主机：A100-1
- 代码目录：`/home/zhidazhou/AlphaApollo-v3-dev-m4-143`
- A100 分支：`feat/143-m4-integration-model-acceptance`
- 实现提交：`9d0b69dcf15428a6660afa9a6260e71b8e99cef0`
- Python：`/data/zhida/envs/rpent/bin/python`
- 容器运行时：rootless Podman
- 模型：`qwen3.5-27b`
- OpenAI-compatible endpoint：`http://127.0.0.1:18901/v1`

相关实现和测试文件：

- `tests/common/execution/test_m4_all_tools_integration.py`
- `scripts/run_m4_tool_acceptance.py`
- `tests/reasoning/test_m4_tool_acceptance.py`

A100 无法直接连接 Docker Hub，因此测试前从主机已有的 Docker 镜像制作了一个满足生产 Podman profile 要求的本地镜像，并标记为 `python:3.11-slim`。该镜像具备 `sh`、`bash`、`python`、`grep`、`find`、`sed` 等命令，且没有会干扰生产启动命令的 entrypoint。此操作只准备测试环境，没有修改 AlphaApollo 生产代码。

## 2. M4.1：七个公开工具的生产链路集成测试

### 2.1 测试目标

M4.1 验证以下生产链路，而不是直接调用工具 adapter：

```text
OpenAI 结构化 tool call
  -> GatewayToolBridge
  -> ToolGateway
  -> ExecutionRuntime / ExecutionRuntimeSession
  -> rootless Podman sandbox
  -> workspace tool adapter
  -> ToolResponse + ToolCallRecord
  -> 规范化 <tool_response> 模型反馈
```

测试覆盖全部七个公开工具：

```text
read, bash, edit, write, grep, find, ls
```

具体场景按下列顺序执行：

```text
write -> read -> edit -> grep -> find -> ls -> bash
```

此外还创建一个独立 verifier actor，尝试读取 solver 的文件，以验证 actor 之间的 workspace 隔离。

### 2.2 测试设计

测试包含两层：

1. 确定性测试使用 `_LocalWorkspaceBackend`，但仍经过真实的 `GatewayToolBridge`、`ToolGateway` 和 `ExecutionRuntime`，用于在普通 CI 中稳定检查参数规范化、响应、记录、allowlist、会话复用和隔离语义。
2. opt-in 集成测试使用真实 rootless Podman，检查容器实际创建、两个 actor 同时隔离运行以及测试结束后的清理。

关键设置：

```python
PUBLIC_TOOL_IDS = ("read", "bash", "edit", "write", "grep", "find", "ls")

solver_context = ExecutionContext(
    session_id="m4-all-tools",
    branch_id="candidate/solver",
    actor="solver",
    mode="isolated",
    timeout_s=20,
)

verifier_context = ExecutionContext(
    session_id="m4-all-tools",
    branch_id="candidate/verifier",
    actor="verifier",
    mode="isolated",
    timeout_s=20,
)
```

solver 的七次调用复用同一个持久 workspace；verifier 因 actor 和 branch 不同而获得另一个 workspace。

### 2.3 执行命令

确定性测试：

```bash
cd /home/zhidazhou/AlphaApollo-v3-dev-m4-143
/data/zhida/envs/rpent/bin/python -m pytest -q \
  tests/common/execution/test_m4_all_tools_integration.py \
  tests/reasoning/test_m4_tool_acceptance.py \
  -k 'not real_podman'
```

结果：

```text
6 passed, 1 deselected
```

真实 Podman 测试：

```bash
cd /home/zhidazhou/AlphaApollo-v3-dev-m4-143
ALPHAAPOLLO_RUN_REAL_PODMAN=1 \
  /data/zhida/envs/rpent/bin/python -m pytest -q \
  tests/common/execution/test_m4_all_tools_integration.py
```

结果：

```text
2 passed in 9.85s
```

相关生产链路回归测试：

```bash
/data/zhida/envs/rpent/bin/python -m pytest -q \
  tests/common/environment/test_gateway_tool_bridge.py \
  tests/common/execution/test_runtime.py \
  tests/reasoning/test_structured_tool_loop.py \
  tests/common/generation/test_tool_call_transport.py \
  tests/reasoning/test_m4_tool_acceptance.py \
  tests/common/execution/test_m4_all_tools_integration.py \
  -k 'not real_podman'
```

结果：

```text
70 passed, 1 deselected
```

### 2.4 M4.1 完整轨迹

下面是 2026-08-09 在 A100-1 上重新执行真实 Podman 场景得到的一条完整稳定字段轨迹。`wall_clock_s` 和 `sandbox_time_s` 等每次运行都会变化的计时字段不作为验收断言；其余请求、响应、sandbox 元数据、错误和模型反馈完整列出。

容器生命周期：

```json
{
  "containers_before": 0,
  "containers_while_open": 2,
  "containers_after": 0
}
```

所有 solver 记录共享以下 sandbox 元数据：

```json
{
  "kind": "podman",
  "workspace_root": "/workspace",
  "network": false,
  "effective_timeout_s": 20,
  "session_id": "m4-all-tools",
  "branch_id": "candidate/solver",
  "actor": "solver",
  "mode": "isolated"
}
```

#### 步骤 1：write

```json
{
  "request": {
    "call_id": "m4-write",
    "tool_id": "write",
    "arguments": {
      "path": "src/example.py",
      "content": "value = 1\nprint(value)\n"
    },
    "source": "openai_tool_call"
  },
  "response": {
    "call_id": "m4-write",
    "tool_id": "write",
    "stdout": "Successfully wrote 23 bytes to src/example.py\n",
    "stderr": "",
    "exit_code": 0,
    "artifacts": []
  },
  "record": {
    "tool_id": "write",
    "args": {
      "path": "src/example.py",
      "content": "value = 1\nprint(value)\n"
    },
    "stdout": "Successfully wrote 23 bytes to src/example.py\n",
    "stderr": "",
    "exit_code": 0,
    "fs_diff": {},
    "artifacts": []
  },
  "model_feedback": "<tool_response>\n{\"artifacts\": [], \"call_id\": \"m4-write\", \"exit_code\": 0, \"ok\": true, \"stderr\": \"\", \"stdout\": \"Successfully wrote 23 bytes to src/example.py\\n\", \"tool_id\": \"write\"}\n</tool_response>"
}
```

#### 步骤 2：read

```json
{
  "request": {
    "call_id": "m4-read",
    "tool_id": "read",
    "arguments": {"path": "src/example.py"},
    "source": "openai_tool_call"
  },
  "response": {
    "call_id": "m4-read",
    "tool_id": "read",
    "stdout": "value = 1\nprint(value)\n",
    "stderr": "",
    "exit_code": 0,
    "artifacts": []
  },
  "record": {
    "tool_id": "read",
    "args": {"path": "src/example.py"},
    "stdout": "value = 1\nprint(value)\n",
    "stderr": "",
    "exit_code": 0,
    "fs_diff": {},
    "artifacts": []
  },
  "model_feedback": "<tool_response>\n{\"artifacts\": [], \"call_id\": \"m4-read\", \"exit_code\": 0, \"ok\": true, \"stderr\": \"\", \"stdout\": \"value = 1\\nprint(value)\\n\", \"tool_id\": \"read\"}\n</tool_response>"
}
```

#### 步骤 3：edit

```json
{
  "request": {
    "call_id": "m4-edit",
    "tool_id": "edit",
    "arguments": {
      "path": "src/example.py",
      "edits": [{"oldText": "value = 1", "newText": "value = 42"}]
    },
    "source": "openai_tool_call"
  },
  "response": {
    "call_id": "m4-edit",
    "tool_id": "edit",
    "stdout": "Successfully replaced 1 block(s) in src/example.py.\n",
    "stderr": "",
    "exit_code": 0,
    "artifacts": []
  },
  "record": {
    "tool_id": "edit",
    "args": {
      "path": "src/example.py",
      "edits": [{"oldText": "value = 1", "newText": "value = 42"}]
    },
    "stdout": "Successfully replaced 1 block(s) in src/example.py.\n",
    "stderr": "",
    "exit_code": 0,
    "fs_diff": {},
    "artifacts": []
  },
  "model_feedback": "<tool_response>\n{\"artifacts\": [], \"call_id\": \"m4-edit\", \"exit_code\": 0, \"ok\": true, \"stderr\": \"\", \"stdout\": \"Successfully replaced 1 block(s) in src/example.py.\\n\", \"tool_id\": \"edit\"}\n</tool_response>"
}
```

#### 步骤 4：grep

```json
{
  "request": {
    "call_id": "m4-grep",
    "tool_id": "grep",
    "arguments": {"pattern": "value = 42", "path": ".", "literal": true},
    "source": "openai_tool_call"
  },
  "response": {
    "call_id": "m4-grep",
    "tool_id": "grep",
    "stdout": "src/example.py:1: value = 42",
    "stderr": "",
    "exit_code": 0,
    "artifacts": []
  },
  "record": {
    "tool_id": "grep",
    "args": {"pattern": "value = 42", "path": ".", "literal": true},
    "stdout": "src/example.py:1: value = 42",
    "stderr": "",
    "exit_code": 0,
    "fs_diff": {},
    "artifacts": []
  },
  "model_feedback": "<tool_response>\n{\"artifacts\": [], \"call_id\": \"m4-grep\", \"exit_code\": 0, \"ok\": true, \"stderr\": \"\", \"stdout\": \"src/example.py:1: value = 42\", \"tool_id\": \"grep\"}\n</tool_response>"
}
```

#### 步骤 5：find

```json
{
  "request": {
    "call_id": "m4-find",
    "tool_id": "find",
    "arguments": {"pattern": "**/*.py", "path": "."},
    "source": "openai_tool_call"
  },
  "response": {
    "call_id": "m4-find",
    "tool_id": "find",
    "stdout": "src/example.py",
    "stderr": "",
    "exit_code": 0,
    "artifacts": []
  },
  "record": {
    "tool_id": "find",
    "args": {"pattern": "**/*.py", "path": "."},
    "stdout": "src/example.py",
    "stderr": "",
    "exit_code": 0,
    "fs_diff": {},
    "artifacts": []
  },
  "model_feedback": "<tool_response>\n{\"artifacts\": [], \"call_id\": \"m4-find\", \"exit_code\": 0, \"ok\": true, \"stderr\": \"\", \"stdout\": \"src/example.py\", \"tool_id\": \"find\"}\n</tool_response>"
}
```

#### 步骤 6：ls

```json
{
  "request": {
    "call_id": "m4-ls",
    "tool_id": "ls",
    "arguments": {"path": "src"},
    "source": "openai_tool_call"
  },
  "response": {
    "call_id": "m4-ls",
    "tool_id": "ls",
    "stdout": "example.py",
    "stderr": "",
    "exit_code": 0,
    "artifacts": []
  },
  "record": {
    "tool_id": "ls",
    "args": {"path": "src"},
    "stdout": "example.py",
    "stderr": "",
    "exit_code": 0,
    "fs_diff": {},
    "artifacts": []
  },
  "model_feedback": "<tool_response>\n{\"artifacts\": [], \"call_id\": \"m4-ls\", \"exit_code\": 0, \"ok\": true, \"stderr\": \"\", \"stdout\": \"example.py\", \"tool_id\": \"ls\"}\n</tool_response>"
}
```

#### 步骤 7：bash

```json
{
  "request": {
    "call_id": "m4-bash",
    "tool_id": "bash",
    "arguments": {"command": "cat /workspace/src/example.py"},
    "source": "openai_tool_call"
  },
  "response": {
    "call_id": "m4-bash",
    "tool_id": "bash",
    "stdout": "value = 42\nprint(value)\n",
    "stderr": "",
    "exit_code": 0,
    "artifacts": []
  },
  "record": {
    "tool_id": "bash",
    "args": {"command": "cat /workspace/src/example.py"},
    "stdout": "value = 42\nprint(value)\n",
    "stderr": "",
    "exit_code": 0,
    "fs_diff": {},
    "artifacts": []
  },
  "model_feedback": "<tool_response>\n{\"artifacts\": [], \"call_id\": \"m4-bash\", \"exit_code\": 0, \"ok\": true, \"stderr\": \"\", \"stdout\": \"value = 42\\nprint(value)\\n\", \"tool_id\": \"bash\"}\n</tool_response>"
}
```

#### 步骤 8：verifier 隔离读取

verifier 使用独立的 `GatewayToolBridge` 和独立 Podman workspace。它的 sandbox 元数据为：

```json
{
  "kind": "podman",
  "workspace_root": "/workspace",
  "network": false,
  "effective_timeout_s": 20,
  "session_id": "m4-all-tools",
  "branch_id": "candidate/verifier",
  "actor": "verifier",
  "mode": "isolated"
}
```

完整结果：

```json
{
  "request": {
    "call_id": "m4-read",
    "tool_id": "read",
    "arguments": {"path": "src/example.py"},
    "source": "openai_tool_call"
  },
  "response": {
    "call_id": "m4-read",
    "tool_id": "read",
    "stdout": "",
    "stderr": "path_not_found: path not found: src/example.py",
    "exit_code": 2,
    "artifacts": []
  },
  "record": {
    "tool_id": "read",
    "args": {"path": "src/example.py"},
    "stdout": "",
    "stderr": "path_not_found: path not found: src/example.py",
    "exit_code": 2,
    "fs_diff": {},
    "artifacts": [],
    "sandbox.tool_error": {
      "code": "path_not_found",
      "message": "path not found: src/example.py"
    }
  },
  "model_feedback": "<tool_response>\n{\"artifacts\": [], \"call_id\": \"m4-read\", \"exit_code\": 2, \"ok\": false, \"stderr\": \"path_not_found: path not found: src/example.py\", \"stdout\": \"\", \"tool_id\": \"read\"}\n</tool_response>"
}
```

这里的失败是预期结果：它证明 verifier 看不到 solver workspace。两个 bridge 各自拥有调用编号空间，所以相同的 `m4-read` call id 不会跨 bridge 冲突。

## 3. M4.2：真实模型七工具验收

### 3.1 测试目标

M4.2 使用可复用 runner 调用真实模型，而不是保存人工编辑的 transcript。每次 episode 都记录：

- 本 case 实际广告给模型的 tool schema；
- 原始 GenerationRequest；
- provider 返回的原始结构化 GenerationResponse；
- 规范化 ToolRequest 和 call id；
- ToolResponse 与 ToolCallRecord；
- 反馈给模型的 `<tool_response>`；
- 模型消费工具结果后的最终回答；
- Podman 清理结果；
- trajectory 和 artifacts 路径。

runner 会将每次 episode 分类为：

```text
no_call
parse_failure
execution_failure
result_not_consumed
cleanup_failure
success
```

### 3.2 Case 矩阵

| 目标工具 | 广告给模型的 schema | 固定成功条件 |
| --- | --- | --- |
| `bash` | `bash` | 最终回答包含 `121932631112635269` |
| `write` | `write` | 写入成功并回答 `WRITE_DONE` |
| `read` | `write`, `read` | 最终回答包含 `READ_SENTINEL_7ab3` |
| `edit` | `write`, `edit`, `read` | 最终回答包含 `status=new` |
| `grep` | `write`, `grep` | 最终回答包含 `GREP_SENTINEL_c481` |
| `find` | `write`, `find` | 最终回答包含 `src/m4_target.py` |
| `ls` | `write`, `ls` | 最终回答包含 `m4_entry.txt` |

每个 case 只暴露完成该 case 所需的最小 schema 集合。公开工具矩阵之外，runner 还分别以 `solver` 和 `verifier` actor 跑一次 v2 `<python_code>` 回归；这两次请求的 `advertised_schemas` 都是空数组，证明内部 Python 兼容入口没有被广告为公开 tool schema。

### 3.3 完整矩阵命令与结果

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

完整矩阵证据目录：

```text
/home/zhidazhou/AlphaApollo-v3-dev-m4-143/runs/m4_tool_acceptance/m4-full-20260809
```

其中每个公开工具 seed 都有独立的 `evidence.json`、`trajectory.jsonl` 和 `artifacts/`。共检查了 56 个公开工具 evidence，全部具备规定字段、全部成功且 cleanup clean。

### 3.4 M4.2 完整单例轨迹：bash，seed=0

为了让示例轨迹与已提交代码严格对应，提交 `9d0b69dcf15428a6660afa9a6260e71b8e99cef0` 后又执行了一次单例：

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

#### 3.4.1 Manifest 与 case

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

#### 3.4.2 广告给模型的完整 schema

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

#### 3.4.3 Turn 1：模型产生结构化 tool call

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

provider 元数据与 token 使用：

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

#### 3.4.4 规范化、执行和 ToolCallRecord

GatewayToolBridge 规范化出的 ToolRequest：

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

生产 runtime 返回的 ToolResponse：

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

反馈给模型的规范化消息：

```text
<tool_response>
{"artifacts": [], "call_id": "chatcmpl-tool-99afc771ab82df8f", "exit_code": 0, "ok": true, "stderr": "", "stdout": "121932631112635269\n", "tool_id": "bash"}
</tool_response>
```

#### 3.4.5 Turn 2：模型消费工具结果并结束

第二轮 GenerationRequest 的完整 messages：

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

provider 元数据与 token 使用：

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

#### 3.4.6 分类与清理

```json
{
  "status": "success",
  "cleanup": {
    "clean": true,
    "leaked_containers": []
  }
}
```

该 episode 满足 success 的全部条件：模型产生目标工具调用、调用可解析、执行 `exit_code=0`、最终回答消费了工具结果并包含预期整数、结束后没有遗留 Podman 容器。

## 4. 验收结论

- M4.1：七个公开工具均经过生产 bridge/gateway/runtime 链路；solver workspace 在七次调用之间持久；verifier workspace 与 solver 隔离；容器从 0 个增加到 2 个，并在关闭 bridge 后回到 0 个。
- M4.2：`qwen3.5-27b` 在固定 seeds 0–7 上完成七工具 56/56 success；每个 episode 都有可复查 evidence；v2 Python Solver/Verifier 回归成功且 Python schema 未对模型公开。
- 清理：M4.1、M4.2 及文档单例运行后均没有遗留 `apollo_pod_*` 容器。
