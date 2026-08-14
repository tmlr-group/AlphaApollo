# ExternalAgentRuntime 设计稿

> 对应 Issue [#154](https://github.com/tmlr-group/AlphaApollo/issues/154) §2.1 的架构定义、[#183](https://github.com/tmlr-group/AlphaApollo/issues/183) 的目标架构、[#184](https://github.com/tmlr-group/AlphaApollo/issues/184) 的 Runtime/Workflow 重构。
>
> 基线代码：`main @ 91039276`（#192 Reasoning/Workflow 重构 + #195 Common 重构均已合入）。
>
> **跟踪 issue：[#197](https://github.com/tmlr-group/AlphaApollo/issues/197)**（`[Proposal] [Reasoning] ExternalAgentRuntime: run Codex and pi behind the AgentRuntime contract`）。#184 把 "Adding Codex/pi adapters before a concrete external integration issue exists" 列为 non-goal，#197 就是它要求的那个 issue；本文是 #197 的设计输入。
>
> **实现进度（2026-08-14，分支 `feat/reasoning-external-agent-runtime`）：** P0-1、P0-2 与三个真实 session（Claude Code / Codex / pi）已落地，见 §8。工具桥接（bridged-mcp / bridged-ext）仍未做。

---

## 0. 结论摘要

1. **不需要改 `AgentRuntime` 协议，也不需要改 `WorkflowExecutor`。** 外部 agent 以一个新的 `AgentRuntime` 实现接入，Workflow 层零改动——这本来就是 #184 的验收项之一。
2. **要改的是三处 composition root 的硬编码闸门**：`runtime.type` 只允许 `alphaapollo`、`environment.type` 只允许 `default|text_only`、`role.tools` 非空直接报错。
3. **没有 Environment 时不放宽 `AgentTurn` 契约**，而是把外部 agent 的事件流投影成合成的 `EnvironmentTransition` + `EnvironmentObservation`（都是 #195 落地的 Common 公开记录）。
4. **诚实性是这次接入的第一原则**：外部 agent 产出的轨迹没有 token ids / logprobs / provenance，必须在 `AgentResult.metadata` 上打 `policy_source=external_agent` + `trainable=false`，让 Learning 侧 fail loud，而不是零填充成看起来能训的样子。
5. **Codex 和 pi 的接入方式不同**：Codex 走 `codex exec --json` / 官方 SDK（SDK 本身就是 spawn CLI + JSONL），工具通过 **MCP** 注入；pi 走 `--mode rpc`（stdin/stdout JSONL 双向），工具通过 **TypeScript extension** 注入。两者共用同一个 `ExternalAgentSession` 窄协议。
6. **pi 的 7 个内置工具名与本仓库 `PUBLIC_TOOL_IDS` 完全一致**（本来就是从 pi vendor 过来的），这让 pi 的 bridged 模式可以做到模型可见 schema 与 AlphaApollo 原生路径逐字节相同——这是 Codex 做不到的对照条件。

---

## 1. #154 到底定义了什么

`#154` §2.1 对 `ExternalAgentRuntime` 只给了三条语义：

1. 实现与 `AlphaApolloAgentRuntime` 同一个 `AgentRuntime` 协议，Workflow 层不感知差异；
2. Environment 对它是**可选**的——外部 agent 自带交互循环和 native tools 时可以完全绕开；
3. 可选的 MCP / runtime bridge，把 AlphaApollo 的 `ToolExecutor` 反向暴露给外部 agent。

`#154` §3 把 "Codex or Claude runtime integration" 列为 two-day non-goal；`#184` 进一步要求先有独立 issue。所以本文只做设计与切分，不在 #184 的 PR 里夹带实现。

---

## 2. 当前代码给出的硬契约

设计必须服从的是代码，不是 issue 里的散文。以下全部基于 `main @ 91039276`。

| 约束 | 位置 |
|---|---|
| `run_batch()` 必须返回 `list[AgentResult]`，长度与顺序对齐输入，且逐位 `task_id` 相同，否则 `WorkflowExecutionError` | `alphaapollo/workflows/executor.py:144-168` |
| `AgentTurn.environment_transition` **必填**，且必须有 `observation/reward/done/termination_reason/metadata`；`done=True` 必须带非空 reason，`done=False` 必须 reason 为 `None` | `alphaapollo/reasoning/runtime/agent_runtime.py:47-71`、`136-154` |
| `AgentResult.turns` 索引必须从 0 连续；`metadata` 必须是可冻结的 JSON | `alphaapollo/reasoning/runtime/agent_runtime.py:157-185` |
| 轨迹持久化按鸭子类型读字段：request 需 `request_id/model/messages/sampling.{temperature,max_tokens,top_p}/group_id/sample_id/tools/tool_choice/provider_options/routing_key`；response 需 `request_id/content/...` | `alphaapollo/workflows/main.py:1369-1425` |
| observation 若有 `to_dict()` 会被调用，否则原样 JSON 化 | `alphaapollo/workflows/main.py:1454` |
| 资源关闭：`terminate(reason)` / `close()` 存在就会被调用，需可重入且不抛 | `alphaapollo/workflows/main.py:1537-1580` |

三处必须放开的闸门（都在 composition root，属于本设计的改动面）：

| 闸门 | 位置 | 现状 |
|---|---|---|
| `runtime.type` | `main.py:698-701` | `!= "alphaapollo"` 直接 `ConfigError` |
| `environment.type` | `main.py:818-829` | 只允许 `default` / `text_only`，且 `environment` 是 `RunConfig` 必填字段 |
| `role.tools` / `sampling.tool_choice` | `main.py:605-607`、`748` | 非空直接 `ConfigError`，错误信息仍写着 "requires the #186 tool-schema registry"——**#195 已经把 registry 落地了，这段信息已经过期** |

### 2.1 #195 带来的新事实（直接影响本设计）

`#195` 合入后，Common 侧已经具备本设计需要的全部原语：

- `EnvironmentTransition`（`common/environment/base.py:84`）——从旧的 `types.py` 搬到 `base.py`，字段不变，天然满足 `_validate_transition_shape`。
- `EnvironmentObservation`（`common/environment/base.py:161`）——`kind/content/call_id/tool_id/attempted/exit_code/error_stage/error_code/contamination_flags` + `to_dict()`。这是外部 agent 工具事件的理想落点。
- `ToolCatalog` / `ExecutionPolicy` / `export_openai_tools()` / `ToolRequest` / `ToolResponse` / `ExecutionContext`（`common/execution/tools/`）——bridged 模式所需的全部。
- `PUBLIC_TOOL_IDS = ("read","bash","edit","write","grep","find","ls")` 与 `PI_SOURCE = "earendil-works/pi@edbf941d..."`（`common/execution/tools/base.py:146-148`）——**本仓库的公共工具 schema 本来就是从 pi vendor 来的**。
- `GatewayToolBridge`（`common/environment/default/environment.py:180`）——已组合好的 `ToolGateway` 到 Environment 的适配器。
- `WorkspaceProvider` / `WorkspaceLease`（`common/execution/workspace.py:245`）——按 `session_id/actor/branch_id` 分配隔离工作区。
- `ensure_safe_environment_input()` / `SensitiveEnvironmentInputError`（`common/trajectory/recorder.py:448`）——在 evaluator-only 材料进入模型回路前 fail closed。

同时 #195 引入了一个**尚未消化的重复**：`common/trajectory/episode.py:48` 的 `EpisodeResult`/`EpisodeTurn` 与 `reasoning/runtime/agent_runtime.py` 的 `AgentResult`/`AgentTurn` 是两套几乎同形的记录（`EpisodeResult` 还额外强制"终止 transition 必须是最后一个 turn"），且 `EpisodeResult` 目前在 `common/trajectory/` 之外**零调用方**。

> **本设计的立场**：ExternalAgentRuntime 只产出 `AgentResult`（Workflow 面向的契约），绝不引入第三套记录。Reasoning 是否整体迁移到 `EpisodeResult` 是另一个 issue 的事；真迁移时外部 runtime 跟着同一个转换走。

---

## 3. Codex 与 pi 的官方接入面（调研结论）

### 3.1 OpenAI Codex

**进程模型。** 官方 TypeScript SDK `@openai/codex-sdk` 的实现方式就是 *spawn `codex` CLI 并通过 stdin/stdout 交换 JSONL 事件*；官方也提供 Python SDK（`openai/codex` 仓库 `sdk/python`，PyPI `openai-codex`，提供 `CodexConfig` / `thread_start()` / `thread.turn()` / `turn.stream()` / `turn.interrupt()` / `turn.steer()`）。**结论：subprocess + JSONL 不是 hack，是官方主路径**；我们既可以直接用 Python SDK，也可以自己 spawn `codex exec --json`，两者事件语义一致。

**非交互调用。**

```bash
codex exec "task"                       # 进度到 stderr，最终消息到 stdout
codex exec --json "task"                # JSONL 事件流
codex exec -o final.txt "task"          # --output-last-message
codex exec --output-schema schema.json  # 结构化输出（可用于 verifier 角色）
codex exec resume --last "follow-up"    # 会话续跑
codex exec --sandbox workspace-write    # 默认 read-only
codex exec --ephemeral --skip-git-repo-check --ignore-user-config
CODEX_API_KEY=... codex exec ...        # 自动化推荐用 API key
```

**事件流 schema（`--json`）。** 顶层事件：`thread.started{thread_id}`、`turn.started`、`turn.completed{usage.{input_tokens,cached_input_tokens,output_tokens}}`、`turn.failed{error.message}`、`item.started/updated/completed`、`error{message}`。item 类型：

| item.type | 关键字段 |
|---|---|
| `agent_message` | `text`（最终回答） |
| `reasoning` | `text`（推理摘要） |
| `command_execution` | `command`、`aggregated_output`（≤64 KiB，截断有标记）、`exit_code`、`status` |
| `file_change` | `changes[]{path,kind}`、`status` |
| `mcp_tool_call` | `server`、`tool`、`arguments`、`result.content[]`、`error.message`、`status` |
| `web_search` | `query` |
| `todo_list` | `items[]{text,completed}` |

**工具注入 = MCP。** `~/.codex/config.toml` 的 `[mcp_servers.<name>]` 支持 stdio（`command`/`args`/`env`）与 streamable HTTP（`url`）两种传输，也可用 `codex mcp add <name> -- <cmd>` 写入；SDK 侧可用 config override 直接注入（见 §4.1）。MCP 工具在模型侧以 `mcp__<server>__<tool>` 命名出现，回到事件流里就是 `mcp_tool_call`。

**本地模型。** `[model_providers.<id>]` 支持 `base_url` / `env_key` / `wire_api`。**Codex 走 OpenAI Responses API**（vLLM 官方集成文档给的就是 `wire_api = "responses"`，并要求 `--enable-auto-tool-choice` + 对应 `--tool-call-parser`）。这对我们是个实打实的运维约束：AlphaApollo 现有的 `OpenAICompatibleGenerationBackend` 走的是 chat completions，Codex 想打同一个本地服务需要 vLLM 版本支持 Responses API。

**已知限制。** 无法关闭 Codex 自带的 shell / apply_patch 工具，只能靠 `--sandbox` 限制其可达范围。因此 Codex 的 bridged 模式**不可能是独占的**——模型同时有 AlphaApollo MCP 工具和自己的 shell。

### 3.2 pi（earendil-works/pi）

**进程模型。** 三种非交互模式：`-p/--print`（打印即退出）、`--mode json`（事件 JSON Lines 单向输出）、`--mode rpc`（stdin/stdout **双向** JSONL）。官方 SDK 是 TypeScript（`@earendil-works/pi-coding-agent`），文档明确写着 *跨语言集成 / 进程隔离用 `--mode rpc`*。**对 Python 调用方，RPC 模式是官方指定路径**，文档里就带一段 Python subprocess 示例。

**RPC 契约。** 严格 JSONL（只按 `\n` 切分，注意不要用会在 U+2028 上断行的通用 line reader）。命令：`prompt`（可带 `images`、`streamingBehavior`）、`steer`、`follow_up`、`abort`、`new_session`、`set_model`、`set_thinking_level`、`get_state`、`get_messages`、`get_session_stats`、`bash`（直接执行，不经 LLM）、`compact`、`fork`/`clone`/`switch_session`、`get_last_assistant_text`。事件：`agent_start/end`、`agent_settled`、`turn_start/end`、`message_start/update/end`、`tool_execution_start/update/end`、`bash_execution_update`、`queue_update`、`compaction_*`、`auto_retry_*`、`extension_error`。终止：`abort` 或关闭 stdin。

关键点：`message_update` 是**增量**（`text_delta` + `contentIndex`），`message_end` 才是权威完整消息；`turn_end` 带 `toolResults` 数组；`get_session_stats` 给 token/成本/上下文占用。

**工具控制。** `--tools <list>` 白名单、`--exclude-tools`、`--no-builtin-tools`、`--no-tools`。内置工具正是 `read, bash, edit, write, grep, find, ls`。

**工具注入 = TypeScript extension。** pi **不支持 MCP**。扩展是 TS 模块，从 `~/.pi/agent/extensions/*.ts` 或项目 `.pi/extensions/*.ts` 自动发现，也可 `pi -e ./path.ts`；用 `pi.registerTool({name, parameters(TypeBox), execute})` 注册自定义工具，并可用 `pi.on("tool_call", ...)` 拦截/改写/阻断内置工具调用。

**本地模型。** `models.json` 可挂 Ollama / LM Studio / **vLLM**，支持 OpenAI Completions / OpenAI Responses / Anthropic Messages / Google GenAI 四种 wire。凭据优先级：CLI flag → `~/.pi/agent/auth.json` → 环境变量 → `models.json`。**pi 能直接吃我们现有的 chat-completions 本地服务，比 Codex 省事。**

**安全。** 文档明说 pi 没有内置权限系统，以启动它的用户权限运行。隔离必须由我们提供（容器 / 独立 workspace）。

### 3.3 对比

| 维度 | Codex | pi |
|---|---|---|
| Python 侧接入 | 官方 Python SDK 或 `codex exec --json` | `--mode rpc`（官方推荐跨语言路径） |
| 事件方向 | 单向输出（SDK 可 `steer`/`interrupt`） | 双向命令 + 事件 |
| 工具注入 | MCP（stdio / streamable HTTP） | TS extension（`registerTool` / `tool_call` 拦截） |
| 能否独占我方工具 | ❌ 原生 shell 无法关闭 | ✅ `--no-builtin-tools` + 自注册 |
| 工具 schema 与本仓库 | 名字被加 `mcp__<server>__` 前缀 | 7 个内置工具名与 `PUBLIC_TOOL_IDS` 完全一致 |
| 本地 vLLM | 需 Responses API + tool parser | OpenAI Completions 即可 |
| 结构化输出 | `--output-schema` | 无等价 flag（靠 prompt + 解析） |
| 会话续跑 | `resume --last` / `resumeThread()` | `--session` / `fork` / `switch_session` |
| 内置沙箱 | 有（`--sandbox` 三档） | 无（文档明示） |

---

## 4. 同类实现参考

### 4.1 RLinf/RPent —— 分层几乎与我们一一对应

`RPent`（Agentic Infrastructure for the Physical World）的 `rpent/planner/` 就是我们要写的东西：

```
rpent/planner/base.py          Planner 协议 + PlannerResult          ≈ AgentRuntime + AgentResult
rpent/planner/api_loop.py      自己的 LLM 循环（pydantic_ai）         ≈ AlphaApolloAgentRuntime
rpent/planner/codex.py         Codex Python SDK 后端                  ≈ ExternalAgentRuntime(codex)
rpent/planner/claude_code.py   Claude Code SDK 后端                   ≈ ExternalAgentRuntime(claude)
rpent/planner/utils/http_mcp_server.py  把 Toolkit 暴露成 MCP          ≈ 我们的 bridged 模式
```

值得直接借鉴的四点：

1. **协议只有一个方法。** `Planner.solve(system_prompt, user_message, toolkit, max_turns, ...) -> PlannerResult`，`PlannerResult` 只有 `finish_result / messages / stats / error` 四个字段。三种后端（原生循环、Codex、Claude Code）都塞得进去。
2. **`_Recorder` 是纯适配器。** 它只消费 SDK 事件、渲染文本、累加 `turns_used / tool_calls / total_input_tokens / total_cached_input_tokens / total_output_tokens`，不持有后端状态。我们的"事件 → AgentTurn 投影"应该同样是纯函数式的、可单测的。
3. **工具通过进程内 MCP HTTP server 注入。** `HttpMcpServer(toolkit)` 用 `mcp.server.lowlevel.Server` + `StreamableHTTPSessionManager` 起在后台 uvicorn 线程上，绑 `127.0.0.1` 随机端口，然后用 config override 告诉 Codex：

   ```python
   config_overrides = [
       'mcp_servers.rpent.url="http://127.0.0.1:54321/mcp/"',
       'model_provider="rpent_proxy"',
       'model_providers.rpent_proxy.base_url="<base>/v1"',
       'model_providers.rpent_proxy.wire_api="responses"',
       'model_providers.rpent_proxy.env_key="RPENT_CODEX_PROVIDER_KEY"',
   ]
   ```

   —— 不落盘改用户 `~/.codex/config.toml`，全部走 override，这点对可复现实验非常重要，我们照抄。
4. **工具名前缀统一处理。** `MCP_TOOL_PREFIX = "mcp__rpent__"` + `add_mcp_prefix()/strip_mcp_prefix()`，事件里回来的名字先剥前缀再对账。
5. **超时与中断。** worker 线程 + `worker.join(timeout)` + `turn.interrupt()` + `codex.close()`，超时写入 `{"type":"timeout"}` 到 raw JSONL，原始事件流始终整条落盘（`*.stream.jsonl`）。

RPent 的一个我们**不**照抄的地方：`PlannerResult.messages` 退化成了 `[{"role": "codex_sdk", "content": <整段渲染文本>}]`，轨迹是给人看的日志而不是结构化 turn。我们的 `AgentTurn` 契约要求更高。

### 4.2 alibaba/ROCK —— 声明式安装 + 沙箱内运行

ROCK 的 `examples/install-agents/` 覆盖 claude_code / cursor_cli / iflow_cli / openclaw / qwen_code / swe_agent 六种 agent，用法极简：

```python
sandbox = Sandbox(SandboxConfig())
await sandbox.start()
await sandbox.agent.install()
result = await sandbox.agent.run("Hello")
await sandbox.stop()
```

差异全部收敛在一份 `rock_agent_config.yaml`：

```yaml
run_cmd: "claude -p ${prompt}"                    # qwen: "qwen -y ${prompt}"；iflow: "iflow -p ${prompt} --yolo"
runtime_env_config:
  type: node                                       # 或 python + version
  custom_install_cmd: "npm install -g @anthropic-ai/claude-code"
  npm_registry: "https://registry.npmmirror.com"   # 可选镜像
env:
  ANTHROPIC_BASE_URL: "<BASE_URL>"
  ANTHROPIC_API_KEY: "<API_KEY>"
project_path: "/tmp/testbed"                       # 可选
post_init_cmds: [...]                              # 可选，如 git init
skip_wrap_run_cmd: true                            # Python agent 避免 PATH 冲突
```

**可借鉴：** 安装/运行/环境变量三件事声明式化，新增一个 agent 不改代码；`post_init_cmds` 处理 SWE-agent 这类"必须有个 git 仓库"的前置条件；`env` 里统一注入 `BASE_URL/API_KEY/MODEL` 指向自建服务。

**不可借鉴：** `agent.run()` 只返回一个字符串结果。没有事件流、没有 token 统计、没有工具调用记录——满足不了 Learning/Evolving 对轨迹的要求。

### 4.3 本仓库自己的前作：PR #152（closed，未合入）

`PR #152` 在旧架构上已经做过一版，且**跑过真实 live 实验**，必须作为起点而不是重新发明：

- `alphaapollo/reasoning/workflows/agents.py` 里的 `SubprocessAgentRuntime` + `CodexRuntime()` + `ClaudeCodeRuntime()`。
- `CodexRuntime` 用 inline `-c` override 指向我们自己的 vLLM，**不碰用户的 `~/.codex`**：

  ```python
  ["codex", "exec",
   "-c", "model_provider=vllm",
   "-c", 'model_providers.vllm.base_url="<base>"',
   "-c", 'model_providers.vllm.env_key="VLLM_API_KEY"',
   "-c", 'model_providers.vllm.wire_api="responses"',   # codex >=0.145 只支持 Responses API
   "-m", model, "--sandbox", "read-only", "--skip-git-repo-check"]
  ```

- `ClaudeCodeRuntime` 用 `claude -p` + `ANTHROPIC_BASE_URL` 打 vLLM 的 `/v1/messages`。
- PR 描述记录：**vLLM 0.23 原生同时提供 `/v1/chat/completions`、`/v1/responses`、`/v1/messages`，不需要 `claude-code-router` / `cc-switch` 之类的翻译层**；异构 runtime 实验里 Codex 节点和 Claude Code 节点都独立答对了 AIME 60（`\boxed{204}`）。
- `runner` 可注入，所以测试不需要真 CLI 或网络——这个做法照抄。

**它的短板正是本设计要修的：** `SubprocessAgentRuntime.run()` 把 **stdout 整个当作答案**，只产出一个 `AgentTurn(role="assistant")`，没有事件流、没有 token 用量、没有工具调用记录——保真度只到 ROCK 那一档。PR 自己也列了两条 review follow-up：`ToolFn` 重复造了工具抽象、循环里直接解析 `<tool>` 标签。本设计用 `--json` / `--mode rpc` 事件流 + 结构化 turn 投影 + 走 `ToolGateway` 来解决这三点。

### 4.4 我们取哪一半

> **RPent 的分层与事件投影 + ROCK 的声明式安装与沙箱配置。**
> 即：`ExternalAgentSession` 协议照 RPent 的 `Planner` 抽（但产出结构化 turn 而不是渲染文本），进程/安装/环境变量照 ROCK 做成 YAML 资源配置。

---

## 5. 设计

### 5.1 分层与文件

```
alphaapollo/reasoning/runtime/
  agent_runtime.py                 # 不动
  alphaapollo_agent_runtime.py     # 不动
  external_agent_runtime.py        # 新：ExternalAgentRuntime + Session 协议 + 事件投影
  external/
    __init__.py                    # 注册表：name -> session factory
    codex.py                       # CodexSession（Python SDK 或 codex exec --json）
    pi.py                          # PiSession（--mode rpc）
    fake.py                        # FakeExternalSession（离线契约测试）
  external_tool_bridge.py          # bridged 模式：ToolGateway -> MCP / RPC 服务端
```

依赖方向保持 `workflows -> reasoning -> common` 不变。Common 不感知外部 agent 的存在。

### 5.2 窄协议

`ExternalAgentRuntime` 不认识 Codex，也不认识 pi。它只依赖：

```python
@dataclass(frozen=True)
class ExternalEvent:
    """外部 agent 的一个可观测事件，已归一化，未做任何语义解释。"""
    kind: str                       # "message" | "reasoning" | "tool_call" | "tool_result" | "error"
    content: str = ""
    call_id: str | None = None
    tool_id: str | None = None
    exit_code: int | None = None
    raw: Mapping[str, Any] = field(default_factory=dict)   # 原始事件，原样保留

@dataclass(frozen=True)
class ExternalRunOutcome:
    final_text: str
    events: tuple[ExternalEvent, ...]
    termination_reason: str         # final | truncated | external_error | cancelled | timeout
    usage: Mapping[str, Any]        # 只放 provider 真给的字段
    provider_metadata: Mapping[str, Any]   # runtime/cli 版本、session id、model、sandbox 模式…

class ExternalAgentSession(Protocol):
    def run(self, task: AgentTask, *, workspace: Path) -> ExternalRunOutcome: ...
    def close(self) -> None: ...
```

`ExternalAgentRuntime` 的职责只有四件：分配隔离 workspace、并发调度 session、把 `ExternalRunOutcome` 投影成 `AgentResult`、保证顺序与 `task_id` 对齐。

### 5.3 事件 → AgentTurn 的投影规则

**turn 的定义（必须写进 docstring，否则不同外部 agent 的轨迹不可比）：**
一个 turn = 一次 assistant 输出（`message`/`reasoning`）及其后续直到下一次 assistant 输出之前的全部工具事件。工具事件落在**该 turn 的 observation** 上。

| 外部事件 | Codex | pi | 投影 |
|---|---|---|---|
| assistant 文本 | `item.completed{agent_message}` | `message_end` | 开一个新 turn，`GenerationResponse.content` |
| 推理摘要 | `item.completed{reasoning}` | `message_update{thinking}` 聚合 | `GenerationResponse.reasoning_content` |
| 原生 shell | `item.completed{command_execution}` | `tool_execution_end{toolName:"bash"}` | `EnvironmentObservation(kind="tool_result", tool_id="bash", call_id=…, exit_code=…, content=aggregated_output)` |
| 文件改动 | `item.completed{file_change}` | `tool_execution_end{write/edit}` | `EnvironmentObservation(kind="tool_result", tool_id="write"…)` |
| 桥接工具 | `item.completed{mcp_tool_call}` | `tool_execution_end{注册的工具}` | 同上，并与我方 `ToolRequest.call_id` 对账 |
| token 用量 | `turn.completed.usage` | `get_session_stats` / `message_update.usage` | `GenerationResponse.usage`，原样透传 |
| 失败 | `turn.failed` / `error` | `agent_end{willRetry}` / `extension_error` | `termination_reason="external_error"`，详情进 `metadata` |

合成 transition：

```python
EnvironmentTransition(
    observation=EnvironmentObservation(kind=..., content=..., call_id=..., tool_id=..., exit_code=...),
    reward=0.0,                     # 外部 runtime 不产生环境奖励
    done=is_last_turn,
    success=None,                   # 只有终止 transition 才允许非 None，且我们不判定成功
    termination_reason=outcome.termination_reason if is_last_turn else None,
    metadata={"external": {"runtime": "codex", "event": <raw>}},
)
```

**不放宽 `AgentTurn`，不伪造 Environment。** 合成的 transition 在 `metadata["external"]` 里明确自报来源，任何下游都能一眼分辨它不是真环境交互。

### 5.4 诚实性契约（本设计最重要的一条）

外部 agent 不经过 `GenerationBackend`，因此 `BackendCapabilities.policy_source`（`common/generation/base.py:49-51`，目前只有 `local_engine` / `remote_engine`）根本管不到它。闸门必须建在 `AgentResult` 这一层。

```python
GenerationRequest(
    request_id=f"{task.task_id}:{i}",
    model=session_model,                       # 外部实际用的模型名
    messages=(system+prompt 的快照,),           # 我们真正发出去的东西
    sampling=SamplingOptions(...),             # 外部实际生效值；拿不到就如实记录 provider_options
    provider_options={"external_runtime": "codex", "sandbox": "workspace-write", ...},
)

GenerationResponse(
    request_id=...,
    content=event_text,
    reasoning_content=... or None,
    usage=provider_usage_or_empty,             # 只填 provider 真给的（Codex: input/cached_input/output）
    backend_metadata={"runtime": "codex", "cli_version": ..., "thread_id": ...},
    prompt_token_ids=None,                     # 绝不零填充
    response_token_ids=None,
    response_logprobs=None,
    provenance=None,                           # ← is_trainable 的闸门
)
```

`AgentResult.metadata` 追加：

```python
{"policy_source": "external_agent", "trainable": False,
 "external": {"runtime": "codex", "version": ..., "tool_mode": "bridged"}}
```

Learning 侧的 DataProto adapter 见到 `policy_source != trainable_vllm` 必须**直接报错**而不是静默降级——这正是 `docs/reasoning/rollout-to-training-pipeline.md` §3.3 提出的那条闸门，应该同时写进 PR #177 的契约。理由：闭源/外部 agent 的文本混进 on-policy batch，在 loss 曲线上只表现为"训练不稳定"，排查成本极高。

外部 agent 的轨迹**仍然有价值**，只是走另一条路：多轮 SFT（带 loss_mask）、DPO 偏好数据、reward model / LLM judge、基线对照评测。

### 5.5 三种工具模式

| 模式 | 说明 | 依赖 | 优先级 |
|---|---|---|---|
| `native` | 外部 agent 用自己的工具，AlphaApollo 只给 prompt + 隔离 workspace，`environment` 不参与 | 无 | **P0** |
| `bridged-mcp` | 起一个进程内 MCP server 包住 `ToolGateway`，用 config override 注入 `mcp_servers.<name>.url` | #195（已具备） | P1（Codex） |
| `bridged-ext` | 生成一个 pi TS extension，用 `registerTool` 注册我方工具并 RPC 回 Python；配 `--no-builtin-tools` | #195 + TS 构建 | P2（pi） |

**`bridged-mcp` 的实现直接照 RPent 的 `HttpMcpServer`**：`mcp.server.lowlevel.Server` + `StreamableHTTPSessionManager(stateless=True, json_response=True)` + 后台 uvicorn 线程绑 `127.0.0.1:0`；`list_tools()` 由 `export_openai_tools()` / `ToolCatalog.list_specs()` 生成，`call_tool()` 剥掉 `mcp__alphaapollo__` 前缀后构造 `ToolRequest` 交给 `ToolGateway`，`ExecutionContext` 的 `session_id/actor/branch_id/mode/timeout_s` 全部由我方填，**绝不接受模型传入**。

**关于 `role.tools`：** 在 `native` 模式下工具名属于外部 agent，不是 AlphaApollo schema，所以 `role.tools` 应保持为空，native 白名单声明在 runtime options 里（如 pi 的 `--tools`）。只有 `bridged-*` 模式才把 `role.tools` 当作真正的 AlphaApollo 工具授权来解释——这也正好是 `main.py:605` 那个闸门应该被替换成的语义。

**pi 的独占优势值得单独说：** `PUBLIC_TOOL_IDS` 与 pi 的 7 个内置工具同名同源（`PI_SOURCE` 就钉在 pi 的某个 commit 上）。因此 `pi --no-builtin-tools` + extension 注册同名工具后，**模型看到的工具 schema 与 AlphaApollo 原生路径逐字节相同**，"换 runtime 不换工具面"这个对照实验才成立。Codex 因为 MCP 前缀 + 无法关闭原生 shell，做不到这一点——这是设计上必须承认的不对称，不要在报告里把两者当成同一条件。

### 5.6 `run_batch` 的语义

必须在 docstring 里讲清楚它与 `AlphaApolloAgentRuntime` 的**根本差异**：

- `AlphaApolloAgentRuntime` 的 batch 是真 batch（一次 `generate_batch` 多条请求，共享 forward）；
- `ExternalAgentRuntime` 的 batch 是**有界并发 + 保序返回**（每个 task 一个子进程/会话），并发度来自 IO 而非 GPU。默认并发度应保守（子进程 + 容器开销），可配置。

**失败策略：默认 fail-fast**，与 `AlphaApolloAgentRuntime` 一致（它在异常时整批 terminate 并 raise）。单 cell 容错交给 `reasoning/eval/main.py` 的重跑机制，不要在 Runtime 里造第二套语义。若确有需要，可加显式 option，但不能是默认值。

**取消与超时：** 每个 session 必须支持硬超时 → `turn.interrupt()`（Codex）/ `{"type":"abort"}`（pi）→ 关 stdin → `terminate()` → SIGKILL 兜底。超时写成 `termination_reason="timeout"` 的正常 `AgentResult`（并且 `metadata` 标注），而不是丢失轨迹。原始事件流无论成败都整条落盘。

### 5.7 配置接线

```yaml
version: 1

runtimes:
  codex_solver:
    type: external                    # ← 放开 main.py:698-701
    options:
      agent: codex                    # 注册表 key
      model: gpt-5.3-codex            # 也满足 verifier 复用时读 options["model"] 的要求
      tool_mode: bridged-mcp          # native | bridged-mcp | bridged-ext
      max_events: 400
      timeout_s: 900
      concurrency: 4
      workspace: isolated
      sandbox: workspace-write        # 透传给 codex --sandbox
      provider:                       # 指向自建服务，全部走 config override，不改用户 ~/.codex
        base_url: http://127.0.0.1:8000/v1
        wire_api: responses
        api_key_env: ALPHAAPOLLO_CODEX_KEY

  pi_solver:
    type: external
    options:
      agent: pi
      model: openai/qwen3-coder
      tool_mode: bridged-ext
      builtin_tools: false            # --no-builtin-tools
      timeout_s: 900

environment:
  type: none                          # ← 放开 main.py:818-829
```

改动点：

1. `_validate_runtime_resource`（`main.py:698`）按 `type` 分派，`external` 分支用同样的 closed-options 风格校验（未知 key 一律报错）。
2. `_build_runtime`（`main.py:973`）分派构造，session factory 与 bridge server 一并放进 `owned`，由 `_shutdown_resources` 统一收；`terminate()`/`close()` 必须可重入。
3. `_validate_environment_resource`（`main.py:818`）新增 `none`，并且**只有当所有被引用的 runtime 都是 external+native 时才合法**——不能静默忽略一个写了却不生效的 environment 配置。
4. `role.tools` 闸门（`main.py:605`）改为按目标 runtime 的 `tool_mode` 解释；同时更新那句已经过期的 "#186 registry" 错误信息。

**白捡的能力：** `AgentVerifier` 只依赖注入的 `AgentRuntime`，所以外部 runtime 天然可以当 verifier 用（`_validate_composition_config` 会读 `config.runtimes[key].options["model"]`，上面的 schema 已经满足）。Codex 的 `--output-schema` 正好能产出 `AgentVerifier` 需要的结构化 PASS/FAIL。

### 5.8 隔离与安全

- **每 task 一个 workspace。** 用 `WorkspaceProvider.acquire(session_id, actor, branch_id)`，禁止在仓库根目录跑外部 agent。Codex 需要 git 仓库（否则要 `--skip-git-repo-check`）；pi 无此要求但**没有任何内置权限系统**，容器化由我们负责。
- **凭据只走环境变量**，绝不进 config 快照与轨迹（`provider.api_key_env` 只记名字不记值）。
- **配置隔离。** Codex 一律 `--ignore-user-config` + config override；pi 一律 `--no-session`（或指定 `--session-dir`）+ 显式 `--tools`。开发机上的个人配置绝不能泄进实验。
- **ground truth 不得进入外部进程。** `AgentTask` 的 docstring 已经把这条写成契约；在把 prompt 交给 session 之前调用 `ensure_safe_environment_input()`（`common/trajectory/recorder.py:448`）fail closed。
- **输出截断标记。** Codex 的 `aggregated_output` 上限 64 KiB 且会截断；截断必须在 observation 的 `metadata` 里显式标注，不能让下游误以为是完整输出。
- **子进程回收。** 超时必杀，进程组一并清理，避免遗留的 node/uvicorn 线程拖住整批 eval。

---

## 6. PR 切分与验收

| PR | 内容 | 验收 |
|---|---|---|
| **P0-1** | `ExternalAgentRuntime` + `ExternalAgentSession` 协议 + 事件投影 + `FakeExternalSession` | 不接任何真 CLI；vanilla preset 用 fake external runtime 端到端跑通；契约测试覆盖顺序/identity/turn 索引/终止原因/失败与取消路径 |
| **P0-2** | composition root 接线（`runtime.type: external`、`environment.type: none`）+ 一个离线示例配置 | 配置校验的正反用例；资源在成功/失败/取消三条路径都被关闭 |
| **P1-1** | `CodexSession`（Python SDK 或 `codex exec --json`），`tool_mode: native` | 事件投影单测吃**录制的**真实 JSONL；live smoke 标记为可选、可跳过 |
| **P1-2** | `bridged-mcp`：`ToolGateway` → 进程内 MCP server | 一次完整的 `mcp_tool_call → ToolRequest → sandbox → ToolResponse → observation` 往返，且 `call_id` 可对账 |
| **P2** | `PiSession`（`--mode rpc`）+ `bridged-ext` | `--no-builtin-tools` 下模型可见 schema 与原生路径逐字节一致的断言 |
| **并行** | Learning 侧 `policy_source` 闸门（并入 #177） | 非 `trainable_vllm` 的 batch 进 PPO/GRPO 路径必须报错 |

每个 PR 都要满足 `AGENTS.md` 的检查清单（ruff / pytest / compileall / `git diff --check`），live 相关的检查如果没跑要在 PR 里写明原因。

---

## 7. 开放问题

1. **turn 粒度是否需要跨 agent 强制统一？** §5.3 给了一个定义，但 Codex 的 `agent_message` 与 pi 的 `message_end` 语义并不完全等价（pi 有 compaction / auto-retry 会插入额外消息）。如果要做跨 runtime 的轨迹对比，需要先冻结这个定义并写成测试。
2. ~~**本地 vLLM 是否支持 Responses API？**~~ **已由 PR #152 的 live 证据回答**：vLLM 0.23 原生同时提供 `/v1/chat/completions`、`/v1/responses`、`/v1/messages`，Codex 直接用 `wire_api="responses"` 即可，无需代理层。剩余待确认的只是**当前部署的 vLLM 版本**以及模型是否配了 `--enable-auto-tool-choice` + 对应 `--tool-call-parser`。
3. **`EpisodeResult` 与 `AgentResult` 的收敛。** #195 落了一套 Common 记录但零调用方。收敛与否影响 external runtime 的产出类型，建议单开 issue，不要在本次接入里顺手迁移。
4. **外部 agent 的成本上限。** RPent 的 Codex planner 有 `claude_code_max_budget_usd` 这类参数。我们要不要在 runtime options 里加预算/步数硬上限，超了就 `termination_reason="budget"`？

---

## 8. 实现状态（2026-08-14）

已落地（分支 `feat/reasoning-external-agent-runtime`）：

| 内容 | 位置 |
|---|---|
| `ExternalAgentRuntime` + `ExternalAgentSession` 协议 + 纯投影函数 `project_outcome` | `alphaapollo/reasoning/runtime/external_agent_runtime.py` |
| Claude Code session（`claude -p --output-format stream-json`） | `alphaapollo/reasoning/runtime/external/claude_code.py` |
| Codex session（`codex exec - --json`） | `alphaapollo/reasoning/runtime/external/codex.py` |
| pi session（`pi -p --mode json`） | `alphaapollo/reasoning/runtime/external/pi.py` |
| 离线脚本化 session + 闭合注册表 | `alphaapollo/reasoning/runtime/external/{fake,__init__}.py` |
| `runtime.type: external` + `environment.type: none` 接线与交叉校验 | `alphaapollo/workflows/main.py` |
| 离线 + 两份 live 示例配置 | `examples/reasoning/configs/external_{fake_vanilla,claude_smoke,codex_smoke}.yaml` |
| 多 agent live 对比脚本 | `scripts/run_external_agent_smoke.py` |
| 140 个测试（四份真实录制 fixture + 三个可选 live 测试） | `tests/reasoning/runtime/test_external_*.py`、`tests/workflows/test_external_runtime.py` |

三个 agent 的实测差异（这些是契约可见的差异，不是风格差异）：

| | Claude Code | Codex | pi |
|---|---|---|---|
| system prompt | `--system-prompt` 替换 | **无此 flag，只能拼进 prompt**，记 `system_prompt_inlined` | `--system-prompt` |
| 独占工具面 | ✅ `--tools ""` | ❌ 原生 shell 关不掉 | ✅ `--no-builtin-tools` |
| 配置隔离 | ✅ `--safe-mode` 干净 | ⚠️ `--ignore-user-config` 仍加载 `$CODEX_HOME/agents/*.toml`，实测 32 条 warning | ✅ `--no-session --no-approve` |
| 失败方式 | `result.subtype` 明确 | `turn.failed` | **静默**：provider 拒绝时 exit 0 + 空 assistant 消息 |
| 工具事件 | 一次调用一条 `tool_use` | 一条 `command_execution` 同时是调用和结果 | **同一次调用播报两遍**（`toolCall` block + `tool_execution_start`） |

由此产生的四个实现决定：Codex 的 32 条 startup warning 收进 `startup_warnings` 元数据而**不**变成 observation（否则凭空多出几十个 turn）；Codex 的一条 `command_execution` 记录同时是调用和结果，拆成 `tool_call` + `tool_result` 两个事件；pi 的重复播报按 call id 去重（**这个 bug 是拿到真实 pi 流之后才发现的**——构造的 fixture 里没有这种重复，对比脚本当时把 1 次调用报成 2 次）；pi 的静默失败判为 `external_error` + `empty_response`，不当作"成功但答案为空"。

与本文原计划的三处偏差，均为实现中发现的更优解：

1. **先接 Claude Code 再接 Codex/pi。** 本机可直接验真，最快证明契约成立。
2. **未知事件的处理从「fail loudly」改为「显式记录」。** 未知顶层事件与未知 content block 进 `provider_metadata["unhandled_event_types"]`，而**畸形 JSON 行仍然抛错**。理由：厂商随时会加新事件类型，直接抛错会让一次 CLI 升级打断整批实验；记录下来同样满足"不静默丢弃"，且 drift 可见。
3. **请求 messages 是重建的。** 外部 agent 的真实上下文我们看不到，`GenerationRequest.messages` 又不允许为空，因此按观测到的事件重建一份 transcript 并打上 `messages_reconstructed: true`。

真实验证（非 mock）：

- **Claude Code**（CLI 2.1.231, Sonnet）：AIME 2024 第 60 题 → **204**，3 turn，2 次 Bash 往返。
- **Codex**（codex-cli 0.147.0）：同题 → **204**，2 turn，1 次 shell 往返。
- **完整 vanilla workflow**（`problem → propose → verify → final`）在 Claude Code 与 Codex 上各跑通一次，verifier 均判 `pass`，最终答案均为 204，8 条轨迹全部 `policy_source=external_agent` / `trainable=false`。
- **对比脚本** `scripts/run_external_agent_smoke.py --agents claude_code,codex,pi`：三者均 `ok` / `correct=True`（10.8s / 32.4s / 33.5s，工具调用 2 / 1 / 1），全部 turn 非可训练。
- **pi**（0.80.10, gpt-5.4-mini）：同题 → **204**，2 turn，1 次 bash 往返。（最初因本机 pi 凭据失效跑不通——pi 与 codex 共用同一 OpenAI 账号，codex 在 2026-08-12 刷新 OAuth 时轮换了 refresh token，服务端作废了 pi 手里那份；重新登录后恢复。两份 fixture 都是真实捕获。）

尚未实现（按 #197 的 PR 切分继续）：`bridged-mcp` / `bridged-ext` 工具桥接、Learning 侧 `policy_source` 闸门。

## 9. 参考

**本仓库**
- Issue [#154](https://github.com/tmlr-group/AlphaApollo/issues/154) §2.1 / §3、[#183](https://github.com/tmlr-group/AlphaApollo/issues/183)、[#184](https://github.com/tmlr-group/AlphaApollo/issues/184)（"External runtimes can implement `AgentRuntime` without changes to `WorkflowExecutor`"）
- PR [#152](https://github.com/tmlr-group/AlphaApollo/pull/152)（closed，未合入）—— `SubprocessAgentRuntime` / `CodexRuntime` / `ClaudeCodeRuntime` 与 live 异构实验证据，分支 `reasoning/workflow-runtimes`
- Issue [#171](https://github.com/tmlr-group/AlphaApollo/issues/171)（config-driven 工具暴露与 prompt 组合，与 `role.tools` 语义相邻）、[#143](https://github.com/tmlr-group/AlphaApollo/issues/143)（工具系统 / pi 工具来源）
- `docs/reasoning/runtime-and-workflows.md`、`docs/reasoning/rollout-to-training-pipeline.md` §3.3

**Codex**
- [Non-interactive mode（官方）](https://developers.openai.com/codex/noninteractive) · [`codex exec` 文档](https://github.com/openai/codex/blob/main/docs/exec.md) · [Codex SDK](https://developers.openai.com/codex/sdk) · [Python SDK 源码](https://github.com/openai/codex/tree/main/sdk/python) · [PyPI `openai-codex`](https://pypi.org/project/openai-codex/) · [`--json` 事件速查](https://takopi.dev/reference/runners/codex/exec-json-cheatsheet/) · [vLLM 官方 Codex 集成](https://docs.vllm.ai/en/latest/serving/integrations/codex/) · [MCP 配置](https://www.usecarly.com/blog/codex-mcp-servers/)

**pi**
- [仓库](https://github.com/earendil-works/pi) · [CLI usage](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/usage.md) · [RPC 模式](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/rpc.md) · [JSON 事件流](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/json.md) · [SDK](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/sdk.md) · [extensions](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/extensions.md) · [providers](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/providers.md)

**同类实现**
- [RLinf/RPent](https://github.com/RLinf/RPent) —— `rpent/planner/{base,codex,claude_code,api_loop}.py`、`rpent/planner/utils/http_mcp_server.py`
- [alibaba/ROCK](https://github.com/alibaba/ROCK/tree/master/examples/install-agents) —— `rock_agent_config.yaml` 的 `run_cmd` / `runtime_env_config` / `env` / `post_init_cmds`
