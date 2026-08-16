# AlphaApollo Issue #252 机器人架构交接

更新时间：2026-08-16  
当前工作树：`AlphaApollo-robotics-integration-v3-main`  
当前分支：`feat/robotics-integration-v3-main`

## 当前结论

机器人闭环的核心链路已经打通，并且成功判定只来自 `RobotBackend` 的环境状态，不接受 agent 的 `finish(success)` 或普通文本伪造成功。

当前集成分支基于后端分支，已经包含 RobotEnvironment、后端适配器、私有 task payload 路由和通用 Workflow 资源组合。生产环境的 LIBERO/RoboCasa/remote 配置入口、MCP 服务和 end-to-end 示例仍需要继续补齐。

## 已完成

### PR/分支

- PR #254：执行契约、机器人 schemas、`FakeBackend`、语义工具基础和 Python 3.10 兼容修复。
  - https://github.com/tmlr-group/AlphaApollo/pull/254
  - 当前 CI 已通过，`MERGEABLE`。
- PR #257：`RobotEnvironment`。
  - https://github.com/tmlr-group/AlphaApollo/pull/257
  - 当前实现已 cherry-pick 到本集成分支。
- PR #258：LIBERO、RoboCasa、Remote backend 以及 RPent-compatible HTTP transport。
  - https://github.com/tmlr-group/AlphaApollo/pull/258
  - 当前 PR 基于 #254，工作树中已包含对应提交。
- 当前集成分支尚未创建新的远程 PR；稳定后应创建一个依赖 #257/#258 的 integration PR。

### 已实现的核心行为

- `RobotBackend` 负责 `reset/observe/execute/close` 和 backend-owned termination。
- `RobotEnvironment` 负责 episode lifecycle、turn/step budget、agent-visible observation 和生命周期释放。
- `finish` 只是 agent claim；环境是否成功由 backend 的 `terminated/truncated/success` 决定。
- `vla_act` 先调用 VLA provider，再把每个 action 交给 `RobotBackend.execute`；VLA provider 本身不能直接改变环境。
- `segment`、`detect_objects` 和 `vla_act` 通过 `RoboticsToolExecutor` 进入统一的 `ExecutorToolBridge`。
- `ToolCatalog` 在真正执行前校验 tool id 和语义参数；catalog 拒绝不会伪造 execution audit record。
- 同一个 perception provider 的 `segment`/`detect_objects` executor 关闭时会去重。
- `WorkflowInput.task_payload` 与 prompt-visible `metadata` 分离；私有环境参数不会被 `{metadata}` 模板渲染进 prompt。
- `task_payload_envelope: robot_task` 可以把预处理数据转换为：

  ```text
  instruction
  benchmark
  backend_metadata
  ```

- 数据集 public record 与 sidecar private record 按 id join，校验 duplicate/missing/invalid payload，并且不会把 private `answer` 复制到 agent 输入。
- 当前通用 Workflow 已能通过配置组合 fake robotics backend、fake VLA/perception provider 和机器人语义工具，跑完 backend 判定成功的闭环。
- 构造资源中途失败时会关闭已经创建的 backend/provider，避免远程连接或模型服务资源泄漏。

## 当前提交

当前 integration 分支最近提交如下：

```text
30fc012e feat(robotics): compose semantic tools in workflows
0a5796da feat(workflows): route private task payloads to environments
262fe8b1 feat(robotics): add RPent HTTP transport
14c948a3 feat(environment): add RobotEnvironment for #252
e2cd2bda feat(robotics): add LIBERO backend adapter
ca73d0a2 feat(robotics): add remote backend adapter
e21d376b feat(robotics): add RoboCasa backend adapter
```

主要改动位置：

- `alphaapollo/common/environment/robotics/`
- `alphaapollo/common/execution/robotics/`
- `alphaapollo/common/execution/tools/robotics/`
- `alphaapollo/common/environment/default/bridge.py`
- `alphaapollo/workflows/data.py`
- `alphaapollo/workflows/config.py`
- `alphaapollo/workflows/executor.py`
- `alphaapollo/workflows/resources.py`
- `tests/common/execution/robotics/`
- `tests/common/execution/tools/test_robotics_semantic.py`
- `tests/common/environment/test_robot_environment.py`
- `tests/workflows/`

## 验证记录

验证机器：A800（Python 3.10，环境 `/data/zhida/envs/alphaapollo-vla`）。

最近一次同步 integration 改动后的结果：

```text
pytest -q
1682 passed, 24 skipped in 42.48s

ruff check ...
All checks passed!

ruff format --check ...
6 files already formatted
```

定向机器人闭环测试：`15 passed`。

## 尚未完成的工作

### 1. 把生产 backend 接入 Workflow resource composition

当前 `alphaapollo/workflows/resources.py` 的 robotics resource composition 主要支持 fake backend/provider，用于离线闭环和测试。下一步要增加：

- `backend.type: libero`
  - 从 endpoint 创建 `HttpRobotRpcTransport` 和 `LiberoBackend`。
  - 使用 `ArtifactStore` 保存相机图像，并把 `ArtifactRef` 传给 observation。
- `backend.type: robocasa`
  - 创建 `RoboCasaBackend`，保持 task_name/layout_id/style_id/scene_seed 精确一致。
- `backend.type: remote`
  - 创建 `RemoteBackend`，将 canonical `RobotTask/RobotAction/RobotTransition` 通过 RPC 传输。
- 统一 backend options 的 strict validation、timeout 和 close 责任。
- 让 `RobotEnvironment` 在需要时使用 artifact loader；不要把机器本地路径写入 agent-visible observation。

### 2. 把 MCP provider 接入资源组合

核心 `MCPVLAProvider`/`MCPPerceptionProvider` 已经是 provider-neutral adapter，但 composition root 还没有根据 YAML 创建具体 MCP client。建议增加：

- `provider.type: mcp` 配置：`url`、`provider`、`model`、tool name 和 timeout。
- 一个 lazy-import 的 Streamable HTTP MCP client，避免基础安装强制依赖 MCP runtime。
- provider close 委托到 MCP client，并保持重复 close 幂等。
- 如需跨进程传图像，采用显式 artifact resolver 或受控的 artifact payload；不要恢复 shared-local-path `image_ref` 约定。

### 3. 增加 `examples/robotics/`

Issue #252 要求的目录：

```text
examples/robotics/
├── configs/libero_demo.yaml
├── services/
│   ├── README.md
│   ├── sam3_server.py
│   ├── vla_server.py
│   ├── serve_local.sh
│   └── stop_local.sh
└── run_libero_demo.py
```

服务建议使用 FastMCP/Streamable HTTP，但服务实现只负责模型服务和结果 schema，不把 simulator 进程塞进模型服务包。VLA/SAM3 的真实模型加载应通过明确的 provider hook 或独立依赖完成；默认可以提供 deterministic connectivity smoke handler。

### 4. A800 真实依赖验证

- 在 `/data/zhida` 的 RPent/LIBERO 环境启动实际 `env_server.py`，验证 LIBERO metadata、task language、reset、step 和 terminal success。
- 安装或确认 RoboCasa/MuJoCo 依赖后，跑 scene tuple 和 native `_check_success` 测试。
- 启动两个 MCP 服务，验证 `vla_act`、`segment`、`detect_objects` 的端到端调用和 timeout/close 行为。
- 重新跑完整 Python 3.10 suite、Ruff 和敏感信息扫描。

### 5. PR 和 issue 收尾

- 将生产 backend/provider composition、services、demo 和 tests 提交为新的 integration PR，PR body 链接 #252、#257、#258。
- 保持 #254 为基础 contracts/tools PR，不把 examples 或 backend integration 反向塞回 #254。
- 在 #252 更新完成项、剩余项和依赖关系。
- 等待 environment、LIBERO preprocessing、RoboCasa preprocessing 三个负责人提供最终接口/数据路径后，补齐 demo config 的真实路径。

## 接手时的推荐顺序

1. 先确认 #254、#257、#258 的 base/head 和 CI 状态，不要在原始 dirty worktree 上操作。
2. 在 `AlphaApollo-robotics-integration-v3-main` 实现 production resource composition，并先用 fake backend 做测试。
3. 加 MCP client 和 `examples/robotics`，先跑本地 deterministic smoke，再连 A800 服务。
4. 用 A800 的实际 LIBERO/RoboCasa 环境做 backend integration test。
5. 提交 integration PR，最后再更新 issue #252 的 checklist 和运行说明。

## 重要不变量

- 不允许 agent 文本、`finish(success)`、provider 自报分数覆盖 environment/backend success。
- VLA 只产生 `RobotAction`；真正执行必须经过 `RobotBackend.execute`。
- private task payload 不得进入 prompt、tool schema 或普通 public metadata。
- 任何一次“执行成功”都必须有 canonical `ToolResponse` 和 audit record；preflight/catalog error 不算 attempted execution。
- 基础导入不能强制安装 LIBERO、RoboCasa、MuJoCo、NumPy、MCP 等可选依赖。
- 不要修改用户原始目录 `/Users/zhouzhida/Desktop/alpha robotics/AlphaApollo-robotics-v0` 中已有的未提交改动。
