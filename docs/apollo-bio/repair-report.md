# Bio 修复报告（2026-09-28）

本轮修复运行状态、证据关联和配置预检。代码推送目标为 `feat/apollo-bio-v0`。

## 修复内容

| 问题 | 修复后的行为 |
| --- | --- |
| Seed 成功、所有修订评测失败，仍返回正常结果 | 写入失败报告并抛出错误；不锁定结果 |
| Seed 评测失败后仍继续调用 Agent | 立即停止，记录 `seed_evaluation_failed` |
| 报告按文件时间或顺序补齐证据 | 仅按明确且唯一的 artifact ID 补齐；缺失或歧义时留空 |
| MCP 的 `artifacts` 列表未被解析 | 同时识别单个 `artifact` 和 `artifacts` 列表，保留引用并去重 |
| 模型配置错误在 STATE 推理后才暴露 | 使用共享 Runtime 校验器，在准备数据和推理前检查配置 |
| 固定路径至少跑五轮，工具上限和排名前缀写死 | 支持一轮；可用 CLI 或 Python 设置工具上限和前缀长度 |

报告新增 `status` 和 `failure`。单轮区分 `accepted`、`rejected`、`failed`。
评测失败时指标保持为空。UI 显示 `FAILED RUN`，不会把失败包装成有效结果。
旧报告仍可读取。有效评测后排名未改善，仍属于正常完成。

固定路径的默认工具上限为每个 Agent 会话 8 次，排名前缀为 10 个候选。
这两个默认值保留兼容性，现已可覆盖：

```bash
python examples/bio/run_gene_discovery.py \
  --state-model-dir /path/to/state-model \
  --perturbhd-parquet /path/to/perturbhd.parquet \
  --out /path/to/run \
  --rounds 1 --fixed-tool-max-calls 3 --proposal-top-k 5
```

该命令演示固定证据路径。`--config` 继续使用独立 YAML 协议，不混用这些 CLI 参数。
冻结的科学阈值、control 标签、协议版本和镜像 digest 保留；它们不是运行调参项。

## 验证

- 针对性回归：92 项通过。
- Bio、共享工作流、MCP、External Runtime、数据准备和 UI 回归：2287 项通过，133 项跳过。
- 4 条已有 tar 解包弃用警告；无测试失败。
- Ruff 检查和格式检查通过。既有上游 `arc_state_patch` 未纳入检查，也未修改。
- Schema 导出无新增差异；编译和 `git diff --check` 通过。

回归覆盖 Seed 失败、修订全部失败、合法拒绝、证据缺失、证据歧义、错误文件顺序、
MCP 列表封装、提前拒绝非法配置，以及单轮运行和自定义限制。

### DeepSeek V4.1

使用 `.env` 中的密钥，连接 `https://api.deepseek.com`。
模型列表接口返回 `deepseek-flash`，名称为 `DeepSeek-V4.1-Flash`。
[官方模型说明](https://api-docs.deepseek.com/api/list-models/)也给出此映射。

测试经过真实的 `WorkflowExecutor → ExternalAgentRuntime → Pi → DeepSeek → Bio MCP`。
Pi 使用隔离配置目录，只开放 `state_predict`，禁用内置工具。
STATE 返回构造效应 `G1=0.0`、`G2=1.0`，不读取真实患者或实验数据。
验收要求：有效完整排名、成功工具调用、保留 artifact ID，报告效应与对应 artifact 一致。
脱敏结果见 [deepseek_v41_smoke.json](../../examples/bio/deepseek_v41_smoke.json)。

真实调用发现并验证了 `artifacts` 列表解析缺陷。单元测试保留此返回格式作为回归输入。
密钥未写入代码、模型配置、报告或 Git。测试没有修改用户的全局 Pi 配置。

## 新版 workflow

```mermaid
flowchart TD
    A[读取配置与凭证] --> B[预检 Runtime 与运行参数]
    B --> C[准备候选与隔离标签]
    C --> D{执行路径}
    D --> E[Agent-only：按原协议提交排名]
    D --> F[固定证据：生成或核验 STATE 输出]
    D --> G[自适应：校验 mapper 并冻结预算]
    G --> H[预留预算 → STATE 推理 → 核验矩阵 → 记账]
    H --> I[Agent 根据证据选择下一次调用或提交排名]
    I --> H
    F --> J[评测 Seed]
    J --> K{Seed 评测成功?}
    K -- 否 --> X[写入失败报告并抛出错误]
    K -- 是 --> L[Agent 调用 Bio MCP 并提交修订]
    L --> M[受保护评测：接受、拒绝或失败]
    M --> N{还有轮次?}
    N -- 是 --> L
    N -- 否 --> O{至少一次修订完成评测?}
    O -- 否 --> X
    O -- 是 --> P[锁定有效结果]
    E --> Q[按各自协议做受保护评测]
    I --> Q
    Q --> R[保存该路径的结果]
    P --> S[按 artifact ID 关联证据并写报告]
    R --> S
    X --> T[释放资源]
    S --> T
```

失败规则只在有对应证据时宣布完成。报告不猜测缺失证据，也不把缺失指标当作零分。
固定路径允许既有聚合反馈；自适应路径在 STATE 调用完成前不释放评测指标。

## 验证边界

本次 DeepSeek 测试覆盖真实模型、MCP 和 Bio 排名/报告接口，STATE 与候选数据为构造数据。
没有运行真实 STATE GPU 推理、正式 PerturbHD 评测或完整实验协议，不能据此声称生物效果提升。
9 月 28 日的 DeepSeek 测试使用底层 Pi 入口。9 月 29 日已接通高层 Agent/provider 配置，
并通过 Agent-only 高层入口完成真实 DeepSeek 调用。

`_gene_discovery/run.py` 仍承载多条路径的编排。此次按缺陷修复，没有仅为减少行数继续拆分。
原工作区的既有修改保留；修复和验证在独立 worktree 中完成。

## 后续修复（2026-09-29）

- 报告读取 artifact 时调用共享 `ArtifactStore.get`，内容与 ID 不匹配即失败。
- Agent-only 的校验和执行共用 Runtime 预检，空白模型名、空白思考配置和 provider 冲突在写文件前被拒绝。
- 显式排名前缀超出候选数时拒绝；固定路径在 STATE 推理前检查，自适应路径保留同样规则。
- Gene Discovery 的 Python、CLI、YAML 和 Agent-only 支持声明 Agent/provider。
  默认 Codex 行为保留。报告记录实际 Agent/provider，不把 Pi 写成 Codex。
- 更新编排模块说明，明确固定证据与自适应路径的反馈边界；公共模块名称不变。

高层真实烟测：`run_agent_only.run → Pi → DeepSeek V4.1`，构造公开效应输入，
返回 `G2 → G1` 和 `termination=solution`。该测试不调用 STATE 或隐藏标签评测。
Provider 注册及 `.env` 加载方式见 [示例 README](../../examples/bio/README.md#external-agent-and-provider)。

本轮共享回归：2296 项通过、133 项跳过，4 条已有 tar 弃用警告。
Ruff、格式检查、Schema 导出、编译和空白检查通过。未新增生产依赖。
