# Bio 优化记录（2026-09-28）

目标：让运行路径清楚，让配置只有一个来源，让失败在花费预算前暴露。
推送目标是 `feat/apollo-bio-v0`。`main` 只作为合并来源。

## 本轮变化

- 保存已有实验代码，再合入 main 的共享 Runtime、Environment 和 MCP 更新。
- Bio 使用共享 Runtime 构造器。模型冲突由共享配置层拒绝。
- CLI 与 Python 都能调用 `run_gene_discovery_config`。
- 表型和 split 列随配置传入准备、校准、评估和报告。旧配置沿用原默认值。
- mapper 记录真实 TRAIN 特征顺序。推理前检查版本、系数、checkpoint 和基因轴。
- STATE 收据使用配置的 seed。VCC 使用统一容器模型目录和模型 binding。
- 评估器构建失败也会关闭 Runtime。H5AD 读取结束后关闭文件。
- 执行、报告、预算、STATE 适配、VCC 检查和下载各有明确文件。
- 公共入口保留对象身份。模块位置见 README。

旧 mapper 必须重新拟合为 schema 2。仅有相同特征数不能证明基因顺序相同。
旧版配置仍可读取。解析后的配置新增目标身份，因此配置摘要和跨运行记忆身份会变化。

## 执行流程

```mermaid
flowchart TD
    A[读取并校验配置] --> B[准备候选与受保护标签]
    B --> C{实验路径}
    C --> D[Agent-only：无 STATE 工具]
    C --> E[固定证据：运行或校验已有 STATE 输出]
    C --> F[自适应：冻结 TRAIN mapper 与预算]
    F --> G[STATE scout]
    G --> H[Agent 选择候选并申请剩余 STATE 调用]
    H --> I[预留预算 → 推理 → 核验矩阵 → 记账]
    I --> H
    D --> J[提交排名]
    E --> K[排名修订与受保护验证]
    H --> J
    J --> L[受保护评估]
    K --> M[写入证据与报告]
    L --> M
    M --> N[释放资源]
```

三条路径保留各自协议。固定证据路径允许既有验证反馈；自适应路径在 STATE 调用完成前不释放指标。
Agent-only 的禁用 STATE 约束保持不变。图表示协议边界，不表示三条路径已经共用同一个配置文件。

失败规则：非法配置不启动推理；mapper 不匹配不扣推理预算；已开始但失败的推理保留账本记录；
所有提案失败时抛出错误；缺失的观测不当作零分。

## 验证

执行以下回归范围：

```bash
python -m pytest -q \
  tests/workflows tests/common/environment tests/common/execution \
  tests/common/grader/bio tests/examples/bio tests/data_preprocess/bio \
  tests/reasoning/runtime/test_external_agent_runtime.py \
  tests/reasoning/runtime/test_external_bridge.py \
  tests/reasoning/runtime/test_external_codex.py
ruff check alphaapollo tests examples/bio --exclude examples/bio/arc_state_patch
ruff format --check alphaapollo tests examples/bio --exclude examples/bio/arc_state_patch
python -m alphaapollo._schema_export
python -m compileall -q alphaapollo tests examples/bio
git diff --check
```

定向回归：325 项通过，3 项跳过。覆盖配置、mapper、预算、失败清理、回放和公共入口。
共享 MCP 修复验证：31 项通过。最终完整回归：2240 项通过，133 项按测试条件跳过。
另有 4 条既有 tar 解包弃用警告；无失败。
Schema 导出无差异。CLI 帮助、Ruff、编译和空白检查通过。
`arc_state_patch` 是已有上游补丁，本轮未修改；未将其纳入 Ruff。

真实容器烟测：dense 与 CSR H5AD 均通过。使用已安装的固定 digest 镜像：
`sha256:000d02b20c420269b13248d8c3f70f43c0c6769062e5d2c924038358dc0d6e82`。
烟测输入为构造矩阵；它验证容器和工具边界，不验证生物预测质量。

## 边界与后续

- 未跑真实 STATE GPU 推理、付费 Agent 调用或正式 12-unit 实验。当前会话未配置模型目录和 PerturbHD 数据路径。
- `StateEvolutionRunner` 的公共 API 和接受规则保留。将其迁出 Common 需要单独处理下游兼容；本轮不引入 Common 到上层产品的反向导入。
- 冻结的 PerturbHD 阈值、control 标签和协议版本保留。它们是科学契约，不能作为普通运行开关修改。
- 未改 issue 状态，未合入尚未评审的实验 PR。本轮验证不能作为关闭完整实验 issue 的证据。
- 原工作区的 55 个已有修改文件逐字节核对通过。实现与验证均在独立 worktree 完成。

后续真实实验应先校验路径和 binding，再运行小预算 smoke，最后按原实验协议评测。
若 mapper 基因轴不匹配，先修复上游数据对应关系。不得改名或重排标签来绕过检查。
