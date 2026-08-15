# Apollo-Bio 实施计划

[`design.md`](design.md) 是任务、系统边界和 measurement 的唯一设计合同；本文件只回答三个问题：当前代码能
做到什么、下一步做什么、按什么 milestone 验收。当前执行主线是 PerturbHD gene hit discovery；drug hit
benchmark 的筛选可以并行进行，选择标准直接引用 design 的 D1 Gate A/Gate B，不在这里维护第二份任务定义。

## 1. 当前代码能力

当前代码已具备 self-evolving workflow 的主要控制面，但尚未具备正式 G1 的科学资产。准确地说，以下三段边界
已分别验证：

1. `ExternalAgentRuntime` 可以运行 proposal session，将 Bio scientific tools 通过 MCP 暴露给 external Agent，
   并把最终 JSON 严格解析为 coordinator-owned ranking revision。
2. STATE→response analysis→完整 proposal ranking→aggregate validation→accept/reject→rollback/replay 可以运行，
   proposal、artifacts、metrics 和 decision 有完整 lineage。
3. validation/test evaluator 可以在隔离边界中执行完整索引校验、PerturbHD metrics、validation budget 和
   test-once bundle；synthetic rootless Podman smoke 已跑通。

这三段尚未与真实 PerturbHD data、真实 Replogle STATE checkpoint 和 live external-agent CLI 组合成一次正式
运行。因此当前能证明的是系统合同和隔离机制可执行，不能证明 gene-discovery benchmark performance。

| 能力 | 当前实现 | 已验证 | 剩余边界 |
| --- | --- | --- | --- |
| 冻结任务 | `TaskPackage` 固定 `(pert, pheno)` index、manifest digest 和 STATE compatibility report | 缺失、多余、重复候选 fail closed | 12 个正式 G1 task units、split 与 hashes 尚未物化 |
| External Agent | `ExternalAgentRuntime` + `ExternalAgentRankingProposer`；每个 revision 使用独立 session/workspace | external outcome projection、严格 proposal schema、完整候选覆盖 | 尚未运行 live Claude Code/pi scientific session；当前 Codex MCP 模式不能关闭 built-ins，故 fail closed |
| Scientific tools | `state_predict`、`response_analyze`、`effect_to_hit_rank`、`artifact_get`、`benchmark_validate` | schema、grant、budget、MCP round-trip、artifact lineage、红化失败 | 真实 STATE/validator factory config、retrieval/specialist tools 尚未部署 |
| Evolution state | immutable parent、accepted head、aggregate comparator、reject rollback、resume/replay/lock | seed、accept、reject、failure、tie、lineage 测试 | 尚无正式 initial/final strategy bundle |
| Validation | exact-index preflight、PerturbHD tie semantics、aggregate-only result | metrics golden tests 与 synthetic Podman smoke | 尚未对 pinned upstream evaluator/data 做 differential reproduction |
| Test isolation | digest-pinned Podman、validation budget、test-once ledger、atomic initial/final/controls bundle | timeout、redaction、并发 claim、crash、bundle 测试 | 正式 protected image、ACL、checkpoint leakage audit、label canary |

## 2. Milestone 路线图

```mermaid
flowchart LR
  M0["M0<br/>冻结 G1 任务"] --> M1["M1<br/>复现 PerturbHD"]
  M0 --> M2["M2<br/>接入可信 STATE"]
  M1 --> M3["M3<br/>External Agent + tools"]
  M2 --> M3
  M3 --> M4["M4<br/>隔离 self-evolution"]
  M4 --> M5["M5<br/>正式 G1 评测"]
  D0["D1 requirements<br/>design §5.2"] --> M6["M6<br/>选择 D1 benchmark"]
  M6 --> M7["M7<br/>实现并评测 D1"]
  M4 -. "复用公共 pipeline" .-> M7
```

状态只有三种：`complete` 表示 gate 全部满足；`partial` 表示工作已开始但 gate 未关闭；`not started` 表示尚无
对应结果。未知项写成待验证条件，不用 `blocked` 代替具体下一步。

| Milestone | 状态 | 目标 | 交付物 | Gate |
| --- | --- | --- | --- | --- |
| M0 冻结 G1 任务 | partial | 把 PerturbHD 变成不可漂移、label-free 的公开 task package | pinned code/data/splits；12 task units；ordered index；public/protected manifests；STATE compatibility 与 leakage report | 所有 revision/hash 可复查；Agent 输入不含 validation/test labels；不从方法交集缩小 index |
| M1 复现 PerturbHD | partial | 证明本地 evaluator 与 upstream 是同一任务 | hit construction；Recall@Budget/FDR differential tests；Mean 与可运行 baselines；四 datasets × 三 seeds 聚合 | 指标与 pinned upstream 一致；差异有审计说明；不自建 overall score |
| M2 接入可信 STATE | partial | 为正式 G1 生成可审计且无 test leakage 的 STATE evidence | checkpoint/config/map hashes；公开 basal/control artifacts；batch inference；Hallmark effect artifacts；coverage report | checkpoint 未见所选 test responses/labels；完整 index 可映射；非零退出、缺 row 和不兼容 context fail closed |
| M3 External Agent + scientific tools | partial | 让 external reasoning Agent 真正调用工具、分析结果并改 proposal | Bio MCP composition；live external session；proposal parser；STATE/analysis/retrieval artifacts；tool grants 与成本记录 | trajectory 证明 Agent 读取真实 tool result 后改变 ranking；不能调用 shell/hidden test；每个 revision 完整覆盖候选集 |
| M4 隔离 self-evolution | partial | 在 validation 上无人干预地多轮进化，并保持可回滚和不可泄漏 | 3–5 轮 smoke；accepted/rejected/failed revisions；label canary；protected evaluator image；resume/replay；固定预算 | 每个评分 revision 有 STATE lineage；只返回 aggregate validation；reject 后 head 不动；test 不进入 Agent catalog/memory |
| M5 正式 G1 评测 | not started | 一次性评估冻结的 initial/final/controls 并形成可复查报告 | locked strategy bundle；test-once receipt；Recall curves；95% CI；baselines；ablations；runtime/cost；trajectory | test ledger 只 claim 一次；报告四 datasets × 三 seeds；性能结论不超出 benchmark 支持范围 |
| M6 选择 D1 benchmark | partial | 按 design §5.2 从公开任务中选出可复现且可做 STATE audit 的 drug hit-ranking benchmark | Ruiqiu benchmark card；官方 baseline/evaluator 复现；Gate A verdict；供 Gate B 使用的原始 IDs/context 字段 | Gate A 十项全 pass；本地指标与官方一致；失败候选有明确 reject reason |
| M7 实现并评测 D1 | not started | 对选定 benchmark 完成 STATE 兼容审计，并复用公共 Agent/tool/evolution/evaluation pipeline | Gate B report；frozen D1 TaskPackage；STATE evidence；initial/final/controls；test-once receipt | 不改变官方候选、split、hit 或 metric；STATE lineage 完整；正式 hidden test 可重放 |

## 3. 每个 milestone 的实施任务

### M0 — 冻结 G1 任务

- 固定 `snap-stanford/perturb-hd@36620ca...` 的 code、data、官方 split pickle 和逐文件 hash。
- 按 upstream 生成 K562、RPE1、HepG2、Jurkat × seed 1/2/3 的 12 个 task units。
- 从可信 split 构造 ordered evaluation index；public manifest 只含候选与配置，protected bundle 才含 labels。
- 固定 Replogle checkpoint 训练 provenance；若见过目标 test response/labels，则更换组合或取消该 unit。

### M1 — 复现 PerturbHD

- 对 pinned evaluator 做 differential tests，覆盖 budget boundary tie、FDR tie RNG、phenotype 顺序和无合法 cutoff。
- 复现 upstream top-2% hit construction、Mean 和可运行公开 baselines。
- 保留 per-phenotype/per-seed 原始结果；正式报告按 upstream 先 phenotype macro，再跨三 seeds。

### M2 — 接入可信 STATE

- 构建 external MCP factory 所需的真实 STATE adapter 配置，不把 validation/test response cells 放入 tool workspace。
- 对同一 task unit 批量运行一次 STATE 并缓存 content-addressed response artifact，避免逐候选重复全量 inference。
- 将 response 转换为 Agent 可读的方向、幅度、Hallmark effect 和 context diagnostics；失败不暴露 host path/stdout。

### M3 — External Agent + scientific tools

- 使用最新 main 的 `ExternalAgentRuntime`；external session 通过 Bio MCP stdio server 调用 runtime-local tools。
- production session 必须关闭 Agent 自带的 shell/file tools，仅保留 task-granted scientific tools。当前使用
  Claude Code 或 pi；最新 main 的 Codex MCP 模式无法关闭 native tools，因此明确拒绝该组合。
- 将 `ExternalAgentRankingProposer` 接入 `StateEvolutionRunner`，对 proposal JSON、parent、revision 和完整候选覆盖
  由 coordinator 校验，Agent 不能自行改变 lineage。
- 增加 retrieval/specialist tool 前，先冻结它的输入、输出、revision、成本和 provenance；不建立通用空框架。

### M4 — 隔离 self-evolution

- 构建签名、digest-pinned protected evaluator image，并运行 no-network/no-mount/read-only label canary。
- 预注册轮数、validation calls、compute budget、primary/guardrail comparator 和失败策略。
- 跑 3–5 轮 live smoke；核对 Agent analysis→tool evidence→strategy diff 的因果链和 append-only replay。
- test-once 在调用前 claim；crash 也消耗机会；test receipt 不写回下一轮 prompt 或 memory。

### M5 — 正式 G1 评测

- evolution 开始前锁定 initial 与 controls，结束后追加并锁定 final，组成一个 `FinalEvaluationBundle`。
- 在一个 test-once claim 中评估 bundle；报告 Recall@Budget(5%)、Recall@FDR(20%)、完整 curves 和 CI。
- 对比 upstream baselines、STATE-only、retrieval-only、no-evolution、random/mean，并报告调用成本与失败率。

### M6 — 选择 D1 benchmark

- 将 [`design.md` §5.2](design.md#52-d1drug-hit-discovery) 的 Gate A 验收单直接交给 Ruiqiu；不要求他设计
  STATE、Agent prompt 或 self-evolution。
- 优先复现 CARA Virtual Screening；Lo-Hi 作为外部 ranking 对照；Rhaister regression 记录为 reject case。
- 对每个候选提交一页 benchmark card、Gate A 逐项证据、官方 baseline prediction 和本地 evaluator 输出。
- Apollo-Bio 团队只对 Gate A 通过者做 Gate B；任何失败都写明缺失合同和下一步，不自行补 hit threshold。

### M7 — 实现并评测 D1

- 选择 upstream 正式定义且通过 Gate B 的完整 task unit，冻结 candidate index、split、labels、metric 和 revisions。
- 为该 task package 配置 ST-Tahoe resolver、STATE evidence adapter 和 task-specific ranking conversion。
- 复用 M3–M5 的 external Agent、MCP tools、isolated evolution 和 test-once 合同，不另建第二套 pipeline。
- 报告 upstream primary metrics、baselines、initial/final/controls、成本和失败率；不把 benchmark hit 称为新湿实验发现。

## 4. Evolution accept/reject 合同

- Primary：G1 validation Recall@Budget at 5%。
- Guardrail：Recall@FDR at 20% 不得发生超过预注册容差的回退。
- 多 dataset/seed 聚合、容差和统计检验必须从 upstream 合同解析并在正式运行前冻结。
- 同分时保留 tool/model runtime/cost 更低的 strategy。
- evaluator error、timeout、NaN、缺失、多余或重复 row 一律 reject；accepted head 不移动。
- test 结果不参与 accept/reject，不回流 evolution memory，也不触发规则修改。

## 5. 项目完成定义

```text
frozen external task + trusted STATE + granted scientific tools
→ External Agent analyzes tool evidence and revises a complete ranking
→ isolated validation drives bounded accept/reject evolution
→ lock initial/final/controls
→ evaluate hidden test exactly once
→ publish benchmark-aligned metrics, controls, cost and full provenance
```

G1 只有在 M0–M5 全部 `complete` 后才算完成。M3 或 M4 的 synthetic success 只证明执行链；M5 的正式 hidden
test 才能产生 benchmark performance。D1 不属于 G1 完成条件；M6 负责选定任务，M7 的正式 hidden test
完成后才能报告 drug hit-discovery performance。

## 6. 强制边界

- 不修改外部 task、hit definition、split、budget、evaluator 或 hidden labels。
- 不把没有真实 tool call、artifact feedback 和 proposal change 的多轮对话称为 self-evolution。
- 不用 LLM judge 评生物学正确性，不从 test artifacts、cache、日志或异常信息恢复 labels。
- 不只报告 best run；accepted、rejected、failed revisions 全部保留。
- 当前 G1 只使用通过 split 审计的公开 Replogle 单基因扰动；Tahoe compound-dose 用于 M6/M7 的 D1 兼容审计。
- 新 SMILES、组合扰动、连续 dose/time、sequence variant、过表达、自定义 checkpoint 或 STATE fine-tuning
  属于 Further Work，不进入当前 measurement。
- External Agent 不得绕过 Bio MCP/ToolBridge 调 shell、读取 hidden artifacts 或直接调用 evaluator backend。
- specialist models 只能提供 evidence，不能改变候选词表、STATE mapping 或 benchmark ground truth。

## 7. 当前验证记录

- `tests/workflows/bio` 覆盖 task package、scientific tools、ExternalAgentRuntime proposal、MCP round-trip、
  evolution state、PerturbHD metrics、sandbox policy 和 test-once failure paths。
- synthetic Podman smoke 已验证 seed→STATE-informed revision→aggregate validation→accept→trajectory persistence；
  synthetic Recall 只用于控制流验证，不是 benchmark 分数。
- 全仓 `python -m pytest -q` 当前会在既有 on-policy collection 处因环境中的 `verl` 缺少
  `verl.utils.ray_utils.get_event_loop` 中止；不得记为 Bio failure，也不得记为全仓通过。

代码改动完成后按顺序运行：

```bash
python -m pytest -q tests/workflows/bio
ruff check alphaapollo tests
ruff format --check alphaapollo tests
python -m alphaapollo._schema_export
python -m compileall -q alphaapollo tests
git diff --check
```

live external CLI、GPU STATE、大型公开数据和正式 evaluator 未运行时必须明确记录原因。
