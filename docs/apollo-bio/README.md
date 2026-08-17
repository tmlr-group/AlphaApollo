# Apollo-Bio

Apollo-Bio 的当前目标是 **self-evolving, tool-using perturbation hit discovery**：Agent 调用 STATE、
检索、数据分析和其他专业模型工具，分析返回的 artifacts，持续优化 gene/drug proposal，并最终在隔离的
外部 benchmark 上验证是否用更少实验预算发现了更多真实 hits。

被持续优化的是 Agent 的科学假设、工具调用计划、proposal 和 ranking strategy，而不是 STATE weights：

```text
reasoning model → choose/call tools → STATE + retrieval/analysis/other-model artifacts
                → analyze evidence → optimize gene/drug proposal
                → fixed validation → persistent memory → next hypothesis
```

Agent 不是一次性填写 proposal JSON，而是在统一 `ToolSpec`/`ToolBridge` 接口上持续选择并调用工具。STATE
是必需的 response-prediction tool；检索、AnnData/通路分析和 task-declared specialist models 提供辅助
证据。所有输出先落为可追溯 artifact，再返回 Agent 用于下一轮 proposal。

科学任务不由 Apollo-Bio 自定义：

- **G1 Gene hit discovery**：采用 [PerturbHD](https://github.com/snap-stanford/perturb-hd) 的公开
  CRISPRi hit 定义、split 和 Recall@Budget/Recall@FDR measurement；Agent 必须调用公开 Replogle STATE
  checkpoint，并可调用授权的检索、分析和辅助专业模型工具。
- **D1 Drug hit discovery**：任务形式固定为 query-conditioned compound ranking；候选、binary hit、split、
  evaluator 和 early-retrieval metric 必须来自同一个公开 benchmark。当前按 [`design.md` §5.2](design.md#52-d1drug-hit-discovery)
  的两级 gate 筛选：Ruiqiu 负责复现 benchmark 合同，Apollo-Bio 团队负责 STATE compatibility audit。

对工程实现，G1 和 D1 都是固定候选池上的 ranking：gene 或 compound 是 candidate，实验场景是 query，STATE
response 是 feature，实验 hit 是 hidden positive label。D1 当前优先审计 CARA Virtual Screening；Lo-Hi 是
外部 ranking 对照，Rhaister sensitivity R² 属于 regression reject case。候选只是检索起点，不代表已通过
STATE compatibility gate。

### Benchmark alignment 状态

- **G1：design-aligned、implementation-partial。** 已实现 label-free task contract、严格 ranking preflight、
  PerturbHD 指标语义、Podman validation/test-once 边界、五个 Bio scientific tools、
  `ExternalAgentRuntime` + Bio MCP model/tool loop 和
  可回滚 STATE evolution kernel。最终仍必须向 PerturbHD 提交覆盖冻结 evaluation index 的
  完整 `(pert, pheno, hit_score)`
  ranking，复现其四数据集、三 splits、top-2% hit labels、Recall@Budget 和 Recall@FDR；Agent 的工具循环只是
  生成 ranking 的方法，不能读取 test labels；还必须证明 STATE checkpoint 没见过所选 test responses/labels。
- **D1：benchmark selection in progress。** M6 正在按统一验收单复现外部 benchmark；M7 在选定 task 并通过
  STATE compatibility audit 后，复用同一个 external Agent、tool-use、evolution 和 test-once pipeline。

若 G1 在严格隔离的 test 上优于 baselines，只能说明该 workflow 在这些已测 CRISPRi screens 和 Hallmark
phenotypes 上更善于优先排序已知候选基因。它不等于发现了未经实验验证的新基因、证明了临床因果性，或
证明 STATE/Agent 能泛化到任意基因、细胞和疾病。要证明 Agent tool use 本身有贡献，还必须优于
STATE-only、retrieval-only、no-evolution 和 random/mean 等 ablations。

当前模型边界同样不自行扩张。只使用 Arc Institute
[公开 STATE collection](https://huggingface.co/collections/arcinstitute/state) 已发布的扰动 mapping：

- Replogle checkpoints：单基因 genetic perturbation；只有 training split 与所选 test 隔离的兼容版本才可用于 G1；
- Tahoe checkpoints：数据集中已有的 compound-dose condition，用于 D1 benchmark 的 STATE compatibility audit；
- Parse checkpoints：cytokine stimulation，属于公开能力，但不属于当前要求的 gene/drug task。

Agent 输出 gene 或 compound-dose 的结构化候选，resolver 检查其是否属于对应 checkpoint mapping。自然语言
只用于假设与理由；任意新 SMILES、组合扰动、连续 dose/time、sequence variant 等不属于当前公开模型
能力，统一列为 [`design.md`](design.md) 中的 Further Work。

当前代码包含 `TaskPackage`/STATE compatibility、`state_predict → response_analyze → proposal ranking →
benchmark_validate` artifact 链、External Agent MCP tool execution、accepted-head evolution/replay、严格
PerturbHD ranking/metrics，以及无网络、只读、digest-pinned Podman evaluator 和原子 test-once bundle。

这仍不是正式 benchmark 完成：真实 PerturbHD data/splits/labels、公开 baseline、G1 STATE checkpoint 与数据
泄漏审计、真实 GPU STATE inference、live external-agent scientific run、正式 evaluator image 和
initial/final benchmark run 尚未落地。当前 M0–M4 为 partial，M5 未开始；D1 的 M6 已开始，M7 未开始。因此目前
**没有正式 benchmark performance**，只有接口与隔离合同的测试结果。External Agent production path 当前
使用能关闭 built-in tools 的 Claude Code、pi 或最新 main 的 `codex_via_pi`；原生 `codex exec` MCP
模式仍不能关闭 built-ins，故 fail closed。

- 任务、进化边界与 measurement：[`design.md`](design.md)
- 工作包与验收：[`plan.md`](plan.md)
- 旧文档：[`archive/README.md`](archive/README.md)
