# Apollo-Bio Self-Evolving Discovery 设计

## 1. 目标

Apollo-Bio 解决一个开放式、可验证的问题：**让 Agent 调用 STATE、检索、分析和其他专业模型工具，持续
优化 gene/drug proposal，并在外部冻结 benchmark 上用更少实验预算发现更多真实 hits。**

开放式体现在 Agent 可以自由形成科学假设、选择工具、组合多源证据并提出候选池内尚未尝试的候选；可验证性来自冻结的
validation/test data、hit labels 和 evaluator，而不是 LLM judge。目标不是提高某个模型自身的分数，
而是通过 model/tool use 更有效地解决 gene discovery 和 drug discovery 问题。

## 2. 设计理念

1. **外部任务定义正确性。** Candidate、hit、split、evaluator 和 measurement 继承公开 benchmark；Apollo-Bio
   只优化解题方法，不创造更容易的任务。
2. **Agent 是决策者，工具是 evidence provider。** Reasoning model 决定假设、工具选择和 proposal；STATE、
   retrieval、analysis 和 specialist models 返回证据，不直接充当实验真值。
3. **一个概念只有一个权威来源。** `design.md` 定义任务和系统合同，`plan.md` 定义实施状态；task manifest
   定义候选与版本，ToolCatalog 定义可调用工具，evaluator 定义指标，accepted head 定义当前 strategy。
4. **可变 strategy，冻结科学边界。** Evolution 可以改变 evidence synthesis、ranking 和 acquisition policy；
   不能改变 STATE weights、candidate universe、labels、split、metric 或 test-access policy。
5. **验证与探索分离。** Agent workspace 和 validation/test evaluator 使用不同信任域；validation 只返回
   aggregate feedback，test 在 strategy 锁定后只调用一次。
6. **证据链优先于自然语言结论。** 每次 proposal change 必须回链到 tool call、typed artifact、model/data
   revision 和 aggregate decision；无法重放的“灵感”不构成可验证 evolution。

这套设计刻意保持三层：external Agent runtime 负责推理生命周期，Bio tool layer 负责科学证据，benchmark
layer 负责不可被 Agent 修改的验证。三层通过已有合同连接，不复制各自的 validation、状态机或配置权威。

## 3. 什么才算 self-evolving

```text
读取当前 proposal strategy、历史实验、失败案例和已有 tool artifacts
→ 提出一个可证伪的科学假设与 gene/drug proposal
→ 自主选择并调用 STATE、检索、分析或其他专业模型工具
→ 综合各工具返回的证据、冲突、失败和不确定性
→ 优化下一版 proposal、工具调用计划或 proposal policy
→ 运行冻结 validation evaluator
→ 按预注册规则 accept/reject
→ 将 proposal、tool trajectory、证据和决策写入持久 memory
→ 重复；结束后只调用一次 hidden test evaluator
```

每轮必须持久化 proposal、tool calls、model/tool artifacts、Agent analysis 和下一步决策；被接受的
proposal strategy/policy 成为新的 revision。只修改临时 prompt、机械重复相同工具调用，或没有根据新
evidence 改变后续 proposal，均不算 self-evolving。

当前版本冻结公开 STATE checkpoint、weights 和 perturbation representation。Agent 必须分析 STATE 与其他
授权工具返回的 evidence 来改进后续 gene/drug proposal；可持久化的 self-evolving state 包括科学假设、
工具调用策略、evidence synthesis、proposal history、calibration/ranking 和 acquisition policy，不训练
新的 STATE。

该外层流程采用 Rhaister 公开 autoresearch protocol 的关键约束：一次一个假设、validation-driven
accept/reject、完整实验日志、test 只在最终调用。它是进化协议，不替代科学 benchmark。

## 4. 公用 pipeline

Apollo-Bio 的核心不是固定顺序地串联模型，而是一个 **model-driven tool loop**：Agent reasoning model
根据当前问题选择工具、读取结构化 artifact、分析证据并优化 gene/drug proposal。STATE 是必需的细胞响应
预测工具；检索、数据分析和其他专业模型通过同一个工具接口按需调用。任务本身、已选任务候选集、STATE weights
和 evaluator 始终冻结。

```mermaid
flowchart TD
  PKG["Preselected and frozen task package<br/>dataset、已选候选集、split、evaluator、model/tool grants"]

  subgraph AB["Apollo-Bio — model-driven tool-use discovery pipeline"]
    direction TD

    subgraph AG["Agent reasoning — core proposal optimization loop"]
      ER["ExternalAgentRuntime<br/>独立 session、workspace、结果投影"]
      A["Reasoning model<br/>理解问题、形成假设、选择下一步工具"]
      C["Structured tool call<br/>tool ID + schema-valid arguments"]
      Z["Evidence synthesis<br/>比较 artifacts、识别失败与不确定性"]
      B["Optimized proposal<br/>gene / compound-dose + rationale"]
      M["Persistent memory<br/>proposal、evidence、decision、parent revision"]
    end

    subgraph TI["Unified tool interface — one contract for every backend"]
      MCP["Bio MCP stdio server<br/>external agent 的工具协议入口"]
      CAT["ToolCatalog / ToolSpec<br/>工具发现与输入输出 schema"]
      BR["ToolBridge.dispatch<br/>allowlist、budget、timeout、policy"]
      AR["ArtifactStore + TrajectoryStore<br/>typed outputs、lineage、model/tool revisions"]
    end

    subgraph DT["Agent-callable scientific tools"]
      R["Retrieval tools<br/>literature / gene / drug / pathway evidence"]
      DA["Analysis tools<br/>AnnData QC、DE、enrichment、response summary"]
      ST["state_predict — required<br/>公开 STATE checkpoint"]
      OM["specialist_model.run — task-declared<br/>sequence / chemistry / other evidence model"]
    end

    subgraph VE["Protected ranking and verification tools"]
      H["effect_to_hit_rank<br/>task-specific score and full ranking"]
      V["benchmark_validate<br/>只返回 aggregate validation metrics"]
      Q{"达到预注册 accept 条件?"}
      L["锁定 best validation revision"]
      T["test-once coordinator<br/>不属于 Agent tool catalog"]
      O["Final report<br/>指标、成本、trajectory、provenance"]
    end

    ER --> A
    A --> C --> MCP --> BR
    CAT --> C
    CAT --> MCP
    BR --> R
    BR --> DA
    BR --> ST
    BR --> OM
    BR --> H
    BR --> V
    R --> AR
    DA --> AR
    ST --> AR
    OM --> AR
    H --> AR
    V --> AR
    AR --> Z --> B
    B -->|"继续收集证据"| A
    B --> H
    V --> Q
    Q -->|"accept / reject + metrics"| M --> A
    M -->|"evolution budget 用尽"| L --> T --> O
  end

  PKG -->|"public task specification"| ER
  PKG -->|"tool grants and frozen revisions"| CAT
  PKG -->|"basal cells and candidate IDs"| ST
  PKG -->|"task-specific conversion"| H
  PKG -->|"isolated validation labels"| V
  PKG -->|"isolated test labels"| T
```

最外层 `Apollo-Bio` 框表示系统边界，内部四个框分别对应 Agent reasoning、统一工具接口、科学工具和隔离
评测。当前 Agent 执行入口采用最新 main 的 `ExternalAgentRuntime`；能关闭 built-in tools 的 Claude Code
或 pi session 通过
Bio 专属 MCP stdio server 调用 runtime-local scientific tools，再由同一个 `ToolBridge` 执行授权、预算和
artifact 合同。核心闭环是 `reason → call tool → receive artifact → analyze → update proposal`，而不是
`prompt → STATE → score` 的固定三步。

框外的 task package 在搭建 pipeline 前已经完成任务选择、数据筛选、checkpoint 兼容性确认和版本冻结，
不是 evolution loop 的一部分。所有模型和工具输出都先写入 artifact/trajectory，再返回 Agent；STATE 或
其他专业模型给出的是 proposal-support evidence，不是实验真值。Agent 可以改变工具调用计划、proposal
和 proposal policy，但不能改变工具实现、公开 checkpoints、task 或 evaluator。

### 4.1 组件权威与责任边界

```mermaid
flowchart TB
  subgraph ORCH["Coordinator trust domain"]
    TP["TaskPackage<br/>候选、split refs、tool grants、digests"]
    ER["ExternalAgentRuntime<br/>session/workspace/lifecycle"]
    EV["Evolution state<br/>accepted head、parent、budget、replay"]
    TC["Test-once coordinator<br/>locked final bundle"]
  end

  subgraph AGENT["External Agent process"]
    RM["Reasoning model<br/>hypothesis、tool choice、proposal"]
  end

  subgraph TOOL["Scientific tool process"]
    MCP["Bio MCP server<br/>runtime-local ToolSpecs"]
    TB["ToolBridge<br/>grant、budget、timeout"]
    ST["STATE / analysis / retrieval / specialist models"]
    AS["ArtifactStore<br/>typed evidence + lineage"]
  end

  subgraph EVAL["Protected evaluator trust domain"]
    VL["Validation labels + evaluator"]
    TL["Test labels + evaluator"]
  end

  TP --> ER --> RM
  TP --> MCP
  RM <--> MCP --> TB --> ST --> AS --> MCP
  RM -->|"complete ranking proposal"| EV
  EV -->|"validation submission"| VL
  VL -->|"aggregate metrics only"| EV
  EV -->|"accepted context + artifact refs"| ER
  EV -->|"locked initial/final/controls"| TC --> TL
```

| 权威 owner | 唯一负责 | 明确不负责 |
| --- | --- | --- |
| External benchmark | task、labels、split、metric、evaluator | Agent 的工具选择和 reasoning |
| `TaskPackage` | 公开候选 index、artifact revisions、tool grants | hidden labels、运行时 accept/reject |
| `ExternalAgentRuntime` | external session、workspace、event projection、cleanup | scientific tool semantics、benchmark scoring |
| Bio MCP + `ToolBridge` | 工具发现、dispatch、allowlist、budget、typed response | Agent policy、final-test access |
| Scientific tool adapter | STATE/analysis/retrieval evidence 与 provenance | 实验真值、strategy acceptance |
| Evolution state | parent revision、accepted head、rollback、replay | 修改 evaluator 或查看逐候选 labels |
| Protected evaluator | exact-index scoring 与 aggregate receipt | proposal generation、Agent memory |
| Test-once coordinator | 锁定 bundle、原子 claim、最终 receipt | 给 Agent 提供下一轮 feedback |

### 4.2 一轮 evolution 的运行时序

```mermaid
sequenceDiagram
  participant C as Coordinator
  participant E as ExternalAgentRuntime
  participant A as External Agent
  participant M as Bio MCP / ToolBridge
  participant S as STATE + scientific tools
  participant V as Validation sandbox
  participant R as Evolution state

  C->>E: AgentTask(accepted head, aggregate history, artifact refs)
  E->>A: start isolated external session
  A->>M: state_predict / artifact_get / analysis call
  M->>S: validate grant and execute
  S-->>M: typed artifact + provenance
  M-->>A: structured tool result
  A->>A: analyze evidence and revise ranking
  A-->>E: complete ranking + rationale
  E-->>C: normalized external outcome
  C->>V: full-index validation submission
  V-->>C: aggregate Recall metrics + receipt
  C->>R: accept or reject revision
  R-->>E: next accepted context
```

这里 external Agent 可以在一次 session 内多次调用工具；coordinator 只接受覆盖 frozen index 的最终 ranking。
validation sandbox 不属于 MCP server，也不向 Agent 暴露原始 labels。`benchmark_validate` 只是 aggregate-only
validation capability；`benchmark_test` 不存在于任何 Agent tool catalog。

### 4.3 公用输入输出合同

| 阶段 | 输入 | 输出 | 固定边界 |
| --- | --- | --- | --- |
| Proposal | 当前 proposal strategy、历史结果、已有 tool artifacts、公开知识 | gene/drug candidates、rationale 和计划验证的假设 | 一轮只检验一个主要假设 |
| Tool call | 当前 proposal、tool catalog、artifact refs | schema-valid tool request | 只调用 task grant；allowlist/budget/timeout 强制执行 |
| Resolution | benchmark candidate、checkpoint manifest | canonical perturbation ID 或明确拒绝 | 不删除无法预测的 benchmark rows |
| STATE inference | basal cells、合法 perturbation、公开 checkpoint | predicted cells/effects 和 evidence package | weights 与 perturbation mapping 冻结；输出可供 Agent 分析 |
| Evidence synthesis | 多个 model/tool artifacts、失败信息 | 对假设的支持/反驳、不确定性和下一步建议 | 每个 claim 回链到 artifact |
| Ranking | 累积 tool/model evidence、当前 proposal strategy | 全候选 hit scores/ranking | STATE evidence 必须参与；不读取 validation/test labels |
| Validation | ranking、隔离 labels、官方 evaluator | 聚合 discovery metrics | 不返回逐候选答案 |
| Final test | 锁定的最终 proposal/ranking strategy | 一次最终结果 | test 不回流 evolution memory |

### 4.4 工具接口与最小工具面

所有工具通过仓库现有的 `ToolSpec → ToolCatalog → MCP → ToolBridge.dispatch` 合同暴露。Agent 只能调用 task
package 显式授权的工具；每次调用必须记录参数、输入输出 artifact refs、backend/model revision、耗时和
失败状态。工具结果不得只返回自然语言结论，必须提供可复查的结构化字段和 artifact。

| 工具类别 | 逻辑接口 | 在 proposal 优化中的作用 | 当前边界 |
| --- | --- | --- | --- |
| STATE model | `state_predict` | 预测 proposal 的 post-perturbation cellular response | 已实现注入式 adapter 和 external MCP 暴露；生产 checkpoint/data 尚未接入 |
| Response analysis | `response_analyze` | 将 STATE response 转成 effect evidence | 已实现；不读取 hidden labels |
| Ranking | `effect_to_hit_rank` | 将 effect evidence 转成完整候选 ranking | 已实现默认 conversion；Agent proposal ranking 也保留 STATE lineage |
| Validation | `benchmark_validate` | 返回 aggregate metrics 驱动 proposal/policy 改进 | 已实现；生产路径只能接 Podman validator |
| Artifact access | `artifact_get` | 读取工具产生的结构化 evidence | 已实现；只能读取当前 run 授权 artifacts |
| Retrieval / specialist model | task-declared future ToolSpec | 获取文献、sequence、structure 或其他辅助证据 | 统一接口已留 seam，但尚未实现或授权具体 backend |

以上五个下划线名称是当前实际 `ToolSpec` ID；`benchmark_test` 故意不存在。最终 test 只能由
coordinator 通过 test-once ledger 调用，结果不回流 Agent。其他专业模型只有在
task package 明确声明模型、用途、输入输出和 revision 时才能出现。例如 sequence model 可以为 gene
proposal 提供序列层证据，但不能把 CRISPRi gene label 改写成新 variant 任务；chemistry model 可以分析
已收录 compound，却不能把新 SMILES 当成当前 Tahoe checkpoint 可执行的扰动。

## 5. 外部科学任务

简单地说，两个任务都是：**给定场景和固定候选集，让 Agent 借助工具把最可能成功的候选排在前面。**

| 生物术语 | 对应 ML 术语 | 含义 |
| --- | --- | --- |
| Cell context / phenotype | Query / context | 当前要解决的具体场景 |
| Gene 或 compound-dose | Candidate | Agent 可以选择的候选项 |
| STATE response 和其他工具结果 | Features / evidence | 帮助 Agent 判断候选是否值得优先选择 |
| Proposal | Selected candidate / ranked batch | Agent 建议优先验证的候选 |
| Experimental hit | Hidden positive label | 外部实验认定的真实成功候选 |
| Recall@Budget / Recall@FDR | Ranking metrics | 衡量有限预算下找回多少真实 positives |

STATE 预测和其他工具输出只是帮助排序的 evidence，不是最终答案；最终分数来自隔离的实验 labels。

### 5.1 G1：PerturbHD gene hit discovery

G1 原样采用 [PerturbHD](https://github.com/snap-stanford/perturb-hd) 的任务定义。本次审计基于 upstream
revision `36620ca45f18fb088dd894cea5336744524dff0a`；实现时必须把 revision 与 artifact hashes 一并冻结：

- 数据：K562、RPE1、HepG2、Jurkat 四个 essential-gene CRISPRi Perturb-seq screens。
- 预处理：每细胞 normalize-to-10,000、`log1p`、5,000 HVGs；具体实现以冻结 upstream 为准。
- Hit：使指定 MSigDB Hallmark gene-set activity 强烈上调的 top 2% perturbations。
- Split：每个数据集三个公开随机 split；25% perturbations held out，约 500 个 test perturbations，
  每个 phenotype 约 10 hits。
- Prediction：每个 held-out gene 的 hit score；分数越高表示越可能是 hit。
- Experiment prioritization：固定实验预算下的 Recall@Budget；论文主报告 budget 为 5%。
- Experiment simulation：目标 empirical FDR 下的 maximum recall；论文主报告 FDR 为 20%。

PerturbHD 允许任何能产生合法 ranking 的方法。Apollo-Bio 要求 Agent 经统一接口调用多种科学工具，其中
STATE predicted gene-level effects 是每个 proposal 必须包含的核心证据；检索、response analysis 和可选
specialist model 用于解释、交叉验证和改进下一批 proposal。不得改变 Hallmark phenotype、top-2% hit
criterion、split 或 evaluator。

#### G1 的 ML task mapping

G1 是一个 **gene ranking** 任务：给定细胞场景和目标 phenotype，从固定 gene pool 中优先找出真正的 hits。

| G1 组件 | ML 对应 |
| --- | --- |
| 输入场景 | `dataset + cell context + Hallmark phenotype`，即 query/context |
| 候选 | Held-out genes，即 candidate pool |
| 模型与工具 | STATE、检索和表达分析，即 feature/evidence providers |
| Agent 输出 | 下一批 genes 或完整 gene ranking |
| 隐藏答案 | 实验定义的 top-2% hit genes，即 positive labels |
| 指标 | `Recall@Budget(5%)` 和 `Recall@FDR(20%)` |

```mermaid
flowchart LR
  subgraph G1["G1 — PerturbHD gene hit discovery"]
    direction LR
    U["Frozen compatible gene task<br/>dataset、候选基因、split"] --> A["Agent proposal<br/>候选 gene + biological rationale"]
    A --> N["Gene resolver<br/>symbol/ID 归一化"]
    N --> TI["Unified tool interface"]
    TI --> R0["gene/pathway/literature retrieval"]
    TI --> S["state_predict<br/>ST-HVG/SE-Replogle"]
    TI --> OM["optional specialist model<br/>sequence-level supporting evidence"]
    C["Matched basal/control cells"] --> S
    S --> DA["response_analyze<br/>DE、Hallmark effects、uncertainty"]
    R0 --> E["Typed evidence artifacts"]
    OM --> E
    DA --> E
    E -->|"分析后提出下一批 gene"| A
    E --> H["Frozen effect-to-hit conversion<br/>Hallmark activity score"]
    H --> R["Gene hit ranking"]
    R --> V["PerturbHD evaluator"]
    V --> O["Recall@Budget 5%<br/>Recall@FDR 20%"]
  end
```

Agent 根据工具 evidence 反复优化 gene proposal；已选任务的候选集、hit 定义、split 和 evaluator 保持冻结。
Replogle checkpoint 兼容性在 task package 构建阶段确认，不进入运行时 loop。

#### G1 的外部评估与 workflow alignment

PerturbHD 的公开
[hit-discovery evaluator](https://github.com/snap-stanford/perturb-hd/blob/main/packages/perturb-hd/src/perturb_hd/hit_discovery.py)
接收两张表：预测表为 `(pert, pheno, hit_score)`，标签表为 `(pert, pheno, hit)`，其中
`hit_score` 越大越可能是 hit。真实 AUCell pathway effect 在每个 phenotype 内排名最高的 2% perturbations
被标为 hits；四个数据集使用 upstream 生成的三个 perturbation splits。

- `Recall@Budget(b)`：按 `hit_score` 降序取前 `ceil(b × n)` 个候选，计算找回的真实 hits 比例；同分候选按
  所有 tie order 的期望处理。
- `Recall@FDR(q)`：检查 ranking 的所有 cutoffs，用隐藏 labels 计算 empirical FDR，并报告满足
  `FDR ≤ q` 的 cutoff 中最大 recall；同分通过固定 seed 的 Monte Carlo permutation 平均。

`Recall@FDR` 是使用测试 labels 事后选择最佳 cutoff 的 retrospective/best-case 指标，不代表方法能够在真实
部署时前瞻性控制 FDR。若要声称 prospective FDR control，必须输出预先校准的 q-values，并使用 upstream
单独提供的 prospective evaluator。

当前 Agent workflow 与 G1 在接口层面可以对齐：PerturbHD 不限制 ranking 如何产生，所以 Agent 可以调用
STATE 和其他工具；外部 evaluator 最终只读取完整 ranking。但有效对齐还必须满足：

1. Agent 只从 upstream train/public data 和工具 artifacts 学习；不得收到 test hit labels 或逐候选反馈。
2. 多轮 evolution 只能使用从 training data 划出的 validation，或 upstream 明确提供的 validation；test
   evaluator 在 strategy 锁定后只运行一次。
3. 最终提交 upstream 要求的完整 `(pert, pheno)` evaluation index。官方 evaluator 内部会 inner join，
   upstream analysis 也会对不同方法取公共交集；若不预先冻结 index，缺失难预测候选可能虚高分数。
4. 使用官方 evaluator、hit construction、tie handling、四 datasets、三 splits 和聚合方式，不自行重写。
5. 冻结 STATE checkpoint 的 training-data/split provenance；如果模型训练见过该 test split 的 response 或
   labels，该组合不能用于声称 held-out discovery performance，必须在 pipeline 搭建前换 checkpoint、
   task/dataset 或取消。

因此当前结论是：**设计接口与 G1 兼容，但只有完成 [`plan.md`](plan.md) 的 M0–M5，才能形成
benchmark-valid result。** 设计兼容本身不等于完成数据冻结、checkpoint leakage audit、真实工具运行或
hidden-test 评测。

### 5.2 D1：drug hit discovery

#### 一句话任务定义

给定一个外部 benchmark 定义的查询场景 `q`（例如 protein target、assay 或 cell context）和固定药物候选集
`C(q)`，系统必须为**每个候选**输出一个有限实数 `hit_score`。外部 evaluator 使用不可见的实验 hit labels
对完整 ranking 评分，衡量有限实验预算下能否更早找到更多 hits。

```text
Input:  query q + fixed candidates C(q) + public train/validation evidence
Output: {(candidate_id, hit_score)} for every candidate in C(q)
Hidden: binary experimental hit label for each (q, candidate_id)
Score:  upstream early-retrieval metric, evaluated on the frozen test split
```

这等价于 CV 中的 **query-conditioned retrieval/ranking**，不是让 LLM 生成药物，也不是预测一张图的类别：

| D1 概念 | CV / ML 类比 | 工程含义 |
| --- | --- | --- |
| target、assay 或 cell context | query | 当前要找哪一类 hit |
| 固定 compound library | gallery | 本次允许排序的全部候选 |
| compound / compound-dose | gallery item | 一条候选记录；必须有稳定 ID |
| 实验 hit | hidden positive | evaluator 持有的二元真值 |
| Agent 输出的 `hit_score` | retrieval score / logit | 分数越高，越应该先做实验 |
| EF、Recall@Budget、PR-AUC 等 | retrieval metric | 是否把 positives 排到了前面 |
| STATE、检索、化学模型 | feature extractors | 只提供 evidence，不提供真值 |

#### Benchmark 选择分两关

```mermaid
flowchart LR
  subgraph D1["D1 — external drug hit-ranking task"]
    Q["Public benchmark candidate"] --> A{"Gate A<br/>任务公开且可复现?"}
    A -->|"否"| R["Reject with reason"]
    A -->|"是"| P["Reproduce official baseline/evaluator"]
    P --> B{"Gate B<br/>STATE compatibility audit?"}
    B -->|"否"| S["Keep as comparison benchmark<br/>do not call it STATE-based D1"]
    B -->|"是"| F["Freeze official task unit<br/>build D1 TaskPackage"]
    F --> W["Agent calls STATE/tools<br/>and evolves full ranking"]
    W --> V["Official hidden-test evaluator"]
  end
```

Gate A 是 benchmark 自身是否成立，由 benchmark 调研者完成；Gate B 是它能否成为 **STATE-based D1**，由
Apollo-Bio 团队在拿到数据后完成。不得为了通过 Gate B 删除难映射候选、改变官方 split 或自行定义新 task。
若 upstream 本身提供多个正式 task/subset，可以选择其中一个完整 task unit，但必须保留其原始候选全集。

#### Gate A：Ruiqiu 的 benchmark 验收单

以下条件全部满足才进入复现。它们只涉及数据集与评测，不要求生物背景或 LLM 知识。

1. **外部定义**：有公开 paper、repository 和稳定 data release；task、hit、split、metric 由 upstream 定义。
2. **固定输入**：每个 query 有可枚举的完整候选集；候选有 SMILES 以及 ChEMBL、PubChem、InChIKey 等稳定 ID。
3. **固定答案**：有 upstream 发布的 binary hit labels，或 upstream 明确发布的 hit-construction code；不能由
   Apollo-Bio 自己给连续活性值加阈值。
4. **固定 split**：有官方 train/validation/test files，或精确的 split code、revision 和 seeds。
5. **Ranking 输出**：提交格式允许对每个 `(query, candidate)` 输出一个 score，并能检查缺失、重复和额外 rows。
6. **Early-retrieval 指标**：primary metric 直接奖励 top-ranked hits，例如 EF@1%、EF@5%、Recall@Budget、
   Average Precision/PR-AUC 或 NDCG；只有 MSE、R²、Pearson 的 regression task 不通过。
7. **可运行 evaluator**：metric、tie handling、query/seed 聚合都有代码或无歧义定义，能在本地从 prediction
   file 复现；只有私有 leaderboard API 不通过。
8. **可比较结果**：至少有一个公开 baseline、对应 checkpoint/config 和可核对的官方分数。
9. **可隔离 test**：test labels 能只交给 evaluator，Agent 不需要逐候选真值或在线反馈。
10. **可合法使用**：data/code license 允许下载、研究评测和结果发布；记录数据体积与主要依赖。

一票否决项：仅做连续活性回归；没有固定 split/evaluator；需要我们自己造 hit threshold；不同方法使用不同候选
交集；只评生成的新 SMILES；测试只能通过会泄露逐候选反馈的接口。

#### Gate B：Apollo-Bio 的 STATE 兼容性验收

Ruiqiu 不需要完成这一关，只需在交付物中保留原始 compound、dose 和 context/target 字段。Apollo-Bio 团队负责：

1. 将官方 evaluation index 的 compound/dose/context 映射到公开 ST-Tahoe perturbation mapping，并输出完整
   coverage 与歧义报告。
2. 选择 upstream 已正式定义、且完整候选全集能够按同一合同运行的 task unit；不从不同方法的交集造新任务。
3. 审计 STATE training data 与 benchmark split 的 response/label leakage。
4. 确认 STATE evidence 对该 query 有明确语义；无法成立时保留该 benchmark 作 external comparison，但不宣称
   它是 STATE-based D1。

#### Ruiqiu 的最小交付格式

每个候选 benchmark 只需交一页表和一个最小运行记录：

| 字段 | 必须填写的内容 |
| --- | --- |
| Identity | benchmark 名称；paper/repo/data URL；commit/DOI；license |
| Task | 用一句话填写 `给定 ___，对 ___ 排序，隐藏 hit 是 ___` |
| Data | query 字段；candidate 字段与数量；SMILES/稳定 ID；label 字段 |
| Split | 官方 split 文件，或生成代码、revision、seed |
| Submission | prediction columns；完整 index 的来源；score 方向 |
| Evaluation | primary/secondary metrics；top-k；tie 与聚合规则；evaluator 命令 |
| Baseline | 至少一个方法、配置/checkpoint、官方分数和本地复现分数 |
| Runtime | 下载大小、依赖、CPU/GPU、单次 evaluator 时间 |
| Verdict | 对 Gate A 的 10 项逐项写 `pass/fail + 一行证据`；列出未解决问题 |

验收最小证据是：在官方示例或 baseline prediction 上跑 evaluator，得到与官方一致的 metric；再故意提交一个
缺 row 或重复 row 的文件，确认我们的 preflight 能拒绝。Ruiqiu 不需要设计 Agent prompt、STATE adapter 或
self-evolution loop。

#### 当前检索起点

- [CARA](https://tiantz17.github.io/CARA/) 是优先审计对象：其 Virtual Screening task 是 assay-level compound
  ranking，公开 VS-All/VS-Kinase/VS-GPCR splits，并报告 EF@1%、EF@5%、SR@1%、SR@5%；需要按 Gate A
  复现后再做 STATE compatibility audit。
- [Lo-Hi](https://github.com/SteshinSS/lohi_neurips2023) 是可复现的低相似度 hit-identification 对照，使用
  binary labels、固定 splits 和 PR-AUC；但我们对公开 ST-Tahoe catalog 的初步 ID/SMILES overlap audit 很低，
  因而不作为 STATE-based D1 的首选。
- [Rhaister](https://huggingface.co/tahoebio/Rhaister) 当前公开主任务是 growth-rate regression，指标为
  MSE、MAE、R²、Pearson；它可作 response-prediction 参考，但按 Gate A 第 6 项不属于 D1 hit discovery。

## 6. STATE 的必要角色

STATE 是 G1 以及未来任何被激活 D1 都必须调用的核心领域模型，但它不是 pipeline orchestrator，也不是
Agent 唯一可用的模型。Agent 通过统一工具接口调用 STATE、检索/分析工具和 task-declared specialist
models，并负责综合各类 artifact、处理证据冲突、选择下一步工具和优化 proposal。

### 6.1 当前公开 checkpoint 的扰动边界

截至 2026-08-15，当前实现只依赖 Arc Institute 已公开的
[STATE model collection](https://huggingface.co/collections/arcinstitute/state) 中的 ST checkpoints。该
collection 提供 HVG 和 SE 两种 basal-cell representation；它们不代表新的扰动类型。公开支持的扰动
只有以下三类：

| 公开模型族 | 已支持扰动 | Agent 允许提出的结构化候选 | 当前 Apollo-Bio 用途 |
| --- | --- | --- | --- |
| `ST-HVG-Replogle` / `ST-SE-Replogle` | Replogle-Nadig 中的单基因 genetic perturbation | 规范化 gene symbol/ID | G1 gene discovery |
| `ST-HVG-Tahoe` / `ST-SE-Tahoe` | Tahoe-100M 中的 compound-dose condition | 规范化 compound ID/name + 已收录 dose | D1 的候选能力；当前正在筛选外部 benchmark |
| `ST-HVG-Parse` / `ST-SE-Parse` | Parse 中的 cytokine stimulation | 规范化 cytokine label | 已发布能力，但不属于当前 gene/drug benchmark |

这里的“支持”严格表示：候选能够解析为所选公开 checkpoint 自带的 perturbation mapping，并且 basal
representation、gene space 和 cell context 通过兼容性检查。公开 ST checkpoint 接收的是结构化
`pert_col` 标签/编码，不是自然语言，也不是通用 SMILES 编码器。Agent 可以用自然语言形成假设，但执行前
必须输出结构化 proposal，并由 deterministic resolver 解析：

```json
{"perturbation_type": "gene", "target": "STAT1", "context": "K562"}
{"perturbation_type": "compound_dose", "compound": "<canonical Tahoe label>", "dose": "<catalogued dose>", "context": "<supported cell line>"}
```

resolver 必须对照 checkpoint manifest 做 exact membership check。alias 归一化、单位换算和拒绝原因必须
可审计；无法唯一解析、超出词表或 context 不兼容的 proposal 不进入 STATE，也不从 benchmark candidate
universe 中静默删除。Apollo-Bio 当前任务不宣称公开 checkpoint 能对任意新 gene、任意 dose 或任意
SMILES 做零样本预测。

### 6.2 STATE 在 pipeline 中的位置

STATE 是冻结的 response predictor，不是 benchmark、实验真值或最终 hit judge。G1 图描述 gene ranking，
D1 图描述 benchmark selection、STATE audit 与 drug ranking 的连接关系。其预测结果必须经过 evidence adapter
整理成 Agent 可分析的差异表达、通路效应、方向、幅度、不确定性和 context diagnostics；不得只返回一个
不透明的总分。

- G1 在 pipeline 搭建前先筛选 STATE checkpoint 与 PerturbHD task/dataset 组合，审计 context、gene space、
  evaluation index 和 training split。组合选定后冻结正式提交 index，不得利用缺失 row 缩小评估集合。
- D1 按 Gate A 选择完整公开的 drug hit-ranking benchmark，再按 Gate B 检查其 ST-Tahoe perturbation vocabulary、drug-dose、
  gene space、context 和 training split 均通过兼容性审计后，才建立 task package。
- 每轮必须记录 reasoning-model revision、完整 tool calls、各 backend/model revision、参数、data revision、
  seed、输出 artifacts 和 proposal lineage。
- 不支持的候选必须 fail closed；不得删掉 test candidates 或用真实 outcome 替代 STATE prediction。

Agent 可以进化工具选择计划、evidence synthesis、proposal policy、retrieval、calibration、hit-score/ranking
和 acquisition policy；不能修改工具实现、公开 checkpoint weights、perturbation mapping、evaluator、
hidden labels、split、budget 或 test-access policy。

## 7. Further work：公开 checkpoint 尚未支持的扰动

以下方向不属于当前任务或当前 benchmark，也不得写成现有 STATE 能力：

- 新 SMILES 或分子结构优化；
- gene pair/多基因、drug combination 或 gene-drug combination；
- 任意连续剂量、处理时间或给药轨迹；
- sgRNA 序列、SNP、promoter edit、蛋白变体等 sequence-level perturbation；
- 基因过表达以及 hypoxia、培养基、温度等未包含在上述公开 checkpoint 的条件。
- STATE fine-tuning、自定义 perturbation embedding 或任何新训练的 checkpoint。

这些方向需要新的公开实验数据、perturbation encoder、训练或微调以及独立 benchmark。未来只有在发布的
checkpoint、输入 mapping、外部任务、split、measurement 和 evaluator 均可冻结复现后，才可以转入主任务。

## 8. Measurement

### 8.1 科学发现指标

| Measurement | 定义 | 方向 |
| --- | --- | --- |
| Recall@Budget | 测试 ranking 的前 `ceil(b·n)` 个候选后发现的真实 hits 比例 | 越高越好 |
| Recall@FDR | 在 empirical FDR 不高于目标值的所有 cutoffs 中可达到的最大 hit recall | 越高越好 |

G1 primary endpoint 固定为 PerturbHD 的 Recall@Budget at 5%；Recall@FDR at 20% 为 co-primary。必须同时
报告完整 budget curve、三 seeds、四 datasets 和 95% confidence intervals。D1 的 discovery
primary/co-primary 必须从最终选中的公开 drug upstream 继承，不得默认照搬 G1 数值。Rhaister 的 R² 只能
说明连续 growth-rate regression 的拟合质量，不能作为 D1 discovery measurement。

### 8.2 模型与工具诊断指标

STATE response fidelity 指标只用于诊断为什么 hit discovery 成功或失败，包括 upstream 提供的 MAE、MSE、
Pearson correlation 及其 top-gene/Systema variants。它们不能替代 Recall@Budget/Recall@FDR，也不能与
discovery metrics 自行合成 overall score。

其他专业模型和分析工具只报告各自冻结的 diagnostics、coverage、failure rate 和调用成本。辅助模型分数
不得当作实验标签；tool/model ablation 可以解释哪些证据改善了 proposal，但不能另造综合 benchmark 分数。

### 8.3 进化审计

每轮记录 hypothesis、proposal、tool selection、tool calls、所有 model/tool artifacts、Agent evidence
synthesis、下一版 proposal、strategy diff、validation metrics、runtime/cost、accept/reject、失败原因和
parent revision。必须能从下一版 proposal 回溯到具体证据，而不是只保存自然语言摘要。`best-so-far`
validation curve、accepted/rejected counts、schema-valid tool-call rate 与计算成本用于审计系统是否持续
改进，但不作为新的生物学 benchmark score。

### 8.4 Benchmark 高分能说明什么

只有在官方 evaluation index、labels、split、evaluator 和 tie handling 全部冻结，checkpoint 无 test-response/
label 泄漏，Agent 只用 train-derived validation 进化，并在 strategy 锁定后只评一次 test 时，G1 分数才具有
以下含义：

| 结果 | 可以支持的结论 | 不能推出的结论 |
| --- | --- | --- |
| Recall@Budget 更高 | 在相同实验预算下，从四个已测 CRISPRi screens 的指定 Hallmark phenotypes 中找回更多实验定义的 top-2% hits | 发现了尚未被这些实验测量的新基因；证明临床靶点有效或安全 |
| Recall@FDR 更高 | 在使用 hidden labels 事后选择 cutoff 的 benchmark simulation 中，达到更好的 recall/FDR trade-off | 部署时能够前瞻性控制实验 FDR |
| 多 datasets/seeds 稳定更高 | 在已测试 context 和 split 范围内结果更稳健 | 泛化到任意 gene、cell type、disease 或 assay |
| final 优于 initial/no-evolution | 进化后的完整 workflow 比其初始策略更好 | STATE 或 Agent tool use 单独造成提升 |
| 优于 STATE-only、retrieval-only、no-evolution、random/mean 等预注册 ablations | 对应被移除组件对该 benchmark 排序有增量价值 | 某组件揭示了新的生物因果机制 |

因此，benchmark 高分是**回顾性候选优先级排序能力**的证据，不是新的湿实验发现。若要声称 Agent workflow
本身有效，必须同时报告 initial/final、上游 baselines、组件 ablations、置信区间、完整 trajectory 和成本；
若要声称发现新 gene/drug，则需要 benchmark 外的前瞻性实验验证。D1 只有通过 Gate A/Gate B 并完成一次冻结
test 运行后才有可报告的 hit-discovery performance；即使 Rhaister R² 很高，也只能说明 growth-rate
regression 表现好。

## 9. 数据隔离与防作弊

- `train`：允许建立 retrieval index，并拟合 checkpoint 外部的 calibration/ranker；不训练或微调 STATE。
- `validation`：允许每轮 evaluator 返回聚合 metrics，用于 accept/reject；不得返回逐候选 labels。
- `test`：Agent、scientific tools、strategy memory、日志和 UI 永不可读；整个 evolution run 结束后只评测一次。
- validation/test evaluator 运行在新的 rootless Podman container：image 必须 digest-pinned，`network=none`、
  read-only rootfs、无 host mount、capabilities 全部移除，并限制 CPU、memory、PID、timeout 和 stdout 大小。
- evaluator、split files 和 hit labels 只位于 protected image/evaluator-owned storage；原始 stdout/stderr、逐候选
  labels、host path、copy-out 和 artifacts 不得返回 Agent，外层只接受固定 aggregate JSON schema。
- Agent 和所有 scientific tools 只能读取 grant 中列出的 train/public artifacts；验证工具负责隔离 labels。
- final test 使用 coordinator-only ledger 在调用前原子 claim；initial、final 和预注册 controls 组成一次
  `FinalEvaluationBundle`，即使 evaluator crash 也消耗本 run 的 test 机会，结果不进入下一轮 context。
- 最终必须在未用于 evolution 的 datasets/splits 上验证，避免只进化出 validation exploit。

设计是否落地、当前代码到达哪个 milestone、还缺哪些运行证据，统一以 [`plan.md`](plan.md) 为准；本文件不再
维护第二份实施状态或完成清单。
