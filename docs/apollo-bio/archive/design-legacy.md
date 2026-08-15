# Apollo-Bio 历史设计快照

> [!warning] 已归档
> 本文件保存 2026-08-15 前的设计、旧 scope 与 prototype 记录，不是当前任务合同。
> 当前设计见 [`../design.md`](../design.md)。

> [!important] 本节是当前唯一的目标口径
> 若本文后面的历史设计、`plan.md` 的实验记录或 `README.md` 与本节冲突，以本节为准。
> [issue #202](https://github.com/tmlr-group/AlphaApollo/issues/202) 与 PR #203
> 约束的是已经降级的 selection-loop prototype，不再是当前 benchmark 的 governing scope。
> 正式实现前必须更新该 issue，或新建描述 Perturbation Extrapolation 接入的 governing issue。

## 0. 当前目标：细胞背景特异的基因与药物扰动发现

Apollo-Bio 当前只做一个公开任务：**context-specific perturbation discovery**。给定 reference
contexts 的历史扰动实验，以及 query context 上少量已经测量的 panel perturbations，使用 STATE
预测 query context 对其余 non-panel perturbations 的单细胞响应，并在完整候选库上排序。

直观类比是“基因和药物版的推荐系统”：细胞背景是用户，gene knockdown 或 drug-dose 是商品，
少量 panel 实验是历史行为，STATE 是 counterfactual predictor，隐藏的湿实验结果是验收数据。

任务、split、数据与 measurement 采用 Tahoe Bio 公开的
[Perturbation Extrapolation](https://huggingface.co/tahoebio/Rhaister) 复现实验。该协议已经在同一任务上
报告 STATE、Rhaister、additive、perturbation mean、context mean、global mean 与 half-sample reference，
并同时覆盖 Replogle–Nadig genetic screen 与 Tahoe-100M drug screen。Apollo-Bio 不重新定义候选、
split、效应量、metric 或聚合方式。

### 0.1 两条固定 benchmark track

| ID | 发现任务 | 公开数据与 split | STATE 输出 | 隐藏验证 |
| --- | --- | --- | --- | --- |
| G1 | Context-specific gene perturbation discovery | Replogle–Nadig；4 个细胞背景、约 2,023 个 CRISPRi knockdowns、4 个公开 split | 每个 non-panel gene 的预测单细胞表达分布、expression delta、LFC 与 DEG | 同一 query context 中隐藏的 Perturb-seq cells |
| D1 | Context-specific phenotypic drug discovery | Tahoe-100M；50 个癌细胞系、384 drugs × 3 doses、5 个公开 context-holdout split | 每个 non-panel drug-dose 的预测单细胞表达分布、expression delta、LFC 与 DEG | 同一 query cell line 中隐藏的 drug-treated cells |

这里的 discovery 是早期 functional target discovery / phenotypic screening：识别在目标细胞背景中
产生强且可区分转录响应的基因干预或已有小分子处理。它不是 GRN inference、任意新分子生成、临床疗效
预测或 lead optimization。

### 0.2 统一任务合同

每个公开 split 都保持同一个问题，只替换 perturbation 类型：

```text
reference contexts 的历史 screen
+ query context 的 control cells
+ query context 的少量 panel perturbations
+ benchmark 给出的完整 perturbation library
                         ↓
                Apollo agent + STATE
                         ↓
全部 non-panel perturbations 的 predicted cells / summary statistics / ranking
                         ↓
             隔离 evaluator 读取隐藏实测 cells
```

| 项目 | 必须采用的上游合同 |
| --- | --- |
| Method-visible input | Reference-context experiments、query control cells、query panel responses、公开 perturbation identifiers 与 covariates |
| Hidden solution | Query context 中 non-panel perturbations 的实测单细胞响应；agent、STATE 和 UI 均不可读取 |
| Prediction | 对**全部** non-panel conditions 产生 predicted cells，并导出上游评测所需的 expression delta、LFC 与 differential-expression statistics |
| Candidate ranking | 由预测 effect size 得到完整排序；不能只提交少数成功案例 |
| Baselines | STATE 之外必须复现上游的 Rhaister、additive/mean controls 与 half-sample reference 中适用的项目 |

G1 的 perturbation 是 gene knockdown；D1 的 perturbation 是 `(drug, dose)`。除 perturbation encoder、
checkpoint 和数据字段外，两条 track 使用同一 orchestration 与 evaluator contract。

### 0.3 Measurement

直接报告 Perturbation Extrapolation/STATE 使用的六类 measurement，不生成 Apollo overall score：

| Measurement | 定义与用途 | 方向 |
| --- | --- | --- |
| Spearman Effect Size | 在全部隐藏 perturbations 上，预测与实测 effect-size 排名的 Spearman correlation；直接检验候选排序 | 越高越好 |
| Perturbation Discrimination | 预测响应是否能与正确的真实 perturbation 匹配，而不是其他候选 | 越高越好 |
| Pearson Δ | 预测与实测的 control-centered mean expression delta 的 Pearson correlation | 越高越好 |
| PR-AUC | 根据预测统计量识别真实 differentially expressed genes | 越高越好 |
| Spearman LFC | 显著响应基因上 predicted/observed log-fold-change 排名与方向的一致性 | 越高越好 |
| DE Overlap | predicted 与 observed DEG sets 的重叠 | 越高越好 |

报告粒度必须包括 per-perturbation、per-query-context、per-split，以及跨 split 的 mean ± standard
deviation。`Spearman Effect Size` 是 discovery ranking 的 primary endpoint，`Perturbation
Discrimination` 是候选身份的 co-primary endpoint；其余指标验证预测是否恢复了真实生物响应。
这只是预先声明报告层级，不改变任何上游 metric 实现或数值。

### 0.4 STATE 的必要角色与兼容性边界

STATE 是本任务的核心 counterfactual predictor，而不是可替换的装饰性组件：

```text
control/basal cells + gene 或 drug-dose perturbation
                    ↓
                  STATE
                    ↓
          predicted post-perturbation cells
```

- G1 使用与冻结 Replogle–Nadig split 兼容的 genetic STATE checkpoint/config。
- D1 使用与冻结 Tahoe-100M split 兼容的 ST-Tahoe checkpoint/config。
- 输入必须通过 gene space、HVG order、cell context、control label、perturbation vocabulary、dose encoding
  与 preprocessing compatibility checks。
- checkpoint 不支持的 perturbation 必须报 `unsupported`；不得静默返回 control、删掉 test rows 或缩小
  benchmark universe。若发布 checkpoint 不能覆盖官方 split，应按上游 STATE 训练合同训练兼容模型，
  或明确报告该 track 尚未接通。

Apollo agent 负责读取任务合同、检查可见数据、编排 STATE、形成完整 prediction/ranking、解释候选并
生成 provenance report。解释文本不参与科学评分；所有结论由隐藏实验和固定 evaluator 验证。

### 0.5 “开放式”与可验证性的边界

开放式指 agent 面对上游完整的大型 intervention library 自主检索、预测和排序，而不是回答一个由
Apollo-Bio 写出的三选一问题。为了离线可验证，评分 universe 必须是上游已经测量、但对 agent 隐藏的
gene/drug-dose 集合。

“任意基因、任意新生成分子且立即可验证”无法由有限公开数据实现；超出 benchmark library 的提议只能
标成 out-of-benchmark hypothesis，不能计入正式分数。疾病 signature reversal、hit threshold、top-k
定义或治疗有效性标签也不能由 Apollo-Bio 临时添加，否则就变成自设任务。

### 0.6 完成标准与当前状态

每条 track 只有在以下条件全部成立时才算完成：

- 固定 Perturbation Extrapolation code/split revision、STATE/cell-eval revisions、data hashes 与 licenses；
- evaluator solution 与 agent/method workspace 物理或权限隔离；
- 对官方 split 的全部 non-panel conditions 产生结构合法的 prediction；
- 在同一 frozen artifacts 上复现公开 controls，且 STATE 结果可由 evaluator 重算；
- 完整报告六类 measurements、runtime、failures、unsupported conditions 与 artifact provenance；
- 同一 prediction artifact 离线复评得到相同结果，不另造 overall score。

当前仓库尚未完成 G1 或 D1 的正式外部 split 复现。现有 gene/molecular/cytokine selection loop、
`effect_real`、rank sum 与单次 p-value 全部是 historical prototype，只能证明调用链和错误恢复，不能
作为当前 benchmark 结果。下一步见 `plan.md` §0。

> [!important] 以下内容是 v2 workflow demo 的历史设计
> 当前目标与验收看上面的 §0；可执行剩余任务看 [`plan.md`](plan.md) §0。以下内容描述 v2
> 目标形态，不是当前实现。下面几条与实现有出入，理由都在 `README.md` 和 `plan.md`：Qwen/Gemma 自托管与
> `models.yaml` 已作废（§5 全部改为 sonnet subagent），§7 的 Gradio 与 `traj.jsonl` 有
> 偏离（`plan.md` §5.4），8 月 19 日的现场时间表已过期。
>
> §5 的文件树是 **v2 的目标树**。未实现的部分**不在仓库里留空壳**——一个只有
> `NotImplementedError` 的文件看起来像进度，实际上是要维护的负债；这份文档就是它们的位置。

> [!abstract] 8 月 19 日交付口径
> Apollo-Bio 接收一个基因扰动任务，自动编排 Scanpy、预训练 STATE Virtual Cell、Evo 2 和 `cell-eval`：准备输入、取得参考 DNA 序列、调用模型推理、比较预测与真实 readout，并生成可追溯报告。全流程在界面中可观察、可追溯、可复现。

> [!important] 核心裁决：不训练，但要调用生物预测模型
> 本 demo **不训练、微调或优化模型**，但必须调用已训练好的专业模型。`Apollo agent`（Claude sonnet subagent）负责 planning/tool-calling 与只读 review，`STATE` 负责单细胞扰动预测，`Evo 2` 负责 DNA sequence embedding / variant likelihood，`cell-eval` 负责固定评测。闭环为 `plan → prepare inputs → model inference → evaluate → review → repair call → report`。

> [!warning] 范围边界
> 8 月 19 日前只交付一个稳定、可运行的 workflow orchestration 垂直切片。结果用于证明 Apollo-Bio 的领域理解、工具选择、参数传递、证据链和错误恢复能力，不包装成新的生物学发现或正式 benchmark 结论。

> [!note] 与原 runbook 的关系
> 原 runbook 的长期目标包含 `修改 VC → 训练 → 评测 → 记忆 → 再修改`，并把 Evo 2 放在后续阶段。本次 Apollo-Bio demo 按最新要求覆盖这一路线：保留统一 `tool_list / tool_describe / tool_run / artifact_get`、artifact、独立 evaluator 和科学边界，但把周三交付压成 **预训练 STATE + 预训练 Evo 2 的只推理工作流**。训练、搜索和模型改进循环不进入本次 P0。

## 1. 命名合同

从本文件开始统一以下命名，代码、UI、文档和演示口播不得混用：

| 对象 | 统一名称 | 示例 |
| --- | --- | --- |
| 产品 / Demo | `Apollo-Bio` | `Apollo-Bio Demo` |
| 所属仓库 | `AlphaApollo-v3-dev` | 不新建独立仓库或顶层项目 |
| Python module | `alphaapollo.workflows.bio` | `from alphaapollo.workflows.bio.task import ModelCall` |
| Workflow CLI | `run_bio_demo.py` | `python scripts/run_bio_demo.py` |
| UI CLI | `run_bio_ui.py` | `python scripts/run_bio_ui.py --mode live` |
| UI | `Apollo-Bio Workbench` | 页面标题 |
| 工具 ID | `<tool>.<action>` | `state.predict`、`evo2.embed` |
| 运行 ID | `abio_<date>_<short-id>` | `abio_20260819_a13f` |
| 人员 | 小写英文名 | `ruiqiu`、`yiming`、`xieyi` |

禁止继续使用以下名称表示本次交付：

- `Apollo-bio`、`Apollo bio`、`ApolloBio`。
- `VC training demo`、`seed VC`、`model improvement loop`。
- `Domain Model` 表示预测模型；应使用“领域对象模型”或具体对象名。

模型统一写具体名称：

- `STATE Virtual Cell`：Arc Institute 的单细胞扰动预测模型。
- `Evo 2`：Arc Institute 的 DNA language model。
- `Apollo agent`：Claude sonnet subagent，以 `planner` 与 `read_only_reviewer` 两个角色出现，分别负责规划/tool-calling/一次修复，以及只读检查 workflow 与最终 claims。不自托管通用大模型，见 §5.5。
- 不用笼统的 `bio model` 指代以上模型。

### 1.1 新增文件命名规则

- 优先使用直接动作：`inspect_data.py`、`run_state.py`、`check_results.py`。
- 一个文件只表达一个主要责任，能合并的薄层不拆成 `build / executor / projection`。
- 配置文件直接写用途：`qc.yaml`、`checks.yaml`，不用 `*_policy.yaml`。
- 测试文件直接对应被测对象：`test_task.py`、`test_tools.py`、`test_demo.py`。
- v3 已存在的标准名称保持不动，例如 `ArtifactStore`、`TrajectoryEvent`、`RunDirLayout`。

## 2. v2 Workflow Demo 要证明什么

周三前要证明 Apollo-Bio 是一个可靠的 bio workflow orchestrator：

- 能把任务映射为明确的 `Dataset → Perturbation → ReferenceSequence → ModelCall → Prediction → Evaluation`。
- 能发现工具、读取 schema、选择正确工具并填写合法参数。
- 能在真实的 Replogle K562 数据上调用预训练 STATE 产生扰动后表达预测，而不是 UI mock。
- 能为 gene / variant 取得有版本的参考 DNA 序列并调用 Evo 2。
- 能把上一步 artifact 正确传给下一步工具，保持 lineage 和 provenance。
- 能用 `cell-eval` 比较 predicted AnnData 与真实 AnnData，并防止 Apollo 修改 evaluator。
- 能区分模型能力边界：Evo 2 score 不是细胞表达预测，STATE prediction 也不是实验真值。
- 工具或参数失败时能解释原因，修改 workflow 后重试，而不是修改底层数据来“做出好结果”。
- 最终报告中的每个模型结论都能回链到 model revision、input artifact、output artifact、metric 和 tool call。
- 相同数据、配置和版本可以确定性复跑。

### 2.1 现场固定任务

> [!example] Demo Prompt
> 由 Apollo agent 规划以下任务：在 Replogle K562 的固定候选 gene 中选择一个 perturbation，取得该 gene 的 GRCh38 参考序列并调用 Evo 2 生成 sequence evidence；把 control cells 和 perturbation 交给预训练 STATE Virtual Cell，预测处理后的表达状态；再调用 `cell-eval` 与 held-out real cells 比较。随后切换到 reviewer 角色，只读检查调用顺序、证据和边界；若 review 或硬 verifier 拒绝，只修复一次调用。最终输出各模型的角色、版本、输入输出 artifacts 和指标。

### 2.2 成功标准

本 demo 同时使用模型结果指标与 workflow 指标；不做训练前后的性能比较：

| 维度 | 指标 | Gate |
| --- | --- | --- |
| 任务完成 | 必需节点完成率 | `100%` |
| 工具编排 | schema-valid tool calls | `100%` |
| Planner | Apollo agent 完成 plan、六工具主链与一次 repair | 七个 tool schemas 的 structured-call smoke test 通过 |
| Reviewer | Apollo agent 以只读角色输出 review | review schema 通过且不调用工具 |
| 输入兼容 | gene ID、GRCh38 sequence、STATE HVG/perturbation map | 全部通过 |
| STATE 输出 | predicted AnnData + `Pearson Δ / DEG P@50 / Δ RMSE` | 完整产生并展示 |
| Evo 2 输出 | 主链 embedding；smoke path 为 reference/alternate likelihood difference | embedding 必须完整产生并展示 |
| 科学边界 | Evo 2 与 STATE 结果不互相冒充、都不冒充 ground truth | verifier 通过 |
| 证据完整性 | claim 可回链到 artifact 的比例 | `100%` |
| 错误恢复 | 注入一次非法参数后能否修复 | 成功且只重试一次 |
| 可复现性 | 同配置连续复跑 | 核心结果一致 |
| 运行预算 | 总 tool calls、失败次数、wall time | UI 中完整展示 |

## 3. Domain Model：领域对象与状态合同

领域对象负责阻止模型被错接。P0 只实现以下直接对象：

```mermaid
classDiagram
    class DatasetRef {
      uri
      checksum
      modality
      organism
      feature_id_type
    }
    class Perturbation {
      gene_id
      gene_symbol
      perturbation_type
      state_model_id
    }
    class ReferenceSequence {
      ensembl_id
      assembly
      sequence_uri
      checksum
    }
    class ModelCall {
      model_id
      model_revision
      input_refs
      parameters
    }
    class Prediction {
      model_call
      output_ref
      output_type
    }
    class Evaluation {
      prediction_ref
      real_data_ref
      metrics_ref
    }
    class Evidence {
      artifact_ref
      model_revision
      meaning
    }
    class Claim {
      statement
      evidence_refs
      verification_status
    }

    DatasetRef --> Perturbation
    Perturbation --> ReferenceSequence
    ReferenceSequence --> ModelCall
    DatasetRef --> ModelCall
    ModelCall --> Prediction
    Prediction --> Evaluation
    Prediction --> Evidence
    Evaluation --> Evidence
    Evidence --> Claim
```

### 3.1 必须执行的领域约束

- `DatasetRef.checksum` 与 manifest 一致，否则停止。
- STATE 输入必须包含 checkpoint 所需的 2,000 HVGs、control cells、`pert_col` 和 checkpoint 中存在的 perturbation mapping。
- `state.predict` 的输出必须是 predicted AnnData 或 `.npy`；不得把 latent embedding 当作表达预测。
- `ReferenceSequence` 必须记录 Ensembl stable ID、GRCh38 assembly、序列窗口和 checksum。
- Evo 2 只接受 DNA sequence；不能接收 gene ID、AnnData、SMILES 或表达矩阵。
- `evo2.variant_score` 必须同时提供 reference 和 alternate sequence，且长度、方向和变异位置一致。
- Evo 2 的 likelihood / embedding 是序列证据，不是 perturbation ground truth，也不能直接作为 `cell-eval` 输入。
- `cell_eval.evaluate` 只能比较 predicted AnnData 与 real AnnData，且两者 gene list、perturbation labels 和 control 定义一致。
- 所有模型调用保存 model repo、revision、checkpoint hash、输入和输出 `ArtifactRef`。
- verifier 只读；它只能拒绝或返回修复建议，不能修改模型输出或真实 readout。

## 4. 最小系统设计

```mermaid
flowchart LR
    UI["Apollo-Bio Workbench"] --> WF["Apollo Workflow<br/>Plan → Call Models → Evaluate → Repair → Report"]
    WF --> TASK["Task Objects<br/>Dataset / Perturbation / Sequence / Prediction"]
    WF --> INFO["Tool Info<br/>list / describe"]
    WF --> RUN["Bio Tool Runner<br/>whitelist dispatch"]
    INFO --> RUN
    RUN --> SCAN["Scanpy<br/>inspect / preprocess"]
    RUN --> SEQ["Ensembl / Local FASTA<br/>get reference sequence"]
    RUN --> EVO["Evo 2<br/>embed / variant score"]
    RUN --> STATE["STATE Virtual Cell<br/>predict expression"]
    RUN --> EVAL["cell-eval<br/>prediction vs real"]
    SCAN --> ART["ArtifactStore + TrajectoryStore"]
    SEQ --> ART
    EVO --> ART
    STATE --> ART
    EVAL --> ART
    ART --> WF
    ART --> UI
    WF --> REP["Model-grounded Report"]
    REP --> UI
```

### 4.1 P0 工具表

| Tool ID | 专业实现 | 输入 | 输出 | P0 |
| --- | --- | --- | --- | --- |
| `scanpy.inspect` | Scanpy / AnnData | `.h5ad` artifact | shape、obs/var、control/perturbation summary | 必须 |
| `scanpy.preprocess` | Scanpy | raw AnnData + fixed recipe | STATE-compatible AnnData + QC | 必须 |
| `sequence.get` | Ensembl GRCh38 / locked FASTA | Ensembl gene ID + window rule | versioned DNA FASTA artifact | 必须 |
| `evo2.embed` | Evo 2 pretrained checkpoint | DNA sequence artifact + layer | embedding artifact + shape | 必须 |
| `evo2.variant_score` | Evo 2 pretrained checkpoint | reference + alternate sequence | log-likelihood difference | smoke path |
| `state.predict` | pretrained `ST-HVG-Replogle` | control AnnData + perturbation + checkpoint | predicted AnnData | 必须 |
| `cell_eval.evaluate` | Arc `cell-eval` | predicted + real AnnData | metrics and DEG artifacts | 必须 |

`evo2.variant_score` 的 smoke path 使用固定的 reference/alternate fixture；Replogle 的 CRISPRi knockdown 本身不是一个具体 DNA variant，不得凭空构造 alternate allele。现场主链使用 `evo2.embed`，variant score 作为第二个可切换示例。

Evo 2 embedding 作为当前 `Perturbation` 的 sequence evidence 进入 Apollo 的选择理由和最终报告，但不直接拼进 STATE 输入张量：现成 `ST-HVG-Replogle` checkpoint 没有接受该额外特征的训练合同。这样既真实调用两个模型，也不伪造一个未经训练的联合模型。

runbook 的四个操作保留语义，但映射到 v3 原生 seam，不新增平行 transport：

| Runbook 操作 | AlphaApollo v3 落点 |
| --- | --- |
| `tool_list` | `alphaapollo.workflows.bio.tools.tool_info.list_tools()` |
| `tool_describe` | `alphaapollo.workflows.bio.tools.tool_info.describe_tool()` |
| `tool_run` | `alphaapollo.workflows.bio.tools.run_tool.run_tool()`，并写入 `TrajectoryStore` |
| `artifact_get` | `ArtifactStore.get(ArtifactRef)` |

Apollo-Bio 不获得任意 shell、任意 Python 或动态 `pip install` 权限。STATE、Evo 2、Scanpy 和 cell-eval 都通过锁定版本的白名单 wrapper 调用。

### 4.2 三个参考项目分别借什么

- [RhineDataLab](https://github.com/solarise94/RhineDataLab)：借左侧 Manager、右侧 workflow cards，以及 `Run → Asset → Claim → Review` 的可见闭环；不搬其多服务架构。
- [Biomni](https://github.com/snap-stanford/biomni)：借 domain tool implementation 与 declarative description 分离、按任务发现专业工具的方式；不下载完整 data lake，也不采用任意代码执行模式。
- AlphaApollo：保留受控工具、隔离执行、结构化 trajectory、artifact store 和 verifier-revise workflow。

### 4.3 AlphaApollo 接入原则

- 当前文件树以 AlphaApollo v3 远端 `main@8c14db7c` 为基线，8 月 14 日集成时再记录最终基准 SHA。
- **不新建 `apollo-bio/`、`src/apollo_bio/` 或第二套 runtime**；Apollo-Bio 进入现有 composition root：`alphaapollo/workflows/bio/`。
- P0 不修改 `alphaapollo/schema/`、`alphaapollo/common/`、`alphaapollo/reasoning/` 的既有合同。
- 复用 `DefaultEnvironment`、`ToolBridge`、`ArtifactStore`、`TrajectoryStore`、`AlphaApolloAgentRuntime`、`runtime_events` 和 workflow renderer。
- bio-specific domain objects、tool specs、adapters、verifier 和 UI 由 `alphaapollo/workflows/bio/` 组合；通过现有 dependency injection 接入，不把 bio policy 塞进 `Common`。
- 8 月 17 日后不再追随上游结构变更，只接 blocker fix。

## 5. 基于 AlphaApollo v3 最新 main 的增量文件树

> [!info] 基线证据
> 2026-08-13 核对远端 `tmlr-group/AlphaApollo`：默认分支为 `main`，当前 HEAD 为 [`8c14db7c`](https://github.com/tmlr-group/AlphaApollo/tree/8c14db7c708c12e57c9e2e14512e1385605d875a)。下面只展开与 Apollo-Bio 有关的现有路径和增量，不复制整个仓库树。

标记：`[R]` 直接复用且 P0 不改，`[M]` 修改现有文件，`[A]` 新增并提交，`[D]` 下载到本地但不提交，`[G]` 运行时生成且不提交。

```text
AlphaApollo-v3-dev/
├── .gitignore                                          [M] 忽略 raw/、models/、mini .h5ad、runs/bio/
├── pyproject.toml                                      [M] 增加 bio-demo 可选依赖
├── alphaapollo/
│   ├── schema/                                        [R] 复用 ArtifactRef / ToolCallRecord /
│   │                                                      TrajectoryEvent / VerificationReport
│   ├── common/
│   │   ├── environment/default/                       [R] 复用 DefaultEnvironment + ToolBridge
│   │   ├── execution/artifact_store.py                [R] 复用大对象与 hash 存储
│   │   └── trajectory/store.py                        [R] 复用 append-only JSONL trajectory
│   ├── reasoning/
│   │   ├── rundir.py                                  [R] 复用原生 run directory contract
│   │   ├── runtimes/alphaapollo_runtime.py            [R] 复用 agent runtime
│   │   └── workflows/
│   │       ├── runtime_events.py                      [R] 复用 model/tool event 持久化
│   │       └── view.py                                [R] 复用 executed-topology Mermaid renderer
│   └── workflows/
│       ├── README.md                                  [M] 登记 Apollo-Bio composition entry
│       ├── __init__.py                                [M] 导出 run_bio_task
│       └── bio/                                       [A] Apollo-Bio application composition
│           ├── __init__.py                            [A]
│           ├── config.py                              [A] 读取 demo 配置
│           ├── task.py                                [A] DatasetRef / Perturbation /
│           │                                              ReferenceSequence / ModelCall /
│           │                                              Prediction / Evaluation /
│           │                                              Evidence / Claim 及字段检查
│           ├── run_demo.py                            [A] 组合并执行完整 bio workflow
│           ├── check_results.py                       [A] 只读 evidence/domain checks
│           ├── make_report.py                         [A] 生成 evidence-grounded report
│           ├── tools/
│           │   ├── __init__.py                        [A]
│           │   ├── tool_info.py                       [A] 七个 ToolSpec，只放工具说明
│           │   ├── run_tool.py                        [A] ToolBridge 白名单分发
│           │   ├── inspect_data.py                    [A] scanpy.inspect
│           │   ├── preprocess_data.py                 [A] scanpy.preprocess
│           │   ├── get_sequence.py                    [A] sequence.get
│           │   ├── run_evo2.py                        [A] evo2.embed / variant_score
│           │   ├── run_state.py                       [A] state.predict
│           │   └── evaluate_cells.py                  [A] cell_eval.evaluate
│           └── ui/
│               ├── __init__.py                        [A]
│               ├── app.py                             [A] Apollo-Bio Workbench
│               ├── state.py                           [A]
│               ├── run_view.py                        [A] traj.jsonl → UI 展示数据
│               └── components.py                      [A]
├── examples/
│   ├── configs/bio/
│   │   ├── demo.yaml                                  [A]
│   │   ├── models.yaml                                [A] Apollo agent 的两个角色配置
│   │   ├── preprocess.yaml                            [A]
│   │   └── checks.yaml                                [A]
│   └── bio/
│       ├── README.md                                  [A] 数据准备与复现说明
│       ├── data/
│       │   ├── manifest.json                          [A] URI / revision / hash / schema
│       │   ├── raw/
│       │   │   └── K562_essential_normalized_singlecell_01.h5ad
│       │   │                                              [D] STATE 配套数据，10.66 GB
│       │   ├── replogle_k562_mini.h5ad                [G] prepare_bio_data.py 生成
│       │   └── sequences/
│       │       └── demo_gene.fa                       [G] 固定 GRCh38 序列与 checksum
│       ├── models/
│       │   ├── state_replogle/fewshot/k562/           [D] STATE config/maps/checkpoint
│       │   └── huggingface/                           [D] Evo 2 Hugging Face cache
│       ├── fixtures/
│       │   ├── demo_task.json                         [A]
│       │   ├── variant_example.json                   [A] Evo 2 smoke path
│       │   └── expected_metrics.json                  [A]
│       └── replay/demo_success/                       [A] 真实历史 run 的 replay bundle
├── scripts/
│   ├── prepare_bio_data.py                            [A]
│   ├── download_bio_models.py                         [A] 下载固定 STATE / Evo 2 revision
│   ├── run_bio_demo.py                                [A] headless CLI
│   ├── run_bio_ui.py                                  [A] Gradio UI CLI
│   └── save_bio_replay.py                             [A]
├── tests/
│   └── workflows/bio/
│       ├── test_task.py                               [A]
│       ├── test_tools.py                              [A]
│       ├── test_state.py                              [A]
│       ├── test_evo2.py                               [A]
│       ├── test_demo.py                               [A]
│       ├── test_error_fix.py                          [A]
│       └── test_evaluation.py                         [A]
└── runs/bio/<run_id>/                                 [G] ArtifactStore + trajectory 输出
```

### 5.1 为什么放在 `alphaapollo/workflows/bio/`

- v3 的依赖方向是 `workflows → reasoning → common → schema`，Apollo-Bio 属于具体 application composition，不应反向污染 `common`。
- 当前 `common/execution/runtime.py` 只固定实现七个 coding tools；P0 不应为了 demo 把 Scanpy 等 bio policy 变成全局 Common 工具。
- 当前 `reasoning/workflows/build.py` 已有 `tool_bridge_factory` 模式，但 tool ID 校验仍绑定七个 coding tools。P0 不扩大全局 `PUBLIC_TOOL_IDS`；`bio/run_demo.py` 直接组合相同的公开 runtime/environment/store，并把自己的 `ToolSpec` tuple 与 bio tool runner 注入 `AlphaApolloAgentRuntime`。这不是第二套 runtime。
- `tools/tool_info.py` 只放 planner 看到的工具说明；`tools/run_state.py`、`tools/run_evo2.py` 等文件只实现对应白名单动作，保持 description/implementation 分离。
- UI 的 `run_view.py` 从 `TrajectoryEvent` 和 artifact refs 生成展示数据，复用 v3 已有 executed-topology renderer，不自建平行 RunEvent 存储。

### 5.2 模块所有权

| 路径 | Owner | 不应修改 |
| --- | --- | --- |
| `alphaapollo/workflows/bio/{task,run_demo}.py` 与 `tools/` | ruiqiu | UI、expected metrics、v3 Common 合同 |
| `examples/bio/data/`、`fixtures/`、`check_results.py` | yiming | AlphaApollo core、UI、模型 wrapper |
| `alphaapollo/workflows/bio/ui/`、replay 与展示脚本 | xieyi | 模型 wrapper、expected metrics、checks verdict |
| `examples/configs/bio/` 与 bio schema contract | 三人冻结后共享 | 非 blocker 不改字段 |

### 5.3 数据集下载

> [!important] Demo 数据选择
> 主输入使用与 `ST-HVG-Replogle` checkpoint 同源、同命名的 Arc Institute K562 文件，先做 checkpoint compatibility check，再生成固定 mini subset。Zenodo 文件只作备用来源，不能在未验证 HVG、`obs` 字段和 perturbation map 的情况下直接送入 STATE。

| 用途 | 入口 | 大小 / 校验 | 本周是否下载 |
| --- | --- | --- | --- |
| 作者原始归档 | [Replogle et al. 2022 Figshare+](https://plus.figshare.com/articles/dataset/_Mapping_information-rich_genotype-phenotype_landscapes_with_genome-scale_Perturb-seq_Replogle_et_al_2022_processed_Perturb-seq_datasets/20029387) | 全部约 `159.71 GB`；包含 K562 genome-scale、K562 essential-scale、RPE1 essential-scale | 否，只记录 DOI 与来源 |
| 主输入 | [arcinstitute/Replogle-Nadig-Preprint](https://huggingface.co/datasets/arcinstitute/Replogle-Nadig-Preprint) | 固定 revision `833d2be9f604dd656ebaddf875d9ad3fbf5dda0d` | 是 |
| 主输入文件 | [`K562_essential_normalized_singlecell_01.h5ad`](https://huggingface.co/datasets/arcinstitute/Replogle-Nadig-Preprint/blob/833d2be9f604dd656ebaddf875d9ad3fbf5dda0d/K562_essential_normalized_singlecell_01.h5ad) | `10,662,212,844 bytes`；SHA-256 `dfd2898643aff82f939ae22876e81f25629b9b7240e2f07564046dfa6c0953b2` | 是，只下载这一文件 |
| 备用输入 | [Zenodo record 14638780](https://zenodo.org/records/14638780) / [直链](https://zenodo.org/api/records/14638780/files/Replogle_K562essential.h5ad.gz/content) | `2,415,351,415 bytes`；MD5 `7d10957863105af59fdf93b3e6a98195` | 仅主输入失败时 |

主输入下载与准备命令：

```bash
python -m pip install -U huggingface_hub
mkdir -p examples/bio/data/raw
hf download arcinstitute/Replogle-Nadig-Preprint \
  --repo-type dataset \
  --revision 833d2be9f604dd656ebaddf875d9ad3fbf5dda0d \
  --include K562_essential_normalized_singlecell_01.h5ad \
  --local-dir examples/bio/data/raw

python scripts/prepare_bio_data.py \
  --input examples/bio/data/raw/K562_essential_normalized_singlecell_01.h5ad \
  --output examples/bio/data/replogle_k562_mini.h5ad \
  --task examples/bio/fixtures/demo_task.json \
  --expected-sha256 dfd2898643aff82f939ae22876e81f25629b9b7240e2f07564046dfa6c0953b2 \
  --state-model examples/bio/models/state_replogle/fewshot/k562
```

`prepare_bio_data.py` 必须先校验 SHA-256，再检查 HVG 顺序、control label、`pert_col`、cell type 和 checkpoint perturbation map。然后根据 `demo_task.json` 中冻结的 perturbation、cell limit 和 split 生成 mini subset，把源 URL、revision、源文件 SHA-256、输出 SHA-256、shape、字段映射和 train/held-out 边界写入 `data/manifest.json`。**若 compatibility check 不通过，workflow 必须停止，不能静默补列或重排成“看起来能跑”。**

参考 DNA 序列不依赖演示当天联网。8 月 14 日使用 [Ensembl REST `sequence/id`](https://rest.ensembl.org/documentation/info/sequence_id) 从 GRCh38 获取固定 Ensembl gene ID 对应的窗口，写入 `sequences/demo_gene.fa`；manifest 记录 Ensembl ID、assembly、窗口规则、请求时间和 SHA-256。之后 `sequence.get` 只读本地锁定 FASTA。

### 5.4 生物预测模型下载与调用

#### STATE Virtual Cell：P0 细胞扰动预测

- 官方代码与命令：[Arc Institute `state`](https://github.com/ArcInstitute/state)
- 官方 checkpoint 集合：[STATE collection](https://huggingface.co/collections/arcinstitute/state)
- 本 demo checkpoint：[`arcinstitute/ST-HVG-Replogle`](https://huggingface.co/arcinstitute/ST-HVG-Replogle)；[K562 `best.ckpt` 固定版本文件](https://huggingface.co/arcinstitute/ST-HVG-Replogle/blob/bb6a9562cbbf1fd152df14cc53b4cc7517c77175/fewshot/k562/checkpoints/best.ckpt)
- 固定 revision：`bb6a9562cbbf1fd152df14cc53b4cc7517c77175`
- K562 checkpoint：`fewshot/k562/checkpoints/best.ckpt`，`471,699,103 bytes`，SHA-256 `c2958735362cbef308ba1de407ba02c1e771c729a96e106cbde75ed3ddde4f41`
- 许可证：Arc Institute Non-Commercial License，并受仓库中的 acceptable-use policy 约束；下载和展示前由 ruiqiu 完成用途、署名与分发检查，权重不进入 Git 或 replay bundle。

只下载 K562 推理所需文件，不下载该模型仓库约 44 GB 的 evaluation outputs：

```bash
python -m pip install -U huggingface_hub
uv tool install arc-state

hf download arcinstitute/ST-HVG-Replogle \
  --revision bb6a9562cbbf1fd152df14cc53b4cc7517c77175 \
  --include "fewshot/k562/config.yaml" \
  --include "fewshot/k562/data_module.torch" \
  --include "fewshot/k562/batch_onehot_map.pkl" \
  --include "fewshot/k562/cell_type_onehot_map.pkl" \
  --include "fewshot/k562/pert_onehot_map.pt" \
  --include "fewshot/k562/var_dims.pkl" \
  --include "fewshot/k562/checkpoints/best.ckpt" \
  --local-dir examples/bio/models/state_replogle
```

> [!warning] 安装必须锁版本（2026-08-14 实测）
> 裸装 `uv tool install arc-state` 在本机**必然失败两次**，且两次都发生在模型加载阶段、报错都不指向真因：
> - 默认 `torch==2.13.0` 对驱动太新 → `The NVIDIA driver on your system is too old (found version 12020)`。本机驱动 `535.183.01` / CUDA 12.2，须钉 `torch==2.7.1`（cu126，靠 CUDA 次版本兼容运行）。arc-state 要求 `torch>=2.7.0`，2.7.1 是可用下界。
> - 默认 `transformers==5.15.0` 的 `validate_architecture` 会判死本 checkpoint → `The hidden size (328) is not a multiple of the number of attention heads (12)`。**checkpoint 没有问题**：它的 `config.yaml` 显式写了 `head_dim: 64`，Llama 允许 head_dim 与 `hidden_size / num_heads` 解耦，是新校验器不看这个字段。arc-state 只要求 `transformers>=4.52.3`，钉 `4.57.6` 即可。
>
> 可用组合：`uv tool install arc-state --with "torch==2.7.1" --with "transformers==4.57.6" --index-strategy unsafe-best-match`。另需 `WANDB_MODE=disabled`，因为 arc-state 带入的 wandb 会在无外网的机器上尝试联网。

`state.predict` 在 wrapper 完成输入检查后调用官方 CLI：

```bash
state tx infer \
  --model-dir examples/bio/models/state_replogle/fewshot/k562 \
  --checkpoint examples/bio/models/state_replogle/fewshot/k562/checkpoints/best.ckpt \
  --adata examples/bio/data/replogle_k562_mini.h5ad \
  --pert-col <frozen-perturbation-column> \
  --embed-key X_hvg \
  --output runs/bio/<run_id>/<case_id>/state_prediction.h5ad
```

这里的 `<frozen-perturbation-column>` 由数据检查后写入 `manifest.json` 和 `demo.yaml`，不能在计划阶段猜测。wrapper 保存 stdout/stderr、退出码、实际 argv、checkpoint hash、输入输出 artifact refs 和 wall time。

#### Evo 2：P0 序列模型调用

- 官方代码：[Arc Institute `evo2`](https://github.com/ArcInstitute/evo2)
- P0 checkpoint：[`arcinstitute/evo2_1b_base`](https://huggingface.co/arcinstitute/evo2_1b_base)；[`evo2_1b_base.pt` 固定版本文件](https://huggingface.co/arcinstitute/evo2_1b_base/blob/2279e1df422c991037470302360edd40d0d2ea1e/evo2_1b_base.pt)
- 固定 revision：`2279e1df422c991037470302360edd40d0d2ea1e`
- 权重：`evo2_1b_base.pt`，`2,698,327,083 bytes`，SHA-256 `8ffba7d0e6445a8f2c92d9ff1c4e772c7f73ca9179f5e0c699b8b0ca1b966f64`
- 可选 7B：[`arcinstitute/evo2_7b`](https://huggingface.co/arcinstitute/evo2_7b)，revision `bda0089f92582d5baabf0f22d9fc85f3588f6b58`，约 `13.77 GB`；不作为 P0 阻塞项。
- 许可证：Apache 2.0。官方本地推理要求 Linux/WSL2、NVIDIA GPU 与 CUDA 12.1+；macOS 开发机只做 UI/replay，不作为 live Evo 2 推理机。

P0 选择 1B base，降低下载和显存风险：

```bash
python -m pip install evo2
hf download arcinstitute/evo2_1b_base \
  --revision 2279e1df422c991037470302360edd40d0d2ea1e \
  --cache-dir examples/bio/models/huggingface
```

`run_evo2.py` 用官方 `Evo2("evo2_1b_base")` 接口读取锁定 FASTA，主链调用 `evo2.embed` 并保存 embedding、layer、shape、sequence hash 和 checkpoint revision。`evo2.variant_score` 只读取 `variant_example.json` 的显式 ref/alt pair；CRISPRi perturbation 不会被伪装成 DNA variant。

#### cell-eval：固定外部评测器

- 官方仓库：[Arc Institute `cell-eval`](https://github.com/ArcInstitute/cell-eval)
- 安装：`uv tool install -U git+https://github.com/arcinstitute/cell-eval`
- 调用：`cell-eval run -ap <state_prediction.h5ad> -ar <heldout_real.h5ad> --profile full`

`evaluate_cells.py` 负责把 ArtifactStore 中的 prediction 与 held-out real data materialize 到隔离临时目录，调用官方 CLI，再把 metrics/DEG 结果 ingest 回 ArtifactStore。Apollo planner 无权修改 evaluator profile 或 expected metrics。

> [!success] STATE 真推理已完成（2026-08-14）
> 在 A800-80GB 上完成，1500 细胞 × 2000 HVG，单次 `state tx infer` 约 9 秒（首次约 20 秒含冷启动）。自跑推理复现了 Arc 随 checkpoint 发布的预测（pearson 差 0.002–0.02），可作为「调用方式正确」的交叉证据。Evo 2 仍未完成。

> [!warning] 模型运行 Gate
> 8 月 15 日前必须在最终 GPU 环境分别完成一次 STATE 与 Evo 2 真推理，并将产物写入 ArtifactStore；仅仅完成权重下载或 import 不算通过。8 月 17 日前完成断网缓存测试。现场若 GPU 故障，只能切换到明确标记的真实 replay，不得回退成随机数或手写预测。

> [!tip] 生物模型资源安排
> STATE、Evo 2 与主数据的净下载量约 `13.8 GB`；加上环境、mini data 和运行产物，bio runner 建议预留不少于 `30 GB` 工作磁盘。Apollo agent 不占用 GPU，整块卡留给 STATE 与 Evo 2。

### 5.5 Apollo agent

> [!important] 2026-08-14 决定：不自托管通用大模型
> 本节原先冻结 `Qwen/Qwen3.6-27B` 为 planner、`google/gemma-4-31B-it` 为 reviewer。**该方案已作废。** planning、tool-calling、一次修复与只读 review 全部由 **Claude sonnet subagent** 承担，两个模型都不进本项目。

作废的理由是资源与迭代速度，不是能力：两套 BF16 权重合计约 `118.1 GB`，需要两个 vLLM endpoint 和不少于 `180 GB` 工作磁盘；本节原先自己就警告过「不要承诺一张 80 GB GPU 同时常驻两个模型」，还要求实测串行换载能否满足 8 分钟硬 Gate。而本周迭代最快的恰恰是 prompt 与 tool schema，每改一次都要等服务重载。换成 subagent 后，GPU 只留给 STATE 与 Evo 2，现场也不再有「endpoint 不可用」这个失败模式。

```mermaid
flowchart LR
    TASK["Bio task + tool schemas"] --> AGENT["Apollo agent<br/>Claude sonnet subagent"]
    AGENT --> BIO["STATE / Evo 2 / Scanpy"]
    BIO --> EVAL["cell-eval + artifacts"]
    EVAL --> REVIEW["Apollo agent<br/>read-only review"]
    REVIEW -->|pass| REPORT["Final report"]
    REVIEW -->|one repair request| AGENT
    EVAL --> CHECK["Code verifier<br/>hard constraints"]
    CHECK --> REPORT
```

两个职责仍然分离，只是不再由两个不同的模型承担：

| 角色 | 可以做 | 不可以做 |
| --- | --- | --- |
| `planner` | 生成 plan、调用白名单 tools、根据 schema/verifier 反馈修复一次、草拟报告 | 修改 evaluator、模型输出或 held-out real data |
| `read_only_reviewer` | 只读检查调用顺序、输入输出类型、证据覆盖和 claim 边界，输出结构化 review | 直接调用生物工具、改 metrics、取代代码 verifier |

**reviewer 的只读性靠不给它工具来保证**，是结构性的，不依赖 prompt 约束——比原方案「换一个模型来 review」更硬。planner 与 reviewer 的调用在 trajectory 中分别记录 role，repair 关系照旧可追溯。

三个角色在代码里是签名同构的可注入函数，`loop.py` / workflow 不认识后端是谁：

```python
propose(context: str) -> dict    # planner
review(context: str) -> dict     # read_only_reviewer
predict(task, pert, out_dir)     # Virtual Cell
```

`models.yaml` 里的 `planner` / `reviewer` 两段、两个 revision、`base_url`、`api_key` 与 vllm 启动命令全部作废；`examples/bio/models/` 下不再有 `qwen3.6-27b/` 与 `gemma-4-31b-it/`。

> [!warning] 演示口径随之改变
> 本 demo 展示的是**两个专业生物模型 + 一个通用 agent**，不是「四个模型」。现场要讲的是 Apollo 能否正确编排 STATE 与 Evo 2、并在受控工具与独立评测下走完闭环，而不是我们自托管了哪些通用模型。§2.1 的口播、§7.2 的 `Agent Calls` 面板、§8 的分工与 §11 的验收项均已按此调整。

> [!warning] 现场 Gate
> 不把模型下载或首次部署放到演示当天。8 月 15 日前完成 Apollo agent 的七工具 structured-call smoke test 与 review-schema smoke test；8 月 17 日前完成三次 E2E 与一次断网/断 API 演练。agent 不可用时，UI 明确标记 degraded mode；确认不可用时才切真实 replay。

## 6. 8 月 19 日交付范围

### 6.1 P0：现场必须稳定运行

- [ ] 在 `alphaapollo.workflows.bio` 中完成 runbook 四操作到 v3 原生 seam 的映射，不新建第二套 runtime。
- [ ] 实现七个工具及 `ToolSpec`、输入/输出 schema、timeout 和资源限制；其中六个进入现场主链，`evo2.variant_score` 为 smoke path。
- [ ] 实现八个领域对象和关键 constraints。
- [ ] 下载并校验 STATE K562 checkpoint、Evo 2 1B checkpoint 和配套 Replogle K562 数据。
- [ ] 固定 Apollo agent 两个角色的 role 名、输出 schema 与只读约束的实施方式（不给 reviewer 工具）。
- [ ] 准备 Replogle K562 mini subset、GRCh38 FASTA、固定 demo task 和 expected metrics。
- [ ] 跑通 `plan → inspect → preprocess → sequence.get → evo2.embed → state.predict → cell_eval.evaluate → review → repair/report`。
- [ ] 注入一个参数错误，Apollo-Bio 能根据 schema/verifier 反馈修复并重试一次。
- [ ] 每个 claim 都有原生 `ArtifactRef` 和 provenance。
- [ ] 每个 run 保存完整运行合同；不训练或生成新 checkpoint，但必须记录调用的预训练 checkpoint。
- [ ] 提供明确标记的 `live` 与 `replay` 两种模式。
- [ ] 提供单命令启动：`python scripts/run_bio_ui.py --mode live`。

> [!warning] Replay 边界
> Replay 只能用于 LLM API、网络或现场环境故障时回放真实历史 run，必须在 UI 中显式标记为 `REPLAY`，不得伪装成 live run。Replay 不是预制 UI 动画。

### 6.2 P1：会后完成

- [ ] 增加 3–5 个不同 perturbation cases。
- [ ] 评估 Evo 2 7B、STATE 其他 checkpoint 和显式 variant cases。
- [ ] 增加 tool-selection 与 workflow-repair benchmark。
- [ ] 比较 Apollo-Bio、固定 workflow、无 domain constraints 三种设置。
- [ ] 输出 completion、correctness、evidence coverage、tool-call budget 曲线。
- [ ] 评估 Gene Discovery、Drug Discovery 和更多外部 bio tools 的进入条件。

### 6.3 本周明确不做

- 任何机器学习模型的训练、微调、参数搜索或性能比较。
- Tahoe-100M 全量下载。
- 用 Evo 2 分数替代 STATE 表达预测，或把两者拼成未经验证的联合生物学结论。
- Gene Discovery、Drug Discovery 全链路。
- 在线文献检索和需要 API key 的通路服务。
- 通用 LIMS、多用户权限与认证。
- AlphaApollo UI 或 `Common` 的大规模重构。
- 直接 fork RhineDataLab 或 Biomni。

## 7. 可视化界面

DDL 前使用 Gradio `Blocks`，不做 Next.js。界面采用双栏结构。

### 7.1 左侧：任务与控制

- 固定 demo task 与领域对象摘要。
- Apollo-Bio 的计划、工具选择理由和纠错说明。
- `Run / Stop / Finalize` 控件。
- `LIVE / REPLAY` 强标记。

### 7.2 右侧：执行与证据

- `Workflow`：Plan、Inspect、Preprocess、Sequence、Evo 2、STATE、Evaluate、Report 节点状态。
- `Domain Objects`：Dataset、Perturbation、ReferenceSequence、ModelCall、Prediction、Evaluation、Claim 的当前值与验证状态。
- `Agent Calls`：Apollo agent 两个角色的 role、耗时、结构化输出和 repair relation。
- `Bio Model Calls`：Evo 2 与 STATE 的工具 ID、checkpoint、输入摘要、GPU、耗时和 success/failure/repaired。
- `Evidence`：FASTA、Evo 2 embedding summary、STATE predicted/real 对照、cell-eval metrics、claim-to-artifact links。
- `Verification`：通过项、失败项、修复建议和最终状态。
- `Provenance`：code SHA、data checksum、sequence checksum、checkpoint revision/hash、package/CUDA versions。

### 7.3 UI 直接读取 `traj.jsonl`

`alphaapollo.schema.TrajectoryEvent` 和 `traj.jsonl` 是唯一持久化事实源，不再定义平行 `RunEvent`。界面只消费 `ui/run_view.py` 从真实 trajectory 和 artifact refs 生成的只读展示数据，不得自行模拟进度。

8 月 14 日冻结以下 UI 展示字段；这些字段不是新的 wire schema：

```text
run_id, node_id, phase, status, tool_id,
model_id, model_revision, model_role, args_summary,
domain_refs, artifact_refs, checks,
error, repair_action, started_at, duration_ms
```

状态枚举统一为：

```text
pending | running | succeeded | failed | repairing | verified | blocked
```

## 8. 人员分工

| Owner | 责任边界 | 8 月 16 日 Done condition |
| --- | --- | --- |
| ruiqiu | Workflow 与模型接线：任务对象、四操作映射、STATE/Evo 2 wrapper、Apollo agent 两个角色、错误修复、artifact/trajectory | 无 UI 可从 CLI 走完闭环；两个生物 model revision/hash 可追溯；review 可触发一次修复 |
| yiming | Bio 输入与评测：下载配套数据、mini subset、GRCh38 FASTA、STATE compatibility、held-out real、cell-eval 和 expected metrics | 原始/mini/FASTA checksum 与 manifest 完整；STATE 输入检查通过；cell-eval 指标可复现 |
| xieyi | 可视化与 demo packaging：Gradio 双栏界面、model-call/run view、产物预览、live/replay、启动脚本 | UI 消费真实 `traj.jsonl` 展示 agent 两个角色与 STATE/Evo 2 调用及评测；故障时可切到明确标记的真实 replay |

### 8.1 协作边界

- ruiqiu 不写 UI。
- xieyi 不改模型输出、评测方法、expected metrics 或 checks verdict。
- yiming 不参与 AlphaApollo core 重构。
- 三人只共享冻结后的 task schema、tool schema 和 UI 展示字段；v3 `TrajectoryEvent` 合同不由 demo 修改。
- 任一模块未按 Gate 交付，owner 必须同时提交可复现的失败记录和最小替代路径。

> [!warning] 旧任务冲突
> 当前 Team Board 对 yiming 有“只完成 ICLR”的旧 scope-lock，ruiqiu 也有 8 月 16 日文献表任务。本方案默认 Apollo-Bio DDL 已覆盖这两条旧约束；若没有被正式覆盖，必须在 8 月 14 日前重新缩小 owner scope，而不是在集成日临时补人。

## 9. 倒排时间表

| 日期 | Gate | Done condition |
| --- | --- | --- |
| 8/13 周四 | Contract Freeze | 冻结命名、demo task、八个领域对象、七个工具、模型版本、UI 展示字段、增量文件树、owner 和 AlphaApollo 基准 SHA |
| 8/14 周五 | Inputs Ready | 下载 STATE / Evo 2 / K562 输入并锁定 GRCh38 FASTA；UI 用 agent + 两个生物模型的 schema 起 skeleton |
| 8/15 周六 | Real Model Calls | 产生 Evo 2 embedding、STATE predicted AnnData 和 cell-eval metrics；agent 的七工具调用与 review schema 分别通过 smoke test |
| 8/16 周日 18:00 | E2E Alpha | 跑通 `plan → bio models → cell-eval → review → repair/report`；成功与 repair 路径可复现 |
| 8/17 周一 | Reproducibility Gate | 连跑三次；核对数据、序列、checkpoint、metrics 和 claim links；验证权重缓存与断网启动 |
| 8/18 周二 | Release Freeze | 完成集成 Gate；代码冻结、完整彩排两次、生成 replay bundle 和 demo script |
| 8/19 周三 | Go / No-Go | 上午只修 blocker；15:30–16:15 与 yiming 最终验收；18:00 前形成 release candidate |

每日工作窗口遵守 `09:00–22:00`；22:00 后未完成项进入次日 `project_next_action`，不依靠夜间加时补齐。

## 10. Run Artifact 合同

每个 case 使用 v3 `RunDirLayout`，不另造 run directory。固定结构为：

```text
runs/bio/<run_id>/<case_id>/
├── traj.jsonl
├── summary.json
├── REPLAY.md
├── generation/
└── artifacts/
    └── <content-addressed blobs>
```

`summary.json` 保存 request、领域对象、resolved config、model calls、checks、claims 和 report 的 `ArtifactRef`；FASTA、Evo 2 embedding、STATE predicted AnnData、held-out real AnnData 和 cell-eval metrics 都进入现有 `ArtifactStore`，不在 run root 平行存放一套散文件。官方 CLI 的临时输出在 ingest 后删除或移出 run contract。

`claims` artifact 中每条结论固定为：

```json
{
  "claim_id": "claim_001",
  "statement": "结论文本",
  "confidence": "high | medium | low",
  "evidence_refs": [
    {
      "id": "<64-hex-digest>",
      "location": "artifacts/<first-2>/<64-hex-digest>",
      "hash": "<64-hex-digest>",
      "type": "application/vnd.apache.parquet"
    }
  ],
  "verification_status": "verified | unsupported | contradicted"
}
```

## 11. 最终验收 Gate

- [ ] 新机器或干净环境有明确安装与启动命令。
- [ ] 现场默认路径三次至少成功两次；目标 3–5 分钟，硬 Gate 不超过 8 分钟。
- [ ] UI 展示的领域对象、工具、参数、checks 和 artifacts 均来自真实 run。
- [ ] 四个 runbook 操作均映射到 v3 原生 seam；所有 tool calls 和 artifact refs 出现在 `traj.jsonl`。
- [ ] happy-path、invalid-argument-repair 和 verifier-failure 测试通过。
- [ ] 数据、GRCh38 FASTA、STATE checkpoint、Evo 2 checkpoint 和 expected metrics 有固定版本与 checksum。
- [ ] `data/manifest.json` 记录 Hugging Face dataset/revision、原始与 mini SHA-256、shape、字段映射、HVG 顺序及 held-out split。
- [ ] 真实 `state.predict` 产生 predicted AnnData，真实 `evo2.embed` 产生 embedding，真实 `cell_eval.evaluate` 产生 metrics；三者的 model/tool revision 与输入输出 refs 均在 trajectory 中。
- [ ] Apollo agent 两个角色的调用已写入 trajectory config snapshot，role 可区分、repair 关系可追溯；不自托管通用大模型，无 endpoint 与密钥需要持久化。
- [ ] Apollo agent 完成七工具 structured-call smoke test 与只读 review-schema smoke test；E2E 连跑三次。
- [ ] verifier 只读且不能被 Apollo-Bio 修改。
- [ ] 相同配置可以确定性复跑，核心结果在容差内一致。
- [ ] 无证据时 Apollo-Bio 输出 `unsupported`，不会捏造生物学结论。
- [ ] 运行目录中不存在新训练产生的 checkpoint 或训练日志；预训练 checkpoint 只从外部只读模型缓存加载。
- [ ] 现场明确说明：当前展示的是 domain-aware workflow and tool orchestration competence。

## 12. 核心产品叙事

> [!quote]
> Biomni 展示“生物 Agent 可以拥有很多工具”，RhineDataLab 展示“科学工作流应当可见”；Apollo-Bio 要展示的是“Agent 能理解生物领域对象，正确调用预训练生物模型，并在受控工具、独立评测和完整证据链下把任务做完”。

## 13. 下一步最小动作

- [ ] ruiqiu：今天提交八个领域对象 schema、七个 `ToolSpec`、两个 bio wrapper 和 agent 角色配置；done = STATE/Evo 2 checkpoint 明确，agent 两个角色的 schema 与 runner 明确。
- [ ] yiming：今天开始下载 Arc K562 主输入，冻结 demo perturbation 与 GRCh38 FASTA；done = 源/mini/FASTA SHA-256、shape、perturbation/control 字段、HVG 和 checkpoint map compatibility 明确。
- [ ] xieyi：今天按文件树提交双栏 UI skeleton；done = Workflow、Domain Objects、LLM Calls、Bio Model Calls、Evidence、Verification、Provenance 七个区域齐全。
- [ ] 三人：8 月 14 日中午前冻结 naming、Domain Model、tool schema、UI 展示字段和 artifact contract；此后非 blocker 不改字段。
