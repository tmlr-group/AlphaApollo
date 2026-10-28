# RFC：AlphaApollo、AlphaDiana、AlphaHebe 与 AlphaCore 的职责边界

状态：Proposed，待讨论与确认。日期：2026-10-28。

本文提出四个系统的目标边界与分阶段迁移方案，状态为 Proposed，尚未实施迁移。若采纳，Apollo 的正式评测业务移向 Diana，训练与改进策略移向 Hebe，公共机制进入 Core。文档发布不等于批准所有接口变更；现有接口在完成兼容决策前继续按原语义运行。

## 1. 建议决策

| 系统 | 核心责任 | 主要产物 |
|---|---|---|
| Apollo | 在给定任务、已发布模型/策略与能力下完成推理和行动 | 解答、动作、原始轨迹、执行观测 |
| Diana | 定义并执行评测/测量协议，给出可核验的测量结论 | 评分、测量、覆盖率、报告、受保护评测证据 |
| Hebe | 使用允许的反馈改变可持久化候选，并决定选择、训练和晋升 | 候选、checkpoint、改进历史、晋升决定 |
| Core | 跨系统共用的数据契约、身份、内容引用与执行基础机制 | 轻量 records、公共 IO、可选 backend adapters、兼容配置 |

职责按“谁决定什么”划分，不按函数是否调用模型或名称是否包含 score/evaluate/dataset 划分。Diana 的 LLM judge、Hebe 的 proposer 都可以调用模型；Apollo 拥有的是任务求解方法，不是所有模型调用的唯一入口。

Apollo 的“纯推理”包括多轮 agent loop、工具调用、规划、单次求解内搜索、self-check、重试、ensemble/voting、预算控制与观测记录。它不拥有正式 benchmark 的 gold、最终评分政策、跨任务统计或训练/晋升控制。

Diana 继续支持 Apollo 以外的 harness。其基础安装不应强制依赖 Apollo 或 GPU 训练栈。

## 2. 当前代码支持的迁移清单

| 现有组件 | 建议处理 | 原因 |
|---|---|---|
| Apollo workflows/scoring.py | 评测 cell orchestration 与 gold grading 迁 Diana | 当前已经先执行 run_workflow，再做带 gold 的评分。[E01] |
| Apollo workflows/report.py | 迁 Diana | 重复实验聚合、分母、配对比较与报告属于 measurement。[E02] |
| Apollo workflows/run.py | 拆分 | 保留纯 run_workflow；跨 cell/seed 的实验调度转 Diana。[E03] |
| Apollo common/grader 的 benchmark grade | 迁 Diana scorer/benchmark | 官方正确性、答案规范化及环境成功标准由评测方拥有。 |
| Apollo common/grader/declared.py | 保留推理侧 | 为投票提取候选声明，与读取标准答案的 grader 有不同语义。[E04] |
| Apollo reasoning/verification | 按能力拆分 | 当前公共 problem/candidate 验证会反馈到下一轮推理；不可整目录迁。[E05] |
| Apollo common/trajectory/metrics.py | 权威 measurement reducer 迁 Diana | 从持久事件恢复度量，并处理 partial/unavailable；事件生产仍在执行端。[E06] |
| Apollo reasoning/robotics/evaluator.py、metrics.py、accounting.py | 实验协议和测量迁 Diana | episode 调度、有效性、重试、统计与证据核算属于评测。[E07] |
| Apollo reasoning/robotics/controller.py | 拆分角色 | policy 行动留 Apollo；benchmark reset/初始状态、horizon、success/validity 协议由 Diana harness 控制。 |
| Apollo benchmark 数据准备与官方 evaluator bindings | 迁 Diana 对应 benchmark | source、成员、答案、评分标准与官方环境身份需要共同管理。 |
| Apollo learning 的训练策略与配方 | 目标归 Hebe | 选择算法、训练预算、数据与目标属于 improvement；数值执行仍依赖官方 backend。 |
| Apollo 通用 tensor/config/backend 适配 | 可选 Core adapter | 例如 alpha-verl-adapter；不复制官方 verl 的算法实现。 |
| Hebe integrations/diana/measurement 中 scorer/runtime/evaluation/dataset/calibration | 评测实质迁 Diana | 当前文件已声明 evaluator-owned，却仍由 Hebe 分发。[E08]、[E09] |
| Hebe 的 Diana 调用、候选绑定、反馈投影 | 保留 Hebe integration | 它们服务于优化过程与权限控制，不是 evaluator 自身。 |
| Hebe SFTSelection、搜索、promotion | 保留 Hebe | 这些代码决定改进策略与候选选择。[E10] |
| Apollo 的 optimization 应用组合入口 | 目标迁 Hebe 或独立组合入口 | Apollo 可部署推理路径不反向拥有 optimizer；切换涉及 CLI/API 时需另行批准兼容方案。 |

第一批不按表整目录移动。每一项都需要调用者、schema、资源路径、测试与实现身份的对应清单。

## 3. 必须保留的语义边界

### 3.1 在线自检与正式评测

公开 proof checker、编译器、公开测试、模型 critique 可以作为 Apollo 的推理能力。它们帮助当前求解继续进行。

hidden tests、标准答案、holdout labels、正式 metric 定义属于 Diana。若一个实验允许在线反馈 oracle，需明确其权限、调用次数、反馈内容与实验身份；不能把最终 evaluator 隐式接成推理工具。

共享确定性检查器可在确有共同需求时进入小型公共组件；其 evaluator 权限和 benchmark 解释仍归 Diana。Apollo 不应为了在线 verifier 反向导入 Diana 应用包。

现有 VerificationResult 内含 Apollo AgentResult，不能直接搬到 Core；应保留原生对象，或通过中性内容引用投影。[E05]

### 3.2 原始观测与测量解释

- 请求 token、延迟、工具调用、结束原因、错误、模型 publication：由实际执行端采集。
- 在线 token/time budget：由正在执行的 Apollo/Hebe/backend 控制。
- 证据是否完整、统计分母、coverage、pass@k、成本价格表及统计口径：Diana 定义。
- 通用 usage/event records、单位和内容引用：可由 Core 维护。
- loss、gradient norm 等训练诊断：由训练 backend 生产，Hebe 用于训练控制；Diana 可分析这些产物，不接管训练循环的全部日志。

unknown 不得变成 measured zero；invalid 不得变成 incorrect；unscoreable、scorer failure、执行失败与有效零分保持区别。当前 Diana 与 Apollo 都已有相关语义，迁移时需要逐项对照。[E06]、[E11]

### 3.3 Reward、objective 与 promotion

Diana 按固定任务协议产生 score/success 和可用性证据。Hebe 将允许的测量映射为训练/搜索 objective，决定配比、约束与晋升政策。Core adapter 将已确定的训练信号转为 backend 输入；原生 loss/advantage 继续由官方框架或明确的算法扩展实现。

objective/reward-transform 本身必须版本化并纳入训练身份。改变 reward shaping、length normalization、权重或约束即改变实验；同时保留原始 Diana measurement、变换规则及其摘要、变换后的训练 reward，不能只保存最终标量。

Apollo 的环境可以返回协议允许的在线反馈；这不赋予 Apollo 正式评测裁判权。当前 reward_manager 中的结果读取、length normalization、末 token 归因应分开处理。[E12]

Hebe 改进 judge 属于 improvement；Diana 执行 judge、衡量 judge 准确率与成本属于 measurement。参与搜索的 judge 候选不能临时改变用于评估自身的外部标准。

### 3.4 环境与资源生命周期

Apollo 通过注入的 environment/session 能力观察和行动；Diana 拥有 benchmark 会话的任务/reset/有效性协议。共享的进程或容器机制可进入 Core，领域规则不进入 Core。

资源由创建者负责关闭；借入的 session/client 不得由任意消费者销毁。成功、失败、取消与超时都要有完整清理与证据状态。

## 4. 数据集按四层分工

| 内容 | 归属 |
|---|---|
| DatasetRef、source revision、item/member 身份、内容摘要、manifest、缓存与通用 IO | Core 的 data 层 |
| AIME/HLE/Math/Robotics/PerturbHD 的来源适配、规范化、正式 split、gold、hidden tests、grader 绑定 | Diana benchmark |
| 训练样本筛选、过滤、合成、curriculum、混合比例、训练数据 lineage | Hebe |
| 推理输入渲染、公开知识库/RAG evidence、模型输入与输出转换 | Apollo |
| padding、loss mask、torch Dataset、verl collator | 可选训练 adapter |
| 原始和派生数据文件、模型权重、大型评测资产 | 外部版本化存储或镜像；Git 记录 manifests/构建配方 |

Core 管存储和读取机制，不拥有所有数据，也不决定谁能读取受保护资产。

Apollo data_preprocess/core.py 虽然名字是 core，PreparedExample 仍强制 answer、grader_id，包含 public/private 与评测语义，不能原封不动作为公共 DatasetRecord。[E13] Diana BenchmarkTask 也含 ground_truth，不能直接当作 Apollo 的公开输入类型。[E14]

其他具体处理：

- AIME 当前 Apollo preparer 与 Diana benchmark 都有来源和答案语义，需对齐后选 Diana 为唯一 owner。[E15]
- PerturbHD 的官方 source registry、split 重建、protected labels、evaluator image、freeze 作为完整 benchmark 生命周期迁 Diana。[E16]
- Hebe HLE measurement 的 calibration/holdout、正确性标签也迁 Diana，Hebe 保留允许的反馈和候选改进策略。[E08]
- bio/target_scoring.py 的 score_matrix 是应用冻结映射产生预测，属于推理后处理；不能仅因名为 scoring 就迁 Diana。拟合这套映射若是固定 benchmark 校准，归 Diana 协议；若是被优化的模型策略，归 Hebe。[E17]
- SFT top-k/success threshold 属 Hebe；GRPO 完整组不得套用 SFT 的样本过滤政策。[E10]

source 中叫 train 的 split，不自动意味着可用于这次训练。运行用途与 benchmark 协议须另外绑定。多个 solver response 对应同一 item 时，应按 item 保持 calibration/holdout 隔离。

Core 的 Parquet/HuggingFace 支持采用可选依赖，不使轻量 records 安装强制拉入 Arrow、datasets、Torch。

## 5. 目标接口与依赖方向

以下为职责接口草案，不是现有 API，也不要求一次冻结全部类型。

~~~text
Apollo:
  execute(public_task, execution_spec, capabilities) -> execution_outcome

Diana:
  evaluate(subject_adapter, benchmark_spec, dataset_ref) -> evaluation_report
  analyze(execution_evidence, measurement_spec) -> measurement_report
  collect_training(sampling_plan, policy_context) -> training_batch_envelope

Hebe:
  improve(candidate_ref, objective, evaluation_port, training_port)
    -> candidate_artifacts + decision_history

Core:
  ContentRef / PolicyIdentity / DatasetRef
  公共训练 records / 中性执行与 usage 记录
  按用途分别版本化的 manifest 与 wire codec
~~~

已有 Diana EvaluationRunner.compute 与 analyzer 是承接点；应扩展其 adapter，而非平行新建第二套评测系统。[E18] 离线重评分需绑定同一原始证据与新 scorer 身份，不应被迫重跑模型。

~~~mermaid
flowchart TD
  H[Hebe 改进控制] --> HI[Hebe 的评测集成]
  HI --> D[Diana 评测与采样]
  D --> DA[Diana 的 Apollo subject adapter]
  DA --> A[Apollo 推理执行]
  H --> T[可选训练 adapter]
  A --> C[Core 契约与公共机制]
  D --> C
  H --> C
  T --> C
  T --> V[官方训练框架]
~~~

图中是代码/调用方向，业务反馈通过产物返回。Diana 的 Apollo adapter 是可选组件，可以使用 Python API 或隔离 worker；不要求基础 Diana 依赖 Apollo。Core 不能导入任一应用。

## 6. 输入与证据交换

1. Diana 持有 benchmark 的完整 task 与 protected targets，显式生成公开任务投影。
2. Apollo 收到公开输入、允许访问的资源和固定执行配置，返回候选与原始证据。
3. Diana 将证据与私有 targets 关联，形成带有效性、coverage 和 implementation identity 的报告。
4. Hebe 的集成层按授权投影反馈，选择下一候选或训练数据；最终评测信息不能未经许可回流训练。
5. Hebe 产生新版本，Diana 在固定比较协议下评估；Hebe 记录晋升决定，Apollo 显式加载被选中的新版本。

Apollo 不应收到完整 BenchmarkTask 再依靠“不读取 ground_truth”。公开投影需要字段 allowlist；文件、目录挂载与访问凭据也要隔离。换成一个 DTO 不是完整的权限隔离证明。

protected promotion task 与 training/search task 的现有隔离、反馈授权和 evaluator identity 要保留。[E19]

## 7. 目录方向

这些是目标职责位置，不要求创建空目录，现有结构可以通过渐进重组实现。

~~~text
AlphaApollo/alphaapollo/
  reasoning/                  # runtime、planning、公开 verification
  workflows/                  # 推理方法组合与纯执行入口
  inputs/                     # 公开输入/证据和领域模型转换
  integrations/               # 执行能力适配

AlphaDiana/alphadiana/
  benchmarks/<benchmark>/     # source/tasks/splits/protocol/scoring
  harness/apollo/             # optional subject adapter
  scorer/                     # correctness/judge
  analysis/                   # metric/reducer/report
  measurement/                # judge measurement 等领域逻辑
  training/                   # 受控采样与 capture 公共入口

AlphaHebe/alphahebe/
  methods/ search/ control/   # 改进、决策和晋升
  data/                       # 选择/合成/curriculum，按需
  integrations/diana/         # 调用、绑定、授权反馈
  integrations/verl/          # 装配训练后端

AlphaCore/
  src/alphacore/
    identity.py
    training/
    data/                     # refs/manifest/integrity，可选 IO
    telemetry/                # 中性原始观测，按需
    generation/
  packages/alpha-verl-adapter/
  compatibility/             # 版本策略与精确验证组合
~~~


## 8. AlphaCore 的发行与公共 API

### 8.1 两个发行包

- alpha-core / alphacore：首版仅身份、公共训练 records、validation 和 wire codec；Python 下限建议沿用当前 >=3.10，基础包只依赖标准库。
- alpha-verl-adapter / alpha_verl_adapter：同仓独立发行的可选训练集成包，负责 Alpha 契约与固定官方 verl 之间的适配，使用独立训练环境。
- generation、data IO、telemetry 等按真实共享需求后续添加，SDK、Arrow、Torch 等重依赖不进入基础 records 的强制依赖。
- Core 及其 adapters 不导入 Apollo、Diana 或 Hebe；应用通过端口注入自己的执行、评分和采样实现。

### 8.2 首版训练契约

以下 API 是候选设计，首次抽取沿用现有 Hebe/Diana 共同字段与校验，尚未冻结为新版本。

| 类型 | 字段 |
|---|---|
| PolicyIdentity | weights_digest、tokenizer_digest、chat_template_digest |
| SamplingPlan | round_id、policy、task_ids、group_size、max_new_tokens、temperature、seed |
| TokenTurn | prompt_token_ids、response_token_ids、response_mask、behavior_log_probs |
| TrainingSample | round_id、task_id、sample_index、policy、turns、reward、success |
| TrainingBatch | plan、samples |

~~~python
from alphacore.identity import PolicyIdentity
from alphacore.training import SamplingPlan, TokenTurn, TrainingSample, TrainingBatch
from alphacore.training.validation import validate_for_algorithm
from alphacore.training.wire import decode_batch, encode_batch

batch = decode_batch(document)
validate_for_algorithm(batch, algorithm="grpo")
wire = encode_batch(batch, schema="alphahebe.training-batch.v2")
~~~

PolicyIdentity 保留完整 SHA-256 约束；模型名、短 fingerprint 不能替代权重/tokenizer/template 身份。batch 的 round、policy、task × sample_index 完整性与 token/mask/logprob 对齐条件保持。

reader 保留已有且经 fixture 覆盖的 v1/v2 行为；writer 首版显式写当前 v2。源码换归属不要求旧 schema 改名。第一轮不为方便添加 metadata 等默认字段：Hebe 的 SFT 数据摘要使用 asdict 等规范映射，空字段也可能改变 dataset identity。[E20]、[E10]

### 8.3 证据与模型发布

后续显式引入 TrainingBatchEnvelope，将 batch 关联到逐样本 capture 引用和采集 manifest。原始 Diana archive 不被静默裁剪；batch 摘要和 envelope 摘要使用各自版本化 profile。

~~~text
ContentRef:
  uri / sha256 / media_type / schema

TrainingBatchEnvelope:
  batch / capture_refs / collection_manifest

PublishedPolicy:
  step / publication_id / policy / live_generation_handle

CollectedBatch:
  envelope / publication_id

RolloutProvider.collect(PublishedPolicy) -> CollectedBatch
TrainingBackend.train(job, rollout=provider) -> TrainingReceipt
~~~

live handle 仅用于 worker 内注入，跨进程传可序列化 job/manifest。后端核对采样前后 live publication，Diana adapter 验证实际调用 attestation，receipt 保存 batch/envelope 与 checkpoint 的关联；比较调用者填写的字符串不足以证明模型身份。

### 8.4 Generation 与 verl 的边界

Generation 提取优先保持现有 GenerationRequest/GenerationResponse/GenerationBackend 的行为、batch 身份和顺序。[E21] Diana 的参数省略、partial evidence、retry/timeout 规则需逐项验证，不强制映射为一个万能请求对象。

alpha-verl-adapter 适合包含 batch/tensor conversion、配置资源、rollout 接合、publication/checkpoint 绑定与训练 receipt。官方 verl 继续提供 worker、训练引擎、原生 loss/advantage 和参数更新；不把官方源码复制成另一套框架。

当前 Apollo trainer 已有较完整自定义 fit()，因此薄适配层是目标，不是现状。[E22] 先检查固定上游版本的扩展点，再拆出必要 hooks；保留数值行为，不能仅搬整个 trainer 并长期复制上游。

Hebe 的训练计划、SFT selection、reward/objective 政策留 Hebe；Diana 继续负责训练采样与评分。SFT 输入是已选择的数据产物，GRPO 保留完整组，不混用筛选规则。

## 9. 第三方依赖与版本治理

AlphaCore 仓库管理共同兼容政策，alpha-core 基础包只声明自己实际需要的依赖。应用若直接使用某个库，仍声明直接依赖，不依赖 Core 偶然传递安装。

| 层次 | 用途 | 所有者 |
|---|---|---|
| pyproject 依赖声明 | 包直接依赖与支持范围 | 使用它的包 |
| shared constraints / sources manifest | 共同版本约束、源码 URL/commit、补丁归属 | Core 兼容维护者与消费者共同评审 |
| 完整 lock / 镜像 | 某具体环境的精确依赖与构建产物 | 该环境的维护者 |
| tested combinations | 实测应用提交、Core 版本、环境及证据 | 跨仓集成维护者 |

安装 alpha-core 不会自动应用仓库里的 constraints；安装脚本/CI 要显式消费一个固定版本的配置。constraints 不能化解互相矛盾的要求。版本范围、完整 lock、实际测试矩阵分别维护。

- 同一 Python 环境需要一个可兼容的依赖组合；隔离 worker 可以使用不同版本，但交换协议与产物需通过验证。
- GPU 栈将 verl、Torch、推理引擎、CUDA、Python、构建产物和镜像作为一个组合验收。
- 普通第三方包不复制进 Core；确需源码/补丁时，在对应 adapter/build 范围记录 upstream/fork commit、patch 摘要及维护归属。
- 不因统一目录而统一所有环境；Diana harness、Apollo Robotics/Bio 等领域环境保留自己的 lock。
- 迁出代码第一次被消费者使用时，就将 Core 的版本、精确来源、有效代码/资源摘要及实际 import 来源纳入运行身份，不能等到通用 manifest API 完成。

建议兼容元数据布局：

~~~text
compatibility/
  policy.toml
  sources.toml
  constraints/
    evaluation.txt
    training-verl.txt
  tested-combinations.toml

packages/alpha-verl-adapter/
  pyproject.toml
  environments/<profile>/     # 仅共同维护的训练环境
~~~

当前已有不同固定组合：Apollo 审阅基线的 verl gitlink 为 1876b06d0a3e4e71e06230be10af14492ca8a75b，Hebe 训练 pin 为 74cebc50d424d91a0de967291cf070907c05a47b；不能在代码搬迁中静默统一或升级。[E23]

Apollo 的 math-evolve 与 Hebe 的 evox-problems 还固定了不同 SkyDiscover 提交。先确定是否同环境运行，再验证共同版本或继续隔离；将依赖声明移入 Core 本身不会消除这一差异。[E24]、[E25]

## 10. 迁移顺序

| 阶段 | 交付 | 门槛 |
|---|---|---|
| B0 边界决策 | 本 RFC、唯一 owner、相关 issue/PR 与 schema 清单 | 解决会推翻接口的在途设计；不要求全仓 issue 清零 |
| B1 执行与评测接缝 | Diana Apollo adapter、显式公开输入、原始证据契约 | 固定任务的推理行为不变；不向推理泄漏 protected 输入 |
| B2 小型端到端试点 | 选一个文本 benchmark，迁 scoring/report 与必要 loader/reducer | 固定证据重放比较，合法/错误/无效/失败/缺失 usage 全覆盖；正式切换后一个评分 owner |
| B3 其他测量归属 | Hebe judge measurement → Diana；再逐个 Math/Bio/Robotics benchmark | protected split、环境/资源身份与度量政策保持；每个模块独立验收 |
| B4 公共数据机制 | 真实重复的 refs/manifest/IO → Core | 至少两个直接消费者；公共包无应用依赖；既有数据摘要不暗改 |
| B5 完整改进归属 | 训练/优化控制归 Hebe，backend adapter 归 Core | 完成 SFT/GRPO 数值、publication 与独立评测验收 |

Apollo 内嵌 alphahebe 与独立 Hebe 已有分叉，涉及共同运行的迁移先裁决唯一发行来源与 API 对齐，不能简单删除副本。按待迁组件收敛相关修复到各自 main，固定一组实际验证的提交与环境；无关业务开发继续，实验分支不必全部合并。

Core 基础 records/身份清单可以与 B0/B1 并行准备。B2 不必等待所有复杂 benchmark 迁完；B4 也不应为了“所有 dataset 统一”阻塞 B2。

B5 至少验证 SFT 确实更新权重且 checkpoint 可由 Diana 重载；GRPO 至少两轮采样/更新并使用新 publication；固定输入的 tensor/logprob/advantage 数值容差预先声明；完整组、mask、tokenizer/template、baseline 不变性和失败清理均需覆盖。训练内部诊断不替代 Diana 独立 promotion 评测。

必要修复先独立完成；搬迁、评分规则变更、版本升级分别评审。迁移期可以在固定证据上做一次性对照验收，但不长期维护两个权威 evaluator。优先使用已有执行证据比较新旧评分，避免模型随机性掩盖迁移差异。

## 11. 验收与回退

- Apollo base 可独立执行推理，不需要 Diana/Hebe/训练栈。
- Diana 在可选环境中评测 Apollo，也保留其他 harness；Apollo 不反向导入 Diana。
- 相同证据下，约定不变的评分、分母、coverage、错误分类与历史摘要保持。
- 在线 self-check、voting、test-time search 的行为没有被误删。
- public/private 字段和实际文件访问边界都有验证；held-out 数据不进入训练与 optimizer 上下文。
- 历史 schema 名可继续保留原前缀；新 schema 先升级 reader，再切 writer。
- 迁出代码立即进入新的执行身份计算：包括 Apollo、Diana、Core、benchmark、scorer/reducer、source revision、环境与模型身份。
- 包安装、资源加载和实际 import 来源从 checkout 外验证；不得靠修改 sys.path 掩盖依赖环。
- 回退固定整套运行组合；保留新产物，用对应 reader 读取，旧环境不重写未知格式。
- 未执行的 GPU/provider/容器检查列为未执行，不以 import smoke 代替端到端验收。

## 12. 文档与 issue 的分工

建议两者都用：

- 一份版本控制 Markdown RFC：解释边界、理由、替代方案、接口、迁移与验收。状态从 Proposed 到 Accepted，再由后续决策修订。
- 一个总 tracking issue：链接固定版本 RFC，记录 owner、阻塞工作、各仓子 issue、阶段验收。
- 各仓按可独立评审的迁移单元开子 issue 和 PR；每个 PR 指向相应子 issue 与 RFC 版本。
- 发布或合并 Proposed RFC 不自动批准实施；Accepted 需要明确决策记录。文档合并不关闭整个迁移 tracking issue。
- 不在四个仓库维护四份完整 RFC，也不把总 issue 做成一个巨型实现 PR。

Core 尚未创建，建议先将唯一 RFC 放在 Apollo 的 docs/design/alpha-system-boundaries.md，并在 Apollo 开总 tracking issue；Diana/Hebe 的子 issue 链接它。Core 建立后，如确需转移权威文档，明确一次迁移并保留原链接说明。

已有相关任务及其关系见第 14 节。总 tracking issue 协调本 RFC 的新增范围，复用现有实施任务；不重新分派或关闭这些任务。

## 13. 待确认决策

1. 是否接受上述“纯推理”定义：保留在线公开验证和 test-time search，移除正式评测与训练控制。
2. 与 Diana #124 已提出的小型 AIME 首轮交付对齐，确认精确任务与执行基线；不启动重复试点，也不预先认定现有两套实现等价。
3. 准备切换的 public API/CLI 是否允许 breaking change，以及保留期；不能在搬迁中隐式删除入口。
4. 哪组精确 commit/环境作为迁移基线；当前 main 组合不自动等于已有受支持运行组合。
5. 每个组件的维护者与子 issue。本文不预设人员分工或工期。


## 14. 相关工作与协调

以下状态为 2026-10-28 查询时的快照，实施前重新核对。已搜索三个仓库的 open/closed issue 与 PR，关键词包括 AlphaCore、measurement、evaluation、boundaries，并读取以下直接相关条目的正文。它们不因本 RFC 发布而自动被关闭、重新分派或视为已验收。

| 现有工作 | 状态 | 本 RFC 的关系 |
|---|---|---|
| [Apollo #611：共享基础设施与插件](https://github.com/tmlr-group/AlphaApollo/issues/611) | Open | 本 RFC 具体化四系统边界、包与依赖治理；#611 的 memory/context 首个能力里程碑继续由原任务跟踪。两个计划的实施优先级须协调，不默默替换既有承诺。 |
| [Diana #124：在 Diana 评测 Apollo 并迁移 evaluation](https://github.com/tmlr-group/AlphaDiana/issues/124) | Open | 直接复用为 B1/B2 工作流，已涵盖 ApolloAgent、公开输入、结果转换与小型 AIME 交付；不重复开同范围子 issue。 |
| [Apollo #608：main 代码质量与一致性](https://github.com/tmlr-group/AlphaApollo/issues/608) | Open | 将影响迁移接口的项列为模块前置条件；不把整个总任务关闭作为启动条件。 |
| [Apollo PR #620：workflow graph/plan/persistence](https://github.com/tmlr-group/AlphaApollo/pull/620) | Open | 正在调整执行与持久化归属，提取对应模块前对齐其最终 API。 |
| [Apollo PR #622：Pi sampling 与 compaction usage](https://github.com/tmlr-group/AlphaApollo/pull/622) | Open | 影响原始观测和失败 usage 的基线；避免迁移时丢失这些行为。 |
| [Apollo #619：agent-driven harness optimization](https://github.com/tmlr-group/AlphaApollo/issues/619) | Open | 保留 Fast/Middle/Slow 改进实验；其自适应 cheap evaluator 是版本化开发反馈，不得替换正式评测标准。 |
| [Diana PR #128：Direct VLA](https://github.com/tmlr-group/AlphaDiana/pull/128) | Open | Robotics 迁移复用其原生 benchmark/worker/scoring 方向；不要求该路径运行时导入 Apollo。 |
| [Hebe #11：measurement agent](https://github.com/tmlr-group/AlphaHebe/issues/11) | Open | judge/受保护数据与 measurement 的既有需求和验收来源。 |
| [Hebe PR #44：reference-free judges](https://github.com/tmlr-group/AlphaHebe/pull/44) | Merged | 物理迁移的实现基线；merge 不代表所有 live-model/consumer handoff 已完成。 |
| [Hebe #14：SFT/GRPO/GEPA/Meta-Harness baselines](https://github.com/tmlr-group/AlphaHebe/issues/14) | Open | 保持 Diana 采样所有权及已有 baseline 工作流，不要求为迁移先停止全部实验。 |
| [Hebe PR #43：native GRPO 数值与路由证据](https://github.com/tmlr-group/AlphaHebe/pull/43) | Merged | 训练 adapter 抽取须保留其限定支持范围、publication 和数值验收。 |

Hebe #11/#14 当前允许 evaluator-owned 实现以 Hebe 内 Diana plugin 的方式存在。因此，“正式评测逻辑物理迁入 Diana”是本 RFC 提议的新归属决策，并非认定现有实现违反原要求；在决策接受和迁移完成前，保留既有工作流与验收。

## 15. 代码证据与基线

只读审阅基线：
- Apollo b7d7644a37f0ff5abf43b062ac1a0321311287f7
- Diana 40d3c28f0f3f1265c904238a7a4f2404dce62c2a
- Hebe f427f772e7245112ba7f23817febc81e4a53929d

以下链接指向该基线，不代表远端最新状态。

[E01]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/workflows/scoring.py#L15
[E02]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/workflows/report.py#L15
[E03]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/workflows/run.py#L196
[E04]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/common/grader/declared.py#L14
[E05]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/reasoning/verification/base.py#L3
[E06]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/common/trajectory/metrics.py#L113
[E07]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/reasoning/robotics/evaluator.py#L132
[E08]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/integrations/diana/measurement/dataset.py#L1
[E09]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/integrations/diana/measurement/evaluation.py#L20
[E10]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/search/model/selection.py#L25
[E11]: https://github.com/tmlr-group/AlphaDiana/blob/40d3c28f0f3f1265c904238a7a4f2404dce62c2a/alphadiana/analysis/measurements.py#L25
[E12]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/learning/on_policy/reward_manager/episode.py#L27
[E13]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/data_preprocess/core.py#L152
[E14]: https://github.com/tmlr-group/AlphaDiana/blob/40d3c28f0f3f1265c904238a7a4f2404dce62c2a/alphadiana/benchmarks/base.py#L27
[E15]: https://github.com/tmlr-group/AlphaDiana/blob/40d3c28f0f3f1265c904238a7a4f2404dce62c2a/alphadiana/benchmarks/aime/benchmark.py#L30
[E16]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/data_preprocess/bio/perturbhd/evaluator.py#L18
[E17]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/data_preprocess/bio/target_scoring.py#L88
[E18]: https://github.com/tmlr-group/AlphaDiana/blob/40d3c28f0f3f1265c904238a7a4f2404dce62c2a/alphadiana/api.py#L81
[E19]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/integrations/diana/sampling.py#L66


[E20]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/search/model/sampling.py#L26
[E21]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/common/generation/base.py#L397
[E22]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/learning/on_policy/trainer.py#L16
[E23]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/integrations/apollo/pin.json#L2
[E24]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/pyproject.toml#L136
[E25]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/pyproject.toml#L19
