# Med-Agent-R1：基于Agentic RL突破医疗领域知识边界

## 实验计划 v3

---

## 一、核心思路

**问题**：Yue et al. (2025) 证明当前 RLVR 无法拓展 LLM 的推理/知识边界——RL 只是将输出分布偏向高奖励路径，而非发现新推理模式。论文呼吁探索 multi-turn agent-environment interaction 突破此限制。

**我们的假设**：通过 agentic reasoning 中的 multi-turn 工具交互（检索医学文献、查询药物数据库、检索临床指南），模型可以在 RL 训练过程中从环境反馈中获取 base model 不具备的新知识，真正突破知识边界。

**关键定位**：
- 纯 RL 工作，从开源 Instruct 模型出发（Qwen2.5-7B-Instruct），不做 SFT
- 医疗领域 × 多工具 agentic RL × 知识边界拓展的量化论证
- 投稿截止：**2025年5月7日**（~7周）

---

## 二、评测方案

### 2.1 MCQ 上的 pass@k 为什么行不通

Yue et al. 用 pass@k (large k) 度量知识边界，但他们用的是数学题（开放式答案，答案空间无穷）。MCQ 的答案空间有限（4-10个选项），pass@64 在 4 选项下随机猜也有 1-(0.75)^64 ≈ 100%，**完全无法区分知识边界**。因此不能直接搬用。

### 2.2 我们的双轨评测设计

| 评测轨道 | 格式 | 指标 | 目的 |
|---------|------|------|------|
| **Track A：MCQ Accuracy** | 原始选择题 | pass@1 accuracy | 与 existing work 直接可比 |
| **Track B：Open-Ended pass@k** | 去掉选项的开放式问题 | pass@k (k=1,8,16,32,64) | **知识边界分析（核心论证）** |

**Track B 的构造方法**：从 MedXpertQA-Text 和 MedQA 的困难题中，用 GPT-4o 去掉选项转为开放式问题（HuatuoGPT-o1 已验证此流程可行）。验证方式：exact match + 医学别名映射（同义词表）。答案空间从 4-10 个选项变为无穷个医学实体，pass@k 才有意义。

### 2.3 具体 Benchmark

**主力 Benchmark：**

| Benchmark | Track A (MCQ) | Track B (Open-Ended) | 说明 |
|-----------|:---:|:---:|------|
| **MedXpertQA-Text** | ✓ | ✓ (转换后) | ICML 2025，最难，17专科，已做 data synthesis 防泄露 |
| **MedAgentsBench-Hard** | ✓ | ✓ (转换后) | 专为 agent 设计的困难题，GPT-4o ~32% |
| **MedQA (USMLE)** | ✓ | ✓ (转换后) | 经典 benchmark，便于对比 HuatuoGPT-o1 等 |

**辅助 Benchmark（仅 Track A，时间允许时补充）：**
- MMLU-Pro (Health/Biology)
- PubMedQA
- MedMCQA

---

## 三、训练方案（纯 RL）

### 3.1 Base Model

| 模型 | 角色 |
|------|------|
| **Qwen2.5-7B-Instruct** | 主实验（Search-R1 已验证可行） |
| **Qwen2.5-3B-Instruct** | Scaling 对比 |
| **Qwen2.5-14B-Instruct** | 可选，算力允许时 |

### 3.2 RL 训练数据

| 数据集 | 数据量 | 说明 |
|--------|--------|------|
| medical-o1-verifiable-problem (HuatuoGPT-o1) | 40K | 已筛选的开放式可验证问题 |
| MedQA train + MedMCQA train (难题筛选后) | ~15-20K | 小模型答错的题，转开放式 |
| **合计** | **~55-60K** | 每题有 ground truth，可做 verifiable reward |

### 3.3 Reward

```
R = 1.0  if final_answer matches ground_truth
    0.0  if wrong
   -0.1  if format invalid
```

纯 outcome-based，不加过程奖励。Retrieved token 在 RL loss 中做 masking。

### 3.4 工具交互格式

```
<think>患者持续蛋白尿+高血压，考虑肾病综合征...</think>
<search>nephrotic syndrome diagnostic criteria proteinuria</search>
<information>[PubMed检索结果，RL loss中被mask]</information>
<think>根据检索结果，蛋白尿>3.5g/day是标准之一...</think>
<answer>IgA Nephropathy</answer>
```

---

## 四、工具设计

三类工具，全部离线部署：

| 工具 | 知识源 | 输入→输出 |
|------|--------|----------|
| **MedLit Retriever** | PubMed 摘要（~2000万篇） | 自然语言查询 → Top-5 文献标题+摘要 |
| **Drug KB** | DrugBank 开放数据离线快照 | 药物名/查询 → 相互作用、适应症、禁忌症、剂量 |
| **Guideline Retriever** | StatPearls（开放获取） | 疾病/症状 → 诊断标准、治疗方案片段 |

检索引擎：BM25 + 密集检索（BGE-M3 或 MedCPT）。模型最多 5 轮工具调用。

---

## 五、实验设计

### Experiment 1：主实验——知识边界拓展论证

四个对比组，**在同一个 base model (Qwen2.5-7B-Instruct) 上**：

| 方法 | 描述 |
|------|------|
| **Instruct Baseline** | 原始 Qwen2.5-7B-Instruct，无 RL，无工具 |
| **Standard RL** | 纯推理 RL（GRPO），无工具调用 |
| **RAG Baseline** | 推理时加检索，但无 RL 训练（prompt-based tool use） |
| **Med-Agent-R1** | 有工具的 Agentic RL（我们的方法） |

**Track A (MCQ accuracy) 预期结果：**

| 方法 | MedXpertQA | MedAgentsBench-Hard | MedQA |
|------|-----------|-------------------|-------|
| Instruct Baseline | 低 | 低 | 中 |
| Standard RL | 有提升 | 有提升 | 有提升 |
| RAG Baseline | 有提升 | 有提升 | 有提升 |
| **Med-Agent-R1** | **最高** | **最高** | **最高** |

**Track B (Open-Ended pass@k) 预期结果——这是核心图表：**

```
pass@k
  ^
  |        Med-Agent-R1 ──────── (超过 Instruct 上界!)
  |       /
  |      / Instruct Baseline ──── (k大时的上界)
  |     / /
  |    / /  Standard RL ────────── (≈ Instruct 上界，不超过)
  |   / /  /
  |  ///  /  RAG Baseline ──────── (介于两者之间)
  | ///  /
  |///  /
  └──────────────────────> k
    1  8  16  32  64
```

**核心论证**：Standard RL 的 pass@64 不超过 Instruct Baseline（复现 Yue et al. 在医疗领域的发现）；Med-Agent-R1 的 pass@64 **超过** Instruct Baseline（证明 agentic RL 通过工具引入了新知识，真正拓展了知识边界）。

### Experiment 2：模型内部知识 vs Agentic Reasoning 能力

**目的**：解耦"内部知识"和"工具使用能力"对最终性能的贡献。

#### Step 1：划分 In-scope / Out-of-scope 题目

在 Open-Ended 评测集上，对 Instruct Baseline 做 pass@64：
- **In-scope**：64 次采样中至少答对 1 次 → 模型内部知识能覆盖
- **Out-of-scope**：64 次全错 → 超出模型知识边界

（开放式答案空间下，64次全错意味着模型确实不具备该知识，而非运气问题。）

#### Step 2：分组对比

| 题目类型 | Instruct pass@1 | Standard RL pass@1 | Med-Agent-R1 pass@1 |
|---------|:-:|:-:|:-:|
| In-scope | A | B (≥A) | C (≥B) |
| **Out-of-scope** | **~0** | **~0** | **D > 0 ✓** |

**D > 0 是论文的核心卖点**：Standard RL 在 out-of-scope 上仍然 ≈ 0（RL 不引入新知识），而 Med-Agent-R1 通过工具获取了模型原本不具备的知识。

#### Step 3：工具使用策略分析

| 分析维度 | 预期发现 |
|---------|---------|
| In-scope 题目的工具调用频率 | 较低（模型学会在已知领域依赖内部推理） |
| Out-of-scope 题目的工具调用频率 | 较高（模型学会在未知领域主动检索） |
| 工具使用效率 = 用工具后答对数 / 用工具总数 | 大模型 > 小模型（更好的知识底座 → 更好地利用检索结果） |

#### Step 4：跨模型规模分析

对 3B / 7B / 14B 分别执行 Step 1-3，观察：
- 模型越大 → out-of-scope 题目比例越低（知识范围更广）
- 但即使小模型，agentic RL 也能在 out-of-scope 上实现 D > 0
- 大模型的工具使用效率更高

### Experiment 3：Ablation Study

| 变体 | 目的 |
|------|------|
| 仅 MedLit Retriever | 文献检索的独立贡献 |
| 仅 Drug KB | 药物知识库的独立贡献 |
| 仅 Guideline Retriever | 指南检索的独立贡献 |
| 全部三个工具 | 组合效应 |
| 最大检索轮次 1 / 3 / 5 | 交互深度分析 |
| GRPO vs PPO | RL 算法对比 |

---

## 六、时间线

| 周 | 日期 | 任务 | 产出 |
|:--:|------|------|------|
| **1** | 3/17-3/23 | 环境搭建 + 数据准备 + 知识库索引 + Open-Ended 评测集构造 | PubMed/DrugBank/StatPearls 索引；GPT-4o 转换 MCQ→Open-Ended + 别名表 |
| **2** | 3/24-3/30 | 工具 API + veRL 框架适配 + Knowledge Probing（各模型 no-tool pass@64） | 三工具可用；In/Out-scope 划分完成 |
| **3** | 3/31-4/6 | Agentic RL 主训练（7B）+ Standard RL 对照 | Med-Agent-R1-7B v1 + Standard-RL-7B |
| **4** | 4/7-4/13 | 调优 + 3B 训练 + RAG baseline | 所有模型变体完成 |
| **5** | 4/14-4/20 | 全面评测（Track A + Track B）+ In/Out-scope 分析 | 主实验 + Exp 2 结果 |
| **6** | 4/21-4/27 | Ablation + 工具策略分析 + 14B（如有算力） | 全部实验结果 |
| **7** | 4/28-5/7 | 论文撰写 + 投稿 | 最终版 |

---

## 七、算力估算

| 环节 | GPU 需求 |
|------|---------|
| 知识库构建 | 1-2 天 × 单卡 |
| Knowledge Probing (pass@64, 多模型) | 3-4 天 × 8×A100 |
| Agentic RL (7B 主实验) | 3-5 天 × 8×A100 |
| Standard RL 对照 (7B) | 2-3 天 × 8×A100 |
| Agentic RL (3B) | 1-2 天 × 8×A100 |
| 全面评测 (Track A + B, pass@k) | 4-5 天 × 8×A100 |
| Ablation | 3-5 天 × 8×A100 |
| **合计** | **~20-25 天 × 8×A100** |

---

## 八、预期贡献

1. **理论**：首次在医疗领域用 open-ended pass@k 量化证明 agentic RL 突破了 instruct model 的知识边界
2. **方法**：Med-Agent-R1——纯 RL、多工具的医疗 agentic reasoning 框架
3. **分析**：In-scope / Out-of-scope 分解揭示 "工具使用真正引入了新知识" 而非 "重新组织已有知识"
4. **实证**：MedXpertQA、MedAgentsBench-Hard 等高难度 benchmark 上的全面评测

---

## 九、相关工作定位

| 工作 | 关键区别 |
|------|---------|
| Search-R1 (2025) | 通用 QA + 单工具，不做知识边界论证 |
| HuatuoGPT-o1 (2024) | 医疗 RL 但无工具，且 SFT+RL 两阶段 |
| ARTIST (2025) | 数学领域 agentic RL + code interpreter |
| Baichuan-M2/M3 | 医疗 RL + patient simulator 环境，非知识工具，不开放复现 |
| **Med-Agent-R1 (Ours)** | **纯 RL + 多知识工具 + open-ended pass@k 知识边界论证 + in/out-scope 分析** |

---

## 备注

### A. Baichuan 系 Benchmark 不适合做主力的原因

**HealthBench / HealthBench-Hard (OpenAI)**：Rubric-based + LLM-as-judge 评测。虽然很难（Hard top score ~32%），但 rubric 打分无法做 pass@k 分析（无法二值判定 "solved or not"），且偏重交流质量/安全性维度。评测成本也高（pass@k=64 需评 64×5000 次 LLM judge）。可作为辅助 benchmark 展示对话质量提升。

**SCAN-bench (Baichuan-M3)**：尚未开源，且是 patient simulator 交互型，与我们的检索/查询工具框架定位不同。

**LiveMedBench (2026.02)**：持续更新防污染，很新很难（top 39.2%），但同样 rubric-based。投稿时太新 reviewer 可能不熟。其 open-book vs closed-book 实验发现加入检索可普遍提升性能，支持我们的 motivation。

**Medmarks v0.1 (Sophont)**：用 win-rate 评测，不适合 pass@k。

总结：这些 benchmark 的共同问题是 **rubric-based / LLM-as-judge 评测方式不支持 pass@k 知识边界分析**。我们的双轨方案（MCQ accuracy + Open-Ended pass@k）兼顾了可比性和论证力度。

### B. Open-Ended 评测集构造的关键细节

1. 从 MedXpertQA-Text（2010题）+ MedQA（1273题）中选取困难题（Instruct baseline accuracy < 50% 的题目）
2. 用 GPT-4o 去掉选项，保留题干和临床信息，转为开放式问题
3. 构建医学别名映射表（如 IgA Nephropathy = Berger's Disease = IgA 肾病），用于 exact match 验证
4. 人工抽检 ~200 题确保转换质量
5. 预计最终 Open-Ended Eval Set 规模：~1500-2000 题

### C. 风险应对

| 风险 | 应对 |
|------|------|
| 纯 RL 训练不稳定 | GRPO + retrieved token masking + Instruct 模型已有格式遵循能力 |
| 模型不主动调用工具 | System prompt 示范工具格式（不算 SFT） |
| Open-Ended 验证的别名覆盖不足 | 用 LLM-as-judge 做 fuzzy match 兜底 + 人工抽检 |
| 7周时间紧 | 优先：7B 主实验 + Standard RL 对照 + In/Out-scope 分析（核心故事线） |
