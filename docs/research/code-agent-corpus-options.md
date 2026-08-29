# Code-Agent 训练语料调研 · 选型文档

> **目的**:为 AlphaApollo 的 pretrain-from-scratch(0.5B、Qwen2.5 架构、本地多卡)选一个**代码预训练语料**,并顺带梳理后续 SFT / RL 阶段的语料。
> **状态**:调研稿(2026-07-14)。等你定 pretrain 语料后,我接入 Megatron 数据流水线(HF → 文本 → mmap → `main_pretrain`)。
> **结论先行**:纯 from-scratch pretrain 用 **Tier 1**;后续 SFT/RL(AA 已有的 verl 链路)用 Tier 2/3。

---

## 0. 先看清三件事

1. **我们要的是哪一阶段?** "训练一个 code agent" 实际是三段:
   - **Pretrain(本步)**:大规模代码文本 → 让模型学会"代码语言"。**纯 from scratch,随机初始化。**
   - **SFT(后续,AA verl `main_sft`)**:代码指令 → 让模型听指令写代码。
   - **RL(后续,AA verl PPO)**:agentic/工具调用 → 让模型当 agent。
   - 本文重点 **Pretrain 语料(Tier 1)**;Tier 2/3 列出供整体规划。

2. **0.5B 模型要多少数据(Chinchilla 标尺)?** 最优 ≈ **20× 参数量 = ~10B tokens**(代码 ~3 字符/token)。
   - 2.6 GB 代码 ≈ 0.9B tokens → 严重欠训练(只能当 pipeline 演示 / "小预训练"玩具)。
   - ~15 GB ≈ 5B tokens → 合理的小规模预训练。
   - ~30 GB ≈ 10B tokens → Chinchilla 最优(0.5B)。
   - 选型时要权衡:**下载量/预处理时间 vs 训练充分度**。

3. **数据怎么进 Megatron?** HF 数据集 → 抽成纯文本/jsonl → Megatron `tools/preprocess_data.py`(BPE tokenize → mmap `*.idx`/`*.bin`)→ `main_pretrain --data-path`。需要先跑一遍预处理。

---

## Tier 1 — 代码预训练语料(本步 from-scratch 用)

| 语料 | HF ID | 大小 | ≈tokens | 语言 | License | 适合 0.5B 本地? |
|---|---|---|---|---|---|---|
| **the-stack-smol** | `bigcode/the-stack-smol` | **2.6 GB** | ~0.9B | 30 语言(每语言 1 万样本) | 各仓 OSI 宽松(MIT/Apache/BSD…) | ⭐ **首选 demo**——小、专为小模型预训练(smol-course 用) |
| the-stack-smol-xl | `bigcode/the-stack-smol-xl` | ~较大(87 语言×1万) | ~几 B | 87 语言 | 同上 | 适中,比 smol 更接近充分训练 |
| the-stack-smol-xs | `bigcode/the-stack-smol-xs` | 极小(87 语言×100) | <0.1B | 87 语言 | 同上 | 仅 pipeline 冒烟用 |
| **github-code-clean (Python)** | `codeparrot/github-code-clean` | **~50 GB**(Python 子集) | ~15B | Python(或 32 语言 314GB) | 宽松 | ⭐ **首选认真训练**——接近 Chinchilla,但下载/预处理重 |
| github-code(原始) | `codeparrot/github-code` | ~1 TB | ~300B | 32 语言 | 宽松 | 太大,只能采样 |
| The Stack v2(完整) | `bigcode/the-stack-v2` | 67 TB 原始 / ~935 GB 清洗 | ~900B | 600+ 语言 | BigCode OpenRAIL | 太大,只能按语言采样 |
| StarCoder2 训练数据 | (= The Stack v2 + GitHub issues + RedPajama) | ~4.3T tokens | 4.3T | 多语言 | BigCode OpenRAIL | 同上,采样用 |

**Tier 1 取舍:**
- **快速 demo / 跑通流水线** → `the-stack-smol`(2.6GB,下得快、预处理快)。
- **认真的小预训练(接近充分)** → `github-code-clean` 的 Python 子集(~50GB)或 `the-stack-smol-xl`。
- **折中** → 从 `github-code-clean` 或 The Stack v2 **采样 ~10–15GB**(单语言,如 Python),~3–5B tokens,下载可控。

---

## Tier 2 — 代码指令 / SFT 语料(后续 AA `main_sft`)

| 语料 | HF ID | 规模 | 说明 |
|---|---|---|---|
| Magicoder-OSS-Instruct | `ise-uiuc/Magicoder-OSS-Instruct-75K` | 75K 条(~200MB) | GPT 从 OSS 代码片段合成的指令,低偏差高质量 |
| Magicoder-Evol-Instruct | `ise-uiuc/Magicoder-Evol-Instruct-110K` | 110K 条 | OSS-Instruct 上做 Evol 演化,更难更多样 |
| CommitPackFT | `bigcode/CommitPackFT` | ~2GB / ~20K 条 | 真实 git commit(message+diff),真实但需清洗 |

→ 这一层用于 pretrain 之后让模型"听指令写代码"。AA 的 verl SFT 链路已验证,换数据即可。

---

## Tier 3 — Agentic / RL 语料(后续 AA verl PPO;AA 本就是 agentic-RL 框架)

| 语料/项目 | 说明 |
|---|---|
| **SWE-Gym**(`SWE-Gym/SWE-Gym`) | 2,438 条真实 Python 任务实例(训练环境);SWE-Gym-Raw 有 64,689 个 GitHub issue。训练 SWE agent 的标准环境 |
| **CodeAct**(v2.1) | action-execution 框架,训 agent 边推理边执行代码 |
| **SWE-Playground** | 合成 SE 环境,训跨环境泛化的 agent |
| **verl-agent**(`langfengq/verl-agent`) | verl 的 agent-RL 扩展,**和 AA 同栈**,可直接借鉴接 AA 的 RL loop |
| DeepSWE(参考) | 用纯 RL(无 SFT)从 Qwen3-32B 训 SOTA coding agent——参考其配方 |

→ 这一层是 AA 的主战场(agentic reasoning + RL)。SFT 之后接 RL 时用。

---

## 推荐矩阵(按你的目标)

| 你的目标 | 推荐 Tier-1 语料 | 理由 |
|---|---|---|
| **先把 from-scratch 多卡流水线跑通**(数据是配角) | `the-stack-smol`(2.6GB) | 下载/预处理最快,够验证 Megatron 多卡 from-scratch |
| **认真训一个 0.5B 代码模型**(接近充分) | `github-code-clean` Python(~50GB)或采样 15GB | ~5–15B tokens,接近 Chinchilla |
| **折中**(既要能跑又要够训) | 从 The Stack v2 / github-code-clean **采样 ~10GB Python** | ~3B tokens,下载可控,训练有量 |

---

## 选定后的下一步(我执行)

1. `huggingface_hub` 下载选定语料(HF_ENDPOINT=hf-mirror,本盒子 huggingface.co 不可达)。
2. 抽成 Megatron 可吃的文本/jsonl(代码文件 → 文档)。
3. Megatron `tools/preprocess_data.py` tokenize 成 mmap(`*.idx`/`*.bin`),用 Qwen tokenizer。
4. `main_pretrain`(`--num-layers 24` + Qwen2.5-0.5B 架构 + 真 mmap 数据 + 多卡,无 `--load-hf`)from-scratch 预训练。
5. checkpoint_bridge → HF → alphaapollo-v3 验证。

---

**请选 Tier-1 语料**(或告诉我"采样 X GB 的 Python")。我建议:**先用 `the-stack-smol` 把多卡 from-scratch 流水线在本机跑通,再决定要不要上更大语料认真训。**

参考来源:
- [bigcode/the-stack-v2](https://huggingface.co/datasets/bigcode/the-stack-v2) · [StarCoder2 论文](https://arxiv.org/abs/2402.19173) · [StarCoder2 blog](https://huggingface.co/blog/starcoder2)
- [bigcode/the-stack-smol](https://huggingface.co/datasets/bigcode/the-stack-smol) · [smol-course](https://github.com/huggingface/smol-course)
- [codeparrot/github-code-clean](https://huggingface.co/datasets/codeparrot/github-code-clean) · [codeparrot/github-code](https://huggingface.co/datasets/codeparrot/github-code)
- [Magicoder 论文](https://arxiv.org/abs/2312.02120)
- [SWE-Gym](https://machinelearning.apple.com/research/training-software) · [verl-agent](https://github.com/langfengq/verl-agent) · [DeepSWE](https://www.together.ai/blog/deepswe)
