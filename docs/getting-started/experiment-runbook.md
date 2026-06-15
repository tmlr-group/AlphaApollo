---
id: experiment-runbook
title: 实验执行手册
description: 论文质量实验的完整执行指南，含多模型 OE pass@k 散点图实验和 RL validate 训练。
sidebar_position: 5
---

# 实验执行手册

本手册面向已完成 [quickstart-medical.md](./quickstart-medical.md) 的研究人员，覆盖两个互补的实验工作流：实验 1（多模型 OE pass@k × agentic 散点图）和实验 2（带 validate 循环的 RL 训练）。研究自然顺序为：先用实验 1 对现有 checkpoint 建立基线 → 用实验 2 训练 → 再用实验 1 对新 checkpoint 比较。基础环境 setup、HuggingFace 登录、索引构建等前置步骤请参见 quickstart-medical.md，本文档不重复这些内容。

---

## 实验 1：知识边界 × Agentic 能力散点图

### 实验概述

本实验衡量多个模型 checkpoint 的 OE pass@k（无工具时的知识边界）和 agentic 准确率（工具增强后的能力），在散点图上呈现两者关系。OE pass@k 越高，说明模型在不借助工具的情况下拥有更广泛的医学知识；agentic 准确率越高，说明模型能更有效地调用检索工具解决超出其知识范围的问题。

通常在两个时机运行本实验：一是训练前对 Instruct 基线和 Standard RL checkpoint 建立基线；二是训练后将新 checkpoint 加入比较，分析 RL 训练对知识边界和 agentic 能力的影响。

### 数据准备

两个数据集均需准备：OE pass@k 评测使用 medical-o1-verified，agentic eval 使用 MedXpertQA。

#### (A) medical-o1-verified（OE pass@k 评测数据集）

medical-o1-verified 是 HuatuoGPT-o1 的 40K 开放问答数据集，已是 open-ended 格式（无 MCQ 答案选项），无需格式转换，可直接用于 OE pass@k 评测。

```bash
# 下载并预处理 medical-o1-verified
python -m alphaapollo.data_preprocess.prepare_medical_o1 \
    --data_source FreedomIntelligence/medical-o1-verifiable-problem \
    --splits train \
    --local_dir data
# 期望输出: data/FreedomIntelligence/medical-o1-verifiable-problem/train.parquet
```

#### (B) MedXpertQA（agentic eval 数据集）

若已完成 quickstart Step 1，MedXpertQA 已下载，跳过此步。否则：

```bash
# 若尚未下载 MedXpertQA（已在 quickstart Step 1 完成则跳过）
python -m alphaapollo.data_preprocess.prepare_medical_medxpertqa \
    --data_source TsinghuaC3I/MedXpertQA \
    --local_dir data
# 期望输出: data/TsinghuaC3I/MedXpertQA/test.parquet
```

### 配置 models.yaml

models.yaml 定义参与比较的 checkpoint 列表及全局评测参数。以 `models_example.yaml` 为模板开始：

```bash
cp examples/configs/models_example.yaml experiments/my_models.yaml
```

编辑 `experiments/my_models.yaml`，将 checkpoint 路径替换为实际路径。以下示例展示了使用 medical-o1-verified 作为 OE 数据集的配置方式：

```yaml
global:
  n_samples: 64
  temperature: 0.6
  seed: 0
  ks: [1, 8, 16, 32, 64]
  # OE pass@k 使用 medical-o1-verified（衡量知识边界，天然 open-ended 格式）
  dataset_path: data/FreedomIntelligence/medical-o1-verifiable-problem/train.parquet
  oe_base_config: examples/configs/test_medical_oe_passk.yaml
  # Agentic eval 使用 MedXpertQA（衡量工具增强能力）
  agentic_base_config: examples/configs/test_medical.yaml

models:
  - label: "Instruct Baseline"
    path: checkpoints/instruct/

  - label: "Standard RL step-1000"
    path: checkpoints/rl_step1000/

  - label: "Med-Agent-R1"
    path: checkpoints/med_agent_r1/
```

`global.dataset_path` 控制 OE eval 数据集；agentic eval 固定使用 `agentic_base_config` 中配置的数据集（默认 MedXpertQA）。`global` 块设置全局默认值，每个模型的 `overrides` 字段可覆盖单个模型的参数（例如减少 `n_samples` 做快速验证）。

若希望 OE eval 也使用 MedXpertQA（需先转换为 open-ended 格式，参见 quickstart "Evaluation modes" 节），将 `dataset_path` 改为 `data/MedXpertQA-Text/test_oe.parquet`。

:::note
OE pass@k eval 要求数据集为 open-ended 格式（无 MCQ 答案选项）。medical-o1-verified 天然是 open-ended 格式，直接可用。MedXpertQA 若用于 OE eval，需先执行 MCQ→OE 格式转换，参见 quickstart-medical.md "Evaluation modes" 节。
:::

### 运行多模型评测

以下命令顺序执行所有模型的 OE pass@k + agentic eval，每个模型约需 30-60 分钟（取决于 GPU 数量和 n_samples）：

```bash
# 运行所有模型的 OE pass@k + agentic eval（顺序执行，每模型约 30-60 分钟）
python run_multi_model_exp.py \
    --config experiments/my_models.yaml \
    --eval-type both \
    --output-dir experiments/run-$(date +%Y-%m-%d)
# 期望输出: experiments/run-YYYY-MM-DD/ 目录下每个模型两个 JSON 文件
```

`--eval-type` 选项：
- `both`（默认）：同时运行 OE pass@k 和 agentic eval
- `oe`：仅运行 OE pass@k eval
- `agentic`：仅运行 agentic eval

**断点续跑：** 若任意模型的输出 JSON 文件已存在，该模型自动跳过。将新 checkpoint 追加到 `models` 列表后重新运行，只补跑新模型，已有模型不会重复执行。

预期输出目录结构：

```
experiments/run-2026-03-24/
├── Instruct_Baseline_oe.json
├── Instruct_Baseline_agentic.json
├── Standard_RL_step-1000_oe.json
├── Standard_RL_step-1000_agentic.json
├── Med-Agent-R1_oe.json
└── Med-Agent-R1_agentic.json
```

每个 `_oe.json` 包含：
- `pass_at_k`：`{"1": ..., "8": ..., "16": ..., "32": ..., "64": ...}`（各 k 值下的 pass 比率）
- `n_questions`：评测问题数量
- `manifest`：可复现性字段（temperature / n_samples / seed / dataset / prompt_template）

每个 `_agentic.json` 包含：
- `agentic_accuracy`：0-1 浮点，表示问题通过率
- `n_questions`：评测问题数量
- `manifest`：同上

### 生成散点图

所有模型评测完成后，生成散点图：

```bash
python scatter_plot.py \
    --exp-dir experiments/run-$(date +%Y-%m-%d) \
    --models-config experiments/my_models.yaml \
    --oe-k 64
# 期望输出: experiments/run-YYYY-MM-DD/scatter.png（600 DPI）和 scatter.pdf（矢量）
```

散点图轴含义：
- **X 轴**：OE pass@`k`（`--oe-k` 指定 k 值，默认 64）— 衡量模型在无工具情况下的知识边界
- **Y 轴**：Agentic 准确率 — 衡量模型使用工具后在 MedXpertQA 上的准确率

scatter_plot.py 还会验证所有模型的 manifest 字段（temperature / n_samples / seed / dataset_path / dataset_version_hash / prompt_template）完全一致；若不一致则抛出 `ManifestMismatchError` 并拒绝生成图，防止混用不同评测条件的结果。

:::warning
若遇到 `ManifestMismatchError`，说明不同模型使用了不同的评测参数。检查 `models.yaml` 中各模型的 `overrides` 是否修改了 temperature / n_samples / seed，确保所有模型使用相同设置后删除对应 JSON 文件并重新运行。
:::

---

## 实验 2：RL 训练与 Validate 循环

### 实验概述

本实验使用带 validate 循环的 RL 训练，验证 Med-Agent-R1 假设：agentic RL + 医疗工具可突破模型知识边界。训练期间 validate 循环自动监控知识边界（OE pass@k）和 agentic 能力，无需手动触发评测。本实验的完整前置步骤（conda 环境、索引构建）已在 quickstart-medical.md Steps 1-2 中覆盖。

### 训练数据准备

若已完成 quickstart Steps 1-2，MedQA 训练数据和 MedXpertQA agentic eval 数据已就绪。还需额外准备 OE validate 数据集（训练期间 OE eval 使用的 open-ended 格式数据）。

**选项 A：将 MedXpertQA 转换为 OE 格式（推荐，保持训练和 eval 数据集一致）**

```bash
# 若使用 MedXpertQA 作为 OE validate 数据集（需转换为 open-ended 格式）
python -m alphaapollo.data_preprocess.convert_mcq_to_open_ended \
    --input_parquet data/MedXpertQA-Text/test.parquet \
    --output_parquet data/medical/test_oe.parquet
# 期望输出: data/medical/test_oe.parquet（去除 MCQ 选项的纯开放问答格式）
```

**选项 B：使用 medical-o1-verified 作为 OE validate 数据集（无需格式转换）**

```bash
# 或使用 medical-o1-verified 作为 OE validate 数据集（无需格式转换，天然 open-ended）
# 先下载（若已完成实验 1 数据准备则跳过）:
python -m alphaapollo.data_preprocess.prepare_medical_o1 \
    --data_source FreedomIntelligence/medical-o1-verifiable-problem \
    --splits train \
    --local_dir data
# 在启动命令中 override: data.oe_val_files=data/FreedomIntelligence/medical-o1-verifiable-problem/train.parquet
```

### 启动 RL 训练

以下命令启动带 validate 循环的 RL 训练。必须通过命令行 override 设置两个路径参数：

```bash
python3 -m alphaapollo.workflows.rl --config examples/configs/rl_medical_tool.yaml \
    actor_rollout_ref.model.path=/path/to/your/base_model \
    data.train_files=data/MedQA-USMLE-4-options/train.parquet \
    data.val_files=data/MedXpertQA-Text/test.parquet \
    data.oe_val_files=data/medical/test_oe.parquet \
    env.medical_training.vllm.model=your-judge-model-name
# 期望: 训练启动，step 100 触发 agentic eval，step 200 触发 OE eval
# wandb scalars: oe/pass_at_1, oe/pass_at_4（OE eval）; val/*/test_score（agentic eval）
```

两个必须 override 的参数：

| 参数 | 说明 |
|------|------|
| `actor_rollout_ref.model.path` | 基础模型路径（HuggingFace 格式或本地 checkpoint） |
| `env.medical_training.vllm.model` | LLM judge 模型名称，用于 OE 语义等价评测（需提前在 `localhost:8000` 启动 vLLM serving） |

其他超参数（batch size、learning rate、FSDP 设置等）已在 `rl_medical_tool.yaml` 中预配置，无需修改。

### Validate 循环说明

`rl_medical_tool.yaml` 已预配置 validate 循环参数（来源于 `runner.overrides` 列表）：

```
trainer.oe_freq=200          # 每 200 步运行一次 OE pass@k eval（single-turn no-tool）
trainer.test_freq=100        # 每 100 步运行一次 agentic tool eval
trainer.validate_log_path=data/medical/eval_outputs/validate_log.csv
data.oe_val_files=data/medical/test_oe.parquet
```

各参数含义：

- `oe_freq`：OE eval 触发频率（独立于 `test_freq`）；设为 `-1` 则禁用 OE eval
- `test_freq`：agentic eval 触发频率；两者可独立配置（例如 `test_freq=100, oe_freq=200` 表示 agentic eval 跑得更频繁）
- `validate_log_path`：所有 validate 指标追加写入本地 CSV，作为 wandb 不可用时的备份
- `data.oe_val_files`：OE-format parquet 路径（无 MCQ 答案选项），在 `data.oe_val_files` 缺失时 OE eval 自动跳过

### 训练监控

在 wandb 项目 `alphaapollo_medical` 中关注以下指标：

| Scalar | 含义 | 期望趋势 |
|--------|------|---------|
| `oe/pass_at_1` | OE 知识边界 — k=1 准确率 | 随训练上升 |
| `oe/pass_at_4` | OE 知识边界 — k=4 准确率（更高上限） | 随训练上升 |
| `val/*/test_score` | Agentic tool eval 准确率 | 随训练上升 |

本地 CSV 备份路径：`data/medical/eval_outputs/validate_log.csv`（每次 validate 追加一行，包含 step、所有 scalar 值和时间戳）。

### 对已有 Checkpoint 执行单次 Validate

`test_medical_validate.yaml` 设置 `val_only=True + test_freq=1 + oe_freq=1`，触发一次 agentic + OE eval 后退出，无任何训练步骤。用于对训练好的 checkpoint 做独立评测：

```bash
python3 -m alphaapollo.workflows.rl --config examples/configs/test_medical_validate.yaml \
    actor_rollout_ref.model.path=/path/to/your/checkpoint \
    env.medical_training.vllm.model=your-judge-model-name
# 期望: 运行一次 agentic eval + 一次 OE pass@k eval，打印指标后退出
# 输出: 指标写入 console、wandb（项目 alphaapollo_medical）和 validate_log.csv
```

---

## 完整实验周期

实验 1 和实验 2 组合构成一个完整的研究周期：

| 阶段 | 操作 | 命令/工具 |
|------|------|-----------|
| 1. 建立基线 | 对 Instruct / Standard RL checkpoint 运行实验 1 | `run_multi_model_exp.py` |
| 2. RL 训练 | 运行实验 2，训练期间自动 validate | `alphaapollo.workflows.rl` |
| 3. 评测新 checkpoint | 将训练好的 checkpoint 加入 models.yaml，再次运行实验 1 | `run_multi_model_exp.py` |
| 4. 生成论文图表 | 对包含全部模型的实验目录运行 scatter_plot.py | `scatter_plot.py` |

**步骤 3 的断点续跑：** 将新训练的 checkpoint 追加到 `models.yaml` 的 `models` 列表，已有模型的 JSON 文件自动跳过，只补跑新模型。例如将 `Med-Agent-R1` 追加到已有基线模型之后，重新运行 `run_multi_model_exp.py` 即可，不需要对 Instruct Baseline 和 Standard RL 重新评测。

---

## 参考

| 文件 | 用途 |
|------|------|
| `examples/configs/models_example.yaml` | models.yaml 配置模板（`--help` 注释说明所有字段） |
| `examples/configs/rl_medical_tool.yaml` | RL 训练配置（含预配置的 validate 循环参数） |
| `examples/configs/test_medical_validate.yaml` | 单次 validate 配置（`val_only=True + test_freq=1 + oe_freq=1`） |
| `examples/configs/test_medical_oe_passk.yaml` | OE pass@k 单次评测配置（single-turn no-tool，`n_samples=64`） |
| `run_multi_model_exp.py` | 多模型批量评测入口（`--help` 查看全部参数） |
| `scatter_plot.py` | 散点图生成入口（`--help` 查看全部参数） |
| `docs/getting-started/quickstart-medical.md` | 基础环境 setup、索引构建、v2.0 完整流程（前置步骤） |
