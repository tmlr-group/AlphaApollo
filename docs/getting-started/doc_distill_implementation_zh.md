# Doc-Distill Pipeline 实现说明

## 一、概览

Doc-Distill（Document Distillation）是在标准 GRPO Agentic RL 基础上叠加的训练目标，将 Agentic RAG 轨迹中召回的文档 **dᵢ** 转化为 token 级别的密集 KL 训练信号。

**总损失函数：**

```
L = L_GRPO + λ · Σᵢ R · KL( πθ(rᵢ₊₁ | with dᵢ) ‖ πθ(rᵢ₊₁ | without dᵢ) )
```

其中 teacher 和 student 是**同一个模型 πθ**，唯一区别是 student 在 attention mask 中将 dᵢ token 位置置零。

---

## 二、新增文件清单

| 文件路径 | 作用 |
|---|---|
| `alphaapollo/core/reward_manager/doc_distill_builder.py` | 从 rollout batch 构建 teacher/student context pair |
| `alphaapollo/core/reward_manager/doc_distill_reward_manager.py` | 包装 EpisodeRewardManager，副作用注入 doc_distill_tensors |
| `alphaapollo/core/generation/verl/workers/actor/doc_distill_dp_actor.py` | 扩展 DataParallelPPOActor，加入 KL backward pass |
| `alphaapollo/core/generation/verl/trainer/main_doc_distill_ppo.py` | 独立训练入口，完全隔离于 GRPO/FM pipeline |
| `examples/configs/rl_medical_doc_distill.yaml` | 医疗场景实验配置模板 |

**修改文件：**

| 文件路径 | 改动 |
|---|---|
| `alphaapollo/core/generation/verl/trainer/config/ppo_trainer.yaml` | 新增 `doc_distill_weight` 和 `doc_distill_max_seq_len` 两个 config key（默认值不影响其他 pipeline） |

---

## 三、各文件详细说明

### 3.1 `doc_distill_builder.py` — 构建 teacher/student 对

**职责：** 在 reward 计算阶段（非 GPU，纯 CPU），从 rollout batch 中构建每个检索步骤的 teacher/student context pair，输出标准化 tensor 字典。

**输入：** `gather_rollout_data()` 之后、reward manager 运行之后的 `DataProto` batch。

**关键设计决策：**

#### dᵢ span 的定位方式

不依赖重新 tokenize 工具返回文本，而使用**长度算术**：

```
valid_prompt_len(step i+1) = valid_prompt_len(step i) + valid_resp_len(step i) + len(dᵢ)
```

因此：

```
len(dᵢ) = valid_prompt_len(i+1) - valid_prompt_len(i) - valid_resp_len(i)
```

由于 prompt 是 left-padded，dᵢ 必然占据 step i+1 prompt 有效 token 的**最后 `len(dᵢ)` 个位置**。这种方式鲁棒，不受 chat template / special token 差异影响。

#### 轨迹配对逻辑

以 `(traj_uid, step_idx)` 为 key 对 batch 行进行分组和排序，找到所有满足条件的 `(step i → step i+1)` 对：
- step i：`tool_calling_flags[i] = 1`（有工具调用）
- step i+1：与 step i 属于同一 `traj_uid`，且 `step_idx = step_i_idx + 1`

#### 输出 tensor schema

```
input_ids:         (n_pairs, max_seq_len)  teacher 和 student 共用同一份 input_ids
teacher_attn_mask: (n_pairs, max_seq_len)  完整有效 token 全为 1
student_attn_mask: (n_pairs, max_seq_len)  与 teacher 相同，但 dᵢ token 位置为 0
target_mask:       (n_pairs, max_seq_len)  1 仅在 rᵢ₊₁ 的 response token 位置
rewards:           (n_pairs,)               轨迹 outcome reward R（来自 episode_rewards）
```

所有 tensor 均为 CPU，在 actor worker 中再移至 GPU。

---

### 3.2 `doc_distill_reward_manager.py` — Reward Manager 包装

**职责：** 包装 `EpisodeRewardManager`，在 reward 计算完成后以**副作用**方式将 doc_distill_tensors 注入 `batch.meta_info`。

**工作机制：**
1. 调用 `self._rm(data)` 完成标准 RL reward 计算（此时 `episode_rewards` 已写入 batch）
2. 若 `doc_distill_weight > 0`，调用 `build_doc_distill_batch()` 构建 tensor pair
3. 将结果写入 `data.meta_info["doc_distill_tensors"]` 和 `data.meta_info["doc_distill_weight"]`

**关键约束：** `reward_model.launch_reward_fn_async` 必须为 `False`。异步 reward path 会序列化 batch，meta_info 的副作用修改会丢失。`main_doc_distill_ppo.py` 启动时会做前置校验。

---

### 3.3 `doc_distill_dp_actor.py` — Actor 扩展

**职责：** 继承 `DataParallelPPOActor`，覆写 `update_policy()`，在 RL micro-batch 循环结束后插入 Doc-Distill KL backward pass。

**`update_policy()` 执行流程：**

```
1. 提取 doc_distill_tensors（在 select() 裁剪 meta_info 之前）
2. RL mini-batch 循环（与 base actor 完全一致）
   └─ 每个 micro-batch: forward → compute_policy_loss → loss.backward()
3. Doc-Distill KL pass（每个 mini-batch 执行一次）
   └─ _compute_doc_distill_loss() → 梯度累积进 .grad
4. _optimizer_step()（统一 apply RL + KL 梯度）
```

**KL loss 计算（`_compute_doc_distill_loss`）：**

采用 micro-batching（默认 2 pairs/chunk）避免 OOM：

```python
# Per chunk:
with torch.no_grad():
    teacher_logits = actor_module(input_ids, teacher_attn_mask).logits.detach()  # stop-grad

student_logits = actor_module(input_ids, student_attn_mask).logits  # grad flows here only

# KL(teacher || student) at target positions
kl_per_position = Σ_v  p_teacher_v · (log p_teacher_v - log p_student_v)

# Reward weighting
weighted_kl = R · kl_per_position · target_mask

# Backward (normalised by total target token count)
scaled = λ · weighted_kl.sum() / total_targets
scaled.backward()  # gradients accumulate, no zero_grad between chunks
```

**为什么必须 stop-gradient teacher：**

KL(p_teacher ‖ p_student) 关于 θ 的梯度包含两部分：
1. **student 部分**（期望的）：`-p_teacher · ∂log_p_student/∂θ` → 把 student 推向 teacher
2. **teacher 部分**（有害的）：`∂p_teacher/∂θ · log(p_teacher/p_student)` → 把 teacher 推离 student，扩大 KL，与目标对抗

通过 `torch.no_grad()` + `.detach()` 截断 teacher 梯度，只保留第 1 项，即经典知识蒸馏的标准做法。

每个 chunk 独立调用 `backward()`，不需要 `retain_graph`，显存峰值仅为 `(chunk_size, seq_len, vocab)` 的 logits tensor 两份（teacher + student）。

**注意：** `doc_distill_weight` 在进入 mini-batch 循环前已除以 `num_mini_batches`，保证每个 epoch 内总 KL 贡献等于 `1 × λ`。

---

### 3.4 `main_doc_distill_ppo.py` — 独立训练入口

**职责：** 与 `main_ppo.py`（GRPO）和 `main_rltf_ppo.py`（FM）完全隔离的独立入口，复用 `RayPPOTrainer`（不修改）。

**与 `main_rltf_ppo.py` 的结构对比：**

| 组件 | FM pipeline | Doc-Distill pipeline |
|---|---|---|
| 入口文件 | `main_rltf_ppo.py` | `main_doc_distill_ppo.py` |
| TaskRunner | `RLTFTaskRunner` | `DocDistillTaskRunner` |
| Worker（内联子类） | `RLTFActorRolloutRefWorker` | `DocDistillActorRolloutRefWorker` |
| Actor 替换 | `RLTFDataParallelPPOActor` | `DocDistillDataParallelPPOActor` |
| Reward Manager | `RLTFEpisodeRewardManager` | `DocDistillEpisodeRewardManager` |
| RayPPOTrainer | 不修改，完全共用 | 不修改，完全共用 |

**Actor 替换机制：** `DocDistillActorRolloutRefWorker.init_model()` 调用 `super().init_model()`（创建 `DataParallelPPOActor`），然后原地替换为 `DocDistillDataParallelPPOActor`，复用已初始化的 FSDP module 和 optimizer，不做二次初始化。

---

### 3.5 `ppo_trainer.yaml` — Config 新增字段

在 `reward_model` 段新增两个 key（默认值为 0.0/4096，不影响现有 pipeline）：

```yaml
reward_model:
  doc_distill_weight: 0.0        # λ，>0 时启用 Doc-Distill KL loss
  doc_distill_max_seq_len: 4096  # teacher/student pair 的最大 token 长度
```

另外 `actor_rollout_ref.actor` 段支持新增（非必须，有默认值）：

```yaml
actor_rollout_ref:
  actor:
    doc_distill_micro_batch_size: 2  # KL forward 每次处理的 pair 数量
```

---

## 四、与其他 Pipeline 的隔离关系

三条 pipeline 完全独立，通过**不同入口文件**启动，互不干扰：

```
main_ppo.py              → 纯 GRPO（无任何辅助 loss）
main_rltf_ppo.py         → GRPO + FM（Tool Feedback Modeling CE loss）
main_doc_distill_ppo.py  → GRPO + Doc-Distill（文档 KL self-distillation）
```

`RayPPOTrainer`、`ray_trainer.py`、`fsdp_workers.py` **一行不改**。

---

## 五、计算开销分析

| 开销项 | 说明 |
|---|---|
| 额外 rollout | **零**。Doc-Distill tensors 来自已采样轨迹的重评估 |
| 额外 forward passes | 每个 mini-batch 额外 `2 × ⌈n_pairs / micro_batch_size⌉` 次 forward（teacher + student） |
| 额外显存 | 每个 KL chunk 同时持有 teacher + student 两份 `(chunk, seq_len, vocab)` logits tensor，chunk 结束后立即释放 |
| 总体估计 | 相比纯 GRPO，训练时间增加约 `N × doc_distill_micro_batch_size` 个 forward 开销（N = 轨迹平均检索步数） |

---

## 六、关键超参

| 超参 | 位置 | 推荐初始值 | 说明 |
|---|---|---|---|
| `doc_distill_weight` | `reward_model.doc_distill_weight` | 0.1 | λ，控制 KL loss 相对于 RL loss 的权重 |
| `doc_distill_max_seq_len` | `reward_model.doc_distill_max_seq_len` | 4096 | 超过此长度的 pair 被跳过（防 OOM） |
| `doc_distill_micro_batch_size` | `actor_rollout_ref.actor.doc_distill_micro_batch_size` | 2 | KL forward chunk 大小，按 VRAM 调整 |

---

## 七、启动方式

```bash
alphaapollo-rl --config examples/configs/rl_medical_doc_distill.yaml
```

或直接使用 Python：

```bash
python -m alphaapollo.core.generation.verl.trainer.main_doc_distill_ppo \
    reward_model.doc_distill_weight=0.1 \
    env.env_name=medical_training \
    actor_rollout_ref.model.path=YOUR_MODEL_PATH
```

---

## 八、监控指标

训练过程中会新增以下 metric：

| metric 名 | 含义 |
|---|---|
| `actor/doc_distill_kl` | 每个 mini-batch 的平均 per-token KL 值（teacher vs student） |

KL 值可用于判断文档质量：
- KL 高 → 文档包含对下一步推理有信息量的内容，蒸馏信号强
- KL 低 → 文档是噪声，或内容已在模型参数知识中，信号自然衰减
