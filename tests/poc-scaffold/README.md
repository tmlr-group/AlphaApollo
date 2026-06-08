# PoC 代码骨架

配合 `../verl-poc-checklist.md` 使用。这些是**参考骨架**（含 TODO 与 verl 0.9 源码引用），
迁移时拷进 `alphaapollo/trainer/`，按 checklist 填实现。

## Standing regression gate (run after every `git submodule update`)

    conda run -n verl pytest tests/poc-scaffold/    # must show: 25 passed

These 25 GPU-free tests are the post-`git submodule update` gate for the verl
submodule. After bumping third_party/verl to a new verl SHA, run this command
FIRST — it catches advantage / DataProto-format / rollout-assembly / API-surface
regressions without starting training. Green here is the precondition for any
GPU run. The tests resolve `import verl` from the installed submodule
(third_party/verl) and read upstream source from third_party/verl/verl.

| 文件 | 灰色区 | 对应 PoC Phase | 内容 |
|------|--------|---------------|------|
| `algos.py` | A | Phase 4 | 多轮 advantage 子系统（traj_index 轨迹分组）+ dispatcher + invalid_action_penalty |
| `rollout_async.py` | E | Phase 1, 3 | multi_turn_loop 的异步生成层（LLMServerClient + auto_await 桥接 + TokenOutput→DataProto） |
| `trainer.py` | A+E+P+N | Phase 5 | AlphaApolloTrainer(RayPPOTrainer)，fit() 全生命周期（P 权重同步 + N reward 内部构造） |
| `task_runner.py` | B1+W+N | Phase 3,5 | AlphaApolloTaskRunner(TaskRunner)，run() 注入 envs/traj_collector，复用父类 worker 注册 |
| `ppo_trainer.yaml` | V+W | Phase 0,4 | hydra overlay：自定义字段放 alphaapollo.*（V）+ colocated 自动 HYBRID（W） |
| `trainer_lean.py` | A+E+P+N | —— | **精简 fit() 版**：advantage 用 verl 原生（非自带），每行标漂移类别。配 DRIFT.md |
| `DRIFT.md` | —— | —— | override fit() 的漂移面盘点：12 个 [PRIV] 符号是升级唯一要复核的清单 |
| `test_advantage_equivalence.py` | A | —— | **✅ 已通过**：默认配置下 fork ≡ verl 原生 GRPO advantage（源码级，无需装 verl） |
| `test_dataproto_format.py` | 一·补 | —— | **✅ 已通过**：每step一行 + rm_scores 预铺穿过 to_tensordict + extract_reward（真 verl 0.9） |
| `test_rollout_assembly.py` | E | —— | **✅ 已通过**：TokenOutput→DataProto 组装 + 左右填充 + 多步轨迹 + sync→async 桥接（Mock client，无 GPU） |
| `test_api_surface.py` | V/G/N/C/B/F/H | —— | **✅ 已通过**：V 硬崩真崩 + reward registry + reward_fn删 + BasePPORewardModel删 + 原生SFT + rollout keys + H消解（9 断言） |
| `test_input_dataflow.py` | Q | —— | **✅ 已通过**：`_get_gen_batch` 带 env_kwargs（运行时）+ 揪出 verl0.9 dataset 不再 tokenize（5 断言） |

## 本轮验证结论（精简路线，已跑通）

选定数据模型 = **每step一行**（保留 fork 表示，不切 AgentLoop）。两条地基已用真实代码钉死：

1. **advantage 可用 verl 原生**（`test_advantage_equivalence.py` 通过）：活跃配置（`cross_steps=True` +
   `multi_turn.enable=False` + GRPO）下，fork 的 `compute_grpo_outcome_advantage` 与 verl 0.9 原生**逐元素相等**。
   → `algos.py` 从「搬整套 advantage 子系统」缩到只剩 `apply_invalid_action_penalty`（~25 行）。
   失效边界（任一成立则切回自带）：`cross_steps=False` / 非 GRPO estimator / `multi_turn.enable=True`。

2. **union 可替换 + reward 预铺**（`test_dataproto_format.py` 通过）：M 行 step batch 是合法独立 DataProto，
   过 `to_tensordict()` 全部 assert、non_tensor 全 `(M,)`、`extract_reward` 直读 `rm_scores`。
   → fit() 里 `batch.repeat(n).union(gen_batch_output)` 替成 `batch = gen_batch_output`（1 行），reward 段零 override。

**step 行数据契约**（multi_turn_loop 必产）：`input_ids / responses / attention_mask / position_ids / rm_scores`
（张量）+ `uid(=prompt) / traj_uid / data_source`（non_tensor）+ `multi_modal_inputs`（纯文本可空 dict）。

**override fit() 的真实代价**：不是维护 300 行，是复核 DRIFT.md 列的 12 个 [PRIV] 符号签名。

## 已焊入的 V/W 结论

- **V（config 严格性）**：`use_invalid_action_penalty`/`invalid_action_penalty_coef`/`normalize_by_length` 全放 `alphaapollo.*` 命名空间，**不放 actor.\***（否则 worker 初始化 `omega_conf_to_dataclass` struct 模式硬崩）。trainer.py 从 `self.config.alphaapollo` 读。
- **W（rollout mode）**：overlay **不配独立 rollout 节点/disaggregation** → `LLMServerManager.create(worker_group=...)` 自动走 `init_hybrid` → HYBRID 模式，on-policy 权重共享，P 静默风险结构性降低。
- **N（reward 流）**：verl 0.9 基类不收 `reward_fn` 参数 → `AlphaApolloTrainer.__init__` 内部构造 `EpisodeRewardManager`（RL 纯 rule reward，无模型 RM）。

## 关键 TODO 索引（按风险排序）

1. **`algos.py` compute_grpo_outcome_advantage_multi_turn** — A 核心。从 fork 搬，Phase 4.2 合成数据对齐数值。
2. **`rollout_async.py` _token_outputs_to_dataproto** — E 核心。TokenOutput→DataProto 字段组装，Phase 3.2 过数据格式 gate。
3. **`trainer.py` fit() 的 update_weights/sleep_replicas 时机** — P 核心。Phase 5.3 验 rollout 用当前 step 权重。

## 复用 vs 重写

- **复用基类**（不重写）：`init_workers`(super)、`_compute_old_log_prob`、`_compute_ref_log_prob`、
  `_compute_values`、`_update_actor`、`_update_critic`、`_balance_batch`、`_get_gen_batch`、`_save/_load_checkpoint`。
- **重写**：`fit()`、`_validate()`（rollout 段）、`algos.*`（advantage）、`rollout_async.*`（生成层）。
- **不动**：env.step/reset、`gather_rollout_data`、`filter_group_data`、`adjust_batch`、EpisodeRewardManager 逻辑。

## 已验证的 verl 0.9 API（骨架据此编写）

- `RayPPOTrainer` 私有方法签名（compute_log_prob/update_actor 等）— ray_trainer.py
- `LLMServerClient.generate(request_id, *, prompt_ids, sampling_params) -> TokenOutput` — llm_server.py
- `TokenOutput.token_ids / .log_probs` — replica.py
- `checkpoint_manager.update_weights(step) / sleep_replicas()` — ray_trainer.py fit
- `auto_await / get_event_loop` — verl.utils.ray_utils
- `marked_timer` — verl.utils.debug
- reward_fn 路径已删 → fit 内直调 reward manager（N）
