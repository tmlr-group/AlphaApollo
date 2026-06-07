# AlphaApollo v3 — 文件地图与角色说明

> **verl 子模块迁移**(里程碑 v1.0)完成后的目录结构。
> 核心原则:`verl` 是**只读的 pinned git 子模块**(`third_party/verl` @ verl 0.9.0.dev);
> `alphaapollo/` 下的所有代码是**下游扩展层**,只通过 verl 的公共接口(subclass / override / inject / register)接入。
> 生成时间:2026-06-07。

---

## 1. 顶层结构

| 路径 | 角色 |
|------|------|
| `alphaapollo/` | AlphaApollo 扩展包 —— 所有自定义代码(trainer、环境、rollout、奖励、工具、workflows)。唯一发生改动的地方。 |
| `third_party/verl/` | **只读 pinned verl 0.9.0.dev 子模块**(`.gitmodules` → github.com/verl-project/verl)。以 editable 方式安装(`pip install -e third_party/verl --no-deps`),`import verl` 解析到这里,永不修改。 |
| `examples/` | 启动脚本(尤其 `examples/rl/*.sh`),用 Hydra overrides 调起入口点。 |
| `ref/` | 迁移调研 + GPU-free PoC 回归网(`ref/poc-scaffold/`,35 个测试)。不随包发布;每次 `git submodule update` 后跑的安全网。 |
| `tests/`、`scripts/`、`tools/` | 仓库级测试脚手架、辅助脚本、工具。 |
| `pyproject.toml` / `setup.py` / `installation.sh` / `requirements-verl.txt` | 打包 + verl 0.9 依赖矩阵(tensordict 0.10、vllm 0.8.5–0.12)。`verl` 刻意**不**作为 PyPI 依赖(防止误拉公网无关包)。 |
| `VERSIONS.md` / `INSTALL.md` / `CLAUDE.md` / `README.md` | 版本锁定记录、安装步骤、智能体/项目说明、项目概览。 |
| `.planning/` | GSD 规划产物(roadmap、阶段计划、总结、验证)。本地保留(除 `.md` 外被 gitignore)。 |
| `outputs/`、`wandb/` | 运行输出 / 实验日志(gitignored)。checkpoint 存到 `/data1/xiao/checkpoints/`(避开写满的 `/home`)。 |

---

## 2. `alphaapollo/trainer/` —— 迁移核心(PPO/GRPO 驱动)

在 verl 的 `RayPPOTrainer` 之上做尽可能薄的一层。"每step一行"多轮 RL 就在这里接到 verl 原生的 advantage/reward 上。

| 文件 | 行数 | 角色 |
|------|------|------|
| `trainer.py` | 422 | **`AlphaApolloRayPPOTrainer(RayPPOTrainer)`** —— 精简 `fit()`:多轮 rollout → `batch = gen_batch_output`(取代 verl 的 `batch.repeat(n).union`)、`rm_scores` 预铺、verl 原生 `compute_advantage`、episode 指标。还含 env-var 守卫的 baseline 捕获钩子 + `_validate()` 移植。 |
| `task_runner.py` | 103 | **`AlphaApolloTaskRunner`** —— 注入接口:构建 `make_envs` + `TrajectoryCollector` + `AlphaApolloRayPPOTrainer`,交给 verl 的 `run_ppo(task_runner_class=...)`。 |
| `main_ppo.py` | 57 | Hydra 入口(`python -m alphaapollo.trainer.main_ppo`)。用 AlphaApollo task runner 调 `run_ppo`。所有 RL `.sh` 脚本的入口。 |
| `algos.py` | 62 | 精简到只剩 `apply_invalid_action_penalty` —— advantage 改用 verl 原生 `compute_advantage`(fork 的自定义 advantage 已删)。 |
| `metrics.py` | 68 | `compute_episode_metrics(batch)` —— 从 `non_tensor_batch` 算 episode/num_trajectories、tool_call_count、success_rate。(键名兼容修复于 Phase 7。) |
| `main_sft.py` | 71 | 薄转发到 verl 原生 `verl.trainer.sft_trainer.run_sft` + `MultiTurnSFTDataset`(Phase 6)。 |
| `main_generation.py` | 430 | env-driven 的 n-sample 生成/评测扩展(Phase 6)。 |
| `baseline_capture.py` | 166 | **(Phase 7)** `dump_baseline_step` —— 可选开启(`AA_BASELINE_DIR`),dump 每步 metrics.json + schema batch_*.pt(response_mask/advantages/token_level_scores + traj_uid_count)。 |
| `drift_check.py` | 329 | **(Phase 7)** 纯 Python 回归对比器:容差带(reward_mean/success_rate,绝对+相对容差)+ 聚合量(轨迹/工具计数)+ 健全性 floor;有漂移则非零退出。 |
| `configs/*.yaml` | — | Hydra 配置:`ppo_trainer_informal_math.yaml`、`ppo_trainer_smoke.yaml`、`sft_trainer_informal_math.yaml`(AlphaApollo 自定义字段都在 `alphaapollo.*` 命名空间)。 |
| `tests/` | — | `test_validate_port.py`(validate()/episode 指标)、`test_phase4_wiring.py`(注入接口)。 |

---

## 3. `alphaapollo/core/generation/` —— rollout 与推理(灰区 E)

| 文件 | 角色 |
|------|------|
| `multi_turn_rollout/rollout_loop.py` | **`TrajectoryCollector.multi_turn_loop`** —— 产出"每step一行" DataProto 的 agent↔环境循环。逐轮经 `LLMServerClient.generate`(`AsyncTrajectoryMixin.generate_step`)生成,组装带 `uid/traj_uid/rm_scores` 的行,执行权重同步生命周期(rollout 前 update_weights / 后 sleep)。 |
| `multi_turn_rollout/utils.py` | 轨迹组装辅助:`assemble_step_dataproto`、分组过滤、success/tool_callings/traj_uid 记账。 |
| `api_generation.py` | 纯 CPU 多轮推理,对接任意 OpenAI 兼容端点(无 Ray/GPU)。 |
| `evolving/evolving_main.py`、`evolving_multi_models.py` | 自进化流水线(policy + verifier 跑 vLLM,无梯度更新)。 |

---

## 4. `alphaapollo/core/environments/` —— 向量化环境管理

Gym 风格的 RL 环境层。`make_envs()`(在 `env_manager.py`)是工厂;
`base.py` 定义 `EnvironmentManagerBase`(reset/step/build_text_obs/success_evaluator)。

| 路径 | 角色 |
|------|------|
| `base.py` | `EnvironmentManagerBase` 抽象契约 + `success_evaluator`(产出 `success_rate` / `{data_source}_success_rate`)。 |
| `env_manager.py` | 5 个具体管理器 + `make_envs()` 工厂(按 `env_name` 分发)。 |
| `informal_math_training/` | 主 RL 环境(数学,可选 python_code 工具)。`env.py`/`core.py`/`envs.py`/`projection.py`/`base_text_env.py`。 |
| `informal_math_evolving/` | 数学环境的自进化变体。 |
| `cli_sandbox/` | CLI/代码执行环境(包装 `research/sandbox/` 的 Docker sandbox)。 |
| `terminalbench/`、`pinchbench/` | benchmark 环境(TerminalBench、PinchBench)。 |
| `memory/` | 对话记忆后端(`SimpleMemory`、evolving、N 维)。 |
| `prompts/` | 各环境的系统/观测 prompt 模板。 |

每个环境的通用文件约定:`env.py` = 管理器粘合,`core.py` = 核心逻辑,
`envs.py` = 具体环境构造,`projection.py` = 观测/动作文本投影,
`base_text_env.py` = 文本环境基类。

---

## 5. 奖励

| 路径 | 角色 |
|------|------|
| `core/reward_manager/episode.py` | **`EpisodeRewardManager`** —— 经 verl 的 `@register` + `AbstractRewardManager` 注册;纯规则奖励,`normalize_by_length` 通过 reward_kwargs。RL 主循环的奖励路径(`rm_scores` 在 rollout 中预铺)。 |
| `reward_model/scalar_rm.py` | 独立标量奖励模型(detached Ray actor)—— **AlphaApollo 独立扩展**,不继承 `BasePPORewardModel`。供自进化流水线用,不在 RL 主循环。 |

---

## 6. `alphaapollo/core/tools/` —— 可执行的 agent 工具

| 文件 | 角色 |
|------|------|
| `core.py` | `@tool` 装饰器 + `ToolGroup` 注册表(名字→可调用 分发)。 |
| `manager.py` | `InformalMathToolGroup` —— 为数学环境绑定工具集。 |
| `python_code.py` | 沙盒化 Python 解释器工具(超时保护)。 |
| `informalmath_verify.py` | 数学答案验证工具。 |
| `agent.py` | 工具调用 agent 辅助。 |
| `rag/` | DeepWiki RAG 检索(`local_rag.py`、`rag_config.py`、`rag_utils.py`、`rag_test.py`)。 |

---

## 7. `alphaapollo/workflows/` —— 面向用户的入口

加载 YAML、跑数据准备、启动 trainer 子进程的薄 CLI 封装。

| 文件 | 角色 |
|------|------|
| `rl.py` / `sft.py` / `test.py` / `evo.py` | `python -m alphaapollo.workflows.<x> --config <yaml>` 入口。 |
| `api.py` | `rl()/sft()/test()/evo()` + `run_standard_workflow`/`run_trainer`/`run_modules`(配置加载、子进程启动)。 |
| `common.py` | 共享 workflow 辅助。 |

---

## 8. `alphaapollo/data_preprocess/` —— 数据集准备

| 文件 | 角色 |
|------|------|
| `prepare_rl_training_data.py` / `prepare_rl_validation_data.py` | RL 训练/验证 parquet 准备(MATH-lighteval / MATH-500)。导入在 Phase 7 改指向 `verl.utils.reward_score.math_reward`。 |
| `prepare_sft_no_tool.py` / `prepare_sft_tool.py` | SFT 数据集准备。 |
| `prepare_evolving_data.py`、`prepare_custom_data.py`、`prepare_merged_validation_data.py`、`prepare_informal_math_from_local.py`、`prepare_single_question.py` | 其他数据集构建脚本。 |

---

## 9. `alphaapollo/research/` —— sandbox 基础设施与测试

| 路径 | 角色 |
|------|------|
| `sandbox/cli_sandbox_env.py` | 真 Docker sandbox:`CLISandboxEnv.execute(cmd)->EnvResult`、reset/close。支撑 `cli_sandbox` RL 环境。 |
| `sandbox/base_env.py`、`agent.py` | sandbox 基类环境 + CLI agent。 |
| `sandbox/terminalbench_env.py`、`pinchbench_env.py` | benchmark sandbox 环境。 |
| `sandbox/run_*.py`、`smoke_test.py`、`splits.py` | 运行器、smoke 测试、数据集切分。 |
| `context/` | 上下文窗口管理工具(`core.py`、`cli.py`)。 |
| `tests/` | CPU/Docker 测试套件 —— 含 Phase 7 的 `test_baseline_capture.py`、`test_drift_check.py`、`test_cli_sandbox_docker_smoke.py`、`test_checkpoint_warm_start.py`。 |

---

## 10. `alphaapollo/core/__init__.py` 与 `alphaapollo/utils/`

| 路径 | 角色 |
|------|------|
| `core/__init__.py` | **不**声明任何 module shim / monkey-patch —— `import verl` 直接解析到已安装的子模块(迁移的核心保证)。 |
| `utils/ray_serve_llm.py` | Ray Serve LLM 服务辅助(自进化/推理用)。 |

---

## 心智模型(数据流)

```
examples/rl/*.sh
  └─ python -m alphaapollo.trainer.main_ppo   (Hydra 入口)
       └─ run_ppo(task_runner_class=AlphaApolloTaskRunner)   ← verl 公共 seam
            └─ AlphaApolloTaskRunner.run(): make_envs() + TrajectoryCollector + AlphaApolloRayPPOTrainer
                 └─ AlphaApolloRayPPOTrainer.fit():
                      multi_turn_loop(envs) ──► "每step一行" DataProto(rm_scores 预铺)
                      ──► verl 原生 compute_advantage ──► update_actor
                      (DataProto 是贯穿所有层的通用容器)
```

verl 提供 `RayPPOTrainer`、`compute_advantage`、`DataProto`、workers、checkpoint
manager —— 全部不改。AlphaApollo 只通过 **subclass / inject / register** 包在它们外面。
