# Robotics Policy-Evolution 设计（v1 草案，本地文件）

状态：设计稿，未写代码。依据 issue #252 中 Aboriginer 的裁决：
"After the demo, define the evolution target and evaluation contract first.
The corresponding candidate lifecycle should then be added to the generic
learning or evolution layer rather than embedded in the robotics workflow."

闭环 demo 的机制验收已在 A800 完成（qwen3-vl → vla_act → pi0.5 → 进程内
LIBERO → check_success → 多模态观测回流），evolution 的前置条件成立。

## 1. Evolution target 定义（issue 要求先回答的问题）

issue 列出的四种 candidate 候选：coding-agent prompt/program、reusable task
strategy、planner/verifier 配置、VLA checkpoint/adapter。

**v1 选择：candidate = planner 策略文本**（solver role 的 system_prompt，
或其中的策略段落）。理由：

- 闭环 demo 已证明策略文本是当前成败的主要自由度（"反复调用
  vla_act(max_actions=5)、检查 environment_success" 这类指令直接改变行为）；
- 文本 candidate 的评估/版本/存储契约最简单——一个字符串 + 一个分数；
- 仓库已有现成的通用文本进化层（`learning/text_opt/`：GEPA / textgrad /
  skillopt 三个优化器，全部走同一注入契约），**零新引擎**；
- VLA checkpoint/adapter 进化需要训练基础设施（rlinf/GPU 池/权重版本管理），
  评估成本高一个数量级，明确推到 v2+。

## 2. 评估契约（evaluation contract）

**一次评估 = 一个 candidate 在一个 prepared task 上跑一集完整 workflow。**

- 分数来源**只能是环境权威信号**：`RobotTransition.success`（backend 的
  `check_success()`），绝不用 planner 自述或 LLM judge——与 #252 不变量一致。
- v1 打分：`score = 1.0 if environment_success else 0.0`；可选的
  shaping（如按 steps_used 给效率折扣）留到有成功率基线之后。
- feedback（供反射模型读）：episode 结果的紧凑摘要——
  `termination_reason`、轮数、仿真步数、工具错误列表、最后若干轮的
  tool 结果文本。机器人任务没有 gold 答案，天然无 ground-truth 泄漏问题
  （fitness.py 的 redact 契约仍然满足）。
- 任务集：#260 的 prepared LIBERO 数据集，public 行做 train/val 切分；
  同一 task 用不同 `initial_state_index` 展开成多个评估实例来抗方差。
- 预算：每次 sample 是一集真实模拟（分钟级 + LLM tokens），复用
  `text_opt/budget.py` 的 Budget 控制总开销；batch_size 建议从 2-3 起。

## 3. Candidate 生命周期 = 复用 text_opt 的注入契约

`learning/text_opt` 的三个 seam 恰好一一对应（已核对源码签名）：

```text
main_entry(config_path, *, task_llm: TaskSampler, reflection_llm: MessageLLM,
           score_fn: ScoreFn, run_identity) -> best_text + extras

TaskSampler.sample(system_prompt, problem) -> TaskSample
    └─ robotics 实现：把 candidate 注入 solver role，跑一集 workflow
ScoreFn(data_inst, completion) -> (score, feedback)
    └─ robotics 实现：解析 episode 结果摘要，按环境 success 打分
```

新增文件只有一个适配器（约 150 行 + 测试）：

```text
alphaapollo/learning/text_opt/robotics_episode.py
├── RoboticsEpisodeSampler(TaskSampler)
│     __init__(raw_run_config, *, base_dir, workdir, run_workflow=None)
│     · 持有 demo 同款 run-config 原始 mapping（如 libero_a800_pi05.yaml）
│     · 启动时 load_prepared_inputs 一次，problem → WorkflowInput 索引
│     · sample()：deepcopy raw → 注入 candidate 到 role.system_prompt
│       → parse_run_config →（可注入的）run_workflow 跑单输入
│       → TaskSample(completion=episode 结果 JSON,
│                    termination_reason, trajectory_location, runtime_result)
│     · 每个 sample 独立 output 子目录（candidate 哈希 + task_id），
│       轨迹全量落盘，可审计可回放
└── episode_score(data_inst, completion) -> (score, feedback)
      · completion 即结果 JSON；成功 1.0，否则 0.0 + 摘要 feedback
```

数据流（一次进化 step）：

```text
seed strategy text
→ optimizer（GEPA/textgrad/skillopt，不改一行）
→ RoboticsEpisodeSampler.sample(candidate, task)   × batch
→ 真实闭环 episode（workflow → RobotEnvironment → pi0.5 → LIBERO）
→ episode_score：环境 success → 分数 + feedback
→ reflection LLM 读 feedback，优化器提出下一个 candidate
→ …… → best_text（进化后的策略文本）
```

## 4. 明确不做的（与 issue 对齐）

- 不建 robotics 专属 candidate store / `INCUMBENT` 状态机 / CAS 晋升 /
  archive 管理——#252 明确移除，text_opt 的 best_text + run_state 已够 v1；
- 不做 VLA 权重/adapter 进化（v2+，需要先定训练与权重版本契约）;
- 不在 `workflows/` 里加任何 evolution 逻辑——workflow 保持通用执行器，
  evolution 只存在于 learning 层的调用侧。

## 5. 测试与落地计划

1. 单测（不需要模拟器）：注入假 `run_workflow`（返回构造的
   AgentResult），验证 candidate 注入、结果摘要提取、成功/失败打分、
   feedback 内容；配合现有 fake robotics resources 的离线闭环配置做一条
   集成测试。
2. A800 冒烟：`steps=1, batch_size=2`，libero_spatial 两个任务
   （不同 initial_state_index），确认 GEPA 一步能产出新 candidate 且
   预算记账正确。
3. 之后才谈规模：任务子集扩大、val 协议、score shaping、并发 episode。

## 6. 待确认的开放点

- candidate 粒度：整个 system_prompt vs 只进化"策略段"（seed 里加
  `{strategy}` 占位符）——倾向后者，防止优化器改坏工具协议说明；
- 三个优化器先用哪个：倾向 GEPA（反射式、样本效率高，适合分钟级评估）；
- 评估并发：一台 A800 上多 episode 并行受 GPU/模拟器限制，v1 先串行。
