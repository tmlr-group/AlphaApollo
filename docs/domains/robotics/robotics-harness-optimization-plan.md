# Robotics Harness System 优化方案

> 依据：AlphaApollo main `53290db6`（2026-11-14）；open PR #697、#703、#705、#709、#669；tracking issue #672、#676、#677、#678、#679；调研笔记 [`robotics-harness-design.md`](robotics-harness-design.md)（URA / ORA / RPent 对比与接口设计细节）。

## 0. 现状

**目标**：在 RoboDojo 上让我们的 harness 稳定超过自己的 VLA-only，并持续进步，再迁移到 LIBERO-Pro 和 RoboCasa。#672 中与 RPent、ORA、uni-robot-agent 的对比保留为对外参考，不作为阶段判断标准（衡量方式见“实验矩阵”后的“衡量方式”）。

**当前成绩**（Qwen3.8 27B FP8，Fast Subset 10 回合）：

| 方法 | 成功 |
|---|---|
| Direct VLA（π0.5） | 1/10 |
| RPent（无记忆 / 有记忆） | 1/10 / 1/10 |
| Ours VLA-only | 2/10 |
| **Ours 默认工具集** | **2/10**（没有超过 VLA-only，M2 未达成） |
| ORA、uni-robot-agent | 未跑 |

**已观察到的问题**：

1. **工具不对等**：一次 `vla_act` 能走 50 步，一次 `control_arm` 最多 5 cm / 10 步。手动控制在 100 分钟时限内做不完任务（#676；f01 约 6 步 / 分钟）。
2. **没有度量落地**：RoboDojo 只给 RGB，没有深度和标定。手动目标靠猜，抓空和掉落频繁（m02：45 次 `move_to` 只有 25 次到达，有一次抓空后把物体带掉）。
3. **反馈不足**：`vla_act` 原来只返回步数（#697 在补）；没有公制夹爪开口和握持判定，agent 分不清“夹住了”和“抓空了”。
4. **上下文膨胀**：每次结果附三张完整 PNG，约 1.1 MB。
5. **工作区和内置工具被关闭**：Pi 和 Claude Code 本身能读写工作区，robotics 评测里强制关闭了（`--no-builtin-tools`、`isolate_discovery`）。

**进行中的工作**：

| PR | 内容 | 状态 |
|---|---|---|
| #697 | `vla_act` 实测回执 | open |
| #709 | RoboDojo 深度 + 标定、相对移动、到达式 `control_arm`、抓取规划 / 执行（基于 #697） | open |
| #705 | 可选：时间预算扣除模型调用耗时 | open |
| #703 | 共享 VLA 服务基础 | draft |
| #669 | 原生 harness 迁移到 domain 架构 | draft |

已合并：#698（Claude Code 作为 planner）、#704 / #712 / #713（轨迹回放和 planner 时间线）。

## 1. 设计思想

1. **agent 用任务语言表达意图，harness 负责物理。** agent 只说“手到哪、朝哪、夹爪怎样、到什么程度为止”。IK、关节限位、构型分支、小步执行都在 harness 内完成，但它们的后果要翻译成米、度和命名原因反馈给 agent。
2. **能测的就测，不让模型猜。** 物体位置、夹爪开口、是否握住，都优先用深度、标定、关节测量给出；拿不准时明确说“不确定”。
3. **工具对等，按证据选择。** 每次调用都完成一件有意义的事（走到目标、完成一次抓取、跑一段 VLA）。提示词不规定主工具，agent 根据描述和实测进展选择；连续两次没有进展就必须换做法。
4. **执行结果和效果分开报告。** “指令执行完了”不等于“目标达成了”。失败要附证据、可能原因，harness 还要发现并打断重复尝试。
5. **少量原语 + 可组合。** 借鉴 Pi：原语少而稳定，能力增长靠库、文档和 agent 自己写的脚本，不靠堆工具。
6. **上下文是一等资源。** 图片按需附带，旧图转为引用，大结果外置。
7. **公平和可复现靠机制保证。** 观测设置、特权信息、工具授权在配置中显式声明并写入证据；隔离靠沙箱，不靠提示词；每项改动都作为单独的实验条件，在相同场景和预算下配对比较。

## 2. 方案

按优先级分成三期。每项都标出对应的 issue / PR。

### P0：让默认工具集超过 VLA-only（M2）

**思路**：RoboDojo 上的成功几乎都来自 VLA（b03 成功回合 13 次调用中 12 次是 `vla_act`；不用 VLA 的 m02、f01 都没完成），#676 的分析也显示失败主因是 agent 过早放弃 VLA。所以超过 VLA-only 分两步：**先别把 VLA 用坏**（提示词、回执），**再让 VLA 失败时能补救**（看出抓空、能手动纠正）。P0 只做这两件事，并在现有工具上完成；大的接口重构放到 P1。

按依赖顺序：

| # | 工作 | 内容 | 关联 |
|---|---|---|---|
| 1 | 提示词与工具描述 | 先在**现有工具**上按 Pi 的写法改：短系统提示、只写事实的工具描述、机器人卡片和任务要求做成上下文文件、经验放进技能文档；数字由代码生成并测试校验（见下文“提示词与工具描述设计”）。单独跑 C2 测效果 | #676 |
| 2 | 合入度量与回执 | 评审合入 #697、#709（深度、标定、到达式运动、抓取规划）；定义三种观测设置：纯 RGB / RGB + 标定 / RGB-D，每个实验声明一种 | #676 |
| 3 | 夹爪度量 | 公制开口、闭合是否被挡、抬起验证；配一份 ARX X5 机器人参考文档。效果判定和补救都依赖它，所以从 P1 提前 | #676 |
| 4 | 统一回执 | 所有动作工具（含 `vla_act`）同一格式：命名停止原因、请求 vs 实测、剩余步数 / 时间、本次步数 | #676 |
| 5 | 效果判定与防循环 | 回执加 `outcome` 层（握住 / 抓空 / 不确定 + 证据，依赖第 3 项）；可选 `expect` 核对；尝试指纹，同一失败重复时在回执里警告并附尝试摘要（只警告，不拒绝执行） | 新增 |
| 6 | 图片预算 | 只附主视角 + 运动臂腕部；保留最近两组图，旧图转为引用 | 新增 |

**P0 验收**（M2 拆成两级，10 个回合差一两个不显著）：

- **底线**：不比 VLA-only 差，broken = 0（broken：VLA-only 成功而我们失败）；
- **目标**：rescued ≥ 1（rescued：VLA-only 失败而我们成功），且总成功数高于 VLA-only。

同时报告原生分数和各工具调用次数（见“衡量方式”）。

**风险与应对：修订后的默认工具集仍可能超不过 VLA-only。** 已有证据：RoboCasa 上默认工具集低于 VLA-only（1/18 对 5/18、8/18），RoboDojo 上两者都是 2/10。默认工具集包含 `vla_act`，理论上“不比 VLA-only 差”可以做到，现在更差是因为 agent 有害地偏离（过早放弃 VLA、打断 VLA 抓取、乱用手动工具），这是 P0 要修的。难的是“超过”：需要在 VLA 失败的回合里补救成功，这取决于手动工具是否够用、Qwen3.8 27B 能否用好。应对：

1. **先诊断再开发**：用回放页面逐个看 Fast Subset 上 VLA-only 和当前默认的轨迹，把 VLA-only 的失败分为“可救”（抓偏、滑落、放偏）和“难救”（一开始就走错、VLA 不会这个任务），估出 P0 的上限。可救的很少时，尽早调整预期或策略。
2. **用强模型区分工具问题和模型问题**：同一组场景上用 GPT / DeepSeek 跑修订后的工具集。强模型能超过、Qwen 不能 → 模型能力问题，简化工具或提供更高层的宏工具（如一键抓取）；强模型也不能 → 工具设计问题，继续改工具。
3. **逐步加、单独测**：从 VLA-only 开始，依次只加回执 → 提示词 → 一个手动工具 → 效果判定，定位是哪一步变差；也测减少工具（如去掉 `view_env_state`、`review_history`）。
4. **检查点**：C2 跑完看 broken 是否明显减少；C3 跑完看是否出现 rescued。两个检查点都没有改善，就停下来重新设计，不继续推进 P1。
5. **备选方案**：手动补救一直做不起来时，提前做子目标分解（P2 第 14 项）：不让 agent 手动操作，而是把任务拆成“拿起兔子”“放进白篮”这样的子指令交给 VLA。先做小实验确认 RoboDojo 的 π0.5 能否执行子指令。

### P1：动作接口和感知统一

P0 证明“VLA 用好 + 能补救”有效之后，再统一接口。统一 `act` 会让工具描述再改一次，所以放在 P0 之后。

P1 是最容易写成 RoboDojo 专用的部分（控制点、IK、预检都和机器人直接相关），所以：

- **设计 `act` 时做纸面对照**：对照 LIBERO（单臂 Franka、OSC 末端增量）和 RoboCasa（带移动底盘）的 `action_capabilities`，确认接口能表达这两种情况。只看代码，不跑实验。
- **P1 完成后在 LIBERO-Pro 上跑 Single 或 Fast**，作为第一次正式的跨 benchmark 验证。P0 之后不单独跑。

| # | 工作 | 内容 | 关联 |
|---|---|---|---|
| 7 | 统一 `act` | 现有 `move_to`、`retreat`、`rotate_wrist`、`set_gripper`、`control_arm` 合并为一个接口：<br>• 控制点在两指之间的抓取中心；<br>• 语义化姿态（接近方向 + 偏航角），不让 agent 写四元数；<br>• 位置可用绝对 / 相对 / 感知引用 `ref + offset`；<br>• 支持路点、档位（free / approach / precise）、结束条件 `until`；<br>• 小步执行在执行器内部完成。<br>旧工具保留为便捷别名；工具描述随之更新 | #676 |
| 8 | 预检与兜底 | IK、限位、小步执行已有（见 3.4），这里补缺口：`check_only`（可达性、最近可达点、关节余量翻译成“手腕还能转多少度”、两臂碰撞）；停止原因写明限位 / 不可达；控制点改为抓取中心；`recover(home / previous)` | 新增 |
| 9 | 统一定位入口 | `locate`：文字分割（SAM3）、像素反投影、多视角三角化（纯 RGB + 标定时）三种模式，返回世界坐标和可复用的 `ref`；RoboDojo 上部署 SAM3 | #676 |
| 10 | 一键抓取 | 评估 #709 的 `grasp_plan` / 执行；必须输出各阶段结果和握持判定 | #709 |

### P2：工作区、极简工具、记忆和工作流

| # | 工作 | 内容 | 关联 |
|---|---|---|---|
| 11 | 沙箱工作区 | 一回合一个共享 Podman 容器（Math 的工作区工具 + Bio 的加固标准），所有调用经 Environment（见 4.3）；先授权 `read` / `ls` / `grep` / `find`，再加 `bash` / `write`；`/workspace` 放历史观测、回执 jsonl、机器人手册、技能文档、agent 笔记 | 新增 |
| 12 | 极简工具条件 | `observe` + `act` + `vla_act` + shell + 只读机器人库（`robokit`：FK / IK / 可达性、反投影 / 三角化、SAM3 客户端、几何函数）+ `finish`；脚本里的动作仍走同一校验入口 | 新增 |
| 13 | 记忆与技能 | 先做只读的机器人手册和技能文档；跨回合经验作为单独条件，与 RPent 记忆方案对照 | #678 |
| 14 | 工作流 | 子目标分解：planner 生成子指令交给 `vla_act`，每步检查后再选下一步；与整句指令对照 | #677、#676 |
| 15 | 效率 | 共享 VLA 服务、并行回合；时间预算计入模型耗时（见 4.1），#705 的开关只作诊断 | #679、#703、#705、#669 |

### 提示词与工具描述设计

**现状的问题**（`examples/robotics/configs/runs/robodojo_claude_code_agentic.yaml`、`tools/*.py`、m02 的手动 prompt）：

1. **系统提示偏抽象**：如“seek evidence that can change your next decision”，原则多、事实少。agent 不知道的关键事实没写：坐标轴朝向、桌面高度、工作范围、一步对应多少时间、每类调用大概消耗多少步。
2. **漏写了成功条件**：RoboDojo 要求物体落进篮子、夹爪张开、两臂回到初始位姿附近，prompt 一条都没提。
3. **该由 harness 做的事交给了 agent**：手动版 prompt 要求 agent 自己做小幅运动来标定“图像方向对应哪个坐标轴”。这类事实应该由 harness 直接告诉它。
4. **任务流程写死在系统提示里**：手动版的五步抓取流程很长，所有任务都要读一遍，又不能按需取用。
5. **工具描述结构不统一**：各工具写法不一；含内部术语（handoff、native steps、planner-visible upright）；有引导行为的句子（`vla_act`：“A shorter segment lets the agent inspect progress sooner”）；缺“何时用”“一次能做多少”“返回什么”；`control_arm` 要求 agent 写 xyzw 四元数并抄写 `episode_steps_used`。
6. **数字散落、无人核对**：描述里的上限（5 cm、10 步、50 步）是手写的，代码改了描述不一定跟着改。

**总体思路：借鉴 Pi coding agent。** Pi 的做法是：系统提示很短；工具很少，描述只说“做什么、参数是什么”；项目相关的知识放在工作区的上下文文件（`AGENTS.md`）里；操作经验做成技能，提示里只列名字和一句话，需要时 agent 自己去读（渐进式披露）。它相信模型会自己决定怎么用工具，不在提示里教流程。对应到机器人：

- 系统提示只讲循环、预算和少数硬规则，不讲抓取流程；
- 工具描述只讲事实，“何时用、怎么用”的经验放进技能文档；
- 机器人和任务的事实放进一份上下文文件（机器人卡片 + 任务要求），每回合自动加载；
- 视情况才需要的提示，由回执在当下给出。

这样同一套提示词和工具描述可以跨机器人、跨 benchmark 复用，换机器人只需要换上下文文件和技能文档。

**设计原则**：

- **写事实，不写劝告**：说明坐标、单位、上限、代价、返回值，少写“要谨慎”“多观察”。
- **信息放在用到它的地方**：每轮都需要的放系统提示；某个工具的放工具描述；视情况才需要的放回执；操作流程放技能文档按需读取。
- **工具对等**：VLA 和手动工具用同一个模板、同样的中性措辞，不暗示哪个是主工具。
- **数字只有一个来源**：上限、单位、档位参数从代码和配置生成，测试保证描述和实现一致（ORA 用 `published_limits/limits.json` 做这件事）。
- **术语统一**：步（仿真步）、调用、轮、观测，在所有文本里含义固定。
- **不针对单个任务或模型调参**：不写 RPent 那种逐任务配方；同一套文本要在 Qwen、DeepSeek、Claude 上都测。
- **版本化**：每份文本有版本号，写入证据；改动作为单独的实验条件。

**分层结构**：

| 层 | 内容 | 长度 | 来源 |
|---|---|---|---|
| L0 系统提示 | 决策循环、少数硬规则、预算、停止条件；列出可用技能的名字和一句话 | 约 150 词，所有机器人和任务通用 | 手写，版本化 |
| L1 上下文文件：机器人卡片 | 坐标系及各轴在图中的方向、单位、两臂基座位置、工作范围、桌面高度、控制点、夹爪开口范围（米）、初始位姿、控制频率（RoboDojo 25 Hz，一步 0.04 s）、相机位置 | 约 150 词，每回合自动加载 | 由 URDF 和环境配置生成；相当于 Pi 的 `AGENTS.md` |
| L2 上下文文件：任务要求 | 指令原文 + 公开的成功条件（物体放入、夹爪张开、手臂回初始位）+ 步数和时间预算 | 几行，同上 | 由 benchmark 配置生成；是否提供成功条件作为声明过的设置，写入证据 |
| L3 工具描述 | 只写事实：做什么、参数、一次能做多少、返回什么 | 每个工具 3–5 行 | 文本手写，数字由代码填入，测试校验 |
| L4 技能文档 | 抓取、放置、恢复、VLA 使用方式、定位方法等通用经验 | 按需读取 | markdown，放工作区或通过 `read_skill` 提供；系统提示只列目录 |
| L5 回执提示 | 效果判定、可能原因、重复失败警告、预算状态 | 随结果返回 | harness 生成（见第 7 节回执设计） |

**L0 系统提示草稿**（发给模型的文本用英文）：

```text
You are operating a robot in a simulated episode. The task, the robot card and the
budget are in the context below. Call one tool at a time and read its result before
the next call.

- All tools are peers; pick by what the next step needs and by measured progress.
- Judge a call by its outcome and the new images, not by whether the command ran.
- If two calls in a row made no observable progress, change the target, the approach
  or the tool.
- Steps and time are shared by all tools. Only the environment decides success;
  continue until it ends the episode or the budget runs out.

Skills (read when useful): grasping.md, placing.md, recovery.md, using-vla.md, locating.md
```

**L3 工具描述写法**：像 Pi 的 `read`、`bash` 一样，只写做什么、参数、上限、返回值，不写使用建议。例：

```text
vla_act: Run the learned policy on a language instruction from the current state.
  instruction: text sent to the policy (this run: the task instruction verbatim).
  max_steps: 1–50, default 50 (50 steps = 2.0 s; policy re-plans every 10 steps).
  Returns steps used, per-arm displacement and gripper opening before/after, stop_reason.

act: Move one or both arms to target poses, then stop. See the robot card for frames.
  arms.<left|right>: position (abs | delta | ref+offset, m), orientation (keep |
  approach+yaw_deg | delta_yaw_deg), gripper (open | close | keep | width_m).
  profile: free | approach | precise. until: reached | gripper_done | max_steps (≤200).
  check_only: plan without moving (0 steps).
  Returns stop_reason, requested vs reached pose, gripper width, outcome, steps left.
```

“何时用 VLA、何时手动”“抓取时先看腕部相机”这类经验写进技能文档。agent 需要时自己读；做消融时也可以单独替换技能文档，不用动提示词和工具描述。

**怎么验证**：先跑 prompt-only 条件（C2，在现有工具上只换 L0–L3 和工具描述），对比当前默认；P1 统一 `act` 后，工具描述按同一写法更新；L1 机器人卡片、L2 成功条件、L4 技能文档各作为单独的消融。看成功数、各工具调用分布、重复失败次数和无效调用比例。

### 实验矩阵

所有条件使用相同的 Fast Subset 场景、模型、步数和时间预算，与前一条件配对比较。

| 条件 | 相对上一条件只改变 |
|---|---|
| C0 VLA-only | 基线 |
| C1 当前默认 | 基线 |
| C2 prompt-only | 提示词和工具描述，现有工具（#1） |
| C3 revised default | #697 / #709、夹爪度量、统一回执、效果判定、图片预算（#2–#6） |
| C4 + 统一 `act` / `locate` | P1 |
| C5 + 观测设置 RGB-D | 观测设置（单独报告） |
| C6 极简工具 + 沙箱工作区 | 工具形态 |
| C7 + 记忆 / 子目标工作流 | P2 |

**报告指标**：成功数和原生分数；对 VLA-only 的 broken / rescued；各工具调用次数和平均每次步数；总耗时和模型耗时；重复失败次数；无效回合及原因。

### 衡量方式

外部基线（RPent、ORA、uni-robot-agent）的结果迟迟出不来，RPent 目前只有 1/10，赢过它说明不了问题，而且等别人的结果会拖慢开发。因此分层衡量：主指标只看一个，开发过程用更快、更稳定的指标指导。

1. **主指标：与自己的 VLA-only 配对比较，并看原生分数。**
   - 参照物是我们自己的 VLA-only：同一套 harness、同样场景和预算，随时可跑。报告 broken / rescued。
   - 成功率之外报告原生分数。RoboDojo 有分档分数（`classify_objects` 为 15 / 40 / 100，对应分对一个、两个、三个篮子），回执里已有 `native_score`；10 个回合时它比 0/1 成功率更能反映进步。
   - 开发集和评测集分开（按 #672）：group 0 调试，group 1 Fast Subset 做判断，group 2 不参与日常迭代，避免对 10 个场景过拟合。
2. **版本对比：自己是否越来越好。** 固定一组回归场景，每个合入 main 的版本跑一遍，与上一版配对比较；要求不退步，进步要求能复现。
3. **过程指标：轨迹是否符合设计。** 从轨迹统计，回放页面可查看：
   - VLA 被放弃前跑了多少步，是否在 VLA 抓取中途插手；
   - 同一失败重复的次数，警告后是否换了做法；
   - 无效、被拒绝、超时调用的比例；
   - 每次调用的平均步数，每回合的轮数、时间、token 和花费；
   - 效果判定的准确率：评测时事后用仿真真值核对“握住 / 抓空”判断（真值只用于评估，不给 agent）。

   这些只用于诊断，不作为优化目标，否则会把 agent 训成“按规矩办事”而不是“把任务做成”。
4. **组件测试：工具本身好不好用。** 不经过 LLM，在仿真里用真值直接测：
   - `locate` 的定位误差；
   - `act` 的到达误差、停滞率，预检判断“不可达”的准确率；
   - 固定物体和位置时一键抓取的成功率；
   - 效果判定的准确率和召回率。

   便宜、方差小、可多次运行，适合 P0 / P1 快速迭代。
5. **上限探测：harness 还有多少空间。** 同一组场景用 GPT / DeepSeek 跑同一套 harness：强模型能做成而 Qwen 做不成，说明 harness 已提供足够能力，瓶颈在模型；强模型也做不成，说明 harness 还不够。结果单独报告，不进成绩表。
6. **外部对比只作参考。** RPent、ORA、uni-robot-agent 的结果出来后照常填入 #672 成绩表，用于对外报告，不作为阶段是否通过的标准。

| 决定 | 看哪个指标 |
|---|---|
| 阶段是否通过（如 M2） | 主指标：group 1 Fast Subset 上与 VLA-only 的配对结果 + 原生分数 |
| PR 能否合入 | 组件测试 + 回归场景不退步 |
| 下一步改什么 | 过程指标 + 轨迹回放 |
| 问题在工具还是模型 | 强模型上限探测 |
| 对外报告 | 主指标 + 外部基线对比 |

## 3. 架构

### 3.1 分层

```
┌──────────────────────────────────────────────────────────────────────────┐
│ AlphaDiana：统一评测入口、benchmark 选择、原生判分、结果入库             │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │ 回合配置（recipe）
┌───────────────────────────────▼──────────────────────────────────────────┐
│ AlphaApollo                                                              │
│                                                                          │
│  ① Agent 运行层      Pi / Claude Code / Codex 适配器                      │
│                      沙箱 + 回合工作区（可选，P2）                         │
│                               │ 工具调用（MCP / extension / 脚本）        │
│  ② 工具网关          唯一入口：授权检查、参数校验、限幅、计步计时、        │
│                      尝试账本、证据记录                                    │
│                               │                                          │
│  ③ 能力服务                                                               │
│     ├ 动作执行器     act：IK、小步执行、档位、停止原因、预检、recover     │
│     ├ 抓取模块       grasp_plan / 执行 / 握持判定                          │
│     ├ VLA 客户端     vla_act → 共享 VLA 服务（#703）                      │
│     ├ 感知服务       RGB-D + 标定采集、locate（SAM3 / 反投影 / 三角化）   │
│     ├ 回执生成       执行结果 + 效果判定 + expect 核对 + 重复检测          │
│     ├ 上下文管理     图片挑选、旧图引用、大结果外置                        │
│     └ 知识           机器人手册、技能文档、记忆（只读 / 可写由条件决定）   │
│                               │                                          │
│  ④ 环境后端          RoboDojo worker（Isaac Sim）、LIBERO、RoboCasa       │
│                                                                          │
│  ⑤ 证据与回放        episode.json → prepare_run.py → 回放页面             │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │
┌───────────────────────────────▼──────────────────────────────────────────┐
│ AlphaCore：进程管理、取消与清理、模型服务、图像处理                       │
└──────────────────────────────────────────────────────────────────────────┘
```

### 3.2 一次动作调用的数据流

```
agent  ──act(arms, profile, until, expect)──▶  工具网关
                                                │ 授权 / 校验 / 预算 / 尝试指纹
                                                ▼
                                           动作执行器
                                    预检 → IK（连续解）→ 每步 1–2 cm
                                    → 关节目标 → 环境 step
                                    → 到达 / 停滞 / 限位 / 超步数
                                                │
                                                ▼
                                           回执生成
                     执行结果（停止原因、请求 vs 实测、步数、剩余预算）
                     + 效果判定（夹爪开口、是否被挡、抬起验证、expect）
                     + 重复检测（与第 k 次相同 → 提示 / 拒绝）
                                                │
                                           上下文管理
                              挑选图片（主视角 + 运动臂腕部）、旧图转引用
                                                │
agent  ◀──────────────── 回执 + 图片 ───────────┘
           同时写入 episode.json → 回放页面可查看每一步
```

### 3.3 模块和现有代码的对应

| 模块 | 现有位置（main） | 主要改动 |
|---|---|---|
| Agent 运行层 | `reasoning/agents/external/agents/{pi,claude_code,codex}.py`；工具模式约束在 `workflows/setup/runtime.py` | agent 仍在主机运行；工作区工具由 Podman 沙箱执行（见 4.3），默认关闭 |
| 工具网关 | `reasoning/agents/external/bridge/`（`mcp_server.py`、`pi_extension.ts`、`environment_socket.py`）；`domains/robotics/tools/executor.py` | 尝试账本、统一计量；脚本调用复用同一入口 |
| 动作执行器 | 小步循环在 `tools/primitives.py`（`_servo_position`）、`tools/control_arm.py`；IK 在 `runtime/backends/robodojo/kinematics.py`（worker 进程内），由 `control.py` 经 RPC `eef_joint_target` 调用 | 统一 `act`；补预检、限制翻译、抓取中心控制点、碰撞检查、`recover`（现状见 3.4） |
| 感知服务 | `tools/inspection.py`（`back_project`、`view_camera_meta`）、`tools/perception.py`（`segment`、`detect_objects`）、`tools/observations.py`；#709 的 RoboDojo 采集 | `locate` 统一入口、三角化、RoboDojo 上的 SAM3 |
| VLA 客户端 | `tools/vla.py`、`tools/review.py` | #697 回执、#703 共享服务 |
| 回执 / 上下文 | `domains/robotics/planning/interaction.py`、`reasoning/agents/observation_history.py` | 统一回执 schema、效果判定、图片策略 |
| 配置 | `examples/robotics/configs`、`docs/domains/robotics/eval_setting.md` | 显式声明观测设置、工具授权、工作区模式、特权信息开关 |
| 证据与回放 | `docs/domains/robotics/replay/` | 回执新字段和尝试账本在时间线中显示 |

### 3.4 动作执行器现状（main `53290db6`）

IK、关节限位、小步执行**已经在我们自己的代码里完成**，不依赖 RoboDojo 或 Isaac；只有最底层的关节位置跟踪（PD）由仿真器完成。`vla_act` 输出关节值，不经过 IK。

```
move_to / control_arm
 → tools/primitives.py      小步循环：每步 ≤3 cm / 0.125 rad；到达、20 步无进展（stalled）、超步数、超时
 → robodojo/control.py      RPC eef_joint_target
 → robodojo/kinematics.py   单步阻尼最小二乘 IK（有限差分雅可比，λ=0.05）
                            本步再限 2 cm / 0.1 rad / 每关节 0.05 rad，裁剪到软关节限位
                            先校验 URDF 正运动学与实测位姿一致（2 mm / 0.01 rad）
 → chunk_step               Isaac 执行 1 个原生步
```

| 能力 | 现状 | 要补的 |
|---|---|---|
| IK | 有：每步局部求解 | — |
| 关节限位 | 有：裁剪，但不告诉 agent | 回执给出余量和“被限位”原因 |
| 构型分支 | 隐式：局部求解自然留在当前分支 | 卡在边界时给出原因 |
| 奇异位形 | 隐式：阻尼防发散，表现为“动不了” | 回执给出原因 |
| 小步执行 / 停滞检测 | 有 | 停止原因细分 |
| 可达性预检 | 无：不可达要等到 stalled 才知道，步数已花掉 | `check_only` |
| 碰撞检查 | 无 | 两臂碰撞、路径低于物体表面（粗略） |
| 控制点 | IK 末端是 link6（手腕法兰） | 在 URDF 链末端加固定偏移，改为两指间抓取中心 |

### 3.5 通用性与扩展

harness 不只针对 RoboDojo。main 上已有统一的后端抽象：`runtime/backends/` 下的 `robodojo`、`libero`、`robocasa`、`vlabench` 都实现同一套 `RobotEpisode` 接口，并通过 `action_capabilities()` 声明支持的动作（RoboDojo：双臂末端位姿或关节位置；LIBERO：OSC 末端增量；RoboCasa：另有移动底盘）。工具也已按后端特化，例如原语工具按手臂名生成参数。

**哪些通用、哪些按 benchmark / 机器人实现**：

| 层 | 归属 | 说明 |
|---|---|---|
| 系统提示 L0、通用技能文档 | 通用 | 只讲循环和规则 |
| 工具描述的模板和措辞 | 通用 | 数字由后端配置填入 |
| 回执格式、效果判定框架、尝试账本、重复警告 | 通用 | 与机器人无关 |
| 上下文管理（图片预算、旧图引用） | 通用 | — |
| 工作区沙箱、机器人库 API | 通用 | 接口通用，实现由后端提供 |
| `act` 接口 | 通用 | 手臂名、档位、`check_only` 是否可用由后端声明 |
| 机器人卡片 L1 | 每种机器人 | 由 URDF 和配置生成 |
| IK 和控制点 | 每种机器人 | 我们的 IK 目前只服务 RoboDojo（原生只收关节位置）；LIBERO 用 robosuite 自带的 OSC 控制器 |
| 夹爪度量 | 每种夹爪 | 指垫几何、开口与关节值换算 |
| 观测采集 | 每个 benchmark | 相机配置，能否提供深度和标定 |
| 任务要求 L2、预算、VLA 模型 | 每个 benchmark | 公开的成功条件、步数上限、VLA checkpoint |

**要避免的风险：不知不觉写成 RoboDojo 专用**。P0 / P1 都先在 RoboDojo 上做，很容易把它的假设写进通用层。约束如下：

1. **能力由后端声明，工具按声明生成。** 后端不支持 `check_only`，`act` 的描述就不出现这一项；单臂机器人就没有 `arms.right`；没有深度就不出现深度相关的模式。不在通用代码里判断“是不是 RoboDojo”。
2. **机器人和任务的事实只放在机器人卡片、任务要求和专用技能文档里**，不写进系统提示和工具描述。双臂、ARX X5、25 Hz、桌面高度、“手臂回初始位”这类内容出现在通用层，就是泄漏。
3. **单位、坐标系和数字从后端配置读取**，不在通用代码或文本里写死（如 50 步、5 cm、0.04 s）。
4. **评审时专门检查**：涉及 L0、工具描述模板、回执格式、`act` 接口的 PR，评审清单加一条“是否引入了 RoboDojo 特有的假设”。
5. **接口按最少假设设计**：`act` 以“若干条手臂 + 可选底盘”为模型，不以“恰好两条手臂”为前提；回执字段按手臂名组织。
6. **检查时机**：P0 的改动靠评审检查；P1 设计 `act` 时对照 LIBERO / RoboCasa 的 `action_capabilities` 做纸面检查；P1 完成后在 LIBERO-Pro 上跑 Single 或 Fast，做第一次正式的跨 benchmark 验证。

**接入一个新 benchmark 要做的事**：

1. 实现后端（或复用已有的）：观测采集、动作执行、`action_capabilities`；
2. 提供机器人参数：URDF、控制点、夹爪模型、初始位姿；原生只收关节位置时再提供 IK；
3. 配置：相机和观测设置、预算、任务要求、VLA 模型；
4. 自动生成机器人卡片，补充该机器人专用的技能文档；
5. 跑通用层的回归测试和一个 Single 档样本。

### 3.6 公平边界

| 能给 agent | 不能给 agent |
|---|---|
| 语言指令、三路 RGB、本体状态 | 物体真值位姿、分割真值、接触真值 |
| 声明过的观测设置：深度、标定 | 成功判定、子谓词进度、任务源码 |
| harness 推导的信息：`locate` 结果、回执、效果判定 | 仿真进程、仓库、任务数据文件 |
| 机器人手册、技能文档、声明过的记忆 | 未声明的跨回合信息 |

每次运行把观测设置、工具授权、工作区模式、记忆快照写进证据，回放页面可以查看。

## 4. 决定与建议

### 4.1 时间预算：模型调用耗时计入（已决定）

- 100 分钟时限包含模型调用耗时，默认**不开启** #705 的扣除开关。
- 基线对齐：所有方法用同一个时限、同一个模型端点；证据里单独记录模型耗时（总量和占比），以及运行时端点的并发情况，便于判断差异是否来自排队。
- #705 的开关保留为诊断选项，结果单独报告，不进成绩表。

### 4.2 观测设置：深度为可选开关，RGB + 标定与 RGB-D 并行维护

| 工作 | 给 agent 的几何信息 |
|---|---|
| URA | 默认 RGB-D + 标定；另有“仅 RGB（保留标定，靠三角化）”和“纯 RGB”两种命名设置 |
| ORA | RGB-D + 标定（`geometry_query`、`mark_point`） |
| RPent | 深度 + 每像素世界坐标图（RoboDojo 上有 `back_project`、`segment`） |
| RoboDojo 官方 / VLA | 只有 RGB |
| 我们 #709 | 提供 RGB 和 RGB-D 两套配方 |

建议：

1. **深度是可选开关**（后端 `enable_depth`，默认关闭）。RoboDojo 官方 ARX X5 配置里 `depth: false`，深度是否属于允许的观测尚未确认（见合规审查）。正式候选使用 RGB 或 RGB + 标定。需要研究度量深度的影响时，另开仿真 RGB-D + 标定诊断组，单列结果，直到官方确认该标注器可用于参赛。
2. **RGB + 标定（多视角三角化或从 RGB 估计深度）始终维护**，保证关掉深度后仍有可用版本；更接近只有普通相机的真机。
3. **纯 RGB** 保留为当前默认和历史对照行。
4. VLA 的输入不变，始终只有 RGB 和本体状态。
5. 成绩表每行注明观测设置；对比工作的行也要核对并注明它实际用的设置。

### 4.3 沙箱与工作区：复用 Math 已有的 Podman 工作区工具

**Math 已经在用这套机制**（`docs/guides/reasoning/external-agent-tool-bridge.md`、`reasoning/agents/external/bridge/`）：

- Pi 的内置工具关闭（`no_builtin`），换成我们自己的同名工具 `read`、`bash`、`edit`、`write`、`grep`、`find`、`ls`（从 Pi 移植，`PUBLIC_TOOL_IDS`），通过 `pi_extension.ts` / MCP 桥提供；Claude Code 同理（`tools: []` + MCP）。
- 这些工具在**共享的 rootless Podman 容器**里执行，工作目录 `/workspace`，在桥进程存活期间持久，先 `write` 再 `read` 能看到；容器禁网，配置摘要写入证据。
- agent 进程本身仍是主机上的普通子进程（要访问模型端点）。项目早先把“整个 agent 关进 Podman / bubblewrap”的启动器删掉了，现在的方向就是**按工具调用隔离**。
- 所以 Math 的 Pi 能读写工作区，但那是容器里的 `/workspace`，不是主机目录。

**robotics 为什么没有**：环境驱动的 tool loop 里，所有调用都经 Environment 套接字走 `Environment.step`；robotics Environment 只发布机器人工具目录（`EVALUATION_TOOL_IDS` 不含工作区工具），所以工作区工具既不在授权里，也没有执行通道。

**Bio 的做法**（`domains/bio/tools/sandbox.py`、`state_runtime.py`、`docs/guides/bio/design.md`）：环境驱动的 tool loop，每次调用都是一次 `Environment.step`，MCP 只负责传输；工具在 Podman 里执行：

- 每类工具一个按摘要固定的镜像，**每次调用起一个新容器**：放入授权的输入，执行一个固定操作，校验结果，生成带回执的证据，然后销毁；调用之间不保留状态。
- 模型只能传经过校验的参数，镜像、入口、路径、资源上限由绑定决定。
- 例外：STATE 大模型用一个**常驻 worker 容器**，避免每次重新加载。
- 加固：禁网、只读根、去掉所有权限、非 root 用户、资源上限。

**三种方式对比**：

| | Bio：每次调用新容器 | Math：共享容器 + `/workspace` | Bio STATE：常驻 worker |
|---|---|---|---|
| 执行内容 | 固定操作，模型只填参数 | agent 自己写的命令和脚本 | 固定的重型模型推理 |
| 调用间状态 | 不保留 | 保留 | 模型常驻，请求间无共享数据 |
| 单次开销 | 起容器，约 0.x–1 s | 很小 | 很小 |
| 适合 | 输入输出固定的重型计算 | 探索式读写、脚本、笔记 | 需要常驻加载的大模型 |

**评测机**：当前两台 RTX 3090 评测机没有 Podman（其中一台还缺 `newuidmap`）；已确认可以安装。

**建议：按工具类型选方式，所有调用都走 Environment（同 Bio）。**

| 工具类型 | 方式 | 理由 |
|---|---|---|
| 工作区工具（`read`、`ls`、`grep`、`find`、`bash`、`write`、`edit`） | **Math 的共享容器，按 Bio 的标准加固** | 要在调用间保留笔记和脚本；一回合上百次调用，每次起容器太慢 |
| 重型模型（SAM3 等感知模型） | harness 服务；需要隔离时学 **STATE 的常驻 worker** | 模型加载慢，不能每次调用重新起 |
| 抓取规划、IK、可达性、定位 | harness 内的可信代码，作为工具或机器人库的只读查询提供 | 我们写的固定逻辑，不需要沙箱 |
| 动作（`act`、`vla_act`） | 仿真 worker | 唯一的动作入口，统一计步和终止 |

工作区容器的具体要求：

1. **一回合一个容器**，回合结束即销毁，避免跨回合泄漏。Math 的容器生命周期跟随桥接进程，接入时要确认它在 robotics 里正好对应一个回合。
2. **按 Bio 的标准加固**：镜像按摘要固定；根文件系统只读，只有 `/workspace` 可写；去掉所有权限、非 root、禁网；CPU / 内存 / 进程数上限；配置摘要写入证据。
3. **挂载内容**：本回合的历史观测（图片、深度、标定）和回执 jsonl 只读挂入，回合中持续追加；机器人手册、技能文档只读；agent 的笔记和脚本写在 `/workspace`。不放物体真值和成功判定。
4. **机器人库**只读安装在容器里，通过挂入容器的 Unix 套接字访问 harness 的只读查询（定位、可达性）；动作仍只能走 `act` / `vla_act`。
5. **接入方式同 Bio**：robotics Environment 的工具目录加入工作区工具，授权里显式列出；Environment 收到这些调用时不推进仿真，转给容器执行并照常记录。不消耗仿真步数，计入轮数和时间，回放时间线可见。
6. **分步开放**：先只授权 `read`、`ls`、`grep`、`find`，再加 `bash`、`write`、`edit`，每步作为单独的实验条件。
7. 安装：在评测机上安装 rootless Podman（含 `uidmap`）。bubblewrap 作为备选：两台已有 0.4.0、普通用户可用，但要在 Core 新增后端，且早先的 bubblewrap 启动器已被移除，不优先。

### 4.4 重复失败：只警告（已决定）

harness 检测到相同的尝试再次失败时，在回执里警告并附上尝试摘要，不拒绝执行，决定权留给 agent。
