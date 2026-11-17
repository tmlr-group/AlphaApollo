# RoboDojo Agent Track 评测协议与合规核对

核对日期：2026-11-16

依据：
- 官方协议 https://robodojo-benchmark.com/leaderboard/protocol （Agent Track Rules 第 1–9 条）
- 官方任务规范 https://robodojo-benchmark.com/leaderboard/detail-description

协议原文以英文版为准；本文是摘要和解读，有歧义时以原文为准。

## 1. 协议要点

### 1.1 agent 能拿到什么

| 类别 | 允许 | 不允许 |
|---|---|---|
| 任务文本 | 当前任务的官方 **Detail Description** 原文（协议称 `obs["extra_info"]["detailed_instruction"]`），包括其中的评分表、中间完成条件和收尾要求；对所有任务完全相同的通用系统提示 | Detail Description 以外的任何任务相关文字：评分器的实现细节（指标定义、阈值、容差、公式、判定逻辑）、任务提示、示例、示范、流程说明、固定答案或坐标、按任务总结的经验 |
| 观测 | RGB 图像、机器人本体状态、相机内参和外参、动作执行结果、官方控制信号，以及由这些数据计算出来的结果 | 仿真器真值、未公开的物体位置 / 位姿 / 状态、隐藏元数据、评分器内部状态、评测答案、通过特权仿真接口获得的信息 |
| 组件 | 跨任务通用的技能库、harness、VLA、VLM；官方提供的运行时接口 | 按任务名、task_id、seed、layout 或物体身份选择的专用代码、提示、记忆或流程 |

上述限制覆盖整个提交系统：agent、harness、工具、子 agent、VLA/VLM、记忆、检索和外部服务。禁止的信息不能通过任何组件直接或间接影响动作选择。

### 1.2 不允许的行为

- 自行重置环境、恢复或扩大动作预算、修改环境或评分器、伪造成功、绕过官方终止条件。
- 重跑单个任务来提高分数，或只报告成功的那次。
- 用某个任务的失败、分数、轨迹、执行记录或总结，构造之后回合的行为。
- 把单个任务的流程、轨迹或动作脚本包装成 skill、lesson、recipe、memory 或知识条目。
- 评测期间由人提供任务相关的指导、选择动作或修改决策组件。

### 1.3 回合隔离

> Each evaluation episode must begin from the same frozen submitted system state, with fresh episode-local memory. Information generated during one episode must not influence action selection in any other episode, including concurrently running episodes.

### 1.4 开发与提交

- 正式评测前，可以开发和改进与任务无关的 harness、通用技能、VLA/VLM 和模型配置。前提是开发过程不写进任务专属的答案、流程或轨迹。
- 在广泛任务上做汇总式开发是允许的，但得到的系统必须不依赖任务身份也能复用。
- 提交前冻结。所有任务使用同一套提示、harness、模型、代码、配置和技能库。
- 提交时需要提供：
  - 源码、配置和依赖环境；
  - 固定的 harness、工具、记忆和上下文组装流程，用以证明 Detail Description 是唯一的任务相关提示；
  - 技能库清单；
  - 公开的开发和评测日志。日志中不能包含未披露的仿真真值或特权信息。
- 官方会在隐藏 layout 上复测，用来发现过拟合或针对公开 layout 的人工调参。如果隐藏 layout 和公开 layout 的成绩差别显著，该提交无效。
- 违规的结果会被标 `*`、单独展示，或不被认可为合规的 Agent Track 结果。

## 2. “不能用真值判定”是什么意思

这里有两种不同的判定，不要混淆。

**评测判定：这一回合算不算成功、得几分。** 始终由 RoboDojo 官方评分器使用仿真真值完成，完全合规，成功率和 native_score 都来自这里。评分器在评测侧运行，结果不回传给正在执行任务的 agent。

**agent 在回合中的自我判断：抓住了吗？这一步做完了吗？该不该结束？** 协议限制的是这一种。agent 只能依据真实机器人上也能获得的信息：

- **RGB 图像**：由模型或 VLM 判断物体是否已经在目标位置；
- **本体测量**：夹爪开口、关节角、末端位姿，例如闭合后开口仍有几厘米，说明夹住了东西；
- **动作回执**：动作是正常到位，还是受阻、停滞或用尽步数；
- **标定几何**：用相机内参和外参从图像推算位置；
- **官方控制信号**：回合已结束。只告诉 agent 结束了，不附带成功或失败。

不合规的做法：在回合中调用 `is_success()`；读取评分器的分数或子谓词，例如“分数还是 40，说明还有一个篮子没完成”；从仿真器读取物体真实位姿再去抓。

### finish() 的语义

- agent 调用 `finish()` 表示“我认为做完了”。评测侧随即做最终检查，结果计入成绩。
- 最终结果属于评测侧。回合封存后 agent 不能再行动，此时把结果告诉它没有实际影响。但以下做法都不允许：
  - 先 finish 看结果，失败了再继续做；
  - 必须评分器先确认成功，才允许 finish；
  - 把结果写入记忆、带到以后的回合。

一句话：成功由评分器判定，结果只给评测侧；agent 在回合中只能凭自己看到和测到的东西做判断。

### 允许的真值用法：离线评估

开发阶段可以用仿真真值离线检验工具和 agent 判断的准确度。例如定位误差、抓取成功率，或者“agent 说抓住了”的那些时刻实际有多少真的抓住了。前提是真值只作事后标签，不进入 agent 的运行路径；公开日志中不能包含未披露的真值。

## 3. 多轮进化

### 评测时：不允许

“这一轮用完步数或 agent 自判结束后，带着本轮经验开下一轮”不合规。即使完全不使用评分器、只用 agent 自己的判断也一样，因为这属于把同一任务的经验带入后续回合（见 1.2、1.3）。协议担心的不只是偷看答案，还有在测试题上反复练习。

### 允许的两种进化

1. **回合内的闭环纠错。** 在同一回合、同一份步数预算内，发现没抓住可以重抓，发现放错可以挪回。不重置环境，回合结束后不带走任何信息。
2. **开发阶段的离线进化。** 正式评测前，在开发数据上反复运行、分析失败，改进 harness、通用技能、提示词或 workflow，也可以做自动进化。产出必须是与任务无关的通用系统；评测时冻结。

### 用部分探索数据做开发阶段进化

可以，条件如下：

1. **探索数据要广，并与评测分开。**
   - 优先选不参与评测判断的任务和场景，例如 Fast Subset 以外的 RoboDojo 任务，或各任务的 group 0。
   - 不要只在要评测的少数任务上反复进化，否则产出很容易变成这些任务的专属经验。
   - group 1 和 group 2 不参与进化。
2. **产出只能是通用能力**，例如：
   - 抓取后用抬起验证是否握住；
   - 通用的提示规则；
   - 工具改进；
   - 通用 workflow。

   产出中不能出现任务名、物体名、坐标或某个任务的步骤顺序。用自动检查扫描这些字段，再加人工审查。
3. **在没见过的任务和场景上验证。** 留一部分任务完全不参与进化，用它们对进化前后的版本做配对比较。有提升才说明学到的是通用能力。这对应官方的隐藏 layout 检查。
4. **保留记录**：使用了哪些数据、每一代改了什么、最终版本对应哪一代。
5. **评测时冻结**：每个回合都从同一个冻结状态开始，不再继续学习。

如果进化只用了 Fast 那 5 个任务的 group 0，那么在 group 1 上的提升只能说明泛化到了新 layout，不能说明泛化到了新任务，汇报时需要注明。

## 4. 我们当前做法的核对

核对对象：AlphaApollo main `579a2a9f`，以及 Codex 的 open PR 分支。

| 项目 | 状态 | 说明 |
|---|---|---|
| 回合中不给模型成功判定或分数 | ✅ 合规 | 给模型的 `environment_success` 一直为 null，accepted finish 之后也是（`1487a3f5`）；native_score 不给模型 |
| `stop_review` | ✅ 合规 | 回合进行中成功字段固定为 None，只在官方终止后读取；目前只在一个 LIBERO workflow 配置里启用 |
| 组件测试使用真值 | ✅ 合规 | 只作事后标签，不进入 agent 路径 |
| 任务文本 | ⚠️ 给少了 | planner 收到的是 RoboDojo 原生短指令 `task_description`，不是官方 Detail Description，缺少评分表和收尾要求（例如“松开夹爪、双臂回到初始位姿”）。不违规，但损失了允许提供的关键信息。RoboDojo 公开代码（`RoboDojo-Benchmark/RoboDojo@f57e163`）里还没有 `detailed_instruction` 字段，需要从官方任务规范页保存原文和 SHA256 |
| 深度（#709） | ⚠️ 未确认，作为可选开关 | 深度来自给 Isaac 渲染管线额外挂的 `metric_depth` 标注器。官方 `env_cfg/arx_x5.yml` 里 `depth: false`，允许的观测清单也没有深度。处理方式：深度做成可选开关（后端 `enable_depth`，默认关闭），在官方明确许可这一标注器之前，正式候选使用 RGB 或 RGB + 标定。可用多视角三角化或通用模型从 RGB 推算深度；开启仿真器度量深度的结果单列为 RGB-D 诊断对照。协议用的措辞是“包括”，不是穷举，如需确定可以问官方委员会 |
| 跨回合记忆（#749、#678 的跨回合部分） | ❌ 不能进主成绩 | 只能作研究对照 |
| 当前任务文本（[#742](https://github.com/tmlr-group/AlphaApollo/pull/742) 候选实现） | 按本回合绑定 | 读取当前官方观测的 `extra_info.detailed_instruction`。旧版后端缺少这个字段时，读取经摘要校验的当前任务官方说明，未收录的任务或变体报错。配置不能追加 `public_requirements`。 |
| main 中按任务写的 RoboDojo 提示 | ✅ 未发现 | |
| 开发流程（group 0 迭代，group 1 判断） | ✅ 合规 | 前提是只改进通用能力，并保留开发日志 |

## 5. 外部基线核对

方法：只读代码，未运行。下文的“第 N 条”指官方协议 Agent Track Rules 的第 N 条。证据格式为“文件:行号”，路径相对于各仓库中注明的目录。“确认”表示直接读代码得到；“推断”表示根据代码结构判断，没有逐行验证。

### 5.1 结论

| 基线 | 默认设置是否合规 | 违规项 | 待确认项 |
|---|---|---|---|
| RPent（`RLinf/RPent@38a6dbd`） | **不合规** | R1 回合中向 agent 暴露评分器的成功判定，并让 agent 据此停止；R2 按任务追加隐藏元数据；R3 跨回合使用按任务的 recipe 记忆 | 仿真深度；使用仿真器内部的 IK 和路径规划器 |
| ORA（`hao-ai-lab/ORA@4d7a26f`） | **不合规** | O1 用工具向 agent 返回评分器结果，并用它控制 finish；O2 按任务追加依据评分器源码编写的完成条件；O3 multi-round 模式跨轮保留经验（默认关闭） | 仿真深度 |
| URA（`Open-RUA/uni-robot-agent@1c31cbb`） | **不合规**（违规程度最轻） | U1 按任务名追加自写的补充说明，默认开启 | 阈值文件是否进入 prompt；补充说明是否超出官方原文；深度未核查 |

三家给 planner 的任务文本都是 RoboDojo 原生短指令，不是官方 Detail Description。这一点不算违规，但都少了允许提供的信息。

### 5.2 RPent

路径相对于 `robots/robodojo/`。默认运行的是 dev（评测）模式。仓库里有一个更严格的 eval-fair 模式，但它只能通过 `--planner flash` 打开，而 RoboDojo 拒绝 Flash（`robot_spec.py:234-237, 379`），所以这个提交上实际跑不了。

**R1 回合中暴露成功判定（确认）。违反第 1 条（评分器状态不得暴露给 agent）和第 6 条（不得使用评分器内部状态）。**
- 每执行一个动作，环境都轮询 `env.is_success()`，并把结果写进步骤状态：`agent_support.py:256-260`、`rlinf_env.py:282-289`；dev 模式下 `terminated = success`：`rlinf_env.py:330`。
- 动作工具的结果以 `episode_status.success` 和 `stop_reason: "native_success"` 的形式返回给 planner：`primitives.py:106-111, 175-191`；`view_env_state` 也返回同样的记录：`tools.py:52-62`。
- 提示词要求 agent 据此行动：“If native success is reported, stop motion immediately, including any planned return”：`prompts/evaluate.py:178-179`，另见 128-129、195。
- 合规的部分：`solved()` 和 `evaluation_metrics()` 在回合结束后读取成功和分数，写入 `result.json`，属于评测侧（`toolkit.py:139-154`）。

**R2 按任务追加隐藏元数据（确认）。违反第 1 条（只允许 Detail Description）、第 4 条（任务身份不得决定提示内容）和第 6 条（隐藏元数据）。**
- 用户提示中包含任务名、seed、layout，以及“scene (static hint)”：`prompts/user.py:19-25`。
- 这个 static hint 是从任务配置 YAML 解析出来的物体标签列表，按任务名选择：`tasks.py:44-63`、`robot_spec.py:380, 406`。

**R3 跨回合的按任务 recipe 记忆（确认，w/ mem 变体）。违反第 3 条（回合必须从同一冻结状态开始，不得把任务专属的轨迹或总结带入之后的回合）和第 4 条（不得把单任务流程包装成 recipe 或记忆）。**
- 评测提示要求 planner 读取 `task-specific/{task}_s0_l0.json`、对应的 `_recipe.jsonl` 和 `task-family_..._t{task}.md`：`prompts/evaluate.py:198-236`；读取哪一份由任务名决定：`robot_spec.py:403`（`reference_tag = f"{args.task}_s0_l0"`）。
- recipe 只在评分器报告成功时才导出，等于用评分器筛选经验：`toolkit.py:246-292`。成功回合默认自动并入记忆库（`--auto-merge-memory` 默认 True）。

**待确认。**
- 深度：取自开启了深度的 `get_obs` 相机输出（`rlinf_env.py:159-168`），不在官方 ARX X5 默认配置内（见第 4 节）。
- 运动规划调用仿真器内部的 IK 和路径规划器，其中包含桌面模型（`agent_support.py:393-465`）。如果这个桌面模型取自仿真场景，而不是从观测估计出来的，就属于特权信息。

### 5.3 ORA

路径相对于 `ora/`。

**O1 用工具返回评分器结果，并以此控制 finish（确认）。违反第 1 条（评分器状态不得暴露）和第 6 条。**
- RoboDojo 工具集里有 `check_task`：`policy/tool_surfaces/robodojo_closed_skills_v1/robodojo_placement_closed_skills_v2-manifest.json:21, 138`。它的帮助文本称其为对 “trusted RoboDojo checker” 的只读调用，并要求 agent 在 `finish_episode(outcome=success)` 之前必须调用：`robodojo-backend-help-v2.json:13`。
- 该工具返回来自环境状态的 `task_success`：`agent/tools/runtime/lifecycle.py:67-75`、`orchestrator/episode_observation.py:70-77`。
- 如果 `check_task` 没有返回 true，`finish_episode(success)` 会被拒绝：`agent/tools/finish_task_check.py:46-80`。
- 回合结束后，agent 还会多一轮，看到终止原因是 `official_success` 还是 `official_failure_latch`：`orchestrator/episode_terminal.py:104-112`、`environment/benchmarks/robodojo.py:617-622`。
- 影响有限的地方：`task_success` 只有在回合已经以官方成功结束后才可能为 true，agent 无法用它在中途探测进度。但评分器的结果仍然暴露给了 agent，并控制着它的结束动作，按条文属于违规。

**O2 按任务追加依据评分器源码编写的完成条件（确认）。违反第 1 条（不得补充 Detail Description 未写明的评分实现细节或判定逻辑）和第 4 条（任务身份不得决定提示内容）。**
- 按任务名挑选“completion contract”：`agent/composition/task_contract.py:75, 91`（登记表 `task-contracts/registry-v8.json`），并追加到 planner 的任务提示中：`orchestrator/defaults.py:172-186`。
- 审查记录显示，这些条件是对照评分器源码写的：记录里引用了 `run_reward_lines`、`run_reward_sha256`，并描述了评分器的判定方式，例如 `direct_check: "pairwise horizontal distance and positive vertical separation..."`（`reviews/stack_blocks-review-v2.json`）。
- 例子：push_T 抬起方块即永久失败（`push_T-completion-v2.md:8-10`）；hang_mugs 哪个挂钩方向算数（`hang_mugs-completion-v2.md:10-15`）。
- 其中“所有任务结束时双臂回到复位位姿”（`boundary-v2.md:45-52`）在官方 Detail Description 里本来就有，这一条本身不违规。其余条目是否超出官方原文，没有逐条比对。

**O3 multi-round 模式跨轮保留经验（确认，默认关闭）。违反第 3 条。**
- “persistent multi-round session” 会把 AgentSession 的上下文带到下一轮：`orchestrator/round_isolation.py:3-4, 110`；每轮开头提示 agent “retain useful experience”：`orchestrator/episode_loop.py:258-265`。
- 默认只跑 1 轮（`orchestrator/robodojo_spec.py:329`），但 `--rounds K` 可用（`suite_queue.py:459`）。只要轮数大于 1，就不合规。

**合规的部分。** 分割和定位由模型服务在 PNG 图像上完成（`agent/model_services/grounding_grasp.py:69-73`）；没有发现 agent 工具访问仿真器的场景、layout 或 reward 管理器；相机外参属于允许的标定信息（`environment/backends/robodojo/observation.py:37`）。

**待确认。** 深度取自 `get_obs()["vision"]` 中的 `distance_to_image_plane`：`environment/backends/robodojo/observation.py:84-108`。

### 5.4 URA

路径相对于 `uni_robot_agent/`。

**U1 按任务名追加自写的补充说明，默认开启（确认）。违反第 1 条（Detail Description 是唯一的任务相关文本）和第 4 条（任务身份不得决定提示内容）。**
- `load_task_requirements(task)` 按任务名读取 `resources/prompts/robodojo/instruction_supplements.json`，并追加到 planner 的提示中：`integrations/robodojo/prompt.py:11-26, 62-63`。
- 开关 `include_extra_task_requirements` 默认为 True：`integrations/robodojo/__init__.py:9, 22, 40`。
- 影响较轻的地方：抽查的条目与官方原文重叠。例如 classify_objects 的补充是 “At completion, return both arms to their initial positions and orientations.”，官方 Detail Description 里有同样的要求。如果把这些补充换成官方原文，这一项就合规了。54 个任务的补充有没有超出官方原文，没有逐条比对。

**待确认。**
- `resources/prompts/robodojo/task_requirements.json` 写有评分器阈值，例如 classify_objects 的“每个位置轴误差在 15 cm 以内、姿态误差在 20° 以内，在 native link6 处评估”。如果它进入 prompt，就违反第 1 条。按 `prompt.py:11` 读取的路径判断，进入 prompt 的是 `instruction_supplements.json`，不是这个文件（推断）。
- 深度：未核查。

**合规的部分（推断）。** 没有发现回合中途暴露成功或分数。`outcome()`（含 `task_success`、`native_score`）只在 `finish()` 封存回合后返回：`integrations/robodojo/environment/adapter.py:407-432`。

### 5.5 对比时的处理

在 #672 中与这三家比较时，需要注明上述条件差异：RPent 和 ORA 都使用了评分器信息和按任务的文本，RPent w/ mem 还用了跨回合记忆。我们不照搬这些做法。

## 6. 需要采取的行动

1. 把 planner 的任务文本换成官方 Detail Description 原文，每个任务一份，记录来源和 SHA256。换文本后，planner 条件的基线（C0b、C1）需要重跑；VLA 的指令保持不变（#730）。
2. 深度为可选开关：每条结果声明观测设置（RGB / RGB + 标定 / 仿真 RGB-D）。在官方明确许可该标注器之前，仿真 RGB-D 仅作诊断对照；正式候选保持关闭。
3. 所有任务共用同一套系统提示、工具描述和技能文档。每回合只注入当前任务的官方 Detail Description，来源和回退版本应可核对。
4. 跨回合记忆、评测时多轮进化只作研究对照。
5. 开发阶段进化要使用与评测分开的探索集，产出要经过通用性检查，并在未见任务上验证。
6. 保留版本和开发日志，以备提交榜单时公开。
7. 待确认：深度是否属于允许的官方观测。可以发邮件到 RoboDojoCommittee@gmail.com 询问。
