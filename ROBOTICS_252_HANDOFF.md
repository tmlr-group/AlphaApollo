# AlphaApollo #252 机器人架构交接（本地文件）

更新时间：2026-08-16

## 当前 PR 状态

- #254：执行契约、机器人 schemas、语义工具基础和 `FakeBackend`。
  - https://github.com/tmlr-group/AlphaApollo/pull/254
- #257：`RobotEnvironment`。
  - https://github.com/tmlr-group/AlphaApollo/pull/257
- #258：LIBERO、RoboCasa、Remote backend 和 RPent-compatible HTTP transport。
  - https://github.com/tmlr-group/AlphaApollo/pull/258
- #259：当前 integration PR，已推送并创建。
  - https://github.com/tmlr-group/AlphaApollo/pull/259

本文件只保留在本地，不属于 #259 的提交内容。

## 已完成

- `RobotBackend`、`RobotTask`、`RobotObservation`、`RobotAction`、`RobotTransition` 等 canonical contracts。
- `FakeBackend`、LIBERO、RoboCasa、Remote backend；Remote 使用 RPent-compatible HTTP RPC。
- `RobotEnvironment` episode lifecycle、turn/step budget、backend-authoritative termination。
- `vla_act`、`segment`、`detect_objects` provider-neutral semantic tools。
- VLA action 必须经过 `RobotBackend.execute`；agent 文本和 `finish(success)` 不能伪造成功。
- `ToolCatalog` preflight validation；catalog error 不生成 execution audit record。
- `WorkflowInput.task_payload` 与 prompt-visible `metadata` 分离，私有 payload 不进入 prompt。
- public dataset 与 private sidecar 按 id join，并支持 `robot_task` envelope。
- generic Workflow 已可通过 fake robotics resources 跑通 backend 判定成功的闭环。
- 资源构造失败时会清理已经创建的 backend/provider。

## 验证

A800 / Python 3.10：

```text
1682 passed, 24 skipped
ruff check: passed
ruff format --check: passed
```

## #259 后续工作

1. ✅ 在 `alphaapollo/workflows/resources.py` 增加 production resource composition：
   `backend.type = libero | robocasa | remote`，并接入 `ArtifactStore`/artifact loader。
2. ✅ 接入 `MCPVLAProvider`、`MCPPerceptionProvider` 的 Streamable HTTP client 创建和 close 生命周期。
   RPent 原生 provider adapter 也已接入：`type: rpent` 将 `predict`/`segment` HTTP RPC
   映射到现有 `VLAProvider`/`PerceptionProvider`，并从 `ArtifactStore` 注入 PNG 图像。
3. ✅ 添加 issue 要求的 `examples/robotics/`：
   `configs/libero_demo.yaml`、`services/sam3_server.py`、`services/vla_server.py`、
   `configs/libero_rpent.yaml`、`serve_local.sh`、`stop_local.sh`、`run_libero_demo.py`。
4. ⏳ 在 A800 实际启动 RPent/LIBERO、RoboCasa 和 MCP 服务，补真实端到端测试。
   当前已完成两个 MCP demo service 的真实 client smoke test；RPent adapter 已完成协议级测试，
   但 A800 的 `alphaapollo-vla` 环境缺少 RPent env server 所需的 `rlinf`/`libero` 依赖，
   因而 LIBERO/RoboCasa 服务仍待可用 endpoint/数据。
5. ⏳ 等待 environment、LIBERO preprocessing、RoboCasa preprocessing 负责人确认最终接口和数据路径后，更新 demo 配置。

## 2026-08-16：LIBERO backend 改为进程内直连（去 RPent 化）

- `backends/libero.py` 重写：`LiberoBackend` 不再经 `RobotRpcTransport`/RPent RPC，
  直接懒加载 `libero` 包，用 `OffScreenRenderEnv` 在进程内打开模拟器。
- 任务契约对齐 PR #260 的 `env_payload`：消费 `suite / task_order_index / task_index /
  task_name / problem_folder / bddl_file / init_states_file / initial_state_index`
  （`demonstration_*` 可选），并对 suite 内的任务做 name/bddl/language 交叉校验。
- `workflows/data.py` 的 `robot_task` envelope 修正：`benchmark`、`environment_version`
  从 env_payload 读取（#260 明确 `source_id` 只是 provenance，不再当 benchmark 用）。
- `resources.py`：libero backend 配置项改为
  `camera_height / camera_width / max_episode_steps / environment_version /
  image_orientation(raw|upright|rotate_180) / settle_steps`，不再有 endpoint。
- 支持 action chunk：`arguments.values` 可以是单个 7 维动作或 7 维动作列表，
  终止后剩余动作不再执行；success 仍只来自 `env.check_success()`。
- 删除 `examples/robotics/configs/libero_rpent.yaml` 及其测试；demo 数据/README 更新。
- `_encode_png` 修为 `imageio.v3`（v2 不支持 `"<bytes>"` URI）。
- 验证：本地 920 passed（4 个失败为本地缺 hydra，改动前已存在）；A800 真机冒烟通过
  （libero_spatial task 0：reset/50 init states、双相机 PNG artifacts、proprio、
  单步+chunk、time_limit 截断、clean close），A800 单测 10 passed。
- A800 渲染配方：`LD_LIBRARY_PATH=/data/zhida/gl-shim MUJOCO_GL=egl
  MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0`，用 `/data/zhida/envs/rpent` 的
  python（它装了 libero；alphaapollo 缺的 pydantic 装在
  `/home/zhidazhou/AlphaApollo-libero-native/.deps`，PYTHONPATH 挂载）。

## 2026-08-16（二）：in-process LiberoBackend 上移到 #258，#259 收缩为纯集成

- 依据 issue #252 总树，`backends/libero.py` 本就是 LIBERO 直连实现的规定位置
  （`remote.py` 才是可选远程适配器），concrete backends 切片归 #258。
- 已在 #258 分支（`feat/robotics-backends-v3-main`，本地 worktree
  `AlphaApollo-robotics-backends-v3-main`）提交 `91d5d579`：撤掉 RPent RPC 版
  `LiberoBackend`，替换为 in-process 版 + 新测试；PR body 已同步更新并留了说明评论。
- #259 分支已 merge 更新后的 base（merge commit `f73b1c9f`）并推送；
  PR #259 diff 现在不再含任何 libero 文件（19 个文件，纯集成）。
- 遗留：`tools/robotics/rpent.py`（RPent VLA/感知 provider 适配器，未跟踪文件）
  仍在 #259 工作树中，是否一并去掉待定——MCP provider 已是默认路径。

## 2026-08-16（三）：rpent provider 适配器删除，#259 已提交推送

- 删除 `tools/robotics/rpent.py`、`resources.py` 的 `type: rpent` provider 分支
  （含 `mode` 选项）、`__init__.py` 导出和相关测试；provider 远程传输只剩 MCP。
- #259 提交 `a7af20ac`（integration slice：envelope 修正、in-process libero 组装、
  MCP provider 生命周期、examples/robotics/ 含 demo 数据）已推送，PR body 已更新。
  注意 `examples/robotics/data/*.jsonl` 被 `.gitignore` 的 `data/` 规则匹配，
  是 `git add -f` 强制加入的。
- A800 验证（`alphaapollo-vla` env，需 `export PATH=/data/zhida/envs/alphaapollo-vla/bin:$PATH`
  否则 workspace 工具测试因裸 `python` 不在 PATH 而挂 18 个）：
  全量 1696 passed / 24 skipped；真机冒烟复验 SMOKE PASS。
- 栈内仅存的 rpent 字样：`backends/remote.py` + 其测试（通用 RemoteBackend 的
  RPent 兼容 HTTP 协议，#252 架构树规定的可选远程适配器，非 LIBERO 依赖）。

## 2026-08-16（四）：pi0.5 真实闭环 demo

- pi0.5 MCP VLA 服务：`examples/robotics/services/pi05_vla_server.py`（已提交 `1c5558a6`）。
  A800 上跑在 GPU 3、端口 18010，vla env + `.deps-vla`（mcp 1.x），
  checkpoint `/data/zhida/models/hub/models--RLinf--RLinf-Pi05-LIBERO-130-fullshot-SFT/snapshots/6222…`。
  关键预处理：state = eef_pos+quat2axisangle+gripper_qpos（8 维）；训练图像 = 原始
  buffer 旋转 180°，服务端按 `--stored-orientation upright` 做 `[:, ::-1]` 还原。
- 感知 fixture 18003；LLM = MaaS qwen3-vl-plus（key 只在 A800 本机，
  配置 `examples/robotics/configs/libero_a800_pi05.yaml`，不提交）。
- 修复：`environment/robotics/projection.py` 的 `observation_to_payload` 只解冻
  最外层 metadata，嵌套 MappingProxy 导致 `json.dumps` 崩（fake backend 平铺
  metadata 测不出来）。已修 + 回归测试（注意该文件属于 #261 的切片，需知会）。
- 首次完整跑通（8 轮）：机制闭环成立（sim_steps 逐轮增长、图像/工具结果回流），
  但 8 轮只执行 9 步，`max_turns` 终止。已把两处 max_turns 提到 60、prompt 明确
  "反复调用 vla_act(max_actions=5)"，60 轮运行进行中。

## 2026-08-17：真 SAM3 感知接入 + 工具全量真机验证

- 60 轮图像窗口版 demo 完整跑完（无 API 400）：四个工具全部被 agent 真实调用且
  全部 ok（vla_act×14、detect_objects×3、segment×2、finish×4）；finish×4 而
  episode 仍以 max_turns 终止，实证 success 只能来自环境 oracle。未达成
  env_success 属于策略质量问题（60 轮仅 14 次执行），交给 evolution。
- 真 SAM3 服务：`examples/robotics/services/sam3_hf_server.py`（commit
  `1b8bbcd3`），transformers 原生 Sam3Model/Sam3Processor，模型
  `/data/zhida/models/sam3`（HF 格式 6.9GB，已下全）。A800 上跑在 `sam3` env
  （CPU torch）+ `.deps-sam3`，端口 18004；真实帧冒烟通过（"the black bowl"
  score 0.54 box/质心合理，"plate" 0.79）。items 只回 box/score/mask 统计，
  不回 mask payload（防止撑爆 planner 上下文）。
- `libero_a800_pi05.yaml` 感知端点已从 fixture(18003) 切到真 SAM3(18004)，
  perception timeout 提到 120s（CPU 推理）。至此 demo 栈全真：qwen3-vl +
  pi0.5 + SAM3 + 进程内 LIBERO。
- RoboCasa：`robocasa.py` PNG 编码修复（#258 `9c24c57c`）；真机冒烟脚本已备
  （AddIceCubes 快照行），等资产装到 assets/objects 后跑（探针已挂）。
  资产在 /data0/zhida/robocasa_assets 下载中（Box 分片、钉 IP）。

## 2026-08-17（二）：RoboCasa 真机补齐完成

- 资产就位（23GB，objects 软链 /data0）后真机冒烟 PASS：AddIceCubes 场景重建、
  三路相机 PNG artifacts、12 维动作步进、time_limit 截断、clean close。
- 修出两个真 bug（都已提交 #258 并 merge #259）：PNG 编码 imageio.v2
  （`9c24c57c`）、tuple 动作使 robosuite mobile-base 控制器 `.copy()` 崩溃
  （`03d6b88b`，转 ndarray + 无 numpy 测试回退 list）。
- workflow 链路 demo 跑通（qwen planner + fake 12 维 VLA + 真 backend）：
  6 轮全执行，vla_act×4 / segment×1 / detect_objects×1 全 ok，max_turns 终止。
- 提交 `38e63104`：`examples/robotics/configs/robocasa_demo.yaml` +
  demo 数据两行（git add -f 过 data/ 忽略规则）+ README RoboCasa 段 + 示例加载测试。
- ⚠️ 数据版本漂移（报给 #256/CatWongCoi）：committed 快照在旧版本生成，
  同 seed 在 921c9a5 上采样出不同指令（"three ice cubes" vs 实测 "two"），
  backend fail-closed 校验正确拦截。**370 任务快照需在最终环境版本上重新生成**；
  A800 上那份 patched prepared dataset 的指令同样对不上，本次 demo 用实测指令
  修了单行副本（/tmp/alphaapollo_robocasa_demo/*_1.jsonl）。

## 2026-08-17（三）：recovery 缺口修复 + 任务书 acceptance 全部闭环

- 排查发现这不只是缺测试：provider 运行时异常会穿透 `ExecutorToolBridge` 被
  `RobotEnvironment` 当 `_internal_failure` 杀掉整个 episode——issue 验收点 4
  （failure 后同 episode 内恢复）在该路径上未实现（真机没暴露纯属 pi0.5/SAM3
  没失败过）。
- 修复（#254 `d76b1638`，沿栈 merge 到 #258/#259）：在语义工具边界把
  provider/backend 异常转成 `exit_code=1` 的失败 ToolResponse（stderr 带类型化
  原因）；planner 下轮看到 ok=false 可重试。catalog 预检/路由错误保持原类型化
  路径；错误路由（wrong tool_id）仍然 raise（内部不变量违约）。
- 测试：语义单测 ×2（vla/perception provider 抛错 → 可恢复响应）+
  test_main 的端到端 recovery 测试（首个 vla_act 失败 → episode 继续 →
  第二次成功 → task_success；#259 `f3357fcc`）——这是第一个真正执行
  "episode 中途工具失败" 全链路的东西。
- 至此任务书 acceptance criteria 5/5 全部闭环。A800 副本已同步；#254 CI
  重跑中（wheel 已过）。

## 2026-08-17（四）：工具箱 4→10，真机全验证

- #254 `08f62da9`：新增 `tools/robotics/inspection.py`（view_env_state /
  view_camera_meta）+ `primitives.py`（set_gripper / retreat / move_to /
  rotate_wrist，纯 Python 数学、proprio 闭环伺服、yaw 用 atan2(R10,R00) 防
  欧拉翻转）；#258 `aaa47866`：两个 backend 观测发布相机内外参。
  rpent 的 pi0_* 命名按 #252 裁决不移植；rotate_pitch/move_pose/back_project
  推迟（姿态图表翻转 / 深度 artifact 依赖）。
- 沿栈 merge（#259 `a06fb982`，__init__ 冲突手工并集解决）。
- 验证：本地相关套件绿 + ruff 绿；A800 全量 1715+1 passed（那 1 个是
  examples 同步遗漏，补 rsync 后过）；**真机原语冒烟 PASS**：真实内参
  （fx=154.5/cx=64 与 128px 自洽）、move_to ±5cm 收敛 7mm/9 步、
  rotate_wrist 0.4rad 收敛 0.0199/16 步、retreat 8cm 收敛 8.6mm/11 步。
- #254 CI 全绿、body 已更新至十工具 scope。demo 配置尚未授权新工具
  （roles.tools 未加），等要跑混合策略 demo 时再加 + prompt 改写
  （RPent guides 的 hybrid 策略可作模板）。

## 2026-08-17（五）：🎉 首条真实成功轨迹 — task_success

- 五组消融定位瓶颈：planner（qwen3-vl）无论 prompt 纪律/tool_choice 施压都
  只肯少量调用工具（required 甚至诱发 finish×13 摸鱼 + max_actions=1 退化）；
  解药是 v0 `_pi0_pick` 的 chunk-loop 设计。
- `vla_act` 升级为 multi-chunk（#254 `847a42aa`）：一次调用在 max_actions
  预算内循环 predict→execute（每 chunk 用最新观测，done 即停），默认 25 步。
- **结果：4 次 vla_act、87 仿真步、`task_success`（环境 oracle 判定）**——
  issue #252 闭环 demo 的完整成功实证。黄金轨迹归档于
  `/data/zhida/saves/alphaapollo-vla/runs/libero_vla_multichunk_SUCCESS_20260817/`。
- 同日：工具描述全面操作化（`b64d591d`，RPent 措辞规律移植——感知 query
  用"属性+空间关系"禁内部名等）；demo 配置换混合策略 prompt + 全工具授权
  （`f775e28c`）。混合工具箱 + multi-chunk 的组合还没重测，是下一个自然实验。
- RoboCasa VLA 配置指南：`ROBOCASA_VLA_SETUP.md`（官方 zoo 有现成 pi0.5 和
  GR00T N1.5 RoboCasa checkpoint，用户按文档下载配环境，服务接入归我们）。

## 2026-08-17（六）：#256 快照交付完成 + #254 CI 根治

- 快照重生成完成并交付（推到 `feat/robocasa`，commit `5dadab4b` + 评论说明）：
  370/374 行（4 个失败 = 不可实例化基类，与原行数吻合）；**133/370 指令在旧
  路径下永远过不了 backend 校验**；3 行 layout/style 也因构造路径而异。
  根因双因子：rng 倒带（学长发现）+ 钉死单元素列表改变 RNG 消耗（我们发现），
  两条路径在同机复现。生成器代码修复归学长（他在做同款两阶段）。
- "917" flaky 断言根治（#254 `b91f7964`，沿栈 merge）：全文子串 → 边界正则，
  A800 三连跑验证；#254 CI 现为确定性全绿。
- 六组消融终表在（五）节;混合+multi-chunk 组顶满 300 步 time_limit——原语
  代驾耗步、VLA-only 才是该任务最优;混合价值在策略卡住的恢复场景。

## 2026-08-17（七）：episode 录制功能 + 首个带视频的 SUCCESS demo

- 新增 `backends/recording.py` `EpisodeRecorder`（#258 `d7a1a66d`）：backend 是唯一
  看到每个 sim step 的层，录制作为纯旁路（不进 agent 上下文/工具契约）。产物
  `episode-NNN/{episode.json, trace.jsonl, episode.mp4}`；trace 每行 = 动作 7 维 +
  reward + 终止旗标 + proprio，step 序号对齐 `steps_used`，transcript 的
  per-tool-call 步数区间可直接切 per-turn 语义段。LIBERO 接入 4 个挂点
  （reset/execute/close/`_record_step`），`record_dir`/`record_fps` 选项经
  resources.py 透传（#259 `3650ec03`）。RoboCasa 同款接法待做（需加
  `record_camera` 选相机）。
- **真机录制 SUCCESS**：`/data/zhida/saves/alphaapollo-vla/runs/
  libero_recorded_demo_20260817/rollout/episode-000/`——task_success、84 步、
  85 帧、mp4 4.25s@20fps h264。副本在本机
  `~/Desktop/alpha robotics/libero_recorded_demo_20260817/`。
- **教训（artifact_root 契约）**：pi0.5/SAM3 MCP 服务进程启动时钉死
  `--artifact-root /tmp/alphaapollo_pi05_demo/artifacts`；workflow 配置若换
  artifact_root，服务端按 ref 找不到图 → 每次 vla_act 服务端抛异常 → 客户端只
  见 "no structured mapping" 可恢复失败 → 模型如实 finish("stuck") 循环到
  max_turns。新 run 只挪 rollout/输出目录，artifact_root 必须与在跑服务一致。
- 由此修了错误透传（#254 `39138a71`，沿栈 merge）：`_mapping_result` 现在把服务
  端错误文本带进 `MCPProviderError`（"…; server said: <text>"）。#254 CI 全绿。
- rpent env 补装 `imageio-ffmpeg`（mp4 编码用）；py-spy 因 ptrace_scope=1 不可用。

## 2026-08-17（八）：Aboriginer review 三个 blocking + 清理全部落地

- #254 `7dfa14cd`（沿栈 merge:#258 `ba088295`、#259 `2dfe1f93`,CI 4/4 绿）:
  1. `exclusiveMinimum/Maximum` 真正生效 + **ToolCatalog 注册时拒绝一切
     `_validate_value` 不执行的 schema 关键字**（防下一个 pattern/multipleOf
     静默落地）;2. `vla_act` 动作预算封顶 200（schema+运行时）、超时改为跨
     re-prediction 的单一预算（中途耗尽返回部分结果、零动作耗尽为可恢复失败）、
     终局 episode 先拒后调（省 provider 往返）、描述改为"动作数"并同时上报
     步数;3. 3.10 tar 回退补链接测试（绝对目标 symlink、`../` symlink、逃逸
     hardlink 拒绝 + 树内相对 symlink 往返存活）。
- 清理:四模块重复 helper 收敛到 `tools/robotics/_shared.py`;inspection/
  primitives 共用 proprio 解析（无前缀键回退）;`environment_success` 三值化
  （null=未定,非失败）;`base.py`→`protocol.py`;`ACTION_DIM` 删除;
  `_freeze_json` 递归冻结 tuple;**`RobotTask.environment_version` 契约层强制
  非空**（#258 测试与 `_build_task` 空串回退同步更新,fail-closed 提前到开局）。
- 保留并解释的两项:MCP 配置身份覆盖服务端自报（信任边界,自报存
  `reported_*`）;`test_repeated_run.py` 修复留在本 PR（CI 每推必跑）已加
  Scope 说明,可拆。
- 验证:A800 Py3.10.6 全量 #254 树 1662 passed、#259 树 1728 passed,均零失败
  （3.10 原生走 tar 回退路径,补上学长没跑的版本）;真机原语冒烟复验 PASS
  （proprio 重构后:move_to/rotate_wrist/retreat reached,超限 max_actions 被
  catalog 拒）。回复评论:pull/254#issuecomment-5313943561（致谢开场,两处
  保留行为附理由并表态可改）。
- A800 新增工作副本 `/home/zhidazhou/AlphaApollo-robotics-tools-v3-main`（#254 树）。

## 2026-08-17（九）：三 agent 自审 + 全部实锤 bug 修复

- 并行审计（工具层/backend 层/集成层）,实锤并修复（#254 `fd80c31c`、#258
  `5b9916d2`、#259 `1cc16a37`,CI 4/4 绿,A800 全量 #254 树 1662 / #259 树
  1733 passed,真机原语+录制器冒烟 PASS）:
  - **最重**:vla_act 成功路径在 try 外 deepcopy 冻结的 transition.info（嵌套
    mapping → mappingproxy 不可 pickle）,已执行完动作的成功调用会炸掉整个
    episode → thaw + payload 移入恢复边界（view_env_state 同修）。
  - 并行工具调用毒化 transcript:助手消息回显全部 tool_calls 但只答一个 →
    OpenAI 兼容端后续请求全部 400 → 每个回显的 call id 都给 role:tool 应答
    （多余的给结构化拒绝）,不可应答时剥掉 tool_calls 只留 content。
  - env_payload 缺 environment_version:load 时过、episode init 时炸全 batch
    → data.py 装载时拒绝 + _build_task 给可操作报错。
  - 录制器生命周期:视频写失败会让 recorder 卡 active/trace 丢失/close 泄漏
    MuJoCo env → finish 先失活再抛错并记 video_error,close 用 finally 关
    env;start 全部易错步骤成功后才提交状态;episode 目录编号用 mkdir 本身
    做碰撞检测（并发安全）;reset 失败不再残留上个 episode 的观测。
  - MCP 客户端连接失败:线程停进 run_forever → 构造函数 30s 挂起 + 永久泄漏
    事件循环线程 → 启动失败直接 re-raise 快速退出;isError 结果不再可能被
    当成功解析;非有限超时被拒。
  - 其他:空 chunk 在第 2+ 轮导致死循环、整值浮点 25.0 被拒烧轮次、
    RobotTransition 非终局 success 三态强制、remote HTTPException 未包装 +
    ndarray 解码必然下游报错、robocasa 指令两侧 strip、NaN 进 JSON、
    artifact_root 报错文案。
- 未修（评估后接受/记录）:录制帧内存缓冲（episode 有 max_episode_steps 上
  界）;remote execute 超时的本地/远端状态失同步（协议级,需幂等令牌设计）;
  done-非 success 标为 time_limit（LIBERO/RoboCasa 的 done 本质就是 horizon）。
- **文件范围原则（用户要求）**:改动尽量只落在 PR 新增文件;main 已有文件仅
  限 PR 自有代码块（data/resources 的 robotics 块）或 review 明确要求
  （registry/snapshot）。本轮多工具调用修复特意放在 robotics/projection.py
  而非 default/projection.py。

## 2026-08-17（十）:#254 被学长合并进 main + #258/#259 review 全部修复

- **#254 merged**（Aboriginer,09:42Z,`285686cd`）——第一个切片落地 main,含
  review 修复 `7dfa14cd` 和审计修复 `fd80c31c`。#258 自动 retarget main,diff
  收敛纯 backends 8 文件,首轮 CI 4/4 绿;已把最新 main 合进 #258/#259。
- **#258 review（c9d5df65 上）全修**（`71b1fac0`,CI 绿）:
  - LIBERO success fail-closed:reset 时解析 check_success oracle（走
    env→env.env 一层包装）,缺失拒跑;bool(done) 回退删除（robosuite done 在
    horizon 超时也为 True → 假阳性进奖励信号,他的核心发现）。
  - reset 改 build-before-commit(全部易错步骤成功才提交状态,失败关 env 留
    干净未激活);assert 守卫改 RuntimeError;_require_active 查 _env+_task。
  - 分歧表逐行取正确侧:RoboCasa 加可选钉版 environment_version(资源层已
    透传)、state 统一嵌套 state.proprio、指令比较两侧 strip;
    _validate_suite_task 属性缺失 fail-closed（含 language）。
  - EpisodeRecorder 改真流式（VideoSink 协议,ffmpeg writer 逐帧 append,
    内存有界）;RemoteBackend.observe() 用 reset/execute 缓存(原语 10 RPC→0);
    HTTP 错误带状态码。artifact-ref 解析约定（共享 artifact_root,RPC 不传
    字节）写进 PR body risk。
- **#259 heads-up 全修**（`b6bba71c`）:envelope 装载时拒空 environment_version
  （先于他指出的 init 崩批);_build_task 的 `or ""` 与 `or "unknown"` 回退都
  删掉,四层身份字段全 fail-closed。#259/#261 环境切片重复:回复中表态两种
  排序都可,注明本分支副本含 post-#254 修复,以携带侧为准。
- 回复:pull/258#issuecomment-5314748812、pull/259#issuecomment-5314753636。
- A800:全量 1744 passed 零失败;录制器/原语真机冒烟复验 PASS。

## 重要不变量

- 成功只能来自 environment/backend oracle。
- VLA 只产生 action，不直接修改 environment。
- private task payload 不进入 prompt、tool schema 或 public metadata。
- 基础导入不能强制安装 LIBERO、RoboCasa、MuJoCo、NumPy、MCP 等可选依赖。
- 原始目录 `/Users/zhouzhida/Desktop/alpha robotics/AlphaApollo-robotics-v0` 的未提交改动不能修改。
