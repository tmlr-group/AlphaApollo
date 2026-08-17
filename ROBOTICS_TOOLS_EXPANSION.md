# Robotics 工具箱扩展设计（v0 + RPent 参考，本地文件）

状态：设计稿，未写代码。目标：在 #252 契约内把工具箱从 4 个扩到 ~12 个，
给 planner 恢复手段和几何推理能力。参考源（均只读）：
- `AlphaApollo-robotics-v0/alphaapollo/common/execution/tools/robotic/`
  （contracts/executor/rpc/segmentation/vla_client）
- `RPent/robots/libero/`（tools.py 1740 行、toolkit.py、guides/、prompts/）

## 1. 两代工具箱盘点与去留

| 工具 | v0 | RPent | 去留 | 说明 |
|---|---|---|---|---|
| `vla_act` | -（vla_client） | pi0_pick/pi0_doubled | ✅ 已有 | RPent 的 `pi0_*` 命名违反 #252（provider 专属），语义已由 vla_act 覆盖 |
| `pick` | - | ✅ | 🤔 v2 再议 | "VLA 只负责抓取段"的混合原语；语义化命名后（`vla_skill(skill="pick")`? ）可作为 vla_act 的带意图变体，先不做 |
| `segment` / `detect_objects` | ✅/- | ✅ | ✅ 已有 | |
| `view_camera_meta` | ✅ | ✅ | **T1 加** | 相机内外参，纯只读 |
| `back_project` | ✅ | ✅ | **T1 加** | 2D 像素 + 深度 → 3D 世界坐标，纯只读 |
| `view_env_state` | - | ✅ | **T1 加** | proprio/gripper 状态的文字视图（我们观测里已有数据，做成工具便于 planner 查询） |
| `set_gripper` / `release` | ✅ | ✅ | **T2 加** | 开环短序列；release = set_gripper(open) 语法糖，二选一保 `set_gripper` |
| `retreat` | ✅ | - | **T2 加** | 沿当前姿态后撤，恢复神器 |
| `rotate_wrist` / `rotate_pitch` | ✅ | ✅ | **T2 加** | OSC 姿态增量闭环 |
| `move_to`（xyz） | ✅ | ✅ | **T3 加** | 笛卡尔伺服闭环，配 back_project 形成 "看→算→去" 链 |
| `move_pose`（xyz+姿态） | ✅ | ✅ | **T3 加** | move_to 的全姿态版 |
| `finish` | ✅ | - | ✅ 已有 | |

命名规则沿用 #252：全部 capability 级语义名；`pi0_*` 一律不进。

## 2. 架构落位（不动任何契约）

```text
tools/robotics/
├── vla.py / perception.py / mcp.py        # 现状不动
├── inspection.py       # T1：view_env_state / view_camera_meta / back_project
│                       #   纯读 RobotObservation（+backend 新增的相机元数据），
│                       #   与 perception 同类：不产生机器人动作
└── primitives.py       # T2/T3：set_gripper / retreat / rotate_* / move_to / move_pose
                        #   每个原语 = 确定性小控制器：读 proprio → 生成 OSC delta
                        #   动作序列 → 全部经 RobotBackend.execute 执行 → 返回
                        #   RobotTransition 语义的结构化结果
```

不变量逐条核对：动作只经 `RobotBackend.execute` ✓；success 只来自环境 ✓；
感知/巡检工具零动作 ✓；provider 中立 ✓；不新建 executor（走 ToolCatalog）✓。
文件全部落在自己认领的 `tools/robotics/`（+backend 观测扩展在
`backends/`，也是自己的地盘）。

## 3. Backend 需要的配套扩展（小）

T1 的前提：观测里要有相机元数据和深度。
- LIBERO/RoboCasa backend 增加可选 `camera_meta`（内参 fx/fy/cx/cy、外参、分辨率）
  进 `backend_metadata.environment.camera`；robosuite 两边都能取
  （`get_camera_intrinsic_matrix` / `get_camera_extrinsic_matrix`）。
- 深度图：robosuite `camera_depths=True`；作为新 artifact 角色
  `fixed_camera_depth`（PNG16 或 npy bytes），只在开关打开时产生。
  backend 加一个布尔选项 `depth: false` 默认关。
- T2/T3 的前提：proprio 已有（eef_pos/eef_quat/gripper_qpos），够用。

## 4. 原语控制器语义（T2/T3 核心，移植要点）

参考实现位置（只读移植，逻辑重写进我们的结构）：
- RPent `tools.py:301`（move_to 伺服循环）、`:351`（rotate_wrist）、
  `:430`（rotate_pitch）、`:529`（move_pose）、`:583`（set_gripper）、
  `:1335`（back_project 几何）、`:1272`（view_camera_meta）
- v0 `robotic/executor.py`（原语执行循环）、`robotic/contracts.py`（结果结构）

统一控制器契约：
- 输入：目标（绝对或增量）+ `max_steps` + 收敛容差；
- 循环：每步读最新 proprio → 计算 OSC delta（限幅）→ `backend.execute` 单步 →
  检查收敛/终止（环境 done 立即停）；
- 输出：结构化结果 `{reached, error_norm, steps_used, terminal}` + 更新观测；
- 预算：全部消耗环境 step budget，不另设旁路。
- RoboCasa（12 维 PandaOmron）：v1 只控手臂 7 维子集 + 夹爪，底座分量置零；
  move_to 超出臂展时明确报 `unreachable` 而不是乱动底座。

## 5. Schema 草案（对模型暴露的样子）

```text
view_env_state()                                  -> proprio/gripper 文字摘要
view_camera_meta(camera?: str)                    -> 内外参 + 分辨率
back_project(x: int, y: int, camera?: str)        -> {point_3d, frame: "world"}
set_gripper(open: bool)                           -> {reached, steps_used}
retreat(distance_m?: number=0.1)                  -> {reached, error_norm, steps_used}
rotate_wrist(delta_yaw_rad: number)               -> 同上
rotate_pitch(delta_pitch_rad: number)             -> 同上
move_to(x: number, y: number, z: number,
        max_steps?: int, tolerance_m?: number)    -> 同上
move_pose(x,y,z, roll,pitch,yaw, ...)             -> 同上
```

全部进 `_schema_export` 快照测试；`ROBOTICS_EXECUTABLE_SPECS` 扩容。

## 6. RPent guides 的另一份价值：evolution 种子

`RPent/robots/libero/guides/{pro_hybrid_guide,strict_hybrid_guide,env_calibration}.md`
和 `prompts/system.py` 是人写的 "VLA×原语混合策略" 实战手册（何时信 VLA、
何时切原语、卡住怎么恢复）。工具箱落地后，把它们改写成 planner 的
seed strategy text，正好作为 [[ROBOTICS_EVOLUTION_DESIGN]] 里 text_opt
的初始 candidate——工具扩展和 evolution 是一对：前者扩大动作空间，
后者学会用它。

## 7. 分期与 PR 计划

1. **PR-A（T1，先行）**：`inspection.py` 三工具 + backend 相机元数据/深度选项
   + schema 快照 + 单测（fake backend 扩展假观测）。纯加法，不碰现有四工具。
2. **PR-B（T2）**：`primitives.py` 的 set_gripper/retreat/rotate_*，
   LIBERO 真机验证（冒烟脚本加原语段）。
3. **PR-C（T3）**：move_to/move_pose 伺服 + back_project 端到端
   （segment→back_project→move_to 的真机 demo）。
4. 每期都在 #254/#258/#259 合并之后独立开 PR，不混入现有栈。

## 8. 开放点

- 深度图给 planner 看吗？（倾向不进 prompt，只供 back_project 内部用）
- `pick` 类 VLA 技能变体要不要（v2 再议，涉及 vla_act schema 扩展）
- RoboCasa 底座控制（T4+，需要移动规划，明确超纲）
