# RoboCasa 跑通指南（环境 + 配置）

目标：让 `RoboCasaBackend`（`alphaapollo/common/execution/robotics/backends/robocasa.py`）
像 LIBERO 一样在 A800 上真机跑通。本文件只保留在本地，不随 PR 提交。

## 0. 代码侧现状（先知道差什么）

- backend 已存在且是**进程内直连**：`create_robocasa_environment()` 调
  `robocasa.utils.env_utils.create_env(env_name, layout_and_style_ids=[(layout_id, style_id)], seed=scene_seed, render_onscreen=False)`，
  成功判定走 `env._check_success()`，步数预算取 `env.horizon`。**代码不需要改**，缺的是运行环境。
- 任务来源是 PR #256 的 prepared dataset：`env_payload` 里是场景三元组
  `(task_name, layout_id, style_id, scene_seed)`，来自提交在库里的 370 任务快照
  `data_preprocess/robotics/snapshots/robocasa365_tasks.jsonl`（generator seed 42）。
- ⚠️ **跨 PR 协调点**：`workflows/data.py` 的 `robot_task` envelope（按 #260 契约修正后）
  要求 `env_payload` 里有 `benchmark` 和 `environment_version` 字段；#256 目前的 payload
  只有场景三元组。需要 #256（CatWongCoi）补 `benchmark="robocasa"` + `environment_version`
  （标识 robocasa checkout/commit），或者我们拿到数据后自己在 sidecar 里补这两个字段。

## 1. 需要什么环境（装在哪）

**在 A800 新建独立 conda env：`/data/zhida/envs/robocasa`。**

不能复用现有 env，原因：
- `rpent` env 里 LIBERO 依赖 **robosuite 1.4.x**；RoboCasa 依赖 **robosuite v1.5+**
  （mujoco 3.x 原生绑定），两者不兼容，必须分开；
- 这也意味着 LIBERO 和 RoboCasa 的 workflow 进程要各自跑在自己的 env 里
  （backend 是进程内的，谁 import 谁的模拟器）。

安装步骤（在 A800 上执行）：

```bash
# 1) 新 env（Python 3.10，和仓库基线一致）
conda create -p /data/zhida/envs/robocasa python=3.10 -y
P=/data/zhida/envs/robocasa/bin/python

# 2) robosuite（RoboCasa 要求的版本）+ robocasa 源码安装
cd /data/zhida
git clone https://github.com/ARISE-Initiative/robosuite.git   # robocasa 指定分支/版本，见 robocasa README
git clone https://github.com/robocasa/robocasa.git
$P -m pip install -e robosuite
$P -m pip install -e robocasa

# 3) 下载厨房资产（约 5GB，一次性；A800 出网没问题，pip 都能走）
$P robocasa/robocasa/scripts/download_kitchen_assets.py
# 4) 初始化 macros（消掉 robosuite 私有 macro 警告）
$P robocasa/robocasa/scripts/setup_macros.py

# 5) AlphaApollo 运行需要但 base 不带的包（不污染 env 也可以 --target 到 .deps-robocasa）
$P -m pip install imageio pydantic "mcp>=1.27,<2" openai hydra-core pyyaml
```

版本以 robocasa 官方 README 指定为准（它会 pin robosuite 的 commit/branch）；
装完把两个仓库的 commit 记下来，作为 `environment_version` 的取值。

## 2. 渲染配置（A800 特有，和 LIBERO 完全一样）

A800 系统只有 `libEGL_nvidia.so.0`，缺 GLVND 分发库，已经有现成 shim。
**每次跑 workflow/smoke 的进程都要带这四个变量**：

```bash
LD_LIBRARY_PATH=/data/zhida/gl-shim \
MUJOCO_GL=egl \
MUJOCO_EGL_DEVICE_ID=<gpu> \
CUDA_VISIBLE_DEVICES=<gpu>   # robosuite 断言 EGL id 要在 CVD 里，两个填同一个号
```

GPU 占用现状：0 = RPent env_server（可关），3 = pi0.5 VLA 服务，1 相对空闲。

## 3. AlphaApollo 侧在哪配

### 3.1 数据（等 #256 合并，或先手写）

```bash
# prepare_robocasa 从提交的快照构建 prepared dataset（无需 robocasa runtime）
python -m alphaapollo.data_preprocess.robotics.prepare_robocasa \
  --output-root data   # 具体参数以 #256 合并后的 README 为准
```

没有 #256 之前，可照 `examples/robotics/data/` 的 LIBERO 两件套手写：

```jsonl
# public：{"task_id": ..., "problem": "<instruction>", "source_id": "robocasa"}
# private：{"task_id": ..., "env_payload": "{\"benchmark\":\"robocasa\",
#   \"environment_version\":\"robocasa-<commit>\",\"task_name\":\"...\",
#   \"layout_id\":N,\"style_id\":N,\"scene_seed\":N}"}
```

三元组的真值直接从 `robocasa365_tasks.jsonl` 快照里抄一行（#256 分支里有）。

### 3.2 运行配置 yaml（对照 `examples/robotics/configs/libero_a800_pi05.yaml`）

只有 backend 段不同——**robocasa 的 backend options 必须为空**
（`resources.py` 的 `_validate_robotics_backend` 对 robocasa 关死了选项集；
相机/步数由 `create_env` 和 `env.horizon` 决定）：

```yaml
environment:
  type: robotics
  options:
    artifact_root: /tmp/alphaapollo_robocasa_demo/artifacts   # 必填
    backend:
      type: robocasa
      # 不能写 options，写了会被 ConfigError 拒绝
    providers:
      vla: { ... }          # 见 3.3
      perception: { ... }
    max_turns: 8
    max_episode_steps: 300
```

### 3.3 VLA（最大的真缺口）

**pi0.5 的 LIBERO checkpoint 不能直接用于 RoboCasa**（观测分布、动作语义、
相机布局都不同，RoboCasa 动作也不是固定 7 维小队列的 OSC 约定）。选项：

1. 找 RoboCasa 训练的策略 checkpoint（robocasa 官方有 BC-Transformer /
   模仿学习基线；或者 RoboCasa 版 pi0 类模型），包一个新的 MCP 服务
   （抄 `examples/robotics/services/pi05_vla_server.py` 的骨架，
   换模型加载和预处理；注意 RoboCasa 的观测键名与 LIBERO 不同，
   要按 backend `_convert_observation` 实际存的 artifact_roles/proprio 对齐）；
2. 或者先用 `fake`/fixture provider 打通 backend + workflow 链路，
   真策略后补——backend 真机验证不依赖策略质量。

### 3.4 验证顺序（照 LIBERO 的路走）

```bash
# 1) 合同测试（无模拟器依赖，本地/远端均可）
python -m pytest tests/common/execution/robotics/test_robocasa_backend.py -q

# 2) 真机 smoke：仿 A800 上的 libero_smoke.py 写 robocasa 版
#    （构造 RobotTask → reset → 零动作 step 几步 → 截断 → close，
#     检查双相机 artifact 落盘 + _check_success 通路）
# 3) workflow demo：yaml 指到 robocasa backend + fixture providers
```

## 4. 已知的坑

- **robosuite 版本冲突**是最大的坑：别试图在 rpent env 里装 robocasa。
- 资产没下载时 `create_env` 会在 XML/资产解析处报错，先跑 download_kitchen_assets。
- `env_payload` 缺 `benchmark` 字段时，`load_prepared_inputs` 会直接报
  "needs a non-empty 'benchmark' in its env_payload"——这是 envelope 修正后的预期行为。
- 首次 `create_env` 很慢（场景生成 + 资产加载，分钟级），workflow 的
  tool/reset 超时要放宽。
- numpy 版本：robosuite 1.5 / mujoco 3.x 对 numpy 2.x 兼容性以 robocasa
  README 为准，装完先 `import robocasa` 冒烟。
