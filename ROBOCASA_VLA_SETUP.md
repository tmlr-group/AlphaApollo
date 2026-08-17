# RoboCasa 真 VLA 配置指南（下载什么、放哪、怎么接）

来源：`/data/zhida/robocasa/docs/benchmarking/`（官方 RoboCasa365 文档，A800 上已装）。
官方 model zoo：**https://huggingface.co/robocasa/robocasa365_checkpoints**
本文件只留本地。分工：你按第 1-2 节下载配环境，接 MCP 服务的代码活我来。

## 0. 选型（官方基准成功率）

| 候选 | HF 路径（robocasa/robocasa365_checkpoints 下） | 成功率 | 备注 |
|---|---|---|---|
| **GR00T N1.5 预训练+后训练（推荐首选）** | `gr00t_n1-5/foundation_model_learning/target_posttraining/atomic_seen/checkpoint-60000` | **Atomic-Seen 68.5%**（全表最高） | 需要 Isaac-GR00T 运行栈 |
| GR00T N1.5 多任务 | `gr00t_n1-5/multitask_learning/checkpoint-120000` | 见 multitask 表 | 单模型全任务 |
| **pi0.5 多任务（与我们现有栈最亲和）** | `pi05_pretrain_human300/multitask_learning/75000` | 低于 GR00T（见 multitask_learning.md 表） | openpi 格式，接入我们 `pi05_vla_server.py` 骨架改动最小 |
| pi0 多任务 | `pi0/pi0_robocasa_pretrain_human300/multitask_learning/75000` | 更低 | 备选 |
| Diffusion Policy | `diffusion_policy/17.40.09_train_diffusion_transformer_hybrid_pretrain_human300/...` | 最低 | 不建议 |

建议**两个都下**：pi0.5（先通链路，服务端改动最小）+ GR00T atomic_seen
（成功率最高，做对照和正式 demo）。

## 1. 下载（你来）

A800 HF 直连不通（见 [[a800-network-constraints]]）。用你们下 SAM3 时跑通的
那条管道（`/data/zhida/sam3_download.log` 的方法），或在 Mac/有网机器上
`huggingface-cli download` 后 rsync 上去。

```bash
# 有网机器上（需要之前那个 HF token 的话用它）
huggingface-cli download robocasa/robocasa365_checkpoints \
  --include "pi05_pretrain_human300/multitask_learning/75000/*" \
  --local-dir robocasa365_checkpoints
huggingface-cli download robocasa/robocasa365_checkpoints \
  --include "gr00t_n1-5/foundation_model_learning/target_posttraining/atomic_seen/checkpoint-60000/*" \
  --local-dir robocasa365_checkpoints
```

**落盘位置（A800）**：`/data0/zhida/models/robocasa365_checkpoints/…`
（`/` 只剩 ~22GB 别放；`/data/zhida` 也行如果空间够。GR00T-N1.5 3B 级别
checkpoint 预计 6-8GB，pi0.5 同量级，留 20GB 余量。）

## 2. 运行环境（你来）

两条独立于现有 env 的栈（不要装进 robocasa venv，避免依赖打架）：

**pi0.5 路线**：openpi 运行时。两个可选来源，取更省事的：
- robocasa365 仓库自带 openpi 集成（看 `/data/zhida/robocasa` 的
  `scripts/run_eval.py --model_path <pi05 ckpt>` 能不能直接吃 pi05 目录——
  能的话它的依赖就是现成答案，`pip install -e /data/zhida/robocasa[?]` 按
  README 的 benchmarking extras 装）；
- 或独立 venv 装 openpi（github.com/Physical-Intelligence/openpi，走
  ghfast.top 克隆 + 清华源 pip）。

**GR00T 路线**：`ghfast.top/https://github.com/NVIDIA/Isaac-GR00T` 克隆，
独立 venv（py3.10，torch cu126 清华源）。robocasa365 的
`scripts/gr00t_finetune.py` / `run_eval.py` 就是对着这套栈写的。

**验证标准（配好的定义）**：官方 eval 能对 checkpoint 跑通一个 rollout——

```bash
cd /data/zhida/robocasa
CUDA_VISIBLE_DEVICES=<空闲卡> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=<同卡> \
LD_LIBRARY_PATH=/data/zhida/gl-shim \
<对应venv>/bin/python scripts/run_eval.py \
  --model_path /data0/zhida/models/robocasa365_checkpoints/<ckpt目录> \
  --task_set atomic_seen --split target   # 跑几个 episode 就手动停，通了即可
```

跑通说明：权重完好、obs/action 接口吻合、渲染链路 OK。**到这一步就交给我。**

## 3. 接入 AlphaApollo（我来，你不用管）

- 照 `examples/robotics/services/pi05_vla_server.py` 骨架写
  `robocasa_vla_server.py`：模型加载换成对应栈、观测改三相机
  （`robot0_agentview_left/right + eye_in_hand`，从共享 artifact store 按
  role 读）、state 拼法和 12 维动作输出照 `run_eval.py` 的 obs processor 抄；
- MCP 端口挂 18011，`robocasa_a800.yaml` 的 vla provider 从 fake 指过去；
- 协议冒烟 → 单任务闭环 demo（AddIceCubes）→ 和 LIBERO 一样的验证链。

## 4. GPU 摆位建议

pi0.5-LIBERO 在 GPU3、SAM3 在 CPU、LIBERO/RoboCasa 渲染在 GPU1。
RoboCasa VLA 建议 GPU2 或 GPU4（跑 eval 验证时也用同一张，避免和
快照重生成的 GPU1 抢 EGL）。

## 5. 已知坑

- GR00T 栈常要 flash-attn，编译慢——清华源有 whl 的话优先 whl；
- checkpoint 目录要整个下（tokenizer/config/权重分片都在），单下 safetensors 不够；
- robocasa365 的 eval 依赖它自己的数据集元数据时，`scripts/download_datasets.py`
  可能还要拉一部分数据（注意也走 Box/HF 管道问题）；
- 下载后 `du -sh` 核对尺寸再跑，HF 断点续传残片会表现为诡异的反序列化错误。
