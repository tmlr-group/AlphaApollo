# RoboDojo 机械臂轨迹回放

适用于 Apollo 的 RoboDojo Direct VLA 报告、带 Pi 审计日志的入选轨迹，以及 agent 规划回合的运行目录（含 planner 时间线）。选择方法、任务和布局后，外部、左腕和右腕相机显示同一步的画面。可切换主视角、对照左右臂实测位置曲线、查看夹爪变化及回合终止原因。拖动进度条、逐步前进或选择策略调用都会同步定位画面。暂停后复制地址可分享同一回合、相机和步号。

在有实验产物的机器上，从仓库根目录运行。需要 Python 3.8+、带 libx264 的 FFmpeg 和浏览器。可用环境变量 `FFMPEG` 指定编码器路径。

```sh
python3 docs/domains/robotics/replay/prepare.py \
  --output /tmp/direct-replay jobs/direct-t*/work/report.json
python3 -m http.server 8672 --bind 127.0.0.1 --directory /tmp/direct-replay
```

也可以双击输出目录的 `index.html`，再点右上角「打开回放目录」选择整份目录。此方式无需服务器，视频和动作文件都留在本机。

打开 <http://127.0.0.1:8672/>。准备视频只需运行一次；整份输出目录可复制给其他人，也可以放到团队的静态文件服务器。若任务分散在多台机器，分别导出后，将不同回合的 `episodes/<id>/` 复制到同一回放包，用下列命令刷新目录索引和界面。

```sh
python3 docs/domains/robotics/replay/prepare.py --index-only --output /tmp/direct-replay
```

**导入汇总目录**。在有原始数据的机器上导出 `selected/` 下的回合。可与 Direct VLA 共用同一输出目录。导入时校验入选索引记录的 episode SHA-256 以及各步相机图像。Pi 调用按工具回执的累计步数定位，读图和失败调用也可在调用列表中点开。每次出现的工具回执在其对应调用结束后才产生。

支持历史 `tool_result` 日志和当前 Pi 的 `message_end` 日志；后者按 `toolCallId` 关联助手调用参数与 `toolResult`。日志可放在回合目录的 `audit*/events.jsonl` 或 `audit*/pi-*/events.jsonl`。工具结果必须包含可解析的 Robotics 回执；缺少日志、回执格式不兼容、调用与结果无法配对，或累计步数未覆盖完整轨迹时，导入会在视频编码前报错，不会生成缺失调用记录的回放包。

```sh
python3 docs/domains/robotics/replay/prepare_selected.py \
  --output /tmp/direct-replay selected/*/t*/layout-*
python3 docs/domains/robotics/replay/prepare.py --index-only --output /tmp/direct-replay
```

**导入 agent 运行目录**。适用于由外部 agent（Claude Code、Codex、Pi）规划的回合，直接读取 Apollo 运行目录，不需要 harness 自己的日志。`report.json` 确定回合与结果，`episodes/*/episode.json` 里的 agent 轨迹提供 planner 每一轮的上下文、输出、tool call 和返回结果，Robotics 执行记录给出每次调用推进的步数。

```sh
python3 docs/domains/robotics/replay/prepare_run.py \
  --output /tmp/direct-replay "$ALPHAAPOLLO_ROBOTICS_RUN_DIR"
python3 docs/domains/robotics/replay/prepare.py --index-only --output /tmp/direct-replay
```

页面会多出两部分：
- **调用轨道**：进度条下方按工具着色，显示每次调用覆盖的步区间；不推进步数的调用（如读图）显示为竖线。点一下就定位到该调用。
- **Planner 时间线**：左侧列出每一轮的工具和首句说明。右侧「本轮决策」显示 planner 的可见输出、每个 tool call 的下发参数、环境回执（`reached`、`stop_reason` 等加粗），以及 planner 实际收到的图像和文本；「完整上下文」列出生成这一轮时上下文里的全部消息，并标出本轮新增的部分。视频播放或拖动时，时间线会跟着切换到对应轮次；点轮次或图像下方的步号，视频也会跳过去。

planner 收到的每张图像按 SHA-256 与录制帧比对：一致时标出步号和相机，可直接跳转；局部放大等不对应录制帧的图像会单独标注。导出前会校验 planner 的调用与环境执行记录逐一对应、覆盖全部步数。任何一项对不上都直接报错，不生成残缺的回放包。回合 ID 由运行目录名和 episode ID 共同决定，因此多次运行同一个 episode 可以放进同一个回放包。

episode.json 里存有 planner 每一轮的完整上下文（包含图像），文件可能有数 GB，导出时内存占用约为文件大小的 4 倍。建议在 GPU 机器上导出后只拷回回放包，每个回合通常只有几 MB：

```sh
ssh GPU_HOST 'cd AlphaApollo && python3 docs/domains/robotics/replay/prepare_run.py --output /tmp/replay-new RUN_DIR'
scp -r GPU_HOST:/tmp/replay-new/episodes/* ./replay/episodes/
python3 docs/domains/robotics/replay/prepare.py --index-only --output ./replay
```

Claude Code 不输出完整的 thinking，因此时间线只显示它的可见文字；其他 agent 若记录了推理内容，会显示在「推理内容」中。

**Direct VLA 输入**。每个 `work/report.json` 的 `coverage.episodes` 确定需要展示的回合和结果。`work/episodes/*/episode.json` 提供对应的动作、指令和观测；同一任务的 `artifacts/` 提供按 SHA-256 保存的 PNG。如果图片单独存放，用 `--artifacts PATH` 指定。仅有汇总报告时无法恢复画面。导出器会检查步序、策略调用覆盖和三个视角的帧哈希；缺少原始证据时报告错误。

**如何读一帧**。第 0 帧是复位观测，第 n 帧是执行第 n 个动作后的真实画面。位置为环境坐标系下的米，位移来自同一只手相邻两次实测位置。关节指令和实测角以弧度表示，夹爪开度 0 表示闭合、1 表示张开。上方显示该次策略调用收到的语言指令；Direct VLA 每次预测一批动作，没有逐步的自然语言动作描述。回放按每秒 12 个记录步编码，可切换倍速。

交互布局参考 GPT as Policy 的回合选择、外部与腕部相机并排、逐步控制及末端位置曲线。三视角使用同一观测序号。回放采用固定步频，实验的实际耗时与播放时长不同。
