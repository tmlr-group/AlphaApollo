# RoboDojo 机械臂轨迹回放

适用于 Apollo 的 RoboDojo Direct VLA 报告及带 Pi 审计日志的入选轨迹。选择方法、任务和布局后，外部、左腕和右腕相机显示同一步的画面。可切换主视角、对照左右臂实测位置曲线、查看夹爪变化及回合终止原因。拖动进度条、逐步前进或选择策略调用都会同步定位画面。暂停后复制地址可分享同一回合、相机和步号。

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

**Direct VLA 输入**。每个 `work/report.json` 的 `coverage.episodes` 确定需要展示的回合和结果。`work/episodes/*/episode.json` 提供对应的动作、指令和观测；同一任务的 `artifacts/` 提供按 SHA-256 保存的 PNG。如果图片单独存放，用 `--artifacts PATH` 指定。仅有汇总报告时无法恢复画面。导出器会检查步序、策略调用覆盖和三个视角的帧哈希；缺少原始证据时报告错误。

**如何读一帧**。第 0 帧是复位观测，第 n 帧是执行第 n 个动作后的真实画面。位置为环境坐标系下的米，位移来自同一只手相邻两次实测位置。关节指令和实测角以弧度表示，夹爪开度 0 表示闭合、1 表示张开。上方显示该次策略调用收到的语言指令；Direct VLA 每次预测一批动作，没有逐步的自然语言动作描述。回放按每秒 12 个记录步编码，可切换倍速。

交互布局参考 GPT as Policy 的回合选择、外部与腕部相机并排、逐步控制及末端位置曲线。三视角使用同一观测序号。回放采用固定步频，实验的实际耗时与播放时长不同。
