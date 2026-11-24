# AlphaApollo-Robotics · RoboDojo Harness Inspector

零第三方依赖、纯只读的 **RoboDojo Harness 轨迹可视化调试台**。直接读取服务器上的原始运行/批次目录（`episode.json`、`artifacts/`、`actions.jsonl`、`evaluation_outcome.json`、`CONTEXT.md`），无需预先用 FFmpeg 转码导出视频包。

---

## 1. 快速启动

需要 Python 3.10+（仅使用标准库，无需 `pip install`）：

```bash
# 方式 1：通过命令行传入一个或多个轨迹根目录（支持批次父目录、批次目录或单回合目录）
python3 docs/domains/robotics/robodojo-inspector/server.py \
  --host 127.0.0.1 \
  --port 8765 \
  --roots /path/to/robodojo-batches /path/to/another-run

# 方式 2：通过环境变量 ROBODOJO_INSPECTOR_ROOTS（冒号分隔）指定默认扫描根目录
export ROBODOJO_INSPECTOR_ROOTS="/path/to/robodojo-batches:/path/to/another-run"
python3 docs/domains/robotics/robodojo-inspector/server.py --host 127.0.0.1 --port 8765
```

即使启动时未传 `--roots`，也可以在浏览器打开页面后，直接在左上角输入框粘贴服务器上的目录路径点击 **「加载」** 动态挂载；目录内后续新跑出的批次或回合，刷新网页或点击左侧 **「↻ 刷新目录」** 即可自动发现，无需重启服务。

---

## 2. 远程访问方式（在个人笔记本上查看 GPU 机器上的轨迹）

推荐服务端仅绑定回环地址 `--host 127.0.0.1 --port 8765`，通过以下任一方式安全访问：

- **SSH 本地端口转发**：
  ```bash
  ssh -N -L 8765:127.0.0.1:8765 <user>@<gpu-host>
  ```
  随后在笔记本浏览器打开 `http://localhost:8765`。
- **跳板机 + Tailscale Serve**：
  若跳板机已建立到 GPU 机器 `127.0.0.1:8765` 的 SSH 转发，可在跳板机上通过 `tailscale serve --bg --tcp 8765 tcp://localhost:8765`（或 HTTP 代理）暴露到 Tailnet 内网域名访问。

---

## 3. 常驻与代码热生效（可选 `systemd --user`）

静态前端资源（`web/index.html`、`web/app.js`、`web/styles.css`）每次请求均从磁盘直读并返回 `Cache-Control: no-store, no-cache, must-revalidate`，修改后浏览器直接刷新即可生效。若希望作为个人开发机后台常驻服务并在修改 `server.py` 时自动重启，可配置 `~/.config/systemd/user/`：

1. `robodojo-inspector.service`：运行 `server.py --host 127.0.0.1 --port 8765 --roots ...`，设置 `Restart=always`。
2. `robodojo-inspector-restart.path` + `robodojo-inspector-restart.service`：用 `PathChanged=` 监听 `server.py`，触发 `systemctl --user restart robodojo-inspector.service`。
3. 执行 `systemctl --user enable --now robodojo-inspector.service robodojo-inspector-restart.path` 与 `loginctl enable-linger $USER`。

---

## 4. 界面功能与快捷键

- **双时间轴联动**：顶部彩色 **Planner 轮次条**（按工具类别着色，红点标记 `unreachable` / `stalled` / `contact=false` / 无工具纯文本早停）+ **底层仿真步进度条**（支持倍速播放与 `↻ 本轮动作` 局部循环）。
- **三路相机双视角模式 + 标定几何投影**：
  - **实时仿真步画面**：同步展示每一步的 `head`、`left_wrist`、`right_wrist`（640×480），悬停读取像素 `(x, y)`，点击放大；自动叠加 `locate` 标记准星、对极线、`suggestion` 极线建议点、三角化 3D 点，以及 `move` 起止轨迹与目标抓取点投影。
  - **Planner 决策输入图**：还原模型在生成当前轮 `tool_call` 时真正看到的 3 张图像，自动标黄提示未刷新的旧腕部图像（`旧图(STALE)`）。
- **双臂 3D 运动学骨架与夹爪开口计**：基于 `actions.jsonl` 实时绘制桌面网格（`z=0.765m`）、左右臂完整连杆与指爪骨架、末端轨迹，以及带 `4 mm` `contact` 判定阈值红线的夹爪开口条。
- **流畅远程回放**：支持 HTTP/1.1 持久连接、帧同步播放防黑屏，以及可选 Pillow JPEG 流式压缩（无 Pillow 时自动无损回退 PNG；灯箱放大保持原始无损 PNG）。
- **右侧四栏检查器（支持 `⛶ 宽屏阅读`）**：
  - `本轮决策与反馈`：按工具定制的结构化参数与回执卡片（`move` 位姿/误差、`locate` 重投影误差与极线建议、`grasp` 开口与接触阈值等），原始 JSON 可折叠复制。
  - `全部轮次流`：支持按工具、关键字、异常/截断/无接触过滤跳转。
  - `Planner 上下文`：Markdown 排版渲染 `CONTEXT.md` 与 `System Prompt`，`本轮完整消息栈 (Messages)` 支持按轮折叠、高亮本轮新增与按含图/异常筛选。
  - `统计与异常诊断`：全量 Tool Call 调用统计（含 0 次）、Skills 挂载与读取/执行统计、长距离 `>8cm` 的 `precision` 搬运与异常轮次一键定位。
- **快捷键**：`Space` 播放/暂停 · `←` / `→` 单步前进后退 · `[` / `]` 切换上/下一轮 · `Esc` 关闭宽屏阅读或放大视图。
