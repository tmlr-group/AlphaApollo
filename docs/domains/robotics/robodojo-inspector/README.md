# AlphaApollo-Robotics · RoboDojo Harness Inspector

零第三方强依赖、纯只读的 **RoboDojo Harness 轨迹可视化调试台**。直接读取服务器上的原始运行/批次目录（`episode.json`、`artifacts/`、`actions.jsonl`、`evaluation_outcome.json`、`CONTEXT.md`、`recipe.yaml`），无需预先用 FFmpeg 转码导出视频包。

---

## 1. 一劳永逸教程：在本地浏览器直接刷新看最新轨迹（免手动加载 / 免手动重启）

本节教你一次性配好环境，配完后只要在笔记本浏览器收藏一个固定网址：
- **新实验跑完** → 直接点页面 **「↻ 刷新目录」** 或刷新网页，新批次自动出现，无需手动填路径加载；
- **仓库前端/后端代码更新** → 在服务器执行 `git pull`，前端刷新即生效、后端自动热重启，无需手动重跑服务；
- **电脑休眠或网络抖动** → 隧道与常驻服务自动重连拉起。

### 第 1 步：在 GPU 服务器上配置常驻服务 + 自动扫描 + 代码热重启

核心思路：启动服务时通过 `--roots` 指定你的**实验批次总目录**（支持最多 6 层递归扫描，每次请求 `/api/catalog` 自动发现新批次），再配一套 `systemd --user` 常驻与 `.path` 热重启单元。

> **流畅播放提示**：服务端纯 Python 3.10+ 标准库即可运行；若机器上有带 `Pillow` 的 Python（如 Ubuntu 系统自带的 `/usr/bin/python3`），优先用它启动，远端回放时会自动启用 ~38 KB JPEG 流式压缩与 HTTP/1.1 持久连接（无 Pillow 时自动无损回退 PNG）。

1. **创建用户级服务目录并写入 3 个单元文件**（把下方 `<REPO_DIR>` 换成你的 AlphaApollo 仓库路径，把 `<ROOT_DIR_1>` 换成你的实验轨迹父目录，可写多个路径以空格分隔）：

```bash
mkdir -p ~/.config/systemd/user

# 1) 主服务：仅监听 127.0.0.1:8765，开机自启、异常自动拉起
cat <<'UNIT' > ~/.config/systemd/user/robodojo-inspector.service
[Unit]
Description=AlphaApollo RoboDojo Harness Inspector (127.0.0.1:8765, read-only)
After=network.target

[Service]
Type=simple
WorkingDirectory=<REPO_DIR>/docs/domains/robotics/robodojo-inspector
ExecStart=/usr/bin/python3 -I <REPO_DIR>/docs/domains/robotics/robodojo-inspector/server.py \
  --host 127.0.0.1 --port 8765 \
  --roots <ROOT_DIR_1> <ROOT_DIR_2>
Restart=always
RestartSec=1

[Install]
WantedBy=default.target
UNIT

# 2) 文件监听单元：当 git pull 或手动编辑修改 server.py 时自动触发热重启
cat <<'UNIT' > ~/.config/systemd/user/robodojo-inspector-restart.path
[Unit]
Description=Watch RoboDojo Harness Inspector server.py for auto-restart

[Path]
PathChanged=<REPO_DIR>/docs/domains/robotics/robodojo-inspector/server.py
PathModified=<REPO_DIR>/docs/domains/robotics/robodojo-inspector/server.py
Unit=robodojo-inspector-restart.service

[Install]
WantedBy=default.target
UNIT

# 3) 热重启执行单元
cat <<'UNIT' > ~/.config/systemd/user/robodojo-inspector-restart.service
[Unit]
Description=Restart RoboDojo Harness Inspector after server.py update

[Service]
Type=oneshot
ExecStart=/usr/bin/systemctl --user restart robodojo-inspector.service
UNIT
```

2. **启用常驻并验证健康检查**：

```bash
systemctl --user daemon-reload
systemctl --user enable --now robodojo-inspector.service robodojo-inspector-restart.path
# 开启 linger，确保退出 SSH 后服务依然 24 小时常驻
loginctl enable-linger "$USER"

# 验证服务端正常
curl -fsS http://127.0.0.1:8765/api/health
# 期望输出：{"ok":true,"service":"robodojo-inspector"}
```

> **为什么前端更新免重启？** `web/index.html`、`web/app.js`、`web/styles.css` 每次请求都会直接从磁盘读取并返回 `Cache-Control: no-store, no-cache, must-revalidate`；而 `server.py` 改动后会由上面的 `.path` 单元在 ~1 秒内自动重启服务（若也希望监听 `_inspector/` 内部模块更新，可在 `[Path]` 段额外追加 `PathModified=<REPO_DIR>/docs/domains/robotics/robodojo-inspector/_inspector`）。

---

### 第 2 步：把 GPU 服务器的 `8765` 端口映射到本地（二选一）

#### 方案 A：SSH 端口转发（通用，任何有 SSH 权限的笔记本都能用）

在本地笔记本的 `~/.ssh/config` 中加一段专用配置：

```sshconfig
Host robodojo-ui
    HostName <gpu-host-or-ip>
    User <gpu-user>
    # 若需经跳板机访问，取消下行注释并填跳板机别名：
    # ProxyJump <jump-host>
    LocalForward 8765 127.0.0.1:8765
    ExitOnForwardFailure yes
    ServerAliveInterval 30
    ServerAliveCountMax 3
```

在本地终端执行一次后台转发：

```bash
ssh -fN robodojo-ui
```

之后在笔记本浏览器收藏并打开固定网址：**`http://localhost:8765`**。

#### 方案 B：跳板机 / 工作站 + Tailscale Serve（推荐，笔记本零操作、无需开终端）

如果你平时通过 Tailscale 连到一台工作站/跳板机（且该机器能免密 SSH 到 GPU 服务器）：

1. **在跳板机上配一条常驻 SSH 本地转发**（断线自动重连，开机自启）：

```bash
mkdir -p ~/.config/systemd/user
cat <<'UNIT' > ~/.config/systemd/user/robodojo-inspector-tunnel.service
[Unit]
Description=Local forward for RoboDojo Harness Inspector (127.0.0.1:8765)
After=network-online.target

[Service]
ExecStart=/usr/bin/ssh -NT -o BatchMode=yes -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o Compression=no \
  -L 127.0.0.1:8765:127.0.0.1:8765 <gpu-host>
Restart=always
RestartSec=10

[Install]
WantedBy=default.target
UNIT

systemctl --user daemon-reload
systemctl --user enable --now robodojo-inspector-tunnel.service
```

2. **在跳板机上用 Tailscale Serve 暴露端口（仅 Tailnet 私有网络可见）**：

```bash
tailscale serve --bg --tcp=8765 tcp://127.0.0.1:8765
# Windows 宿主机（WSL2 场景）则运行：
# tailscale.exe serve --bg --tcp=8765 tcp://127.0.0.1:8765
```

> 使用 `--tcp=8765` 的好处：仅限你自己的 Tailscale 内网访问（底层走 WireGuard 加密），不要求开启 Tailscale HTTPS 证书，且无论笔记本是否开启 MagicDNS，直接访问 **`http://<跳板机Tailscale-IP>:8765`** 或 **`http://<跳板机MagicDNS域名>:8765`** 都能打开。

---

### 第 3 步：日常刷新与更新工作流

| 场景 | 你需要做什么 |
|---|---|
| **跑出了新实验批次 / 新回合** | 直接在网页左侧点 **「↻ 刷新目录」**（或刷新浏览器），`--roots` 下的新批次自动列出，无需手动输入路径 |
| **临时想看 `--roots` 之外的目录** | 直接在页面左上角粘贴服务器目录路径点 **「加载」**，秒级挂载（只读） |
| **拉取最新前端 / 后端代码** | 在 GPU 服务器 `<REPO_DIR>` 执行 `git pull`，等待 ~1 秒后刷新本地浏览器即可（前端直读磁盘、后端自动热重启） |

#### 常见排查
- **网页打不开 / 空白连接**：先在 GPU 服务器执行 `curl -fsS http://127.0.0.1:8765/api/health` 确认服务存活，再检查跳板机或本机 SSH 转发进程（`systemctl --user status robodojo-inspector-tunnel.service` 或 `ssh -fN robodojo-ui`）。
- **新跑的实验没出现在列表里**：确认新实验目录位于 `--roots` 配置的父目录 6 层以内，且包含 `episode.json` 或 `run/episodes/*/episode.json`。
- **远程播放感觉偏慢**：确认 `robodojo-inspector.service` 使用的 Python 环境中已安装 `Pillow`（`python3 -c "import PIL"`），开启后每帧图像会从 ~400 KB PNG 自动压缩为 ~38 KB JPEG。

---

## 2. 临时单次启动（不配常驻时）

仅需 Python 3.10+ 标准库，无需 `pip install`：

```bash
# 方式 1：命令行传入一个或多个轨迹根目录（支持批次父目录、批次目录或单回合目录）
python3 docs/domains/robotics/robodojo-inspector/server.py \
  --host 127.0.0.1 \
  --port 8765 \
  --roots /path/to/robodojo-batches /path/to/another-run

# 方式 2：通过环境变量 ROBODOJO_INSPECTOR_ROOTS（冒号分隔）指定默认扫描根目录
export ROBODOJO_INSPECTOR_ROOTS="/path/to/robodojo-batches:/path/to/another-run"
python3 docs/domains/robotics/robodojo-inspector/server.py --host 127.0.0.1 --port 8765
```

---

## 3. 界面功能与快捷键

- **双时间轴联动 + 程序内子动作下钻**：顶部彩色 **Planner 轮次条**（按工具类别着色，底部亮蓝条标识驱动机器人的 `bash` / `run_python` 程序轮，红点标记 `locate` 失败 / `unreachable` / `stalled` / `contact=false` / `slip_suspected` / 沙箱报错 / relay 拒绝 / 无工具纯文本早停）+ **底层仿真步进度条**（支持倍速播放、整轮循环以及单个程序子动作 `▶` 循环回放，实时显示 `Turn X · 子动作 #k/N`）。
- **三路相机双视角模式 + 标定几何投影**：
  - **实时仿真步画面**：同步展示每一步的 `head`、`left_wrist`、`right_wrist`（640×480），悬停读取像素 `(x, y)`，点击放大；自动叠加单对或多对 `locate` 标记准星、对极线、`suggestion` 极线建议点、三角化 3D 点/轮廓中心，以及直接 `move` 或程序内多段中继 `move` 的完整轨迹与各段航点目标投影。
  - **Planner 决策输入图**：还原模型在生成当前轮 `tool_call` 时真正看到的 3 张图像（含程序执行后自动刷新的三路相机画面），自动标黄提示未刷新的旧腕部图像（`旧图(STALE)`）。
- **双臂 3D 运动学骨架与夹爪开口计**：基于 `actions.jsonl` 实时绘制桌面网格（`z=0.765m`）、左右臂完整连杆与指爪骨架、末端轨迹，以及带 `4 mm` `contact` 判定阈值红线的夹爪开口条与 `gripwatch` 滑脱监测提示（`slip_suspected`、抓后开口变化与位姿残差）。
- **流畅远程回放**：支持 HTTP/1.1 持久连接、帧同步播放防黑屏，以及可选 Pillow JPEG 流式压缩（无 Pillow 时自动无损回退 PNG；灯箱放大保持原始无损 PNG）。
- **右侧四栏检查器（支持 `⛶ 宽屏阅读`）**：
  - `本轮决策与反馈`：按工具定制的结构化参数与回执卡片；针对 `bash` / `run_python` 程序轮，自动提取 heredoc Python 代码、展示沙箱状态（`runner_error` / 退出码 / `robot_relay` 拒绝原因 / `S-2` 归因）并提供可点击跳转与逐段循环回放的 **程序内中继子动作时间轴**。
  - `全部轮次流`：支持按工具、`程序驱动轮次 (bash 中继)`、关键字（含子动作内容）、异常/截断/无接触过滤跳转。
  - `Planner 上下文`：Markdown 排版渲染 `CONTEXT.md` 与 `System Prompt`，`本轮完整消息栈 (Messages)` 支持按轮折叠、高亮本轮新增与按含图/异常筛选。
  - `统计与异常诊断`：全量 Tool Call 调用统计（区分模型直调与 `+k 中继` 次数）、**程序化控制与中继指标面板（`P_consistency`、`S-0` 漏斗、`S-1a` / `S-1b` 程序比、`S-2` 停止归因与拒绝分布、`S-3` 单程序动作数、`M-5t` 每次成功搬运模型轮数）**、Skills 挂载与读取/执行统计、长距离 `>8cm` 的 `precision` 搬运与异常轮次一键定位。
- **快捷键**：`Space` 播放/暂停 · `←` / `→` 单步前进后退 · `[` / `]` 切换上/下一轮 · `Esc` 关闭宽屏阅读或放大视图。

---

## 4. Module map

`server.py` is the supported CLI entry point and public import facade (compatible with direct execution `python3 server.py`, isolated mode `python3 -I server.py`, and `importlib.util.spec_from_file_location`). Internal implementations live under `_inspector/`:

```text
robodojo-inspector/
├── server.py                      # Thin CLI entry point and public re-export facade
├── _inspector/
│   ├── constants.py               # Domain constants, regexes, thresholds, root resolution, scalar helpers
│   ├── kinematics.py              # 3D quaternion math, skeleton/rigid-body extraction, step entries, rigid transport truth
│   ├── actions.py                 # Tool call summaries, locate overlays, receipt indexing, program turn parsing
│   ├── program_metrics.py         # P_consistency, S-0..S-3, and M-5t program telemetry
│   ├── diagnostics.py             # Tool inventory, skill usage stats, and anomaly detection
│   ├── turn_context.py            # Multimodal planner turn message stack reconstruction
│   ├── loaders.py                 # Read-only disk loaders for episode.json, native worker, and workspace artifacts
│   ├── episode_parser.py          # Turn/step timeline parsing and /api/episode payload assembly
│   ├── catalog.py                 # Thread-safe read-only TrajectoryCatalog, discovery, and mtime-aware LRU cache
│   └── http_server.py             # HTTP/1.1 handler, routes, gzip JSON, and optional Pillow JPEG streaming cache
└── web/                           # Zero-build static frontend (index.html, app.js, styles.css)
```
