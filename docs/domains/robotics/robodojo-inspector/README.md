# AlphaApollo-Robotics · RoboDojo Harness Inspector

A zero-dependency, read-only **web trajectory inspector for RoboDojo harness runs**. It reads raw run and batch directories directly on the evaluation server (`episode.json`, `artifacts/`, `actions.jsonl`, `evaluation_outcome.json`, `CONTEXT.md`, `recipe.yaml`) without pre-encoding video bundles with FFmpeg.

---

## 1. Persistent Setup: Live Inspection in Your Local Browser

Configure the server once, bookmark a fixed URL in your local browser, and get:
- **Automatic batch discovery** — click **Refresh Catalog** (or reload the page) after a new run finishes; no manual path entry needed.
- **Hot reload on code updates** — run `git pull` on the server; frontend assets reload immediately and `systemd` restarts the backend automatically.
- **Resilient remote access** — persistent `systemd --user` services and SSH/Tailscale tunnels recover automatically across sleep or network drops.

### Step 1: Configure a Persistent Service with Auto-Scan & Hot Restart on the GPU Host

Start `server.py` with `--roots` pointing to your top-level batch directories (recursive scan up to 6 levels deep, refreshed on every `/api/catalog` request), paired with `systemd --user` service and `.path` units.

> **Smooth remote playback tip**: The server runs on the Python 3.10+ standard library alone. If a Python environment with `Pillow` is available (such as `/usr/bin/python3` on Ubuntu), prefer it: remote playback automatically enables ~38 KB JPEG streaming compression over HTTP/1.1 persistent connections (falling back losslessly to PNG when Pillow is absent).

1. **Create the user service directory and write three unit files** (replace `<REPO_DIR>` with your AlphaApollo checkout path and `<ROOT_DIR_1>` / `<ROOT_DIR_2>` with one or more space-separated parent directories containing run/batch trajectories):

```bash
mkdir -p ~/.config/systemd/user

# 1) Main service: bind 127.0.0.1:8765 only, auto-start and restart on exit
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

# 2) Path watcher: automatically restart when server.py changes (e.g., after git pull)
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

# 3) One-shot restart trigger
cat <<'UNIT' > ~/.config/systemd/user/robodojo-inspector-restart.service
[Unit]
Description=Restart RoboDojo Harness Inspector after server.py update

[Service]
Type=oneshot
ExecStart=/usr/bin/systemctl --user restart robodojo-inspector.service
UNIT
```

2. **Enable the units and verify the health endpoint**:

```bash
systemctl --user daemon-reload
systemctl --user enable --now robodojo-inspector.service robodojo-inspector-restart.path
# Keep user services running after SSH logout
loginctl enable-linger "$USER"

# Verify health endpoint
curl -fsS http://127.0.0.1:8765/api/health
# Expected output: {"ok":true,"service":"robodojo-inspector"}
```

> **Why do frontend updates need no restart?** `web/index.html`, `web/app.js`, and `web/styles.css` are read from disk on each request with `Cache-Control: no-store, no-cache, must-revalidate`. Changes to `server.py` trigger a ~1-second restart via the `.path` unit (to also watch `_inspector/` module updates, add `PathModified=<REPO_DIR>/docs/domains/robotics/robodojo-inspector/_inspector` under `[Path]`).

---

### Step 2: Forward Port `8765` to Your Local Machine (Choose Option A or B)

#### Option A: SSH Port Forwarding (Works on Any Machine with SSH Access)

Add a host block to `~/.ssh/config` on your laptop:

```sshconfig
Host robodojo-ui
    HostName <gpu-host-or-ip>
    User <gpu-user>
    # Uncomment if connecting through a jump host:
    # ProxyJump <jump-host>
    LocalForward 8765 127.0.0.1:8765
    ExitOnForwardFailure yes
    ServerAliveInterval 30
    ServerAliveCountMax 3
```

Start the background tunnel once:

```bash
ssh -fN robodojo-ui
```

Open and bookmark **`http://localhost:8765`** in your browser.

#### Option B: Jump Host / Workstation + Tailscale Serve (Zero Laptop Terminal Setup)

If you access your GPU host through a workstation or jump host on your Tailnet (with passwordless SSH to the GPU host):

1. **Create a persistent SSH local-forward unit on the jump host**:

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

2. **Expose the port privately on your Tailnet with Tailscale Serve**:

```bash
tailscale serve --bg --tcp=8765 tcp://127.0.0.1:8765
# On Windows host (WSL2 setups):
# tailscale.exe serve --bg --tcp=8765 tcp://127.0.0.1:8765
```

> Using `--tcp=8765` keeps traffic private to your WireGuard Tailnet without requiring Tailscale HTTPS certificates, and works via either **`http://<jump-host-tailscale-ip>:8765`** or **`http://<jump-host-magicdns>:8765`**.

---

### Step 3: Daily Workflow & Troubleshooting

| Scenario | Action |
|---|---|
| **New batch or episode finished** | Click **Refresh Catalog** in the left sidebar (or reload the browser); new directories under `--roots` appear automatically. |
| **Inspect a directory outside `--roots`** | Paste the server directory path in the top-left loader input and click **Load** to mount it read-only on the fly. |
| **Pull updated inspector code** | Run `git pull` in `<REPO_DIR>` on the GPU host, wait ~1 second, and refresh your browser. |

#### Common Troubleshooting
- **Page does not load / connection refused**: Verify `curl -fsS http://127.0.0.1:8765/api/health` on the GPU host, then check your SSH forward (`systemctl --user status robodojo-inspector-tunnel.service` or `ssh -fN robodojo-ui`).
- **New run missing from catalog**: Confirm the run directory sits within 6 directory levels of a configured `--roots` path and contains `episode.json` or `run/episodes/*/episode.json`.
- **Slow remote playback**: Verify the Python interpreter in `robodojo-inspector.service` has `Pillow` installed (`python3 -c "import PIL"`), which compresses frames from ~400 KB PNG to ~38 KB JPEG during streaming.

---

## 2. One-Off Launch (Without `systemd`)

Requires only Python 3.10+ standard library (no `pip install` needed):

```bash
# Option 1: Pass one or more root directories via --roots (batch parents, batch dirs, or single runs)
python3 docs/domains/robotics/robodojo-inspector/server.py \
  --host 127.0.0.1 \
  --port 8765 \
  --roots /path/to/robodojo-batches /path/to/another-run

# Option 2: Set colon-separated default scan roots via ROBODOJO_INSPECTOR_ROOTS
export ROBODOJO_INSPECTOR_ROOTS="/path/to/robodojo-batches:/path/to/another-run"
python3 docs/domains/robotics/robodojo-inspector/server.py --host 127.0.0.1 --port 8765
```

### HTTP Endpoints

- `GET /api/health` — Liveness check (`{"ok": true, "service": "robodojo-inspector"}`).
- `GET /api/catalog` — Scans configured `--roots` (plus any dynamically loaded read-only paths) and returns discovered batches and episodes.
- `GET /api/episode` — Parses and returns the turn/step timeline, camera overlays, 3D kinematics, planner context, and program telemetry for a selected episode.

---

## 3. UI Features & Keyboard Shortcuts

- **Synchronized Dual Timeline + Program Sub-Action Drilldown**:
  - Top color-coded **Planner Turn Strip** (colored by tool category, bright blue underline for robot-driving `bash`/`run_python` program turns, red markers for failed `locate`, `unreachable`, `stalled`, `contact=false`, `slip_suspected`, sandbox errors, relay refusals, and text-only early stops).
  - **Low-Level Simulation Step Scrubber** with variable-speed playback, full-turn looping, and single program sub-action loop replay (`Turn X · Sub-action #k/N`).
- **Three-Camera Dual View Modes + Calibrated Geometry Overlays**:
  - **Live Simulation Frames**: Synchronized `head`, `left_wrist`, and `right_wrist` (`640x480`) views with hover pixel `(x, y)` readout and click-to-zoom lightbox. Automatically overlays single- or multi-pair `locate` crosshairs, epipolar lines, `suggestion` points, triangulated 3D points/outline centers, and full direct or multi-segment relayed `move` trajectories and waypoints.
  - **Planner Input Frames**: Reconstructs the exact 3 images seen by the model when generating the current turn's `tool_call` (including refreshed post-program camera frames), highlighting unrefreshed wrist views in yellow (`STALE`).
- **3D Dual-Arm Kinematics Skeleton & Gripper Opening Meter**: Real-time tabletop grid (`z = 0.765 m`), full left/right link and finger skeletons, end-effector trails from `actions.jsonl`, gripper opening bars with the `4 mm` `contact` threshold line, and `gripwatch` slip indicators (`slip_suspected`, opening change since grasp, and pose residuals).
- **Smooth Remote Playback**: HTTP/1.1 persistent connections, frame-synchronized playback without flicker, and optional Pillow JPEG streaming compression (lossless PNG fallback when Pillow is absent; lightbox zoom always serves lossless PNG).
- **Four-Tab Right Inspector (with Widescreen Mode)**:
  - **Turn Decision & Receipt**: Structured per-tool argument and receipt cards; for `bash`/`run_python` program turns, extracts heredoc Python code, displays sandbox status (`runner_error`, exit code, `robot_relay` refusal reason, `S-2` attribution), and renders a clickable, loop-playable **relayed sub-action timeline**.
  - **All Turns Stream**: Filter and jump by tool, program-driven turns (`bash` relay), keyword (including sub-action content), anomalies, truncations, or `contact=false`.
  - **Planner Context**: Markdown rendering of `CONTEXT.md` and the System Prompt, plus a collapsible per-turn **Full Message Stack** highlighting newly added messages with image/anomaly filters.
  - **Stats & Anomaly Diagnostics**: Complete tool-call breakdown (separating direct model calls vs. `+k` relayed calls), **program & relay telemetry panel (`P_consistency`, `S-0` funnel, `S-1a`/`S-1b` program share, `S-2` stop attribution and refusal breakdown, `S-3` actions per program, `M-5t` model turns per successful transport)**, mounted/read/executed skill stats, and one-click jump to long (`> 8 cm`) `precision` moves or anomalous turns.
- **Keyboard Shortcuts**: `Space` play/pause · `←` / `→` step backward/forward · `[` / `]` previous/next turn · `Esc` exit widescreen or lightbox zoom.

---

## 4. Module Map

`server.py` is the supported CLI entry point and public import facade (compatible with direct execution `python3 server.py`, isolated mode `python3 -I server.py`, and `importlib.util.spec_from_file_location`). Internal modules live under `_inspector/`:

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
