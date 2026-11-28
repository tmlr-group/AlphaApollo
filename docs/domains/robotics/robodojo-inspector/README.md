# RoboDojo Harness Inspector

Local read-only web UI for inspecting RoboDojo run and batch directories (`episode.json`, `artifacts/`, `actions.jsonl`, `evaluation_outcome.json`, `CONTEXT.md`, `recipe.yaml`). Uses Python 3.10+ standard library only; if `Pillow` is installed, streamed frames use JPEG (~38 KB) instead of PNG (~400 KB), while lightbox zoom always serves lossless PNG.

## Usage

```bash
python3 docs/domains/robotics/robodojo-inspector/server.py \
  --host 127.0.0.1 \
  --port 8765 \
  --roots /path/to/robodojo-batches /path/to/another-run
```

You can also pass colon-separated scan roots through `ROBODOJO_INSPECTOR_ROOTS`. Directories are scanned recursively up to 6 levels deep on each catalog refresh; arbitrary read-only paths outside `--roots` can be loaded from the top-left path box in the UI.

The path box can read any file the server process can read, so keep `--host 127.0.0.1` and reach it through an SSH tunnel; do not bind the inspector to a public interface.

For remote GPU hosts, forward the loopback port over SSH and open `http://localhost:8765`:

```bash
ssh -fN -L 8765:127.0.0.1:8765 <user>@<gpu-host>
```

### Persistent Service (Optional)

To keep the inspector running across SSH disconnects on Linux, wrap `server.py` in a `systemd --user` unit:

```ini
# ~/.config/systemd/user/robodojo-inspector.service
[Unit]
Description=RoboDojo Harness Inspector (127.0.0.1:8765, read-only)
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
```

Enable it and check liveness:

```bash
systemctl --user daemon-reload
systemctl --user enable --now robodojo-inspector.service
loginctl enable-linger "$USER"
curl -fsS http://127.0.0.1:8765/api/health
# {"ok":true,"service":"robodojo-inspector"}
```

Static frontend files (`web/index.html`, `web/app.js`, `web/styles.css`) are read from disk on each request with `Cache-Control: no-store`, so frontend edits take effect on browser reload.

## HTTP Endpoints

- `GET /api/health`: returns `{"ok": true, "service": "robodojo-inspector"}`.
- `GET /api/catalog`: scans `--roots` and dynamically loaded paths and returns discovered batches and episodes.
- `GET /api/episode`: parses turn/step timelines, camera overlays, 3D kinematics, planner context, and program telemetry for one episode.

## UI Overview & Shortcuts

- **Timelines**: top planner turn strip (colored by tool, underlined for robot-driving `bash`/`run_python` turns, red markers for failed `locate`, `unreachable`, `stalled`, `contact=false`, `slip_suspected`, sandbox errors, relay refusals, and early text-only stops) synced with a low-level simulation step scrubber and sub-action loop replay.
- **Camera views**: switches between live simulation frames (`head`, `left_wrist`, `right_wrist`, `640x480` with pixel readout, zoom, `locate` crosshairs/epipolar lines, and `move` trajectories) and exact planner input frames (flagging unrefreshed views as `STALE`).
- **3D kinematics & grippers**: tabletop grid (`z = 0.765 m`), dual-arm link/finger skeletons, end-effector trails from `actions.jsonl`, gripper opening meters with the `4 mm` contact line, and `gripwatch` slip indicators.
- **Right inspector tabs**: Turn Decision & Receipt (including extracted heredoc Python code and clickable relayed sub-actions), All Turns Stream (filterable by tool, keyword, anomalies, or `contact=false`), Planner Context (`CONTEXT.md`, system prompt, and per-turn message stack), and Stats & Diagnostics (direct vs. relayed call counts, `P_consistency`, `S-0..S-3`, `M-5t`, skill usage, and anomaly jumps).
- **Program metrics** (Stats tab): `P_consistency` checks that every relayed program action has a receipt; `S-0` is the program execution funnel (`bash` / `run_python` calls that started, acted, or were refused); `S-1a` / `S-1b` are the shares of motion actions, and of all robot actions including `observe` / `locate`, executed through programs; `S-2` classifies each program's outcome; `S-3` is the mean number of relayed actions per acting program; `M-5t` is the mean number of model turns per successful rigid-object transport (not computed for `fold_clothes`).
- **Keyboard shortcuts**: `Space` play/pause, `←` / `→` step backward/forward, `[` / `]` previous/next turn, `Esc` exit widescreen or zoom.

## Module Layout

`server.py` is the CLI entrypoint and public import facade (works via `python3 server.py`, `python3 -I server.py`, and `importlib.util.spec_from_file_location`). Implementation modules live in `_inspector/`:

```text
robodojo-inspector/
├── server.py                      # CLI entrypoint and public facade
├── _inspector/
│   ├── constants.py               # Constants, regexes, thresholds, root resolution
│   ├── kinematics.py              # Quaternion math, skeletons, step entries, rigid transport truth
│   ├── actions.py                 # Tool summaries, locate overlays, receipt indexing, program parsing
│   ├── program_metrics.py         # P_consistency, S-0..S-3, and M-5t telemetry
│   ├── diagnostics.py             # Tool inventory, skill stats, anomaly detection
│   ├── turn_context.py            # Planner turn message stack reconstruction
│   ├── loaders.py                 # Read-only loaders for episode, worker, and workspace artifacts
│   ├── episode_parser.py          # Timeline parsing and /api/episode payload assembly
│   ├── catalog.py                 # Thread-safe TrajectoryCatalog and mtime-aware LRU cache
│   └── http_server.py             # HTTP/1.1 handler, routes, gzip JSON, optional Pillow JPEG cache
└── web/                           # Static frontend (index.html, app.js, styles.css)
```
