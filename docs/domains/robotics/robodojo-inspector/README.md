# RoboDojo inspector

The inspector is a local, read-only web viewer for RoboDojo run and batch directories. Use it to step through an episode: what the planner saw, what it called, and what the robot did.

It needs Python 3.10 or later and nothing else. If Pillow is installed, it streams frames as JPEG instead of PNG, which loads faster. Zoomed frames are always PNG.

## Start it

```bash
python3 docs/domains/robotics/robodojo-inspector/server.py \
  --host 127.0.0.1 --port 8765 \
  --roots /path/to/robodojo-batches /path/to/another-run
```

Then open `http://127.0.0.1:8765`. Instead of `--roots`, you can set `ROBODOJO_INSPECTOR_ROOTS` to a colon-separated list. The inspector scans each root up to 6 levels deep. You can also load another directory from the path box at the top left of the page.

The path box can read any file the server process can read. Keep the server on `127.0.0.1` and never bind it to a public interface. To view a remote machine, forward the port over SSH and open `http://localhost:8765`:

```bash
ssh -fN -L 8765:127.0.0.1:8765 <user>@<gpu-host>
```

## Keep it running (optional)

On Linux, a `systemd --user` unit keeps the inspector up after you log out:

```ini
# ~/.config/systemd/user/robodojo-inspector.service
[Unit]
Description=RoboDojo inspector (127.0.0.1:8765, read-only)

[Service]
ExecStart=/usr/bin/python3 -I <REPO_DIR>/docs/domains/robotics/robodojo-inspector/server.py \
  --host 127.0.0.1 --port 8765 --roots <ROOT_DIR_1> <ROOT_DIR_2>
Restart=always

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload
systemctl --user enable --now robodojo-inspector.service
loginctl enable-linger "$USER"
curl -fsS http://127.0.0.1:8765/api/health   # {"ok":true,"service":"robodojo-inspector"}
```

## What you see

- Timelines. A strip of planner turns, colored by tool, sits above a scrubber over simulator steps. Red marks show failures such as a failed `locate`, an unreachable or stalled move, a grasp without contact, or a refused relay call.
- Camera views. You can switch between the simulator frames and the exact frames the planner received. Frames the planner had not refreshed are marked `STALE`. Overlays show `locate` marks and `move` paths.
- 3D view. It shows the table, both arms, end-effector trails and gripper openings.
- Side panel. It has four tabs: the selected turn and its result, a filterable list of all turns, the planner context (`CONTEXT.md`, system prompt and messages), and statistics.

Keys: `Space` plays or pauses, `←` and `→` step, `[` and `]` jump between turns, `Esc` leaves zoom or widescreen.

## Program statistics

The statistics tab measures how the agent used programs:

| Metric | Meaning |
|---|---|
| `P_consistency` | Every robot action run by a program has a receipt |
| `S-0` | Program calls that started, acted, or were refused |
| `S-1a`, `S-1b` | Share of motion actions, and of all robot actions, run through programs |
| `S-2` | Outcome of each program |
| `S-3` | Mean robot actions per acting program |
| `M-5t` | Mean model turns per successful rigid-object transport (not for `fold_clothes`) |

The server code is in `server.py` and `_inspector/`, and the page is in `web/`. The server reads page files on every request, so edits show up on reload.
