# Robotics Runtime Backends

Simulator backends and harness adapters for RoboDojo.

`__init__.py` is a lazy facade (`__getattr__`) so selecting one backend does not
import unrelated optional dependencies.

## Module map

### RoboDojo (`robodojo/`)

| Module | Owns |
| --- | --- |
| `robodojo/__init__.py` | Public backend facade (`RoboDojoBackend`, `connect_robodojo`, `ROBODOJO_REVISION`, `validate_robodojo_task`). |
| `robodojo/adapter.py` | `RobotBackend` over a serialized RoboDojo task stream with no motion replay. |
| `robodojo/capture.py` | Bounds RoboDojo camera capture resources across soft resets without bypassing pose randomization. |
| `robodojo/control.py` | Dual-arm action validation and acknowledged native control. |
| `robodojo/geometry.py` | Metric depth and optical calibration from single-slot tiled RGB capture. |
| `robodojo/grasp_geometry.py` | Pinned ARX-X5 pad geometry (`X5_GRASP_GEOMETRY`). |
| `robodojo/kinematics.py` | Robot-only ARX-X5 pose-to-joint damped least-squares solver for `control_arm`. |
| `robodojo/monocular.py` | Monocular metric depth estimation from RGB + calibration + proprioception. |
| `robodojo/observation.py` | Native camera and measured dual-arm observation projection. |
| `robodojo/protocol.py` | Bounded data-only transport protocol for the isolated native harness worker. |
| `robodojo/rpc.py` | Socket RPC client for Apollo's serialized native harness worker. |
| `robodojo/session.py` | Task-scoped worker process lifecycle with per-episode evidence. |
| `robodojo/worker.py` | Isolated native RoboDojo benchmark worker process serving serial Apollo RPC. |
| `robodojo/rdsim_launch.py` | Optional container worker launcher for RoboDojo harness runs. |
| `robodojo/rdsim_hostenv.py`, `rdsim_hostenv.requirements.txt` | Host Python environment validation helpers for containerized RoboDojo runs. |
| `robodojo/rdsim_site/sitecustomize.py` | Optional in-container source attestation hook. |

### Shared Framework

| Module | Owns |
| --- | --- |
| `__init__.py` | Lazy re-export facade for robotics backends and Core remote/recording helpers. |
| `harness.py` | Shared pinned harness loading and single-owner simulator session lifecycle. |
| `fake.py` | Deterministic in-memory backend for contract tests and local integration. |

### Parent `runtime/` modules

The parent `alphaapollo/domains/robotics/runtime/` package owns shared episode,
geometry, and service infrastructure:

| Module | Owns |
| --- | --- |
| `episode.py`, `evidence.py`, `pose.py` | `RobotEpisode` lifecycle, episode evidence contracts, and pose utilities. |
| `grasp_geometry.py`, `locate_geometry.py`, `gripper_commands.py` | Shared grasp/locate geometry helpers and boolean gripper-command intent handling. |
| `services.py`, `_service_supervisor.py`, `sources.py` | Service/process lifecycle supervision and pinned source verification (`sources.VERSIONS` re-exports AlphaCore's version manifest). |
