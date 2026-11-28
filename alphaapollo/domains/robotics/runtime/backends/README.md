# Robotics Runtime Backends

Simulator backends and harness adapters for RoboDojo and non-RoboDojo benchmarks.

`__init__.py` is a lazy facade (`__getattr__`) so selecting one backend does not
import unrelated benchmark packages. Backends marked below as non-RoboDojo, and
the dev diagnostics, are maintained on the development branch only and are absent
from RoboDojo releases; config validation then rejects those backend types early.

## Module map

### RoboDojo Release Core (`robodojo/`)

Included in a RoboDojo release:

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
| `robodojo/rdsim_launch.py` | Launches the RoboDojo harness worker inside a verified `rd-sim` container environment. |
| `robodojo/rdsim_hostenv.py`, `rdsim_hostenv.requirements.txt` | Builds and validates the host Python environment for `rd-sim` runs. |
| `robodojo/rdsim_site/sitecustomize.py` | In-container source attestation hook activated via `RDSIM_ATTEST`. |

### Shared Framework (kept in RoboDojo release)

| Module | Owns |
| --- | --- |
| `__init__.py` | Lazy re-export facade for all benchmark backends and Core remote/recording helpers. |
| `harness.py` | Shared pinned harness loading and single-owner simulator session lifecycle. |
| `fake.py` | Deterministic in-memory backend for contract tests and local integration. |

### Dev Diagnostics (`robodojo/` offline parity & replay, development branch only)

Kept on the development branch for offline host parity and deterministic trace replay checks:

| Module | Owns |
| --- | --- |
| `robodojo/rdsim_agent_check.py` | Cross-host agent-path parity check replayed through `rd-sim`. |
| `robodojo/rdsim_agent/rdverify_agent.py`, `agent_replay_v1.json` | In-container agent-path replay entrypoint and trace fixture for `rd-sim replay`. |
| `robodojo/replay_compare.py` | Step-by-step comparison of two RoboDojo episodes replaying the same native action sequence. |

### Parent `runtime/` modules (kept in RoboDojo release)

The parent `alphaapollo/domains/robotics/runtime/` package owns shared episode,
geometry, and service infrastructure:

| Module | Owns |
| --- | --- |
| `episode.py`, `evidence.py`, `pose.py` | `RobotEpisode` lifecycle, episode evidence contracts, and pose utilities. |
| `grasp_geometry.py`, `locate_geometry.py`, `gripper_commands.py` | Shared grasp/locate geometry helpers and boolean gripper-command intent handling. |
| `services.py`, `_service_supervisor.py`, `sources.py`, `versions.json` | Service/process lifecycle supervision, pinned source verification, and shared runtime version manifest. |

### Non-RoboDojo Benchmarks & Harness Tooling (excluded from RoboDojo release)

Active and tested on `main`, but excluded when cutting a RoboDojo-only release:

| Package / Module | Benchmark | Owns |
| --- | --- | --- |
| `libero/` | LIBERO & LIBERO-Pro | Official OpenPI LIBERO/LIBERO-Pro adapter (`adapter`, `control`, `injected`, `observation`, `protocol`, `runtime`, `validation`). |
| `robocasa/` | RoboCasa365 | Official OpenPI RoboCasa adapter (`adapter`, `control`, `observation`, `protocol`, `runtime`). |
| `vlabench/` | VLABench | VLABench adapter (`adapter`, `protocol`, `runtime`) with lazy simulator import. |
| `../body.py` | RoboCasa365 / mobile base | Mobile base and torso command schemas used only by RoboCasa and `control_body`/`review`. |
| `../containers.py`, `../_containers/` | Non-RoboDojo harness tooling | Stdlib-only container build/exec facade over `_containers/{catalog,recipe,lifecycle,cli}.py` (pinned versions, provider wheel checks, Dockerfile rendering, Podman/Docker lifecycle, and CLI forwarding). |
