# Robotics Tools

Domain-specific robotics tools for RoboDojo and general manipulation episodes.

`__init__.py` is a lazy facade (`__getattr__`) so importing
`alphaapollo.domains.robotics.tools.default_toolset` does not eagerly load
unrelated tool modules.

## Module map

### Default Toolset (`default_toolset.py` facade)

`default_toolset.py` is the stable public facade for the RoboDojo base and program
toolsets (`observe`, `locate`, `move`, `grasp`, `release`, `wait`, `finish`, and opt-in
`vla_act`). Its implementation lives in the sibling private package `_default_toolset/`:

| Module | Owns |
| --- | --- |
| `default_toolset.py` | Stable re-export facade and `__all__` surface for external callers and tests. |
| `_default_toolset/constants.py` | Canonical toolset IDs, robot geometry constants, motion/locate/VLA numeric parameters, and `ToolBehavior`. |
| `_default_toolset/specs.py` | Model-facing tool descriptions, JSON parameter schemas, `SPECS_BY_TOOLSET`, grant validators, and `ToolsetResponse`. |
| `_default_toolset/prompts.py` | System prompt templates, skill normalization/rendering (`InlineSkill`), `system_prompt`, `is_system_prompt`, `task_message`, and `toolset_identity`. |
| `_default_toolset/geometry.py` | Stateless pose/rotation math (`site_pose`, `site_rotation`, `link_target`), `move_budget`, two-view triangulation/auto-correction, top-face outlines, and image encoding/marking (`scipy` imported lazily inside rotation functions). |
| `_default_toolset/locate.py` | `locate` execution (shared `_triangulate_pair` helper, multi-pair outlines, single-view batching) and the `SingleViewClient` HTTP protocol boundary. |
| `_default_toolset/motion.py` | `move`, `grasp`, `release`, and `wait` execution, post-release departure, reach checks, interpolation, and gripper settling. |
| `_default_toolset/toolset.py` | Episode-bound `DefaultToolset` lifecycle, `observe`, gated `vla_act` segmented execution and gripper-intent resync, turn text projection, and image selection. |

### Shared Framework

Used by RoboDojo agentic and served recipes (`robodojo_fast10_agentic.yaml`,
`robodojo_pi05_agentic.yaml`,
`robodojo_default_toolset_programs_single_view_vla_gpt.yaml`):

| Module | Owns |
| --- | --- |
| `__init__.py` | Lazy re-export facade preserving the package import surface without eager cross-module imports. |
| `_shared.py` | Shared argument validation, JSON schema helpers, public observation payloads, and runtime failure formatting. |
| `catalog.py` | `FINISH_SPEC` and executable/environment robotics tool declarations. |
| `executor.py` | `RoboticsToolExecutor` capability enforcement and `build_robotics_tool_executors` handler binding. |
| `vla.py` | `vla_act` execution (`VLAActTool`, `VLAProvider`, `VLAStallPolicy`). |
| `control_arm.py` | `control_arm` bounded direct end-effector pose control (`DirectPoseTool`). |
| `inspection.py` | Read-only state/camera inspection tools (`view_env_state`, `view_camera_meta`, `back_project`). |
| `observations.py` | Observation-history tools (`inspect_image`, `review_history`). |
| `primitives.py` | Stable re-export facade for deterministic manipulation primitives (`move_to`, `retreat`, `rotate_wrist`, `set_gripper`) backed by `_primitives/`. |
| `_primitives/specs.py` | Action layouts, capability requirements, and tool schemas for manipulation primitives. |
| `_primitives/state.py` | Proprioception guards, gripper-intent preconditions, `PrimitiveFault`, and action assembly. |
| `_primitives/kinematics.py` | Pose kinematics, target resolution, and bounded servo step synthesis. |
| `_primitives/executor.py` | `PrimitiveTools` execution through `RobotEpisode`. |
