# Robotics Tools

Domain-specific robotics tools for RoboDojo and general manipulation episodes.

## Module map

### Default RoboDojo toolset (`default_toolset.py` facade)

`default_toolset.py` is the stable public facade for the RoboDojo v1.2.4 / P1 default
toolset (`observe`, `locate`, `move`, `grasp`, `release`, `wait`, `finish`, and opt-in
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

### Other tools in this package

- `catalog.py`, `executor.py`, `observations.py`, `primitives.py` (with `_primitives/`),
  `control_arm.py`, `control_body.py`, `inspection.py`, `mcp.py`, `navigation.py`,
  `perception.py`, `review.py`, `vla.py`, `serving/`.
