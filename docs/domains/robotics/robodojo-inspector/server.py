#!/usr/bin/env python3
"""AlphaApollo-Robotics / RoboDojo Harness Trajectory Inspector Server.

Pure Python 3.10+ stdlib HTTP server (zero third-party dependencies).
Reads recorded trajectory directories strictly in READ-ONLY mode.

This module is the supported CLI entry point and public facade; internal
implementations live under the sibling ``_inspector/`` package.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Support direct CLI execution (including ``python3 -I`` isolated mode) and
# ``importlib.util.spec_from_file_location`` from hyphenated directory paths.
_INSPECTOR_DIR = str(Path(__file__).resolve().parent)
if _INSPECTOR_DIR not in sys.path:
    sys.path.insert(0, _INSPECTOR_DIR)

from _inspector.actions import extract_program_code, summarize_tool_call  # noqa: E402
from _inspector.catalog import TrajectoryCatalog  # noqa: E402
from _inspector.constants import (  # noqa: E402
    CAM_TO_ROLE,
    CARRY_DROP_LOCAL_DRIFT_M,
    CONTACT_MIN_OPENING_M,
    ENV_ROOTS_VAR,
    FINAL_REFUSAL_CODES,
    GENERAL_TOOLS,
    GRASP_LIFT_MIN_DZ_M,
    GRASP_LIFT_WINDOW_STEPS,
    GRASP_SITE_LOCAL_M,
    GRIPPER_MAX_OPENING_M,
    HEREDOC_RE,
    HEX64_RE,
    MOTION_TOOLS,
    NO_EXIT_CODE_MARK,
    OPTIONAL_ROBOT_TOOLS,
    PROGRAM_TOOLS,
    RECIPE_SKILLS_DEFAULT_RE,
    RECIPE_SKILLS_ENABLED_RE,
    RELEASE_SETTLE_WINDOW_STEPS,
    ROBOT_TOOLS,
    S2_CLASSES,
    SENSING_TOOLS,
    SHIPPED_SCRIPT_RE,
    SKELETON_LINKS,
    SKILL_BULLET_RE,
    SKILL_MD_PATH_RE,
    SKILL_REF_RE,
    TRACEBACK_MARK,
    TRANSPORT_MIN_REST_Z_M,
    TRANSPORT_MIN_XY_DISP_M,
    make_ep_id,
    natural_key,
    resolve_initial_roots,
    round_nested,
    safe_mean,
    safe_median,
)
from _inspector.http_server import (  # noqa: E402
    InspectorHTTPHandler,
    ReusableThreadingHTTPServer,
    _PILImage,
    create_server,
)
from _inspector.kinematics import (  # noqa: E402
    compute_site_pos,
    dist2,
    dist3,
    mat_T_vec,
    quat_xyzw_rotate,
    quat_xyzw_to_mat,
)

__all__ = [
    "CAM_TO_ROLE",
    "CARRY_DROP_LOCAL_DRIFT_M",
    "CONTACT_MIN_OPENING_M",
    "ENV_ROOTS_VAR",
    "FINAL_REFUSAL_CODES",
    "GENERAL_TOOLS",
    "GRASP_LIFT_MIN_DZ_M",
    "GRASP_LIFT_WINDOW_STEPS",
    "GRASP_SITE_LOCAL_M",
    "GRIPPER_MAX_OPENING_M",
    "HEREDOC_RE",
    "HEX64_RE",
    "InspectorHTTPHandler",
    "MOTION_TOOLS",
    "NO_EXIT_CODE_MARK",
    "OPTIONAL_ROBOT_TOOLS",
    "PROGRAM_TOOLS",
    "RECIPE_SKILLS_DEFAULT_RE",
    "RECIPE_SKILLS_ENABLED_RE",
    "RELEASE_SETTLE_WINDOW_STEPS",
    "ROBOT_TOOLS",
    "ReusableThreadingHTTPServer",
    "S2_CLASSES",
    "SENSING_TOOLS",
    "SHIPPED_SCRIPT_RE",
    "SKELETON_LINKS",
    "SKILL_BULLET_RE",
    "SKILL_MD_PATH_RE",
    "SKILL_REF_RE",
    "TRACEBACK_MARK",
    "TRANSPORT_MIN_REST_Z_M",
    "TRANSPORT_MIN_XY_DISP_M",
    "TrajectoryCatalog",
    "_PILImage",
    "compute_site_pos",
    "create_server",
    "dist2",
    "dist3",
    "extract_program_code",
    "main",
    "make_ep_id",
    "mat_T_vec",
    "natural_key",
    "quat_xyzw_rotate",
    "quat_xyzw_to_mat",
    "resolve_initial_roots",
    "round_nested",
    "safe_mean",
    "safe_median",
    "summarize_tool_call",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument(
        "--roots",
        nargs="*",
        default=None,
        help=(
            "Initial trajectory directories to scan (read-only). "
            f"Falls back to ${ENV_ROOTS_VAR} (colon-separated) or empty."
        ),
    )
    args = parser.parse_args()

    roots = resolve_initial_roots(args.roots)
    server = create_server(host=args.host, port=args.port, roots=roots)
    cat = server.RequestHandlerClass.catalog.list_catalog()  # type: ignore[attr-defined]
    total_eps = sum(b["episode_count"] for b in cat["batches"])
    print(
        f"[inspector] Serving RoboDojo Harness Inspector on http://{args.host}:{args.port} "
        f"({len(cat['batches'])} batches, {total_eps} episodes indexed, READ-ONLY)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
