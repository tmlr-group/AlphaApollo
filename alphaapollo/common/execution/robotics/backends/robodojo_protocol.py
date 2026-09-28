"""Pinned RoboDojo panel identities; no simulator imports or task-state exposure."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from alphaapollo.common.execution.robotics.schemas import RobotActionComponent, RobotActionLayout

GPT_AS_POLICY_REVISION = "8f3d362b077d8efb77e2a7274d5b2c20e2243846"
ROBODOJO_REVISION = "ee67a1468510da7624a089164402359f2afc72c8"
OPENPI_REVISION = "432f82b1758c5b1202e42a3dfe014546dbc50871"
PROTOCOL = "gpt_as_policy_panel60_v1"
# Order: pinned hybrid_rollout/robodojo/evaluation.py TASKS. Horizons: each
# pinned task/RoboDojo/tasks/<task>.py's step_lim, also checked at preparation.
TASK_HORIZONS = {
    "organize_table": 1000,
    "classify_objects_by_language": 1100,
    "imitate_sorting_sequence": 1600,
    "arrange_largest_number": 1050,
    "pack_objects_into_box": 1300,
    "classify_objects": 1100,
    "build_tower": 1050,
    "make_kong": 600,
    "fold_clothes": 500,
    "put_bottles_into_dustbin": 700,
}
GENERALIZATION_TASKS = {"arrange_largest_number", "pack_objects_into_box", "fold_clothes"}
ACTION_LAYOUT = RobotActionLayout(
    layout_id="robodojo_arx_x5_joint_14d_v1",
    action_kind="joint_position",
    controller_type="ARX_X5",
    control_mode="absolute_joint_position",
    components=tuple(
        component
        for arm in ("left", "right")
        for component in (
            RobotActionComponent(
                f"{arm}_joints", 6, "absolute_joint_position", "rad", "robot_joint"
            ),
            RobotActionComponent(
                f"{arm}_gripper", 1, "continuous_opening", "normalized", "gripper", (0, 1)
            ),
        )
    ),
    robot_ids=("left", "right"),
    end_effector_ids=("left", "right"),
)


def native_panel(*, source_checkout, native_checkout, eval_seed, panel=None):
    """Run the pinned CPU-only panel builder/verifier in an isolated interpreter.

    This keeps the upstream generic `utils` namespace out of Apollo. The
    upstream verifier hashes its declared source files, layouts and support
    trajectories; it never unpickles the latter.
    """
    for root, revision in (
        (source_checkout, GPT_AS_POLICY_REVISION),
        (native_checkout, ROBODOJO_REVISION),
    ):
        head = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, timeout=10
        ).strip()
        if head != revision:
            raise ValueError(f"RoboDojo source revision mismatch: expected {revision}")
    subprocess.run(
        [
            "git",
            "-C",
            str(source_checkout),
            "diff",
            "--exit-code",
            "HEAD",
            "--",
            "hybrid_rollout/robodojo",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        timeout=10,
    )
    script = """
import json, sys
sys.path.insert(0, sys.argv[1])
from hybrid_rollout.robodojo.evaluation import freeze_panel, verify_assets
value = json.load(sys.stdin)
panel = value['panel']
if panel is None:
    panel = freeze_panel(sys.argv[2], 'apollo_robodojo_panel60_v1', value['eval_seed'])
verify_assets(panel, sys.argv[2])
print(json.dumps(panel))
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            script,
            str(Path(source_checkout).resolve()),
            str(Path(native_checkout).resolve()),
        ],
        input=json.dumps({"eval_seed": eval_seed, "panel": panel}),
        text=True,
        capture_output=True,
        timeout=120,
    )
    if result.returncode:
        raise ValueError(f"RoboDojo native panel verification failed: {result.stderr[-3000:]}")
    return json.loads(result.stdout)


def validate_robodojo_task(task):
    """Check every prepared case before acquiring an expensive worker."""
    meta = task.backend_metadata
    if (
        task.benchmark != "robodojo"
        or task.environment_version != ROBODOJO_REVISION
        or meta.get("source_revision") != ROBODOJO_REVISION
        or meta.get("protocol") != PROTOCOL
        or meta.get("suite") != "robodojo"
    ):
        raise ValueError("RoboDojo requires the pinned panel60 prepared task protocol")
    index = meta.get("task_index")
    if type(index) is not int or not 0 <= index < len(TASK_HORIZONS):
        raise ValueError("RoboDojo task index is outside the panel catalog")
    name = tuple(TASK_HORIZONS)[index]
    case = meta.get("case", {})
    if not isinstance(case, Mapping):
        raise ValueError("RoboDojo case must be a mapping")
    rollout = case.get("rollout_index")
    if type(rollout) is not int or not 0 <= rollout < 6:
        raise ValueError("RoboDojo rollout index must be in [0,5]")
    random = name in GENERALIZATION_TASKS and rollout >= 3
    layout = rollout % 3 if name in GENERALIZATION_TASKS else rollout
    expected = {
        "task": name,
        "replica_id": index,
        "runtime_task": name + ("_random" if random else ""),
        "variant": "random" if random else "standard",
        "layout_id": layout,
        "reset_seed": layout,
        "simulator_initial_seed": 0,
        "policy_rng_seed": 0,
    }
    if any(case.get(k) != v for k, v in expected.items()):
        raise ValueError("RoboDojo case differs from its task/variant/layout catalog")
    if type(case.get("eval_seed")) is not int or case["eval_seed"] not in (0, 1, 2):
        raise ValueError("RoboDojo eval_seed selects published group 0, 1 or 2")
    expected_id = f"{name}__{expected['variant']}__g{case['eval_seed']}__l{layout}"
    if case.get("case_id") != expected_id:
        raise ValueError("RoboDojo case_id differs from its task/variant/group/layout")
    if (
        meta.get("task_name") != name
        or meta.get("native_task") != expected["runtime_task"]
        or meta.get("max_episode_steps") != TASK_HORIZONS[name]
    ):
        raise ValueError("RoboDojo task name or native horizon differs from the catalog")
    for key in ("panel_sha256",):
        digest = meta.get(key)
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError(f"RoboDojo requires {key}")
