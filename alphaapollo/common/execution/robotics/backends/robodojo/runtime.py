"""Verify RoboDojo source and asset identities before acquiring a worker."""

import json
import subprocess
import sys
from pathlib import Path

from alphaapollo.common.execution.robotics.sources import git_output

from .contracts import GPT_AS_POLICY_REVISION, ROBODOJO_REVISION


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
        head = git_output(Path(root), "rev-parse", "HEAD")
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
