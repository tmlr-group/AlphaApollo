"""Verify RoboDojo source and asset identities before acquiring a worker."""

import json
import subprocess
import sys
from pathlib import Path

from alphaapollo.common.execution.robotics.sources import git_output

from .contracts import GPT_AS_POLICY_REVISION, ROBODOJO_REVISION


def native_panel(*, source_checkout, native_checkout, eval_seed, panel=None, memory=False):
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
from hybrid_rollout.robodojo import evaluation
value = json.load(sys.stdin)
panel = value['panel']
memory = value['memory'] or (
    panel is not None and panel.get('panel_id') == 'robodojo_harness_memory60_v1'
)
if memory:
    sys.path.insert(0, sys.argv[3])
    from alphaapollo.common.execution.robotics.backends.robodojo.memory_panel import (
        case_specs, freeze_candidates, verify_candidates,
    )
    evaluation.case_specs = case_specs
if panel is None:
    panel_id = 'robodojo_harness_memory60_v1' if memory else 'apollo_robodojo_panel60_v1'
    panel = evaluation.freeze_panel(sys.argv[2], panel_id, value['eval_seed'])
    if memory:
        panel['seed_semantics']['policy_rng_seed'] = (
            'One seed0 stream per task, one dummy warmup inference before evaluation'
        )
        panel['scope'] = 'harness_memory_four_tasks_15_layouts_each'
        panel['panel_sha256'] = evaluation.canonical_sha256(
            {k:v for k,v in panel.items() if k != 'panel_sha256'}
        )
        freeze_candidates(evaluation, sys.argv[2], panel)
evaluation.verify_assets(panel, sys.argv[2])
if memory:
    verify_candidates(evaluation, sys.argv[2], panel)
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
            str(Path(__file__).resolve().parents[6]),
        ],
        input=json.dumps({"eval_seed": eval_seed, "panel": panel, "memory": memory}),
        text=True,
        capture_output=True,
        timeout=120,
    )
    if result.returncode:
        raise ValueError(f"RoboDojo native panel verification failed: {result.stderr[-3000:]}")
    return json.loads(result.stdout)
