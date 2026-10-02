"""Four-task, 15-layout comparison with the harness Memory reproduction.

This is a distinct diagnostic panel, not GPT-as-Policy's ten-task panel60.
The pinned upstream builder still hashes and verifies native source and assets.
Only its fixed case enumeration is replaced, within an isolated process.
"""

PROTOCOL = "robodojo_harness_memory60_v1"
TASK_HORIZONS = {
    "cover_blocks": 800,
    "match_and_pick_from_conveyor": 700,
    "swap_T": 400,
    "imitate_sorting_sequence": 1600,
}


def freeze_candidates(evaluation, source, panel):
    """Freeze the complete ordered reserve, including support-arm recordings."""
    from pathlib import Path

    source = Path(source).resolve()
    candidates = {}
    for task in TASK_HORIZONS:
        rows = []
        for index, path in enumerate(evaluation.layout_files(source, task, panel["eval_seed"])):
            trajectories = []
            if task == "imitate_sorting_sequence":
                trajectories = [
                    source
                    / "Assets/Traj/RoboDojo"
                    / task
                    / str(panel["eval_seed"])
                    / f"{index}.pkl"
                ]
            rows.append(
                dict(
                    layout_id=index,
                    layout=evaluation.file_record(source, path),
                    native_support_trajectories=[
                        evaluation.file_record(source, p) for p in trajectories
                    ],
                )
            )
        if len(rows) < 15:
            raise ValueError(f"Memory task {task} has fewer than 15 candidate layouts")
        candidates[task] = rows
    panel["layout_candidates"] = candidates
    panel["invalid_layout_policy"] = (
        "Consume ordered candidates; skip reset-time native UnStableError; "
        "fail on infrastructure errors"
    )
    panel["panel_sha256"] = evaluation.canonical_sha256(
        {k: v for k, v in panel.items() if k != "panel_sha256"}
    )


def verify_candidates(evaluation, source, panel):
    """Verify reserve assets before the worker may select beyond the nominal slots."""
    from pathlib import Path

    if set(panel.get("layout_candidates", {})) != set(TASK_HORIZONS):
        raise ValueError("Memory panel lacks the frozen layout reserve; regenerate the dataset")
    source = Path(source).resolve()
    for task, rows in panel["layout_candidates"].items():
        files = evaluation.layout_files(source, task, panel["eval_seed"])
        if len(rows) != len(files) or len(rows) < 15:
            raise ValueError(f"Memory layout reserve changed: {task}")
        for index, (row, path) in enumerate(zip(rows, files, strict=True)):
            if row["layout_id"] != index or row["layout"] != evaluation.file_record(source, path):
                raise ValueError(f"Memory layout identity changed: {task}/{index}")
            expected = []
            if task == "imitate_sorting_sequence":
                expected = [
                    evaluation.file_record(
                        source,
                        source
                        / "Assets/Traj/RoboDojo"
                        / task
                        / str(panel["eval_seed"])
                        / f"{index}.pkl",
                    )
                ]
            if row["native_support_trajectories"] != expected:
                raise ValueError(f"Memory support trajectory changed: {task}/{index}")


def case_specs(eval_seed=0):
    if type(eval_seed) is not int or eval_seed != 0:
        raise ValueError("The harness Memory comparison requires layout group 0")
    for replica, task in enumerate(TASK_HORIZONS):
        for layout in range(15):
            yield dict(
                case_id=f"{task}__standard__g0__l{layout}",
                task=task,
                runtime_task=task,
                variant="standard",
                replica_id=replica,
                rollout_index=layout,
                eval_seed=0,
                layout_id=layout,
                reset_seed=layout,
                simulator_initial_seed=0,
                policy_rng_seed=0,
            )


def validate_task(task):
    from .contracts import ROBODOJO_REVISION

    meta = task.backend_metadata
    case = meta.get("case", {})
    index = meta.get("task_index")
    rollout = case.get("rollout_index")
    if type(index) is not int or not 0 <= index < 4:
        raise ValueError("Memory task index must be in [0,3]")
    if type(rollout) is not int or not 0 <= rollout < 15:
        raise ValueError("Memory rollout index must be in [0,14]")
    expected = list(case_specs())[index * 15 + rollout]
    name = expected["task"]
    if (
        task.benchmark != "robodojo"
        or task.environment_version != ROBODOJO_REVISION
        or meta.get("source_revision") != ROBODOJO_REVISION
        or meta.get("protocol") != PROTOCOL
        or meta.get("suite") != "robodojo"
        or meta.get("task_name") != name
        or meta.get("native_task") != name
        or meta.get("max_episode_steps") != TASK_HORIZONS[name]
        or any(case.get(k) != v for k, v in expected.items())
    ):
        raise ValueError("Memory case differs from the frozen comparison catalog")
    digest = meta.get("panel_sha256", "")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("Memory panel requires a SHA256 identity")
