"""Bounded serial scheduling over a predeclared task index."""

from pathlib import Path

from examples.bio.minicell.assets import require

from .config import digest, read, save, task_matrix
from .experiment import AwaitingResponse, QueuePlanner, run_episode


def run_batch(config, bank, runs, tasks, queue, limit):
    require(type(limit) is int and limit > 0, "an explicit positive task limit is required")
    allowed = {digest(t) for stage in ("main", "ablation") for t in task_matrix(config, stage)}
    require(
        bool(tasks)
        and len({digest(t) for t in tasks}) == len(tasks)
        and all(digest(t) in allowed for t in tasks),
        "invalid or duplicate scheduled tasks",
    )
    runs = Path(runs)
    manifest = {
        "config_sha256": config.identity(),
        "tasks": tasks,
        "provider_queue": str(Path(queue).resolve()),
    }
    path = runs / "schedule.json"
    if path.exists():
        previous = read(path)
        require(
            {k: v for k, v in previous.items() if k != "provider_queue"}
            == {k: v for k, v in manifest.items() if k != "provider_queue"},
            "scheduled task index changed",
        )
        require(
            previous.get("provider_queue", manifest["provider_queue"])
            == manifest["provider_queue"],
            "scheduled provider queue changed",
        )
        if "provider_queue" not in previous:
            save(path, manifest)
    else:
        save(path, manifest)
    from .audit import audit_provider_queue

    audit_provider_queue(config, queue)
    completed = 0
    newly_completed = 0
    for task in tasks:
        root = runs / task["arm"] / str(task["repeat"]) / task["phenotype"]
        sealed = (root / "seal.json").exists()
        if not sealed and newly_completed >= limit:
            break
        try:
            run_episode(config, bank, root, planner=QueuePlanner(queue), **task)
        except AwaitingResponse as pending:
            return {"status": "awaiting_provider", "completed": completed, "request": str(pending)}
        completed += 1
        newly_completed += not sealed
    return {
        "status": "complete" if completed == len(tasks) else "task_limit",
        "completed": completed,
        "expected": len(tasks),
        "newly_completed": newly_completed,
    }
