"""One independent FlashInfer chain through Apollo Pi and the existing Diana queue."""

import argparse
import dataclasses
import hashlib
import json
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

from session import make_runtime

EXAMPLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLE / "diana_pipeline"))
from prompt_profile import history_indices, validate_history_window  # noqa: E402
from runner import evaluate, summarize  # noqa: E402


def plain(value):
    if dataclasses.is_dataclass(value):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    return value


def main():
    from alphaapollo.reasoning.agents.agent_runtime import AgentTask

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    validate_history_window(config, fresh_sessions=not config.get("reuse_session", True))
    root = Path(config["output_directory"])
    root.mkdir(parents=True, exist_ok=False)
    task_spec = json.loads(Path(config["task_file"]).read_text())
    task = SimpleNamespace(**task_spec)
    runtime = make_runtime(config)
    feedback = ""
    previous = ""
    history = []
    records = []
    try:
        for round_index in range(config["rounds"]):
            folder = root / f"round-{round_index + 1:02d}"
            folder.mkdir()
            indices = []
            prompt = task.problem if round_index == 0 else feedback
            if round_index > 0 and not config.get("reuse_session", True):
                prompt = task.problem + "\n\nPrevious candidate:\n" + previous + "\n\n" + feedback
            if config.get("prompt_profile"):
                from prompt_profile import render

                indices = history_indices(config, records)
                prompt = render(config, task, round_index + 1, [history[i] for i in indices])
            prompt += (
                "\nLeave the complete candidate in main.py. "
                "Use the supplied skills and NCU tools when useful."
            )
            task.metadata["flashinfer"]["prompt_sha256"] = hashlib.sha256(
                prompt.encode()
            ).hexdigest()
            request = AgentTask(
                task_id=f"{config['run_id']}/{round_index}",
                system=config["system"],
                prompt=prompt,
                metadata={
                    "workflow_name": config["run_id"],
                    "workflow_input_id": task.task_id,
                    "branch_index": 0,
                    "history_rounds": [i + 1 for i in indices],
                },
                round_index=round_index,
            )
            (folder / "input.json").write_text(json.dumps(plain(request), indent=2))
            started = time.monotonic()
            result = runtime.run_batch([request])[0]
            (folder / "trajectory.json").write_text(json.dumps(plain(result), indent=2))
            if result.termination_reason not in {"final", "truncated", "max_turns"}:
                raise RuntimeError(f"Agent failed: {result.termination_reason}")
            (folder / "candidate.py").write_text(result.final_text)
            score = evaluate(
                config, task, result.final_text, folder, {"seconds": time.monotonic() - started}
            )
            record = {
                "round": round_index + 1,
                "source_sha256": hashlib.sha256(result.final_text.encode()).hexdigest(),
                **summarize(score, folder),
            }
            (folder / "result.json").write_text(json.dumps(record, indent=2))
            records.append(record)
            feedback = "Official feedback from the previous candidate:\n" + json.dumps(
                record["feedback"], ensure_ascii=False
            )
            history.append(
                f"### {round_index + 1}-th attempt:\n```python\n{result.final_text}\n```\n"
                f"### Runtime Metrics:\n{json.dumps(record['feedback'])}"
            )
            previous = result.final_text
            feedback += "\nImprove the existing main.py, retaining correctness."
        (root / "status.json").write_text(
            json.dumps({"status": "complete", "rounds": config["rounds"]})
        )
    except Exception as exc:
        (root / "status.json").write_text(json.dumps({"status": "failed", "error": str(exc)}))
        raise
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
