"""One independent FlashInfer chain through Apollo Pi and the existing Diana queue."""

import argparse
import dataclasses
import hashlib
import json
import time
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

from flashinfer_bench.pipeline import AgentAdapter, immutable, run_chain
from flashinfer_bench.pipeline.apollo_session import make_runtime
from flashinfer_bench.pipeline.pi import evaluate, summarize  # noqa: E402
from flashinfer_bench.pipeline.prompts.profile import (
    history_indices,
    render,
    validate_history_window,
)
from flashinfer_bench.tools.evaluation.queue_state import atomic


def plain(value):
    if dataclasses.is_dataclass(value):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    return value


class ApolloAdapter(AgentAdapter):
    def __init__(self, config, task, runtime_factory=make_runtime, evaluate_fn=evaluate):
        validate_history_window(config, fresh_sessions=not config.get("reuse_session", True))
        self.config, self.task = config, task
        self.runtime_factory, self.evaluate_fn = runtime_factory, evaluate_fn
        self.runtime, self.feedback, self.history = None, "", []
        self.previous = ""
        self.records = []

    def start(self, root):
        self.runtime = self.runtime_factory(self.config)

    def prepare(self, number, folder):
        from alphaapollo.reasoning.agents.agent_runtime import AgentTask

        indices = []
        prompt = self.task.problem if number == 1 else self.feedback
        if number > 1 and not self.config.get("reuse_session", True):
            prompt = (
                self.task.problem
                + "\n\nPrevious candidate:\n"
                + self.previous
                + "\n\n"
                + self.feedback
            )
        if self.config.get("prompt_profile"):
            indices = history_indices(self.config, self.records)
            prompt = render(self.config, self.task, number, [self.history[i] for i in indices])
        prompt += "\n" + self.config.get(
            "submission_instruction",
            "Leave the complete candidate in main.py. "
            "Use the supplied skills and NCU tools when useful.",
        )
        self.task.metadata["flashinfer"]["prompt_sha256"] = hashlib.sha256(
            prompt.encode()
        ).hexdigest()
        request = AgentTask(
            task_id=f"{self.config['run_id']}/{number - 1}",
            system=self.config["system"],
            prompt=prompt,
            metadata={
                "workflow_name": self.config["run_id"],
                "workflow_input_id": self.task.task_id,
                "branch_index": 0,
                "history_rounds": [i + 1 for i in indices],
            },
            round_index=number - 1,
        )
        immutable(folder / "input.json", plain(request))
        return request

    def generate(self, request, folder):
        self.started = time.monotonic()
        result = self.runtime.run_batch([request])[0]
        atomic(folder / "trajectory.json", plain(result))
        if result.termination_reason not in {"final", "truncated", "max_turns"}:
            raise RuntimeError(f"Agent failed: {result.termination_reason}")
        if (
            result.termination_reason == "truncated"
            and result.metadata.get("external", {}).get("empty_response") is True
        ):
            # A retained workspace still holds its restored parent. Reasoning-only
            # token exhaustion is not a new submission of that inherited file.
            raise RuntimeError("Agent output budget exhausted without a candidate submission")
        return result.final_text, {}

    def evaluate(self, source, folder, generation):
        return self.evaluate_fn(
            self.config, self.task, source, folder, {"seconds": time.monotonic() - self.started}
        )

    def record(self, source, generation, result, folder):
        return summarize(result, folder)

    def feedback_text(self, record):
        return json.dumps(record["feedback"], ensure_ascii=False)

    def accept(self, number, source, record):
        self.previous = source
        self.records.append(record)
        text = self.feedback_text(record)
        self.feedback = "Official feedback from the previous candidate:\n" + text
        self.history.append(
            f"### {number}-th attempt:\n```python\n{source}\n```\n### Runtime Metrics:\n{text}"
        )
        self.feedback += "\nImprove the existing main.py, retaining correctness."

    def finish(self, root, records):
        atomic(root / "status.json", {"status": "complete", "rounds": self.config["rounds"]})

    def failed(self, root, records, error):
        atomic(root / "status.json", {"status": "failed", "error": str(error)})

    def close(self):
        if self.runtime:
            self.runtime.close()


def run(config):
    """Run the operator configuration, including callers selecting it through Jev."""
    task = SimpleNamespace(**json.loads(Path(config["task_file"]).read_text()))
    return run_chain(
        ApolloAdapter(config, task, runtime_factory=make_runtime, evaluate_fn=evaluate),
        config["output_directory"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()))
