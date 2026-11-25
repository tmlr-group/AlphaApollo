"""Apply admitted Jev revision choices through Apollo's existing Pi adapter."""

import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from flashinfer_bench.pipeline import immutable, run_chain
from flashinfer_bench.pipeline.apollo import ApolloAdapter, plain
from flashinfer_bench.pipeline.apollo_session import make_runtime
from flashinfer_bench.pipeline.pi import evaluate
from flashinfer_bench.pipeline.prompts.profile import render
from flashinfer_bench.tools.evaluation.queue_state import atomic
from flashinfer_bench.workflow.round_decisions import FOCUS, best_index, choose, round_manifest

from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.external_agent_runtime import workflow_workspace_path


class JevAdapter(ApolloAdapter):
    def __init__(
        self,
        config,
        task,
        *,
        decision_directory,
        decision_options,
        runtime_factory=make_runtime,
        evaluate_fn=evaluate,
        chooser=choose,
    ):
        super().__init__(config, task, runtime_factory, evaluate_fn)
        if config.get("prompt_profile"):
            render(config, task, 1, [])
        self.decision_directory = Path(decision_directory)
        self.decision_options = decision_options
        self.chooser = chooser
        self.sources = []
        self.first_decision = None
        self.stopped = False
        self.workspace = workflow_workspace_path(
            config["workspace_root"],
            workflow_name=config["run_id"],
            input_id=task.task_id,
            branch_index=0,
        )

    def start(self, root):
        # A new controller must not inherit somebody else's workspace/session.
        if self.workspace.exists() or self.workspace.is_symlink():
            raise FileExistsError(self.workspace)
        self.workspace.mkdir(parents=True)

    def decision(self, number):
        return self.chooser(
            self.config,
            self.task,
            self.records,
            self.decision_directory / f"round-{number:02d}",
            **self.decision_options,
        )

    def continue_round(self, number, folder):
        self.current = (
            self.first_decision if number == 1 and self.first_decision else self.decision(number)
        )
        immutable(folder / "decision.json", self.current)
        self.stopped = self.current["choices"]["action"] == "stop"
        if self.stopped and best_index(self.records) is None:
            raise ValueError("Cannot stop without an officially correct candidate")
        return not self.stopped

    def prepare(self, number, folder):
        choice = self.current["choices"]
        fresh = choice["session"] == "fresh"
        parent = self.current["parent_round"]
        if not fresh and (parent != number - 1 or choice["context"] != "full"):
            raise ValueError("Older parent or reduced context requires a fresh conversation")
        if fresh and self.runtime is not None:
            self.runtime.close()
            self.runtime = None
        if self.runtime is None:
            # Even a fresh conversation is retained until the next decision. A reset
            # closes that runtime; retained rounds keep the identical session object.
            self.runtime = self.runtime_factory({**self.config, "reuse_session": True})
        if parent is not None:
            source = self.sources[parent - 1]
            if hashlib.sha256(source.encode()).hexdigest() != self.current["parent_source_sha256"]:
                raise ValueError("Selected parent differs from frozen source")
            descriptor = os.open(
                self.workspace / "main.py",
                os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW,
                0o600,
            )
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(source)
        indices = [i - 1 for i in self.current["history_rounds"]]
        history = [self.history[i] for i in indices]
        if self.config.get("prompt_profile"):
            # Explicit profiles retain their complete rendering contract.
            prompt = render(self.config, self.task, number, history)
        elif fresh:
            prompt = self.task.problem + "\n\n" + "\n".join(history)
        else:
            # The retained conversation already contains the task and previous
            # attempts. Only the newest official feedback is new information.
            prompt = self.feedback
        prompt += "\n\nRevision objective: " + FOCUS[choice["focus"]]
        if parent is not None:
            prompt += f"\nmain.py was restored exactly from round {parent}; revise that candidate."
        prompt += "\nWrite the complete main.py. Use supplied skills."
        if self.config.get("ncu_config", True) is None:
            prompt += (
                "\nNCU profiling is unavailable and its tools are disabled for this run. "
                "Use the existing correctness and timing feedback to revise the kernel; "
                "do not attempt to enable counters or collect a profile."
            )
        else:
            prompt += " Use NCU tools when useful."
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
                "history_rounds": self.current["history_rounds"],
                "parent_round": parent,
                "jev_choices": choice,
            },
            round_index=number - 1,
        )
        immutable(folder / "input.json", plain(request))
        return request

    def feedback_text(self, record):
        if self.config.get("prompt_profile"):
            return super().feedback_text(record)
        # Counts and aggregate error/timing evidence suffice for revision. Keep
        # the per-workload UUIDs and successful timing rows in the raw record.
        feedback = {
            key: value
            for key, value in record["feedback"].items()
            if key not in {"statuses", "workload_metrics"}
        }
        return json.dumps(feedback, ensure_ascii=False)

    def accept(self, number, source, record):
        super().accept(number, source, record)
        self.sources.append(source)

    def finish(self, root, records):
        best = best_index(records)
        atomic(
            root / "status.json",
            {
                "status": "complete",
                "rounds": len(records),
                "round_limit": self.config["rounds"],
                "stopped_by_jev": self.stopped,
                "outcome": "correct_candidate" if best is not None else "no_correct_candidate",
                "best_round": None if best is None else records[best]["round"],
                "best_source_sha256": None if best is None else records[best]["source_sha256"],
            },
        )


def run_adaptive(
    config,
    task,
    directory,
    *,
    model,
    endpoint,
    api_key=None,
    timeout=120,
    execute=False,
    protocol="systemone",
):
    config, task = copy.deepcopy(config), copy.deepcopy(task)
    # Validate before creating evidence or sending any model request.
    round_manifest(config, model, directory / "public-task.jsonl", directory / "policy", [])
    if config.get("prompt_profile"):
        render(config, SimpleNamespace(**task), 1, [])
    directory.mkdir(parents=True, exist_ok=False, mode=0o700)
    immutable(directory / "task.json", task)
    config.update(
        task_file=str(directory / "task.json"), output_directory=str(directory / "policy")
    )
    immutable(directory / "source-config.json", config)
    immutable(
        directory / "controller-config.json",
        {
            "mode": "adaptive",
            "model": model,
            "endpoint": endpoint,
            "protocol": protocol,
            "timeout": timeout,
            "maximum_decision_calls_per_round": 5,
            "openai_decision_settings": (
                {"temperature": 0, "max_tokens": 1024, "enable_thinking": False}
                if protocol == "openai"
                else None
            ),
        },
    )
    adapter = JevAdapter(
        config,
        SimpleNamespace(**task),
        decision_directory=directory / "decisions",
        decision_options=dict(
            model=model, endpoint=endpoint, api_key=api_key, timeout=timeout, protocol=protocol
        ),
    )
    stage = "selection"
    try:
        if adapter.workspace.exists() or adapter.workspace.is_symlink():
            raise FileExistsError(adapter.workspace)
        adapter.first_decision = adapter.decision(1)
        atomic(directory / "status.json", {"stage": stage, "state": "prepared"})
        if execute:
            stage = "policy"
            atomic(directory / "status.json", {"stage": stage, "state": "running"})
            run_chain(adapter, directory / "policy")
            atomic(
                directory / "status.json",
                {"stage": stage, "state": "completed", "completed_rounds": len(adapter.records)},
            )
        return config
    except Exception as exc:
        atomic(
            directory / "status.json",
            {"stage": stage, "state": "failed", "error": type(exc).__name__},
        )
        raise
