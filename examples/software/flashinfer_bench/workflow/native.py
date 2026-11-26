"""Run the existing FlashInfer protocol on Apollo's declarative Workflow engine.

The domain adapter owns prompt construction, native Pi calls and queue evidence.
Only WorkflowExecutor owns the transitions and revision budget. One invocation
is one task/seed chain; the existing launcher can run independent chains together.
"""

import dataclasses
import fcntl
import hashlib
import json
from pathlib import Path

from flashinfer_bench.pipeline.apollo import plain
from flashinfer_bench.pipeline.loop import immutable
from flashinfer_bench.tools.evaluation.queue_state import atomic

from alphaapollo.reasoning.agents import AgentResult, AgentRuntime
from alphaapollo.reasoning.verification import VerificationResult, Verifier
from alphaapollo.records.workflow import WorkflowInput
from alphaapollo.workflows.config import parse_workflow_config
from alphaapollo.workflows.executor import WorkflowExecutor
from alphaapollo.workflows.plans import WorkflowPlan


class _CaptureRuntime:
    """Keep the native trajectory while the existing adapter checks termination."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.last = None

    def run_batch(self, tasks):
        results = self.runtime.run_batch(tasks)
        if len(results) != 1:
            raise RuntimeError("Expected one native result per chain")
        self.last = results[0]
        return results

    def close(self):
        self.runtime.close()


class ChainResources(AgentRuntime, Verifier):
    """Translate Workflow nodes to the unchanged domain operations, without a loop."""

    def __init__(self, adapter, root):
        self.adapter, self.root = adapter, root
        self.records = []
        self.pending = None
        self.latest = None

    def run_batch(self, tasks):
        if len(tasks) != 1 or self.pending is not None:
            raise RuntimeError("A chain must score its candidate before generating again")
        task = tasks[0]
        number = len(self.records) + 1
        if number > self.adapter.config["rounds"]:
            raise RuntimeError("Workflow exceeded the configured round budget")
        expected = "propose" if number == 1 else "revise"
        if task.metadata.get("workflow_step_id") != expected:
            raise RuntimeError("Unexpected generation step")
        self.adapter.check_stop(self.root)
        folder = self.adapter.folder(self.root, number)
        folder.mkdir(parents=True, exist_ok=self.adapter.resume)
        request = self.adapter.prepare(number, folder)
        saved = folder / "result.json"
        if saved.exists():
            source = (folder / "candidate.py").read_text()
            generation = {}
        else:
            source, generation = self.adapter.generate(request, folder)
            candidate = folder / "candidate.py"
            if candidate.exists() and candidate.read_text() != source:
                raise ValueError("Candidate changed")
            candidate.write_text(source)
        self.pending = (number, folder, source, generation, task.task_id)
        runtime = getattr(self.adapter, "runtime", None)
        if isinstance(runtime, _CaptureRuntime):
            if runtime.last.final_text != source:
                raise RuntimeError("Native result differs from the frozen candidate")
            return [dataclasses.replace(runtime.last, task_id=task.task_id)]
        return [
            AgentResult(
                task_id=task.task_id,
                final_text=source,
                termination_reason="final",
                metadata={"domain_evidence_directory": str(folder)},
            )
        ]

    def verify_batch(self, requests):
        if len(requests) != 1:
            raise RuntimeError("Expected one verification request per chain")
        request = requests[0]
        step = request.metadata.get("workflow_step_id")
        if step == "finish":
            if self.pending is not None or len(self.records) != self.adapter.config["rounds"]:
                raise RuntimeError("Workflow finished before all rounds were scored")
            if self.latest is None or (request.candidate, request.candidate_ref) != (
                self.latest.candidate,
                self.latest.candidate_ref,
            ):
                raise RuntimeError("Final result does not match the last scored candidate")
            return [dataclasses.replace(self.latest, request_id=request.request_id)]
        if step != "evaluate" or self.pending is None:
            raise RuntimeError("Evaluation requires a generated candidate")
        number, folder, source, generation, reference = self.pending
        if (request.candidate, request.candidate_ref) != (source, reference):
            raise RuntimeError("Workflow candidate differs from the frozen submission")
        result_path = folder / "result.json"
        if not result_path.exists():
            result = self.adapter.evaluate(source, folder, generation)
            record = {
                "round": number,
                "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                **self.adapter.record(source, generation, result, folder),
            }
            immutable(result_path, record)
        record = json.loads(result_path.read_text())
        if (
            record["round"] != number
            or record["source_sha256"] != hashlib.sha256(source.encode()).hexdigest()
        ):
            raise ValueError("History source/round differs from recorded candidate")
        self.adapter.accept(number, source, record)
        self.records.append(record)
        self.pending = None
        atomic(self.root / "status.json", {"stage": "round_completed", "completed": number})
        valid = record["official_valid"]
        correct = record["feedback"]["all_workloads_correct"] is True
        self.latest = VerificationResult(
            request_id=request.request_id,
            candidate=source,
            candidate_ref=reference,
            verdict="pass" if correct else ("fail" if valid else "inconclusive"),
            feedback=json.dumps(record["feedback"], ensure_ascii=False),
            details=record,
        )
        return [self.latest]


def run(adapter, root, workflow):
    """Execute a YAML graph without changing the adapter's experiment protocol."""
    plan = WorkflowPlan.from_config(parse_workflow_config(workflow))
    rounds = adapter.config["rounds"]
    edges = workflow["transitions"]
    expected_edges = [
        {"source": "propose", "target": "evaluate"},
        {
            "source": "evaluate",
            "target": "revise",
            "condition": "always",
            "max_iterations": rounds - 1,
        },
        {"source": "evaluate", "target": "finish", "condition": "always"},
        {"source": "revise", "target": "evaluate"},
    ]
    if rounds == 1:
        expected_edges = [expected_edges[0], expected_edges[2]]
    if edges != expected_edges:
        raise ValueError("Workflow must evaluate every round and use rounds - 1 revisions")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=adapter.resume)
    resources = ChainResources(adapter, root)
    with (root / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        immutable(root / "manifest.json", adapter.manifest())
        immutable(root / "workflow.json", workflow)
        try:
            adapter.start(root)
            if getattr(adapter, "runtime", None) is not None:
                adapter.runtime = _CaptureRuntime(adapter.runtime)
            executor = WorkflowExecutor(
                plan,
                runtimes={"solver": resources},
                verifiers={"benchmark": resources},
                step_observer=lambda step: immutable(
                    root / f"workflow-step-{step.step_id}-{step.iteration}.json", plain(step)
                ),
            )
            task = adapter.task if isinstance(adapter.task, dict) else vars(adapter.task)
            result = executor.run(WorkflowInput(task["task_id"], task["problem"]))
            if len(resources.records) != rounds or resources.pending is not None:
                raise RuntimeError("Workflow did not finish all configured rounds")
            immutable(root / "workflow-result.json", plain(result))
            return adapter.finish(root, resources.records)
        except Exception as error:
            adapter.failed(root, resources.records, error)
            raise
        finally:
            adapter.close()
