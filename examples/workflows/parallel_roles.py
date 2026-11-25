"""CPU-only demonstration of independent roles followed by one named join.

Run on a development server with a new output directory. Fake model responses
demonstrate orchestration only; substitute a qualified managed backend for real
research/coding tasks. This example does not measure model effectiveness.
"""

from pathlib import Path

from alphacore.execution.concurrency import ResourceLimits, ResourceOwner

from alphaapollo.native_runtime import NativeSchedulingOptions
from alphaapollo.records.workflow import WorkflowInput
from alphaapollo.workflows.config import parse_run_config
from alphaapollo.workflows.generation_binding import WorkflowGenerationBinding
from alphaapollo.workflows.run import run_workflow


def run_example(output_directory: Path):
    names = ("research", "code", "analysis", "synthesis")
    config = parse_run_config(
        {
            "version": 1,
            "workflow": {
                "version": 1,
                "name": "parallel_roles",
                "roles": [{"id": name, "target": name, "system_prompt": name} for name in names],
                "steps": [
                    {"id": name, "kind": "agent", "role": name, "output": name == "synthesis"}
                    for name in names
                ],
                "parallel": {
                    "max_parallel_roles": 3,
                    "inputs": {
                        "research": {},
                        "code": {},
                        "analysis": {},
                        "synthesis": {name: name for name in names[:-1]},
                    },
                },
            },
            # Explicit inputs below bypass dataset loading.
            "dataset": {"path": "unused.jsonl", "format": "jsonl", "input_key": "problem"},
            "runtimes": {
                name: {
                    "type": "alphaapollo",
                    "options": {
                        "backend": {"type": "fake", "options": {"text": name + " result"}},
                        "model": "demo",
                        "max_turns": 1,
                    },
                }
                for name in names
            },
            "verifiers": {},
            "environment": {"type": "text_only", "options": {}},
            "output": {"directory": str(output_directory), "format": "jsonl"},
        }
    )
    owner = ResourceOwner({"roles": ResourceLimits(3, 8), "model": ResourceLimits(2, 16)})
    binding = WorkflowGenerationBinding(
        owner,
        {name: "model" for name in names},
        {name: NativeSchedulingOptions("independent", 1) for name in names},
        role_resource="roles",
    )
    try:
        return run_workflow(
            config,
            inputs=[WorkflowInput("example", "Prepare a solution together.")],
            generation_binding=binding,
        )
    finally:
        report = owner.close(5)
        if not report.closed:
            raise RuntimeError("example work has not settled; retain the owner for diagnosis")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new server-side output directory")
    arguments = parser.parse_args()
    result = run_example(arguments.output)[0]
    print({"status": result.status, "steps": len(result.steps)})
