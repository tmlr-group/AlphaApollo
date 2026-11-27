"""Reuse official Pi prompt templates, changing only the source delivery contract."""

import hashlib
import json

from alphaapollo.prompts import prompt_resource


def history_entry(number, source, record):
    if (
        record["round"] != number
        or record["source_sha256"] != hashlib.sha256(source.encode()).hexdigest()
    ):
        raise ValueError("History source/round differs from recorded candidate")
    return (
        f"### {number}-th attempt:\n```python\n{source}\n```"
        f"\n### Runtime Metrics:\n{json.dumps(record['feedback'])}"
    )


def render(task, history):
    definition = task["metadata"]["flashinfer"]["definition"]
    name = "tuner" if history else "proposer"
    resource = prompt_resource(f"domains.software.flashinfer_bench.official.{name}", suffix=".txt")
    template = resource.read_text(encoding="utf-8")
    template = template.replace(
        "Write the complete implementation to main.py using the available file-editing tools. "
        "The evaluator reads main.py, not your final response.",
        "Return the complete implementation as Python source code only, "
        "without markdown formatting.",
    )
    template = template.replace(
        "Generate the implementation in main.py:", "Generate the complete implementation:"
    )
    template = template.replace("using the available file-editing tools ", "")
    template = template.replace(
        "Apply your edits directly to main.py using the available file-editing tools.\n"
        "Leave the complete updated implementation in that file. "
        "The evaluator reads main.py, not your final response.\n"
        "Reply only with a brief status after editing.",
        "Return the complete updated implementation as Python source code only, "
        "without markdown formatting. The evaluator uses your response as the candidate.",
    )
    if "file-editing tools" in template or "Reply only with a brief status" in template:
        raise ValueError("Direct template still requests unavailable editing tools")
    return template.format(
        definition=json.dumps(definition, indent=2),
        target_gpu="NVIDIA A100 PCIe 40GB (SM80)",
        gpu_name="A100 PCIe 40GB",
        gpu_architecture="Ampere SM80",
        dtype_str=", ".join(sorted({v["dtype"] for v in definition["inputs"].values()})),
        previous_kernels_and_metrics="\n".join(history),
    )
