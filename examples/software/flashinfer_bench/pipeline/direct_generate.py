"""One native Diana call. Run inside an operator-provided generation sandbox."""

import dataclasses
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from flashinfer_bench.pipeline.direct_config import SYSTEM, native_config


def extract_code(text):
    text = text.strip()
    lines = text.splitlines()
    if len(lines) >= 2 and lines[0] in ("```", "```python", "```py") and lines[-1] == "```":
        text = "\n".join(lines[1:-1])
    return text + "\n" if text else ""


def count_tokens(config, prompt):
    body = {
        "model": config["model"],
        "messages": [
            {"role": "system", "content": config.get("system", SYSTEM)},
            {"role": "user", "content": prompt},
        ],
        "add_generation_prompt": True,
    }
    url = config["api_base"].removesuffix("/v1").rstrip("/") + "/tokenize"
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        result = json.load(response)
    return result.get("count", len(result.get("tokens", [])))


def generate(
    config, request, folder, *, agent_factory=None, task_factory=None, tokenizer=count_tokens
):
    if agent_factory is None:
        from alphadiana.benchmarks.base import BenchmarkTask
        from alphadiana.harness.direct_llm.agent import DirectLLMAgent

        agent_factory, task_factory = DirectLLMAgent, BenchmarkTask
    folder = Path(folder)
    effective = native_config(config, tokenizer(config, request["prompt"]))
    (folder / "effective-config.json").write_text(json.dumps(effective, indent=2))
    agent = agent_factory()
    agent.setup(effective)
    result = agent.solve(
        task_factory(task_id=request["task_id"], problem=request["prompt"], ground_truth=None)
    )
    response = dataclasses.asdict(result)
    with (folder / "response.json").open("x") as f:
        json.dump(response, f, default=str, indent=2)
    if response.get("finish_reason") not in ("stop", "length"):
        raise RuntimeError("Incomplete model transport; preserve this attempt for diagnosis")
    code = extract_code(response.get("raw_output") or "")
    with (folder / "candidate.py").open("x") as f:
        f.write(code)
    (folder / "candidate-identity.json").write_text(
        json.dumps({"sha256": hashlib.sha256(code.encode()).hexdigest()})
    )
    return response


def main():
    folder = Path(sys.argv[1])
    generate(
        json.loads((folder / "config.json").read_text()),
        json.loads((folder / "input.json").read_text()),
        folder,
    )


if __name__ == "__main__":
    main()
