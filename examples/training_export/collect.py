"""Two real Apollo calls on a supplied immutable tiny local HF checkpoint.

The fixed self-authored prompts/labels are engineering data, not a quality set.
No hub/model download or remote model endpoint is used.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.integrations.bindings.huggingface import load_checkpoint

from alphaapollo.execution import execute_problem
from alphaapollo.integrations.hebe.training_export import canonical, sha256
from alphaapollo.workflows.config import parse_run_config


def collect(checkpoint, output):
    import torch

    checkpoint.verify()
    model, tokenizer = load_checkpoint(checkpoint)
    if sum(p.numel() for p in model.parameters()) > 100_000:
        raise ValueError("qualification permits a tiny local model of at most 100,000 parameters")
    output.mkdir(mode=0o700, exist_ok=False)
    protocol = {
        "schema": "alphaapollo.sft-export-witness.v1",
        "checkpoint": asdict(checkpoint),
        "prompts": {"train-red": "choose color red", "train-blue": "choose color blue"},
        "labels": {"train-red": "red", "train-blue": "blue"},
        "max_model_calls": 2,
        "max_output_tokens_per_call": 1,
        "training_steps": 2,
        "seed": 23,
        "scope": "self-authored synthetic engineering witness; no quality inference",
    }
    (output / "protocol.json").write_bytes(canonical(protocol))
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            if self.path != "/v1/chat/completions" or len(calls) >= 2:
                self.send_error(400)
                return
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if request["model"] != checkpoint.policy.weights_digest or request["max_tokens"] != 1:
                self.send_error(400)
                return
            inputs = tokenizer.apply_chat_template(
                request["messages"], tokenize=True, add_generation_prompt=True
            )
            if hasattr(inputs, "keys"):
                inputs = inputs["input_ids"]
            torch.manual_seed(23)
            with torch.no_grad():
                generated = model.generate(
                    torch.tensor([inputs]), max_new_tokens=1, do_sample=True, temperature=1.0
                )
            tokens = generated[0, len(inputs) :].tolist()
            answer = tokenizer.decode(tokens, skip_special_tokens=True)
            calls.append(
                {"request": request, "prompt_ids": inputs, "response_ids": tokens, "answer": answer}
            )
            response = {
                "id": f"export-{len(calls)}",
                "object": "chat.completion",
                "created": 0,
                "model": request["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": answer},
                    }
                ],
                "usage": {
                    "prompt_tokens": len(inputs),
                    "completion_tokens": len(tokens),
                    "total_tokens": len(inputs) + len(tokens),
                },
            }
            content = canonical(response)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever)
    thread.start()
    records, labels = [], {}
    try:
        for task_id, prompt in protocol["prompts"].items():
            run = output / task_id
            config = parse_run_config(
                {
                    "version": 1,
                    "workflow": {
                        "version": 1,
                        "name": "export-witness",
                        "roles": [
                            {"id": "solver", "target": "solver", "system_prompt": "choose color"}
                        ],
                        "steps": [
                            {"id": "solve", "kind": "agent", "role": "solver", "output": True}
                        ],
                        "entry_step": "solve",
                        "transitions": [],
                    },
                    "dataset": {"path": "unused.jsonl", "format": "jsonl"},
                    "runtimes": {
                        "solver": {
                            "type": "alphaapollo",
                            "options": {
                                "backend": {
                                    "type": "openai_compatible",
                                    "options": {
                                        "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                                        "api_key": "local",
                                        "max_retries": 0,
                                        "timeout": 10,
                                    },
                                },
                                "model": checkpoint.policy.weights_digest,
                                "sampling": {"temperature": 1.0, "max_tokens": 1},
                                "max_turns": 1,
                            },
                        }
                    },
                    "verifiers": {},
                    "environment": {"type": "text_only", "options": {}},
                    "output": {"directory": str(run), "format": "jsonl"},
                },
                base_dir=output,
            )
            result = execute_problem(config, task_id=task_id, problem=prompt, output_dir=run)
            if result.status != "completed":
                raise RuntimeError("Apollo collection did not complete")
            rows = [json.loads(line) for line in result.trajectory_path.read_text().splitlines()]
            if len(rows) != 1:
                raise ValueError("expected one complete Apollo trajectory per call")
            records.append(rows[0])
            labels[rows[0]["task_id"]] = protocol["labels"][task_id]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        (output / "model-calls.json").write_bytes(
            canonical(
                {
                    "policy": asdict(checkpoint.policy),
                    "seed": 23,
                    "temperature": 1.0,
                    "calls": calls,
                }
            )
        )
    source = b"".join(canonical(row) + b"\n" for row in records)
    (output / "trajectories.jsonl").write_bytes(source)
    permit = {
        "schema": "alphaapollo.sft-export-authorization.v1",
        "authority": "repository owner authorized local self-authored synthetic qualification",
        "source_sha256": sha256(source),
        "capture_sha256": sha256((output / "model-calls.json").read_bytes()),
        "permitted_use": ["offline-sft"],
        "task_ids": list(labels),
        "policy": asdict(checkpoint.policy),
        "labels": labels,
        "label_provenance": "self-authored labels frozen before calls in protocol.json",
        "purpose": "two-update local MPS qualification; no redistribution or benchmark claim",
    }
    (output / "authorization.json").write_bytes(canonical(permit))
    return {
        "calls": len(calls),
        "source_sha256": sha256(source),
        "protocol_sha256": sha256((output / "protocol.json").read_bytes()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            collect(
                ModelCheckpoint.from_dict(json.loads(args.checkpoint.read_text())),
                args.output.resolve(),
            )
        )
    )
