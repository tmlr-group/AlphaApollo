"""Constructed process peers for scheduler integration, never native/GPU evidence."""

import argparse
import json
import os
import socket
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from alphadiana.data_preprocess.robotics.protocols import robodojo_memory as memory_panel
from alphadiana.data_preprocess.robotics.protocols.robodojo_contracts import TASK_HORIZONS

from alphaapollo.domains.robotics.runtime.backends.harness import REVISION
from alphaapollo.domains.robotics.runtime.backends.robodojo import protocol
from tests.unit.common.execution.robotics.test_robodojo_backend import NativeRPC, Policy

HORIZONS = TASK_HORIZONS | memory_panel.TASK_HORIZONS


class Worker(NativeRPC):
    def prepare(self, case_file, output):
        self.case = json.loads(Path(case_file).read_text())
        self.output = Path(output)
        self.output.mkdir()
        (self.output / "pid").write_text(str(os.getpid()))
        (self.output / "process_group").write_text(str(os.getpgrp()))
        self.tick = 0

    def request(self, op, **args):
        if op == "chunk_step" and os.environ.get("ROBODOJO_TEST_FAILURE") == "worker":
            print("Constructed worker failure", file=sys.stderr, flush=True)
            raise RuntimeError("Constructed worker failure")
        if op == "next_episode":
            self.prepare(args["case_file"], args["output"])
            return {"ready": True}
        if op == "metadata":
            return {
                **super().request(op, **args),
                "task": self.case["case"]["runtime_task"],
                "max_episode_steps": HORIZONS[self.case["case"]["task"]],
                "harness_revision": REVISION,
                "episode_lifecycle": "task",
                "capture_lifecycle": "soft_reset_reuse_v1",
            }
        if op == "reset":
            assert args["seed"] == self.case["case"]["layout_id"]
            return {
                "episode_id": "native",
                "step_id": 0,
                "instruction": "build the tower",
                "metadata": {
                    "eval_seed": 0,
                    "layout_id": args["seed"],
                    "evaluation_case": self.case["identity"],
                    "layout_selection": "native_harness",
                    "rollout_index": self.case["case"]["rollout_index"],
                },
            }
        if op == "finish_pilot":
            (self.output / "evaluation_outcome.json").write_text(
                json.dumps(
                    {
                        "status": "native_completed",
                        "complete": self.tick == 3,
                        "valid_for_success_rate": self.tick == 3,
                        "native_success": True,
                        "native_control_steps": self.tick,
                        "native_step_limit": HORIZONS[self.case["case"]["task"]],
                    }
                )
            )
            return {}
        return super().request(op, **args)


def main():
    role = sys.argv.pop(1)
    if role == "task":
        from unittest.mock import patch

        from alphaapollo.domains.robotics.runtime.backends.robodojo import session
        from alphaapollo.workflows.setup.robotics import jobs
        from alphaapollo.workflows.setup.robotics.parallel import _run_job

        session.native_panel = lambda **kwargs: kwargs["panel"]
        with patch.object(
            jobs, "read_robotics_episode_plan", wraps=jobs.read_robotics_episode_plan
        ) as read_plan:
            _run_job(Path(sys.argv[1]))
            read_plan.assert_called_once()
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    if role == "worker":
        for name in (
            "task",
            "native-checkout",
            "eval-seed",
            "output",
            "eval-manifest",
            "case-file",
        ):
            parser.add_argument("--" + name, required=True)
        args = parser.parse_args()
        worker = Worker()
        worker.prepare(args.case_file, args.output)
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", args.port))
            listener.listen(1)
            connection, _ = listener.accept()
            with connection:
                while True:
                    try:
                        request = protocol.receive(connection)
                    except EOFError:
                        break
                    protocol.send(
                        connection,
                        {
                            "version": protocol.VERSION,
                            "id": request["id"],
                            "ok": True,
                            "result": worker.request(request["op"], **request["args"]),
                        },
                    )
        return
    from alphaapollo.domains.robotics.policy.serving.batch_server import BatchPolicyServer

    for name in ("checkpoint", "host", "identity-output", "server-id", "stats-output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--max-batch", type=int, required=True)
    parser.add_argument("--window-ms", type=float, required=True)
    parser.add_argument("--max-pending", type=int, required=True)
    parser.add_argument("--request-timeout-s", type=float, required=True)
    parser.add_argument("--harness-port", type=int)
    args = parser.parse_args()
    metadata = {
        **Policy().get_server_metadata(),
        "implementation": "native_harness_batched_v1",
        "server_id": args.server_id,
        "session_rng": "post_native_warmup",
        "policy_rng_seed": 0,
        "max_batch": args.max_batch,
        "window_ms": args.window_ms,
        "max_pending": args.max_pending,
        "request_timeout_s": args.request_timeout_s,
    }

    class Model:
        def new_session(self):
            return SimpleNamespace(id=uuid.uuid4().hex, index=0)

        def predict_batch(self, requests):
            if os.environ.get("ROBODOJO_TEST_FAILURE") == "model":
                raise RuntimeError("Constructed model failure")
            results = []
            for session, _ in requests:
                with Path(args.stats_output).with_name("producing-sessions.jsonl").open("a") as log:
                    log.write(json.dumps([session.id, session.index]) + "\n")
                results.append(
                    {
                        "actions": np.zeros((50, 14), np.float32),
                        "policy_identity": {
                            "checkpoint_sha256": "a" * 64,
                            "inference_index": session.index,
                            "session_id": session.id,
                        },
                    }
                )
                session.index += 1
            return results

    Path(args.identity_output).write_text(json.dumps(metadata))
    BatchPolicyServer(
        Model(),
        metadata=metadata,
        host=args.host,
        port=args.port,
        max_batch=args.max_batch,
        window_ms=args.window_ms,
        max_pending=args.max_pending,
        request_timeout_s=args.request_timeout_s,
        stats_output=args.stats_output,
        **({"harness_port": args.harness_port} if args.harness_port is not None else {}),
    ).serve_forever()


if __name__ == "__main__":
    main()
