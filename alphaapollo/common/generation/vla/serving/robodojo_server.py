"""Expose the pinned harness RoboDojo model over Apollo's OpenPI transport.

Model loading, normalization, image conversion and the single warmup belong to
RoboDojoPi05ModelServer. This wrapper adds checkpoint evidence and request IDs.
"""

import argparse
import hashlib
import json
from pathlib import Path

from alphaapollo.common.execution.robotics.backends import harness
from alphaapollo.common.execution.robotics.backends.robodojo.runtime import file_record
from alphaapollo.common.generation.vla.adapters.robodojo_openpi import ROBODOJO_POLICY_CONFIG


def checkpoint_identity(path):
    path = Path(path).resolve()
    files = {
        p.relative_to(path).as_posix(): file_record(path, p)["sha256"]
        for name in ("params", "assets")
        for p in sorted((path / name).rglob("*"))
        if p.is_file()
    }
    if (
        not any(k.startswith("params/") for k in files)
        or "assets/arx_x5_sim/norm_stats.json" not in files
    ):
        raise ValueError("RoboDojo checkpoint needs params and arx_x5_sim norm_stats")
    return dict(
        checkpoint=str(path),
        config=ROBODOJO_POLICY_CONFIG,
        backend="OpenPI/JAX",
        checkpoint_sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
        files_sha256=files,
        action_horizon=50,
        action_dim=14,
    )


class CountedPolicy:
    def __init__(self, model, metadata):
        self.model, self.metadata = model, metadata
        self.index = 0

    def infer(self, obs):
        result = self.model.predict(
            dict(images=obs["images"], state=obs["state"], task_description=obs["prompt"]), None
        )
        result["policy_identity"] = dict(
            checkpoint_sha256=self.metadata["checkpoint_sha256"], inference_index=self.index
        )
        self.index += 1
        return result


SERVING_API_VERSION = 1


def serve(
    *, checkpoint: str, identity_output: Path, host: str = "127.0.0.1", port: int = 18830
) -> None:
    """Serve one pinned policy with the original checkpoint and loopback restrictions."""
    if host != "127.0.0.1":
        raise ValueError("RoboDojo policy serving requires host 127.0.0.1")
    identity_output = Path(identity_output)
    if identity_output.exists():
        raise ValueError("Policy identity output already exists")
    identity = checkpoint_identity(checkpoint)
    model_type = harness.resolve("vla_eval.model_servers.robodojo_pi05", "RoboDojoPi05ModelServer")
    model = model_type(checkpoint=checkpoint)
    if identity != checkpoint_identity(checkpoint):
        raise ValueError("Checkpoint changed during model loading")
    metadata = dict(
        identity,
        inferences=0,
        policy_rng_seed=0,
        warmup_inferences=1,
        harness_revision=harness.REVISION,
        implementation="native_harness",
    )
    identity_output.write_text(json.dumps(metadata, indent=2) + "\n")
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    WebsocketPolicyServer(
        CountedPolicy(model, metadata), host=host, port=port, metadata=metadata
    ).serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--identity-output", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1"])
    parser.add_argument("--port", type=int, default=18830)
    args = parser.parse_args()
    serve(
        checkpoint=args.checkpoint,
        identity_output=args.identity_output,
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
