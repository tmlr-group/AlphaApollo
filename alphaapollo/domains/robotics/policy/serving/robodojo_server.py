"""Expose the pinned harness RoboDojo model over Apollo's OpenPI transport.

Model loading, normalization, image conversion and the single warmup belong to
RoboDojoPi05ModelServer. This wrapper adds checkpoint evidence and request IDs,
and optionally shares the loaded model between concurrent episodes.
"""

import hashlib
import json
import time
from pathlib import Path

from alphadiana.data_preprocess.robotics.protocols.robodojo_panel import file_record

from alphaapollo.domains.robotics.policy.adapters.robodojo_openpi import (
    ROBODOJO_OWNED_IMPLEMENTATION,
    ROBODOJO_POLICY_CONFIG,
    ROBODOJO_SHARED_IMPLEMENTATION,
)
from alphaapollo.domains.robotics.runtime.backends import harness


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


_SHARED_DEFAULTS = {
    "max_batch": 1,
    "window_ms": 10.0,
    "max_pending": 128,
    "request_timeout_s": 300.0,
    "harness_port": None,
    "stats_output": None,
    "fixed_max_batch": False,
}


def _validate_serve_options(
    *,
    identity_output: Path,
    host: str,
    port: int,
    shared: bool,
    max_batch: int,
    window_ms: float,
    max_pending: int,
    request_timeout_s: float,
    harness_port: int | None,
    stats_output: Path | None,
    fixed_max_batch: bool,
    server_id,
    rng_mode: str,
    fixed_batch,
) -> tuple[bool, Path]:
    """Validate serving flags and output path before loading the checkpoint."""
    if host != "127.0.0.1":
        raise ValueError("RoboDojo policy serving requires host 127.0.0.1")
    if server_id is not None and shared:
        raise ValueError("server_id selects a run-owned Direct service; omit shared")
    if fixed_batch is not None:
        if type(fixed_batch) is not bool:
            raise ValueError("fixed_batch must be a boolean")
        if fixed_max_batch and not fixed_batch:
            raise ValueError("fixed_batch conflicts with fixed_max_batch")
        fixed_max_batch = fixed_batch
    if rng_mode not in {"connection", "episode"}:
        raise ValueError("rng_mode must be connection or episode")
    if rng_mode != "connection" and server_id is None:
        raise ValueError("Episode RNG diagnostics require --server-id")
    if type(fixed_max_batch) is not bool:
        raise ValueError("fixed_max_batch must be a boolean")
    options = dict(
        max_batch=max_batch,
        window_ms=window_ms,
        max_pending=max_pending,
        request_timeout_s=request_timeout_s,
        harness_port=harness_port,
        stats_output=stats_output,
        fixed_max_batch=fixed_max_batch,
    )
    if server_id is not None:
        from .predict import validate_batch_options

        validate_batch_options(max_batch, window_ms, max_pending, request_timeout_s)
    elif shared:
        from .predict import validate_service_options

        validate_service_options(
            max_batch=max_batch,
            window_ms=window_ms,
            max_pending=max_pending,
            request_timeout_s=request_timeout_s,
            port=port,
            harness_port=harness_port,
        )
        if max_batch < 2:
            raise ValueError("shared RoboDojo policy requires max_batch >= 2")
    elif options != _SHARED_DEFAULTS:
        raise ValueError("Batch, sampler, harness port and statistics options require shared=True")
    resolved_output = Path(identity_output)
    if resolved_output.exists():
        raise ValueError("Policy identity output already exists")
    return fixed_max_batch, resolved_output


def _load_verified_model(checkpoint: str):
    """Load the pinned RoboDojo policy server and verify checkpoint immutability."""
    started = time.monotonic()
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
        implementation=ROBODOJO_OWNED_IMPLEMENTATION,
    )
    return model, metadata, started


def _build_batched_service(
    model,
    metadata: dict,
    *,
    started: float,
    host: str,
    port: int,
    max_batch: int,
    window_ms: float,
    max_pending: int,
    request_timeout_s: float,
    harness_port: int | None,
    stats_output: Path | None,
    fixed_max_batch: bool,
    server_id,
    rng_mode: str,
):
    """Build the batched policy engine and shared/direct serving wrapper."""
    from .harness import SharedPolicyService
    from .openpi_batch import OpenPIBatchPolicy

    service_metadata = dict(metadata)
    if server_id is None:
        engine = OpenPIBatchPolicy(
            model._policy,
            max_batch=max_batch,
            checkpoint_sha256=metadata["checkpoint_sha256"],
            fixed_max_batch=fixed_max_batch,
        )
    else:
        from .direct_openpi import DirectOpenPIBatchPolicy

        engine = DirectOpenPIBatchPolicy(
            model._policy,
            max_batch=max_batch,
            rng_mode=rng_mode,
            checkpoint_sha256=metadata["checkpoint_sha256"],
            fixed_max_batch=fixed_max_batch,
        )
        service_metadata.update(
            implementation="native_harness_batched_v1",
            server_id=server_id,
            session_rng="episode_v1" if rng_mode == "episode" else "post_native_warmup",
            fixed_batch=fixed_max_batch,
            max_batch=max_batch,
            window_ms=window_ms,
            max_pending=max_pending,
            request_timeout_s=request_timeout_s,
            buckets=engine.buckets,
        )
        if rng_mode == "episode":
            service_metadata["alphaapollo"] = {"sampling": "episode_v1"}
    service_type = SharedPolicyService
    if harness_port is None and server_id is not None:
        from .batch_server import BatchPolicyServer

        service_type = BatchPolicyServer
    return service_type(
        engine,
        metadata=dict(
            service_metadata,
            implementation=ROBODOJO_SHARED_IMPLEMENTATION
            if server_id is None
            else "native_harness_batched_v1",
            load_seconds=time.monotonic() - started,
            sampler_bucket_policy=engine.sampler_bucket_policy,
            sampler_buckets=list(engine.buckets),
        ),
        host=host,
        port=port,
        max_batch=max_batch,
        window_ms=window_ms,
        max_pending=max_pending,
        request_timeout_s=request_timeout_s,
        stats_output=stats_output,
        **({"harness_port": harness_port} if harness_port is not None else {}),
    )


def serve(
    *,
    checkpoint: str,
    identity_output: Path,
    host: str = "127.0.0.1",
    port: int = 18830,
    shared: bool = False,
    max_batch: int = 1,
    window_ms: float = 10.0,
    max_pending: int = 128,
    request_timeout_s: float = 300.0,
    harness_port: int | None = None,
    stats_output: Path | None = None,
    fixed_max_batch: bool = False,
    server_id=None,
    rng_mode="connection",
    fixed_batch=None,
) -> None:
    """Serve one pinned policy with the original checkpoint and loopback restrictions.

    The default serves one owned session for one episode. ``shared=True`` serves
    the operator-owned service that concurrent episodes attach to: every
    connection gets its own session on the harness dispatcher, and the native
    harness protocol is also served on ``harness_port``.
    """
    fixed_max_batch, identity_output = _validate_serve_options(
        identity_output=identity_output,
        host=host,
        port=port,
        shared=shared,
        max_batch=max_batch,
        window_ms=window_ms,
        max_pending=max_pending,
        request_timeout_s=request_timeout_s,
        harness_port=harness_port,
        stats_output=stats_output,
        fixed_max_batch=fixed_max_batch,
        server_id=server_id,
        rng_mode=rng_mode,
        fixed_batch=fixed_batch,
    )
    model, metadata, started = _load_verified_model(checkpoint)
    if shared or server_id is not None:
        service = _build_batched_service(
            model,
            metadata,
            started=started,
            host=host,
            port=port,
            max_batch=max_batch,
            window_ms=window_ms,
            max_pending=max_pending,
            request_timeout_s=request_timeout_s,
            harness_port=harness_port,
            stats_output=stats_output,
            fixed_max_batch=fixed_max_batch,
            server_id=server_id,
            rng_mode=rng_mode,
        )
        identity_output.write_text(json.dumps(service.metadata, indent=2) + "\n")
        service.serve_forever()
        return
    identity_output.write_text(json.dumps(metadata, indent=2) + "\n")
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    WebsocketPolicyServer(
        CountedPolicy(model, metadata), host=host, port=port, metadata=metadata
    ).serve_forever()


def main(argv=None):
    """Run the ``robodojo_server`` command through ``alphacore_cli.robodojo_server``."""
    from alphacore_cli.robodojo_server import main as command

    return command(argv)


if __name__ == "__main__":
    main()
