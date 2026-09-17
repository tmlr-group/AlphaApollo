"""Serve pinned pi05_libero with GPU preflight and protocol provenance.

This entry point reuses OpenPI's policy loader and selects either the upstream
server or connection-isolated dynamic batching. The wrapper also supplies
provenance because the pinned upstream
``pi05_libero`` policy publishes empty metadata: a remote client otherwise
cannot distinguish the configured source revision, public checkpoint identity,
or JAX device from a different server listening on the same port.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import ipaddress
import logging
import math
import pathlib
import re
import subprocess
import sys
import urllib.parse
from collections.abc import Sequence
from typing import Any

POLICY_CONFIG = "pi05_libero"
PROVENANCE_KEY = "alphaapollo"
PROVENANCE_SCHEMA_VERSION = 1
OPENPI_SOURCE_REVISION = "15a9616a00943ada6c20a0f158e3adb39df2ccac"
_CHECKPOINT_IDENTITY_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,255}")
_OPENPI_SOURCE_ROOT = pathlib.Path(__file__).resolve().parents[3] / "third_party" / "openpi"
_OPENPI_PACKAGE_ROOT = _OPENPI_SOURCE_ROOT / "src" / "openpi"


def _port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be from 1 to 65535")
    return port


def _validate_host(value: str) -> str:
    if not value or value != value.strip() or any(character.isspace() for character in value):
        raise ValueError("host must be a non-empty hostname or IP address without whitespace")
    return value


def _host(value: str) -> str:
    try:
        return _validate_host(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _is_loopback_host(value: str) -> bool:
    if value.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(value.split("%", maxsplit=1)[0]).is_loopback
    except ValueError:
        return False


def _validate_checkpoint_locator(value: str) -> str:
    if not value:
        raise ValueError("checkpoint locator must not be empty")
    try:
        parsed = urllib.parse.urlsplit(value)
        has_userinfo = parsed.username is not None or parsed.password is not None
    except ValueError as exc:
        raise ValueError("checkpoint locator is not a valid path or URI") from exc
    if parsed.scheme and (has_userinfo or parsed.query or parsed.fragment):
        raise ValueError(
            "remote checkpoint URI must not embed credentials, a query, or a fragment; "
            "use ambient credentials"
        )
    return value


def _validate_checkpoint_identity(value: str) -> str:
    if _CHECKPOINT_IDENTITY_PATTERN.fullmatch(value) is None:
        raise ValueError(
            "checkpoint identity must be a non-secret 1-256 character identifier using "
            "letters, digits, '.', '_', ':', '/', '@', '+', or '-'"
        )
    return value


def _checkpoint_locator(value: str) -> str:
    try:
        return _validate_checkpoint_locator(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _checkpoint_identity(value: str) -> str:
    try:
        return _validate_checkpoint_identity(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _openpi_provenance_error(detail: str) -> RuntimeError:
    return RuntimeError(
        "OpenPI source provenance check failed: "
        f"{detail}. Run ./examples/robotics/services/setup_openpi_server.sh for this "
        "checkout and ensure ALPHAAPOLLO_OPENPI_VENV points to that environment"
    )


def _openpi_checkout_state() -> tuple[str, str]:
    """Return the checked-out source revision and local changes without leaking paths."""

    try:
        revision = subprocess.run(
            ["git", "-C", str(_OPENPI_SOURCE_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        changes = subprocess.run(
            [
                "git",
                "-C",
                str(_OPENPI_SOURCE_ROOT),
                "status",
                "--porcelain",
                "--untracked-files=normal",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise _openpi_provenance_error("cannot inspect the pinned OpenPI checkout") from exc
    return revision, changes


def _verify_openpi_checkout() -> str:
    revision, changes = _openpi_checkout_state()
    if revision != OPENPI_SOURCE_REVISION:
        raise _openpi_provenance_error(
            f"the OpenPI checkout is {revision!r}, expected {OPENPI_SOURCE_REVISION!r}"
        )
    if changes:
        raise _openpi_provenance_error("the pinned OpenPI checkout has local source changes")
    return revision


def _canonical_openpi_layout(
    origin: str | None,
    search_locations: Sequence[str] | None,
    *,
    description: str,
) -> tuple[pathlib.Path, tuple[pathlib.Path, ...]]:
    if origin is None or search_locations is None:
        raise _openpi_provenance_error(
            f"{description} resolved 'openpi' as a namespace or built-in package"
        )
    try:
        resolved_origin = pathlib.Path(origin).resolve(strict=True)
        resolved_locations = tuple(
            pathlib.Path(location).resolve(strict=True) for location in search_locations
        )
    except (OSError, RuntimeError) as exc:
        raise _openpi_provenance_error(
            f"cannot resolve the paths reported by {description}"
        ) from exc
    return resolved_origin, resolved_locations


def _verify_openpi_source() -> str:
    """Bind this process to the OpenPI package pinned by this checkout."""

    source_revision = _verify_openpi_checkout()
    try:
        expected_root = _OPENPI_PACKAGE_ROOT.resolve(strict=True)
        expected_init = (expected_root / "__init__.py").resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise _openpi_provenance_error("the pinned OpenPI package is missing") from exc

    # Inspect the import target before executing a possibly unrelated package.
    try:
        spec = importlib.util.find_spec("openpi")
    except (ImportError, AttributeError, ValueError) as exc:
        raise _openpi_provenance_error("the interpreter cannot inspect 'openpi'") from exc
    if spec is None:
        raise _openpi_provenance_error("the interpreter cannot import 'openpi'")

    spec_origin, spec_locations = _canonical_openpi_layout(
        spec.origin,
        spec.submodule_search_locations,
        description="the interpreter import spec",
    )
    expected_locations = (expected_root,)
    if spec_origin != expected_init or spec_locations != expected_locations:
        raise _openpi_provenance_error(
            "the interpreter resolved 'openpi' outside the pinned source tree "
            f"(origin={spec_origin}, package_paths={spec_locations}, expected={expected_root})"
        )

    module = importlib.import_module("openpi")
    module_origin, module_locations = _canonical_openpi_layout(
        getattr(module, "__file__", None),
        getattr(module, "__path__", None),
        description="the imported module",
    )
    if module_origin != expected_init or module_locations != expected_locations:
        raise _openpi_provenance_error(
            "the imported 'openpi' module escaped the pinned source tree "
            f"(origin={module_origin}, package_paths={module_locations}, expected={expected_root})"
        )
    return source_revision


def _jax_provenance() -> tuple[str, str, list[dict[str, Any]]]:
    import jax

    backend = str(jax.default_backend())
    devices = [
        {
            "id": int(device.id),
            "platform": str(device.platform),
            "kind": str(device.device_kind),
        }
        for device in jax.devices()
    ]
    if backend != "gpu" or not any(device["platform"] == "gpu" for device in devices):
        rendered = (
            ", ".join(
                f"{device['platform']}:{device['id']} ({device['kind']})" for device in devices
            )
            or "none"
        )
        raise RuntimeError(
            f"pi05_libero requires a JAX GPU backend; backend={backend}, "
            f"discovered devices: {rendered}"
        )
    return str(jax.__version__), backend, devices


def _download_checkpoint(checkpoint: str) -> pathlib.Path:
    from openpi.shared import download

    return download.maybe_download(checkpoint)


def _resolve_jax_checkpoint(checkpoint: str) -> pathlib.Path:
    checkpoint_dir = _download_checkpoint(checkpoint)
    # Match the pinned upstream loader's exact framework-selection marker.
    if (checkpoint_dir / "model.safetensors").exists():
        raise RuntimeError(
            "the AlphaApollo OpenPI server supports JAX checkpoints only; "
            "converted PyTorch checkpoints cannot provide JAX GPU provenance"
        )
    return checkpoint_dir


def _load_policy(checkpoint: str):
    from openpi.policies import policy_config
    from openpi.training import config

    checkpoint_dir = _resolve_jax_checkpoint(checkpoint)
    return policy_config.create_trained_policy(config.get_config(POLICY_CONFIG), checkpoint_dir)


def _server_class():
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    return WebsocketPolicyServer


def _local(name: str):
    """Load adjacent service code under isolated Python without changing sys.path."""
    qualified = f"examples.robotics.services.{name}"
    if qualified in sys.modules:
        return sys.modules[qualified]
    spec = importlib.util.spec_from_file_location(
        qualified, pathlib.Path(__file__).with_name(name + ".py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(qualified, None)
        raise
    return module


def serve(
    *,
    checkpoint: str,
    checkpoint_identity: str,
    port: int,
    host: str = "127.0.0.1",
    batch_size: int = 1,
    max_wait_ms: float = 5.0,
    queue_size: int = 64,
) -> None:
    """Load one pinned policy; optionally batch isolated client connections."""
    if type(batch_size) is not int or not 1 <= batch_size <= 64:
        raise ValueError("batch_size must be an integer between 1 and 64")
    if type(queue_size) is not int or queue_size < batch_size:
        raise ValueError("queue_size must be an integer at least batch_size")
    if (
        isinstance(max_wait_ms, bool)
        or not isinstance(max_wait_ms, (int, float))
        or not math.isfinite(max_wait_ms)
        or max_wait_ms < 0
    ):
        raise ValueError("max_wait_ms must be finite and nonnegative")
    if batch_size == 1 and (max_wait_ms != 5.0 or queue_size != 64):
        raise ValueError("custom batching options require batch_size >= 2")
    host = _validate_host(host)
    checkpoint = _validate_checkpoint_locator(checkpoint)
    checkpoint_identity = _validate_checkpoint_identity(checkpoint_identity)
    openpi_source_revision = _verify_openpi_source()
    jax_version, jax_backend, jax_devices = _jax_provenance()
    policy = _load_policy(checkpoint)
    metadata = dict(policy.metadata)
    if PROVENANCE_KEY in metadata:
        raise RuntimeError(f"upstream policy metadata already owns {PROVENANCE_KEY!r}")
    metadata[PROVENANCE_KEY] = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "openpi_source_revision": openpi_source_revision,
        "policy_config": POLICY_CONFIG,
        "checkpoint_identity": checkpoint_identity,
        "checkpoint_identity_verified": False,
        "inference_framework": "jax",
        "jax_version": jax_version,
        "jax_backend": jax_backend,
        "jax_devices": jax_devices,
        "gpu_required": True,
    }

    if not _is_loopback_host(host):
        logging.warning(
            "OpenPI has no authentication or TLS; protect non-loopback bind host %s "
            "with a firewall or trusted private network",
            host,
        )
    logging.info(
        "Creating OpenPI server (source=%s, config=%s, checkpoint_identity=%s, "
        "host=%s, backend=%s)",
        openpi_source_revision,
        POLICY_CONFIG,
        checkpoint_identity,
        host,
        jax_backend,
    )
    if batch_size > 1:
        adapter = _local("openpi_batch").Batch(policy)
        server = _local("openpi_serving").Server(
            policy=adapter,
            host=host,
            port=port,
            metadata=metadata,
            max_batch_size=batch_size,
            max_wait_ms=max_wait_ms,
            queue_size=queue_size,
        )
    else:
        server = _server_class()(policy=policy, host=host, port=port, metadata=metadata)
    server.serve_forever()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=_checkpoint_locator)
    parser.add_argument("--checkpoint-identity", required=True, type=_checkpoint_identity)
    parser.add_argument("--host", type=_host, default="127.0.0.1")
    parser.add_argument("--port", type=_port, default=8000)
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Set >=2 for shared dynamic batching"
    )
    parser.add_argument(
        "--max-wait-ms", type=float, default=5.0, help="Maximum batch assembly delay"
    )
    parser.add_argument(
        "--queue-size", type=int, default=64, help="Bound on queued inference requests"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, force=True)
    serve(
        checkpoint=args.checkpoint,
        checkpoint_identity=args.checkpoint_identity,
        host=args.host,
        port=args.port,
        batch_size=args.batch_size,
        max_wait_ms=args.max_wait_ms,
        queue_size=args.queue_size,
    )


if __name__ == "__main__":
    main()
