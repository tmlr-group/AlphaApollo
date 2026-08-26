"""Serve pinned pi05_libero with GPU preflight and protocol provenance.

This is a thin entry point around OpenPI's own policy loader and
``WebsocketPolicyServer``.  The wrapper exists because the pinned upstream
``pi05_libero`` policy publishes empty metadata: a remote client otherwise
cannot distinguish the configured source revision, public checkpoint identity,
or JAX device from a different server listening on the same port.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import logging
import pathlib
import re
import urllib.parse
from collections.abc import Sequence
from typing import Any

POLICY_CONFIG = "pi05_libero"
PROVENANCE_KEY = "alphaapollo"
PROVENANCE_SCHEMA_VERSION = 1
_REVISION_PATTERN = re.compile(r"[0-9a-f]{40}")
_CHECKPOINT_IDENTITY_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,255}")
_OPENPI_PACKAGE_ROOT = (
    pathlib.Path(__file__).resolve().parents[3] / "third_party" / "openpi" / "src" / "openpi"
)


def _port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be from 1 to 65535")
    return port


def _source_revision(value: str) -> str:
    if _REVISION_PATTERN.fullmatch(value) is None:
        raise argparse.ArgumentTypeError("source revision must be a lowercase 40-character SHA")
    return value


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
        "OpenPI import provenance check failed: "
        f"{detail}. Run ./examples/robotics/services/setup_openpi_server.sh for this "
        "checkout and ensure ALPHAAPOLLO_OPENPI_VENV points to that environment"
    )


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


def _verify_openpi_source() -> None:
    """Bind this process to the OpenPI package pinned by this checkout."""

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


def serve(
    *, checkpoint: str, checkpoint_identity: str, port: int, openpi_source_revision: str
) -> None:
    """Load one pinned policy and serve it forever on the verified JAX GPU."""
    checkpoint = _validate_checkpoint_locator(checkpoint)
    checkpoint_identity = _validate_checkpoint_identity(checkpoint_identity)
    _verify_openpi_source()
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
        "inference_framework": "jax",
        "jax_version": jax_version,
        "jax_backend": jax_backend,
        "jax_devices": jax_devices,
        "gpu_required": True,
    }

    logging.info(
        "Creating OpenPI server (source=%s, config=%s, checkpoint_identity=%s, backend=%s)",
        openpi_source_revision,
        POLICY_CONFIG,
        checkpoint_identity,
        jax_backend,
    )
    server = _server_class()(policy=policy, host="0.0.0.0", port=port, metadata=metadata)
    server.serve_forever()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=_checkpoint_locator)
    parser.add_argument("--checkpoint-identity", required=True, type=_checkpoint_identity)
    parser.add_argument("--port", type=_port, default=8000)
    parser.add_argument("--openpi-source-revision", required=True, type=_source_revision)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, force=True)
    serve(
        checkpoint=args.checkpoint,
        checkpoint_identity=args.checkpoint_identity,
        port=args.port,
        openpi_source_revision=args.openpi_source_revision,
    )


if __name__ == "__main__":
    main()
