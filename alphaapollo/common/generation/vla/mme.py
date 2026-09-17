# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Exclusive-connection serving for the pinned official MME-VLA policy.

The official reset/add_buffer/infer wire messages are unchanged. One connection
leases the mutable policy for its whole lifetime; after an uncertain error the
service refuses further work. Imports of JAX and checkpoint loading are confined
to load(), which accepts existing local assets and never downloads a model.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib
import logging
import os
import stat
import subprocess
import sys
import zipfile
from collections.abc import Mapping
from contextlib import chdir, contextmanager
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

import numpy as np

from alphaapollo.common.generation.vla.adapters.robomme import (
    HISTORY_CONFIG,
    POLICY_REVISION,
    POLICY_SEED,
)

logger = logging.getLogger(__name__)


CHECKPOINT_IDENTITY = (
    "Yinpei/perceptual-framesamp-modul@c0f565dd40082f32863b3ee9db99de5ed5d3d4e0:79999"
)
CHECKPOINT_SHA256 = "2bfde48a0e9c616c87afcac5359b69f281689765e1af3fecbbec5c918e6faa62"


class MMEServer:
    """Serve one mutable policy; no batching or simultaneous sessions are supported."""

    def __init__(self, policy: Any, metadata: Mapping[str, Any]) -> None:
        for name in ("reset", "add_buffer", "infer"):
            if not callable(getattr(policy, name, None)):
                raise TypeError(f"MME policy must expose {name}")
        self._policy = policy
        self._metadata = dict(metadata)
        provenance = dict(self._metadata.get("alphaapollo", {}))
        provenance.update(exclusive_session=True, reset_ack=True, max_batch_size=1)
        self._metadata["alphaapollo"] = provenance
        self._owner: Any = None
        self._fatal = False

    async def handle(self, socket: Any) -> None:
        from openpi_client import msgpack_numpy

        if self._fatal or self._owner is not None:
            await socket.close(code=1013, reason="MME policy is occupied or quarantined")
            return
        self._owner = socket
        ready = False
        buffered = False
        packer = msgpack_numpy.Packer()
        try:
            await socket.send(packer.pack(self._metadata))
            async for raw in socket:
                request = msgpack_numpy.unpackb(raw)
                if not isinstance(request, Mapping):
                    raise ValueError("MME request must be a mapping")
                if request.get("reset") is True:
                    if set(request) != {"reset"}:
                        raise ValueError("reset accepts no observation fields")
                    await asyncio.to_thread(self._policy.reset)
                    ready, buffered = True, False
                    response = {"reset_finished": True}
                elif not ready:
                    raise ValueError("MME requires an acknowledged reset before model use")
                elif request.get("add_buffer") is True:
                    self._buffer(request)
                    await asyncio.to_thread(self._policy.add_buffer, dict(request))
                    buffered = True
                    response = {"add_buffer_finished": True}
                else:
                    if not buffered:
                        raise ValueError("MME requires conditioning history before inference")
                    if set(request) != {
                        "observation/image",
                        "observation/wrist_image",
                        "observation/state",
                        "prompt",
                    }:
                        raise ValueError(
                            "MME inference accepts only public image/state/prompt fields"
                        )
                    response = await asyncio.to_thread(self._policy.infer, dict(request))
                await socket.send(packer.pack(response))
        except asyncio.CancelledError:
            # A cancelled await does not stop a running GPU operation. Keep the
            # policy quarantined even after the websocket lease is released.
            self._fatal = True
            raise
        except Exception:
            logger.exception("MME policy session failed; restart required")
            # An aborted model call must not be followed by a different episode.
            self._fatal = True
            await socket.close(code=1011, reason="MME session failed; restart required")
        finally:
            self._owner = None

    def _buffer(self, request: Mapping[str, Any]) -> None:
        if set(request) != {"add_buffer", "images", "state", "exec_start_idx"}:
            raise ValueError("MME buffer requires the official pack_buffer fields")
        images, states = np.asarray(request["images"]), np.asarray(request["state"])
        if (
            images.ndim != 5
            or images.shape[0] < 1
            or images.shape[1] != 1
            or min(images.shape[2:4]) < 1
            or images.shape[-1] != 3
            or images.dtype != np.uint8
        ):
            raise ValueError("MME history images must be uint8 (T,1,H,W,3)")
        if (
            states.shape != (len(images), 8)
            or states.dtype != np.float32
            or not np.isfinite(states).all()
        ):
            raise ValueError("MME history state must be finite float32 (T,8)")
        start = request["exec_start_idx"]
        if type(start) is not int or not 0 <= start < len(images):
            raise ValueError("MME exec_start_idx must index the buffer")

    async def serve(self, *, host: str = "127.0.0.1", port: int = 8011) -> None:
        from websockets.asyncio.server import serve

        async with serve(self.handle, host, port, compression=None, max_size=None) as server:
            await server.serve_forever()


def _digest(stream: Any) -> str:
    digest = hashlib.sha256()
    while block := stream.read(8 * 1024 * 1024):
        digest.update(block)
    return digest.hexdigest()


def attest(archive: Path, checkpoint: Path) -> dict[str, Any]:
    """Prove the loaded params/assets match every file in the official archive."""
    with archive.open("rb") as stream:
        if _digest(stream) != CHECKPOINT_SHA256:
            raise ValueError("MME checkpoint archive SHA256 does not match the official release")
    expected: dict[str, str] = {}
    roots: set[tuple[str, ...]] = set()
    with zipfile.ZipFile(archive) as package:
        for info in package.infolist():
            path = PurePosixPath(info.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in info.filename:
                raise ValueError("MME archive contains an unsafe path")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("MME archive contains a symbolic link")
            if info.is_dir():
                continue
            indices = [i for i, part in enumerate(path.parts) if part in ("params", "assets")]
            if not indices:
                continue
            index = indices[0]
            roots.add(path.parts[:index])
            relative = PurePosixPath(*path.parts[index:]).as_posix()
            if relative in expected:
                raise ValueError("MME archive contains duplicate checkpoint files")
            with package.open(info) as stream:
                expected[relative] = _digest(stream)
    if len(roots) != 1 or not all(
        any(p.startswith(n + "/") for p in expected) for n in ("params", "assets")
    ):
        raise ValueError("MME archive must contain one complete params/assets root")
    actual: dict[str, str] = {}
    for name in ("params", "assets"):
        if (checkpoint / name).is_symlink():
            raise ValueError("MME checkpoint roots cannot be symbolic links")
        for path in (checkpoint / name).rglob("*"):
            if path.is_symlink():
                raise ValueError("MME checkpoint cannot contain symbolic links")
            if path.is_file():
                with path.open("rb") as stream:
                    actual[path.relative_to(checkpoint).as_posix()] = _digest(stream)
    if actual != expected:
        raise ValueError("MME loaded params/assets differ from the official archive")
    return {"archive_sha256": CHECKPOINT_SHA256, "verified_files": len(expected)}


def _cached(url: str, *, force_download: bool = False, **kwargs: Any) -> Path:
    """Resolve the pinned downloader's existing assets without network or writes."""
    if force_download:
        raise ValueError("MME loader does not download assets")
    parsed = urlparse(url)
    if not parsed.scheme:
        path = Path(url).resolve()
    else:
        cache = os.environ.get("OPENPI_DATA_HOME")
        if not cache:
            raise FileNotFoundError("Set OPENPI_DATA_HOME to an existing populated asset cache")
        base = Path(cache).expanduser().resolve()
        path = (base / parsed.netloc / parsed.path.lstrip("/")).resolve()
        if not path.is_relative_to(base):
            raise ValueError("MME cached asset escapes OPENPI_DATA_HOME")
    if not path.exists():
        raise FileNotFoundError(f"Required MME asset is absent locally: {path}")
    return path


@contextmanager
def _offline():
    from openpi.shared import download

    original = download.maybe_download
    download.maybe_download = _cached
    try:
        yield
    finally:
        download.maybe_download = original


def load(
    *, checkout: str | Path, checkpoint: str | Path, archive: str | Path | None = None
) -> MMEServer:
    """Validate local pinned assets, load the official GPU policy, and bind provenance."""
    checkout, checkpoint = Path(checkout).resolve(), Path(checkpoint).resolve()
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if revision != POLICY_REVISION:
        raise ValueError(f"MME policy checkout must be {POLICY_REVISION}")
    dirty = subprocess.check_output(
        ["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=all", "--", "src"],
        text=True,
    ).strip()
    if dirty:
        raise ValueError("MME policy source has local changes")
    for name in ("params", "assets"):
        if not (checkpoint / name).is_dir():
            raise ValueError(f"MME checkpoint requires a local {name} directory")
    history = checkpoint.parent / "history_config.txt"
    if history.read_text(encoding="utf-8") != HISTORY_CONFIG + ".yaml":
        raise ValueError("MME checkpoint does not declare the selected FrameSamp+Modul history")
    logger.info("Verifying local checkpoint assets")
    proof = attest(Path(archive).resolve(), checkpoint) if archive is not None else None
    source = checkout / "src"
    sys.path.insert(0, str(source))
    for name in ("openpi", "mme_vla_suite"):
        module = importlib.import_module(name)
        locations = [Path(path).resolve() for path in module.__path__]
        if locations != [source / name]:
            raise ValueError(f"Imported {name} escaped the pinned MME source tree")
    import jax

    devices = [
        dict(id=int(device.id), platform=str(device.platform), kind=str(device.device_kind))
        for device in jax.devices()
    ]
    if jax.default_backend() != "gpu" or not any(device["platform"] == "gpu" for device in devices):
        raise RuntimeError("MME-VLA requires a JAX GPU runtime")
    # The pinned history resolver uses a cwd-relative source path. Policy loading
    # runs before serving; no other sessions exist while cwd/download state changes.
    logger.info("Loading the pinned MME policy on the selected GPU")
    with chdir(checkout), _offline():
        from mme_vla_suite.policies import policy_config
        from mme_vla_suite.training import config

        policy = policy_config.create_trained_policy(
            config.get_config("mme_vla_suite"),
            checkpoint,
            seed=POLICY_SEED,
        )
    metadata = dict(policy.metadata)
    if "alphaapollo" in metadata:
        raise ValueError("Official policy metadata already owns the alphaapollo envelope")
    metadata["alphaapollo"] = {
        "schema_version": 1,
        "openpi_source_revision": revision,
        "policy_config": "mme_vla_suite",
        "model_type": "mme_vla_suite",
        "checkpoint_identity": CHECKPOINT_IDENTITY,
        "checkpoint_identity_verified": proof is not None,
        "inference_framework": "jax",
        "jax_version": str(jax.__version__),
        "jax_backend": "gpu",
        "jax_devices": devices,
        "gpu_required": True,
        "policy_seed": POLICY_SEED,
        "history_config": HISTORY_CONFIG,
        "checkpoint_verification": proof,
    }
    logger.info("MME policy loaded")
    return MMEServer(policy, metadata)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve pinned local MME-VLA with an exclusive lease"
    )
    parser.add_argument("--checkout", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--archive", help="Existing official archive; verify every loaded params/assets file"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8011)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    server = load(checkout=args.checkout, checkpoint=args.checkpoint, archive=args.archive)
    asyncio.run(server.serve(host=args.host, port=args.port))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
