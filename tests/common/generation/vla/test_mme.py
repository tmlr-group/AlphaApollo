"""Real CPU websocket isolation and local checkpoint attestation."""

import asyncio
import hashlib
import zipfile

import numpy as np
import pytest

from alphaapollo.common.generation.vla import mme


class Policy:
    def __init__(self):
        self.resets = 0
        self.values = []

    def reset(self):
        self.resets += 1
        self.values.clear()
        self.rng = np.random.default_rng(7)

    def add_buffer(self, obs):
        self.values.extend(obs["state"][:, 0].tolist())

    def infer(self, obs):
        return {"actions": self.rng.random((20, 8)), "seen": list(self.values)}


def test_real_websocket_exclusive_lease_reset_and_rng_isolation():
    from openpi_client import msgpack_numpy
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve
    from websockets.exceptions import ConnectionClosed

    async def run():
        policy = Policy()
        service = mme.MMEServer(policy, {})
        packer = msgpack_numpy.Packer()

        async def request(socket, payload):
            await socket.send(packer.pack(payload))
            return msgpack_numpy.unpackb(await socket.recv())

        async with serve(service.handle, "127.0.0.1", 0) as server:
            uri = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            async with connect(uri) as first:
                assert (
                    msgpack_numpy.unpackb(await first.recv())["alphaapollo"]["exclusive_session"]
                    is True
                )
                async with connect(uri) as second:
                    with pytest.raises(ConnectionClosed):
                        await second.recv()
                assert await request(first, {"reset": True}) == {"reset_finished": True}
                buffer = {
                    "add_buffer": True,
                    "images": np.zeros((2, 1, 2, 3, 3), dtype=np.uint8),
                    "state": np.ones((2, 8), dtype=np.float32),
                    "exec_start_idx": 1,
                }
                assert await request(first, buffer) == {"add_buffer_finished": True}
                obs = {
                    "observation/image": np.zeros((2, 3, 3), dtype=np.uint8),
                    "observation/wrist_image": np.zeros((2, 3, 3), dtype=np.uint8),
                    "observation/state": np.zeros(8, dtype=np.float32),
                    "prompt": "task",
                }
                one = await request(first, obs)
                assert one["seen"] == [1.0, 1.0]
                assert await request(first, {"reset": True}) == {"reset_finished": True}
                buffer["state"][:] = 9
                await request(first, buffer)
                two = await request(first, obs)
                assert two["seen"] == [9.0, 9.0]
                np.testing.assert_array_equal(one["actions"], two["actions"])
                assert policy.resets == 2
                await first.send(packer.pack({"oracle": "forbidden"}))
                with pytest.raises(ConnectionClosed):
                    await first.recv()
            async with connect(uri) as third:
                with pytest.raises(ConnectionClosed):
                    await third.recv()
            assert service._fatal

    asyncio.run(run())


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    root = tmp_path / "79999"
    archive = tmp_path / "checkpoint.zip"
    with zipfile.ZipFile(archive, "w") as package:
        for name, content in {
            "params/weights": b"weights",
            "assets/norm.json": b"normalization",
        }.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            package.writestr("release/79999/" + name, content)
    monkeypatch.setattr(mme, "CHECKPOINT_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    return archive, root


def test_archive_attestation_proves_exact_loaded_content(checkpoint):
    archive, root = checkpoint
    assert mme.attest(archive, root) == {
        "archive_sha256": mme.CHECKPOINT_SHA256,
        "verified_files": 2,
    }
    (root / "params/weights").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differ"):
        mme.attest(archive, root)


def test_archive_attestation_rejects_extra_loaded_files(checkpoint):
    archive, root = checkpoint
    (root / "assets/extra").write_bytes(b"extra")
    with pytest.raises(ValueError, match="differ"):
        mme.attest(archive, root)


def test_archive_attestation_checks_official_digest(checkpoint):
    archive, root = checkpoint
    with archive.open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(ValueError, match="SHA256"):
        mme.attest(archive, root)


def test_loader_rejects_wrong_source_before_importing_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(mme.subprocess, "check_output", lambda *args, **kwargs: "0" * 40)
    with pytest.raises(ValueError, match="checkout"):
        mme.load(checkout=tmp_path, checkpoint=tmp_path)


def test_cached_assets_never_download_or_escape_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENPI_DATA_HOME", str(tmp_path))
    tokenizer = tmp_path / "big_vision/paligemma_tokenizer.model"
    tokenizer.parent.mkdir()
    tokenizer.write_bytes(b"existing")
    assert mme._cached("gs://big_vision/paligemma_tokenizer.model") == tokenizer
    with pytest.raises(FileNotFoundError, match="absent locally"):
        mme._cached("gs://big_vision/missing")
    with pytest.raises(ValueError, match="escapes"):
        mme._cached("gs://big_vision/../../outside")
    with pytest.raises(ValueError, match="does not download"):
        mme._cached(str(tokenizer), force_download=True)


@pytest.mark.parametrize("contents", [b"perceptual-framesamp-modul.yaml\n", b"wrong.yaml"])
def test_loader_requires_exact_history_config_before_gpu(tmp_path, monkeypatch, contents):
    checkpoint = tmp_path / "79999"
    for name in ("params", "assets"):
        (checkpoint / name).mkdir(parents=True)
    (tmp_path / "history_config.txt").write_bytes(contents)
    monkeypatch.setattr(
        mme.subprocess,
        "check_output",
        lambda args, **kwargs: mme.POLICY_REVISION if "rev-parse" in args else "",
    )
    with pytest.raises(ValueError, match="history"):
        mme.load(checkout=tmp_path, checkpoint=checkpoint)


def test_archive_attestation_rejects_symlink_roots(checkpoint, tmp_path):
    archive, root = checkpoint
    original = root / "params"
    moved = tmp_path / "moved"
    original.rename(moved)
    original.symlink_to(moved, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic"):
        mme.attest(archive, root)


def test_new_connection_requires_reset_before_reusing_policy():
    from openpi_client import msgpack_numpy
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve
    from websockets.exceptions import ConnectionClosed

    async def run():
        policy = Policy()
        service = mme.MMEServer(policy, {})
        packer = msgpack_numpy.Packer()
        async with serve(service.handle, "127.0.0.1", 0) as server:
            uri = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            async with connect(uri) as first:
                await first.recv()
                await first.send(packer.pack({"reset": True}))
                await first.recv()
            # Closing handshake completes before the next websocket owns the lease.
            await asyncio.sleep(0)
            async with connect(uri) as second:
                await second.recv()
                await second.send(packer.pack({"add_buffer": True}))
                with pytest.raises(ConnectionClosed):
                    await second.recv()
            assert policy.resets == 1
            assert policy.values == []
            assert service._fatal

    asyncio.run(run())


@pytest.mark.parametrize("verified", [False, True])
def test_loader_uses_pinned_paths_seed_and_explicit_checkpoint_proof(
    tmp_path, monkeypatch, verified
):
    import sys
    import types
    from pathlib import Path

    checkpoint = tmp_path / "79999"
    for name in ("params", "assets"):
        (checkpoint / name).mkdir(parents=True)
    (tmp_path / "history_config.txt").write_text("perceptual-framesamp-modul.yaml")
    tokenizer = tmp_path / "cache/big_vision/paligemma_tokenizer.model"
    tokenizer.parent.mkdir(parents=True)
    tokenizer.write_bytes(b"local fixture")
    monkeypatch.setenv("OPENPI_DATA_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(
        mme.subprocess,
        "check_output",
        lambda args, **kwargs: mme.POLICY_REVISION if "rev-parse" in args else "",
    )
    proof = {"archive_sha256": mme.CHECKPOINT_SHA256, "verified_files": 2}
    monkeypatch.setattr(mme, "attest", lambda archive, checkpoint: proof)
    # Stub expensive model dependencies, while executing the real local loader.
    for name in (
        "openpi",
        "openpi.shared",
        "mme_vla_suite",
        "mme_vla_suite.policies",
        "mme_vla_suite.training",
    ):
        module = types.ModuleType(name)
        module.__path__ = [str(tmp_path / "src" / name.replace(".", "/"))]
        monkeypatch.setitem(sys.modules, name, module)
    download = types.ModuleType("openpi.shared.download")

    def original(*args, **kwargs):
        pytest.fail("a network resolver was called")

    download.maybe_download = original
    monkeypatch.setitem(sys.modules, download.__name__, download)
    jax = types.ModuleType("jax")
    jax.__version__ = "fixture"
    jax.devices = lambda: [
        types.SimpleNamespace(id=0, platform="gpu", device_kind="CPU test fixture")
    ]
    jax.default_backend = lambda: "gpu"
    monkeypatch.setitem(sys.modules, "jax", jax)
    policy = Policy()
    policy.metadata = {"test_fixture": True}
    selected = object()
    calls = []

    def create(train_config, checkpoint_dir, seed):
        assert Path.cwd() == tmp_path
        assert download.maybe_download("gs://big_vision/paligemma_tokenizer.model") == tokenizer
        assert train_config is selected
        calls.append((checkpoint_dir, seed))
        return policy

    config = types.ModuleType("mme_vla_suite.training.config")
    config.get_config = lambda name: selected if name == "mme_vla_suite" else pytest.fail(name)
    policy_config = types.ModuleType("mme_vla_suite.policies.policy_config")
    policy_config.create_trained_policy = create
    monkeypatch.setitem(sys.modules, config.__name__, config)
    monkeypatch.setitem(sys.modules, policy_config.__name__, policy_config)
    cwd = Path.cwd()
    # load prepends source for the standalone service; isolate that process state in this test.
    monkeypatch.setattr(sys, "path", list(sys.path))
    service = mme.load(
        checkout=tmp_path,
        checkpoint=checkpoint,
        archive=tmp_path / "archive.zip" if verified else None,
    )
    assert calls == [(checkpoint, 7)]
    assert Path.cwd() == cwd
    assert download.maybe_download is original
    identity = service._metadata["alphaapollo"]
    assert identity["checkpoint_identity_verified"] is verified
    assert identity["checkpoint_verification"] == (proof if verified else None)
    assert identity["openpi_source_revision"] == mme.POLICY_REVISION
    assert identity["exclusive_session"] is True
