"""Recipe-scoped Pi0.5 deployment: owned per episode, or one shared external service."""

import json
import socket
import time
import uuid
from pathlib import Path

from alphadiana.data_preprocess.robotics.protocols.robodojo_contracts import ACTION_LAYOUT

from alphaapollo.domains.robotics.policy.adapters.robodojo_openpi import (
    ROBODOJO_SHARED_IMPLEMENTATION,
    RoboDojoOpenPIAdapter,
    connect_robodojo_policy,
)
from alphaapollo.domains.robotics.policy.openpi import _call_with_deadline
from alphaapollo.domains.robotics.runtime.services import ManagedProcesses, service_is_running


class NoRoboDojoPolicy:
    """The policy slot of a VLA-free agent method: nothing is started or attached."""

    action_layout = ACTION_LAYOUT
    external = True
    server_id = None
    active = False
    metadata = None
    options: dict = {}

    def start(self, directory):
        return None

    def close(self):
        return None

    def close_transport(self):
        return None


class RoboDojoPolicy:
    action_layout = ACTION_LAYOUT

    def __init__(self, *, options, load_artifact, server_id=None):
        self.server_id = server_id
        self._identity_path = None
        self.options = options
        self.lifecycle = options.get("lifecycle", "managed")
        self._load = load_artifact
        self._processes = ManagedProcesses(
            shutdown_timeout_s=options.get("shutdown_timeout_s", 20.0)
        )
        self._client = self._adapter = None
        self.metadata = None
        self._failed = False
        self._process = None

    @property
    def external(self):
        return self.lifecycle == "external"

    def _require_running(self):
        if self.external or self.server_id is not None:
            return
        if self._process is None or not service_is_running(self._process):
            self._failed = True
            raise RuntimeError("Owned RoboDojo policy process exited; refusing another service")

    def _write_identity(self, directory):
        (Path(directory) / "policy-identity.json").write_text(
            json.dumps(self.metadata, indent=2) + "\n"
        )

    def start(self, directory):
        reuse = self.options.get("reuse_for_task") and self.active and not self._failed
        if self.server_id is not None:
            if self._client is not None and not reuse:
                raise RuntimeError("Previous policy session must be closed before startup")
            self._failed = False
            try:
                if not reuse:
                    self._connect()
                self._identity_path = Path(directory) / "policy-identity.json"
                # A reused task session still needs a verified action in this rollout.
                self.metadata = {
                    **self.metadata,
                    "inference_session_id": None,
                    "first_inference_index": None,
                }
                self._write_inference_identity()
            except BaseException:
                self.close()
                raise
            return
        if self.external:
            self._attach(directory)
            return
        if self.options.get("reuse_for_task") and self._adapter is not None and not self._failed:
            self._require_running()
            self._write_identity(directory)
            return
        if self._client is not None or self._processes.active:
            raise RuntimeError("Previous policy episode must be closed before startup")
        self._failed = False
        # A fresh deployment must never adopt a listener left by another run.
        # This probe does not connect or consume a policy inference.
        try:
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("127.0.0.1", self.options["port"]))
        except OSError as exc:
            raise RuntimeError(
                f"RoboDojo policy port {self.options['port']} is unavailable"
            ) from exc
        self._process = self._processes.spawn(
            directory,
            "policy",
            self.options["command"]
            + [
                "--checkpoint",
                self.options["checkpoint"],
                "--host",
                "127.0.0.1",
                "--port",
                str(self.options["port"]),
                "--identity-output",
                str(Path(directory) / "policy-identity.json"),
            ],
        )
        self._require_running()
        self._connect()

    def _connect(self, alive=None):
        if alive is None and self._process is not None:
            process = self._process

            def alive():
                return service_is_running(process)

        self._client = connect_robodojo_policy(
            host="127.0.0.1",
            port=self.options["port"],
            startup_timeout_s=self.options["startup_timeout_s"],
            alive=alive,
        )
        self._require_running()
        self.metadata = self._client.get_server_metadata()
        if self.metadata.get("policy_rng_seed") != 0:
            raise ValueError("RoboDojo requires a fresh seed-0 policy server")
        shared = (
            {"server_id": self.server_id, "task_session": bool(self.options.get("reuse_for_task"))}
            if self.server_id is not None
            else {}
        )
        self._adapter = RoboDojoOpenPIAdapter(
            policy=self._client,
            load_artifact=self._load,
            checkpoint_sha256=self.options["checkpoint_sha256"],
            **shared,
        )

    def _write_inference_identity(self):
        temporary = self._identity_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.metadata, indent=2) + "\n")
        temporary.replace(self._identity_path)

    def _record_first_inference(self, result):
        if self._identity_path is not None and self.metadata["inference_session_id"] is None:
            self.metadata.update(
                inference_session_id=result.metadata["inference_session_id"],
                first_inference_index=result.metadata["inference_index"],
            )
            self._write_inference_identity()

    def _attach(self, directory):
        """Open one session on the operator-owned shared service; never spawn or probe."""
        if self._client is not None:
            raise RuntimeError("Previous policy session must be closed before startup")
        self._failed = False
        try:
            self._client = connect_robodojo_policy(
                host="127.0.0.1",
                port=self.options["port"],
                startup_timeout_s=self.options["startup_timeout_s"],
            )
            metadata = self._client.get_server_metadata()
            _check_shared_metadata(metadata, self.options["checkpoint_sha256"])
            self.metadata = metadata
            self._adapter = RoboDojoOpenPIAdapter(
                policy=self._client,
                load_artifact=self._load,
                checkpoint_sha256=self.options["checkpoint_sha256"],
                implementation=ROBODOJO_SHARED_IMPLEMENTATION,
            )
            self._write_identity(directory)
        except BaseException:
            self.close()
            raise

    def infer(self, *, observation, prompt):
        if self._adapter is None or self._failed:
            raise RuntimeError("RoboDojo policy is unavailable; acquire a fresh episode")
        try:
            self._require_running()
            result = _call_with_deadline(
                lambda: self._adapter.infer(observation=observation, prompt=prompt),
                self.options["infer_timeout_s"],
                "RoboDojo policy inference",
            )
            self._record_first_inference(result)
            return result
        except BaseException:
            self._failed = True
            self.close_transport()
            raise

    def iter_infer(self, *, observation, prompt):
        """Hand the request to a harness connection; the runner performs the inference."""
        if self._adapter is None or self._failed:
            raise RuntimeError("RoboDojo policy is unavailable; acquire a fresh episode")
        try:
            self._require_running()
            result = yield from self._adapter.iter_infer(observation=observation, prompt=prompt)
            self._record_first_inference(result)
            return result
        except BaseException:
            self._failed = True
            self.close_transport()
            raise

    def close_transport(self):
        if self._client is not None:
            self._client._ws.close_timeout = 0
            self._client._ws.close()

    @property
    def active(self):
        return self._adapter is not None

    def close(self):
        try:
            self.close_transport()
        finally:
            self._client = self._adapter = None
            self.metadata = None
            self._processes.close()
            self._process = None


def _check_shared_metadata(metadata, checkpoint_sha256):
    """What every session on an operator-owned shared policy service must see."""
    if metadata.get("implementation") != ROBODOJO_SHARED_IMPLEMENTATION:
        raise ValueError("External RoboDojo policy must be the shared harness service")
    if metadata.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("Shared RoboDojo policy serves a different checkpoint")
    if type(metadata.get("max_batch")) is not int or metadata["max_batch"] < 2:
        raise ValueError("Shared RoboDojo policy must run with max_batch >= 2")
    if metadata.get("policy_rng_seed") != 0:
        raise ValueError("RoboDojo requires a fresh seed-0 policy session")
    session = metadata.get("session_id")
    if not isinstance(session, str) or not session:
        raise ValueError("Shared RoboDojo policy did not assign a session")


class SharedPolicyServiceError(RuntimeError):
    """The shared policy service is down, or is not the one the method names."""


# What a shared policy service reports that decides the method: the checkpoint and the
# code serving it. Never its location (checkpoint path, port) or its process (service_id).
SHARED_POLICY_IDENTITY_KEYS = (
    "checkpoint_sha256",
    "config",
    "backend",
    "implementation",
    "harness_revision",
    "action_horizon",
    "action_dim",
    "policy_rng_seed",
)


def shared_policy_identity(*, port, checkpoint_sha256, timeout_s=20.0):
    """Open and close one session on the shared service on 127.0.0.1:``port``.

    Returns the service's identity (SHARED_POLICY_IDENTITY_KEYS that it reports). No
    inference runs. A service that does not answer within ``timeout_s`` or fails the
    checks every episode session makes raises SharedPolicyServiceError.
    """
    client = None
    try:
        client = connect_robodojo_policy(host="127.0.0.1", port=port, startup_timeout_s=timeout_s)
        metadata = client.get_server_metadata()
        _check_shared_metadata(metadata, checkpoint_sha256)
    except Exception as exc:
        raise SharedPolicyServiceError(
            f"shared VLA service on port {port} is not usable: {exc}"
        ) from exc
    finally:
        if client is not None:
            try:
                client._ws.close_timeout = 0
                client._ws.close()
            except Exception:  # noqa: BLE001 - the probe's own session only
                pass
    return {key: metadata[key] for key in SHARED_POLICY_IDENTITY_KEYS if key in metadata}


class SharedRoboDojoPolicyServer:
    """Run-owned batch service; task children never own or restart this process."""

    def __init__(self, options, directory):
        self.options, self.directory = options, Path(directory)
        self.server_id = uuid.uuid4().hex
        self._processes = ManagedProcesses(shutdown_timeout_s=options["shutdown_timeout_s"])
        self.process = None
        self.harness_service_id = None

    def require_running(self):
        if self.process is None or not service_is_running(self.process):
            raise RuntimeError("Shared RoboDojo policy process exited")

    def start(self):
        self.directory.mkdir(parents=True, exist_ok=False)
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", self.options["port"]))
        started = time.monotonic()
        try:
            self.process = self._processes.spawn(
                self.directory,
                "policy",
                self.options["command"]
                + [
                    "--checkpoint",
                    self.options["checkpoint"],
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self.options["port"]),
                    "--identity-output",
                    str(self.directory / "identity.json"),
                    "--server-id",
                    self.server_id,
                    "--max-batch",
                    str(self.options["max_batch"]),
                    "--window-ms",
                    str(self.options["window_ms"]),
                    "--max-pending",
                    str(self.options["max_pending"]),
                    "--request-timeout-s",
                    str(self.options["infer_timeout_s"]),
                    "--stats-output",
                    str(self.directory / "stats.json"),
                ]
                + (
                    ["--harness-port", str(self.options["harness_port"])]
                    if self.options.get("harness_port") is not None
                    else []
                ),
            )
            self.require_running()
            # The metadata-only connection consumes no RNG or inference.
            probe = RoboDojoPolicy(
                options=self.options,
                load_artifact=lambda ref: None,
                server_id=self.server_id,
            )
            try:
                process = self.process
                probe._connect(alive=lambda: service_is_running(process))
                self.require_running()
                expected = {
                    "max_batch": self.options["max_batch"],
                    "window_ms": self.options["window_ms"],
                    "max_pending": self.options["max_pending"],
                    "request_timeout_s": self.options["infer_timeout_s"],
                }
                if any(probe.metadata.get(key) != value for key, value in expected.items()):
                    raise ValueError("Shared policy batch settings differ from the recipe")
                service_id = probe.metadata.get("alphaapollo", {}).get("harness_service_id")
                if self.options.get("harness_port") is not None and (
                    not isinstance(service_id, str) or not service_id
                ):
                    raise ValueError("Shared policy did not expose its native harness service")
                self.harness_service_id = service_id
            finally:
                probe.close()
            (self.directory / "startup.json").write_text(
                json.dumps(
                    {
                        "server_id": self.server_id,
                        "harness_port": self.options.get("harness_port"),
                        "harness_service_id": self.harness_service_id,
                        "wall_seconds": time.monotonic() - started,
                    },
                    indent=2,
                )
                + "\n"
            )
        except BaseException:
            self.close()
            raise

    def close(self):
        self._processes.close()
        self.process = None
