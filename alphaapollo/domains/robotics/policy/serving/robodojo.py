"""Recipe-scoped Pi0.5 deployment: owned per episode, or one shared external service."""

import json
import socket
from pathlib import Path

from alphadiana.data_preprocess.robotics.protocols.robodojo_contracts import ACTION_LAYOUT

from alphaapollo.domains.robotics.policy.adapters.robodojo_openpi import (
    ROBODOJO_OWNED_IMPLEMENTATION,
    ROBODOJO_SHARED_IMPLEMENTATION,
    RoboDojoOpenPIAdapter,
    connect_robodojo_policy,
)
from alphaapollo.domains.robotics.policy.openpi import _call_with_deadline
from alphaapollo.domains.robotics.runtime.services import ManagedProcesses


class RoboDojoPolicy:
    action_layout = ACTION_LAYOUT

    def __init__(self, *, options, load_artifact):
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
        if self.external:
            return
        if self._process is None or self._process.poll() is not None:
            self._failed = True
            raise RuntimeError("Owned RoboDojo policy process exited; refusing another service")

    def _write_identity(self, directory):
        (Path(directory) / "policy-identity.json").write_text(
            json.dumps(self.metadata, indent=2) + "\n"
        )

    def start(self, directory):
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

    def _connect(self):
        self._client = connect_robodojo_policy(
            host="127.0.0.1",
            port=self.options["port"],
            startup_timeout_s=self.options["startup_timeout_s"],
        )
        self._require_running()
        self.metadata = self._client.get_server_metadata()
        if self.metadata.get("policy_rng_seed") != 0:
            raise ValueError("RoboDojo requires a fresh seed-0 policy server")
        self._adapter = RoboDojoOpenPIAdapter(
            policy=self._client,
            load_artifact=self._load,
            checkpoint_sha256=self.options["checkpoint_sha256"],
            implementation=ROBODOJO_OWNED_IMPLEMENTATION,
        )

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
            if metadata.get("implementation") != ROBODOJO_SHARED_IMPLEMENTATION:
                raise ValueError("External RoboDojo policy must be the shared harness service")
            if metadata.get("checkpoint_sha256") != self.options["checkpoint_sha256"]:
                raise ValueError("Shared RoboDojo policy serves a different checkpoint")
            if type(metadata.get("max_batch")) is not int or metadata["max_batch"] < 2:
                raise ValueError("Shared RoboDojo policy must run with max_batch >= 2")
            if metadata.get("policy_rng_seed") != 0:
                raise ValueError("RoboDojo requires a fresh seed-0 policy session")
            session = metadata.get("session_id")
            if not isinstance(session, str) or not session:
                raise ValueError("Shared RoboDojo policy did not assign a session")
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
            return _call_with_deadline(
                lambda: self._adapter.infer(observation=observation, prompt=prompt),
                self.options["infer_timeout_s"],
                "RoboDojo policy inference",
            )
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
