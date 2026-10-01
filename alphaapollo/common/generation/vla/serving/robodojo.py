"""Fresh native Pi0.5 deployment per RoboDojo episode, independent of evaluation."""

from pathlib import Path

from alphaapollo.common.execution.robotics.backends.robodojo.contracts import ACTION_LAYOUT
from alphaapollo.common.execution.robotics.services import ManagedProcesses
from alphaapollo.common.generation.vla.adapters.robodojo_openpi import (
    RoboDojoOpenPIAdapter,
    connect_robodojo_policy,
)
from alphaapollo.common.generation.vla.openpi import _call_with_deadline


class RoboDojoPolicy:
    action_layout = ACTION_LAYOUT

    def __init__(self, *, options, load_artifact):
        self.options = options
        self._load = load_artifact
        self._processes = ManagedProcesses(shutdown_timeout_s=options["shutdown_timeout_s"])
        self._client = self._adapter = None
        self.metadata = None
        self._failed = False

    def start(self, directory):
        if self._client is not None or self._processes.active:
            raise RuntimeError("Previous policy episode must be closed before startup")
        self._failed = False
        self._processes.spawn(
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
        self._client = connect_robodojo_policy(
            host="127.0.0.1",
            port=self.options["port"],
            startup_timeout_s=self.options["startup_timeout_s"],
        )
        self.metadata = self._client.get_server_metadata()
        if self.metadata.get("policy_rng_seed") != 0:
            raise ValueError("RoboDojo requires a fresh seed-0 policy server")
        self._adapter = RoboDojoOpenPIAdapter(
            policy=self._client,
            load_artifact=self._load,
            checkpoint_sha256=self.options["checkpoint_sha256"],
        )

    def infer(self, *, observation, prompt):
        if self._adapter is None or self._failed:
            raise RuntimeError("RoboDojo policy is unavailable; acquire a fresh episode")
        try:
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

    def close(self):
        try:
            self.close_transport()
        finally:
            self._client = self._adapter = None
            self.metadata = None
            self._processes.close()
