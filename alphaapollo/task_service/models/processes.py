"""Owned llama.cpp process launch, operation and cleanup."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from alphaapollo.reasoning.agents.model.local import file_sha256
from alphaapollo.task_service.models.config import (
    backend_environment,
    port_open,
)
from alphaapollo.task_service.storage import atomic_json


class ModelProcesses:
    def _stop(self, entry):
        process = entry["process"]
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            entry["process"] = None
        entry["confirmed"] = None

    def _argv(self, entry):
        spec, settings = entry["spec"], entry["settings"]
        sampling = spec["sampling"]
        return [
            str(entry["executable"]),
            "--model",
            spec["artifact_path"],
            "--alias",
            spec["model"],
            "--host",
            "127.0.0.1",
            "--port",
            str(spec["port"]),
            "--ctx-size",
            str(spec["context"]),
            "--parallel",
            "1",
            "--n-gpu-layers",
            str(entry["gpu_layers"]),
            "--threads",
            str(entry["threads"]),
            "--jinja",
            "--reasoning",
            "off",
            "--temp",
            str(sampling.get("temperature", 0)),
            "--top-p",
            str(sampling.get("top_p", 1)),
            "--top-k",
            "20",
            "--min-p",
            "0",
            "--presence-penalty",
            "1.5",
            "--predict",
            str(sampling["max_tokens"]),
            "--seed",
            str(sampling.get("seed", 0)),
            "--timeout",
            str(int(spec["timeout"])),
            "--cache-ram",
            str(settings["cache_mib"]),
            "--sleep-idle-seconds",
            str(settings["idle_seconds"] or -1),
            "--no-context-shift",
            "--offline",
            "--no-webui",
            "--verbosity",
            "4",
        ]

    def _operate(self, entry, action, wake=False):
        try:
            if action != "unload":
                self._verify_manifest(entry)
            if wake:
                # The pinned backend wakes for /tokenize; this is an empty
                # tokenization request, not a fake answer or generation probe.
                from alphaapollo.task_service.models.tokens import TokenMeter

                options = entry["profiles"][0]["runtimes"]["solver"]["options"]["backend"][
                    "options"
                ]
                meter = TokenMeter(options, cancelled=self.closed.is_set)
                result = meter.post(
                    "/tokenize", {"content": "", "add_special": False, "with_pieces": False}
                )
                if not isinstance(result, dict) or result.get("tokens") != []:
                    raise ValueError("Backend returned an invalid wake response.")
                with self.lock:
                    self._observe(entry)
                    if entry["state"] != "loaded":
                        raise ValueError("Backend did not confirm that the model loaded.")
                return
            self._stop(entry)
            if action != "unload" and not self.closed.is_set():
                if port_open(entry["spec"]["port"]):
                    raise ValueError(
                        "Port is already in use by another service; it was left untouched."
                    )
                if (
                    file_sha256(Path(entry["spec"]["artifact_path"]))
                    != entry["spec"]["artifact"]["sha256"]
                ):
                    raise ValueError("Model checksum differs from its profile; loading refused.")
                if file_sha256(entry["executable"]) != entry["backend_sha256"]:
                    raise ValueError(
                        "Backend executable changed; restart Workbench to revalidate it."
                    )
                argv = self._argv(entry)
                with self.lock:
                    # Hashing may outlive shutdown's bounded join. Never launch
                    # after the owner has closed, or race process assignment.
                    if self.closed.is_set():
                        entry["state"] = "unloaded"
                        return
                    with (entry["folder"] / "server.log").open("ab") as log:
                        os.chmod(log.name, 0o600)
                        entry["process"] = subprocess.Popen(
                            argv,
                            stdin=subprocess.DEVNULL,
                            stdout=log,
                            stderr=log,
                            cwd=entry["folder"],
                            start_new_session=True,
                            env=backend_environment(),
                        )
                atomic_json(
                    entry["folder"] / "launch.json",
                    {
                        "pid": entry["process"].pid,
                        "started_at": time.time(),
                        "argv": argv,
                        "manifest_sha256": file_sha256(entry["manifest"]),
                    },
                )
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline and not self.closed.wait(0.2):
                    with self.lock:
                        self._observe(entry)
                        if entry["state"] in {"loaded", "sleeping"}:
                            return
                        if entry["process"] is None:
                            raise ValueError(
                                "Model server exited during loading; inspect its local server.log."
                            )
                        entry["state"] = "loading"
                raise ValueError("Model loading timed out or Workbench is stopping.")
            with self.lock:
                entry["state"] = "unloaded"
        except Exception as exc:
            with self.lock:
                try:
                    self._stop(entry)
                except (OSError, subprocess.TimeoutExpired):
                    entry["state"] = "unavailable"
                    entry["error"] = (
                        "Backend cleanup is unconfirmed; inspect the owned process before retrying."
                    )
                    return
                entry["state"] = "unloaded"
                entry["error"] = (
                    str(exc)
                    if isinstance(exc, ValueError)
                    else "Model operation failed; inspect the local backend log."
                )

    def shutdown(self):
        self.closed.set()
        if self.monitor:
            self.monitor.join(timeout=3)
        failure = None
        for entry in self.entries.values():
            operation = entry["operation"]
            if operation:
                operation.join(timeout=20)
            with self.lock:
                try:
                    self._stop(entry)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    if failure is None:
                        failure = exc
                else:
                    entry["state"] = "unloaded"
        if failure is not None:
            raise failure
