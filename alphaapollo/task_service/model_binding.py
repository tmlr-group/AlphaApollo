"""Opt-in ownership of registered llama.cpp processes, never generation adapters.

Only operator registry files may name executables, weights or endpoints. Browser
actions select an ID and bounded settings. Immutable serving manifests describe
configuration; separate receipts describe individual processes and observations.
"""

from __future__ import annotations

import copy
import json
import os
import re
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from alphaapollo.reasoning.agents.model.local import file_sha256
from alphaapollo.task_service.storage import atomic_json, read_json
from alphaapollo.task_service.tasks.recovery import digest

LIMITS = {"cache_mib": (0, 2048), "idle_seconds": (0, 3600)}
DEFAULTS = {"cache_mib": 512, "idle_seconds": 300}
TRANSITIONAL = {"loading", "unloading"}


def backend_environment():
    # Inherited LLAMA_ARG_* options can change weights/templates or log prompts.
    # Only basic process locale/path variables accompany the explicit argv.
    return {
        key: os.environ[key]
        for key in ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL")
        if key in os.environ
    }


def validate_settings(value):
    if not isinstance(value, dict) or set(value) != set(LIMITS):
        raise ValueError("Settings require cache_mib and idle_seconds only.")
    for key, (low, high) in LIMITS.items():
        if type(value[key]) is not int or not low <= value[key] <= high:
            raise ValueError(f"{key} must be an integer between {low} and {high}.")
    if 0 < value["idle_seconds"] < 5:
        raise ValueError("idle_seconds must be 0 (disabled) or at least 5 seconds.")
    return dict(value)


def properties(endpoint):
    """/props is explicitly non-waking in the supported llama.cpp server."""

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open(endpoint + "/props", timeout=1) as response:
        raw = response.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("Model status exceeds the response limit.")
    result = json.loads(raw)
    if not isinstance(result, dict) or type(result.get("is_sleeping")) is not bool:
        raise ValueError("Backend does not report a supported sleep state.")
    return result


def port_open(port):
    with socket.socket() as connection:
        connection.settimeout(0.2)
        return connection.connect_ex(("127.0.0.1", port)) == 0


class LocalModels:
    """One registry, one owner. Persisted PIDs never confer process ownership."""

    def __init__(self, definitions, state):
        self.root = state / ".models"
        self.entries = {}
        self.lock = threading.RLock()
        self.closed = threading.Event()
        self.monitor = None
        if not isinstance(definitions, list):
            raise ValueError("registry models must be a list")
        for definition in definitions:
            allowed = {"id", "name", "executable", "threads", "gpu_layers", "settings"}
            if not isinstance(definition, dict) or set(definition) - allowed:
                raise ValueError("Unsupported managed model registry fields.")
            mid = definition.get("id")
            if not isinstance(mid, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", mid):
                raise ValueError("Managed model ID must be a safe identifier.")
            if mid in self.entries:
                raise ValueError("Managed model IDs must be unique.")
            executable = Path(definition["executable"]).resolve(strict=True)
            if not executable.is_file() or not os.access(executable, os.X_OK):
                raise ValueError("Managed backend must be an executable file.")
            for key, default, maximum in (("threads", 4, 32), ("gpu_layers", 99, 999)):
                value = definition.get(key, default)
                if (
                    type(value) is not int
                    or not 0 <= value <= maximum
                    or (key == "threads" and not value)
                ):
                    raise ValueError(f"Invalid managed backend {key}.")
            settings = validate_settings(definition.get("settings", DEFAULTS))
            self.root.mkdir(mode=0o700, exist_ok=True)
            folder = self.root / mid
            folder.mkdir(mode=0o700, exist_ok=True)
            if (folder / "settings.json").exists():
                settings = validate_settings(read_json(folder, "settings.json"))
            self.entries[mid] = {
                "id": mid,
                "name": str(definition.get("name", mid))[:120],
                "executable": executable,
                "threads": definition.get("threads", 4),
                "gpu_layers": definition.get("gpu_layers", 99),
                "settings": settings,
                "folder": folder,
                "process": None,
                "operation": None,
                "state": "unloaded",
                "error": None,
                "confirmed": None,
                "profiles": [],
                "spec": None,
            }

    def bind(self, mid, recipe):
        if mid not in self.entries:
            raise ValueError("Profile names an unregistered managed model.")
        entry = self.entries[mid]
        runtime = recipe["runtimes"]["solver"]["options"]
        backend = runtime["backend"]["options"]
        local = backend["local_profile"]
        url = urlsplit(backend["base_url"])
        if (
            url.scheme != "http"
            or url.hostname != "127.0.0.1"
            or not url.port
            or url.username
            or url.password
            or url.query
            or url.fragment
            or url.path != "/v1"
        ):
            raise ValueError("Managed models require http://127.0.0.1:<port>/v1.")
        if local.get("backend") != "llama.cpp":
            raise ValueError("Managed models support llama.cpp profiles only.")
        spec = {
            "artifact": local["artifact"],
            "artifact_path": local["artifact_path"],
            "model": local["served_model"],
            "context": local["context_tokens"],
            "port": url.port,
            "sampling": runtime["sampling"],
            "timeout": backend["timeout"],
        }
        if entry["spec"] is not None and entry["spec"] != spec:
            raise ValueError(
                "Profiles sharing a managed model must agree on its serving configuration."
            )
        if any(
            other["spec"] and other["spec"]["port"] == url.port and other is not entry
            for other in self.entries.values()
        ):
            raise ValueError("Managed models require distinct loopback ports.")
        entry["spec"] = copy.deepcopy(spec)
        entry["endpoint"] = f"http://127.0.0.1:{url.port}"
        if "backend_version" not in entry:
            version = subprocess.run(
                [str(entry["executable"]), "--version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
                env=backend_environment(),
            )
            entry["backend_version"] = (version.stdout + version.stderr).strip()[:2000]
            build = re.search(r"build (\d+), commit ([a-f0-9]+)", entry["backend_version"])
            entry["build_info"] = f"b{build[1]}-{build[2]}" if build else None
            help_text = subprocess.run(
                [str(entry["executable"]), "--help"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
                env=backend_environment(),
            ).stdout
            if not all(
                flag in help_text for flag in ("--cache-ram", "--sleep-idle-seconds", "--reasoning")
            ):
                raise ValueError(
                    "Backend lacks cache/sleep/reasoning controls; "
                    "use the documented llama.cpp build."
                )
            entry["backend_sha256"] = file_sha256(entry["executable"])
        entry["profiles"].append(recipe)
        self._manifest(entry)

    def _manifest(self, entry):
        spec = entry["spec"]
        value = {
            "version": 1,
            "kind": "managed_serving_configuration",
            "backend_version": entry["backend_version"],
            "backend_sha256": entry["backend_sha256"],
            "artifact": spec["artifact"],
            "serving": {
                "parallel": 1,
                "ctx_size": spec["context"],
                "predict": spec["sampling"]["max_tokens"],
                "threads": entry["threads"],
                "n_gpu_layers_requested": entry["gpu_layers"],
                "jinja": True,
                "reasoning": "off",
                "cache_ram_mib": entry["settings"]["cache_mib"],
                "sleep_idle_seconds": entry["settings"]["idle_seconds"] or -1,
            },
        }
        path = entry["folder"] / ("serving-" + digest(value) + ".json")
        if not path.exists():
            atomic_json(path, value)
        elif read_json(path.parent, path.name) != value:
            raise ValueError("Managed serving manifest has changed; restore its verified contents.")
        entry["manifest"] = path
        entry["manifest_sha256"] = file_sha256(path)
        for recipe in entry["profiles"]:
            recipe["runtimes"]["solver"]["options"]["backend"]["options"]["local_profile"][
                "server_manifest"
            ] = str(path)

    @staticmethod
    def _verify_manifest(entry):
        if file_sha256(entry["manifest"]) != entry["manifest_sha256"]:
            raise ValueError("Managed serving manifest changed; generation/loading refused.")

    def start_monitor(self):
        if any(entry["spec"] is None for entry in self.entries.values()):
            raise ValueError("Every registered model must be linked to at least one profile.")
        if self.entries:
            self.monitor = threading.Thread(target=self._monitor, daemon=True)
            self.monitor.start()

    def _monitor(self):
        while not self.closed.wait(2):
            for entry in self.entries.values():
                with self.lock:
                    if entry["state"] not in TRANSITIONAL:
                        self._observe(entry)

    def _observe(self, entry):
        process = entry["process"]
        if process is None or process.poll() is not None:
            if process is not None:
                entry["error"] = f"Owned backend exited (code {process.returncode}); load to retry."
                entry["process"] = None
            entry["state"] = "external" if port_open(entry["spec"]["port"]) else "unloaded"
            entry["confirmed"] = None
            return
        try:
            props = properties(entry["endpoint"])
            if entry["build_info"] and props.get("build_info") != entry["build_info"]:
                raise ValueError("Backend build differs from its verified executable.")
            if (
                props.get("model_alias") != entry["spec"]["model"]
                or Path(props.get("model_path", "")).resolve()
                != Path(entry["spec"]["artifact_path"]).resolve()
            ):
                raise ValueError("Backend reports a different model file.")
            if (
                props.get("total_slots") != 1
                or props.get("default_generation_settings", {}).get("n_ctx")
                != entry["spec"]["context"]
            ):
                raise ValueError("Backend context or slot count differs from the profile.")
            entry["state"] = "sleeping" if props["is_sleeping"] else "loaded"
            entry["confirmed"] = {
                "is_sleeping": props["is_sleeping"],
                "context_tokens": entry["spec"]["context"],
                "parallel": 1,
                "build_info": props.get("build_info"),
                "observed_at": time.time(),
            }
            entry["error"] = None
        except (OSError, ValueError, TypeError, AttributeError):
            entry["state"] = "unavailable"
            entry["confirmed"] = None
            entry["error"] = (
                "Owned backend status is unavailable or mismatched; inspect its local server.log."
            )

    def inventory(self):
        with self.lock:
            return [self._view(entry) for entry in self.entries.values()]

    def _view(self, entry):
        return {
            "id": entry["id"],
            "name": entry["name"],
            "state": entry["state"],
            "model": entry["spec"]["model"],
            "quantization": entry["spec"]["artifact"]["quantization"],
            "settings": dict(entry["settings"]),
            "confirmed": entry["confirmed"],
            "error": entry["error"],
            "owned": entry["process"] is not None,
            "context_tokens": entry["spec"]["context"],
            "parallel": 1,
            "manifest_sha256": entry["manifest_sha256"],
        }

    def admit(self, mid):
        with self.lock:
            entry = self.entries[mid]
            self._verify_manifest(entry)
            if entry["state"] in TRANSITIONAL:
                raise ValueError("Model is changing state; wait until it is loaded or sleeping.")
            self._observe(entry)
            if entry["state"] not in {"loaded", "sleeping"}:
                raise ValueError("Open Local models and load this model before sending a message.")
            return {
                **self._view(entry),
                "pid": entry["process"].pid,
                "serving_manifest": str(entry["manifest"]),
            }

    def action(self, mid, action, body):
        with self.lock:
            if mid not in self.entries:
                raise ValueError("Select a registered local model.")
            entry = self.entries[mid]
            if self.closed.is_set() or entry["state"] in TRANSITIONAL:
                raise ValueError("Model operation is already in progress; wait for it to settle.")
            if action not in {"load", "unload", "settings"}:
                raise ValueError("Unsupported model action.")
            chosen = validate_settings(body) if action == "settings" else None
            if chosen is None and body != {}:
                raise ValueError("Load and unload require an empty object.")
            self._observe(entry)
            if entry["state"] == "external":
                raise ValueError(
                    "This port belongs to an external service; "
                    "Apollo will not stop or reconfigure it."
                )
            if chosen is not None:
                previous = entry["settings"]
                entry["settings"] = chosen
                try:
                    self._manifest(entry)
                    atomic_json(entry["folder"] / "settings.json", chosen)
                except Exception:
                    entry["settings"] = previous
                    self._manifest(entry)
                    raise
            restart = action == "settings" and entry["process"] is not None
            if (
                (action == "unload" and entry["process"] is None)
                or (action == "settings" and not restart)
                or (action == "load" and entry["state"] == "loaded")
            ):
                return self._view(entry)
            wake = action == "load" and entry["state"] == "sleeping"
            entry["state"] = "unloading" if action == "unload" else "loading"
            entry["error"] = None
            operation = threading.Thread(
                target=self._operate, args=(entry, action, wake), daemon=True
            )
            entry["operation"] = operation
            operation.start()
            return self._view(entry)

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
                from alphaapollo.task_service.conversation_context import TokenMeter

                options = entry["profiles"][0]["runtimes"]["solver"]["options"]["backend"][
                    "options"
                ]
                meter = TokenMeter(options)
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
