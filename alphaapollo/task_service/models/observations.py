"""Non-waking model observations, bounded views and idle monitoring."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from alphaapollo.task_service.models.config import (
    TRANSITIONAL,
    port_open,
    properties,
)


class ModelObservations:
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
