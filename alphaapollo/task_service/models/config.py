"""Registered local model options and non-waking endpoint probes."""

from __future__ import annotations

import json
import os
import socket
import urllib.request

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
