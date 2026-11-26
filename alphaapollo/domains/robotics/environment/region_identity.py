# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Fresh-context identification of measured regions from their close-up tiles.

A planner that reads small, turned objects inside a long, image-heavy context can
lock onto a first impression (a turned "1" read as "7") while the same model reads
the close-up correctly in a fresh request. This identifier sends only the close-up
sheet to an OpenAI-compatible chat endpoint and returns one short label per region
id. It is an opt-in perception condition: it adds one model call per measurement
and sees nothing the planner was not shown.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

_QUESTION = (
    "Each tile shows one object seen from above, labelled with its region id in the "
    "corner. For every tile, say what the object is in a few words; if it carries a "
    "symbol, letter or digit, give it exactly. Answer only with JSON: "
    '{"regions": [{"id": <int>, "label": "..."}]}'
)


@dataclass(frozen=True)
class RegionIdentifier:
    """Label region tiles with one bounded chat completion; never raises."""

    base_url: str
    model: str
    api_key_env: str
    timeout_s: float = 60.0
    max_tokens: int = 600

    @classmethod
    def from_options(cls, options: Mapping[str, Any]) -> RegionIdentifier:
        unknown = set(options) - {"base_url", "model", "api_key_env", "timeout_s"}
        if unknown:
            raise ValueError(f"unknown region_identification options: {sorted(unknown)}")
        values = {}
        for name in ("base_url", "model", "api_key_env"):
            value = options.get(name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"region_identification.{name} must be a non-empty string")
            values[name] = value.strip()
        timeout = options.get("timeout_s", 60.0)
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, int | float)
            or not 0 < timeout <= sys.float_info.max
        ):
            raise ValueError("region_identification.timeout_s must be positive and finite")
        return cls(timeout_s=float(timeout), **values)

    def __call__(self, sheet_png_base64: str) -> dict[int, str] | None:
        key = os.environ.get(self.api_key_env)
        if not key:
            return None
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            # A short perception answer; long reasoning here would only cost time.
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _QUESTION},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{sheet_png_base64}"},
                        },
                    ],
                }
            ],
        }
        request = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                reply = json.load(response)
            return parse_region_labels(reply["choices"][0]["message"]["content"] or "")
        except Exception:  # noqa: BLE001 - identification is advisory; feedback goes on
            return None


def parse_region_labels(text: str) -> dict[int, str] | None:
    """Extract ``{id: label}`` from a JSON answer, tolerating a code fence."""

    match = re.search(r"\{.*\}", text, re.S)
    if match is None:
        return None
    try:
        regions = json.loads(match.group(0)).get("regions")
    except (ValueError, AttributeError):
        return None
    if not isinstance(regions, list):
        return None
    labels = {}
    for item in regions:
        if not isinstance(item, Mapping):
            continue
        region_id, label = item.get("id"), item.get("label")
        if isinstance(region_id, int) and not isinstance(region_id, bool):
            if isinstance(label, str) and label.strip():
                labels[region_id] = label.strip()[:80]
    return labels or None
