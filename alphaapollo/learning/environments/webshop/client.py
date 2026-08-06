"""Small JSON/HTTP client for an isolated WebShop environment service."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from alphaapollo.learning.environments.config_utils import finite_float

Transport = Callable[[str, str, dict[str, Any] | None], dict[str, Any]]


class WebShopClient:
    """Own one remote WebShop session.

    The server runs in WebShop's Python environment; AlphaApollo only sees a
    stable JSON protocol and therefore avoids WebShop's legacy dependency pins.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        timeout: float = 60.0,
        transport: Transport | None = None,
    ):
        self.endpoint = endpoint.rstrip("/")
        if not self.endpoint:
            raise ValueError("WebShop endpoint must not be empty")
        self.timeout = finite_float(
            timeout,
            name="env.webshop.timeout",
            minimum=0.0,
            exclusive_minimum=True,
        )
        self.session_id: str | None = None
        self._transport = transport or self._http_request

    def _http_request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None,
    ) -> dict[str, Any]:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(
            f"{self.endpoint}{path}",
            data=body,
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            method=method,
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw_body = response.read()
                decoded = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"WebShop service returned HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"WebShop service unavailable at {self.endpoint}: {exc}") from exc
        if not isinstance(decoded, dict):
            raise TypeError(f"WebShop service must return a JSON object, got {type(decoded)!r}")
        return decoded

    def reset(
        self,
        *,
        goal_idx: int | None,
        seed: int,
        split: str,
    ) -> tuple[str, dict[str, Any]]:
        if self.session_id is not None:
            self.close()
        payload: dict[str, Any] = {"seed": seed, "split": split}
        if goal_idx is not None:
            payload["goal_idx"] = int(goal_idx)
        response = self._transport("POST", "/sessions", payload)
        session_id = response.get("session_id")
        if not session_id:
            raise ValueError("WebShop reset response is missing session_id")
        self.session_id = str(session_id)
        return self._decode_observation(response)

    def step(self, action: str) -> tuple[str, float, bool, dict[str, Any]]:
        if self.session_id is None:
            raise RuntimeError("WebShop client must be reset before step")
        session = quote(self.session_id, safe="")
        response = self._transport(
            "POST",
            f"/sessions/{session}/step",
            {"action": action},
        )
        observation, info = self._decode_observation(response)
        reward = float(response.get("reward", 0.0))
        done = bool(response.get("done", False))
        return observation, reward, done, info

    @staticmethod
    def _decode_observation(response: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if "observation" not in response:
            raise ValueError("WebShop response is missing observation")
        info = dict(response.get("info") or {})
        for key in ("available_actions", "task", "task_score", "won", "goal_idx"):
            if key in response:
                info[key] = response[key]
        return str(response["observation"]), info

    def close(self):
        if self.session_id is None:
            return
        session = quote(self.session_id, safe="")
        try:
            self._transport("DELETE", f"/sessions/{session}", None)
        finally:
            self.session_id = None
