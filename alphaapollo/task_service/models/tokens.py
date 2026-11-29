"""Bounded model token counting with the registered local transport."""

import time

from alphaapollo.reasoning.agents.model._local_probe import request as _probe
from alphaapollo.reasoning.agents.model.local import validate_transport
from alphaapollo.tool_execution.control import StopRequested


class TokenMeter:
    """Count the selected server's rendered chat, not a character approximation."""

    def __init__(self, options, *, cancelled=None):
        validate_transport(options["local_profile"], options)
        self.profile = options["local_profile"]
        self.cancelled = cancelled
        self.base = options["base_url"].rstrip("/").removesuffix("/v1")
        # Tokenization can wake a sleeping local model. Keep the request bounded
        # by the same admitted timeout as generation, rather than a 3-second load.
        self.timeout = min(60, float(options.get("timeout", 3)))

    def post(self, endpoint, body):
        timeout = self.timeout
        if self.profile.get("dispatch_deadline") is not None:
            timeout = min(timeout, self.profile["dispatch_deadline"] - time.monotonic())
        if timeout <= 0:
            raise TimeoutError("Context counting exhausted the task deadline")
        try:
            return _probe(
                self.base + endpoint, body=body, timeout=timeout, cancelled=self.cancelled
            )
        except InterruptedError as exc:
            if self.cancelled is not None and self.cancelled():
                raise StopRequested("Stop requested during context counting") from exc
            raise

    def count(self, messages, tools, sampling, options):
        payload = {
            "messages": list(messages),
            "model": options["model"],
            "max_tokens": sampling.max_tokens,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            **options["provider_options"],
        }
        if tools:
            payload["tools"] = list(tools)
            if options["tool_choice"] is not None:
                payload["tool_choice"] = options["tool_choice"]
        tokens = self.post("/v1/chat/completions/input_tokens", payload).get("input_tokens")
        if type(tokens) is not int or tokens < 1:
            raise ValueError("Server token count is unavailable")
        return tokens
