"""Bounded model token counting with the registered local transport."""

import json
import urllib.request

from alphaapollo.reasoning.agents.model.local import validate_transport


class TokenMeter:
    """Count the selected server's rendered chat, not a character approximation."""

    def __init__(self, options):
        validate_transport(options["local_profile"], options)
        self.base = options["base_url"].rstrip("/").removesuffix("/v1")
        # Tokenization can wake a sleeping local model. Keep the request bounded
        # by the same admitted timeout as generation, rather than a 3-second load.
        self.timeout = min(60, float(options.get("timeout", 3)))

    def post(self, endpoint, body):
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                raise ValueError("Context counting refused a redirect")

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        request = urllib.request.Request(
            self.base + endpoint,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if len(request.data) > 256 * 1024:
            raise ValueError("Context counter request exceeds 256 KiB")
        with opener.open(request, timeout=self.timeout) as response:
            raw = response.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError("Context counter response exceeds its bound")
        return json.loads(raw)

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
