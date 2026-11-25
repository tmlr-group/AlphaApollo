"""Explicit experiment-only provider fields missing from Diana runtime_settings."""


def prepare(body, path, sampling, allowed_seeds=(0,)):
    if body.get("model") != "qwen3.8-27b-fp8" or not isinstance(body.get("messages"), list):
        raise ValueError("Unexpected model or messages")
    if path == "/tokenize":
        return body
    if path != "/v1/chat/completions":
        raise ValueError("Unexpected provider path")
    sent = dict(body)
    for key, value in sampling.items():
        if key not in ("top_k", "reasoning_effort"):
            raise ValueError("Unsupported transport sampling field")
        if key in sent and sent[key] != value:
            raise ValueError("Conflicting transport sampling field")
        sent[key] = value
    if not (
        1 <= sent.get("max_tokens", sent.get("max_completion_tokens", 0)) <= 131072
        and type(sent.get("seed")) is int
        and sent["seed"] in allowed_seeds
        and sent.get("temperature") == 1
        and sent.get("top_p") == 0.95
        and sent.get("top_k") == 20
        and sent.get("reasoning_effort") == "medium"
        and sent.get("chat_template_kwargs", {}).get("enable_thinking") is True
        and sent["chat_template_kwargs"].get("reasoning_effort") == "medium"
    ):
        raise ValueError("Request does not match the frozen experiment settings")
    return sent
