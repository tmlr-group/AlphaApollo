"""Explicit native Diana Direct settings; no changes to shared defaults."""

import math

SYSTEM = "Implement the requested GPU kernel. Return only one complete Python source file."


def validate(config):
    for field in ("seed", "rounds", "context_limit", "top_k"):
        value = config[field]
        if type(value) is not int or value < (0 if field == "seed" else 1):
            raise ValueError(f"Invalid {field}")
    for field in ("temperature", "top_p"):
        value = config[field]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"Invalid {field}")
    if config["temperature"] < 0 or not 0 < config["top_p"] <= 1:
        raise ValueError("Invalid sampling range")
    for field in ("model", "api_base", "run_id"):
        if not isinstance(config[field], str) or not config[field].strip():
            raise ValueError(f"Missing {field}")
    if config.get("api_key", "keyless") != "keyless":
        raise ValueError("Use a credential-free relay; do not put secrets in run configs")
    if config["thinking"] not in ("none", "minimal", "low", "medium", "high"):
        raise ValueError("Unsupported thinking setting")
    return config


def native_config(config, prompt_tokens):
    validate(config)
    if type(prompt_tokens) is not int or prompt_tokens <= 0:
        raise ValueError("Authoritative prompt token count required")
    remaining = config["context_limit"] - prompt_tokens
    if remaining <= 0:
        raise ValueError("Context exhausted; history is not silently truncated")
    return {
        "model": config["model"],
        "api_base": config["api_base"],
        "api_key": "keyless",
        "temperature": config["temperature"],
        "top_p": config["top_p"],
        "max_tokens": remaining,
        "request_timeout": None,
        "stream_total_timeout": None,
        "max_retries": 0,
        "stream": True,
        "capture_logprobs": False,
        "system_prompt": config.get("system", SYSTEM),
        "extra_body": {
            "seed": config["seed"],
            "top_k": config["top_k"],
            "reasoning_effort": config["thinking"],
        },
    }
