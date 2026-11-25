"""Resolve the Pi files used by the Bio gateway launchers and offline workbench."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

NonEmpty = Annotated[str, Field(min_length=1, pattern=r"\S")]
NonNegative = Annotated[int, Field(ge=0, le=2**53 - 1)]
Positive = Annotated[NonNegative, Field(gt=0)]
_ENV_REFERENCE = re.compile(r"\$([A-Za-z_][A-Za-z_0-9]*)")
_PROVIDER_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_BASE_URL_ENV = "BIO_PI_BASE_URL"
_RUN_ID_ENV = "ALPHAAPOLLO_PI_RUN_ID"


class _ProfileConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class _Compaction(_ProfileConfig):
    enabled: bool
    reserveTokens: Positive
    keepRecentTokens: Positive


class _ProviderRetry(_ProfileConfig):
    timeoutMs: NonNegative | None = None
    maxRetries: NonNegative | None = None
    maxRetryDelayMs: NonNegative


class _Retry(_ProfileConfig):
    enabled: bool
    maxRetries: NonNegative
    baseDelayMs: NonNegative
    maxAgentDelayMs: NonNegative
    provider: _ProviderRetry


class _Settings(_ProfileConfig):
    compaction: _Compaction
    retry: _Retry
    httpIdleTimeoutMs: NonNegative


class _Sampling(_ProfileConfig):
    temperature: Annotated[float, Field(ge=0, le=2)] | None = None
    top_p: Annotated[float, Field(gt=0, le=1)] | None = None
    top_k: Annotated[int, Field(ge=-1, le=2**53 - 1)] | None = None
    seed: Annotated[int, Field(ge=-(2**53 - 1), le=2**53 - 1)] | None = None
    skip_special_tokens: bool | None = None


class _Compatibility(_ProfileConfig):
    supportsDeveloperRole: bool
    supportsReasoningEffort: bool
    thinkingFormat: Literal["qwen-chat-template", "qwen", "chat-template", "openai"]
    maxTokensField: Literal["max_tokens", "max_completion_tokens"]


class _Model(_ProfileConfig):
    id: NonEmpty
    reasoning: bool
    input: Annotated[list[Literal["text", "image"]], Field(min_length=1)]
    contextWindow: Positive
    maxTokens: Positive
    samplingParams: _Sampling
    compat: _Compatibility

    @model_validator(mode="after")
    def _within_context(self) -> _Model:
        if self.maxTokens > self.contextWindow:
            raise ValueError("maxTokens must fit within contextWindow")
        return self


class _Provider(_ProfileConfig):
    baseUrl: str
    api: Literal["openai-completions"]
    apiKey: str
    authHeader: bool
    headers: dict[str, str]
    models: Annotated[list[_Model], Field(min_length=1, max_length=1)]


class _Registry(_ProfileConfig):
    providers: Annotated[dict[str, _Provider], Field(min_length=1, max_length=1)]


@dataclass(frozen=True, slots=True)
class PiProfile:
    provider: str
    model_id: str
    api: str
    settings: dict[str, Any]
    models: dict[str, Any]

    @property
    def provenance(self) -> dict[str, Any]:
        provider = self.models["providers"][self.provider]
        return {
            "provider": self.provider,
            "model_id": self.model_id,
            "api": self.api,
            "base_url": provider["baseUrl"],
            "auth_header": provider["authHeader"],
            "header_names": sorted(provider["headers"]),
            "model": provider["models"][0],
            "settings": self.settings,
        }

    def stage(self, agent_dir: Path) -> Path:
        """Publish the selected settings where the headless Pi process reads them."""
        agent_dir.mkdir(mode=0o700)
        for name, config in (("settings.json", self.settings), ("models.json", self.models)):
            (agent_dir / name).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        return agent_dir


def _validate_endpoint(value: str) -> None:
    try:
        url = urlsplit(value)
        # Accessing port also rejects malformed values such as :not-a-port.
        _ = url.port
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or any(character.isspace() for character in value)
            or any(character in value for character in "?#\\")
        ):
            raise ValueError
    except ValueError:
        raise ValueError(
            "Pi baseUrl needs an HTTP(S) URL without credentials, query, or fragment"
        ) from None


def load_pi_profile(
    settings_path: Path,
    models_path: Path,
    model: str,
    *,
    environment: Mapping[str, str] | None = None,
) -> PiProfile:
    """Load the selected gateway profile. Resolve deployment inputs for execution."""
    try:
        settings = _Settings.model_validate_json(settings_path.read_text(encoding="utf-8"))
        registry = _Registry.model_validate_json(models_path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise ValueError(f"invalid Pi profile: {exc}") from None

    ((name, provider),) = registry.providers.items()
    (definition,) = provider.models
    if _PROVIDER_ID.fullmatch(name) is None or model != f"{name}/{definition.id}":
        raise ValueError("Pi provider and model must match the launcher model reference")
    compaction = settings.compaction
    if compaction.enabled and compaction.reserveTokens >= definition.contextWindow:
        raise ValueError("Pi compaction reserve must be smaller than the model context window")

    if environment is not None and not provider.baseUrl:
        provider.baseUrl = environment.get(_BASE_URL_ENV, "")
        if not provider.baseUrl:
            raise ValueError(f"set Pi baseUrl in models.json or supply {_BASE_URL_ENV}")
    if provider.baseUrl:
        _validate_endpoint(provider.baseUrl)

    key = _ENV_REFERENCE.fullmatch(provider.apiKey)
    if not key:
        raise ValueError("Pi apiKey must be a $NAME environment variable reference")
    needed = {key[1]}
    for header, value in provider.headers.items():
        reference = _ENV_REFERENCE.fullmatch(value)
        if value.startswith(("!", "$")) and reference is None:
            raise ValueError("Pi headers require literal values or $NAME environment references")
        if header.lower() in {"authorization", "cookie", "x-api-key"} and reference is None:
            raise ValueError("Pi credential headers must use $NAME environment variable references")
        if reference and reference[1] != _RUN_ID_ENV:
            needed.add(reference[1])
    if environment is not None:
        missing = sorted(name for name in needed if not environment.get(name, "").strip())
        if missing:
            raise ValueError(f"missing Pi environment variables: {', '.join(missing)}")

    return PiProfile(
        provider=name,
        model_id=definition.id,
        api=provider.api,
        settings=settings.model_dump(exclude_none=True),
        models=registry.model_dump(exclude_none=True),
    )
