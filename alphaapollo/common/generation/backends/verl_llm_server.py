# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pinned-verl LLM-server generation backend (Issue #185).

Directly reuses verl's own rollout server through a thin adapter -- it does not
copy or reimplement it. We hand verl's ``LLMServerClient`` prompt token ids and
get back a verl ``TokenOutput`` (token-in-token-out), then adapt it to the
neutral :class:`GenerationResponse`. This is the training-path source: the token
ids and logprobs are exactly what verl's trainer would see (verified on A100-1,
and the learning-side DataProto rebuilt from these matches native verl
byte-for-byte).

Reuse is scoped to the one-generation call only. The agent loop, multi-turn
masking, and ``DataProto`` assembly are NOT here (reasoning and learning own
those). The verl server/Ray/weight-sync lifecycle is owned outside Common: an
already-built client is injected. verl is imported lazily by whatever provides
that client, so importing this module never pulls in verl, Ray, or Torch.

``LLMServerClient.generate`` is async and returns one sequence per call, so this
backend awaits one call per request in order -- matching the one-request-one-
response contract. Scheduling/backpressure across requests is the owning
runtime's job (#185 non-goal), so it does not fan out concurrently.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from alphaapollo.common.generation.base import (
    POLICY_SOURCE_REMOTE_ENGINE,
    BackendCapabilities,
    GenerationBackend,
    GenerationError,
    GenerationRequest,
    GenerationResponse,
    Provenance,
    _verify_request_identities,
    verify_batch_identity,
)

_VERL_CAPABILITIES = BackendCapabilities(
    token_native=True,
    logprobs=True,
    tool_calls=False,
    policy_source=POLICY_SOURCE_REMOTE_ENGINE,
)


@runtime_checkable
class TokenOutputLike(Protocol):
    """The subset of verl ``TokenOutput`` this backend reads (structural)."""

    token_ids: Sequence[int]
    log_probs: Sequence[float] | None
    stop_reason: str | None


@runtime_checkable
class VerlTokenClient(Protocol):
    """verl ``LLMServerClient.generate`` -- async, prompt_ids in, TokenOutput out."""

    async def generate(
        self,
        request_id: str,
        *,
        prompt_ids: Sequence[int],
        sampling_params: Mapping[str, Any],
        **kwargs: Any,
    ) -> TokenOutputLike: ...


@runtime_checkable
class PromptTokenizer(Protocol):
    """Encode a prompt to ids and decode a response to text (a plain tokenizer)."""

    def apply_chat_template(
        self,
        conversation: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool,
        tokenize: bool,
    ) -> Sequence[int]: ...

    def decode(self, token_ids: Sequence[int]) -> str: ...


def _int_tuple(ids: Any, request_id: str) -> tuple[int, ...]:
    out: list[int] = []
    for i in ids:
        if isinstance(i, bool) or not isinstance(i, int):
            raise GenerationError(
                f"request {request_id!r}: token id {i!r} is not an integer; refusing to coerce"
            )
        out.append(i)
    return tuple(out)


def _float_tuple(values: Any, request_id: str) -> tuple[float, ...]:
    # Logprobs are engine facts too: reject bool/non-numeric/non-finite rather than
    # relabel them (float(True)==1.0 would silently fabricate a trainable signal).
    out: list[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise GenerationError(
                f"request {request_id!r}: logprob {v!r} is not a real number; refusing to coerce"
            )
        f = float(v)
        if not math.isfinite(f):
            raise GenerationError(f"request {request_id!r}: logprob {v!r} is not finite")
        out.append(f)
    return tuple(out)


class VerlLLMServerGenerationBackend(GenerationBackend):
    """Trainable generation backend over an injected verl ``LLMServerClient``."""

    def __init__(
        self,
        client: VerlTokenClient,
        tokenizer: PromptTokenizer,
        *,
        model_name: str,
        tokenizer_id: str,
        weights_version: str = "",
        tokenizer_fingerprint: str = "",
        chat_template_fingerprint: str = "",
        actor: str = "",
        extra_sampling: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(client, VerlTokenClient):
            raise TypeError("client must implement the VerlTokenClient protocol")
        if not isinstance(tokenizer, PromptTokenizer):
            raise TypeError("tokenizer must implement the PromptTokenizer protocol")
        if not model_name.strip() or not tokenizer_id.strip():
            raise ValueError("model_name and tokenizer_id must be non-empty")
        self._client = client
        self._tokenizer = tokenizer
        self._model_name = model_name
        self._tokenizer_id = tokenizer_id
        self._weights_version = weights_version
        self._tokenizer_fingerprint = tokenizer_fingerprint
        self._chat_template_fingerprint = chat_template_fingerprint
        self._actor = actor
        self._extra_sampling = dict(extra_sampling or {})

    @property
    def capabilities(self) -> BackendCapabilities:
        return _VERL_CAPABILITIES

    def _generate_batch(self, requests: Sequence[GenerationRequest]) -> list[GenerationResponse]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.agenerate_batch(requests))
        raise GenerationError(
            "generate_batch() cannot run inside an active event loop; await agenerate_batch()"
        )

    async def agenerate_batch(
        self, requests: Sequence[GenerationRequest]
    ) -> list[GenerationResponse]:
        """Async: one verl generate per request, sequentially.

        Sequential on purpose: scheduling/backpressure is the owning runtime's
        job (#185 non-goal), so this layer does not fan out with gather.
        """
        requests = list(requests)
        # Pre-flight: reject duplicate identities BEFORE spending any generation,
        # matching the sync path so an awaited batch cannot burn inference on an
        # invalid batch (and never reaches LLMServerClient.generate for a dup).
        _verify_request_identities(requests)
        results: list[GenerationResponse] = []
        for request in requests:
            results.append(await self._one(request))
        # Same identity guarantee as the sync path: a caller awaiting this method
        # directly cannot obtain an unverified batch.
        verify_batch_identity(requests, results)
        return results

    async def _one(self, request: GenerationRequest) -> GenerationResponse:
        if request.tools:
            raise GenerationError(
                f"request {request.request_id!r}: VerlLLMServerGenerationBackend does not parse "
                "tool calls; expose tools through the Environment parser layer"
            )
        prompt_ids = self._encode_prompt(request)
        sampling_params: dict[str, Any] = {
            "temperature": request.sampling.temperature,
            "top_p": request.sampling.top_p,
            "max_tokens": request.sampling.max_tokens,
        }
        sampling_params.update(self._extra_sampling)
        sampling_params["logprobs"] = True

        # The outer request_id is verl's sticky-session / load-balancer key: keeping
        # it stable across a trajectory's turns keeps them on the same replica and
        # preserves the server's prefix cache. Honour an explicit routing_key, else
        # fall back to the request's own id (never a fresh per-call UUID).
        transport_id = request.routing_key or request.request_id
        output = await self._client.generate(
            request_id=transport_id,
            prompt_ids=list(prompt_ids),
            sampling_params=sampling_params,
        )
        log_probs = getattr(output, "log_probs", None)
        if log_probs is None:
            raise GenerationError(
                f"request {request.request_id!r}: verl TokenOutput carried no log_probs; "
                "request sampling_params['logprobs']=True so the span is trainable"
            )
        response_ids = _int_tuple(output.token_ids, request.request_id)
        content = self._tokenizer.decode(list(response_ids))
        if not isinstance(content, str):
            raise GenerationError(
                f"request {request.request_id!r}: tokenizer.decode did not return text"
            )

        return GenerationResponse(
            request_id=request.request_id,
            group_id=request.group_id,
            sample_id=request.sample_id,
            content=content,
            finish_reason=getattr(output, "stop_reason", None),
            backend_metadata={"engine": "verl_llm_server", "model": self._model_name},
            prompt_token_ids=prompt_ids,
            response_token_ids=response_ids,
            response_logprobs=_float_tuple(log_probs, request.request_id),
            provenance=Provenance(
                policy_model=self._model_name,
                tokenizer_id=self._tokenizer_id,
                weights_version=self._weights_version,
                tokenizer_fingerprint=self._tokenizer_fingerprint,
                chat_template_fingerprint=self._chat_template_fingerprint,
                actor=self._actor,
            ),
        )

    def _encode_prompt(self, request: GenerationRequest) -> tuple[int, ...]:
        ids = self._tokenizer.apply_chat_template(
            list(request.messages), add_generation_prompt=True, tokenize=True
        )
        if isinstance(ids, (str, bytes)) or not isinstance(ids, Sequence) or not ids:
            raise GenerationError(
                f"request {request.request_id!r}: tokenizer returned an empty prompt encoding"
            )
        return _int_tuple(ids, request.request_id)


async def create_verl_generation_backend(
    config: Any,
    tokenizer: PromptTokenizer,
    *,
    model_name: str,
    tokenizer_id: str,
    weights_version: str = "",
    tokenizer_fingerprint: str = "",
    chat_template_fingerprint: str = "",
    actor: str = "",
    extra_sampling: Mapping[str, Any] | None = None,
) -> VerlLLMServerGenerationBackend:
    """Bring up verl's official LLM server and wrap its client as a backend.

    Production-wiring convenience so a caller (Workflow / Learning entrypoint) does
    not import verl itself: the verl import is lazy and lives here. The server /
    Ray / weight-sync lifecycle is verl's own -- this reuses verl's
    ``LLMServerManager`` rather than reimplementing it (#185 non-goal) -- so the
    manager stays alive for the process. For tests, or an externally managed /
    already-running client, construct :class:`VerlLLMServerGenerationBackend`
    directly with an injected client (the injected-client seam is unchanged).

    ``config`` is passed through verbatim to ``LLMServerManager.create``; its
    shape is verl's, not Common's.
    """
    from verl.workers.rollout.llm_server import LLMServerManager  # lazy: no verl at import

    manager = await LLMServerManager.create(config)
    client = manager.get_client()
    return VerlLLMServerGenerationBackend(
        client,
        tokenizer,
        model_name=model_name,
        tokenizer_id=tokenizer_id,
        weights_version=weights_version,
        tokenizer_fingerprint=tokenizer_fingerprint,
        chat_template_fingerprint=chat_template_fingerprint,
        actor=actor,
        extra_sampling=extra_sampling,
    )


# The *Like / *Client / *Tokenizer Protocols above are internal typing helpers for
# the injected-client seam -- they describe the shape this backend reads, not a new
# public verl abstraction. Only the backend and the factory are the public surface.
__all__ = [
    "VerlLLMServerGenerationBackend",
    "create_verl_generation_backend",
]
