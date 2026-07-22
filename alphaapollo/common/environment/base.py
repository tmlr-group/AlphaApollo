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

"""Minimal environment contract shared by AlphaApollo product lines.

The interface is extracted from the byte-equivalent training and evolving
environment bases in AlphaApollo v2 (commit ``cb17ca2``). Those interfaces were
adapted from the SkyRL Gym-style environment contract.

This module intentionally contains no manager, batching, reward, prompt,
memory, tensor, DataProto, or registry policy.
"""

from __future__ import annotations

from typing import Any, Generic, SupportsFloat, TypedDict, TypeVar

ObsType = TypeVar("ObsType")
ActType = TypeVar("ActType")


class EnvStepOutput(TypedDict):
    """Result of one environment action.

    The field names and required-key behavior match the legacy v2/v3 contract.
    ``metadata`` may contain ``None`` but remains a required TypedDict key.
    """

    observations: Any
    reward: SupportsFloat
    done: bool
    metadata: dict[str, Any] | None


class Env(Generic[ObsType, ActType]):
    """Small lifecycle contract implemented by concrete environments.

    ``init`` initializes one episode. ``step`` executes one model action.
    ``close`` releases resources. The contract deliberately does not invent a
    Gym-style ``reset`` method that the legacy AlphaApollo interface never had.
    """

    def step(self, action: ActType) -> EnvStepOutput:
        """Execute ``action`` and return observation, reward, done, and metadata."""
        raise NotImplementedError

    def init(self, *args: Any, **kwargs: Any) -> tuple[ObsType, dict[str, Any]]:
        """Initialize an episode and return its first observation and metadata.

        Positional arguments preserve the legacy v2 contract. Keyword arguments
        support configuration-oriented environment implementations without
        forcing owners to encode named settings positionally.
        """
        raise NotImplementedError

    def close(self) -> None:
        """Release resources; calling close repeatedly should be harmless."""

    def __str__(self) -> str:
        return f"Env({type(self).__name__})"

    def __enter__(self) -> Env[ObsType, ActType]:
        return self

    def __exit__(self, *args: Any) -> bool:
        self.close()
        return False


__all__ = ["ActType", "Env", "EnvStepOutput", "ObsType"]
