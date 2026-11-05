"""Compatibility import for the runtime-owned public observation history."""

from alphaapollo.reasoning.agents.observation_history import (
    ObservationHistory as CodexObservationHistory,
)

__all__ = ["CodexObservationHistory"]
