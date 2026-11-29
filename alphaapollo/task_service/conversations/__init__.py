"""Conversations group task executions and their immutable history."""

from .history import bound_history as bound_history
from .history import completed_history as completed_history
from .history import validate_history as validate_history
from .manager import Conversations as Conversations
