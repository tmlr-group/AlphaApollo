# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""Episode task, tools, memory, and evidence independent of execution strategy.

This module is the stable facade inside ``_agentic``; the implementations live
in the sibling private package ``_session``, one boundary per module:
``memory`` (``EpisodeMemory`` protocol and task keying), ``services``
(detached perception borrowing and locate/VLA service health & audit),
``specs`` (run-scoped and episode-scoped tool specification resolution),
``workspace`` (per-episode Podman workspace, skill kit, and relay staging),
``environment`` (episode-scoped VLA provider, tool executors, and ``RobotEnvironment`` assembly),
``session`` (``AgentEpisodeSession`` configuration and scoping), and
``episode`` (``AgentEpisode`` lifecycle, task preparation, and outcome evidence).
"""

from alphaapollo.domains.robotics.planning.methods._agentic._session.episode import AgentEpisode
from alphaapollo.domains.robotics.planning.methods._agentic._session.memory import (
    EpisodeMemory,
    _episode_task_key,
)
from alphaapollo.domains.robotics.planning.methods._agentic._session.services import (
    _DetachedPerceptionProvider,
)
from alphaapollo.domains.robotics.planning.methods._agentic._session.session import (
    AgentEpisodeSession,
)

__all__ = [
    "AgentEpisode",
    "AgentEpisodeSession",
    "EpisodeMemory",
    "_DetachedPerceptionProvider",
    "_episode_task_key",
]
