"""Episode workspace with a harness-owned, read-only root and agent submounts.

This module is the supported public import surface for episode workspace specs,
opt-in guides, interface digests, host-side agent-area helpers, and
:class:`PodmanEpisodeWorkspaceExecutor`. Implementations are split by
responsibility under the sibling private package ``_episode_workspace``:

- ``guides``: tool specs, workspace README/guide text, and interface SHA-256.
- ``policy``: kernel/path validation, cgroup limit policies, and descriptor-safe
  agent-area accounting and resync.
- ``mounts``: container mount layout, cgroup arguments, shell environment, idle
  probing, and shell execution evidence.
- ``shell_tools``: Pi file/shell tool dispatch, host-side area watch, and bash
  receipt assembly.
- ``executor``: :class:`PodmanEpisodeWorkspaceExecutor` workspace facade.
"""

from __future__ import annotations

from alphaapollo.tool_execution.tools._episode_workspace.executor import (
    PodmanEpisodeWorkspaceExecutor,
)
from alphaapollo.tool_execution.tools._episode_workspace.guides import (
    COMPACTION_GUIDE,
    EPISODE_SPECS,
    FACTS_GUIDE,
    ROBOT_MODULE_GUIDE,
    ROBOT_STOP_GUIDE,
    SHELL_GUIDE,
    WORKSPACE_README,
    WORKSPACE_TOOL_IDS,
    compaction_guide,
    interface_sha256,
    workspace_readme,
)
from alphaapollo.tool_execution.tools._episode_workspace.mounts import (
    _BOUNDED_CORE as _BOUNDED_CORE,
)
from alphaapollo.tool_execution.tools._episode_workspace.mounts import (
    _WORKER as _WORKER,
)
from alphaapollo.tool_execution.tools._episode_workspace.policy import (
    _CGROUP_CONTROLLERS as _CGROUP_CONTROLLERS,
)
from alphaapollo.tool_execution.tools._episode_workspace.policy import (
    _CITED_CALL as _CITED_CALL,
)
from alphaapollo.tool_execution.tools._episode_workspace.policy import (
    _HARD_STOP_S as _HARD_STOP_S,
)
from alphaapollo.tool_execution.tools._episode_workspace.policy import (
    _IDLE_UNDUMPABLE as _IDLE_UNDUMPABLE,
)
from alphaapollo.tool_execution.tools._episode_workspace.policy import (
    _LIMIT_FALLBACKS as _LIMIT_FALLBACKS,
)
from alphaapollo.tool_execution.tools._episode_workspace.policy import (
    _PI_OUTPUT_BYTES as _PI_OUTPUT_BYTES,
)
from alphaapollo.tool_execution.tools._episode_workspace.policy import (
    _WATCH_INTERVAL_S as _WATCH_INTERVAL_S,
)
from alphaapollo.tool_execution.tools._episode_workspace.policy import (
    AGENT_AREA_MAX_BYTES,
    AGENT_AREA_MAX_ENTRIES,
    AGENT_AREA_MIN_FREE_BYTES,
    agent_area_usage,
    remove_entry,
)
from alphaapollo.tool_execution.tools._episode_workspace.policy import (
    _open_agent_root as _open_agent_root,
)
from alphaapollo.tool_execution.tools._episode_workspace.policy import (
    _open_directory as _open_directory,
)
from alphaapollo.tool_execution.tools.readonly_podman import WorkspaceRefusal

__all__ = [
    "AGENT_AREA_MAX_BYTES",
    "AGENT_AREA_MAX_ENTRIES",
    "AGENT_AREA_MIN_FREE_BYTES",
    "COMPACTION_GUIDE",
    "EPISODE_SPECS",
    "FACTS_GUIDE",
    "PodmanEpisodeWorkspaceExecutor",
    "ROBOT_MODULE_GUIDE",
    "ROBOT_STOP_GUIDE",
    "SHELL_GUIDE",
    "WORKSPACE_README",
    "WORKSPACE_TOOL_IDS",
    "WorkspaceRefusal",
    "agent_area_usage",
    "compaction_guide",
    "interface_sha256",
    "remove_entry",
    "workspace_readme",
]
