"""Tool specs, opt-in guides, README rendering, and interface hashing for episode workspaces."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable

from alphaapollo.tool_execution.tools.base import ToolSpec
from alphaapollo.tool_execution.tools.bounded_workspace import WRITE_SPEC
from alphaapollo.tool_execution.tools.pi_file_tools import PiFileTools
from alphaapollo.tool_execution.tools.pi_shell_tools import (
    SHELL_TOOL_IDS,
    TMP_SIZE,
    PiShellTools,
)

_PATH = {"type": "string", "description": "Workspace path; /workspace is the root."}
EPISODE_SPECS = (
    ToolSpec(
        tool_id="read",
        description=(
            "Read a workspace file. Text returns at most 8 KiB per call, paged by line "
            "with the next offset; an image under obs/ is attached to the result."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": _PATH,
                "offset": {"type": "integer", "minimum": 1, "maximum": 65536},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        tool_id="ls",
        description="List the direct children of a workspace directory (default '/workspace').",
        parameters={
            "type": "object",
            "properties": {"path": _PATH},
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        tool_id="grep",
        description="Search text files for a literal phrase. Returns path:line:text.",
        parameters={
            "type": "object",
            "properties": {"pattern": {"type": "string"}, "path": _PATH},
            "required": ["pattern"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        tool_id="find",
        description="Find workspace files whose path matches a glob of at most 128 characters.",
        parameters={
            "type": "object",
            "properties": {"pattern": {"type": "string"}, "path": _PATH},
            "required": ["pattern"],
            "additionalProperties": False,
        },
    ),
    WRITE_SPEC,
)
# ``edit`` and ``bash`` exist only with the opt-in shell (pi_shell_tools.py).
WORKSPACE_TOOL_IDS = ("read", "ls", "grep", "find", "write", *SHELL_TOOL_IDS)

# The same text for every task; it describes the layout, never the task.
WORKSPACE_README = """# Episode workspace

/workspace is this episode's record, kept by the harness and read-only to you:

- CONTEXT.md: the task text you were given and, when you received them at the start,
  the prompt layers (robot card, task requirements, skills).
- receipts.jsonl: one line per tool call, with its arguments and the result you received.
  It stops growing at 4 MiB.
- obs/index.jsonl: one line per new observation. obs/call_N/ holds that step's camera
  images (as you saw them) and state.json. The oldest obs/call_N/ directories are
  removed when space runs out; the index lists only those that remain.
- summary.md: your own context summary, written after a context compaction.
- entities.jsonl: one line per measured `locate` result: the query, method, cameras,
  point_m with its frame and uncertainty, and the obs/call_N it was measured on, which
  may since have been removed like any other old obs/call_N/.

You may write text to notes/<name> and scripts/<name> with `write`; scripts are never run.
Page long files with `read` offset. Reading obs/call_N/<camera>.png attaches the image.
Everything here is discarded when the episode ends.
"""
# Opt-in memory aid; like the README, the same text for every task.
FACTS_GUIDE = """
Older images leave your context; notes/ stays readable for the whole episode. When you
see something you may need later that could become hidden, leave the view or change,
write it to notes/facts.md right away, one line per fact, citing the obs/call_N it was
seen in. Keep your progress there too, and update a line when it stops being true:

- [obs/call_N] <what you saw> | <what could make it stop being true>
- [progress] <what is done and what remains>
"""

# Opt-in memory aid: the focus added to Pi's own compaction prompt, the same
# for every task. Tested on a recorded RoboDojo compaction (docs, memory aids).
COMPACTION_GUIDE = (
    "This conversation is one continuous robot episode: a single task message followed by "
    "tool calls that act on the scene. Earlier and later parts may be summarized separately "
    "and joined, so describe only what these messages show; never say the agent is waiting "
    "for a first observation or is blocked unless a message says so. Record: what the task "
    "requires; the latest observed state of the scene and the robot, with the call it was "
    "observed in, separating what was measured or verified from what was assumed; what was "
    "tried, what failed and why; the remaining step budget if a message reports it. Mark "
    "identifiers that can change between calls (region ids, observation ids, image "
    "references) as possibly stale. Details stay in the episode workspace: "
    "/workspace/receipts.jsonl has every tool call and its result, /workspace/obs/call_N/ "
    "the camera frames, /workspace/notes/ the agent's own notes."
)
_COMPACTION_FACTS = " Facts the agent recorded are in /workspace/notes/facts.md."


def compaction_guide(*, facts_guide: bool = False) -> str:
    """The compaction focus; it names notes/facts.md when the facts guide is on."""

    return COMPACTION_GUIDE + _COMPACTION_FACTS if facts_guide else COMPACTION_GUIDE


# With the opt-in shell this replaces the README's sentence about writing; like the
# rest of the README it is the same for every task.
_WRITE_RULE = (
    "You may write text to notes/<name> and scripts/<name> with `write`; scripts are never run."
)
SHELL_GUIDE = """You may write text to notes/<name> and scripts/<name> with `write` and change it
with `edit` (at most 16 KiB per file, 32 files and 256 KiB per episode).

`bash` runs a command in this container, starting in /workspace:
- There is no network. Only notes/, scripts/ and /tmp can be written; /tmp is scratch
  space of {tmp} that may be emptied when a command is stopped.
- Files cannot be executed directly. Run `python scripts/x.py` or `sh scripts/x.sh`,
  not `./scripts/x.py`.
- {stopped} Everything it started ends with it:
  nothing keeps running in the background between calls.
- After each command, anything in notes/ or scripts/ that is not a plain UTF-8 text file
  within the limits above is removed, and the result says so. Keep large or binary
  output in /tmp.
- When a result is truncated it names a "Full output" file; that file is not kept.
  Run the command again with a filter such as `| tail -n 50` or `| grep`."""
_STOPPED = "A command is stopped after {timeout:g} seconds."
# With the robot module a command may run longer while a program it runs keeps acting.
_STOPPED_ROBOT = (
    "A command is stopped after {timeout:g} seconds without a robot action by a program it\n"
    "  runs, and after {robot:g} seconds in any case."
)

# Opt-in robot module (driver.options.workspace.robot_cli); the same text for every task.
ROBOT_MODULE_GUIDE = """
A program you run with `bash` can act on the robot through the `robot` module:

    from robot import observe, locate, move, grasp, release, wait

Each function takes the arguments of the tool with the same name and returns the same
result as a dict. `python -m robot --help` lists them; `python -m robot <tool> --json
'<arguments>'` calls one from the shell. Every call a program makes is one robot action
and uses the episode's steps exactly like calling the tool yourself. A program cannot
call `finish`. Results that come with camera images list the saved files under "images"
(obs/call_N/...); the program gets paths, not pixels. When the `bash` call returns, its
result is the program's output followed by the current camera images. A program is
stopped when the episode ends or after the robot actions allowed in one `bash` call.
"""
# With robot_cli.stop_after_failure only (the relay's rule; its help text says the same).
ROBOT_STOP_GUIDE = """A program is also stopped after its first grasp without contact or its first
move that ends unreachable or stalled more than 1.5 cm from its target; before that
it may still make up to two release or move calls to open and lift clear.
"""


def workspace_readme(
    *,
    facts_guide: bool = False,
    shell: PiShellTools | None = None,
    robot_cli: bool = False,
    robot_stop: bool = False,
) -> str:
    """The README the agent reads, with the opt-in guides.

    Without the shell and the robot module it is byte-identical to the README
    of earlier methods; ``robot_stop`` adds the stop-after-failure rule.
    """

    readme = WORKSPACE_README
    if shell is not None:
        options = shell.options
        stopped = (
            _STOPPED_ROBOT.format(timeout=options.timeout_s, robot=options.max_timeout_s)
            if robot_cli and options.max_timeout_s > options.timeout_s
            else _STOPPED.format(timeout=options.timeout_s)
        )
        guide = SHELL_GUIDE.format(tmp=TMP_SIZE.upper() + "B", stopped=stopped)
        if readme.count(_WRITE_RULE) != 1:
            raise RuntimeError("the workspace README lost its writing rule")
        readme = readme.replace(_WRITE_RULE, guide)
    readme = readme + FACTS_GUIDE if facts_guide else readme
    if robot_cli and robot_stop:
        return readme + ROBOT_MODULE_GUIDE + ROBOT_STOP_GUIDE
    return readme + ROBOT_MODULE_GUIDE if robot_cli else readme


def interface_sha256(
    tool_ids: Iterable[str],
    pi_tools: PiFileTools | None = None,
    *,
    facts_guide: bool = False,
    compaction: bool = False,
    shell: PiShellTools | None = None,
    robot_cli: dict | None = None,
) -> str:
    """Digest of what the agent is told: the README, the granted tool specs and,
    with the compaction guide, the focus its context summaries are written with.

    With Pi's file tools it also covers the Pi version and our adapter, which
    together decide what the tools return; with the shell, its adapter and the
    limits a command runs under.
    """

    granted = set(tool_ids)
    specs = EPISODE_SPECS if pi_tools is None else pi_tools.specs
    if shell is not None:
        specs = (*specs, *shell.specs)
    tools = [spec.to_openai_tool() for spec in specs if spec.tool_id in granted]
    contract: dict = {
        "readme": workspace_readme(
            facts_guide=facts_guide,
            shell=shell,
            robot_cli=robot_cli is not None,
            robot_stop=bool(robot_cli and robot_cli.get("stop_after_failure")),
        ),
        "tools": tools,
    }
    if robot_cli is not None:
        # The robot module's identity: its file, protocol and per-call limits.
        contract["robot_cli"] = dict(robot_cli)
    if pi_tools is not None:
        contract["pi_file_tools"] = pi_tools.identity()
    if shell is not None:
        contract["shell"] = shell.identity()
    if compaction:
        contract["compaction_guide"] = compaction_guide(facts_guide=facts_guide)
    return hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
