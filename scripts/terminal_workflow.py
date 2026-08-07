#!/usr/bin/env python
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

"""Interactive terminal view of ONE workflow run, streamed live.

The successor to the v2 ``terminal_informal_math_training.py`` demo, which drove a
single agent through an Environment and printed each step. That demo's substrate
(``alphaapollo.core.environments``) was removed by the architecture reset, and the
unit it showed -- one agent, one env loop -- is no longer the interesting one: a
run is now a *topology* of branches chosen by ``plan_mode``.

So this streams the trajectory instead. Every branch, model turn, tool call,
verdict, and the plan layer's structural decision arrive as ``TrajectoryEvent``s,
and this script prints them as they land by wrapping the store rather than by
instrumenting the workflow. Two consequences worth stating: the display cannot
drift from what is persisted (it *is* what is persisted), and if something is
missing from the screen it is genuinely missing from the audit trail.

Offline (deterministic fakes, no server):

    PYTHONPATH=. python scripts/terminal_workflow.py \\
        --config examples/reasoning/plan_modes.yaml

Against a real OpenAI-compatible endpoint (credentials stay out of the config):

    set -a; source /path/to/.env; set +a
    PYTHONPATH=. python scripts/terminal_workflow.py \\
        --config examples/reasoning/plan_modes.yaml --live --plan-mode consensus

``--problem`` selects by AIME id (default: the first in the dataset).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from alphaapollo.common.trajectory import TrajectoryStore
from alphaapollo.common.trajectory.store import TrajectoryStoreError
from alphaapollo.reasoning.eval.aime import AimeProblem, check_aime_answer, load_dataset
from alphaapollo.reasoning.eval.batch import _run_static
from alphaapollo.reasoning.session import build_store
from alphaapollo.reasoning.workflows.build import build_vanilla_workflow
from alphaapollo.reasoning.workflows.config import WorkflowConfig, load_config
from alphaapollo.reasoning.workflows.plan_modes import (
    run_consensus_workflow,
    run_dynamic_workflow,
    run_template_workflow,
)
from alphaapollo.schema import Domain, ProblemView, TrajectoryEvent

_RESET = "\033[0m"
_DIM = "\033[2m"
_BOLD = "\033[1m"
_COLOURS = {
    "plan": "\033[95m",  # magenta -- the code-owned structural decision
    "solver": "\033[96m",  # cyan
    "verifier": "\033[93m",  # yellow
    "tool": "\033[92m",  # green
    "fail": "\033[91m",  # red
}

_PLAN_RUNNERS = {
    "static": _run_static,
    "template": run_template_workflow,
    "consensus": run_consensus_workflow,
    "dynamic": run_dynamic_workflow,
}


def _colour(name: str, text: str, *, enabled: bool) -> str:
    if not enabled:
        return text
    return f"{_COLOURS.get(name, '')}{text}{_RESET}"


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    if limit <= 0 or len(text) <= limit:
        return text
    return f"{text[:limit]}\n{_DIM}... [{len(text) - limit} more chars]{_RESET}"


class StreamingStore:
    """A ``TrajectoryStore`` that narrates each event to the terminal as it lands.

    Wraps rather than subclasses so the real store keeps full responsibility for
    persistence: this object only observes. Anything it cannot show is something
    the trajectory does not carry.
    """

    def __init__(self, inner: TrajectoryStore, *, clip: int, colour: bool) -> None:
        self._inner = inner
        self._clip = clip
        self._colour = colour
        self._started = time.monotonic()
        self.counts: dict[str, int] = {}
        # The topology decision, kept so the run can export a diagram of what it
        # actually did rather than of what the config asked for.
        self.topology: dict[str, Any] | None = None

    # -- the observing part ------------------------------------------------
    def append(self, event: TrajectoryEvent) -> TrajectoryEvent:
        recorded = self._inner.append(event)
        self._narrate(recorded)
        return recorded

    def _narrate(self, event: TrajectoryEvent) -> None:
        kind = event.type.value
        self.counts[kind] = self.counts.get(kind, 0) + 1
        payload: dict[str, Any] = dict(event.payload or {})
        branch = event.branch_id
        elapsed = time.monotonic() - self._started
        head = f"{_DIM}[{elapsed:7.1f}s]{_RESET} {_BOLD}{branch:<12}{_RESET}"

        if kind == "ProblemDecomposed":
            if payload.get("step") not in ("combine", "retry"):
                self.topology = payload
            self._plan_event(head, payload)
        elif kind == "HypothesisCreated":
            print(
                f"{head} {_colour('solver', 'solver', enabled=self._colour)} "
                f"round={payload.get('round')} stop={payload.get('termination_reason')}"
            )
        elif kind in ("VerifierPassed", "VerifierFailed"):
            verdict = payload.get("verdict", "?")
            tone = "verifier" if kind == "VerifierPassed" else "fail"
            line = f"{head} {_colour(tone, f'verifier {verdict}', enabled=self._colour)}"
            feedback = payload.get("feedback") or []
            if feedback:
                line += f" {_DIM}{_clip(str(feedback[0]), 100)}{_RESET}"
            print(line)
        elif kind in ("ToolCalled", "ToolFailed"):
            tone = "tool" if kind == "ToolCalled" else "fail"
            print(
                f"{head} {_colour(tone, kind, enabled=self._colour)} "
                f"{_DIM}{_clip(str(payload.get('tool', '')), 60)}{_RESET}"
            )
        elif kind == "SolutionPackaged":
            answer = payload.get("final_answer")
            print(
                f"{head} {_colour('solver', 'packaged', enabled=self._colour)} "
                f"answer={answer!r} rounds={payload.get('rounds')} "
                f"stop={payload.get('termination_reason')}"
            )

    def _plan_event(self, head: str, payload: dict[str, Any]) -> None:
        """The plan layer's structural decision -- the thing code, not the model, chose."""

        tag = _colour("plan", "PLAN", enabled=self._colour)
        mode = payload.get("plan_mode")
        if payload.get("step") == "combine":
            vote = payload.get("vote") or {}
            tally = (
                ", ".join(f"{g['answer']}x{g['count']}" for g in vote.get("groups", []))
                or "(all abstained)"
            )
            print(
                f"{head} {tag} {mode} vote -> {payload.get('winner')!r}  [{tally}]"
                f"  abstained={vote.get('abstained')}"
            )
            return
        if payload.get("step") == "retry":
            print(
                f"{head} {tag} retry #{payload['attempt']} after {payload['verifier']!r} "
                f"FAILed -> replaying {payload['replayed']}"
            )
            return
        if "nodes" in payload:  # static: an author-written graph
            print(
                f"{head} {tag} static topology={payload.get('topology')} "
                f"nodes={payload.get('n_nodes')} answer={payload.get('answer_node')!r}"
            )
            self._diagram(_graphviz_layout(payload) or _graph_diagram(payload))
            return
        if "outcome" in payload:  # dynamic
            print(
                f"{head} {tag} {mode} outcome={payload['outcome']} "
                f"caps=({payload.get('max_agents')} agents, {payload.get('max_depth')} deep)"
            )
            for attempt in payload.get("attempts", []):
                state = "accepted" if attempt["accepted"] else "REJECTED"
                print(
                    f"{' ' * 22} {_DIM}{attempt['kind']}: {state}{_RESET}"
                    + (f" {_DIM}{attempt['errors'][0]}{_RESET}" if attempt["errors"] else "")
                )
            self._diagram(_dynamic_diagram(payload))
            return
        print(
            f"{head} {tag} {mode} topology={payload.get('topology')} "
            f"branches={payload.get('n_branches')}"
            + (f" angles={payload.get('angles')}" if payload.get("angles") else "")
        )
        self._diagram(_fixed_diagram(payload))

    def _diagram(self, lines: list[str]) -> None:
        for line in lines:
            print(f"{' ' * 22}{_DIM}{line}{_RESET}")
        if lines:
            print()

    # -- everything else is the real store ---------------------------------
    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _fixed_diagram(payload: dict[str, Any]) -> list[str]:
    """Draw a code-fixed topology (template / consensus).

    Rendered from the recorded decision rather than from the config, so what appears
    is the topology that actually ran.
    """

    n = int(payload.get("n_branches") or 0)
    if n <= 0:
        return []
    angles = payload.get("angles") or []
    labels = [f"branch-{i}" + (f"  [{angles[i]}]" if i < len(angles) else "") for i in range(n)]
    width = max(len(label) for label in labels)
    combiner = "synthesis" if angles else "majority_vote (no LLM)"

    lines = ["problem"]
    for index, label in enumerate(labels):
        stem = "├─" if index < n - 1 else "└─"
        # The join column is the same for every branch, so the right-hand connector
        # walks ┐ → ┤ → ┘ down the fan: the shape shows N-in / 1-out at a glance.
        joint = "┐" if index == 0 else ("┘" if index == n - 1 else "┤")
        lines.append(f"  {stem}▶ {label.ljust(width)} ─{joint}")
    lines.append(f"  {' ' * (width + 5)}└──▶ {combiner} ─▶ answer")
    return lines


def _dynamic_diagram(payload: dict[str, Any]) -> list[str]:
    """Draw the plan the model proposed and code accepted -- edges and all.

    On the fallback path there is no graph to draw: the point is that *nothing* from
    the rejected plan ran, so the diagram says exactly that.
    """

    tasks = payload.get("tasks") or []
    if not tasks:
        return ["(plan rejected — no task ran)", "problem ─▶ vanilla fallback ─▶ answer"]

    by_id = {task["id"]: task for task in tasks}
    depth_of: dict[str, int] = {task["id"]: int(task.get("depth", 0)) for task in tasks}
    layers: dict[int, list[dict[str, Any]]] = {}
    for task in tasks:
        layers.setdefault(depth_of[task["id"]], []).append(task)

    lines = ["problem"]
    for depth in sorted(layers):
        for task in layers[depth]:
            deps = task.get("depends_on") or []
            # Indent by depth so an edge's direction is visible without drawing arrows
            # between arbitrary rows -- a real DAG does not fit a tree renderer.
            indent = "  " + "    " * depth
            origin = ", ".join(f"{by_id[d]['branch_id']}" for d in deps if d in by_id)
            arrow = f"◀── {origin}" if origin else "◀── problem"
            lines.append(f"{indent}{task['branch_id']}  (id={task['id']!r})  {arrow}")
    lines.append("  " + "    " * (max(layers) + 1) + "synthesis ─▶ answer")
    return lines


def _graph_diagram(payload: dict[str, Any]) -> list[str]:
    """Draw an author-written topology: roles, per-node overrides, and every edge.

    Roles matter here in a way they do not in the fixed modes: a ``verifier`` is a
    node with its own edges, so the picture has to say which node checks which.
    """

    nodes = payload.get("nodes") or []
    if not nodes:
        return []
    by_id = {node["id"]: node for node in nodes}
    answer_branch = payload.get("answer_branch_id")
    layers: dict[int, list[dict[str, Any]]] = {}
    for node in nodes:
        layers.setdefault(int(node.get("depth", 0)), []).append(node)

    lines = ["problem"]
    for depth in sorted(layers):
        for node in layers[depth]:
            deps = [by_id[d]["branch_id"] for d in node.get("depends_on") or [] if d in by_id]
            arrow = f"◀── {', '.join(deps)}" if deps else "◀── problem"
            marks = []
            if node.get("model"):
                marks.append(node["model"])
            if node.get("tools"):
                marks.append("tools=" + ",".join(node["tools"]))
            if node.get("system_prompt_override"):
                marks.append("own prompt")
            extra = f"  {{{'; '.join(marks)}}}" if marks else ""
            sink = "  ◀ ANSWER" if node["branch_id"] == answer_branch else ""
            policy = next(
                (p for p in payload.get("retry_policies") or [] if p["verifier"] == node["id"]),
                None,
            )
            if policy:
                # Drawn as a dashed back-edge because it is NOT a graph edge: the DAG
                # stays acyclic and this is a bounded replay the executor performs.
                sink += f"   ⤸ on FAIL replay {policy['retry']} x{policy['max_iterations']}"
            indent = "  " + "    " * max(0, depth - 1)
            lines.append(
                f"{indent}{node['branch_id']}  [{node['role']}] "
                f"(id={node['id']!r})  {arrow}{extra}{sink}"
            )
    return lines


_MERMAID_SHAPES = {
    # Shape carries the role, so the picture reads without a legend: a box computes,
    # a hexagon judges, a stadium is the run's answer.
    "solver": ('["', '"]'),
    "verifier": ('{{"', '"}}'),
    "synthesis": ('(["', '"])'),
}


def _mermaid(payload: dict[str, Any]) -> str:
    """Render the recorded topology as a Mermaid flowchart.

    Same source as the ASCII view -- the plan layer's own ``ProblemDecomposed``
    record -- so the two cannot disagree, and neither can drift from what ran.
    Mermaid because GitHub renders it inline in issues and PRs, which is where these
    runs get discussed; ``npx @mermaid-js/mermaid-cli`` turns it into SVG/PNG when a
    file is wanted.
    """

    nodes = payload.get("nodes") or payload.get("tasks") or []
    lines = ["flowchart TD", "    problem([problem])"]
    if not nodes:  # fixed topology (template / consensus) or a rejected plan
        return _mermaid_fixed(payload)

    by_id = {node["id"]: node for node in nodes}
    answer_branch = payload.get("answer_branch_id")
    for node in nodes:
        key = _mermaid_key(node["branch_id"])
        role = node.get("role", "solver")
        open_shape, close_shape = _MERMAID_SHAPES.get(role, _MERMAID_SHAPES["solver"])
        marks = [m for m in (node.get("model"), _tools_label(node)) if m]
        caption = "<br/>".join(
            [f"<b>{node['branch_id']}</b>", _escape(str(node["id"])), f"<i>{role}</i>"]
            + ([" · ".join(marks)] if marks else [])
        )
        lines.append(f"    {key}{open_shape}{caption}{close_shape}")
        deps = [by_id[d]["branch_id"] for d in node.get("depends_on") or [] if d in by_id]
        for dep in deps:
            lines.append(f"    {_mermaid_key(dep)} --> {key}")
        if not deps:
            lines.append(f"    problem --> {key}")

    for policy in payload.get("retry_policies") or []:
        source = by_id.get(policy["verifier"])
        for target_id in policy["retry"]:
            target = by_id.get(target_id)
            if source and target:
                # Dashed and labelled: a replay is not a graph edge, and drawing it as
                # one would suggest the DAG has a cycle it does not have.
                lines.append(
                    f"    {_mermaid_key(source['branch_id'])} -."
                    f"on FAIL x{policy['max_iterations']}.-> "
                    f"{_mermaid_key(target['branch_id'])}"
                )

    if answer_branch:
        lines.append(f"    class {_mermaid_key(answer_branch)} answer;")
    lines.append("    classDef answer stroke-width:3px,stroke:#0a0;")
    return "\n".join(lines)


def _mermaid_fixed(payload: dict[str, Any]) -> str:
    """Template/consensus: N code-fixed branches into one combiner."""

    n = int(payload.get("n_branches") or 0)
    angles = payload.get("angles") or []
    combiner = "synthesis" if angles else "majority_vote<br/><i>no LLM</i>"
    lines = ["flowchart TD", "    problem([problem])"]
    for index in range(n):
        label = f"<b>branch-{index}</b>"
        if index < len(angles):
            label += f"<br/>{_escape(angles[index])}"
        lines.append(f'    b{index}["{label}"]')
        lines.append(f"    problem --> b{index}")
        lines.append(f"    b{index} --> combine")
    lines.append(f'    combine(["{combiner}"])')
    lines.append("    class combine answer;")
    lines.append("    classDef answer stroke-width:3px,stroke:#0a0;")
    return "\n".join(lines)


def _mermaid_key(branch_id: str) -> str:
    """A Mermaid-safe node key. Branch ids are code-minted, but ``~`` is not valid."""

    return branch_id.replace("-", "_").replace("~", "_r")


def _tools_label(node: dict[str, Any]) -> str:
    tools = node.get("tools")
    if tools is None:
        return ""
    return "tools: " + (", ".join(tools) if tools else "none")


def _escape(text: str) -> str:
    """Quotes and angle brackets would break the label; author ids are untrusted."""

    return str(text).replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")[:60]


# ------------------------------------------------------------- laid-out terminal view

_BOX_ROLE = {"solver": "─", "verifier": "═", "synthesis": "━"}


def _graphviz_layout(payload: dict[str, Any]) -> list[str] | None:
    """Draw the topology as boxes, using graphviz only to place them.

    The indented view below is a *list* with edges named in text; for a fan-in or a
    diamond that is exactly the shape you cannot see. So when ``dot`` is available we
    borrow its layout (``-Tplain`` returns coordinates, nothing else) and render the
    boxes and connectors ourselves in Unicode. Returns ``None`` when graphviz is
    missing or misbehaves, and the caller falls back -- a prettier picture is never
    worth a crash.
    """

    nodes = payload.get("nodes") or []
    if not nodes:
        return None
    ids = {node["branch_id"]: node for node in nodes}
    by_author = {node["id"]: node["branch_id"] for node in nodes}

    edges: list[tuple[str, str]] = []
    for node in nodes:
        for dep in node.get("depends_on") or []:
            if dep in by_author:
                edges.append((by_author[dep], node["branch_id"]))
    roots = [n["branch_id"] for n in nodes if not (n.get("depends_on") or [])]

    def key(branch: str) -> str:
        return "n" + branch.replace("-", "_").replace("~", "r")

    dot_lines = ["digraph{rankdir=TB;node[shape=box,width=1.6,height=0.4];"]
    for branch in ids:
        dot_lines.append(f"{key(branch)};")
    for root in roots:
        dot_lines.append(f"problem->{key(root)};")
    for src, dst in edges:
        dot_lines.append(f"{key(src)}->{key(dst)};")
    dot_lines.append("}")

    try:
        proc = subprocess.run(
            ["dot", "-Tplain"],
            input="".join(dot_lines),
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    placed: dict[str, tuple[float, float]] = {}
    for line in proc.stdout.splitlines():
        parts = line.split()
        if parts and parts[0] == "node" and len(parts) >= 4:
            placed[parts[1]] = (float(parts[2]), float(parts[3]))
    if not placed:
        return None

    labels = {"problem": ["problem"]}
    for branch, node in ids.items():
        marks = [m for m in (node.get("model"), _tools_label(node)) if m]
        labels[key(branch)] = [
            branch + ("  ◀ANSWER" if branch == payload.get("answer_branch_id") else ""),
            _escape(str(node["id"]))[:18],
            node.get("role", "solver") + ((" · " + marks[-1]) if marks[-1:] else ""),
        ]

    width = max(max(len(line) for line in text) for text in labels.values()) + 2
    xs = sorted({round(x, 3) for x, _ in placed.values()})
    ys = sorted({round(y, 3) for _, y in placed.values()}, reverse=True)
    col = {x: index * (width + 4) for index, x in enumerate(xs)}
    # 5 rows for a box (top + 3 label lines + bottom) plus 4 free rows below it, so a
    # connector has room for: a stub down, a horizontal channel, and a stub into the
    # arrow. Packing the layers tighter is what makes edges collide with boxes.
    row = {y: index * 9 for index, y in enumerate(ys)}

    canvas: dict[tuple[int, int], str] = {}

    def put(r: int, c: int, text: str) -> None:
        for offset, char in enumerate(text):
            canvas[(r, c + offset)] = char

    boxes: dict[str, tuple[int, int]] = {}
    for name, (x, y) in placed.items():
        text = labels.get(name, [name])
        r, c = row[round(y, 3)], col[round(x, 3)]
        boxes[name] = (r, c)
        role = (ids.get(name.replace("n", "", 1).replace("_", "-"), {}) or {}).get("role")
        bar = _BOX_ROLE.get(role or "", "─")
        put(r, c, "┌" + bar * width + "┐")
        for index, line in enumerate(text[:3]):
            put(r + 1 + index, c, "│" + line.center(width) + "│")
        put(r + 1 + len(text[:3]), c, "└" + bar * width + "┘")

    # Connectors are routed, not drawn straight: down from the source into a shared
    # horizontal channel, across, then down into the target's arrow. A straight line
    # between centres would cut through boxes on the intervening rows.
    def mark(r: int, c: int, char: str) -> None:
        existing = canvas.get((r, c))
        # A crossing keeps a junction glyph rather than being overwritten by a plain
        # bar, so two edges through one cell stay readable.
        if existing in (None, " "):
            canvas[(r, c)] = char
        elif {existing, char} == {"│", "─"}:
            canvas[(r, c)] = "┼"

    # Grouped by source: a fan-out shares one channel run, so the corner at the source
    # column depends on ALL its targets. Drawing each edge independently would have the
    # last one overwrite the others' corner and the branch would look like it vanished.
    fan: dict[str, list[str]] = {}
    for root in roots:
        fan.setdefault("problem", []).append(key(root))
    for src, dst in edges:
        fan.setdefault(key(src), []).append(key(dst))

    for src_name, targets in fan.items():
        if src_name not in boxes:
            continue
        sr, sc = boxes[src_name]
        s_mid = sc + width // 2
        bottom = sr + 1 + len(labels.get(src_name, [""])[:3]) + 1
        for dst_name in targets:
            if dst_name not in boxes:
                continue
            dr, dc = boxes[dst_name]
            d_mid = dc + width // 2
            channel = dr - 2
            for r in range(bottom, channel):
                mark(r, s_mid, "│")
            if s_mid != d_mid:
                lo, hi = sorted((s_mid, d_mid))
                for c in range(lo + 1, hi):
                    mark(channel, c, "─")
            mark(channel + 1, d_mid, "│")
            canvas[(dr - 1, d_mid)] = "▼"
        # The source corner last, once, knowing every direction it fans into.
        for dst_name in targets:
            if dst_name not in boxes:
                continue
            channel = boxes[dst_name][0] - 2
            sides = {
                "L"
                if boxes[t][1] + width // 2 < s_mid
                else ("R" if boxes[t][1] + width // 2 > s_mid else "C")
                for t in targets
                if t in boxes and boxes[t][0] - 2 == channel
            }
            canvas[(channel, s_mid)] = {
                frozenset({"L"}): "┘",
                frozenset({"R"}): "└",
                frozenset({"C"}): "│",
                frozenset({"L", "R"}): "┴",
                frozenset({"L", "C"}): "┴",
                frozenset({"R", "C"}): "┴",
                frozenset({"L", "R", "C"}): "┴",
            }[frozenset(sides)]

    # ...and the same for the target column: a fan-IN converges there, so the glyph
    # depends on every source feeding it, not on whichever edge was drawn last.
    incoming: dict[str, list[str]] = {}
    for src_name, targets in fan.items():
        for dst_name in targets:
            incoming.setdefault(dst_name, []).append(src_name)
    for dst_name, sources in incoming.items():
        if dst_name not in boxes:
            continue
        dr, dc = boxes[dst_name]
        d_mid = dc + width // 2
        sides = {
            "L"
            if boxes[src][1] + width // 2 < d_mid
            else ("R" if boxes[src][1] + width // 2 > d_mid else "C")
            for src in sources
            if src in boxes
        }
        # "L" means the SOURCE is left of this target, so the line arrives from the
        # left and turns down: that is a corner opening left-and-down, i.e. "┐".
        canvas[(dr - 2, d_mid)] = {
            frozenset({"L"}): "┐",
            frozenset({"R"}): "┌",
            frozenset({"C"}): "│",
            frozenset({"L", "R"}): "┬",
            frozenset({"L", "C"}): "┬",
            frozenset({"R", "C"}): "┬",
            frozenset({"L", "R", "C"}): "┬",
        }[frozenset(sides)]

    # Retry back-edges last, routed up the right margin. Dashed, and never using the
    # forward channels: a replay is not a graph edge, and drawing it like one would
    # say the DAG has a cycle it does not have. Without it the picture silently omits
    # the only part of the topology that can run twice.
    right = max(c for _, c in canvas) + 3 if canvas else 0
    for policy in payload.get("retry_policies") or []:
        source = by_author.get(policy["verifier"])
        if source is None or key(source) not in boxes:
            continue
        sr, sc = boxes[key(source)]
        s_row = sr + 2  # mid-height of the verifier box
        for target_id in policy["retry"]:
            target = by_author.get(target_id)
            if target is None or key(target) not in boxes:
                continue
            tr, tc = boxes[key(target)]
            t_row = tr + 2
            lane = right
            right += 2
            for c in range(sc + width + 2, lane):
                canvas.setdefault((s_row, c), "╌")
            for r in range(t_row + 1, s_row):
                canvas[(r, lane)] = "╎"
            canvas[(s_row, lane)] = "╯"
            canvas[(t_row, lane)] = "╮"
            for c in range(tc + width + 2, lane):
                canvas.setdefault((t_row, c), "╌")
            canvas[(t_row, tc + width + 2)] = "◀"
            label = f" on FAIL x{policy['max_iterations']} "
            for offset, char in enumerate(label):
                canvas[(s_row - 1, lane - len(label) + offset)] = char

    height = max(r for r, _ in canvas) + 1
    span = max(c for _, c in canvas) + 1
    return ["".join(canvas.get((r, c), " ") for c in range(span)).rstrip() for r in range(height)]


def _select(problems: list[AimeProblem], wanted: str | None) -> AimeProblem:
    if wanted is None:
        return problems[0]
    for problem in problems:
        if str(problem.id) == str(wanted):
            return problem
    ids = ", ".join(str(p.id) for p in problems[:10])
    raise SystemExit(f"problem {wanted!r} not in dataset; first ids: {ids}, ...")


def _apply_live(config: WorkflowConfig, model: str) -> WorkflowConfig:
    """Point both roles at the OpenAI-compatible endpoint named by the environment."""

    base_url = os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not base_url or not api_key:
        raise SystemExit(
            "--live needs OPENAI_BASE_URL and OPENAI_API_KEY in the environment "
            "(e.g. `set -a; source .env; set +a`)"
        )
    role = {
        "backend": "openai_compatible",
        "model": model,
        "base_url": base_url,
        "api_key": api_key,
    }
    return replace(
        config,
        solver=replace(config.solver, **role),
        verifier=replace(config.verifier, **role),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True, type=Path, help="WorkflowConfig YAML/JSON")
    parser.add_argument("--problem", default=None, help="AIME problem id (default: first)")
    parser.add_argument("--plan-mode", default=None, help="override config plan_mode")
    parser.add_argument(
        "--live", action="store_true", help="use the endpoint from OPENAI_BASE_URL/OPENAI_API_KEY"
    )
    parser.add_argument("--model", default="deepseek-chat", help="model name for --live")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--clip", type=int, default=400, help="0 = never truncate")
    parser.add_argument(
        "--out", type=Path, default=None, help="run directory (default: a temp dir)"
    )
    parser.add_argument("--no-colour", action="store_true")
    parser.add_argument(
        "--mermaid",
        nargs="?",
        const="-",
        default=None,
        metavar="PATH",
        help=(
            "also emit the executed topology as Mermaid ('-' or no value prints it). "
            "GitHub renders it inline; `npx -y @mermaid-js/mermaid-cli -i g.mmd -o "
            "g.svg` turns it into an image."
        ),
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.plan_mode:
        config = replace(config, plan_mode=args.plan_mode)
    if args.live:
        config = _apply_live(config, args.model)

    condition = config.evaluation.conditions[0]
    problem = _select(load_dataset(config.evaluation.dataset), args.problem)
    # A trajectory store takes an exclusive writer lock, so a fixed default path would
    # make a second run of the same problem -- concurrent OR simply repeated while an
    # earlier one is still alive -- die on a lock error instead of just running. Each
    # invocation gets its own directory; --out is there when a stable path is wanted.
    out = args.out or Path(
        f"runs/terminal/{problem.id}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    )
    out.mkdir(parents=True, exist_ok=True)
    colour = not args.no_colour and sys.stdout.isatty()

    print(f"{_BOLD}config{_RESET}   {args.config}")
    print(
        f"{_BOLD}mode{_RESET}     {config.plan_mode}   condition={condition}   "
        f"backend={config.solver.backend}   model={config.solver.model}"
    )
    print(f"{_BOLD}problem{_RESET}  {problem.id} (gold is withheld from the run)")
    print(f"{_DIM}{_clip(problem.problem, args.clip)}{_RESET}\n")

    try:
        inner = build_store(out / "traj.jsonl", out / "artifacts")
    except TrajectoryStoreError as exc:
        # Almost always an --out reused while an earlier run still holds the writer
        # lock. Say that, rather than showing a flock traceback.
        raise SystemExit(
            f"cannot open a trajectory in {out}: {exc}\n"
            "Another run is writing there. Omit --out for a fresh directory per run, "
            "or point --out somewhere else."
        ) from exc
    store = StreamingStore(inner, clip=args.clip, colour=colour)
    # Gold stays out of the view: the evaluator sees it, the run never does.
    view = ProblemView(statement=problem.problem, domain=Domain.MATH)
    started = time.monotonic()
    try:
        runner = _PLAN_RUNNERS.get(config.plan_mode)
        if runner is None:
            workflow = build_vanilla_workflow(
                config, condition=condition, session_id=str(problem.id), store=store, seed=args.seed
            )
            outcome = workflow.run(view)
            final_answer = outcome.final_answer
            n_branches = 1
        else:
            result = runner(
                config,
                view,
                condition=condition,
                session_id=str(problem.id),
                store=store,
                seed=args.seed,
            )
            final_answer = result.final_answer
            n_branches = len(result.branch_results)
    finally:
        inner.close()

    correct = check_aime_answer(final_answer, problem.gold_answer)
    mark = {True: "CORRECT", False: "WRONG", None: "UNSCOREABLE"}[correct]
    tone = "tool" if correct else "fail"
    print(
        f"\n{_BOLD}final{_RESET}    {final_answer!r}  gold={problem.gold_answer}  "
        f"{_colour(tone, mark, enabled=colour)}"
    )
    wall = time.monotonic() - started
    print(
        f"{_BOLD}branches{_RESET} {n_branches}   {_BOLD}wall{_RESET} {wall:.1f}s   "
        f"{_BOLD}events{_RESET} {sum(store.counts.values())}"
    )
    print(f"{_DIM}trajectory: {out / 'traj.jsonl'}{_RESET}")

    if args.mermaid is not None:
        if store.topology is None:
            print(f"{_DIM}(no topology record: vanilla runs have no plan layer){_RESET}")
        else:
            diagram = _mermaid(store.topology)
            if args.mermaid == "-":
                print(f"\n```mermaid\n{diagram}\n```")
            else:
                Path(args.mermaid).write_text(diagram + "\n", encoding="utf-8")
                print(f"{_DIM}mermaid: {args.mermaid}{_RESET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
