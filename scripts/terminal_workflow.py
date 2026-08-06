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
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from alphaapollo.common.trajectory import TrajectoryStore
from alphaapollo.common.trajectory.store import TrajectoryStoreError
from alphaapollo.reasoning.eval.aime import AimeProblem, check_aime_answer, load_dataset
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
