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

"""An interactive shell for running reasoning workflows.

``terminal_workflow.py`` is one-shot: pick a config, watch one run, exit. That is
the wrong shape for the thing people actually do with this, which is *compare* --
run a problem under `consensus`, look at the vote, switch to `static`, run it
again, change a cap, run it again. Restarting a process to change one field turns
a five-second question into a minute of shell history.

So this keeps a session: config and overrides live between runs, and each run
streams into normal scrollback under a persistent prompt. Deliberately NOT a
full-screen TUI -- output stays in scrollback where it can be scrolled, copied,
and piped, exactly as a shell session would.

    PYTHONPATH=. python scripts/apollo.py
    PYTHONPATH=. python scripts/apollo.py --config examples/reasoning/agent_graph.yaml --live

Inside:

    60                      run problem 60 under the current settings
    /mode consensus         switch plan mode
    /set consensus_n=5      override any scalar config field
    /config path.yaml       load a different config
    /live [model]           point both roles at OPENAI_BASE_URL / OPENAI_API_KEY
    /graph                  draw the topology without running anything
    /last                   re-show the last run's topology and result
    /help  /quit
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.history import FileHistory
from prompt_toolkit.patch_stdout import patch_stdout
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from alphaapollo.common.trajectory import TrajectoryStore
from alphaapollo.reasoning.eval.aime import AimeProblem, check_aime_answer, load_dataset
from alphaapollo.reasoning.eval.batch import _run_custom
from alphaapollo.reasoning.session import build_store
from alphaapollo.reasoning.workflows.auto import run_auto_workflow
from alphaapollo.reasoning.workflows.build import build_vanilla_workflow
from alphaapollo.reasoning.workflows.config import (
    WORKFLOW_MODES,
    WorkflowConfig,
    WorkflowConfigError,
    load_config,
)
from alphaapollo.reasoning.workflows.ensemble import run_ensemble_workflow
from alphaapollo.reasoning.workflows.view import (
    dynamic_diagram,
    fixed_diagram,
    graph_diagram,
    graphviz_layout,
    mermaid,
)
from alphaapollo.schema import Domain, ProblemView, TrajectoryEvent

_RUNNERS = {
    "ensemble": run_ensemble_workflow,
    "custom": _run_custom,
    "auto": run_auto_workflow,
}

_ROLE_STYLE = {"solver": "cyan", "verifier": "yellow", "synthesis": "green"}

_COMMANDS = ("/mode", "/set", "/config", "/live", "/graph", "/last", "/help", "/quit")


def _selection(config: WorkflowConfig) -> str:
    return config.workflow.preset if config.workflow.mode == "preset" else config.workflow.mode


class Session:
    """Everything that survives between runs."""

    def __init__(self, config: WorkflowConfig, console: Console) -> None:
        self.config = config
        self.console = console
        self.last_topology: dict[str, Any] | None = None
        self.last_summary: str | None = None
        self.runs = 0


# --------------------------------------------------------------------- streaming


class LiveStore:
    """Wraps the trajectory store and narrates each event as rich output.

    Observes only: the real store keeps full responsibility for persistence, so
    what is shown is what is written. Anything missing from the screen is missing
    from the audit trail.
    """

    def __init__(self, inner: TrajectoryStore, session: Session) -> None:
        self._inner = inner
        self._console = session.console
        self._session = session
        self._started = time.monotonic()
        self.events = 0

    def append(self, event: TrajectoryEvent) -> TrajectoryEvent:
        recorded = self._inner.append(event)
        self.events += 1
        self._narrate(recorded)
        return recorded

    def _stamp(self) -> Text:
        return Text(f"{time.monotonic() - self._started:6.1f}s ", style="dim")

    def _narrate(self, event: TrajectoryEvent) -> None:
        kind = event.type.value
        payload: dict[str, Any] = dict(event.payload or {})
        branch = event.branch_id

        if kind == "ProblemDecomposed":
            self._plan(payload)
            return
        line = self._stamp()
        if kind == "ProblemUnderstood":
            agent = payload.get("agent") or {}
            role = agent.get("role", "")
            line.append(f"{branch} ", style="bold")
            if role:
                line.append(f"{role} ", style=_ROLE_STYLE.get(role, ""))
            if agent.get("node_id"):
                line.append(f"({agent['node_id']}) ", style="dim")
            if agent.get("has_tools"):
                line.append("tools ", style="green")
            self._console.print(line)
        elif kind == "HypothesisCreated":
            line.append(f"  ⎿ {branch} ", style="dim")
            line.append("proposed", style="cyan")
            line.append(f"  round={payload.get('round')}", style="dim")
            self._console.print(line)
        elif kind in ("VerifierPassed", "VerifierFailed"):
            passed = kind == "VerifierPassed"
            line.append(f"  ⎿ {branch} ", style="dim")
            line.append("PASS" if passed else "FAIL", style="green" if passed else "red")
            feedback = payload.get("feedback") or []
            if feedback:
                line.append(f"  {str(feedback[0])[:90]}", style="dim")
            self._console.print(line)
        elif kind in ("ToolCalled", "ToolFailed"):
            line.append(f"  ⎿ {branch} ", style="dim")
            line.append(kind, style="green" if kind == "ToolCalled" else "red")
            self._console.print(line)
        elif kind == "SolutionPackaged" and branch != "plan":
            line.append(f"  ⎿ {branch} ", style="dim")
            line.append(f"answer={payload.get('final_answer')!r}", style="bold")
            self._console.print(line)

    def _plan(self, payload: dict[str, Any]) -> None:
        step = payload.get("step")
        if step == "combine":
            vote = payload.get("vote") or {}
            tally = ", ".join(f"{g['answer']}×{g['count']}" for g in vote.get("groups", []))
            self._console.print(
                self._stamp()
                .append("vote ", style="magenta bold")
                .append(f"→ {payload.get('winner')!r}   [{tally or 'all abstained'}]")
            )
            return
        if step == "retry":
            self._console.print(
                self._stamp()
                .append("retry ", style="red bold")
                .append(
                    f"#{payload['attempt']}/{payload['max_iterations']} after "
                    f"{payload['verifier']!r} FAILed → replaying {payload['replayed']}"
                )
            )
            return
        self._session.last_topology = payload
        _print_topology(self._console, payload)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _print_topology(console: Console, payload: dict[str, Any]) -> None:
    mode = payload.get("workflow_mode", "?")
    if payload.get("nodes"):
        title = f"{mode} · {payload.get('n_nodes')} nodes · answer={payload.get('answer_node')!r}"
    elif "outcome" in payload:
        caps = f"caps({payload.get('max_agents')}, {payload.get('max_depth')})"
        title = f"{mode} · {payload['outcome']} · {caps}"
    else:
        title = f"{mode} · {payload.get('n_branches')} branches"
    # graph_diagram only understands a node list; the fixed modes and dynamic each
    # carry their own shape, so pick the renderer the payload actually fits.
    if payload.get("nodes"):
        body = graphviz_layout(payload) or graph_diagram(payload)
    elif "outcome" in payload:
        body = dynamic_diagram(payload)
    else:
        body = fixed_diagram(payload)
    console.print(
        Panel(
            "\n".join(body) if body else "(no topology)",
            title=title,
            border_style="magenta",
            expand=False,
        )
    )


# ------------------------------------------------------------------------- running


def _view(problem: AimeProblem) -> ProblemView:
    # Gold stays out: the evaluator sees it, the run never does.
    return ProblemView(statement=problem.problem, domain=Domain.MATH)


def _run(session: Session, problem: AimeProblem, seed: int) -> None:
    config = session.config
    condition = config.evaluation.conditions[0]
    out = Path(f"runs/repl/{problem.id}-{session.runs:03d}")
    out.mkdir(parents=True, exist_ok=True)

    session.console.print(
        Text(f"\n▸ problem {problem.id}", style="bold")
        .append(f"  {_selection(config)}", style="magenta")
        .append(f"  {condition}  {config.solver.model}", style="dim")
    )
    inner = build_store(out / "traj.jsonl", out / "artifacts")
    store = LiveStore(inner, session)
    started = time.monotonic()
    try:
        runner = _RUNNERS.get(_selection(config))
        if runner is None:
            workflow = build_vanilla_workflow(
                config, condition=condition, session_id=str(problem.id), store=store, seed=seed
            )
            outcome = workflow.run(_view(problem))
            answer, branches = outcome.final_answer, 1
        else:
            result = runner(
                config,
                _view(problem),
                condition=condition,
                session_id=str(problem.id),
                store=store,
                seed=seed,
            )
            answer, branches = result.final_answer, len(result.branch_results)
    except (ValueError, WorkflowConfigError) as exc:
        # A rejected graph or a bad config is an answer to the question the user
        # asked, not a reason to lose the session.
        session.console.print(f"[red]refused:[/red] {exc}")
        return
    finally:
        inner.close()

    correct = check_aime_answer(answer, problem.gold_answer)
    mark, style = {
        True: ("CORRECT", "green"),
        False: ("WRONG", "red"),
        None: ("UNSCOREABLE", "yellow"),
    }[correct]
    summary = (
        f"{answer!r}  gold={problem.gold_answer}  {mark}   "
        f"{branches} branches · {time.monotonic() - started:.1f}s · {store.events} events"
    )
    session.console.print(Text("  ").append(summary, style=style))
    session.console.print(Text(f"  {out / 'traj.jsonl'}", style="dim"))
    session.last_summary = summary
    session.runs += 1


# ------------------------------------------------------------------------ commands


def _apply_live(config: WorkflowConfig, model: str) -> WorkflowConfig:
    base_url = os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not base_url or not api_key:
        raise WorkflowConfigError(
            "live mode needs OPENAI_BASE_URL and OPENAI_API_KEY (set -a; source .env; set +a)"
        )
    role = {
        "backend": "openai_compatible",
        "model": model,
        "base_url": base_url,
        "api_key": api_key,
    }
    return replace(
        config, solver=replace(config.solver, **role), verifier=replace(config.verifier, **role)
    )


def _set_field(config: WorkflowConfig, assignment: str) -> WorkflowConfig:
    """``a.b=c`` over the config, with the loader's own validation still applied."""

    if "=" not in assignment:
        raise WorkflowConfigError("expected key=value")
    key, _, raw = assignment.partition("=")
    key = key.strip()
    value: Any = raw.strip()
    if value.lower() in ("true", "false"):
        value = value.lower() == "true"
    elif value.lstrip("-").isdigit():
        value = int(value)
    else:
        try:
            value = float(value)
        except ValueError:
            pass

    head, _, tail = key.partition(".")
    if not hasattr(config, head):
        raise WorkflowConfigError(f"unknown field {head!r}")
    if tail:
        nested = getattr(config, head)
        if not hasattr(nested, tail):
            raise WorkflowConfigError(f"unknown field {key!r}")
        return replace(config, **{head: replace(nested, **{tail: value})})
    return replace(config, **{head: value})


def _help(console: Console) -> None:
    table = Table(show_header=False, box=None, padding=(0, 2))
    for command, what in [
        ("<id>", "run that AIME problem under the current settings"),
        ("/mode <name>", f"workflow mode: {', '.join(sorted(WORKFLOW_MODES))}"),
        ("/set k=v", "override a field, e.g. workflow.ensemble.n=5"),
        ("/config <path>", "load a different YAML config"),
        ("/live [model]", "use OPENAI_BASE_URL / OPENAI_API_KEY (default deepseek-chat)"),
        ("/graph", "draw the topology without running anything"),
        ("/last", "re-show the last run's topology, and its mermaid"),
        ("/help  /quit", ""),
    ]:
        table.add_row(Text(command, style="bold"), Text(what, style="dim"))
    console.print(table)


def _status(session: Session) -> Text:
    config = session.config
    line = Text()
    line.append(_selection(config), style="magenta")
    line.append(f" · {config.solver.backend}:{config.solver.model}", style="dim")
    line.append(f" · {config.evaluation.conditions[0]}", style="dim")
    if _selection(config) == "ensemble":
        line.append(f" · n={config.workflow.ensemble.branch_count()}", style="dim")
    elif config.workflow.mode == "custom":
        line.append(f" · {len(config.workflow.agents)} agents", style="dim")
    return line


def _dispatch(session: Session, line: str, problems: list[AimeProblem], seed: int) -> bool:
    """Handle one input line. Returns False to end the session."""

    console = session.console
    if not line.strip():
        return True
    if not line.startswith("/"):
        wanted = line.strip()
        match = next((p for p in problems if str(p.id) == wanted), None)
        if match is None:
            known = ", ".join(str(p.id) for p in problems[:5])
            console.print(f"[red]no problem {wanted!r}[/red] [dim](try {known}, …)[/dim]")
            return True
        _run(session, match, seed)
        return True

    command, _, rest = line.strip().partition(" ")
    rest = rest.strip()
    try:
        if command in ("/quit", "/exit", "/q"):
            return False
        if command == "/help":
            _help(console)
        elif command == "/mode":
            if rest not in WORKFLOW_MODES:
                raise WorkflowConfigError(
                    f"unknown mode {rest!r}; expected {sorted(WORKFLOW_MODES)}"
                )
            session.config = replace(
                session.config, workflow=replace(session.config.workflow, mode=rest)
            )
            console.print(_status(session))
        elif command == "/set":
            session.config = _set_field(session.config, rest)
            console.print(_status(session))
        elif command == "/config":
            session.config = load_config(Path(rest))
            console.print(_status(session))
        elif command == "/live":
            session.config = _apply_live(session.config, rest or "deepseek-chat")
            console.print(_status(session))
        elif command == "/graph":
            _dry_topology(session, problems, seed)
        elif command == "/last":
            if session.last_topology is None:
                console.print("[dim]nothing run yet[/dim]")
            else:
                _print_topology(console, session.last_topology)
                console.print(f"[dim]{session.last_summary}[/dim]")
                console.print(f"\n```mermaid\n{mermaid(session.last_topology)}\n```")
        else:
            console.print(f"[red]unknown command {command!r}[/red] [dim](/help)[/dim]")
    except (WorkflowConfigError, ValueError, OSError) as exc:
        # Every command failure is recoverable: the session keeps its state.
        console.print(f"[red]{type(exc).__name__}:[/red] {exc}")
    return True


def _dry_topology(session: Session, problems: list[AimeProblem], seed: int) -> None:
    """Show the topology a run *would* use, without spending a model call.

    Only ``custom`` has a complete authored topology before the run. ``auto`` must
    ask the model; presets are described by their configured counts.
    """

    config = session.config
    if config.workflow.mode == "custom":
        # Same conversion, caps, depths and answer rule the executor uses -- a preview
        # that computed any of them its own way would be a drawing of a different run.
        from alphaapollo.reasoning.workflows.config import MAX_CUSTOM_DEPTH, MAX_CUSTOM_NODES
        from alphaapollo.reasoning.workflows.graph import (
            _answer_node,
            _depths,
            nodes_from_specs,
            validate_graph,
        )

        nodes = nodes_from_specs(config.workflow.agents)
        result = validate_graph(nodes, max_agents=MAX_CUSTOM_NODES, max_depth=MAX_CUSTOM_DEPTH)
        if not result.ok:
            session.console.print("[red]invalid graph:[/red] " + "; ".join(result.errors))
            return
        depths = _depths(result.nodes)
        answer = _answer_node(result.nodes)
        answer_index = next(
            (i for i, n in enumerate(result.nodes) if answer is not None and n.id == answer.id),
            len(result.nodes) - 1,
        )
        payload = {
            "workflow_mode": "custom",
            "n_nodes": len(result.nodes),
            "answer_node": result.nodes[answer_index].id,
            "answer_branch_id": f"node-{answer_index}",
            "nodes": [
                {
                    "branch_id": f"node-{i}",
                    "id": n.id,
                    "role": n.role,
                    "depends_on": list(n.depends_on),
                    "depth": depths[n.id],
                    "model": n.model or config.solver.model,
                    "tools": None if n.tools is None else list(n.tools),
                    "system_prompt_override": n.system_prompt is not None,
                }
                for i, n in enumerate(result.nodes)
            ],
            "retry_policies": [
                {
                    "verifier": n.id,
                    "retry": list(n.on_fail.retry),
                    "max_iterations": n.on_fail.max_iterations,
                }
                for n in result.nodes
                if n.on_fail is not None
            ],
        }
        _print_topology(session.console, payload)
        return
    session.console.print(
        f"[dim]{_selection(config)}: shape is only known at run time or by preset[/dim]"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interactive reasoning-workflow shell")
    parser.add_argument(
        "--config", type=Path, default=Path("examples/reasoning/workflow_preset.yaml")
    )
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    console = Console()
    try:
        config = load_config(args.config)
        if args.live:
            config = _apply_live(config, args.model)
    except (WorkflowConfigError, OSError) as exc:
        console.print(f"[red]{exc}[/red]")
        return 2

    session = Session(config, console)
    problems = load_dataset(config.evaluation.dataset)

    console.print(
        Panel(
            Text("AlphaApollo reasoning shell", style="bold").append(
                f"\n{args.config}  ·  {config.evaluation.dataset}  ·  {len(problems)} problems"
                "\n/help for commands, /quit to leave",
                style="dim",
            ),
            border_style="cyan",
            expand=False,
        )
    )
    console.print(_status(session))

    history = Path.home() / ".alphaapollo_repl_history"
    prompt = PromptSession(
        history=FileHistory(str(history)),
        completer=WordCompleter(list(_COMMANDS) + [str(p.id) for p in problems], ignore_case=True),
    )
    while True:
        try:
            # patch_stdout keeps the prompt intact while a run streams above it.
            with patch_stdout():
                line = prompt.prompt("apollo> ")
        except KeyboardInterrupt:
            continue  # Ctrl-C abandons the line, not the session
        except EOFError:
            break
        if not _dispatch(session, line, problems, args.seed):
            break
    console.print("[dim]bye[/dim]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
