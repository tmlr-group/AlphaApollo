"""The Workbench's pieces: run list, task panel, round timeline, provenance.

Each takes the display model ``run_view`` builds and returns an HTML fragment.
Plain strings and no template engine, because every value is either a number the
loop computed or text a model wrote, and the second kind is why everything user
supplied goes through ``esc``: a proposal's reason is arbitrary text from an LLM,
and it is shown verbatim.
"""

from __future__ import annotations

import html
from pathlib import Path

from alphaapollo.workflows.bio.ui.run_view import METRICS
from alphaapollo.workflows.bio.ui.state import href

# A readout, not a document: ink stays quiet, the accent is spent only on what
# the run was optimising, and status colour is separate from the accent so a
# scored round and a leading metric never read as the same thing.
STYLE = """
:root {
  --ground: #f6f7f9; --panel: #ffffff; --line: #dfe3ea;
  --ink: #171b21; --dim: #626b7a; --faint: #9aa3b1;
  --accent: #0f6f6a; --scored: #1f7a4d; --rejected: #9a6510; --free: #7c8494;
  --lead: #0f6f6a1a;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --ground: #0f1216; --panel: #161a20; --line: #262c35;
    --ink: #e6e9ee; --dim: #9aa3b1; --faint: #6a7382;
    --accent: #4fd1c5; --scored: #5fc98b; --rejected: #d9a441; --free: #6a7382;
    --lead: #4fd1c521;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--ground); color: var(--ink);
  font: 15px/1.55 ui-sans-serif, -apple-system, "Segoe UI", Roboto, sans-serif;
}
code, .mono, .num { font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
.num { font-variant-numeric: tabular-nums; }
a { color: inherit; }
.wrap { display: grid; grid-template-columns: 320px minmax(0, 1fr); gap: 20px;
        max-width: 1240px; margin: 0 auto; padding: 20px; align-items: start; }
.col { display: flex; flex-direction: column; gap: 14px; }
.side { position: sticky; top: 20px; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 8px;
        padding: 14px 16px; }
h1 { font-size: 17px; margin: 0; letter-spacing: -0.01em; }
h2 { font-size: 11px; margin: 0 0 10px; text-transform: uppercase;
     letter-spacing: 0.09em; color: var(--faint); font-weight: 600; }
.sub { color: var(--dim); font-size: 13px; margin: 3px 0 0; }
.pills { display: flex; flex-wrap: wrap; gap: 6px; }
.pill { border: 1px solid var(--line); border-radius: 999px; padding: 1px 9px;
        font-size: 12px; color: var(--dim); }
.pill.scored { color: var(--scored); border-color: currentColor; }
.pill.rejected { color: var(--rejected); border-color: currentColor; }
.pill.free { color: var(--free); }
.runs { display: flex; flex-direction: column; gap: 2px; max-height: 40vh; overflow-y: auto; }
.runs a { display: block; padding: 5px 8px; border-radius: 6px; text-decoration: none;
          font-size: 13px; color: var(--dim); }
.runs a:hover { background: var(--ground); }
.runs a.on { background: var(--lead); color: var(--ink); font-weight: 600; }
dl { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 6px 14px; margin: 0;
     font-size: 13px; }
dt { color: var(--faint); }
dd { margin: 0; word-break: break-word; }
.round { background: var(--ground); padding: 11px 13px; margin-top: 10px; }
.round.free { opacity: 0.6; }
.round header { display: flex; gap: 8px; align-items: center; margin-bottom: 9px; }
.no { color: var(--faint); font-size: 11px; text-transform: uppercase; letter-spacing: 0.09em; }
.chain { display: grid; gap: 12px;
         grid-template-columns: minmax(0, 1.2fr) minmax(0, 0.8fr) minmax(0, 1.3fr); }
@media (max-width: 900px) { .chain { grid-template-columns: 1fr; } }
.stage { border-left: 2px solid var(--accent); padding-left: 10px; }
.stage.broken { border-left: 2px dashed var(--line); }
.stage h3 { font-size: 10px; margin: 0 0 5px; text-transform: uppercase;
            letter-spacing: 0.1em; color: var(--faint); font-weight: 600; }
.stage p:first-of-type { margin-top: 0; }
.small { font-size: 12px; word-break: break-all; }
.pert { font-size: 14px; margin: 0; }
.pert b { font-weight: 600; }
.metrics { display: flex; flex-wrap: wrap; gap: 8px; margin: 8px 0 0; }
.metric { border: 1px solid var(--line); border-radius: 6px; padding: 5px 9px; min-width: 116px; }
.metric.obj { border-color: var(--accent); background: var(--lead); }
.metric .name { display: block; font-size: 11px; color: var(--faint); }
.metric .val { font-size: 15px; }
.metric .best { font-size: 11px; color: var(--accent); }
.why { color: var(--dim); font-size: 13px; margin: 8px 0 0; }
.why.verdict { color: var(--rejected); }
.foot { color: var(--faint); font-size: 12px; margin: 6px 0 0; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
td { padding: 3px 0; }
td.r { text-align: right; color: var(--dim); }
.scroll { overflow-x: auto; }
"""


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _number(name: str, value: float) -> str:
    if name.startswith("effect"):
        return f"{value:.2f}"
    if name == "pearson_delta":
        return f"{value:+.3f}"
    return f"{value:.3f}"


def _size(count: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if count < 1024 or unit == "GB":
            return f"{count:,.0f} {unit}" if unit == "B" else f"{count:.1f} {unit}"
        count /= 1024
    return ""


def run_list(runs: list[Path], current: Path | None) -> str:
    """Every run found, newest first, the open one marked."""
    if not runs:
        return "<h2>Runs</h2><p class=sub>No run directories here yet.</p>"
    items = "".join(
        f'<a class="{"on" if run == current else ""}" href="{esc(href(run))}">'
        f"{esc(run.parent.name)} <span class=mono>{esc(run.name)}</span></a>"
        for run in runs
    )
    return f"<h2>Runs ({len(runs)})</h2><div class=runs>{items}</div>"


def task_panel(view: dict) -> str:
    """The task as it was put to the proposer (design.md 7.1)."""
    objective = ", ".join(view["objective"])
    listed = "candidates listed" if view["mode"] == "listed" else "candidates withheld"
    return f"""<h2>Task</h2>
<dl>
  <dt>task</dt><dd>{esc(view["task"])} perturbation</dd>
  <dt>mode</dt><dd>{esc(view["mode"])} &mdash; {listed}</dd>
  <dt>objective</dt><dd class=mono>{esc(objective)}</dd>
  <dt>system</dt><dd>{esc(view["system"])}</dd>
  <dt>control</dt><dd class=mono>{esc(view["control"])}</dd>
  <dt>scorable</dt><dd class=num>{view["candidates"]:,}</dd>
</dl>"""


def _metric(name: str, value: float, is_objective: bool, leading: bool) -> str:
    best = "<span class=best>best of the run</span>" if leading else ""
    return (
        f'<div class="metric {"obj" if is_objective else ""}" title="{esc(METRICS[name])}">'
        f"<span class=name>{esc(name)}</span>"
        f'<span class="val num mono">{esc(_number(name, value))}</span> {best}</div>'
    )


def _stage(name: str, body: str, broken: bool = False) -> str:
    return (
        f'<section class="stage {"broken" if broken else ""}"><h3>{esc(name)}</h3>{body}</section>'
    )


def _round(one: dict) -> str:
    """One round as a card carrying its own input, asset and claim.

    The card is RhineDataLab's shape (design.md 3.3): a round's proposal, what it
    produced and what is claimed from it belong together, because that is the
    unit a reader checks. A refused round shows the chain stopping at the input
    rather than an empty slot -- nothing was computed, so nothing is displayed as
    though it were.
    """
    fields = " ".join(
        f"<b>{esc(name)}</b>=<span class=mono>{esc(value)}</span>" for name, value in one["fields"]
    )
    rationale = f"<p class=why>{esc(one['rationale'])}</p>" if one["rationale"] else ""
    stages = [_stage("input", f"<p class=pert>{fields}</p>{rationale}")]

    if one["status"] == "scored":
        artifact = Path(one["artifact"]).name if one["artifact"] else "not recorded"
        stages.append(
            _stage(
                "asset",
                f'<p class="mono small">{esc(artifact)}</p>'
                f"<p class=foot>predicted by <b>{esc(one['backend'] or '--')}</b></p>",
            )
        )
        metrics = "".join(
            _metric(name, value, is_objective, name in one["leads"])
            for name, value, is_objective in one["metrics"]
        )
        stages.append(_stage("claim", f"<div class=metrics>{metrics}</div>"))
    else:
        stages.append(
            _stage("asset", "<p class=foot>refused before the Virtual Cell ran</p>", broken=True)
        )
        stages.append(_stage("claim", f'<p class="why verdict">{esc(one["verdict"])}</p>', True))

    return f"""<article class="card round {one["status"]}">
  <header>
    <span class="no num">round {one["round"]}</span>
    <span class="pill {one["status"]}">{one["status"]}</span>
  </header>
  <div class=chain>{"".join(stages)}</div>
</article>"""


def timeline(view: dict) -> str:
    """Every round the loop recorded, refusals included (design.md 7.2).

    The refusals are half the evidence: what a proposer asked for and was told is
    what the next round was reasoned from, and a timeline of only the scored
    rounds would show a run that never happened. Free misses are dimmed rather
    than hidden -- they cost nothing but they are still what the model proposed.
    """
    tally = view["tally"]
    free = f", {tally['free']} refused free" if tally["free"] else ""
    return (
        f"<h2>Rounds &mdash; {tally['spent']} spent, {tally['scored']} scored{free}</h2>"
        # design.md 3.3 borrows RhineDataLab's Run -> Asset -> Claim -> Review
        # chain. Three of those four exist in a v1 run; saying so is better than
        # drawing a Review stage that no run has ever filled.
        "<p class=sub>Each round is <b>input &rarr; asset &rarr; claim</b>. There is no "
        "review stage yet &mdash; nothing here has been checked by a second reader.</p>"
        + "".join(_round(one) for one in view["rounds"])
    )


def provenance(view: dict) -> str:
    """Where the numbers came from (design.md 7.2).

    ``vc`` is the load-bearing field: ``fake`` is a seeded stand-in, ``released``
    reads Arc's published predictions, and only ``real`` ran the checkpoint here.
    A screenshot without it says nothing about whether a model was involved.
    """
    files = "".join(
        f'<tr><td class=mono>{esc(name)}</td><td class="r num">{esc(_size(size))}</td></tr>'
        for name, size in view["artifacts"]
    )
    return f"""<h2>Provenance</h2>
<dl>
  <dt>predictor</dt><dd>{esc(view["vc"])}</dd>
  <dt>proposer</dt><dd>{esc(view["proposer"])}</dd>
  <dt>data</dt><dd class=mono>{esc(view["adata"])}</dd>
  <dt>checkpoint</dt><dd class=mono>{esc(view["model_dir"] or "--")}</dd>
  <dt>run dir</dt><dd class=mono>{esc(view["run_dir"])}</dd>
</dl>
<div class=scroll><table>{files}</table></div>"""


def page(title: str, left: str, right: str) -> str:
    return f"""<!doctype html>
<html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1">
<title>{esc(title)}</title><style>{STYLE}</style></head>
<body><div class=wrap>
  <div class="col side">{left}</div>
  <div class=col>{right}</div>
</div></body></html>"""
