"""The Workbench's pieces: run list, task panel, round stream, provenance.

Each takes the display model ``run_view`` builds and returns an HTML fragment.
Plain strings and no template engine, because every value is either a number the
loop computed or text a model wrote, and the second kind is why everything user
supplied goes through ``esc``: a proposal's reason is arbitrary text from an LLM,
and it is shown verbatim.

**The visual language is RhineDataLab's** (design.md 3.3 says to borrow it):
cards on a grid canvas, arranged in workflow lanes and joined by connection
lines, entering with a staggered rise; pill status badges in semantic colour;
soft layered elevation on generous radii; an archive tray for the cards that were
cancelled rather than run; and one overview chart above the stream. Its tokens
are copied outright -- the #f5f5f7 ground, the glass panels, the green/amber/gray
semantics, the 420ms cubic-bezier -- so the two read as the same product.

What is *not* borrowed is its content model. There, a card is a task a manager
dispatched. Here, a card is one stage of one round the loop actually recorded, so
the lane stops where the run stopped.
"""

from __future__ import annotations

import html
from pathlib import Path

from alphaapollo.workflows.bio.ui.run_view import METRICS
from alphaapollo.workflows.bio.ui.state import href

STYLE = """
:root {
  --bg: #f5f5f7; --panel: rgba(255,255,255,0.85); --panel-solid: #ffffff;
  --panel-2: #f8f9fa; --line: rgba(0,0,0,0.06); --line-bright: rgba(0,0,0,0.12);
  --text: #1d1d1f; --text-2: #3a3a3c; --muted: #6e6e73; --muted-light: #86868b;
  --green: #22c55e; --blue: #3b82f6; --amber: #f59e0b; --gray: #9ca3af;
  --purple: #8b5cf6; --cyan: #06b6d4;
  --grid: rgba(0,0,0,0.045);
  --shadow-sm: 0 1px 2px rgba(0,0,0,0.04), 0 1px 3px rgba(0,0,0,0.06);
  --shadow: 0 1px 3px rgba(0,0,0,0.06), 0 4px 12px rgba(0,0,0,0.04);
  --shadow-md: 0 4px 12px rgba(0,0,0,0.08), 0 2px 4px rgba(0,0,0,0.04);
  --shadow-lg: 0 8px 24px rgba(0,0,0,0.10), 0 2px 8px rgba(0,0,0,0.04);
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #0d0e11; --panel: rgba(28,30,36,0.82); --panel-solid: #1c1e24;
    --panel-2: #23262e; --line: rgba(255,255,255,0.08); --line-bright: rgba(255,255,255,0.16);
    --text: #f2f3f5; --text-2: #d6d8dd; --muted: #9aa0aa; --muted-light: #7d838d;
    --green: #4ade80; --blue: #60a5fa; --amber: #fbbf24; --gray: #8b919b;
    --purple: #a78bfa; --cyan: #22d3ee;
    --grid: rgba(255,255,255,0.05);
    --shadow-sm: 0 1px 2px rgba(0,0,0,0.4);
    --shadow: 0 2px 8px rgba(0,0,0,0.45);
    --shadow-md: 0 6px 18px rgba(0,0,0,0.5);
    --shadow-lg: 0 12px 32px rgba(0,0,0,0.55);
  }
}
* { box-sizing: border-box; }
body {
  margin: 0; color: var(--text); background: var(--bg);
  background-image: linear-gradient(var(--grid) 1px, transparent 1px),
                    linear-gradient(90deg, var(--grid) 1px, transparent 1px);
  background-size: 32px 32px;
  font: 15px/1.55 Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  -webkit-font-smoothing: antialiased;
}
code, .mono, .num { font-family: "SFMono-Regular", ui-monospace, Consolas, monospace; }
.num { font-variant-numeric: tabular-nums; }
a { color: inherit; }

.wrap { display: grid; grid-template-columns: 310px minmax(0, 1fr); gap: 22px;
        max-width: 1320px; margin: 0 auto; padding: 24px 22px 64px; align-items: start; }
.col { display: flex; flex-direction: column; gap: 16px; }
.side { position: sticky; top: 24px; }
@media (max-width: 900px) { .wrap { grid-template-columns: 1fr; } .side { position: static; } }

.panel { background: var(--panel); backdrop-filter: blur(12px);
         border: 1px solid var(--line); border-radius: 16px; padding: 16px 18px;
         box-shadow: var(--shadow); }
h1 { font-size: 19px; margin: 0; letter-spacing: -0.02em; font-weight: 650; }
h2 { font-size: 10px; margin: 0 0 12px; text-transform: uppercase; letter-spacing: 0.11em;
     color: var(--muted-light); font-weight: 650; }
h3 { font-size: 9px; margin: 0 0 6px; text-transform: uppercase; letter-spacing: 0.12em;
     color: var(--muted-light); font-weight: 650; }
.sub { color: var(--muted); font-size: 13px; margin: 4px 0 0; }

.pill { display: inline-flex; align-items: center; gap: 5px; border-radius: 999px;
        padding: 2px 10px; font-size: 11.5px; font-weight: 550; letter-spacing: 0.01em;
        border: 1px solid var(--line-bright); color: var(--muted); background: var(--panel-2); }
.pill::before { content: ""; width: 6px; height: 6px; border-radius: 999px;
                background: currentColor; }
.pill.plain::before { display: none; }
.pill.scored { color: var(--green);
               border-color: color-mix(in srgb, var(--green) 35%, transparent);
               background: color-mix(in srgb, var(--green) 10%, transparent); }
.pill.rejected { color: var(--amber);
                 border-color: color-mix(in srgb, var(--amber) 35%, transparent);
                 background: color-mix(in srgb, var(--amber) 10%, transparent); }
.pill.free { color: var(--gray); border-color: var(--line-bright); }
.pills { display: flex; flex-wrap: wrap; gap: 7px; }

.runs { display: flex; flex-direction: column; gap: 3px; max-height: 38vh; overflow-y: auto;
        margin: 0 -6px; padding: 0 6px; }
.runs a { display: flex; justify-content: space-between; gap: 8px; padding: 7px 10px;
          border-radius: 10px; text-decoration: none; font-size: 13px; color: var(--muted);
          transition: background 160ms ease, color 160ms ease; }
.runs a:hover { background: var(--panel-2); color: var(--text); }
.runs a.on { background: color-mix(in srgb, var(--blue) 12%, transparent); color: var(--text);
             font-weight: 600; }
dl { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 8px 14px; margin: 0;
     font-size: 13px; }
dt { color: var(--muted-light); }
dd { margin: 0; word-break: break-word; color: var(--text-2); }

/* Run tape: the whole run's shape in one glance. */
.tape { display: flex; gap: 4px; flex-wrap: wrap; margin-top: 12px; }
.tape i { width: 15px; height: 15px; border-radius: 5px; background: var(--gray); opacity: 0.5;
          display: block; }
.tape i.scored { background: var(--green); opacity: 1; }
.tape i.rejected { background: var(--amber); opacity: 0.9; }

/* Overview chart: the objective, round by round. */
.bars { display: flex; flex-direction: column; gap: 9px; }
.bar { display: grid; grid-template-columns: 128px minmax(0, 1fr) 62px; gap: 12px;
       align-items: center; font-size: 12.5px; }
.bar .who { color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.bar .track { height: 9px; border-radius: 999px; background: var(--panel-2);
              border: 1px solid var(--line); overflow: hidden; }
.bar .fill { display: block; height: 100%; border-radius: 999px; background: var(--blue);
             transform-origin: left; animation: grow 620ms cubic-bezier(0.2,0.85,0.25,1) both; }
.bar.best .fill { background: var(--green); }
.bar .val { text-align: right; color: var(--text-2); }
@keyframes grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }

/* The stream: one lane per round, cards joined by connection lines. */
.lane { display: grid; grid-template-columns: 92px minmax(0, 1fr); gap: 14px;
        padding: 14px 0; border-top: 1px dashed var(--line); }
.lane:first-of-type { border-top: 0; padding-top: 4px; }
.lane-label { display: flex; flex-direction: column; gap: 7px; align-items: flex-start;
              padding-top: 10px; }
.lane-no { font-size: 10px; text-transform: uppercase; letter-spacing: 0.12em;
           color: var(--muted-light); font-weight: 650; }
.flow { display: grid; grid-template-columns: minmax(0, 1.15fr) 26px minmax(0, 0.85fr)
        26px minmax(0, 1.25fr); align-items: stretch; }
@media (max-width: 1080px) {
  .lane { grid-template-columns: 1fr; }
  .flow { grid-template-columns: 1fr; gap: 10px; }
  .link { display: none; }
}
.node { background: var(--panel-solid); border: 1px solid var(--line); border-radius: 14px;
        padding: 11px 13px; box-shadow: var(--shadow-sm);
        animation: rise 420ms cubic-bezier(0.2,0.85,0.25,1) both;
        animation-delay: calc(var(--i, 0) * 45ms);
        transition: box-shadow 320ms ease, transform 320ms ease, border-color 320ms ease; }
.node:hover { box-shadow: var(--shadow-md); transform: translateY(-2px);
              border-color: var(--line-bright); }
.node.dim { background: var(--panel-2); border-style: dashed; box-shadow: none; }
.node.dim:hover { transform: none; box-shadow: none; }
@keyframes rise { from { opacity: 0; transform: translateY(12px) scale(0.985); }
                  to { opacity: 1; transform: translateY(0) scale(1); } }
.link { align-self: center; height: 2px; background: var(--line-bright); position: relative;
        margin: 0 5px; }
.link::after { content: ""; position: absolute; right: -1px; top: -3px;
               border-left: 7px solid var(--line-bright);
               border-top: 4px solid transparent; border-bottom: 4px solid transparent; }
.link.broken { background: repeating-linear-gradient(90deg, var(--line-bright) 0 4px,
               transparent 4px 8px); }
.link.broken::after { border-left-color: transparent; }

.pert { font-size: 14px; margin: 0 0 2px; color: var(--text); }
.pert b { font-weight: 600; }
.why { color: var(--muted); font-size: 12.5px; margin: 7px 0 0; }
.why.verdict { color: var(--amber); }
.foot { color: var(--muted-light); font-size: 11.5px; margin: 6px 0 0; }
.small { font-size: 11.5px; word-break: break-all; color: var(--text-2); }

.metrics { display: flex; flex-wrap: wrap; gap: 7px; }
.metric { border: 1px solid var(--line); border-radius: 10px; padding: 6px 10px; min-width: 104px;
          background: var(--panel-2); }
.metric.obj { border-color: color-mix(in srgb, var(--blue) 40%, transparent);
              background: color-mix(in srgb, var(--blue) 9%, transparent); }
.metric.lead { border-color: color-mix(in srgb, var(--green) 45%, transparent);
               background: color-mix(in srgb, var(--green) 11%, transparent); }
.metric .name { display: block; font-size: 10px; color: var(--muted-light);
                letter-spacing: 0.04em; }
.metric .val { font-size: 15px; font-weight: 550; }
.metric .best { display: block; font-size: 10px; color: var(--green); font-weight: 600; }

/* Archive tray: the rounds that cost nothing, folded away but never dropped. */
details.tray { margin-top: 14px; border: 1px dashed var(--line-bright); border-radius: 14px;
               background: var(--panel-2); padding: 0 14px; }
details.tray > summary { cursor: pointer; padding: 11px 0; font-size: 12.5px;
                         color: var(--muted); list-style: none; display: flex; gap: 8px;
                         align-items: center; }
details.tray > summary::-webkit-details-marker { display: none; }
details.tray > summary::before { content: "▸"; transition: transform 160ms ease;
                                 color: var(--muted-light); }
details.tray[open] > summary::before { transform: rotate(90deg); }
details.tray .lane { border-top-color: var(--line); }
details.tray .lane:first-of-type { border-top: 1px dashed var(--line); }

table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
td { padding: 4px 0; color: var(--text-2); }
td.r { text-align: right; color: var(--muted); }
.scroll { overflow-x: auto; }
@media (prefers-reduced-motion: reduce) {
  * { animation: none !important; transition: none !important; }
}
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
        f"<span>{esc(run.parent.name)}</span>"
        f"<span class=mono style='color:var(--muted-light)'>{esc(run.name)}</span></a>"
        for run in runs
    )
    return f"<h2>Runs ({len(runs)})</h2><div class=runs>{items}</div>"


def task_panel(view: dict) -> str:
    """The task as it was put to the proposer (design.md 7.1)."""
    listed = "candidates listed" if view["mode"] == "listed" else "candidates withheld"
    tape = "".join(f'<i class="{one["status"]}"></i>' for one in view["rounds"])
    return f"""<h2>Task</h2>
<dl>
  <dt>task</dt><dd>{esc(view["task"])} perturbation</dd>
  <dt>mode</dt><dd>{esc(view["mode"])} &mdash; {listed}</dd>
  <dt>objective</dt><dd class=mono>{esc(", ".join(view["objective"]))}</dd>
  <dt>system</dt><dd>{esc(view["system"])}</dd>
  <dt>control</dt><dd class=mono>{esc(view["control"])}</dd>
  <dt>scorable</dt><dd class=num>{view["candidates"]:,}</dd>
</dl>
<div class=tape title="every round in order">{tape}</div>"""


def overview(view: dict) -> str:
    """One chart: the objective, round by round, longest bar first in the eye.

    Scaled within the run, because the objective's units differ by task and only
    the comparison between these rounds is meaningful here.
    """
    objective = view["objective"][0]
    scored = [one for one in view["rounds"] if one["status"] == "scored"]
    values = [
        (one, dict((name, value) for name, value, _ in one["metrics"]).get(objective, 0.0))
        for one in scored
    ]
    if not values:
        return ""
    top = max(value for _, value in values) or 1.0
    bars = "".join(
        f'<div class="bar {"best" if objective in one["leads"] else ""}">'
        f'<span class=who title="{esc(one["pert"])}">{esc(one["pert"])}</span>'
        f'<span class=track><span class=fill style="width:{100 * value / top:.1f}%;'
        f'animation-delay:{index * 60}ms"></span></span>'
        f'<span class="val num mono">{esc(_number(objective, value))}</span></div>'
        for index, (one, value) in enumerate(values)
    )
    has_lead = any(objective in one["leads"] for one, _ in values)
    note = "Scaled within this run." + (" Green is the best of it." if has_lead else "")
    return f"<h2>{esc(objective)} by round</h2><div class=bars>{bars}</div><p class=foot>{note}</p>"


def _metric(name: str, value: float, is_objective: bool, leading: bool) -> str:
    classes = "metric" + (" obj" if is_objective else "") + (" lead" if leading else "")
    best = "<span class=best>best of run</span>" if leading else ""
    return (
        f'<div class="{classes}" title="{esc(METRICS[name])}">'
        f"<span class=name>{esc(name)}</span>"
        f'<span class="val num mono">{esc(_number(name, value))}</span>{best}</div>'
    )


def _node(title: str, body: str, dim: bool = False, index: int = 0) -> str:
    return (
        f'<article class="node {"dim" if dim else ""}" style="--i:{index}">'
        f"<h3>{esc(title)}</h3>{body}</article>"
    )


def _lane(one: dict, index: int) -> str:
    """One round as a lane of connected cards: propose -> predict -> score.

    The connector between two cards is solid only where the round actually got
    there. A refused round shows the line breaking after propose, because the
    Virtual Cell was never called -- there is no card to draw and pretending
    otherwise is the one thing this page is built not to do.
    """
    fields = " ".join(
        f"<b>{esc(name)}</b>=<span class=mono>{esc(value)}</span>" for name, value in one["fields"]
    )
    rationale = f"<p class=why>{esc(one['rationale'])}</p>" if one["rationale"] else ""
    nodes = [_node("propose", f"<p class=pert>{fields}</p>{rationale}", index=index)]

    if one["status"] == "scored":
        artifact = Path(one["artifact"]).name if one["artifact"] else "not recorded"
        nodes.append(
            _node(
                "predict",
                f'<p class="mono small">{esc(artifact)}</p>'
                f"<p class=foot>by <b>{esc(one['backend'] or '--')}</b></p>",
                index=index + 1,
            )
        )
        metrics = "".join(
            _metric(name, value, is_objective, name in one["leads"])
            for name, value, is_objective in one["metrics"]
        )
        nodes.append(_node("score", f"<div class=metrics>{metrics}</div>", index=index + 2))
        links = ['<div class="link"></div>', '<div class="link"></div>']
    else:
        nodes.append(_node("predict", "<p class=foot>never called</p>", dim=True, index=index + 1))
        nodes.append(
            _node("score", f'<p class="why verdict">{esc(one["verdict"])}</p>', True, index + 2)
        )
        links = ['<div class="link broken"></div>', '<div class="link broken"></div>']

    return f"""<section class=lane>
  <div class=lane-label>
    <span class=lane-no>round {one["round"]}</span>
    <span class="pill {one["status"]}">{one["status"]}</span>
  </div>
  <div class=flow>{nodes[0]}{links[0]}{nodes[1]}{links[1]}{nodes[2]}</div>
</section>"""


def stream(view: dict) -> str:
    """Every round the loop recorded, refusals included (design.md 7.2).

    The refusals are half the evidence: what a proposer asked for and was told is
    what the next round was reasoned from, and a stream of only the scored rounds
    would show a run that never happened. Free misses go to the tray rather than
    the stream -- they cost no budget, which is exactly what a tray means -- but
    they are folded, never dropped.
    """
    tally = view["tally"]
    charged = [one for one in view["rounds"] if one["status"] != "free"]
    free = [one for one in view["rounds"] if one["status"] == "free"]

    tray = ""
    if free:
        tray = (
            f"<details class=tray><summary>{len(free)} refused for free &mdash; "
            "outside the scorable set, so the loop asked again without spending a round"
            "</summary>" + "".join(_lane(one, 0) for one in free) + "</details>"
        )
    return (
        f"<h2>Rounds &mdash; {tally['spent']} spent, {tally['scored']} scored</h2>"
        # design.md 3.3 borrows RhineDataLab's Run -> Asset -> Claim -> Review
        # chain. Three of those four exist in a v1 run; saying so is better than
        # drawing a Review stage that no run has ever filled.
        "<p class=sub>Each round runs <b>propose &rarr; predict &rarr; score</b>. There is no "
        "review stage yet &mdash; nothing here has been checked by a second reader.</p>"
        + "".join(_lane(one, index) for index, one in enumerate(charged))
        + tray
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
