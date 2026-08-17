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
.pill.accepted { color: var(--green);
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
.tape i.accepted { background: var(--green); opacity: 1; }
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
.evidence-meter { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 9px;
                  margin-top: 10px; }
.evidence-meter div { border: 1px solid var(--line); background: var(--panel-2);
                      border-radius: 11px; padding: 8px 10px; }
.evidence-meter b { display: block; font-size: 17px; color: var(--cyan); }
.evidence-meter span { display: block; color: var(--muted); font-size: 10px; }
.gene-list { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }
.gene-list code { padding: 2px 6px; border-radius: 7px; background: var(--panel-2);
                  border: 1px solid var(--line); font-size: 10.5px; }
@media (prefers-reduced-motion: reduce) {
  * { animation: none !important; transition: none !important; }
}

/* Apollo evolution cockpit. The earlier rules remain the compact fallback for
   legacy runs; these additions own the STATE demo's graph and revision trail. */
:root {
  --bg: #070b14; --panel: rgba(13,20,35,.78); --panel-solid: #111a2b;
  --panel-2: #0c1423; --line: rgba(148,163,184,.13);
  --line-bright: rgba(148,163,184,.28); --text: #f3f7ff;
  --text-2: #d8e1f0; --muted: #8d9bb0; --muted-light: #687990;
  --green: #43f5a6; --blue: #638cff; --amber: #ffb454;
  --purple: #b278ff; --cyan: #42d8ff; --grid: rgba(99,140,255,.045);
}
body {
  min-height: 100vh;
  background:
    radial-gradient(circle at 77% -10%, rgba(99,140,255,.18), transparent 34rem),
    radial-gradient(circle at 22% 15%, rgba(66,216,255,.08), transparent 28rem),
    #070b14;
  background-attachment: fixed;
}
body::before { content:""; position:fixed; inset:0; pointer-events:none; opacity:.35;
  background-image: linear-gradient(var(--grid) 1px, transparent 1px),
                    linear-gradient(90deg,var(--grid) 1px,transparent 1px);
  background-size:32px 32px; mask-image:linear-gradient(to bottom,#000,transparent 72%); }
.wrap { max-width: 1540px; grid-template-columns: 286px minmax(0,1fr); gap:18px;
        padding:20px 20px 72px; }
.panel { background:var(--panel); border-color:var(--line); border-radius:20px;
         box-shadow:0 18px 55px rgba(0,0,0,.22); backdrop-filter:blur(18px); }
.col:not(.side) > .panel:first-child { position:relative; overflow:hidden; padding:26px 28px; }
.col:not(.side) > .panel:first-child::after { content:""; position:absolute;
  width:260px; height:260px; border-radius:50%; right:-80px; top:-160px;
  background:radial-gradient(circle,rgba(66,216,255,.22),transparent 70%); }
.hero-kicker { color:var(--cyan); font:700 10px/1 ui-monospace,monospace;
               letter-spacing:.18em; margin-bottom:10px; }
.live-dot { display:inline-block; width:7px; height:7px; border-radius:50%;
            background:var(--green); margin-right:9px; box-shadow:0 0 0 5px rgba(67,245,166,.09),
            0 0 18px var(--green); animation:pulse 2s ease-in-out infinite; }
.hero-title { font-size:clamp(25px,3vw,42px); font-weight:720; letter-spacing:-.045em;
              background:linear-gradient(110deg,#fff 35%,#a7c7ff 78%);
              -webkit-background-clip:text; color:transparent; }
.hero-sub { max-width:780px; font-size:14px; }
@keyframes pulse { 50% { opacity:.55; transform:scale(.82); } }

.workflow-shell { position:relative; overflow:hidden; border:1px solid rgba(99,140,255,.22);
  border-radius:18px; padding:20px; margin-top:14px;
  background:linear-gradient(145deg,rgba(99,140,255,.07),rgba(66,216,255,.025)); }
.workflow-shell::before { content:""; position:absolute; inset:0; pointer-events:none;
  background:linear-gradient(90deg,transparent,rgba(66,216,255,.045),transparent);
  transform:translateX(-100%); animation:scan 6s ease-in-out infinite; }
@keyframes scan { 55%,100% { transform:translateX(100%); } }
.bio-visual-flow { display:grid; grid-template-columns:minmax(0,1fr) 42px minmax(0,1.1fr)
  42px minmax(0,1fr); align-items:center; gap:0; margin:16px 0 20px; }
.bio-stage { min-height:190px; position:relative; overflow:hidden; display:flex;
  flex-direction:column; align-items:center; justify-content:center; padding:15px;
  border:1px solid var(--line); border-radius:17px;
  background:radial-gradient(circle at 50% 35%,rgba(66,216,255,.08),transparent 62%),
             rgba(6,12,23,.72); }
.bio-stage::after { content:""; position:absolute; inset:auto 10% 0; height:1px;
  background:linear-gradient(90deg,transparent,var(--cyan),transparent); opacity:.38; }
.bio-stage h3 { margin:8px 0 2px; color:var(--text); font-size:12px; letter-spacing:.05em; }
.bio-stage p { margin:0; color:var(--muted); font-size:10px; text-align:center; }
.bio-connector { position:relative; height:2px;
  background:linear-gradient(90deg,var(--blue),var(--cyan)); opacity:.7; }
.bio-connector::after { content:""; position:absolute; right:-1px; top:-4px;
  border-left:8px solid var(--cyan); border-top:5px solid transparent;
  border-bottom:5px solid transparent; }
.bio-connector i { position:absolute; width:7px; height:7px; top:-2px; border-radius:50%;
  background:#fff; box-shadow:0 0 12px var(--cyan); animation:signal 2.4s linear infinite; }
@keyframes signal { from { left:0; opacity:0; } 15%,80% { opacity:1; }
  to { left:calc(100% - 7px); opacity:0; } }
.dna-svg { width:142px; height:104px; overflow:visible; }
.dna-svg .strand { fill:none; stroke-width:3; stroke-linecap:round;
  stroke-dasharray:8 6; animation:dna-flow 5s linear infinite; }
.dna-svg .strand.a { stroke:var(--cyan); }
.dna-svg .strand.b { stroke:var(--purple); animation-direction:reverse; }
.dna-svg .pair { stroke:rgba(216,225,240,.42); stroke-width:1.3;
  transform-box:fill-box; transform-origin:center; animation:base-pulse 2.2s ease-in-out infinite; }
.dna-svg .pair:nth-child(2n) { animation-delay:-1.1s; }
@keyframes dna-flow { to { stroke-dashoffset:-84; } }
@keyframes base-pulse { 50% { opacity:.34; transform:scaleX(.82); } }
.vc-stage { border-color:rgba(178,120,255,.3);
  background:radial-gradient(circle at 50% 42%,rgba(178,120,255,.15),transparent 54%),
             rgba(8,12,25,.8); }
.vc-orbit { width:118px; height:118px; position:relative; display:grid; place-items:center; }
.vc-orbit::before,.vc-orbit::after { content:""; position:absolute; inset:8px;
  border:1px solid rgba(178,120,255,.48); border-radius:48% 52% 44% 56%;
  animation:orbit 7s linear infinite; }
.vc-orbit::after { inset:0 17px; border-color:rgba(66,216,255,.4);
  animation-direction:reverse; animation-duration:5s; }
.vc-core { width:67px; height:67px; border-radius:50%; display:grid; place-items:center;
  position:relative; z-index:1; color:#fff; font:800 13px ui-monospace,monospace;
  background:radial-gradient(circle at 35% 30%,#9775ff,#4338ca 58%,#17184f);
  box-shadow:0 0 0 8px rgba(178,120,255,.06),0 0 38px rgba(178,120,255,.38); }
.vc-particle { position:absolute; z-index:2; width:7px; height:7px; border-radius:50%;
  background:var(--cyan); box-shadow:0 0 10px var(--cyan); top:13px; left:26px;
  animation:particle-orbit 4s linear infinite; transform-origin:33px 46px; }
.vc-particle.second { top:86px; left:78px; background:var(--green);
  box-shadow:0 0 10px var(--green); animation-duration:5.5s; animation-direction:reverse; }
@keyframes orbit { to { transform:rotate(360deg); } }
@keyframes particle-orbit { to { transform:rotate(360deg); } }
.vc-tag { position:absolute; top:12px; right:12px; padding:3px 7px; border-radius:999px;
  color:var(--green); background:rgba(67,245,166,.07); border:1px solid rgba(67,245,166,.2);
  font:650 8px ui-monospace,monospace; letter-spacing:.08em; }
.cell-svg { width:164px; height:104px; overflow:visible; }
.cell-svg .cell { transform-box:fill-box; transform-origin:center;
  animation:cell-breathe 3.2s ease-in-out infinite; }
.cell-svg .cell:nth-child(3n) { animation-delay:-1.1s; }
.cell-svg .cell:nth-child(4n) { animation-delay:-2s; }
.cell-svg .cluster-a { fill:rgba(66,216,255,.75); }
.cell-svg .cluster-b { fill:rgba(178,120,255,.72); }
.cell-svg .cluster-c { fill:rgba(67,245,166,.72); }
.cell-svg .scan-line { stroke:#fff; stroke-width:1; opacity:.34;
  animation:cell-scan 3.8s ease-in-out infinite; }
@keyframes cell-breathe { 50% { transform:scale(1.3); opacity:.62; } }
@keyframes cell-scan { 0%,100% { transform:translateX(-25px); opacity:0; }
  20%,80% { opacity:.42; } 50% { transform:translateX(160px); } }
.workflow-head { display:flex; align-items:flex-start; justify-content:space-between; gap:16px;
                 margin-bottom:18px; }
.workflow-head strong { display:block; font-size:17px; letter-spacing:-.015em; }
.workflow-head span { display:block; color:var(--muted); font-size:12px; margin-top:3px; }
.loop-badge { flex:none; color:var(--cyan)!important; margin:0!important; padding:5px 10px;
  border:1px solid rgba(66,216,255,.25); background:rgba(66,216,255,.07);
  border-radius:999px; font:650 10px/1 ui-monospace,monospace!important; }
.dag { display:grid; grid-template-columns:repeat(7,minmax(90px,1fr));
  align-items:center; gap:8px; }
.dag-node { min-height:106px; display:flex; flex-direction:column; justify-content:space-between;
  padding:13px; border-radius:14px; border:1px solid var(--line);
  background:rgba(10,17,30,.8); position:relative; transition:.25s ease; }
.dag-node:hover { transform:translateY(-3px); border-color:rgba(66,216,255,.38);
  box-shadow:0 12px 28px rgba(0,0,0,.28); }
.dag-node .icon { width:28px; height:28px; display:grid; place-items:center; border-radius:9px;
  color:var(--cyan); background:rgba(66,216,255,.09); font:700 12px ui-monospace,monospace; }
.dag-node b { font-size:12px; margin-top:12px; }
.dag-node small { color:var(--muted); font-size:10px; line-height:1.35; }
.dag-arrow { height:2px; background:linear-gradient(90deg,var(--blue),var(--cyan));
  position:relative; opacity:.8; }
.dag-arrow::after { content:""; position:absolute; right:-1px; top:-3px;
  border-left:7px solid var(--cyan); border-top:4px solid transparent;
  border-bottom:4px solid transparent; }
.feedback-path { margin:15px 6.5% 0; height:26px; border:1px solid rgba(178,120,255,.38);
  border-top:0; border-radius:0 0 16px 16px; position:relative; color:var(--purple); }
.feedback-path::before { content:"↖"; position:absolute; left:-8px; top:8px; font-size:18px; }
.feedback-path span { position:absolute; left:50%; transform:translateX(-50%); bottom:-8px;
  padding:0 10px; background:#0b1220; color:var(--purple); font:650 9px ui-monospace,monospace;
  letter-spacing:.1em; white-space:nowrap; }

.evolve-grid { display:grid; grid-template-columns:minmax(0,1.45fr) minmax(250px,.55fr);
               gap:16px; margin-top:16px; }
.revision-map,.run-summary { border:1px solid var(--line); border-radius:16px;
  padding:16px; background:rgba(7,12,22,.58); }
.revision-map h3,.run-summary h3 { font-size:10px; margin-bottom:14px; }
.revision-track { display:flex; align-items:flex-start; overflow-x:auto; padding:9px 3px 7px; }
.revision { min-width:106px; text-align:center; position:relative; }
.revision + .revision::before { content:""; position:absolute; top:14px; left:-50%; width:100%;
  height:2px; background:var(--line-bright); }
.revision.accepted + .revision::before {
  background:linear-gradient(90deg,var(--green),var(--line-bright)); }
.revision-dot { width:29px; height:29px; margin:0 auto 9px; border-radius:50%; position:relative;
  display:grid; place-items:center; z-index:1; font:700 10px ui-monospace,monospace;
  border:1px solid var(--line-bright); background:#111a2b; color:var(--muted); }
.revision.accepted .revision-dot { color:#06140e; background:var(--green);
  border-color:var(--green);
  box-shadow:0 0 0 5px rgba(67,245,166,.08),0 0 22px rgba(67,245,166,.25); }
.revision.rejected .revision-dot { color:var(--amber); border-color:rgba(255,180,84,.5);
  background:rgba(255,180,84,.08); }
.revision b { display:block; font-size:10px; }
.revision small { display:block; color:var(--muted); font:10px ui-monospace,monospace;
  margin-top:2px; }
.revision.rejected .branch { display:block; color:var(--amber); font-size:9px; margin-top:4px; }
.summary-kpis { display:grid; grid-template-columns:repeat(2,1fr); gap:8px; }
.summary-kpis div { border-radius:12px; padding:10px; background:var(--panel-2);
  border:1px solid var(--line); }
.summary-kpis b { display:block; font:650 19px ui-monospace,monospace; color:var(--cyan); }
.summary-kpis span { display:block; font-size:9px; color:var(--muted); margin-top:2px; }
.head-chip { margin-top:10px; display:flex; align-items:center; justify-content:space-between;
  padding:9px 10px; border:1px solid rgba(67,245,166,.25); border-radius:11px;
  color:var(--green); background:rgba(67,245,166,.05); font-size:10px; }

.evolution-lane { display:grid; grid-template-columns:84px minmax(0,1fr); gap:14px;
  padding:18px 0; position:relative; }
.evolution-lane + .evolution-lane { border-top:1px solid var(--line); }
.round-rail { position:relative; padding-top:4px; }
.round-rail::after { content:""; position:absolute; top:31px; bottom:-19px; left:13px;
  width:1px; background:linear-gradient(var(--line-bright),transparent); }
.evolution-lane:last-child .round-rail::after { display:none; }
.round-index { width:28px; height:28px; border-radius:9px; display:grid; place-items:center;
  background:var(--panel-2); border:1px solid var(--line-bright);
  font:700 10px ui-monospace,monospace; margin-bottom:9px; }
.evolution-lane.accepted .round-index { color:var(--green); border-color:rgba(67,245,166,.4);
  box-shadow:0 0 16px rgba(67,245,166,.12); }
.evolution-lane.rejected .round-index { color:var(--amber); border-color:rgba(255,180,84,.38); }
.round-canvas { border:1px solid var(--line); border-radius:17px; overflow:hidden;
  background:linear-gradient(145deg,rgba(17,26,43,.9),rgba(10,16,28,.86)); }
.round-summary { display:grid; grid-template-columns:minmax(0,1fr) auto; gap:14px;
  align-items:center;
  padding:14px 16px; cursor:pointer; list-style:none; }
.round-summary::-webkit-details-marker { display:none; }
.round-summary h3 { margin:0 0 4px; color:var(--text); font-size:13px; letter-spacing:0;
  text-transform:none; }
.round-summary p { margin:0; color:var(--muted); font-size:11px; }
.score-pair { display:flex; gap:7px; }
.score-pair span { min-width:68px; padding:6px 8px; border-radius:9px; text-align:right;
  background:rgba(99,140,255,.08); border:1px solid rgba(99,140,255,.16);
  font:650 11px ui-monospace,monospace; }
.round-canvas[open] .round-summary { border-bottom:1px solid var(--line); }
.round-dag { display:grid;
  grid-template-columns:minmax(0,1.15fr) 22px minmax(0,.9fr) 22px minmax(0,1fr);
  padding:14px; align-items:stretch; }
.round-dag .node { background:rgba(10,16,28,.72); box-shadow:none; }
.round-dag .node:hover { border-color:rgba(99,140,255,.35); }
.decision-stamp { display:inline-flex; margin-top:8px; padding:3px 7px; border-radius:7px;
  font:700 9px ui-monospace,monospace; letter-spacing:.06em; text-transform:uppercase; }
.decision-stamp.accepted { color:var(--green); background:rgba(67,245,166,.09); }
.decision-stamp.rejected { color:var(--amber); background:rgba(255,180,84,.09); }
.evidence-meter { padding:0 14px 14px; margin:0; }
.evidence-meter div { background:rgba(7,12,22,.52); }
.evidence-meter b { color:var(--purple); }
.artifact-id { display:block; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
  color:var(--purple); font:9px ui-monospace,monospace; margin-top:7px; }
@media (max-width:1100px) { .dag { grid-template-columns:1fr; }
  .dag-arrow { width:2px; height:18px; margin:auto; }
  .dag-arrow::after { right:-3px; top:auto; bottom:-2px; transform:rotate(90deg); }
  .feedback-path { display:none; } .evolve-grid { grid-template-columns:1fr; }
  .round-dag { grid-template-columns:1fr; gap:9px; }
  .bio-visual-flow { grid-template-columns:1fr; gap:10px; }
  .bio-connector { width:2px; height:20px; margin:auto; }
  .bio-connector::after { right:-3px; top:auto; bottom:-2px; transform:rotate(90deg); }
  .bio-connector i { display:none; } }
@media (max-width:700px) { .wrap { padding:10px; } .panel { border-radius:15px; }
  .evolution-lane { grid-template-columns:1fr; } .round-rail::after { display:none; }
  .round-summary { grid-template-columns:1fr; } .score-pair { justify-content:flex-start; }
  .summary-kpis { grid-template-columns:repeat(2,1fr); } }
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


def demo_task_panel(view: dict) -> str:
    task = view["task_detail"]
    tape = "".join(f'<i class="{one["status"]}"></i>' for one in view["rounds"])
    return f"""<h2>Scientific target</h2>
<dl>
  <dt>dataset</dt><dd class=mono>{esc(task["dataset"])}</dd>
  <dt>phenotype</dt><dd class=mono>{esc(task["phenotype"])}</dd>
  <dt>split</dt><dd>{esc(task["split"])}</dd>
  <dt>candidates</dt><dd class=num>{task["candidate_count"]}</dd>
  <dt>metric</dt><dd>{esc(", ".join(task["metrics"]))}</dd>
</dl>
<p class=foot>{esc(task["scope_note"])}</p>
<div class=tape title="seed then evolution rounds">{tape}</div>"""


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


def _virtual_cell_visual(view: dict) -> str:
    """The biological input/model/output boundary, drawn without synthetic data."""
    candidate_count = view["task_detail"]["candidate_count"]
    dna_pairs = "".join(
        f'<line class=pair x1="{24 + offset}" y1="{20 + row * 12}" '
        f'x2="{118 - offset}" y2="{20 + row * 12}"/>'
        for row, offset in enumerate((0, 12, 20, 12, 0, 12))
    )
    cells = "".join(
        f'<circle class="cell cluster-{cluster}" cx="{x}" cy="{y}" r="{radius}"/>'
        for x, y, radius, cluster in (
            (22, 62, 7, "a"),
            (35, 36, 5, "a"),
            (49, 73, 6, "a"),
            (67, 48, 8, "b"),
            (80, 25, 5, "b"),
            (91, 69, 7, "b"),
            (108, 40, 6, "b"),
            (121, 79, 5, "c"),
            (133, 52, 8, "c"),
            (146, 28, 5, "c"),
        )
    )
    return f"""<div class=bio-visual-flow aria-label="Virtual Cell biological workflow">
  <article class=bio-stage>
    <svg class=dna-svg viewBox="0 0 142 104" role=img aria-label="Animated DNA helix">
      <path class="strand a" d="M24 10 C124 26 20 78 118 94"/>
      <path class="strand b" d="M118 10 C20 26 124 78 24 94"/>
      <g>{dna_pairs}</g>
    </svg>
    <h3>GENE PERTURBATIONS</h3><p>{candidate_count} frozen candidates · natural gene IDs</p>
  </article>
  <div class=bio-connector aria-hidden=true><i></i></div>
  <article class="bio-stage vc-stage">
    <span class=vc-tag>ONLY SCIENTIFIC TOOL</span>
    <div class=vc-orbit aria-label="STATE Virtual Cell model">
      <i class=vc-particle></i><i class="vc-particle second"></i><span class=vc-core>STATE</span>
    </div>
    <h3>VIRTUAL CELL</h3><p>predicts expression after each perturbation</p>
  </article>
  <div class=bio-connector aria-hidden=true><i></i></div>
  <article class=bio-stage>
    <svg class=cell-svg viewBox="0 0 164 104" role=img
      aria-label="Animated single-cell state embedding">
      <g>{cells}</g><line class=scan-line x1="0" y1="5" x2="0" y2="99"/>
    </svg>
    <h3>SINGLE-CELL RESPONSE</h3><p>predicted cell states → pathway evidence</p>
  </article>
</div>"""


def demo_overview(view: dict) -> str:
    evaluated = [one for one in view["rounds"] if one["metrics"]]
    if not evaluated:
        return ""
    runtime = view["runtime"]
    final = evaluated[-1]["cumulative"]
    accepted = [one for one in evaluated if one["status"] == "accepted"]
    best = max(one["metrics"]["recall_at_budget"] for one in evaluated)
    revision_cards = []
    for one in evaluated:
        revision_label = "seed" if one["round"] == 0 else f"r{one['round']}"
        revision_mark = "✓" if one["status"] == "accepted" else "×"
        rollback = "<span class=branch>↩ rollback</span>" if one["status"] == "rejected" else ""
        revision_cards.append(
            f'<div class="revision {esc(one["status"])}">'
            f"<span class=revision-dot>{revision_mark}</span>"
            f"<b>{revision_label}</b>"
            f"<small>{one['metrics']['recall_at_budget']:.3f}</small>"
            f"{rollback}</div>"
        )
    revisions = "".join(revision_cards)
    dag_nodes = (
        ("01", "Agent proposal", "choose and rank gene perturbations"),
        ("02", "Virtual Cell · STATE", "simulate single-cell responses"),
        ("03", "Evidence analysis", "interpret effects and revise the ranking"),
        ("04", "Sandbox evaluator", "score with hidden measured responses"),
    )
    dag = "".join(
        f"<div class=dag-node><span class=icon>{number}</span><b>{title}</b>"
        f"<small>{copy}</small></div>"
        + ("<div class=dag-arrow></div>" if index < len(dag_nodes) - 1 else "")
        for index, (number, title, copy) in enumerate(dag_nodes)
    )
    return f"""<h2>Scientific agent workflow</h2>
<div class=workflow-shell>
  <div class=workflow-head><div><strong>Evidence → proposal → verification</strong>
  <span>The model calls one scientific tool, reads its result, and revises
  the accepted head.</span></div>
  <span class=loop-badge>5× EVOLUTION LOOP</span></div>
  {_virtual_cell_visual(view)}
  <div class=dag>{dag}</div>
  <div class=feedback-path><span>AGGREGATE FEEDBACK · ACCEPT OR ROLLBACK ·
  NEXT REVISION</span></div>
</div>
<div class=evolve-grid>
  <div class=revision-map><h3>Revision graph · Recall@Budget</h3>
    <div class=revision-track>{revisions}</div>
    <p class=foot>Rejected branches remain auditable; they never replace the accepted head.</p>
  </div>
  <div class=run-summary><h3>Run telemetry</h3><div class=summary-kpis>
    <div><b>{best:.3f}</b><span>best recall</span></div>
    <div><b>{len(accepted)}</b><span>accepted revisions</span></div>
    <div><b>{final["state_calls"]}</b><span>STATE calls</span></div>
    <div><b>{final["artifacts"]}</b><span>evidence artifacts</span></div>
  </div><div class=head-chip><span>ACCEPTED HEAD</span>
  <b class=mono>{esc(runtime["accepted_head"])}</b></div></div>
</div>"""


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


def demo_stream(view: dict) -> str:
    lanes = "".join(_demo_lane(one, index) for index, one in enumerate(view["rounds"]))
    return (
        "<h2>Evolution trace · evidence accumulates, head changes only on improvement</h2>"
        "<p class=sub>Open a revision to inspect proposal, STATE evidence, and the sandbox "
        "decision. Hidden hit labels never enter the Agent context.</p>" + lanes
    )


def _demo_lane(one: dict, index: int) -> str:
    proposal = _node(
        "proposal",
        f"<p class=why>{esc(one['rationale'] or one['reason'])}</p>"
        + "<div class=gene-list>"
        + "".join(f"<code>{esc(gene)}</code>" for gene in one["ranking_top10"])
        + "</div>",
        index=index,
    )
    calls = one["tool_evidence"]
    if calls:
        call = calls[0]
        effects = "".join(
            f"<code>{esc(item['gene'])} {item['effect']:+.4f}</code>"
            for item in call["top_effects"]
        )
        artifact = call["artifact_refs"][0] if call["artifact_refs"] else "not recorded"
        evidence_body = (
            f"<p class=pert><b>state_predict</b> · {len(call['queried_candidates'])} genes</p>"
            f"<div class=gene-list>{effects}</div>"
            f"<p class=foot>{len(call['artifact_refs'])} new content-addressed artifact(s)</p>"
            f'<span class=artifact-id title="{esc(artifact)}">sha256:{esc(artifact[:18])}…</span>'
        )
        evidence = _node("STATE evidence", evidence_body, index=index + 1)
    else:
        evidence = _node("STATE evidence", "<p class=foot>seed baseline; no tool call</p>", True)
    metrics = one["metrics"]
    if metrics:
        decision_body = (
            "<div class=metrics>"
            + _metric(
                "recall_at_budget",
                metrics["recall_at_budget"],
                True,
                one["status"] == "accepted",
            )
            + _metric("recall_at_fdr", metrics["recall_at_fdr"], True, False)
            + "</div>"
            + f"<p class=foot>{esc(one['reason'])}</p>"
        )
    else:
        decision_body = f'<p class="why verdict">{esc(one["reason"])}</p>'
    decision_body += f'<span class="decision-stamp {esc(one["status"])}">'
    decision_body += "promoted to head" if one["status"] == "accepted" else "rollback to head"
    decision_body += "</span>"
    decision = _node("sandbox decision", decision_body, not bool(metrics), index + 2)
    cumulative = one["cumulative"]
    meter = (
        "<div class=evidence-meter>"
        f"<div><b class=num>{cumulative['state_calls']}</b>"
        "<span>STATE calls accumulated</span></div>"
        f"<div><b class=num>{cumulative['unique_candidates_inspected']}</b>"
        "<span>unique genes inspected</span></div>"
        f"<div><b class=num>{cumulative['artifacts']}</b>"
        "<span>evidence artifacts</span></div></div>"
    )
    label = "S" if one["round"] == 0 else f"R{one['round']}"
    title = "Alphabetical seed" if one["round"] == 0 else f"Candidate revision {one['round']}"
    metric_pair = ""
    if metrics:
        metric_pair = (
            '<div class=score-pair><span title="Recall@Budget">'
            f"B {metrics['recall_at_budget']:.3f}</span>"
            f'<span title="Recall@FDR">F {metrics["recall_at_fdr"]:.3f}</span></div>'
        )
    open_attribute = " open" if one["round"] in (0, 1) else ""
    return f"""<section class="evolution-lane {esc(one["status"])}">
  <div class=round-rail><span class=round-index>{label}</span>
  <span class="pill {esc(one["status"])}">{esc(one["status"])}</span></div>
  <details class=round-canvas{open_attribute}>
    <summary class=round-summary><div><h3>{title}</h3>
    <p>{esc(one["reason"])}</p></div>{metric_pair}</summary>
    <div class=round-dag>{proposal}<div class=link></div>{evidence}
    <div class=link></div>{decision}</div>{meter}
  </details>
</section>"""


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


def demo_provenance(view: dict) -> str:
    provenance = view["provenance"]
    runtime = view["runtime"]
    return f"""<h2>Isolation & provenance</h2>
<dl>
  <dt>agent</dt><dd>{esc(runtime["agent"])}</dd>
  <dt>model</dt><dd class=mono>{esc(runtime["model"])}</dd>
  <dt>allowed tool</dt><dd class=mono>{esc(", ".join(runtime["allowed_tools"]))}</dd>
  <dt>STATE checkpoint</dt><dd class=mono>{esc(provenance["state_checkpoint_sha256"])}</dd>
  <dt>calibration</dt><dd>{provenance["calibration_examples"]} public train examples;
  R²={provenance["calibration_r2"]:.3f}</dd>
  <dt>hidden labels</dt><dd>not visible to Agent</dd>
  <dt>evaluation</dt><dd>{esc(provenance["evaluation_sandbox"])}</dd>
  <dt>run dir</dt><dd class=mono>{esc(view["run_dir"])}</dd>
</dl>"""


def page(title: str, left: str, right: str) -> str:
    return f"""<!doctype html>
<html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1">
<title>{esc(title)}</title><style>{STYLE}</style></head>
<body><div class=wrap>
  <div class="col side">{left}</div>
  <div class=col>{right}</div>
</div></body></html>"""
