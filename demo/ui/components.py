"""Shared HTML components for the AlphaApollo demo Workbench."""

from __future__ import annotations

import html
import json
from collections.abc import Mapping
from pathlib import Path

from demo.adapters.bio import METRICS
from demo.ui.state import href, math_href, page_href, vla_href

DOMAIN_ORDER = (("math", "MATH"), ("bio", "BIO"), ("vla", "VLA"))
DOMAIN_INDEX = {key: f"{index:02d}" for index, (key, _) in enumerate(DOMAIN_ORDER, start=1)}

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

.wrap { display: grid; grid-template-columns: 270px minmax(0, 1fr); gap: 18px;
        max-width: 1760px; margin: 0 auto; padding: 18px 20px 64px; align-items: start; }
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

/* Apollo evolution cockpit: STATE workflow graph and revision trail. */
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

/* Unified BIO → VLA → MATH presentation. */
.wrap.one-column { display:block; max-width:1540px; padding-top:16px; }
.wrap.one-column > .col { gap:18px; }
.unified-nav { position:sticky; top:0; z-index:30; display:flex; align-items:center;
  justify-content:space-between; gap:24px; padding:11px 16px;
  border:1px solid var(--line); border-radius:14px; background:rgba(7,11,20,.88);
  backdrop-filter:blur(18px); box-shadow:var(--shadow); }
.unified-brand { display:flex; align-items:center; gap:10px; font:700 11px ui-monospace,monospace;
  letter-spacing:.12em; }
.unified-brand i { display:grid; width:27px; height:27px; place-items:center; border-radius:7px;
  border:1px solid var(--cyan); color:var(--cyan); font-style:normal; }
.domain-links { display:flex; align-items:center; gap:6px; }
.domain-links a { padding:5px 9px; border-radius:8px; color:var(--muted); text-decoration:none;
  font:700 9px ui-monospace,monospace; letter-spacing:.09em; }
.domain-links a:hover { color:var(--text); background:var(--panel-2); }
.domain-links a.active { color:#061018; background:var(--cyan); }
.page-position { color:var(--muted-light); font:700 9px ui-monospace,monospace;
  letter-spacing:.1em; }
.run-sidebar { padding:14px; }
.run-sidebar-head { padding:3px 3px 12px; border-bottom:1px solid var(--line); }
.run-sidebar-head span { color:var(--cyan); font:700 9px ui-monospace,monospace;
  letter-spacing:.12em; }
.run-sidebar-head h2 { margin:5px 0 0; color:var(--text); font-size:16px; text-transform:none;
  letter-spacing:-.02em; }
.run-sidebar .runs { max-height:calc(100vh - 150px); margin-top:10px; }
.run-sidebar .runs a { display:block; padding:9px 10px; border:1px solid transparent; }
.run-sidebar .runs a.on { border-color:rgba(66,216,255,.25); }
.run-sidebar .runs span { display:block; overflow:hidden; text-overflow:ellipsis;
  white-space:nowrap; }
.run-sidebar .runs span + span { margin-top:3px; font-size:9px; }
.domain-page { display:grid; gap:18px; }
.workbench-block { overflow:hidden; border:1px solid var(--line); border-radius:18px;
  background:var(--panel); box-shadow:var(--shadow); }
.workbench-block-head { display:flex; align-items:flex-start; justify-content:space-between;
  gap:18px;
  padding:18px 20px; border-bottom:1px solid var(--line);
  background:linear-gradient(135deg,rgba(66,216,255,.055),transparent 55%); }
.workbench-block-index { display:grid; width:34px; height:34px; flex:none; place-items:center;
  border:1px solid rgba(66,216,255,.32); border-radius:9px; color:var(--cyan);
  font:700 10px ui-monospace,monospace; }
.workbench-block-title { flex:1; }
.workbench-block-title span { color:var(--cyan); font:700 9px ui-monospace,monospace;
  letter-spacing:.12em; }
.workbench-block-title h2 { margin:4px 0 0; color:var(--text); font-size:20px;
  text-transform:none; letter-spacing:-.025em; }
.workbench-block-title p { margin:4px 0 0; color:var(--muted); font-size:11px; }
.workbench-block-head > b { padding:5px 8px; border:1px solid var(--line-bright);
  border-radius:999px; color:var(--muted); font:700 8px ui-monospace,monospace; }
.workbench-block-body { padding:18px; }
.workbench-block-body > :last-child { margin-bottom:0; }
.domain-heading { display:flex; align-items:flex-end; justify-content:space-between; gap:20px;
  margin-bottom:16px; }
.domain-heading .index { display:block; color:var(--cyan); font:700 10px ui-monospace,monospace;
  letter-spacing:.13em; margin-bottom:7px; }
.domain-heading h2 { margin:0; color:var(--text); font-size:clamp(22px,3vw,34px);
  text-transform:none; letter-spacing:-.035em; }
.domain-heading p { max-width:650px; margin:5px 0 0; color:var(--muted); font-size:12px; }
.source-chip { flex:none; padding:5px 9px; border:1px solid var(--line-bright); border-radius:999px;
  color:var(--muted); font:700 9px ui-monospace,monospace; letter-spacing:.08em; }
.source-chip.ready { color:var(--green); border-color:rgba(67,245,166,.35); }
.source-chip.pending { color:var(--amber); border-color:rgba(255,180,84,.35); }

.domain-task { margin-bottom:16px; }
.bio-task-grid { display:grid; grid-template-columns:minmax(0,1.2fr) minmax(320px,.8fr); gap:12px;
  margin-bottom:14px; }
.task-brief,.task-facts { border:1px solid var(--line); border-radius:16px; padding:18px;
  background:rgba(7,12,22,.52); }
.task-brief .kicker { color:var(--cyan); font:700 9px ui-monospace,monospace;
  letter-spacing:.12em; }
.task-brief h3 { margin:9px 0 7px; color:var(--text); font-size:21px; text-transform:none;
  letter-spacing:-.02em; }
.task-brief p { margin:0; color:var(--muted); font-size:13px; line-height:1.65; }
.task-facts { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px; }
.task-fact { padding:10px; border-radius:11px; background:var(--panel-2); }
.task-fact span { display:block; color:var(--muted-light); font:700 8px ui-monospace,monospace;
  letter-spacing:.1em; text-transform:uppercase; }
.task-fact b { display:block; margin-top:5px; color:var(--text-2); font-size:12px;
  word-break:break-word; }
.math-application-grid { display:grid; grid-template-columns:minmax(0,1.2fr) minmax(320px,.8fr);
  gap:12px; margin-bottom:12px; }
.math-impact { display:flex; flex-direction:column; justify-content:center; padding:18px;
  border:1px solid rgba(67,245,166,.2); border-radius:16px;
  background:linear-gradient(145deg,rgba(67,245,166,.07),rgba(7,12,22,.52)); }
.math-impact span { color:var(--green); font:700 9px ui-monospace,monospace;
  letter-spacing:.12em; }
.math-impact p { margin:9px 0 0; color:var(--text-2); font-size:13px; line-height:1.65; }
.math-application-facts { grid-template-columns:repeat(4,minmax(0,1fr)); }
.domain-section,.domain-workflow { margin:0 0 16px; padding:18px; overflow:hidden;
  border:1px solid var(--line);
  border-radius:16px; background:linear-gradient(145deg,rgba(12,22,38,.82),rgba(6,11,20,.72)); }
.section-head,.domain-workflow-head { display:flex; align-items:flex-start;
  justify-content:space-between; gap:18px; margin-bottom:16px; padding-bottom:14px;
  border-bottom:1px solid var(--line); }
.section-head .section-kicker,.domain-workflow-head > div > span { display:block; color:var(--cyan);
  font:700 9px ui-monospace,monospace;
  letter-spacing:.12em; }
.section-head h3,.domain-workflow-head h3 { margin:5px 0 0; color:var(--text); font-size:17px;
  text-transform:none; letter-spacing:-.015em; }
.section-head p,.domain-workflow-head p { max-width:620px; margin:5px 0 0; color:var(--muted);
  font-size:11px; line-height:1.55; }
.section-head > b,.domain-workflow-head > b { flex:none; padding:5px 9px;
  border:1px solid rgba(66,216,255,.28);
  border-radius:999px; color:var(--cyan); font:700 9px ui-monospace,monospace; }
.workflow-strip { display:grid; grid-template-columns:repeat(9,minmax(0,1fr));
  align-items:stretch; }
.workflow-node { grid-column:span 2; min-width:0; padding:13px; border:1px solid var(--line);
  border-radius:12px; background:rgba(8,16,28,.9); }
.workflow-node i { display:grid; width:25px; height:25px; place-items:center; margin-bottom:9px;
  border:1px solid rgba(66,216,255,.35); border-radius:7px; color:var(--cyan);
  background:rgba(66,216,255,.06); font:700 9px ui-monospace,monospace; font-style:normal; }
.workflow-node b,.workflow-node small { display:block; }
.workflow-node b { color:var(--text-2); font-size:11px; }
.workflow-node small { margin-top:5px; color:var(--muted); font-size:9px; line-height:1.45; }
.workflow-arrow { position:relative; min-width:24px; }
.workflow-arrow::before { content:""; position:absolute; left:4px; right:7px; top:50%; height:1px;
  background:linear-gradient(90deg,var(--blue),var(--cyan)); }
.workflow-arrow::after { content:"›"; position:absolute; right:1px; top:calc(50% - 10px);
  color:var(--cyan); font-size:17px; }
.workflow-branches { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px;
  margin-top:10px; }
.workflow-branch { padding:10px 12px; border-left:2px solid var(--cyan); border-radius:8px;
  color:var(--muted); background:var(--panel-2); font-size:10px; }
.workflow-branch.direct { border-left-color:var(--blue); }
.workflow-branch b { color:var(--text-2); }
.loop-summary-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; }
.loop-summary-card { padding:14px; border:1px solid var(--line); border-radius:13px;
  background:var(--panel-2); }
.loop-summary-card > span { color:var(--cyan); font:700 8px ui-monospace,monospace;
  letter-spacing:.1em; text-transform:uppercase; }
.loop-summary-card > b { display:block; margin-top:5px; font-size:15px; }
.loop-summary-card > p { margin:3px 0 10px; color:var(--muted); font-size:10px; }
.loop-summary-card > div { display:flex; flex-wrap:wrap; gap:6px; }
.loop-summary-card small { padding:3px 6px; border:1px solid var(--line); border-radius:6px;
  color:var(--muted); font:700 8px ui-monospace,monospace; }
.bio-baseline-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; }
.bio-baseline-card { padding:14px; border:1px solid var(--line); border-radius:13px;
  background:var(--panel-2); }
.bio-baseline-card > span { color:var(--muted-light); font:700 8px ui-monospace,monospace;
  letter-spacing:.1em; text-transform:uppercase; }
.bio-baseline-card > b { display:block; margin:7px 0 9px; color:var(--text);
  font:650 14px ui-monospace,monospace; }
.bio-baseline-metrics { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:7px; }
.bio-baseline-metrics div { padding:8px; border-radius:9px; background:rgba(5,10,18,.72); }
.bio-baseline-metrics span,.bio-baseline-metrics strong { display:block; }
.bio-baseline-metrics span { color:var(--muted); font-size:8px; text-transform:uppercase; }
.bio-baseline-metrics strong { margin-top:3px; color:var(--cyan);
  font:650 16px ui-monospace,monospace; }
.bio-baseline-card.delta strong.positive { color:var(--green); }
.bio-baseline-card.delta strong.negative { color:var(--amber); }
.bio-baseline-note { margin:10px 0 0; color:var(--muted); font-size:10px; }
.vla-detail-group + .vla-detail-group { margin-top:18px; padding-top:18px;
  border-top:1px solid var(--line); }
.vla-detail-group > header { display:flex; align-items:flex-end; justify-content:space-between;
  gap:14px; margin-bottom:10px; }
.vla-detail-group > header span { color:var(--cyan); font:700 8px ui-monospace,monospace; }
.vla-detail-group > header h3 { margin:3px 0 0; color:var(--text); font-size:15px;
  text-transform:none; }
.vla-detail-group > header > b { color:var(--muted); font:700 8px ui-monospace,monospace; }

.vla-shell { display:grid; grid-template-columns:minmax(360px,1.05fr) minmax(340px,.95fr);
  min-height:390px; overflow:hidden; border:1px solid rgba(66,216,255,.2); border-radius:18px;
  background:rgba(7,12,22,.6); }
.vla-media { display:grid; place-items:center; min-height:390px; padding:24px;
  border-right:1px solid var(--line);
  background:radial-gradient(circle at 50% 45%,rgba(66,216,255,.09),transparent 45%),#050912; }
.vla-media-empty { max-width:390px; text-align:center; }
.vla-camera { display:grid; width:74px; height:74px; place-items:center; margin:0 auto 17px;
  border:1px solid rgba(66,216,255,.32); border-radius:22px; color:var(--cyan);
  background:rgba(66,216,255,.06); font-size:27px; }
.vla-media-empty strong { display:block; font-size:16px; }
.vla-media-empty p { margin:7px 0 0; color:var(--muted); font-size:12px; }
.trajectory-shell { padding:19px; }
.trajectory-head { display:flex; justify-content:space-between; gap:12px; padding-bottom:13px;
  border-bottom:1px solid var(--line); }
.trajectory-head b { font:700 10px ui-monospace,monospace; letter-spacing:.1em; }
.trajectory-head span { color:var(--muted); font-size:10px; }
.trajectory-empty { position:relative; display:grid; gap:10px; padding:23px 0 5px 22px; }
.trajectory-empty::before { content:""; position:absolute; left:6px; top:21px; bottom:8px;
  width:1px; background:linear-gradient(var(--cyan),transparent); opacity:.45; }
.trajectory-row { position:relative; min-height:63px; padding:12px 13px;
  border:1px dashed var(--line-bright);
  border-radius:11px; color:var(--muted); background:rgba(12,20,35,.55); }
.trajectory-row::before { content:""; position:absolute; left:-21px; top:17px;
  width:8px; height:8px;
  border:1px solid var(--cyan); border-radius:50%; background:#08101c; }
.trajectory-row b { display:block; color:var(--text-2); font-size:11px; }
.trajectory-row span { display:block; margin-top:4px; font-size:10px; }
.vla-notice { margin-bottom:12px; padding:11px 13px; border:1px solid rgba(255,180,84,.3);
  border-radius:12px; color:#ffd399; background:rgba(255,180,84,.06); font-size:11px; }
.case-switch { display:flex; gap:7px; margin-bottom:12px; overflow-x:auto; }
.case-switch a { min-width:175px; padding:9px 11px; border:1px solid var(--line);
  border-radius:11px; color:var(--muted); background:var(--panel-2); text-decoration:none; }
.case-switch a.active { color:var(--text); border-color:rgba(66,216,255,.45);
  background:rgba(66,216,255,.07); }
.case-switch b,.case-switch span { display:block; }
.case-switch b { color:var(--cyan); font:700 9px ui-monospace,monospace; }
.case-switch span { margin-top:3px; font-size:10px; white-space:nowrap; overflow:hidden;
  text-overflow:ellipsis; }
.vla-case-head { display:flex; align-items:flex-end; justify-content:space-between; gap:20px;
  margin:18px 0 12px; }
.vla-case-head h3 { margin:4px 0 5px; color:var(--text); font-size:20px; text-transform:none;
  letter-spacing:-.02em; }
.vla-case-head p { margin:0; color:var(--muted); font-size:12px; }
.vla-runs { display:grid; gap:12px; }
.vla-run { overflow:hidden; border:1px solid var(--line); border-top:3px solid var(--cyan);
  border-radius:16px; background:rgba(7,12,22,.62); }
.vla-run.direct { border-top-color:var(--blue); }
.vla-run-head { display:flex; align-items:center; justify-content:space-between; gap:14px;
  padding:13px 15px; }
.vla-run-head h4 { margin:0; font-size:16px; }
.vla-run-head p { margin:3px 0 0; color:var(--muted); font-size:10px; }
.vla-result { padding:4px 8px; border:1px solid var(--line-bright); border-radius:999px;
  font:700 9px ui-monospace,monospace; text-transform:uppercase; }
.vla-result.success { color:var(--green); border-color:rgba(67,245,166,.35); }
.vla-result.failure { color:var(--amber); border-color:rgba(255,180,84,.35); }
.vla-run-body { display:grid; grid-template-columns:minmax(360px,1fr) minmax(390px,1fr);
  border-top:1px solid var(--line); }
.vla-video-column { min-width:0; border-right:1px solid var(--line); background:#03070d; }
.vla-video-wrap { position:relative; display:grid; min-height:390px; place-items:center;
  background:#000; }
.vla-video-wrap video { display:block; width:100%; max-height:520px; background:#000; }
.vla-phase { position:absolute; left:11px; top:11px; padding:5px 8px;
  border:1px solid var(--line-bright);
  border-radius:7px; color:var(--text); background:rgba(5,10,18,.82); font-size:9px; }
.vla-stream { min-width:0; padding:12px; background:linear-gradient(180deg,#0d1828,#08111e); }
.vla-stream-head { display:flex; justify-content:space-between; gap:10px; padding:0 2px 9px;
  border-bottom:1px solid var(--line); }
.vla-stream-head b { font:700 9px ui-monospace,monospace; letter-spacing:.1em; }
.vla-stream-head span { color:var(--muted); font-size:9px; }
.vla-events { height:420px; overflow:auto; padding-top:8px; }
.vla-event { margin-bottom:7px; padding:8px 10px; border:1px solid var(--line);
  border-left:3px solid var(--blue); border-radius:9px; background:rgba(15,30,48,.78);
  opacity:.6; transition:opacity .15s,border-color .15s; }
.vla-event[data-category="vla"] { border-left-color:var(--cyan); }
.vla-event[data-category="perception"] { border-left-color:var(--purple); }
.vla-event[data-category="output"] { border-left-color:var(--green); }
.vla-event.active { opacity:1; border-color:var(--amber); }
.vla-event-head { display:flex; justify-content:space-between; gap:10px; }
.vla-event-head b { font-size:10px; }
.vla-event-head span { color:var(--cyan); font:700 8px ui-monospace,monospace;
  text-transform:uppercase; }
.vla-event p { margin:4px 0 0; color:var(--muted); font-size:9px; line-height:1.45;
  overflow-wrap:anywhere; }
.vla-metrics { display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:1px;
  background:var(--line); }
.vla-metrics div { min-width:0; padding:10px 12px; background:var(--panel-2); }
.vla-metrics span,.vla-metrics b { display:block; }
.vla-metrics span { color:var(--muted-light); font:700 8px ui-monospace,monospace;
  text-transform:uppercase; }
.vla-metrics b { margin-top:4px; font:650 13px ui-monospace,monospace; overflow:hidden;
  text-overflow:ellipsis; white-space:nowrap; }
.vla-timeline { position:relative; height:12px; background:#050b13; cursor:pointer; }
.vla-segment { position:absolute; top:3px; height:6px; border-radius:4px;
  background:var(--cyan); opacity:.65; }
.direct .vla-segment { background:var(--blue); }
.vla-cursor { position:absolute; top:0; bottom:0; left:0; width:2px; background:var(--amber);
  box-shadow:0 0 8px var(--amber); }

.math-run-head { display:grid; grid-template-columns:minmax(0,1.2fr) minmax(430px,.8fr); gap:12px;
  margin-bottom:14px; }
.math-identity,.math-kpis { border:1px solid var(--line); border-radius:16px; padding:18px;
  background:rgba(7,12,22,.52); }
.math-identity h3 { margin:6px 0 7px; color:var(--text); font-size:20px; text-transform:none;
  letter-spacing:-.02em; }
.math-identity p { margin:0; color:var(--muted); font-size:12px; }
.math-kpis { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:8px; }
.math-kpis div,.math-stat { padding:10px; border:1px solid var(--line); border-radius:11px;
  background:var(--panel-2); }
.math-kpis span,.math-stat span { display:block; color:var(--muted-light);
  font:700 8px ui-monospace,monospace; letter-spacing:.08em; text-transform:uppercase; }
.math-kpis b,.math-stat b { display:block; margin-top:5px; color:var(--cyan);
  font:650 16px ui-monospace,monospace; }
.math-steps { display:grid; gap:9px; }
.math-step { overflow:hidden; border:1px solid var(--line); border-radius:15px;
  background:linear-gradient(145deg,rgba(17,26,43,.88),rgba(8,14,24,.85)); }
.math-step > summary { display:grid; grid-template-columns:54px minmax(0,1fr) auto; gap:14px;
  align-items:center; padding:13px 15px; cursor:pointer; list-style:none; }
.math-step > summary::-webkit-details-marker { display:none; }
.math-step[open] > summary { border-bottom:1px solid var(--line); }
.math-step-index { display:grid; width:42px; height:42px; place-items:center; border-radius:12px;
  border:1px solid rgba(99,140,255,.35); color:var(--blue); background:rgba(99,140,255,.08);
  font:700 11px ui-monospace,monospace; }
.math-step-title b { display:block; font-size:13px; }
.math-step-title span { display:block; margin-top:3px; color:var(--muted); font-size:10px; }
.math-step-status { padding:4px 8px; border-radius:999px; border:1px solid var(--line-bright);
  color:var(--muted); font:700 9px ui-monospace,monospace; text-transform:uppercase; }
.math-step-status.improved,.math-step-status.valid,.math-step-status.accepted { color:var(--green);
  border-color:rgba(67,245,166,.34); }
.math-step-status.rejected { color:var(--amber); border-color:rgba(255,180,84,.34); }
.math-step-body { display:grid; grid-template-columns:minmax(0,1.2fr) minmax(380px,.8fr); gap:14px;
  padding:15px; }
.proposal-copy { padding:15px; border:1px solid var(--line); border-radius:12px;
  background:rgba(7,12,22,.55); }
.proposal-copy h4 { margin:0 0 9px; color:var(--cyan); font:700 9px ui-monospace,monospace;
  letter-spacing:.1em; }
.proposal-copy p { margin:0; color:var(--text-2); font-size:12px; line-height:1.65;
  white-space:pre-line; }
.math-stats { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px; }
.math-stat b.good { color:var(--green); }
.math-empty { padding:38px; border:1px dashed var(--line-bright); border-radius:16px;
  color:var(--muted); text-align:center; }
@media (max-width:920px) {
  .domain-heading,.unified-nav,.section-head,.domain-workflow-head {
    align-items:flex-start; flex-direction:column; }
  .bio-task-grid,.math-application-grid,.vla-shell,.math-run-head,.math-step-body {
    grid-template-columns:1fr; }
  .vla-media { border-right:0; border-bottom:1px solid var(--line); }
  .vla-run-body { grid-template-columns:1fr; }
  .vla-video-column { border-right:0; border-bottom:1px solid var(--line); }
  .workflow-strip { grid-template-columns:1fr; gap:7px; }
  .workflow-node { grid-column:auto; }
  .workflow-arrow { min-height:18px; }
  .workflow-arrow::before { left:50%; right:auto; top:1px; bottom:5px; width:1px; height:auto; }
  .workflow-arrow::after { left:calc(50% - 4px); right:auto; top:5px; transform:rotate(90deg); }
  .workbench-block-head { flex-wrap:wrap; }
}
@media (max-width:620px) {
  .domain-links { width:100%; overflow-x:auto; }
  .task-facts,.math-application-facts,.math-kpis,.math-stats { grid-template-columns:1fr 1fr; }
  .math-step > summary { grid-template-columns:46px minmax(0,1fr); }
  .math-step-status { grid-column:2; justify-self:start; }
  .loop-summary-grid { grid-template-columns:1fr; }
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


def _run_sidebar(*, domain: str, title: str, items: str) -> str:
    return f"""<aside class="panel run-sidebar" data-run-domain={esc(domain.lower())}>
  <header class=run-sidebar-head><span>{esc(domain)} RUNS</span><h2>{esc(title)}</h2></header>
  <div class=runs>{items}</div>
</aside>"""


def bio_run_sidebar(runs: list[Path], current: Path | None) -> str:
    """BIO owns discovery run enumeration and selection."""

    items = "".join(
        f'<a class="{"on" if run == current else ""}" href="{esc(href(run, "bio"))}">'
        f"<span>{esc(run.name)}</span><span class=mono>{esc(run.parent.name)}</span></a>"
        for run in runs
    )
    return _run_sidebar(domain="BIO", title=f"Recorded runs · {len(runs)}", items=items)


def vla_run_sidebar(view: dict) -> str:
    """VLA owns its recorded case/run groups; BIO runs never appear here."""

    items = "".join(
        f'<a class="{"on" if case["id"] == view["case_id"] else ""}" '
        f'href="{esc(vla_href(case["id"]))}"><span>{esc(case["id"])} · '
        f"{esc(case['title'])}</span><span>{esc(case['task_instruction'])}</span></a>"
        for case in view["cases"]
    )
    return _run_sidebar(domain="VLA", title=f"Recorded cases · {len(view['cases'])}", items=items)


def math_run_sidebar(views: list[dict], current: dict) -> str:
    """MATH owns its task replays and URL-backed selection."""

    items = "".join(
        f'<a class="{"on" if view["task_slug"] == current["task_slug"] else ""}" '
        f'href="{esc(math_href(view["task_slug"]))}"><span>{esc(view["display"]["title"])}</span>'
        f"<span class=mono>{len(view['steps'])} rounds · up to "
        f"{view['representative_case']['scale']:,} {esc(view['display']['scale_noun'])}</span></a>"
        for view in views
    )
    return _run_sidebar(
        domain="MATH", title=f"Recorded optimization tasks · {len(views)}", items=items
    )


def empty_run_sidebar(domain: str) -> str:
    return _run_sidebar(
        domain=domain,
        title="No recorded runs",
        items="<p class=sub>No compatible data source is attached.</p>",
    )


def workbench_blocks(*, overview: str, replay: str, details: str) -> str:
    """One immutable three-block information architecture for BIO, VLA, and MATH."""

    blocks = (
        (
            "01",
            "OVERVIEW",
            "Task, workflow, and loop summary",
            "Understand the objective and evolution contract before inspecting execution.",
            overview,
            "SHARED VIEW",
        ),
        (
            "02",
            "STEP REPLAY",
            "Media and LLM trajectory",
            "Replay each step while keeping model reasoning and tool activity synchronized.",
            replay,
            "SHARED VIEW",
        ),
        (
            "03",
            "STEP DETAILS",
            "Proposals and statistics",
            "Audit the complete proposal text, status, timing, and measured outcome per step.",
            details,
            "SHARED VIEW",
        ),
    )
    return _workbench_blocks(blocks)


def _workbench_blocks(blocks: tuple[tuple[str, str, str, str, str, str], ...]) -> str:
    """Render one three-block Workbench while callers own domain wording."""

    return "".join(
        f"""<section class=workbench-block data-workbench-block={index}>
  <header class=workbench-block-head><span class=workbench-block-index>{index}</span>
    <div class=workbench-block-title><span>{esc(kicker)}</span><h2>{esc(title)}</h2>
      <p>{esc(copy)}</p></div><b>{esc(badge)}</b></header>
  <div class=workbench-block-body>{body}</div>
</section>"""
        for index, kicker, title, copy, body, badge in blocks
    )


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


def unified_navigation(page: str, run: Path | None) -> str:
    """Sticky, compact navigation for the three-domain presentation."""

    links = []
    for key, label in DOMAIN_ORDER:
        destination = href(run, "bio") if key == "bio" and run is not None else page_href(key)
        links.append(
            f'<a class="{"active" if page == key else ""}" href="{esc(destination)}">'
            f"{DOMAIN_INDEX[key]} {label}</a>"
        )
    return f"""<nav class=unified-nav aria-label="Workbench pages">
  <div class=unified-brand><i>A</i><span>ALPHAAPOLLO · EVOLUTION WORKBENCH</span></div>
  <div class=domain-links>{"".join(links)}</div><span class=page-position>PAGE {page.upper()}</span>
</nav>"""


def bio_drug_task_summary(view: dict) -> str:
    """Explain the drug ranking problem before showing execution evidence."""

    task = view["task"]
    baseline = view["baseline"]
    extension = f"""<div class=drug-task-contract>
  <article><span>REQUIREMENT</span><b>Which predictions should we verify first?</b>
    <p>Return one ranking of all {task["candidate_count"]} compound-dose conditions.
    Conditions where STATE is no better than predicting no change should rise to
    the top.</p></article>
  <article><span>METRIC · HIGHER IS BETTER</span><b>Recall @ top 5% budget</b>
    <p>Inspect only {baseline["budget_count"]} conditions. Score the fraction of all
    {baseline["failure_count"]} held-out STATE failures recovered there.</p>
    <code>recovered failures / {baseline["failure_count"]}</code></article>
  <article><span>OPTIMIZATION TARGET</span><b>Improve the verification order</b>
    <p>AlphaApollo may combine label-free STATE response and sandboxed chemistry
    evidence, then retain a ranking only when hidden evaluation improves.</p></article>
  <aside><b>NOT DRUG HIT DISCOVERY</b><span>This task measures virtual-cell reliability.
    It does not measure therapeutic benefit, toxicity, or clinical efficacy.</span></aside>
</div>"""
    return _domain_task_summary(
        index=DOMAIN_INDEX["bio"],
        domain="BIO",
        heading="Find virtual-cell predictions that need review",
        intro="Budgeted model-failure retrieval over real Tahoe compound-dose conditions.",
        task_title="Prioritize unreliable STATE predictions",
        task_copy=(
            "Given one C32 cell context and a fixed drug library, rank every compound-dose "
            "condition so limited secondary-model or wet-lab checks are spent where STATE "
            "is most likely to mislead."
        ),
        facts=(
            ("query", f"{task['context']} cell context"),
            ("gallery", f"{task['candidate_count']} conditions"),
            ("hidden positives", f"{baseline['failure_count']} model failures"),
            ("verification budget", f"top 5% · {baseline['budget_count']} conditions"),
        ),
        source_label="REAL TAHOE TASK",
        extension=extension,
    )


def bio_drug_workflow(view: dict) -> str:
    """Show the measured target and the intended optimization loop."""

    workflow = _domain_workflow(
        title="Compound → virtual response → priority ranking → hidden evaluation",
        copy=(
            "Public evidence is available while ranking; measured Tahoe response losses "
            "join only inside the evaluator."
        ),
        badge="5% FIXED BUDGET",
        nodes=(
            ("Choose condition", "A frozen compound and dose in the C32 cell context."),
            ("Predict response", "STATE produces a 64 × 2,000 expression response."),
            ("Read evidence", "RDKit descriptors and STATE summaries remain label-free."),
            ("Rank for review", "AlphaApollo proposes which conditions to verify first."),
            ("Score privately", "Recall@5% reveals only aggregate ranking quality."),
        ),
    )
    evolution = view.get("evolution")
    loop_copy = (
        f"15 rounds recorded · accepted head {evolution['recall_at_5pct']:.3f} · "
        "rejected proposals rolled back"
        if evolution
        else "propose → score → retain best or revise; drug-loop result is not recorded yet"
    )
    loop_label = "ALPHAAPOLLO LOOP" if evolution else "TARGET ALPHAAPOLLO LOOP"
    branches = f"""<div class=workflow-branches>
  <div class=workflow-branch><b>{loop_label}</b> · {loop_copy}</div>
  <div class="workflow-branch direct"><b>CURRENT GPU4 ACCEPTANCE PATH</b> · run STATE →
    inspect six conditions → verify tool, receipt, and UI composition</div>
</div>"""
    return workflow.replace("</section>", branches + "</section>")


def bio_drug_run_summary(view: dict) -> str:
    """Contrast VC-only and AlphaApollo without inventing an unmeasured lift."""

    baseline = view["baseline"]
    inference = view["inference"]
    evolution = view.get("evolution")
    panel_failures = sum(row["released_state"]["model_failure"] for row in view["candidates"])
    if evolution:
        apollo_score = evolution["recall_at_5pct"]
        delta = evolution["delta"]
        relative = delta / baseline["recall_at_5pct"] if baseline["recall_at_5pct"] else 0.0
        apollo_hits = round(apollo_score * baseline["failure_count"])
        apollo_result = (
            f"<strong>{apollo_score:.3f}</strong><p>"
            f"{apollo_hits}/{baseline['failure_count']} failures "
            f"recovered in the same top {baseline['budget_count']}; "
            f"{relative:+.0%} relative lift.</p>"
        )
        badge = "MEASURED LIFT"
        delta_label = f"Δ +{delta:.3f}"
        trajectory = _drug_evolution_trajectory(evolution)
    else:
        apollo_result = (
            "<strong>NOT RUN</strong><p>No optimized ranking or measured lift is available. "
            "The architecture is richer; superiority becomes factual only when its recorded "
            f"Recall@5% exceeds {baseline['recall_at_5pct']:.3f}.</p>"
        )
        badge = "MEASURED LIFT PENDING"
        delta_label = "Δ PENDING"
        trajectory = ""
    return f"""<section class="domain-section drug-method-comparison" data-section=comparison>
  <header class=section-head><div><span class=section-kicker>METHOD COMPARISON</span>
    <h3>Why AlphaApollo can improve over the VC-only baseline</h3>
    <p>Both methods use STATE. The difference is whether its signal becomes a fixed
      one-pass ranking or evidence inside an evaluated revision loop.</p></div>
    <b>{badge}</b></header>
  <div class=drug-method-grid>
    <article class=drug-method-card><span>VC-ONLY · FIXED BASELINE</span>
      <h4>Rank once by STATE effect RMS</h4>
      <dl><div><dt>Evidence</dt><dd>one released VC response-strength scalar</dd></div>
        <div><dt>Search</dt><dd>none · fixed descending order</dd></div>
        <div><dt>Feedback</dt><dd>none</dd></div></dl>
      <strong>{baseline["recall_at_5pct"]:.3f}</strong>
      <p>{baseline["hits_at_budget"]}/{baseline["failure_count"]} failures recovered in
        the top {baseline["budget_count"]}.</p></article>
    <div class=drug-versus><span>VS</span><i>→</i><b>{delta_label}</b></div>
    <article class="drug-method-card apollo"><span>ALPHAAPOLLO · ADAPTIVE RANKER</span>
      <h4>Combine evidence, score, retain, and revise</h4>
      <dl><div><dt>Evidence</dt><dd>STATE response + RDKit profile/similarity</dd></div>
        <div><dt>Search</dt><dd>iterative ranking proposals</dd></div>
        <div><dt>Feedback</dt><dd>aggregate Recall@5% · accept or rollback</dd></div></dl>
      {apollo_result}</article>
  </div>
  {trajectory}
  <div class=drug-advantage-grid>
    <article><b>01 · OBJECTIVE-ALIGNED</b><p>Optimizes the fixed-budget retrieval metric,
      instead of assuming response magnitude is the right proxy.</p></article>
    <article><b>02 · MULTI-EVIDENCE</b><p>Can distinguish compounds with similar VC magnitude
      using task-bound chemical descriptors and similarity.</p></article>
    <article><b>03 · ADAPTIVE & AUDITABLE</b><p>Each proposal is scored; improvements are
      retained, regressions roll back, and sandbox receipts preserve the evidence
      trail.</p></article>
  </div>
  <div class=drug-acceptance-strip><b>CURRENT GPU4 EVIDENCE</b>
    <span>{len(view["candidates"])} preselected conditions · {panel_failures} failures ·
      {inference["duration_s"]:.2f}s · {esc(inference["gpu"]["name"])}</span>
    <small>Proves model + tools + UI composition, not AlphaApollo metric lift.</small></div>
</section>"""


def _drug_evolution_trajectory(evolution: dict) -> str:
    """Draw candidate scores and the retained head as an honest search trajectory."""

    rounds = evolution["rounds"]
    width, height = 680, 190
    left, top, plot_width, plot_height = 42, 18, 620, 125
    step = plot_width / max(1, len(rounds) - 1)

    proposal_points = []
    head_points = []
    dots = []
    head_score = float(rounds[0]["recall_at_5pct"])
    for index, row in enumerate(rounds):
        score = float(row["recall_at_5pct"])
        if row["status"] == "accepted":
            head_score = score
        x = left + index * step
        proposal_y = top + (1 - score) * plot_height
        head_y = top + (1 - head_score) * plot_height
        proposal_points.append(f"{x:.2f},{proposal_y:.2f}")
        head_points.append(f"{x:.2f},{head_y:.2f}")
        dots.append(
            f'<circle class="{esc(row["status"])}" cx="{x:.2f}" cy="{proposal_y:.2f}" '
            f'r="4"><title>round {row["round"]} · Recall@5% {score:.3f} · '
            f"{esc(row['status'])}</title></circle>"
        )
    grid = "".join(
        f'<line x1="{left}" x2="{left + plot_width}" y1="{y}" y2="{y}"/>'
        f'<text x="8" y="{y + 3}">{label}</text>'
        for label, y in (("1.0", top), ("0.5", top + plot_height / 2), ("0.0", top + plot_height))
    )
    labels = "".join(
        f'<text x="{left + index * step:.2f}" y="{height - 15}" text-anchor="middle">'
        f"{'S' if index == 0 else index}</text>"
        for index in range(len(rounds))
        if index == 0 or index % 3 == 0 or index == len(rounds) - 1
    )
    return f"""<div class="drug-trajectory drug-trajectory-line">
  <div><span>RECORDED SEARCH TRAJECTORY</span><b>GPT-5.6 SOL · HIGH · 15 ROUNDS</b></div>
  <svg viewBox="0 0 {width} {height}" role=img
    aria-label="Recall at 5 percent by drug evolution round">{grid}
    <polyline class=drug-proposal-line points="{" ".join(proposal_points)}"/>
    <polyline class=drug-head-line points="{" ".join(head_points)}"/>
    {"".join(dots)}{labels}</svg>
  <footer><span>gray · tested proposal</span><span>cyan · retained head</span>
    <strong>best {evolution["recall_at_5pct"]:.3f}</strong></footer>
</div>"""


def bio_drug_replay(view: dict) -> str:
    """Replay drug evidence inside the same media-and-trajectory shell as gene runs."""

    payload = json.dumps({"candidates": view["candidates"]}, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    baseline = view["baseline"]
    evolution = view.get("evolution")
    if evolution:
        score = f"{evolution['recall_at_5pct']:.3f}"
        recovered = round(evolution["recall_at_5pct"] * baseline["failure_count"])
        result = (
            f"+{evolution['delta']:.3f} vs VC-only · "
            f"{recovered}/{baseline['failure_count']} failures recovered"
        )
        loop_status = f"{evolution['rounds_completed']} ROUNDS"
        strategy = evolution["accepted_head"]
        trajectory = _drug_evolution_trajectory(evolution)
    else:
        score = "NOT RUN"
        result = "No optimized ranking or measured lift is recorded"
        loop_status = "LOOP PENDING"
        strategy = "GPU acceptance only"
        trajectory = ""
    return f"""<section class="bio-live bio-drug-live" data-bio-drug-replay
  data-bio-replay-shell>
  <div class=bio-live-controls><div class=bio-run-chip>GPU4 ACCEPTANCE · SIX CONDITIONS</div>
    <div class=bio-play-controls><button type=button data-drug-previous>←</button>
      <button type=button data-drug-play>▶ PLAY</button>
      <button type=button data-drug-next>→</button></div></div>
  <div class=bio-live-grid><article class=bio-replay-media>
    <header><b>LIVE VIRTUAL CELL RESPONSE</b>
      <span>Compound + dose → predicted response → review priority</span></header>
    <div class=bio-replay-scrubber><div><span>CONDITION SCRUBBER</span>
      <b data-drug-field=position>01 / {len(view["candidates"]):02d}</b></div>
      <input class=bio-slider data-drug-slider type=range min=0
        max={len(view["candidates"]) - 1} value=0
        aria-label="Choose GPU-tested drug condition"></div>
    <div class=drug-story>
      <article class=drug-stage-card><span>01 · PERTURB</span>
        <img class=drug-molecule data-drug-molecule
          alt="RDKit two-dimensional molecular structure">
        <small class=drug-profile-note>RDKIT 2D STRUCTURE · CANONICAL SMILES</small>
        <strong data-drug-field=compound>—</strong><b data-drug-field=dose>—</b>
        <em data-drug-field=formula>—</em><code data-drug-field=smiles>—</code>
        <div class=drug-descriptors><span data-drug-field=weight>MW —</span>
          <span data-drug-field=logp>LOGP —</span>
          <span data-drug-field=tpsa>TPSA —</span></div></article>
      <div class=bio-story-arrow><i></i><span>STATE</span></div>
      <article class=drug-stage-card><span>02 · VIRTUAL CELL</span>
        <div class=bio-matrix-head><b>VC FEATURE-RESPONSE PROFILE</b><i>Δ VS CONTROL</i></div>
        <svg class=drug-response-profile data-drug-profile viewBox="0 0 420 190" role=img
          aria-label="Mean STATE feature response across displayed pseudobulk outputs">
          <line class=drug-profile-zero x1=18 x2=402 y1=95 y2=95/>
          <polyline data-drug-profile-line points=""/>
          {"".join('<circle data-drug-profile-point r="4"/>' for _ in range(12))}</svg>
        <div class=bio-matrix-axis><span>MEAN OF 8 DISPLAYED OUTPUT ROWS</span>
          <span>12 TOP |Δ| FEATURES</span></div>
        <strong data-drug-field=effect>—</strong><b>GPU FORWARD EFFECT RMS</b>
        <p data-drug-field=features>—</p></article>
      <div class=bio-story-arrow><i></i><span>READOUT</span></div>
      <article class=drug-stage-card data-drug-evaluator><span>03 · RESPONSE QUALITY</span>
        <strong data-drug-field=verdict>—</strong><p data-drug-field=verdictCopy>—</p>
        <div class=drug-loss-head><span>RESPONSE MSE · LOWER IS BETTER</span></div>
        <div class=drug-loss><label>STATE MSE <i data-drug-state-bar></i>
          <b data-drug-field=stateLoss>—</b></label>
          <label>No-change MSE <i data-drug-floor-bar></i>
          <b data-drug-field=floorLoss>—</b></label></div>
        <small>Labels join only after inference. A STATE loss no better than the
          no-change control marks a high-priority review condition.</small></article>
    </div>
    <div class=drug-panel-caveat><b>DISPLAY NOTE</b><span>The acceptance input repeats the
      official C32 control-reference pseudobulk. Matrix rows validate the checkpoint path;
      they do not show biological single-cell variation.</span></div>
    <footer class=bio-canvas-footer><span>ACTUAL CHECKPOINT OUTPUT · 64 ROWS × 2,000 HVGS</span>
      <span>RDKit {esc(view["chemistry"]["rdkit_revision"])} · SANDBOX EXIT 0</span></footer>
  </article><aside class=bio-live-stats>
    <div class=bio-round-readout><div><strong data-drug-field=sidePosition>01</strong>
      <span> / {len(view["candidates"]):02d} CONDITIONS</span></div>
      <span class=bio-live-status data-drug-field=sideStatus>RECORDED</span></div>
    <div class=bio-primary-score><span>ALPHAAPOLLO RECALL @ FIXED 5% BUDGET</span>
      <strong>{score}</strong><b>{result}</b></div>
    <div class=bio-replay-baseline><span>VC-ONLY BASELINE</span>
      <strong>{baseline["recall_at_5pct"]:.3f}</strong>
      <b>{baseline["hits_at_budget"]}/{baseline["failure_count"]} failures ·
        top {baseline["budget_count"]}</b></div>
    <div class=bio-live-metrics>
      <div><span>Loop status</span><b>{loop_status}</b></div>
      <div><span>Task conditions</span><b>{view["task"]["candidate_count"]}</b></div>
      <div><span>Review budget</span><b>{baseline["budget_count"]}</b></div>
      <div><span>GPU forward</span><b>{view["inference"]["duration_s"]:.2f}s</b></div></div>
    {trajectory}
    <article class=bio-llm-output><span>LLM OUTPUT TRAJECTORY</span>
      <b>{esc(strategy)}</b><p>{esc(result)}</p></article>
    <div class=bio-evidence-tray>
      <article><span>STATE TOOL CALL</span>
        <p data-drug-field=sideEvidence>GPU response</p></article>
      <article><span>RDKIT EVIDENCE</span>
        <p>Structure · formula · descriptors · similarity</p></article>
      <article><span>SANDBOX DECISION</span><p>Aggregate metric accepts improvement;
        regressions roll back.</p></article></div>
  </aside></div>
</section>
<script id=bio-drug-data type=application/json>{payload}</script>
<script src="/ui-assets/bio_drug_replay.js"></script>"""


def bio_drug_details(view: dict) -> str:
    """Recorded candidate outcomes and immutable run receipts."""

    rows = []
    for candidate in view["candidates"]:
        released = candidate["released_state"]
        forward = candidate["gpu_forward"]
        outcome = "HIGH PRIORITY" if released["model_failure"] else "LOWER PRIORITY"
        rows.append(
            f"""<tr><td><b>{esc(candidate["compound"])}</b>
    <small>{candidate["dose_um"]:g} µM</small></td>
  <td class=num>{forward["effect_rms"]:.4f}</td>
  <td class=num>{released["predicted_effect_rms"]:.4f}</td>
  <td class=num>{released["state_mse_delta"]:.4f} / {released["no_change_mse_delta"]:.4f}</td>
  <td><span class="drug-outcome
    {"high" if released["model_failure"] else "lower"}">{outcome}</span></td></tr>"""
        )
    inference = view["inference"]
    receipt = view["chemistry"]["sandbox_receipt"]
    evolution = view.get("evolution")
    result_copy = (
        f"AlphaApollo {evolution['recall_at_5pct']:.3f} · Δ +{evolution['delta']:.3f}"
        if evolution
        else "AlphaApollo pending."
    )
    return f"""<section class=drug-detail>
  <header class=section-head><div><span class=section-kicker>RECORDED EVIDENCE</span>
    <h3>Why each condition is—or is not—a review priority</h3>
    <p>The evaluator compares STATE response MSE with the no-change MSE floor.</p>
    </div><b>6 / 6 COMPLETE</b></header>
  <div class=drug-baseline-note><b>STATE-SIGNAL BASELINE</b>
    <strong>{view["baseline"]["recall_at_5pct"]:.3f}</strong>
    <span>{view["baseline"]["hits_at_budget"]} / {view["baseline"]["failure_count"]}
      failures recovered in the top {view["baseline"]["budget_count"]};
      {result_copy}</span></div>
  <div class=drug-table-wrap><table class=drug-table><thead><tr><th>condition</th>
    <th>fresh GPU RMS</th><th>released RMS</th><th>STATE / no-change MSE</th>
    <th>review priority</th>
    </tr></thead><tbody>{"".join(rows)}</tbody></table></div>
  <div class=drug-receipts><span>CHECKPOINT
    <code>{esc(inference["checkpoint_sha256"][:16])}…</code></span>
    <span>OUTPUT <code>{esc(inference["output_sha256"][:16])}…</code></span>
    <span>CHEMISTRY IMAGE <code>{esc(receipt["image_digest"][:23])}…</code></span></div>
</section>"""


def bio_task_summary(view: dict) -> str:
    """The BIO task description before its workflow and loop summary."""

    task = view["task_detail"]
    matrix_view = view.get("response_matrix_view", {})
    matrix_profiles = matrix_view.get("profiles", {}) if matrix_view.get("available") else {}
    return _domain_task_summary(
        index=DOMAIN_INDEX["bio"],
        domain="BIO",
        heading="Scientific discovery loop",
        intro="Task context and scientific workflow precede the evolution evidence.",
        task_title=task["phenotype"],
        task_copy=task["scope_note"],
        facts=(
            ("dataset", task["dataset"]),
            ("split", task["split"]),
            ("candidates", task["candidate_count"]),
            ("objective", " · ".join(task["metrics"])),
        ),
        source_label="RECORDED RUN",
        extension=_bio_ml_task_brief(view, matrix_profiles),
    )


def bio_baseline_comparison(view: dict) -> str:
    """Compare the accepted AlphaApollo head with a strictly matched VC-only baseline."""

    comparison = view.get("baseline_comparison")
    if comparison is None:
        return """<section class=domain-section data-section=baseline>
  <header class=section-head><div><span class=section-kicker>CONTROL COMPARISON</span>
    <h3>AlphaApollo vs VC-only baseline</h3>
    <p>No baseline with the same task, checkpoint, and PerturbHD revision is attached.</p>
    </div><b>BASELINE NOT ATTACHED</b></header>
</section>"""

    def metric_cells(metrics: Mapping[str, float], *, delta: bool = False) -> str:
        cells = []
        for metric in METRICS:
            value = metrics[metric]
            classes = ""
            if delta:
                classes = "positive" if value > 0 else "negative" if value < 0 else ""
            formatted = f"{value:+.3f}" if delta else f"{value:.3f}"
            cells.append(
                f'<div><span>{esc(metric)}</span><strong class="{classes}">'
                f"{formatted}</strong></div>"
            )
        return "".join(cells)

    apollo = metric_cells(comparison["apollo_metrics"])
    baseline = metric_cells(comparison["baseline_metrics"])
    delta = metric_cells(comparison["delta"], delta=True)
    return f"""<section class=domain-section data-section=baseline>
  <header class=section-head><div><span class=section-kicker>CONTROL COMPARISON</span>
    <h3>AlphaApollo vs VC-only baseline</h3>
    <p>Same dataset, phenotype, candidate set, STATE checkpoint, and evaluator revision.</p>
    </div><b>MATCHED CONTROL</b></header>
  <div class=bio-baseline-grid>
    <article class=bio-baseline-card><span>ALPHAAPOLLO ACCEPTED HEAD</span>
      <b>{esc(comparison["apollo_strategy_id"])}</b>
      <div class=bio-baseline-metrics>{apollo}</div></article>
    <article class=bio-baseline-card><span>VC-ONLY BASELINE</span>
      <b>{esc(comparison["method"])} · {esc(comparison["run_id"])}</b>
      <div class=bio-baseline-metrics>{baseline}</div></article>
    <article class="bio-baseline-card delta"><span>ALPHAAPOLLO − BASELINE</span>
      <b>Measured metric delta</b><div class=bio-baseline-metrics>{delta}</div></article>
  </div>
  <p class=bio-baseline-note>Positive values favor AlphaApollo; negative values favor VC-Ridge; zero
    means no measured difference on this run.</p>
</section>"""


def _domain_task_summary(
    *,
    index: str,
    domain: str,
    heading: str,
    intro: str,
    task_title: str,
    task_copy: str,
    facts: tuple[tuple[str, object], ...],
    source_label: str,
    extension: str = "",
) -> str:
    """Shared task-first information hierarchy for every domain page."""

    fact_cards = "".join(
        f"<div class=task-fact><span>{esc(label)}</span><b>{esc(value)}</b></div>"
        for label, value in facts
    )
    return f"""<section class=domain-task data-section=task>
<div class=domain-heading><div><span class=index>{esc(index)} · {esc(domain)}</span>
  <h2>{esc(heading)}</h2><p>{esc(intro)}</p></div>
  <span class="source-chip ready">{esc(source_label)}</span></div>
<div class=bio-task-grid>
  <article class=task-brief><span class=kicker>TASK DESCRIPTION</span>
    <h3>{esc(task_title)}</h3><p>{esc(task_copy)}</p></article>
  <div class=task-facts>{fact_cards}</div>
</div>{extension}</section>"""


def _domain_workflow(
    *, title: str, copy: str, badge: str, nodes: tuple[tuple[str, str], ...]
) -> str:
    items = []
    for index, (label, detail) in enumerate(nodes, start=1):
        items.append(
            f"<article class=workflow-node><i>{index:02d}</i><b>{esc(label)}</b>"
            f"<small>{esc(detail)}</small></article>"
        )
        if index < len(nodes):
            items.append("<span class=workflow-arrow aria-hidden=true></span>")
    return f"""<section class=domain-workflow data-section=workflow>
  <header class="section-head domain-workflow-head"><div>
    <span>WORKFLOW</span><h3>{esc(title)}</h3>
    <p>{esc(copy)}</p></div><b>{esc(badge)}</b></header>
  <div class=workflow-strip>{"".join(items)}</div>
</section>"""


def vla_task_summary(view: dict | None) -> str:
    if view is None:
        return ""
    identity = view.get("instance_identity", {})
    benchmark = identity.get("benchmark") or identity.get("task", {}).get("benchmark")
    return _domain_task_summary(
        index=DOMAIN_INDEX["vla"],
        domain="VLA",
        heading="Embodied task execution",
        intro="Task context, recorded video, and execution evidence for each condition.",
        task_title=view["case_title"],
        task_copy=view["task_instruction"],
        facts=(
            ("benchmark", str(benchmark).upper() if benchmark else "UNKNOWN"),
            ("case", view["case_id"]),
            ("conditions", len(view["conditions"])),
            ("success criterion", "official environment completion"),
        ),
        source_label="RECORDED TRAJECTORIES",
    )


def vla_workflow(view: dict | None) -> str:
    if view is None:
        return ""
    steps = [one["environment_steps"] for one in view["conditions"]]
    total_steps = sum(steps) if all(value is not None for value in steps) else "UNKNOWN"
    workflow = _domain_workflow(
        title="Observation → reasoning → action → environment feedback",
        copy=(
            "Each condition is replayed through the same task and outcome contract; "
            "the event stream exposes where their control paths differ."
        ),
        badge=f"{total_steps} ENV STEPS",
        nodes=(
            ("Observe scene", "Episode frames expose objects, robot state, and task progress."),
            ("Select control", "The agentic condition can plan and invoke its declared tools."),
            ("Execute VLA chunk", "VLA actions advance the robot for a bounded control horizon."),
            ("Read feedback", "New observations trigger correction, continuation, or termination."),
            ("Verify outcome", "The environment records official success and termination reason."),
        ),
    )
    branches = (
        "<div class=workflow-branches>"
        + "".join(
            f"<div class=workflow-branch><b>{esc(condition['display_name'])}</b> · "
            f"{esc(', '.join(condition['tool_grant']) or 'tool grant unavailable')} · "
            f"{esc(condition['vla_calls'] if condition['vla_calls'] is not None else 'unknown')}"
            " VLA calls</div>"
            for condition in view["conditions"]
        )
        + "</div>"
    )
    return workflow.replace("</section>", branches + "</section>")


def vla_loop_summary(view: dict) -> str:
    """Compact condition outcomes for the shared overview block."""

    cards = []
    for condition in view["conditions"]:
        result = (
            "UNKNOWN"
            if condition["official_success"] is None
            else "SUCCESS"
            if condition["official_success"]
            else "NOT SUCCESSFUL"
        )
        steps = condition["environment_steps"]
        calls = condition["vla_calls"]
        cards.append(
            f"""<article class=loop-summary-card><span>{esc(condition["display_name"])}</span>
  <b>{result}</b><p>{esc(condition["termination_reason"])}</p>
  <div><small>{esc(steps if steps is not None else "unknown")} env steps</small>
    <small>{esc(calls if calls is not None else "unknown")} VLA calls</small>
    <small>{esc(_seconds(condition["wall_time_s"]))}</small></div></article>"""
        )
    return f"""<div class=loop-summary-grid aria-label="VLA condition loop summary">
  {"".join(cards)}
</div>"""


def vla_step_details(view: dict) -> str:
    """Project every visible VLA trajectory event into the shared detail-card grammar."""

    groups = []
    for condition in view["conditions"]:
        cards = []
        if condition.get("accounting") is not None:
            accounting = condition["accounting"]
            cards.append(
                "<details class=math-step><summary>Execution accounting · "
                f"{esc(accounting['status'])} · {esc(accounting['scope'])}</summary>"
                "<div class=math-step-body><pre>"
                f"{esc(json.dumps(accounting, indent=2))}</pre></div></details>"
            )
        for index, event in enumerate(condition["events"], start=1):
            status_class = "valid" if event["status"] == "complete" else ""
            end = event["end_time_s"]
            duration = (
                "—"
                if end is None or event["time_s"] is None
                else _seconds(max(0, end - event["time_s"]))
            )
            stats = "".join(
                (
                    _math_stat("time", _seconds(event["time_s"])),
                    _math_stat("duration", duration),
                    _math_stat("category", event["category"]),
                    _math_stat("status", event["status"], good=event["status"] == "complete"),
                )
            )
            cards.append(
                f"""<details class=math-step>
  <summary><span class=math-step-index>{index:02d}</span>
    <span class=math-step-title><b>{esc(event["label"])}</b>
      <span>{esc(event["kind"])} · {_seconds(event["time_s"])}</span></span>
    <span class="math-step-status {status_class}">{esc(event["category"])}</span></summary>
  <div class=math-step-body><article class=proposal-copy><h4>TRAJECTORY OUTPUT</h4>
    <p>{esc(event["text"] or "No text payload recorded for this action.")}</p></article>
    <div class=math-stats>{stats}</div></div>
</details>"""
            )
        groups.append(
            f"""<section class=vla-detail-group><header><div><span>CONDITION</span>
  <h3>{esc(condition["display_name"])}</h3></div>
  <b>{len(condition["events"])} / {condition["event_count"]} EVENTS</b></header>
  <div class=math-steps>{"".join(cards)}</div></section>"""
        )
    return "".join(groups)


def math_task_summary(view: dict | None) -> str:
    if view is None:
        return ""
    display = view["display"]
    application = display["application"]
    if view["task_type"] == "knot":
        facts = (
            ("mathematical model", display["technical_name"]),
            ("public demo case", view.get("public_demo_case_count") or len(view["replay_cases"])),
            ("success target", application["success"]),
            ("acceptance owner", "Trusted Regina replay"),
        )
    else:
        facts = (
            ("mathematical model", display["technical_name"]),
            ("largest problem", view["representative_case"]["label"]),
            ("success target", application["success"]),
            ("measured cases", view["evaluation_case_count"]),
        )
    fact_cards = "".join(
        f"<div class=task-fact><span>{esc(label)}</span><b>{esc(value)}</b></div>"
        for label, value in facts
    )
    return f"""<section class="domain-task math-application" data-section=task>
<div class=domain-heading><div><span class=index>{DOMAIN_INDEX["math"]} · MATH</span>
  <h2>{esc(display["heading"])}</h2><p>{esc(display["intro"])}</p></div>
  <span class="source-chip ready">ALPHAAPOLLO MATH DEMO</span></div>
<div class=math-application-grid>
  <article class=task-brief><span class=kicker>
    REAL-WORLD MISSION · {esc(application["sector"])}</span>
    <h3>{esc(application["mission"])}</h3><p>{esc(application["story"])}</p></article>
  <article class=math-impact><span>WHY ITERATION MATTERS</span>
    <p>{esc(application["impact"])}</p></article>
</div>
<div class="task-facts math-application-facts">{fact_cards}</div>
</section>"""


def math_workflow(view: dict | None) -> str:
    if view is None:
        return ""
    display = view["display"]
    improved = sum(step["status"] == "improved" for step in view["steps"])
    if view["task_type"] == "cgal":
        proposal_node = (
            "Call the CGAL tool",
            "The solver records bounded controls; a successful tool call produces one "
            "complete candidate mesh for that round.",
        )
        evaluation_node = (
            "Measure independently",
            "The protected reference is used only by the trusted Verifier to recompute "
            "surface and feature metrics.",
        )
    elif view["task_type"] == "knot":
        proposal_node = (
            "Use Regina tools",
            "The model submits a bounded state-local certificate; the adapter records "
            "the tool evidence and the Verifier owns acceptance.",
        )
        evaluation_node = (
            "Replay public demo",
            f"{display['evaluation']} is measured on the recorded public demo case; "
            "no held-out split is claimed.",
        )
    else:
        proposal_node = (
            "Propose algorithm",
            "The solver records a concrete algorithm and code change for each of "
            f"{len(view['steps'])} rounds.",
        )
        evaluation_node = (
            "Evaluate held-out",
            f"{display['evaluation']} is measured across "
            f"{view['evaluation_case_count'] or 'the recorded'} evaluation cases.",
        )
    return _domain_workflow(
        title="Propose → validate → evaluate → retain or revise",
        copy=display["workflow"],
        badge=f"{len(view['steps'])}× EVOLUTION LOOP",
        nodes=(
            proposal_node,
            (
                "Validate contract",
                f"{display['validation']} are checked before a result can be scored.",
            ),
            evaluation_node,
            ("Retain best", f"{improved} proposals improved the accepted best-so-far solution."),
            (
                "Revise from feedback",
                "Candidate and best curves remain visible for the next iteration.",
            ),
        ),
    )


def bio_evolution_summary(view: dict) -> str:
    """Show the score curve and a compact evidence digest for every BIO round."""

    evaluated = [one for one in view["rounds"] if one.get("metrics")]
    if not evaluated:
        return ""
    width, height = 680, 190
    left, top, plot_width, plot_height = 42, 18, 620, 125
    step = plot_width / max(1, len(evaluated) - 1)

    def point(one: dict, metric: str, index: int) -> tuple[float, float]:
        value = float(one["metrics"][metric])
        return left + index * step, top + (1 - value) * plot_height

    budget_points = [point(one, "recall_at_budget", index) for index, one in enumerate(evaluated)]
    fdr_points = [point(one, "recall_at_fdr", index) for index, one in enumerate(evaluated)]
    budget_line = " ".join(f"{x:.2f},{y:.2f}" for x, y in budget_points)
    fdr_line = " ".join(f"{x:.2f},{y:.2f}" for x, y in fdr_points)
    dots = "".join(
        f'<circle class=budget-dot cx="{budget[0]:.2f}" cy="{budget[1]:.2f}" r="4"/>'
        f'<circle class=fdr-dot cx="{fdr[0]:.2f}" cy="{fdr[1]:.2f}" r="3.5"/>'
        f'<text x="{budget[0]:.2f}" y="{height - 15}" text-anchor="middle">'
        f"{'S' if one['round'] == 0 else 'R' + str(one['round'])}</text>"
        for one, budget, fdr in zip(evaluated, budget_points, fdr_points, strict=True)
    )
    grid = "".join(
        f'<line class=grid x1="{left}" x2="{left + plot_width}" y1="{y}" y2="{y}"/>'
        f'<text x="8" y="{y + 3}">{label}</text>'
        for label, y in (("1.0", top), ("0.5", top + plot_height / 2), ("0.0", top + plot_height))
    )
    cards = "".join(_bio_digest_card(one) for one in evaluated)
    return f"""<section class="domain-section bio-evolution-detail" data-section=results>
  <header class="section-head bio-detail-head"><div>
    <span class=section-kicker>EVOLUTION RESULTS</span>
    <h3>Score evolution and proposal digest</h3>
    <p>Every rejected branch remains visible beside the accepted-head trajectory.</p></div>
    <div class=bio-curve-legend><span><i></i>Recall@Budget</span>
      <span><i></i>Recall@FDR</span></div></header>
  <svg class=bio-score-plot viewBox="0 0 {width} {height}" role=img
    aria-label="BIO recall metrics by evolution round">{grid}
    <polyline class=budget-line points="{budget_line}"/>
    <polyline class=fdr-line points="{fdr_line}"/>{dots}</svg>
  <div class=bio-round-digest>{cards}</div>
</section>"""


def _bio_digest_card(one: dict) -> str:
    metrics = one["metrics"]
    cumulative = one["cumulative"]
    label = "Seed" if one["round"] == 0 else f"Round {one['round']}"
    genes = "".join(f"<code>{esc(gene)}</code>" for gene in one["ranking_top10"][:6])
    copy = one.get("rationale") or one["reason"]
    return f"""<article class="bio-digest-card {esc(one["status"])}">
  <div class=bio-digest-top><b>{label} · {esc(one["status"])}</b>
    <div class=bio-digest-scores><span>B {metrics["recall_at_budget"]:.3f}</span>
      <span>F {metrics["recall_at_fdr"]:.3f}</span></div></div>
  <p class=bio-digest-copy>{esc(copy)}</p><div class=bio-digest-genes>{genes}</div>
  <div class=bio-digest-evidence>
    <div><b>{cumulative["state_calls"]}</b><span>STATE CALLS</span></div>
    <div><b>{cumulative["unique_candidates_inspected"]}</b><span>GENES INSPECTED</span></div>
    <div><b>{cumulative["artifacts"]}</b><span>ARTIFACTS</span></div></div>
</article>"""


def _bio_ml_task_brief(view: dict, matrix_profiles: dict) -> str:
    """Describe the recorded BIO objective in compact ML vocabulary."""

    task = view["task_detail"]
    provenance = view["provenance"]
    profile = next(iter(matrix_profiles.values()), {})
    cells = profile.get("source_cell_count", "—")
    features = profile.get("source_feature_count", "—")
    budget = next(
        (
            metric.split("=", 1)[1]
            for metric in task["metrics"]
            if metric.startswith("Recall@Budget=")
        ),
        "the fixed budget",
    )
    fdr = next(
        (metric.split("=", 1)[1] for metric in task["metrics"] if metric.startswith("Recall@FDR=")),
        "the fixed threshold",
    )
    phenotype = str(task["phenotype"]).removeprefix("HALLMARK_").replace("_", " ")
    labels = "hidden" if not provenance["hidden_labels_visible_to_agent"] else "visible"
    return f"""<div class="bio-task-brief bio-task-brief-overview">
  <div class=bio-task-intro><h4>LABEL-EFFICIENT GENE RANKING</h4>
  <p>Learn a ranking of <b>{task["candidate_count"]} gene perturbations</b> that places true
    regulators of <b>{esc(phenotype)}</b> inside a fixed experimental budget.</p></div>
  <dl>
    <div><dt>INPUT</dt><dd>Candidate gene + basal K562 cell state</dd></div>
    <div><dt>SIMULATOR</dt><dd>STATE predicts a {cells} × {features} cell–feature matrix
      per gene</dd></div>
    <div><dt>OUTPUT</dt><dd>Complete ranking; top {esc(budget)} advances to validation</dd></div>
    <div><dt>FEEDBACK</dt><dd>Aggregate Recall@Budget / Recall@FDR≤{esc(fdr)};
      hit labels {labels}</dd></div>
  </dl>
  <div class=bio-task-loop><span>LLM RE-RANK</span><i>→</i><span>VC EVIDENCE</span><i>→</i>
    <span>SCORE</span><i>→</i><span>KEEP / ROLLBACK</span></div>
  <aside><b>APPLICATION VALUE</b><span>Allocate scarce wet-lab assays to likely pathway
    regulators first, while keeping model evidence and every ranking revision
    auditable.</span></aside>
</div>"""


def bio_step_replay(view: dict) -> str:
    """Animate recorded BIO rounds beside their model/tool/evaluator trajectory."""

    recorded_effects: dict[str, float] = {}
    for one in view["rounds"]:
        for call in one["tool_evidence"]:
            for item in (*call.get("proposal_effects", ()), *call.get("top_effects", ())):
                recorded_effects[str(item["gene"])] = float(item["effect"])
    matrix_view = view.get("response_matrix_view", {})
    matrix_profiles = matrix_view.get("profiles", {}) if matrix_view.get("available") else {}
    locus_view = view.get("gene_locus_view", {})
    gene_loci = locus_view.get("loci", {}) if locus_view.get("available") else {}
    rounds = []
    for one in view["rounds"]:
        call = one["tool_evidence"][0] if one["tool_evidence"] else None
        proposal_effects = [
            {"gene": gene, "effect": recorded_effects[gene]}
            for gene in one["ranking_top10"]
            if gene in recorded_effects
        ]
        rounds.append(
            {
                "round": one["round"],
                "status": one["status"],
                "strategy": one["strategy_id"],
                "proposal": one.get("rationale") or one["reason"],
                "genes": one["ranking_top10"],
                "metrics": one["metrics"],
                "cumulative": one["cumulative"],
                "tool": call["tool"] if call else None,
                "queried": len(call["queried_candidates"]) if call else 0,
                "effects": call["top_effects"] if call else [],
                "proposal_effects": proposal_effects,
                "artifacts": len(call["artifact_refs"]) if call else 0,
                "decision": one["reason"],
                "response_profile": matrix_profiles.get(one["ranking_top10"][0])
                if one["ranking_top10"]
                else None,
                "gene_locus": gene_loci.get(one["ranking_top10"][0])
                if one["ranking_top10"]
                else None,
            }
        )
    comparison = view.get("baseline_comparison")
    baseline_budget = (
        float(comparison["baseline_metrics"]["recall_at_budget"])
        if comparison is not None
        else None
    )
    payload = json.dumps(
        {"rounds": rounds, "baseline_recall_at_budget": baseline_budget},
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    gene_labels = "".join(f"<span data-bio-gene={index}>—</span>" for index in range(5))
    timeline = "".join(
        f'<button type=button class="{esc(one["status"])}" data-bio-frame={index}>'
        f"{'S' if one['round'] == 0 else one['round']}</button>"
        for index, one in enumerate(rounds)
    )
    baseline = (
        f"""<div class=bio-replay-baseline><span>VC-ONLY BASELINE</span>
      <strong>{baseline_budget:.3f}</strong>
      <b data-bio-field=baselineDelta>AlphaApollo ±0.000</b></div>"""
        if baseline_budget is not None
        else ""
    )
    return f"""<section class=bio-live data-bio-replay data-bio-replay-shell>
  <div class=bio-live-controls><div class=bio-run-chip>STATE · GENE RANKING EVOLUTION</div>
    <div class=bio-play-controls><button type=button data-bio-previous>←</button>
      <button type=button data-bio-play>▶ PLAY</button>
      <button type=button data-bio-next>→</button></div></div>
  <div class=bio-live-grid><article class=bio-replay-media>
    <header><b>LIVE VIRTUAL CELL RESPONSE</b>
      <span>Gene perturbation → predicted pathway response</span></header>
    <div class=bio-replay-scrubber><div><span>EVOLUTION SCRUBBER</span>
      <b data-bio-field=scrub>SEED / {len(rounds) - 1:02d}</b></div>
      <input class=bio-slider data-bio-slider type=range min=0 value=0
        aria-label="Choose AlphaApollo BIO round">
      <div class=bio-replay-timeline>{timeline}</div></div>
    <div class=bio-replay-stage>
      <div class=bio-scene-note>LOCUS SCHEMATIC · MATRIX FROM RAW STATE OUTPUT</div>
      <div class=bio-cell-story>
        <article class=bio-perturb-panel data-bio-perturb-panel>
          <span>01 · PERTURB</span>
          <svg class=bio-gene-locus viewBox="0 0 220 132" role=img
            aria-label="Schematic gene-level STATE perturbation locus; not to scale">
            <text class=locus-caption x=110 y=16 text-anchor=middle>CURRENT TOP-RANKED GENE</text>
            <path class=locus-bracket d="M35 27 V34 H185 V27"/>
            <path class=locus-target d="M110 34 V45 M105 40 L110 45 L115 40"/>
            <text class=locus-end data-bio-field=locusLeft x=10 y=65>5′</text>
            <text class=locus-end data-bio-field=locusRight x=201 y=65>3′</text>
            <path class=locus-intron d="M25 59 H199"/>
            <g class=locus-direction data-bio-locus-direction><path d="M58 55 L64 59 L58 63"/>
              <path d="M101 55 L107 59 L101 63"/><path d="M148 55 L154 59 L148 63"/></g>
            <g class=locus-exons data-bio-locus-exons></g>
            <text class=locus-note data-bio-field=locusCoordinate x=110 y=84 text-anchor=middle>
              ENSEMBL LOCUS UNAVAILABLE</text>
            <text class=locus-effect-label x=25 y=105>PREDICTED PATHWAY Δ</text>
            <path class=locus-effect-axis d="M25 115 H195 M110 110 V120"/>
            <rect class=locus-effect data-bio-locus-effect x=110 y=112 width=0 height=6 rx=2/>
          </svg>
          <strong data-bio-field=perturbGene>—</strong>
          <b class=bio-response-level data-bio-field=perturbLevel>RELATIVE EFFECT —</b>
          <p>top-ranked gene-level in-silico perturbation</p></article>
        <div class=bio-story-arrow><i></i><span>STATE</span></div>
        <article class=bio-cell-panel data-bio-cell-response><span>02 · VIRTUAL CELL</span>
          <div class=bio-matrix-head><b>RAW VC RESPONSE MATRIX</b>
            <i data-bio-field=matrixDirection>Δ VS CONTROL</i></div>
          <div class=bio-response-matrix data-bio-response-matrix
            aria-label="Raw STATE predicted-cell response matrix">
            {"".join("<i></i>" for _ in range(8 * 12))}</div>
          <div class=bio-matrix-axis><span>8 PREDICTED CELLS</span>
            <span>12 TOP STATE FEATURES</span></div>
          <b class=bio-response-level data-bio-field=cellActivity>RAW MATRIX —</b>
          <p data-bio-field=matrixDetail>response matrix unavailable</p></article>
        <div class=bio-story-arrow><i></i><span>READOUT</span></div>
        <article class=bio-response-panel data-bio-pathway-response>
          <span>03 · PATHWAY RESPONSE</span>
          <small>{esc(view["system"])}</small>
          <strong data-bio-field=effect>—</strong>
          <p data-bio-field=direction>no recorded effect</p>
          <div class=bio-pathway-pulse aria-label="Animated pathway activity">
            <i></i><i></i><i></i><i></i><i></i><i></i></div>
          <div class=bio-effect-track><i></i><b data-bio-effect-bar></b></div>
          <div class=bio-effect-axis><span>−</span><span>0</span><span>+</span></div></article>
      </div>
      <div class=bio-proposal-strip><b>ACTIVE PROPOSAL</b>{gene_labels}</div>
    </div>
    <footer class=bio-canvas-footer><span>CALIBRATED PREDICTED MEAN DIFFERENCE</span>
      <span>RECORDED STATE EVIDENCE · LABEL-FREE</span></footer>
  </article><aside class=bio-live-stats>
    <div class=bio-round-readout><div><strong data-bio-field=round>SEED</strong>
      <span> / <b data-bio-field=total>05</b> ROUNDS</span></div>
      <span class=bio-live-status data-bio-field=status>ACCEPTED</span></div>
    <div class=bio-primary-score><span>RECALL @ FIXED PROPOSAL BUDGET</span>
      <strong data-bio-field=score>0.000</strong>
      <b><span data-bio-field=delta>—</span> change this round ·
        <span data-bio-field=best>0.000</span> best</b></div>
    {baseline}
    <div class=bio-live-metrics>
      <div><span>Recall @ FDR</span><b data-bio-field=fdr>0.000</b></div>
      <div><span>STATE calls</span><b data-bio-field=calls>0</b></div>
      <div><span>Genes inspected</span><b data-bio-field=inspected>0</b></div>
      <div><span>Evidence artifacts</span><b data-bio-field=artifacts>0</b></div></div>
    <div class=bio-curve-head><span><i></i>Recall@Budget <i></i>Recall@FDR</span>
      <b>HIGHER IS BETTER</b></div>
    <svg data-bio-curve viewBox="0 0 420 150" role=img
      aria-label="Recall at budget and recall at FDR by BIO round"></svg>
    <article class=bio-llm-output><span>LLM OUTPUT TRAJECTORY</span>
      <b data-bio-field=strategy>VC-Ridge seed</b>
      <p data-bio-field=proposal>—</p></article>
    <div class=bio-evidence-tray>
      <article><span>STATE TOOL CALL</span><p data-bio-field=tool>Seed baseline</p></article>
      <article><span>RETURNED EVIDENCE</span>
        <p data-bio-field=evidence>No tool evidence</p></article>
      <article><span>SANDBOX DECISION</span><p data-bio-field=decision>—</p></article></div>
  </aside></div>
</section>
<script id=bio-replay-data type=application/json>{payload}</script>
<script src="/ui-assets/bio_replay.js"></script>"""


def bio_step_details(view: dict) -> str:
    """Every BIO proposal in the same expandable detail grammar as MATH."""

    cards = []
    for index, one in enumerate(view["rounds"]):
        metrics = one["metrics"]
        cumulative = one["cumulative"]
        label = "S" if one["round"] == 0 else f"R{one['round']:02d}"
        title = "VC-Ridge seed" if one["round"] == 0 else one["strategy_id"]
        stats = "".join(
            (
                _math_stat("recall @ budget", metrics.get("recall_at_budget"), good=True),
                _math_stat("recall @ FDR", metrics.get("recall_at_fdr")),
                _math_stat("STATE calls", cumulative["state_calls"]),
                _math_stat("genes inspected", cumulative["unique_candidates_inspected"]),
                _math_stat("artifacts", cumulative["artifacts"]),
                _math_stat("decision", one["status"], good=one["status"] == "accepted"),
            )
        )
        genes = "".join(f"<code>{esc(gene)}</code>" for gene in one["ranking_top10"])
        open_attribute = " open" if index in (0, 1, len(view["rounds"]) - 1) else ""
        cards.append(
            f"""<details class="math-step bio-step" id="bio-step-{one["round"]}"{open_attribute}>
  <summary><span class=math-step-index>{label}</span>
    <span class=math-step-title><b>{esc(title)}</b><span>{esc(one["reason"])}</span></span>
    <span class="math-step-status {esc(one["status"])}">{esc(one["status"])}</span></summary>
  <div class=math-step-body><article class=proposal-copy><h4>DETAILED PROPOSAL</h4>
    <p>{esc(one.get("rationale") or one["reason"])}</p>
    <div class=gene-list>{genes}</div></article><div class=math-stats>{stats}</div></div>
</details>"""
        )
    return f"<div class=math-steps>{''.join(cards)}</div>"


def vla_comparison_pending() -> str:
    """Honest VLA media/trajectory shell while the matched bundle is pending."""

    rows = (
        ("Video-aligned event", "Playback time will select the active execution event."),
        ("Agent / VLA action", "Planning and vla_act calls will remain visibly distinct."),
        (
            "Outcome & provenance",
            "Backend result, tool grant, and instance identity stay auditable.",
        ),
    )
    trajectory = "".join(
        f"<div class=trajectory-row><b>{esc(title)}</b><span>{esc(copy)}</span></div>"
        for title, copy in rows
    )
    return f"""<div class=domain-heading><div><span class=index>02 · VLA</span>
  <h2>Video + execution trajectory</h2>
  <p>The robotics comparison pattern is reserved here without presenting
  historical data as a new run.</p></div>
  <span class="source-chip pending">DATA PENDING</span></div>
<div class=vla-shell>
  <div class=vla-media><div class=vla-media-empty><span class=vla-camera>▶</span>
    <strong>Matched episode video will appear here</strong>
    <p>Upload the VLA bundle to activate synchronized playback, preview windows,
    and the timeline cursor.</p>
  </div></div>
  <aside class=trajectory-shell><div class=trajectory-head><b>EXECUTION TRAJECTORY</b>
    <span>video-synchronized · newest active event</span></div>
    <div class=trajectory-empty>{trajectory}</div>
  </aside>
</div>"""


def vla_comparison(view: dict) -> str:
    """Render a real normalized VLA bundle in the shared Workbench shell."""

    runs = "".join(_vla_run(condition) for condition in view["conditions"])
    eligibility = (
        "EVALUATION EVIDENCE"
        if view["comparison_status"] == "single_run"
        else "HISTORICAL REFERENCE"
    )
    if view["positive_demo_eligibility"]:
        eligibility = "VERIFIED AGENTIC WIN"
    return f"""<section class=domain-section data-section=results>
<header class=section-head><div>
  <span class=section-kicker>EXECUTION RESULTS</span>
  <h3>Condition comparison</h3>
  <p>Recorded control paths and auditable outcomes.</p></div>
  <b>{eligibility}</b></header>
<div class=vla-notice>{esc(view["provenance_notice"])}</div>
<div class=vla-case-head><div><span class=hero-kicker>{esc(view["case_id"])}</span>
  <h3>{esc(view["case_title"])}</h3><p>{esc(view["task_instruction"])}</p></div>
  <span class=source-chip>{esc(view["comparison_status"]).replace("_", " ")}</span></div>
<div class=vla-runs>{runs}</div>{_vla_sync_script()}</section>"""


def _vla_run(condition: dict) -> str:
    result = (
        "unknown"
        if condition["official_success"] is None
        else "success"
        if condition["official_success"]
        else "failure"
    )
    result_label = (
        "outcome unavailable"
        if condition["official_success"] is None
        else "official success"
        if condition["official_success"]
        else "not successful"
    )
    events = "".join(_vla_event(event) for event in condition["events"])
    video = condition["video"]
    duration = float(video["duration_s"] or 0)
    segments = "".join(
        f'<i class=vla-segment style="left:{100 * float(segment["start_s"]) / duration:.3f}%;'
        f'width:{100 * (float(segment["end_s"]) - float(segment["start_s"])) / duration:.3f}%" '
        f'title="{esc(segment.get("label", "preview"))}"></i>'
        for segment in video["preview_segments"]
        if duration > 0
    )
    metrics = (
        ("result", result),
        ("env steps", condition["environment_steps"]),
        ("VLA calls", condition["vla_calls"]),
        (
            "handler entries" if condition.get("accounting") else "tool calls",
            condition["tool_calls"],
        ),
        ("wall time", _seconds(condition["wall_time_s"])),
        ("events shown", f"{len(condition['events'])} / {condition['event_count']}"),
    )
    metric_cards = "".join(
        f'<div><span>{esc(label)}</span><b title="{esc(value)}">{esc(value)}</b></div>'
        for label, raw_value in metrics
        for value in ("unknown" if raw_value is None else raw_value,)
    )
    tools = ", ".join(condition["tool_grant"]) or "tool grant unavailable"
    media = (
        f'<video controls playsinline preload=metadata src="{esc(video["url"])}"></video>'
        if video.get("url")
        else f"<p>Video: {esc(video.get('status', 'unavailable'))}</p>"
    )
    return f"""<article class="vla-run {esc(condition["id"])}" data-vla-run>
  <header class=vla-run-head><div><h4>{esc(condition["display_name"])}</h4>
    <p>{esc(tools)}</p></div><span class="vla-result {result}">{result_label}</span></header>
  <div class=vla-run-body><div class=vla-video-column><div class=vla-video-wrap>
    {media}
    <span class=vla-phase>FULL REPLAY · {esc(_seconds(video["duration_s"]))}</span></div></div>
    <section class=vla-stream><div class=vla-stream-head><b>EXECUTION TRAJECTORY</b>
      <span>{condition["event_count"]} recorded events</span></div>
      <div class=vla-events>{events}</div></section></div>
  <div class=vla-metrics>{metric_cards}</div>
  <div class=vla-timeline>{segments}<i class=vla-cursor></i></div>
</article>"""


def _vla_event(event: dict) -> str:
    text = str(event["text"])
    if len(text) > 420:
        text = text[:419] + "…"
    time_attribute = "" if event["time_s"] is None else f' data-time="{float(event["time_s"]):.6f}"'
    return f"""<article class=vla-event{time_attribute}
  data-category="{esc(event["category"])}"><div class=vla-event-head>
  <b>{esc(event["label"])}</b><span>{esc(event["kind"])}</span></div>
  <p>{esc(text)}</p></article>"""


def _seconds(value: object) -> str:
    if value is None:
        return "—"
    seconds = float(value)
    if seconds >= 60:
        return f"{int(seconds // 60)}m {seconds % 60:.1f}s"
    return f"{seconds:.1f}s"


def _vla_sync_script() -> str:
    return """<script>
document.querySelectorAll('[data-vla-run]').forEach((card) => {
  const video = card.querySelector('video');
  if (!video) return;
  const stream = card.querySelector('.vla-events');
  const events = [...card.querySelectorAll('.vla-event[data-time]')];
  const cursor = card.querySelector('.vla-cursor');
  let active = null;
  const update = () => {
    const duration = Number.isFinite(video.duration) ? video.duration : 0;
    if (duration > 0) cursor.style.left = `${Math.min(100, video.currentTime / duration * 100)}%`;
    let next = null;
    for (const event of events) {
      if (Number(event.dataset.time) <= video.currentTime) next = event; else break;
    }
    if (next === active) return;
    if (active) active.classList.remove('active');
    active = next;
    if (!active) return;
    active.classList.add('active');
    if (!video.paused) {
      stream.scrollTo({top: Math.max(0, active.offsetTop - 120), behavior: 'smooth'});
    }
  };
  video.addEventListener('timeupdate', update);
  card.querySelector('.vla-timeline').addEventListener('click', (event) => {
    if (!Number.isFinite(video.duration)) return;
    const bounds = event.currentTarget.getBoundingClientRect();
    video.currentTime = (event.clientX - bounds.left) / bounds.width * video.duration;
    update();
  });
});
</script>"""


def _math_stat(label: str, value: object, *, suffix: str = "", good: bool = False) -> str:
    if value is None:
        display = "—"
    elif isinstance(value, float):
        display = f"{value:.3f}{suffix}"
    else:
        display = f"{value}{suffix}"
    return (
        f"<div class=math-stat><span>{esc(label)}</span>"
        f'<b class="{"good" if good else ""}">{esc(display)}</b></div>'
    )


def _math_score(value: object) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "—"
    number = float(value)
    return f"{number:,.0f}" if abs(number) >= 1_000 else f"{number:.3f}"


def math_evolution(math_view: dict | None) -> str:
    """Render every Math proposal beside the score recorded for that step."""

    if math_view is None:
        return (
            "<div class=domain-heading><div><span class=index>03 · MATH</span>"
            "<h2>Proposal-by-proposal optimization</h2></div>"
            '<span class="source-chip pending">REPLAY NOT ATTACHED</span></div>'
            "<div class=math-empty>Pass <code>--math-data /path/to/run-data.js</code> "
            "to inspect the recorded AlphaApollo-Math iterations here.</div>"
        )

    return math_loop_summary(math_view) + math_replay(math_view) + math_step_details(math_view)


def math_loop_summary(math_view: dict) -> str:
    """Run identity and telemetry for the shared overview block."""

    representative = math_view["representative_case"]
    case_label = representative["label"]
    display = math_view["display"]
    identity_copy = display.get(
        "identity_copy",
        "AlphaApollo revises one general solution, then the Verifier measures every round.",
    )
    improved = sum(step["status"] == "improved" for step in math_view["steps"])
    if math_view["task_type"] == "knot":
        best = math_view["replay_cases"][-1]["benchmark"]["best_score"]
        kpis = (
            ("model rounds", math_view["agent_invocations"]),
            ("new best rounds", improved),
            ("agent tool runs", math_view.get("executed_tool_calls")),
            ("tool attempts", math_view.get("tool_call_attempts")),
            ("policy refusals", math_view.get("refused_tool_calls")),
            ("retained crossings", best),
        )
        identity = (
            "AlphaApollo explores with Regina; the trusted Verifier independently "
            "replays each submitted certificate."
        )
    else:
        kpis = (
            ("evolution rounds", math_view["agent_invocations"]),
            ("measured cases", math_view["evaluation_case_count"]),
            ("new best rounds", improved),
            ("largest problem", case_label),
            ("reference baseline", display["baseline"]["name"]),
            ("primary score", display["score_label"]),
        )
        identity = (
            "AlphaApollo revises one general solution, then the Verifier measures every round."
        )
    kpi_cards = "".join(
        f"<div><span>{esc(label)}</span><b>{esc(value if value is not None else '—')}</b></div>"
        for label, value in kpis
    )
    return f"""<div class=math-run-head>
  <article class=math-identity><span class=hero-kicker>RECORDED ALPHAAPOLLO EVOLUTION</span>
    <h3>{esc(display["title"])}</h3>
    <p>{esc(identity_copy if math_view["task_type"] != "knot" else identity)}</p></article>
  <div class=math-kpis>{kpi_cards}</div>
</div>"""


def math_replay(math_view: dict) -> str:
    """Animated geometry synchronized with the current LLM proposal."""

    return _math_replay(math_view)


def math_step_details(math_view: dict) -> str:
    """Every recorded proposal and its measured statistics."""

    last_index = len(math_view["steps"]) - 1
    steps = "".join(
        _math_step(
            step,
            expanded=index in (0, last_index),
            task_type=math_view["task_type"],
        )
        for index, step in enumerate(math_view["steps"])
    )
    return f"<div class=math-steps>{steps}</div>"


def _math_replay(math_view: dict) -> str:
    cases = math_view["replay_cases"]
    case_buttons = "".join(
        f'<button type=button class="{"active" if index == len(cases) - 1 else ""}" '
        f'data-math-case="{esc(case["id"])}">{esc(case["label"])}</button>'
        for index, case in enumerate(cases)
    )
    display = math_view["display"]
    payload = json.dumps(
        {
            "task_type": math_view["task_type"],
            "display": display,
            "cases": cases,
            "steps": math_view["steps"],
        },
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    metric_slots = "".join(
        f"<div><span data-math-field=metric{index}Label>—</span>"
        f"<b data-math-field=metric{index}>—</b></div>"
        for index in range(4)
    )
    task_type = esc(math_view["task_type"])
    visual_title = esc(display["visual_title"])
    visual_hint = esc(display["visual_hint"])
    visual_heading = esc(display["heading"])
    visual_footer = esc(display["visual_footer"])
    score_label = esc(display["score_label"])
    score_direction = esc(f"{display.get('score_direction', 'lower')} is better")
    trajectory_label = esc(display.get("trajectory_label", "LLM OUTPUT TRAJECTORY"))
    baseline = display["baseline"]
    benchmark = cases[-1]["benchmark"]
    improvement = benchmark["improvement_percent"]
    improvement_display = "—" if improvement is None else f"{improvement:.2f}%"
    return f"""<section class=math-live data-math-replay data-math-task={task_type}>
  <div class=math-live-controls><div class=math-case-switch>{case_buttons}</div>
    <div class=math-play-controls><button type=button data-math-previous
      aria-label="Previous replay round">←</button>
      <button type=button data-math-play aria-label="Play replay rounds">▶ PLAY</button>
      <button type=button data-math-next aria-label="Next replay round">→</button>
      <button type=button data-math-reset aria-label="Reset replay view">
        RESET VIEW</button></div></div>
  <section class=math-benchmark aria-label="Baseline comparison">
    <header><span>BASELINE COMPARISON ·
      <b data-math-field=benchmarkCase>{esc(cases[-1]["label"])}</b></span>
      <strong data-math-field=benchmarkStatus data-state={esc(benchmark["state"])}>
        {esc(benchmark["status"])}</strong></header>
    <div class=math-benchmark-grid>
      <article><span>REFERENCE BASELINE</span>
        <b data-math-field=baselineName>{esc(baseline["name"])}</b>
        <strong data-math-field=baselineScore>
          {esc(_math_score(benchmark["baseline_score"]))}</strong>
        <small data-math-field=baselineOrigin>{esc(benchmark["baseline_origin"])}</small></article>
      <i aria-hidden=true>→</i>
      <article><span>ALPHAAPOLLO BEST</span><b>{score_label}</b>
        <strong data-math-field=bestBenchmarkScore>
          {esc(_math_score(benchmark["best_score"]))}</strong>
        <small>best retained solution</small></article>
      <i aria-hidden=true>→</i>
      <article><span>IMPROVEMENT</span><b>versus baseline</b>
        <strong data-math-field=baselineImprovement>{esc(improvement_display)}</strong>
        <small>{score_direction}</small></article>
    </div>
    <footer><p>{esc(baseline["note"])}</p>
      <b data-math-field=benchmarkDetail>{esc(benchmark["detail"])}</b></footer>
  </section>
  <div class=math-live-grid><article class=math-canvas-panel>
    <header class=math-canvas-head><b>{visual_title}</b>
      <span data-math-field=hint>{visual_hint}</span></header>
    <div class=math-canvas-wrap>
      <canvas tabindex=0 aria-label="Animated {visual_heading} replay. Use arrow keys to pan,
        plus or minus to zoom, and zero to reset."></canvas>
      <div class=math-canvas-overlay><span data-math-field=context>—</span>
        <span data-math-field=zoom>1.0×</span></div></div>
    <footer class=math-canvas-footer><span>{visual_footer}</span>
      <span data-math-field=animation>REAL VERIFIER OUTPUT</span></footer>
  </article><aside class=math-live-stats>
    <div class=math-round-readout><div><strong data-math-field=round>START</strong>
      <span> / <b data-math-field=total>10</b> ROUNDS</span></div>
      <span class=math-live-status data-math-field=status>NO SOLUTION</span></div>
    <div class=math-primary-score><span data-math-field=scoreLabel>{score_label}</span>
      <strong data-math-field=score>—</strong>
      <b><span data-math-field=improvement>—</span> versus baseline ·
      <span data-math-field=best>—</span> best score</b></div>
    <div class=math-live-metrics>{metric_slots}</div>
    <div class=math-curve-head><span><i class=candidate></i>Candidate
      <i class=best></i>Best so far <i class=baseline></i>Baseline</span>
      <b>{score_label} · {score_direction.upper()}</b></div>
    <svg data-math-curve viewBox="0 0 420 150" role=img
      aria-label="Candidate and best score by round"></svg>
    <article class=math-llm-output><span>{trajectory_label}</span>
      <b data-math-field=algorithm>Seed baseline</b>
      <p data-math-field=proposal>No proposal recorded for the seed solution.</p></article>
  </aside></div>
  <div class=math-timeline data-math-timeline aria-label="Replay round timeline"></div>
  <input class=math-slider data-math-slider type=range min=0 value=0
    aria-label="Choose AlphaApollo Math round">
</section>
<script id=math-replay-data type=application/json>{payload}</script>
<script src="/ui-assets/math_replay.js"></script>"""


def _math_step(step: dict, *, expanded: bool, task_type: str) -> str:
    status = str(step["status"])
    valid = step["valid"] is True
    stat_items = [
        _math_stat("candidate score", step["candidate_score"]),
        _math_stat("best score", step["best_score"], good=True),
        _math_stat("round improvement", step["candidate_improvement"], suffix="%", good=True),
        _math_stat("best improvement", step["best_improvement"], suffix="%", good=True),
        _math_stat("agent time", step["agent_seconds"], suffix="s"),
        _math_stat("evaluation time", step["evaluation_seconds"], suffix="s"),
    ]
    if step.get("tool_call_attempts") is not None:
        stat_items.extend(
            (
                _math_stat("tool attempts", step["tool_call_attempts"]),
                _math_stat("tool executed", step["executed_tool_calls"], good=True),
                _math_stat("policy refusals", step["refused_tool_calls"]),
            )
        )
        if step.get("failed_tool_calls"):
            stat_items.append(_math_stat("failed executions", step["failed_tool_calls"]))
        if step.get("unmatched_tool_calls"):
            stat_items.append(_math_stat("unmatched evidence", step["unmatched_tool_calls"]))
    stats = "".join(stat_items)
    open_attribute = " open" if expanded else ""
    status_class = "improved" if status == "improved" else ("valid" if valid else "")
    detail = "valid submission" if valid else "validation failed"
    changed = step.get("candidate_changed") if task_type == "knot" else step.get("code_changed")
    if changed is False:
        detail += " · no candidate change" if task_type == "knot" else " · no code change"
    audit = _math_knot_audit(step) if task_type == "knot" else ""
    return f"""<details class=math-step id="math-step-{step["iteration"]}"{open_attribute}>
  <summary><span class=math-step-index>R{step["iteration"]:02d}</span>
    <span class=math-step-title><b>{esc(step["algorithm"])}</b><span>{esc(detail)}</span></span>
    <span class="math-step-status {status_class}">{esc(status)}</span></summary>
  <div class=math-step-body><article class=proposal-copy><h4>DETAILED PROPOSAL</h4>
    <p>{esc(step["summary"])}</p></article><div class=math-stats>{stats}</div></div>{audit}
</details>"""


def _math_knot_audit(step: dict) -> str:
    raw_moves = step.get("certificate_moves")
    moves = raw_moves if isinstance(raw_moves, list) else []
    if moves:
        move_items = "".join(_math_knot_move(move, index) for index, move in enumerate(moves, 1))
    else:
        move_items = "<li class=empty>No replayable certificate reached the Verifier.</li>"

    status = str(step.get("status", "unknown"))
    decision = {
        "improved": "VALID · RETAINED AS NEW BEST",
        "matched-best": "VALID · BEST UNCHANGED",
        "regressed": "VALID · ROLLED BACK TO PRIOR BEST",
        "invalid": "REJECTED · PRIOR BEST RETAINED",
    }.get(status, status.upper())
    decision_class = "" if step.get("valid") is True else " rejected"
    feedback = step.get("verifier_feedback") or step.get("verifier_error")
    feedback = feedback or "No Verifier feedback was recorded for this round."
    move_limit = step.get("max_certificate_length")
    peak = step.get("peak_crossing_count")
    temporary = step.get("max_temporary_crossing_increase")
    version = step.get("regina_version") or "not invoked"
    submitted = step.get("submitted_certificate_steps")
    matched = step.get("matched_certificate_steps")
    trace_matched = step.get("certificate_tool_trace_matched")
    if trace_matched is None:
        tool_trace = "not submitted"
    elif trace_matched:
        tool_trace = f"{matched} / {submitted} matched"
    else:
        tool_trace = f"{matched} / {submitted} mismatch"
    move_limit_display = move_limit if move_limit is not None else "—"
    peak_display = peak if peak is not None else "—"
    temporary_display = temporary if temporary is not None else "—"
    return f"""<section class=math-knot-audit aria-label="Trusted certificate audit">
  <div><h4>AGENT-SUBMITTED CERTIFICATE · TRUSTED REPLAY</h4>
    <ol class=math-knot-moves>{move_items}</ol></div>
  <div class=math-knot-decision><b class="{decision_class.strip()}">{esc(decision)}</b>
    <div class=math-knot-bounds>
      <span>CERTIFICATE<strong>{len(moves)} / {esc(move_limit_display)} moves</strong></span>
      <span>PEAK STATE<strong>{esc(peak_display)} crossings</strong></span>
      <span>TEMPORARY LIMIT<strong>+{esc(temporary_display)} crossings</strong></span>
      <span>TRUSTED ENGINE<strong>Regina {esc(version)}</strong></span>
      <span>AGENT TOOL TRACE<strong>{esc(tool_trace)}</strong></span>
    </div>
    <details class=math-knot-feedback><summary>EXACT VERIFIER FEEDBACK</summary>
      <p>{esc(feedback)}</p></details></div>
</section>"""


def _math_knot_move(move: object, index: int) -> str:
    if not isinstance(move, dict):
        return f"<li class=empty>{index:02d} · malformed move evidence</li>"
    operation = move.get("operation", "UNKNOWN")
    locator_order = (
        "crossing_index",
        "arc_id",
        "upper_arc_id",
        "upper_side",
        "lower_arc_id",
        "lower_side",
        "side",
        "sign",
    )
    locator = " · ".join(f"{name}={move[name]}" for name in locator_order if name in move)
    suffix = f"<span>{esc(locator)}</span>" if locator else ""
    return f"<li><span>{index:02d}</span><code>{esc(operation)}</code>{suffix}</li>"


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
    return f"""<section class=domain-section data-section=workflow>
<header class=section-head><div><span class=section-kicker>WORKFLOW</span>
  <h3>Evidence → proposal → verification</h3>
  <p>The agent calls one scientific tool, reads its result, and revises the accepted head.</p>
  </div><b>{len(evaluated) - 1}× EVOLUTION LOOP</b></header>
<div class=workflow-shell>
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
  <b class=mono>{esc(runtime["accepted_head"])}</b></div>
  <p class=foot>{esc(runtime["agent"])} · {esc(runtime["model"])} ·
    {esc(", ".join(runtime["allowed_tools"]))}</p></div>
</div></section>"""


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
    side = f'<div class="col side">{left}</div>' if left else ""
    layout = "wrap" if left else "wrap one-column"
    return f"""<!doctype html>
<html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1">
<title>{esc(title)}</title><style>{STYLE}</style>
<link rel=stylesheet href="/ui-assets/bio_evolution.css">
<link rel=stylesheet href="/ui-assets/math_replay.css"></head>
<body><div class="{layout}">
  {side}
  <div class=col>{right}</div>
</div></body></html>"""
