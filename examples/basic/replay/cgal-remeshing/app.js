"use strict";

(() => {
  const replay = window.ALPHAAPOLLO_MATH_RUN;
  if (!replay || replay.task_id !== "cgal-feature-remeshing") {
    throw new Error("CGAL presentation requires one published AlphaApollo replay");
  }

  const baseline = replay.baseline;
  const previews = replay.mesh_previews;
  if (!previews || !Array.isArray(previews.rounds) || previews.rounds.length !== replay.rounds.length + 1) {
    throw new Error("CGAL presentation requires real baseline-to-round mesh previews");
  }
  const rounds = [{
    iteration: 0,
    status: "baseline",
    candidate_metrics: baseline,
    retained_metrics: baseline,
    strategy: null,
    tool_receipt: null,
  }, ...replay.rounds];
  const finalIndex = rounds.length - 1;
  const format = new Intl.NumberFormat("en-US");
  const ids = [
    "run-meta", "total-result", "total-start", "total-end", "total-outcome", "curve",
    "timeline", "prev", "play", "next", "step", "round-label", "round-status",
    "score-before", "score-candidate", "score-retained", "decision-card", "decision",
    "decision-reason", "focus", "batch", "scale", "policy", "surface-check",
    "topology-check", "face-check", "intersection-check", "run-summary", "mesh-preview",
    "mesh-source", "mesh-baseline-score", "mesh-round-label", "mesh-current-score",
    "mesh-resolved", "mesh-changed",
  ];
  const el = Object.fromEntries(ids.map((id) => [id, document.getElementById(id)]));
  let active = finalIndex;
  let timer = null;

  const focusNames = {
    quality: "Global quality",
    head: "Head region",
    front: "Front region",
    silhouette: "Silhouette region",
    max_error: "Max-error region",
  };
  const statusNames = {
    baseline: "BASELINE",
    improved: "ACCEPTED",
    regressed: "REJECTED",
    invalid: "INVALID",
    "rejected-invalid-mesh": "INVALID",
  };

  function beforeRound(index) {
    return index === 0 ? baseline : rounds[index - 1].retained_metrics;
  }

  function candidateValue(round) {
    return round.candidate_metrics?.bad_triangles ?? null;
  }

  function initializeSummary() {
    const start = baseline.bad_triangles;
    const end = replay.retained_best.bad_triangles;
    const delta = start - end;
    const accepted = replay.rounds.filter((round) => round.status === "improved").length;
    const measured = replay.rounds.filter((round) => round.candidate_metrics).length;
    const effort = replay.run.reasoning_effort ? ` · ${replay.run.reasoning_effort}` : "";
    el["run-meta"].textContent = `${replay.run.model}${effort} · ${replay.engine_version}`;
    el["total-start"].textContent = format.format(start);
    el["total-end"].textContent = format.format(end);
    el["total-outcome"].textContent = delta > 0
      ? `−${format.format(delta)}  /  −${(delta / start * 100).toFixed(1)}%`
      : "Did not beat the baseline";
    el["total-result"].dataset.state = delta > 0 ? "improved" : "retained";
    el["run-summary"].textContent = `${replay.run.agent_invocations} rounds · ${measured} real candidates · ${accepted} accepted`;
  }

  function setDecision(round, previous) {
    const candidate = round.candidate_metrics;
    el["decision-card"].dataset.state = round.status;
    if (round.status === "baseline") {
      el.decision.textContent = "Trusted baseline established";
      el["decision-reason"].textContent = "Later candidates are compared with the current retained result";
      return;
    }
    if (!candidate) {
      el.decision.textContent = "No candidate produced";
      el["decision-reason"].textContent = "No tool output, so the Verifier does not score it";
      return;
    }
    const delta = previous.bad_triangles - candidate.bad_triangles;
    if (round.status === "improved") {
      el.decision.textContent = `Candidate accepted · improved by ${format.format(delta)}`;
      el["decision-reason"].textContent = "Better quality, and all hard constraints pass";
      return;
    }
    if (round.status === "regressed") {
      el.decision.textContent = "Candidate rejected · previous solution kept";
      el["decision-reason"].textContent = delta === 0 ? "The primary metric did not improve" : `Poor triangles increased by ${format.format(Math.abs(delta))}`;
      return;
    }
    el.decision.textContent = "Candidate rejected · constraint failed";
    el["decision-reason"].textContent = "Verifier detected an invalid geometry change";
  }

  function setChecks(round, previous) {
    const metrics = round.candidate_metrics;
    if (!metrics) {
      for (const id of ["surface-check", "topology-check", "face-check", "intersection-check"]) {
        el[id].textContent = "NOT MEASURED";
        el[id].dataset.pass = "false";
      }
      return;
    }
    const topologyPass = metrics.connected_components === baseline.connected_components
      && metrics.boundary_cycles === baseline.boundary_cycles
      && metrics.euler_characteristic === baseline.euler_characteristic;
    const checks = {
      "surface-check": [metrics.approx_symmetric_error <= previous.approx_symmetric_error + 1e-12, metrics.approx_symmetric_error.toFixed(4)],
      "topology-check": [topologyPass, topologyPass ? "UNCHANGED" : "CHANGED"],
      "face-check": [metrics.faces === replay.face_budget, format.format(metrics.faces)],
      "intersection-check": [metrics.self_intersects === false, metrics.self_intersects ? "DETECTED" : "NONE"],
    };
    for (const [id, [passed, text]] of Object.entries(checks)) {
      el[id].textContent = `${text}  ${passed ? "✓" : "×"}`;
      el[id].dataset.pass = String(passed);
    }
  }

  function setStrategy(round) {
    const strategy = round.strategy;
    el.focus.textContent = strategy ? focusNames[strategy.focus] || strategy.focus : "—";
    el.batch.textContent = strategy ? `${format.format(strategy.batch_faces)} edges` : "—";
    el.scale.textContent = strategy ? `${strategy.target_edge_scale.toFixed(2)} ×` : "—";
    el.policy.textContent = strategy ? strategy.placement_policy.replaceAll("_", " ") : "—";
  }

  function drawChart() {
    const left = 48;
    const right = 358;
    const top = 28;
    const bottom = 225;
    const values = rounds.flatMap((round) => [
      round.retained_metrics.bad_triangles,
      ...(round.candidate_metrics ? [round.candidate_metrics.bad_triangles] : []),
    ]);
    const rawMin = Math.min(...values);
    const rawMax = Math.max(...values);
    const padding = Math.max(12, (rawMax - rawMin) * 0.14);
    const minimum = rawMin - padding;
    const maximum = rawMax + padding;
    const x = (index) => left + index * (right - left) / finalIndex;
    const y = (value) => bottom - (value - minimum) / (maximum - minimum) * (bottom - top);
    const retainedPath = rounds.slice(0, active + 1).map((round, index) =>
      `${index ? "L" : "M"}${x(index).toFixed(1)},${y(round.retained_metrics.bad_triangles).toFixed(1)}`
    ).join(" ");
    const grid = [0, .5, 1].map((ratio) => {
      const value = Math.round(maximum - ratio * (maximum - minimum));
      const lineY = top + ratio * (bottom - top);
      return `<g class="grid"><line x1="${left}" y1="${lineY}" x2="${right}" y2="${lineY}"/><text x="${left - 12}" y="${lineY + 4}" text-anchor="end">${format.format(value)}</text></g>`;
    }).join("");
    const candidates = rounds.map((round, index) => {
      if (index > active) return "";
      const value = candidateValue(round);
      if (value === null) {
        return `<g class="missing" data-round="${index}"><path d="M${x(index)-4},${bottom-4}l8,8m0,-8l-8,8"/></g>`;
      }
      const accepted = round.status === "improved" || round.status === "baseline";
      return `<g class="point ${accepted ? "accepted" : "rejected"} ${index === active ? "active" : ""}" data-round="${index}"><circle cx="${x(index)}" cy="${y(value)}" r="${index === active ? 7 : 5}"/><text x="${x(index)}" y="${y(value)-13}" text-anchor="middle">${format.format(value)}</text></g>`;
    }).join("");
    const xLabels = rounds.map((round, index) => `<text class="x-label" x="${x(index)}" y="255" text-anchor="middle">${index === 0 ? "BASE" : `R${index}`}</text>`).join("");
    el.curve.innerHTML = `${grid}<path class="retained-line" d="${retainedPath}"/>${candidates}${xLabels}`;
    el.curve.querySelectorAll("[data-round]").forEach((node) => {
      node.addEventListener("click", () => { stop(); setRound(Number(node.dataset.round)); });
    });
  }

  function canvasPoint(preview, offset, pane) {
    const paddingX = pane.width * .08;
    const paddingY = pane.height * .08;
    return [
      pane.x + paddingX + preview[offset] / 1000 * (pane.width - paddingX * 2),
      pane.y + paddingY + (1 - preview[offset + 1] / 1000) * (pane.height - paddingY * 2),
    ];
  }

  function drawMeshPane(context, preview, pane, showChanges) {
    context.save();
    context.beginPath();
    context.rect(pane.x, pane.y, pane.width, pane.height);
    context.clip();

    for (let index = 0; index < preview.surface.length; index += 3) {
      const [x, y] = canvasPoint(preview.surface, index, pane);
      const depth = preview.surface[index + 2] / 1000;
      context.fillStyle = `rgba(135, 157, 181, ${(.18 + depth * .32).toFixed(2)})`;
      context.fillRect(x, y, 1.15, 1.15);
    }
    for (let index = 0; index < preview.defects.length; index += 3) {
      const [x, y] = canvasPoint(preview.defects, index, pane);
      const severity = preview.defects[index + 2] / 255;
      context.fillStyle = severity > .55 ? "rgba(237,113,128,.72)" : "rgba(233,184,107,.58)";
      const size = 1.2 + severity * 1.25;
      context.fillRect(x - size / 2, y - size / 2, size, size);
    }
    if (showChanges) {
      context.fillStyle = "rgba(111,168,255,.82)";
      context.shadowColor = "rgba(111,168,255,.75)";
      context.shadowBlur = 7;
      for (let index = 0; index < preview.changed.length; index += 3) {
        const [x, y] = canvasPoint(preview.changed, index, pane);
        context.beginPath();
        context.arc(x, y, 2.1, 0, Math.PI * 2);
        context.fill();
      }
    }
    context.restore();
  }

  function drawMesh() {
    const canvas = el["mesh-preview"];
    const bounds = canvas.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(bounds.width * pixelRatio);
    canvas.height = Math.round(bounds.height * pixelRatio);
    const context = canvas.getContext("2d");
    context.scale(pixelRatio, pixelRatio);
    context.clearRect(0, 0, bounds.width, bounds.height);

    const gutter = 24;
    const top = 59;
    const bottom = 45;
    const paneWidth = (bounds.width - gutter) / 2;
    const paneHeight = Math.max(40, bounds.height - top - bottom);
    const baselinePane = {x: 0, y: top, width: paneWidth, height: paneHeight};
    const currentPane = {x: paneWidth + gutter, y: top, width: paneWidth, height: paneHeight};
    context.fillStyle = "rgba(255,255,255,.025)";
    context.fillRect(currentPane.x, 0, currentPane.width, bounds.height);
    context.strokeStyle = "rgba(70,87,108,.45)";
    context.setLineDash([3, 5]);
    context.beginPath();
    context.moveTo(paneWidth + gutter / 2, 47);
    context.lineTo(paneWidth + gutter / 2, bounds.height - 38);
    context.stroke();
    context.setLineDash([]);

    drawMeshPane(context, previews.rounds[0], baselinePane, false);
    drawMeshPane(context, previews.rounds[active], currentPane, active > 0);
  }

  function setMeshDetails(index) {
    const preview = previews.rounds[index];
    const resolved = previews.rounds[0].bad_triangles - preview.bad_triangles;
    el["mesh-source"].textContent = `${format.format(preview.vertices)} vertices · ${format.format(preview.faces)} faces`;
    el["mesh-baseline-score"].textContent = format.format(previews.rounds[0].bad_triangles);
    el["mesh-round-label"].textContent = index === 0 ? "Start · BASELINE" : `Retained solution · ROUND ${String(index).padStart(2, "0")}`;
    el["mesh-current-score"].textContent = format.format(preview.bad_triangles);
    el["mesh-resolved"].textContent = format.format(resolved);
    el["mesh-changed"].textContent = index === 0 ? "Waiting for the first CGAL round" : `${format.format(preview.changed.length / 3)} vertices changed this round`;
    drawMesh();
  }

  function setRound(index) {
    active = Math.max(0, Math.min(finalIndex, index));
    const round = rounds[active];
    const previous = beforeRound(active);
    const candidate = candidateValue(round);
    el["round-label"].textContent = active === 0 ? "Baseline" : `Round ${String(active).padStart(2, "0")}`;
    el["round-status"].textContent = statusNames[round.status] || round.status.toUpperCase();
    el["round-status"].dataset.state = round.status;
    el["score-before"].textContent = format.format(previous.bad_triangles);
    el["score-candidate"].textContent = candidate === null ? "—" : format.format(candidate);
    el["score-retained"].textContent = format.format(round.retained_metrics.bad_triangles);
    el.step.value = String(active);
    [...el.timeline.children].forEach((button, buttonIndex) => {
      button.classList.toggle("active", buttonIndex === active);
      button.classList.toggle("future", buttonIndex > active);
    });
    setDecision(round, previous);
    setStrategy(round);
    setChecks(round, previous);
    setMeshDetails(active);
    drawChart();
  }

  function stop() {
    if (timer !== null) window.clearInterval(timer);
    timer = null;
    el.play.textContent = "▶ Play";
  }

  function togglePlay() {
    if (timer !== null) { stop(); return; }
    setRound(0);
    el.play.textContent = "❚❚ Pause";
    timer = window.setInterval(() => {
      if (active === finalIndex) { stop(); return; }
      setRound(active + 1);
    }, 1200);
  }

  el.timeline.style.setProperty("--round-count", rounds.length);
  el.timeline.innerHTML = rounds.map((round, index) => `<button class="${round.status}" data-round="${index}"><span>${index === 0 ? "BASE" : `R${index}`}</span><b>${statusNames[round.status] || round.status}</b></button>`).join("");
  [...el.timeline.children].forEach((button) => button.addEventListener("click", () => { stop(); setRound(Number(button.dataset.round)); }));
  el.step.max = String(finalIndex);
  el.step.addEventListener("input", () => { stop(); setRound(Number(el.step.value)); });
  el.prev.addEventListener("click", () => { stop(); setRound(active - 1); });
  el.next.addEventListener("click", () => { stop(); setRound(active + 1); });
  el.play.addEventListener("click", togglePlay);

  initializeSummary();
  setRound(active);
  new ResizeObserver(drawMesh).observe(el["mesh-preview"]);
})();
