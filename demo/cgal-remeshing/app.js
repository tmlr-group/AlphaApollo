"use strict";

(() => {
  const replay = window.ALPHAAPOLLO_MATH_RUN;
  if (!replay || replay.task_id !== "cgal-feature-remeshing") {
    throw new Error("CGAL presentation requires one published AlphaApollo replay");
  }

  const baseline = replay.baseline;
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
    "topology-check", "face-check", "intersection-check", "run-summary",
  ];
  const el = Object.fromEntries(ids.map((id) => [id, document.getElementById(id)]));
  let active = finalIndex;
  let timer = null;

  const focusNames = {
    quality: "全局质量",
    head: "头部区域",
    front: "正面区域",
    silhouette: "轮廓区域",
    max_error: "最大误差区",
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
      : "未超过基线";
    el["total-result"].dataset.state = delta > 0 ? "improved" : "retained";
    el["run-summary"].textContent = `${replay.run.agent_invocations} 轮 · ${measured} 个真实候选 · ${accepted} 次被接受`;
  }

  function setDecision(round, previous) {
    const candidate = round.candidate_metrics;
    el["decision-card"].dataset.state = round.status;
    if (round.status === "baseline") {
      el.decision.textContent = "建立可信基线";
      el["decision-reason"].textContent = "后续候选均与当前保留结果比较";
      return;
    }
    if (!candidate) {
      el.decision.textContent = "未产生候选";
      el["decision-reason"].textContent = "缺少工具产物，Verifier 不评分";
      return;
    }
    const delta = previous.bad_triangles - candidate.bad_triangles;
    if (round.status === "improved") {
      el.decision.textContent = `接受候选 · 改善 ${format.format(delta)}`;
      el["decision-reason"].textContent = "质量更优，且所有硬约束通过";
      return;
    }
    if (round.status === "regressed") {
      el.decision.textContent = "拒绝候选 · 保留上一版";
      el["decision-reason"].textContent = delta === 0 ? "主指标没有改善" : `劣质三角形增加 ${format.format(Math.abs(delta))}`;
      return;
    }
    el.decision.textContent = "拒绝候选 · 约束失败";
    el["decision-reason"].textContent = "Verifier 检测到非法几何变化";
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
    const left = 62;
    const right = 866;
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
    const retainedPath = rounds.map((round, index) =>
      `${index ? "L" : "M"}${x(index).toFixed(1)},${y(round.retained_metrics.bad_triangles).toFixed(1)}`
    ).join(" ");
    const grid = [0, .5, 1].map((ratio) => {
      const value = Math.round(maximum - ratio * (maximum - minimum));
      const lineY = top + ratio * (bottom - top);
      return `<g class="grid"><line x1="${left}" y1="${lineY}" x2="${right}" y2="${lineY}"/><text x="${left - 12}" y="${lineY + 4}" text-anchor="end">${format.format(value)}</text></g>`;
    }).join("");
    const candidates = rounds.map((round, index) => {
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
    [...el.timeline.children].forEach((button, buttonIndex) => button.classList.toggle("active", buttonIndex === active));
    setDecision(round, previous);
    setStrategy(round);
    setChecks(round, previous);
    drawChart();
  }

  function stop() {
    if (timer !== null) window.clearInterval(timer);
    timer = null;
    el.play.textContent = "▶ 播放迭代";
  }

  function togglePlay() {
    if (timer !== null) { stop(); return; }
    setRound(0);
    el.play.textContent = "❚❚ 暂停";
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
})();
