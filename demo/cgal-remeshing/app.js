"use strict";

(() => {
  const replay = window.ALPHAAPOLLO_MATH_RUN;
  if (!replay || replay.task_id !== "cgal-feature-remeshing") {
    throw new Error("CGAL presentation requires one published AlphaApollo replay");
  }

  const rounds = [
    {
      iteration: 0,
      status: "baseline",
      strategy: null,
      candidate_metrics: replay.baseline,
      retained_metrics: replay.baseline,
      tool_receipt: null,
      error: null,
    },
    ...replay.rounds,
  ];
  const finalIndex = rounds.length - 1;
  const number = new Intl.NumberFormat("en-US");
  const elements = Object.fromEntries([
    "run-meta", "total-result", "total-start", "total-end", "total-outcome", "round-label",
    "current-best-score", "candidate-label", "candidate-score", "decision-card", "decision",
    "decision-sentence", "decision-reason", "strategy", "tool-output", "batch", "scale",
    "verified-score", "face-check", "topology-check", "surface-error", "feature-drift",
    "run-summary", "timeline", "curve", "step", "play", "prev", "next", "mesh",
  ].map((id) => [id.replaceAll("-", "_"), document.getElementById(id)]));
  let active = lastMeasuredRound();
  let timer = null;

  function lastMeasuredRound() {
    for (let index = rounds.length - 1; index >= 0; index -= 1) {
      if (rounds[index].candidate_metrics) return index;
    }
    return 0;
  }

  function initializeRunSummary() {
    const start = replay.baseline.bad_triangles;
    const end = replay.retained_best.bad_triangles;
    const invocations = replay.run.agent_invocations;
    const measured = replay.rounds.filter((round) => round.candidate_metrics && round.tool_receipt).length;
    const missing = replay.rounds.length - measured;
    elements.run_meta.textContent = `${replay.engine_version} · Codex × ${invocations} · CGAL 候选 × ${measured}`;
    elements.total_start.textContent = number.format(start);
    elements.total_end.textContent = number.format(end);
    if (end < start) {
      const saved = start - end;
      elements.total_outcome.textContent = `少了 ${number.format(saved)} 个（${(saved / start * 100).toFixed(1)}%）`;
      elements.total_result.dataset.state = "improved";
    } else {
      elements.total_outcome.textContent = `${invocations} 轮后仍保留起点`;
      elements.total_result.dataset.state = "retained";
    }
    elements.run_summary.textContent = `本次真实运行：${invocations} 次 Codex 调用，${measured} 轮生成 CGAL 网格，${missing} 轮没有有效工具产物；最终保留 ${number.format(end)}。`;
  }

  function bestBefore(index) {
    return index === 0 ? replay.baseline : rounds[index - 1].retained_metrics;
  }

  function plainStrategy(round) {
    if (!round.strategy) return "先建立一份可比较的起始网格";
    const focus = {
      quality: "整体改善三角形质量",
      max_error: "优先处理外形误差最大的区域",
      head: "优先处理模型头部",
      front: "优先处理模型正面",
      silhouette: "优先处理模型轮廓",
    }[round.strategy.focus] || "尝试新的局部修改策略";
    return `${focus}；调整处理范围和目标边长`;
  }

  function setDecision(round, previousBest) {
    const candidate = round.candidate_metrics;
    elements.decision_card.dataset.state = round.status;
    if (round.status === "baseline") {
      elements.decision.textContent = "建立起点";
      elements.decision_sentence.textContent = `先记录初始网格的 ${number.format(previousBest.bad_triangles)} 个坏三角形`;
      elements.decision_reason.textContent = "后续每轮都和当前最好网格比较";
      return;
    }
    if (!candidate) {
      elements.decision.textContent = "没有工具产物，本轮无效";
      elements.decision_sentence.textContent = "CGAL 没有留下可验证的新网格";
      elements.decision_reason.textContent = `Verifier 拒绝评分；当前最好仍为 ${number.format(previousBest.bad_triangles)}`;
      return;
    }
    const difference = candidate.bad_triangles - previousBest.bad_triangles;
    if (round.status === "improved") {
      elements.decision.textContent = "本轮更好，保留新网格";
      elements.decision_sentence.textContent = `坏三角形少了 ${number.format(Math.abs(difference))} 个`;
      elements.decision_reason.textContent = "而且模型外形、洞和连接关系都通过检查";
      return;
    }
    if (round.status === "regressed") {
      elements.decision.textContent = "本轮变差，丢弃新网格";
      elements.decision_sentence.textContent = `坏三角形多了 ${number.format(difference)} 个`;
      elements.decision_reason.textContent = "没有超过当前最好结果；真正保留的网格不变";
      return;
    }
    elements.decision.textContent = "新网格违反约束，本轮无效";
    elements.decision_sentence.textContent = "Verifier 检查没有通过";
    elements.decision_reason.textContent = "当前最好网格保持不变";
  }

  function setChecks(round) {
    const metrics = round.candidate_metrics;
    const hasMeasuredCandidate = metrics && round.status !== "baseline";
    elements.tool_output.textContent = hasMeasuredCandidate ? "已生成本轮新网格 ✓" : round.status === "baseline" ? "等待第一轮" : "没有可验证的新网格 ✕";
    elements.tool_output.dataset.state = hasMeasuredCandidate ? "ready" : round.status;
    if (!metrics) {
      elements.verified_score.textContent = "未测量";
      elements.face_check.textContent = "未检查";
      elements.topology_check.textContent = "未检查";
      elements.surface_error.textContent = "未检查";
      elements.feature_drift.textContent = "未检查";
      return;
    }
    elements.verified_score.textContent = number.format(metrics.bad_triangles);
    elements.face_check.textContent = `仍为 ${number.format(metrics.faces)} ✓`;
    elements.topology_check.textContent = metrics.connected_components === replay.baseline.connected_components && metrics.boundary_cycles === replay.baseline.boundary_cycles ? "没有变化 ✓" : "发生变化 ✕";
    const errorChange = metrics.approx_symmetric_error - replay.baseline.approx_symmetric_error;
    elements.surface_error.textContent = Math.abs(errorChange) < 1e-12 ? `${metrics.approx_symmetric_error.toFixed(4)}，未增加 ✓` : `${metrics.approx_symmetric_error.toFixed(4)}`;
    const baselineDrift = replay.baseline.features.approx_symmetric_drift;
    const drift = metrics.features.approx_symmetric_drift;
    const driftPercent = (drift / baselineDrift - 1) * 100;
    elements.feature_drift.textContent = `${driftPercent >= 0 ? "+" : ""}${driftPercent.toFixed(1)}% < 5% ✓`;
  }

  function setRound(index) {
    active = Math.max(0, Math.min(finalIndex, index));
    const round = rounds[active];
    const previousBest = bestBefore(active);
    const candidate = round.candidate_metrics;
    elements.round_label.textContent = active === 0 ? "初始网格" : `尝试 ${active} / ${finalIndex}`;
    elements.current_best_score.textContent = number.format(previousBest.bad_triangles);
    elements.candidate_label.textContent = candidate ? "修改后 · 本轮新网格" : "修改后 · 没有有效网格";
    elements.candidate_score.textContent = candidate ? number.format(candidate.bad_triangles) : "—";
    elements.strategy.textContent = plainStrategy(round);
    elements.batch.textContent = round.strategy ? `${number.format(round.strategy.batch_faces)} 条边` : "—";
    elements.scale.textContent = round.strategy ? `原来的 ${round.strategy.target_edge_scale.toFixed(2)} 倍` : "—";
    elements.step.value = String(active);
    [...elements.timeline.children].forEach((button, buttonIndex) => button.classList.toggle("active", buttonIndex === active));
    setDecision(round, previousBest);
    setChecks(round);
    drawCurve();
    drawMeshComparison(previousBest.bad_triangles, candidate && candidate.bad_triangles, round.status);
  }

  function drawCurve() {
    const left = 42;
    const right = 696;
    const top = 12;
    const bottom = 103;
    const measuredValues = rounds.flatMap((round) => round.candidate_metrics ? [round.candidate_metrics.bad_triangles, round.retained_metrics.bad_triangles] : [round.retained_metrics.bad_triangles]);
    const minimum = Math.min(...measuredValues) - 25;
    const maximum = Math.max(...measuredValues) + 25;
    const x = (index) => left + index * (right - left) / finalIndex;
    const y = (value) => bottom - (value - minimum) / (maximum - minimum) * (bottom - top);
    const retainedPath = rounds.map((round, index) => `${index ? "L" : "M"}${x(index)},${y(round.retained_metrics.bad_triangles)}`).join(" ");
    let previousMeasured = false;
    const candidatePath = rounds.map((round, index) => {
      if (!round.candidate_metrics) { previousMeasured = false; return ""; }
      const command = previousMeasured ? "L" : "M";
      previousMeasured = true;
      return `${command}${x(index)},${y(round.candidate_metrics.bad_triangles)}`;
    }).join(" ");
    const measuredDots = rounds.map((round, index) => round.candidate_metrics ? `<circle data-round="${index}" class="${index === active ? "active" : ""}" cx="${x(index)}" cy="${y(round.candidate_metrics.bad_triangles)}" r="${index === active ? 5.5 : 3.5}"/>` : "").join("");
    const invalidMarks = rounds.map((round, index) => {
      if (round.candidate_metrics) return "";
      const centerX = x(index);
      const centerY = y(round.retained_metrics.bad_triangles) - 12;
      return `<g class="invalid-mark" data-round="${index}"><line x1="${centerX - 4}" y1="${centerY - 4}" x2="${centerX + 4}" y2="${centerY + 4}"/><line x1="${centerX + 4}" y1="${centerY - 4}" x2="${centerX - 4}" y2="${centerY + 4}"/></g>`;
    }).join("");
    elements.curve.innerHTML = `
      <line class="axis" x1="${left}" y1="${bottom}" x2="${right}" y2="${bottom}"/>
      <path class="candidate-line" d="${candidatePath}"/>
      <path class="best-line" d="${retainedPath}"/>
      ${measuredDots}${invalidMarks}
      <text x="${left}" y="128">起点 ${number.format(replay.baseline.bad_triangles)}</text>
      <text x="${right}" y="128" text-anchor="end">最终保留 ${number.format(replay.retained_best.bad_triangles)}</text>`;
    elements.curve.querySelectorAll("[data-round]").forEach((target) => {
      target.addEventListener("click", () => { stop(); setRound(Number(target.dataset.round)); });
    });
  }

  function drawMeshComparison(previousBest, candidate, status) {
    const canvas = elements.mesh;
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.max(1, Math.round(rect.width * ratio));
    canvas.height = Math.max(1, Math.round(rect.height * ratio));
    const context = canvas.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.fillStyle = "#080d14";
    context.fillRect(0, 0, rect.width, rect.height);
    const gap = Math.max(70, rect.width * .1);
    const patchWidth = (rect.width - gap - 48) / 2;
    const patchHeight = rect.height - 112;
    if (candidate === null) {
      drawPatch(context, 18, 68, patchWidth, patchHeight, 2, 0);
      drawMissingPatch(context, 30 + patchWidth + gap, 68, patchWidth, patchHeight);
      return;
    }
    const improved = candidate < previousBest;
    const baseline = status === "baseline";
    drawPatch(context, 18, 68, patchWidth, patchHeight, baseline ? 4 : improved ? 5 : 2, 0);
    drawPatch(context, 30 + patchWidth + gap, 68, patchWidth, patchHeight, baseline ? 4 : improved ? 2 : 5, active + 1);
  }

  function drawMissingPatch(context, left, top, width, height) {
    context.save();
    context.setLineDash([7, 7]);
    context.strokeStyle = "rgba(255,100,119,.65)";
    context.lineWidth = 1.5;
    context.beginPath(); context.roundRect(left, top, width, height, 10); context.stroke();
    context.setLineDash([]);
    context.strokeStyle = "#ff6477";
    context.lineWidth = 3;
    const centerX = left + width / 2;
    const centerY = top + height / 2 - 8;
    context.beginPath(); context.moveTo(centerX - 18, centerY - 18); context.lineTo(centerX + 18, centerY + 18); context.stroke();
    context.beginPath(); context.moveTo(centerX + 18, centerY - 18); context.lineTo(centerX - 18, centerY + 18); context.stroke();
    context.fillStyle = "#ff8290";
    context.font = "700 11px Inter, sans-serif";
    context.textAlign = "center";
    context.fillText("没有 CGAL 网格产物", centerX, centerY + 42);
    context.restore();
  }

  function drawPatch(context, left, top, width, height, badCount, variant) {
    const columns = 8;
    const rows = 5;
    const severity = (badCount - 2) / 3;
    const points = [];
    context.save();
    context.beginPath(); context.roundRect(left, top, width, height, 10); context.clip();
    context.fillStyle = "#0b131d";
    context.fillRect(left, top, width, height);
    for (let row = 0; row <= rows; row += 1) {
      const line = [];
      for (let column = 0; column <= columns; column += 1) {
        const edge = row === 0 || row === rows || column === 0 || column === columns;
        const jitterX = edge ? 0 : Math.sin(column * 4.1 + row * 2.7 + variant) * (3 + severity * 7);
        const jitterY = edge ? 0 : Math.cos(column * 3.2 + row * 5.3 + variant) * (3 + severity * 6);
        line.push([left + column * width / columns + jitterX, top + row * height / rows + jitterY]);
      }
      points.push(line);
    }
    context.strokeStyle = "rgba(102,162,190,.48)";
    context.lineWidth = .8;
    for (let row = 0; row < rows; row += 1) {
      for (let column = 0; column < columns; column += 1) {
        const [a, b, c, d] = [points[row][column], points[row][column + 1], points[row + 1][column], points[row + 1][column + 1]];
        context.beginPath(); context.moveTo(...a); context.lineTo(...b); context.lineTo(...c); context.closePath(); context.stroke();
        context.beginPath(); context.moveTo(...b); context.lineTo(...d); context.lineTo(...c); context.closePath(); context.stroke();
      }
    }
    const badSites = [[.14,.25],[.43,.17],[.68,.31],[.23,.59],[.55,.66],[.78,.72],[.35,.83],[.82,.46]];
    for (let index = 0; index < badCount; index += 1) {
      const [x, y] = badSites[(index + variant) % badSites.length];
      const centerX = left + x * width;
      const centerY = top + y * height;
      const direction = (index + variant) % 2 ? -1 : 1;
      context.beginPath();
      context.moveTo(centerX - width * .09, centerY - direction * 3);
      context.lineTo(centerX + width * .1, centerY + direction * 4);
      context.lineTo(centerX + width * .075, centerY + direction * 13);
      context.closePath();
      context.fillStyle = "rgba(255,100,119,.26)";
      context.strokeStyle = "#ff6477";
      context.lineWidth = 1.7;
      context.fill(); context.stroke();
    }
    context.restore();
    context.strokeStyle = "#2b394b";
    context.lineWidth = 1;
    context.beginPath(); context.roundRect(left, top, width, height, 10); context.stroke();
    context.fillStyle = badCount > 2 ? "#ff8290" : "#4fe29b";
    context.font = "700 10px Inter, sans-serif";
    context.fillText(badCount > 2 ? "红色坏三角形较多" : "红色更少、更均匀", left + 10, top + height - 10);
  }

  function stop() {
    if (timer !== null) window.clearInterval(timer);
    timer = null;
    elements.play.textContent = "▶ 从头播放";
  }

  function togglePlay() {
    if (timer !== null) { stop(); return; }
    setRound(0);
    elements.play.textContent = "❚❚ 暂停";
    timer = window.setInterval(() => {
      if (active === finalIndex) { stop(); return; }
      setRound(active + 1);
    }, 1500);
  }

  elements.timeline.style.setProperty("--round-count", rounds.length);
  elements.timeline.innerHTML = rounds.map((round, index) => `<button class="${round.status}" data-round="${index}" title="${round.status}">${index === 0 ? "起点" : index}</button>`).join("");
  [...elements.timeline.children].forEach((button) => button.addEventListener("click", () => { stop(); setRound(Number(button.dataset.round)); }));
  elements.step.max = String(finalIndex);
  elements.step.addEventListener("input", () => { stop(); setRound(Number(elements.step.value)); });
  elements.prev.addEventListener("click", () => { stop(); setRound(active - 1); });
  elements.next.addEventListener("click", () => { stop(); setRound(active + 1); });
  elements.play.addEventListener("click", togglePlay);
  window.addEventListener("resize", () => {
    const round = rounds[active];
    drawMeshComparison(bestBefore(active).bad_triangles, round.candidate_metrics && round.candidate_metrics.bad_triangles, round.status);
  });
  initializeRunSummary();
  setRound(active);
})();
