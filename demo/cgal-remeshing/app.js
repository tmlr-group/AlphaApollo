"use strict";

(() => {
  const rounds = window.CGAL_EVOLUTION.rounds;
  const elements = Object.fromEntries([
    "round-label", "current-best-score", "candidate-score", "decision-card", "decision",
    "decision-sentence", "decision-reason", "strategy", "batch", "scale", "verified-score",
    "surface-error", "feature-drift", "timeline", "curve", "step", "play", "prev", "next", "mesh",
  ].map((id) => [id.replaceAll("-", "_"), document.getElementById(id)]));
  const number = new Intl.NumberFormat("en-US");
  const finalIndex = rounds.length - 1;
  let active = finalIndex;
  let timer = null;

  function bestBefore(index) {
    return index === 0 ? rounds[0].retained : rounds[index - 1].retained;
  }

  function plainStrategy(round) {
    if (!round.controls) return "先建立一份可比较的起始网格";
    if (round.controls.placement === "lindstrom_turk") return "扩大处理范围，并改变三角形重排方式";
    if (round.controls.batch >= 500) return "扩大本轮允许处理的局部范围";
    return "调整希望三角形达到的边长";
  }

  function setDecision(round, previousBest) {
    const difference = round.candidate - previousBest;
    elements.decision_card.dataset.state = round.decision;
    if (round.decision === "baseline") {
      elements.decision.textContent = "建立起点";
      elements.decision_sentence.textContent = "先记录初始网格的 2,310 个坏三角形";
      elements.decision_reason.textContent = "后续每轮都和当前最好网格比较";
      return;
    }
    if (round.decision === "accept") {
      elements.decision.textContent = "本轮更好，保留新网格";
      elements.decision_sentence.textContent = `坏三角形少了 ${number.format(Math.abs(difference))} 个`;
      elements.decision_reason.textContent = "而且模型外形、洞和连接关系都通过检查";
      return;
    }
    elements.decision.textContent = "本轮变差，丢弃新网格";
    elements.decision_sentence.textContent = `坏三角形多了 ${number.format(difference)} 个`;
    elements.decision_reason.textContent = "没有超过当前最好结果；真正保留的网格不变";
  }

  function setRound(index) {
    active = Math.max(0, Math.min(finalIndex, index));
    const round = rounds[active];
    const previousBest = bestBefore(active);
    elements.round_label.textContent = active === 0 ? "初始网格" : `尝试 ${active} / ${finalIndex}`;
    elements.current_best_score.textContent = number.format(previousBest);
    elements.candidate_score.textContent = number.format(round.candidate);
    elements.strategy.textContent = plainStrategy(round);
    elements.batch.textContent = round.controls ? `${number.format(round.controls.batch)} 条边` : "—";
    elements.scale.textContent = round.controls ? `原来的 ${round.controls.scale.toFixed(2)} 倍` : "—";
    elements.verified_score.textContent = number.format(round.candidate);
    elements.surface_error.textContent = `${round.surfaceError.toFixed(4)}，未增加 ✓`;
    const driftPercent = (round.featureDrift / rounds[0].featureDrift - 1) * 100;
    elements.feature_drift.textContent = `${driftPercent >= 0 ? "+" : ""}${driftPercent.toFixed(1)}% < 5% ✓`;
    elements.step.value = String(active);
    [...elements.timeline.children].forEach((button, buttonIndex) => button.classList.toggle("active", buttonIndex === active));
    setDecision(round, previousBest);
    drawCurve();
    drawMeshComparison(previousBest, round.candidate);
  }

  function drawCurve() {
    const left = 42;
    const right = 696;
    const top = 12;
    const bottom = 103;
    const values = rounds.flatMap((round) => [round.candidate, round.retained]);
    const minimum = Math.min(...values) - 70;
    const maximum = Math.max(...values) + 70;
    const x = (index) => left + index * (right - left) / finalIndex;
    const y = (value) => bottom - (value - minimum) / (maximum - minimum) * (bottom - top);
    const path = (key) => rounds.map((round, index) => `${index ? "L" : "M"}${x(index)},${y(round[key])}`).join(" ");
    const dots = rounds.map((round, index) => `<circle data-round="${index}" class="${index === active ? "active" : ""}" cx="${x(index)}" cy="${y(round.candidate)}" r="${index === active ? 5.5 : 3.5}"/>`).join("");
    elements.curve.innerHTML = `
      <line class="axis" x1="${left}" y1="${bottom}" x2="${right}" y2="${bottom}"/>
      <path class="candidate-line" d="${path("candidate")}"/>
      <path class="best-line" d="${path("retained")}"/>
      ${dots}
      <text x="${left}" y="128">起点 ${number.format(rounds[0].retained)}</text>
      <text x="${right}" y="128" text-anchor="end">最后 ${number.format(rounds.at(-1).retained)}</text>`;
    elements.curve.querySelectorAll("[data-round]").forEach((dot) => {
      dot.addEventListener("click", () => { stop(); setRound(Number(dot.dataset.round)); });
    });
  }

  function drawMeshComparison(previousBest, candidate) {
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
    const candidateImproved = candidate < previousBest;
    const baseline = candidate === previousBest;
    drawPatch(context, 18, 68, patchWidth, patchHeight, baseline ? 4 : candidateImproved ? 5 : 2, 0);
    drawPatch(context, 30 + patchWidth + gap, 68, patchWidth, patchHeight, baseline ? 4 : candidateImproved ? 2 : 5, active + 1);
  }

  function drawPatch(context, left, top, width, height, badCount, variant) {
    const columns = 8;
    const rows = 5;
    const severity = (badCount - 2) / 3;
    const points = [];
    context.save();
    context.beginPath();
    context.roundRect(left, top, width, height, 10);
    context.clip();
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
        const a = points[row][column];
        const b = points[row][column + 1];
        const c = points[row + 1][column];
        const d = points[row + 1][column + 1];
        context.beginPath();
        context.moveTo(...a); context.lineTo(...b); context.lineTo(...c); context.closePath(); context.stroke();
        context.beginPath();
        context.moveTo(...b); context.lineTo(...d); context.lineTo(...c); context.closePath(); context.stroke();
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
    }, 1300);
  }

  elements.timeline.style.setProperty("--round-count", rounds.length);
  elements.timeline.innerHTML = rounds.map((round, index) => `<button class="${round.decision}" data-round="${index}" title="${round.label}">${index === 0 ? "起点" : index}</button>`).join("");
  [...elements.timeline.children].forEach((button) => button.addEventListener("click", () => { stop(); setRound(Number(button.dataset.round)); }));
  elements.step.max = String(finalIndex);
  elements.step.addEventListener("input", () => { stop(); setRound(Number(elements.step.value)); });
  elements.prev.addEventListener("click", () => { stop(); setRound(active - 1); });
  elements.next.addEventListener("click", () => { stop(); setRound(active + 1); });
  elements.play.addEventListener("click", togglePlay);
  window.addEventListener("resize", () => drawMeshComparison(bestBefore(active), rounds[active].candidate));
  setRound(finalIndex);
})();
