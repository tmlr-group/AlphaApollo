"use strict";

(() => {
  const data = window.CGAL_EVOLUTION;
  const rounds = data.rounds;
  const elements = Object.fromEntries([
    "round-label", "candidate-score", "decision", "strategy", "batch", "scale",
    "verified-score", "surface-error", "feature-drift", "verdict", "takeaway", "timeline", "curve", "step", "play",
    "prev", "next", "mesh",
  ].map((id) => [id.replaceAll("-", "_"), document.getElementById(id)]));
  const number = new Intl.NumberFormat("en-US");
  let active = 0;
  let timer = null;
  let yaw = -0.55;
  let drag = null;

  function decisionText(value) {
    return {baseline: "初始基线", rollback: "回滚候选", accept: "接受新解"}[value];
  }

  function setRound(index) {
    active = Math.max(0, Math.min(rounds.length - 1, index));
    const round = rounds[active];
    elements.round_label.textContent = round.label;
    elements.candidate_score.textContent = number.format(round.candidate);
    elements.decision.textContent = decisionText(round.decision);
    elements.decision.dataset.state = round.decision;
    elements.strategy.textContent = round.strategy;
    elements.batch.textContent = round.controls ? number.format(round.controls.batch) : "—";
    elements.scale.textContent = round.controls ? round.controls.scale.toFixed(2) : "—";
    elements.verified_score.textContent = number.format(round.candidate);
    elements.surface_error.textContent = `${round.surfaceError.toFixed(4)} ✓`;
    const driftPercent = (round.featureDrift / rounds[0].featureDrift - 1) * 100;
    elements.feature_drift.textContent = `${driftPercent >= 0 ? "+" : ""}${driftPercent.toFixed(1)}% ✓`;
    elements.verdict.textContent = decisionText(round.decision);
    elements.verdict.dataset.state = round.decision;
    elements.takeaway.textContent = round.takeaway;
    elements.step.value = String(active);
    [...elements.timeline.children].forEach((button, buttonIndex) => {
      button.classList.toggle("active", buttonIndex === active);
    });
    drawCurve();
    drawMesh();
  }

  function drawCurve() {
    const width = 720;
    const left = 42;
    const right = 696;
    const top = 18;
    const bottom = 138;
    const values = rounds.flatMap((round) => [round.candidate, round.retained]);
    const minimum = Math.min(...values) - 70;
    const maximum = Math.max(...values) + 70;
    const x = (index) => left + index * (right - left) / (rounds.length - 1);
    const y = (value) => bottom - (value - minimum) / (maximum - minimum) * (bottom - top);
    const path = (key) => rounds.map((round, index) => `${index ? "L" : "M"}${x(index)},${y(round[key])}`).join(" ");
    const dots = rounds.map((round, index) => `<circle data-round="${index}" class="${index === active ? "active" : ""}" cx="${x(index)}" cy="${y(round.candidate)}" r="${index === active ? 6 : 4}"/>`).join("");
    elements.curve.innerHTML = `
      <line class="axis" x1="${left}" y1="${bottom}" x2="${right}" y2="${bottom}"/>
      <path class="candidate-line" d="${path("candidate")}"/>
      <path class="best-line" d="${path("retained")}"/>
      ${dots}
      <text x="${left}" y="160">基线 ${number.format(rounds[0].retained)}</text>
      <text x="${right}" y="160" text-anchor="end">最终 ${number.format(rounds.at(-1).retained)}</text>`;
    elements.curve.querySelectorAll("[data-round]").forEach((dot) => {
      dot.addEventListener("click", () => { stop(); setRound(Number(dot.dataset.round)); });
    });
  }

  function meshGeometry() {
    const vertices = [];
    const faces = [];
    const rows = 12;
    const columns = 24;
    for (let row = 0; row <= rows; row += 1) {
      const latitude = -Math.PI / 2 + Math.PI * row / rows;
      for (let column = 0; column < columns; column += 1) {
        const longitude = Math.PI * 2 * column / columns;
        vertices.push([1.25 * Math.cos(latitude) * Math.cos(longitude), .72 * Math.sin(latitude), .62 * Math.cos(latitude) * Math.sin(longitude)]);
      }
    }
    for (let row = 0; row < rows; row += 1) for (let column = 0; column < columns; column += 1) {
      const next = (column + 1) % columns;
      const a = row * columns + column;
      const b = row * columns + next;
      const c = (row + 1) * columns + column;
      const d = (row + 1) * columns + next;
      faces.push([a,b,c],[b,d,c]);
    }
    return {vertices, faces};
  }
  const geometry = meshGeometry();

  function drawMesh() {
    const canvas = elements.mesh;
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.max(1, Math.round(rect.width * ratio));
    canvas.height = Math.max(1, Math.round(rect.height * ratio));
    const context = canvas.getContext("2d");
    context.setTransform(ratio,0,0,ratio,0,0);
    context.fillStyle = "#080d14";
    context.fillRect(0,0,rect.width,rect.height);
    const round = rounds[active];
    const issueRatio = round.candidate / 50000;
    const points = geometry.vertices.map(([x,y,z]) => {
      const rx = x * Math.cos(yaw) - z * Math.sin(yaw);
      const depth = x * Math.sin(yaw) + z * Math.cos(yaw);
      const scale = Math.min(rect.width,rect.height) * .34 / (1.35 - depth * .14);
      return [rect.width / 2 + rx * scale, rect.height / 2 - y * scale, depth];
    });
    const faces = geometry.faces.map((face,index) => ({face,index,depth:face.reduce((sum,v)=>sum+points[v][2],0)/3})).sort((a,b)=>a.depth-b.depth);
    for (const {face,index} of faces) {
      const poor = ((index * 67 + active * 29) % 1000) / 1000 < issueRatio;
      context.beginPath();
      context.moveTo(points[face[0]][0],points[face[0]][1]);
      context.lineTo(points[face[1]][0],points[face[1]][1]);
      context.lineTo(points[face[2]][0],points[face[2]][1]);
      context.closePath();
      context.fillStyle = poor ? "rgba(255,109,125,.16)" : "rgba(69,214,255,.035)";
      context.strokeStyle = poor ? "rgba(255,109,125,.92)" : "rgba(99,146,170,.28)";
      context.lineWidth = poor ? 1.15 : .55;
      context.fill(); context.stroke();
    }
  }

  function stop() {
    if (timer !== null) window.clearInterval(timer);
    timer = null;
    elements.play.textContent = "▶ 播放演进";
  }

  function togglePlay() {
    if (timer !== null) { stop(); return; }
    elements.play.textContent = "❚❚ 暂停";
    timer = window.setInterval(() => setRound(active === rounds.length - 1 ? 0 : active + 1), 1500);
  }

  elements.timeline.style.setProperty("--round-count", rounds.length);
  elements.timeline.innerHTML = rounds.map((round) => `<button class="${round.decision}" data-round="${round.round}">${round.label}</button>`).join("");
  [...elements.timeline.children].forEach((button) => button.addEventListener("click", () => { stop(); setRound(Number(button.dataset.round)); }));
  elements.step.max = String(rounds.length - 1);
  elements.step.addEventListener("input", () => { stop(); setRound(Number(elements.step.value)); });
  elements.prev.addEventListener("click", () => { stop(); setRound(active - 1); });
  elements.next.addEventListener("click", () => { stop(); setRound(active + 1); });
  elements.play.addEventListener("click", togglePlay);
  elements.mesh.addEventListener("pointerdown", (event) => { drag = {x:event.clientX,yaw}; elements.mesh.setPointerCapture(event.pointerId); });
  elements.mesh.addEventListener("pointermove", (event) => { if (!drag) return; yaw = drag.yaw + (event.clientX - drag.x) * .01; drawMesh(); });
  elements.mesh.addEventListener("pointerup", () => { drag = null; });
  window.addEventListener("resize", drawMesh);
  setRound(0);
})();
