"use strict";

(() => {
  const root = document.querySelector("[data-math-replay]");
  const payload = document.querySelector("#math-replay-data");
  if (!root || !payload) return;

  const replay = JSON.parse(payload.textContent);
  const cases = replay.cases;
  const steps = replay.steps || [];
  if (!Array.isArray(cases) || cases.length === 0) return;

  const canvas = root.querySelector("canvas");
  const context = canvas.getContext("2d", {alpha: false});
  const curve = root.querySelector("[data-math-curve]");
  const timeline = root.querySelector("[data-math-timeline]");
  const slider = root.querySelector("[data-math-slider]");
  const playButton = root.querySelector("[data-math-play]");
  const caseButtons = [...root.querySelectorAll("[data-math-case]")];
  const fields = Object.fromEntries(
    [...root.querySelectorAll("[data-math-field]")].map((node) => [node.dataset.mathField, node]),
  );

  let currentCase = cases.at(-1);
  let frameIndex = 0;
  let playTimer = null;
  let width = 1;
  let height = 1;
  let pixelRatio = 1;
  let drag = null;
  const view = {zoom: 1, panX: 0, panY: 0, yaw: -0.62, pitch: 0.42};
  const formatInteger = new Intl.NumberFormat("en-US").format;

  function frame() {
    return currentCase.solutions[frameIndex];
  }

  function visibleSolution(item = frame()) {
    return item.candidate || item.best;
  }

  function statusLabel(item) {
    const labels = {
      unanswered: "NO SOLUTION",
      improved: "NEW BEST",
      regressed: "REGRESSION",
      "matched-best": "PLATEAU",
      invalid: "INVALID",
    };
    return labels[item.status] || String(item.status || "UNKNOWN").toUpperCase();
  }

  function profile() {
    if (currentCase.terminal_count >= 1000) {
      return {terminalRadius: 1.05, junctionRadius: 1.45, edgeAlpha: 0.25, lineWidth: 0.58};
    }
    if (currentCase.terminal_count >= 300) {
      return {terminalRadius: 1.5, junctionRadius: 1.9, edgeAlpha: 0.34, lineWidth: 0.72};
    }
    return {terminalRadius: 2.2, junctionRadius: 2.75, edgeAlpha: 0.48, lineWidth: 0.92};
  }

  function project(point) {
    const span = Math.max(1, Math.min(width, height) - 44) * view.zoom;
    if (currentCase.dimension === 3) {
      const sourceX = point[0] - 0.5;
      const sourceY = point[1] - 0.5;
      const sourceZ = point[2] - 0.5;
      const rotatedX = sourceX * Math.cos(view.yaw) - sourceZ * Math.sin(view.yaw);
      const yawDepth = sourceX * Math.sin(view.yaw) + sourceZ * Math.cos(view.yaw);
      const rotatedY = sourceY * Math.cos(view.pitch) - yawDepth * Math.sin(view.pitch);
      const depth = sourceY * Math.sin(view.pitch) + yawDepth * Math.cos(view.pitch);
      const perspective = 1 / (1.18 - depth * 0.3);
      return [
        width / 2 + view.panX + rotatedX * span * perspective,
        height / 2 + view.panY - rotatedY * span * perspective,
        depth,
      ];
    }
    return [
      width / 2 + view.panX + (point[0] - 0.5) * span,
      height / 2 + view.panY + (0.5 - point[1]) * span,
      0,
    ];
  }

  function drawCube() {
    if (currentCase.dimension !== 3) return;
    const corners = [
      [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
      [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ];
    const edges = [
      [0, 1], [0, 2], [1, 3], [2, 3], [4, 5], [4, 6],
      [5, 7], [6, 7], [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    context.strokeStyle = "rgba(141,157,173,.17)";
    context.lineWidth = 0.8;
    context.beginPath();
    for (const [from, to] of edges) {
      const a = project(corners[from]);
      const b = project(corners[to]);
      context.moveTo(a[0], a[1]);
      context.lineTo(b[0], b[1]);
    }
    context.stroke();
  }

  function drawNetwork() {
    const item = frame();
    const displayed = item.iteration === 0 ? null : visibleSolution(item);
    const junctions = displayed?.steiner_points || [];
    const points = [...currentCase.terminals, ...junctions];
    const style = profile();
    const radiusScale = Math.max(0.72, Math.min(2.2, Math.sqrt(view.zoom)));

    context.fillStyle = "#050a12";
    context.fillRect(0, 0, width, height);
    drawCube();

    const projectedEdges = (displayed?.edges || []).map(([from, to]) => {
      const a = project(points[from]);
      const b = project(points[to]);
      return {a, b, depth: (a[2] + b[2]) / 2};
    }).sort((left, right) => left.depth - right.depth);
    context.strokeStyle = `rgba(66,216,255,${style.edgeAlpha})`;
    context.lineWidth = style.lineWidth * Math.max(0.72, Math.sqrt(view.zoom));
    context.beginPath();
    for (const {a, b} of projectedEdges) {
      context.moveTo(a[0], a[1]);
      context.lineTo(b[0], b[1]);
    }
    context.stroke();

    context.fillStyle = "rgba(225,239,249,.9)";
    context.beginPath();
    for (const point of currentCase.terminals) {
      const [x, y] = project(point);
      const radius = style.terminalRadius * radiusScale;
      context.moveTo(x + radius, y);
      context.arc(x, y, radius, 0, Math.PI * 2);
    }
    context.fill();

    context.fillStyle = item.status === "regressed" ? "#ff6f78" : "#ff9d52";
    context.beginPath();
    for (const point of junctions) {
      const [x, y] = project(point);
      const radius = style.junctionRadius * radiusScale;
      context.moveTo(x + radius, y);
      context.arc(x, y, radius, 0, Math.PI * 2);
    }
    context.fill();
  }

  function requestDraw() {
    window.requestAnimationFrame(() => {
      context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
      drawNetwork();
    });
  }

  function resizeCanvas() {
    const rect = canvas.getBoundingClientRect();
    width = Math.max(1, rect.width);
    height = Math.max(1, rect.height);
    pixelRatio = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(width * pixelRatio);
    canvas.height = Math.round(height * pixelRatio);
    requestDraw();
  }

  function curvePath(values, xFor, yFor) {
    return values.map((value, index) => {
      if (!Number.isFinite(value)) return "";
      return `${index === 0 ? "M" : "L"}${xFor(index).toFixed(2)},${yFor(value).toFixed(2)}`;
    }).filter(Boolean).join(" ");
  }

  function drawCurve() {
    const solutions = currentCase.solutions.slice(1);
    const candidate = solutions.map((item) => item.aggregate.candidate_normalized_length);
    const best = solutions.map((item) => item.aggregate.best_normalized_length);
    const numeric = [...candidate, ...best].filter(Number.isFinite);
    if (numeric.length === 0) {
      curve.innerHTML = "";
      return;
    }
    const low = Math.min(...numeric);
    const high = Math.max(...numeric);
    const padding = Math.max(0.001, (high - low) * 0.16);
    const minimum = low - padding;
    const maximum = high + padding;
    const xFor = (index) => 28 + index * (364 / Math.max(1, solutions.length - 1));
    const yFor = (value) => 126 - (value - minimum) / (maximum - minimum) * 96;
    const candidatePath = curvePath(candidate, xFor, yFor);
    const bestPath = curvePath(best, xFor, yFor);
    const dots = candidate.map((value, index) => {
      if (!Number.isFinite(value)) return "";
      const active = index + 1 === frameIndex;
      return `<circle data-math-curve-frame="${index + 1}" cx="${xFor(index)}" cy="${yFor(value)}" r="${active ? 5.5 : 3}" class="${active ? "active" : ""}"/>`;
    }).join("");
    curve.innerHTML = `
      <line x1="28" y1="126" x2="392" y2="126" class="axis"/>
      <path d="${candidatePath}" class="candidate-line"/>
      <path d="${bestPath}" class="best-line"/>${dots}
      <text x="28" y="15">${maximum.toFixed(4)}</text>
      <text x="28" y="144">${minimum.toFixed(4)}</text>`;
    curve.querySelectorAll("[data-math-curve-frame]").forEach((node) => {
      node.addEventListener("click", () => showFrame(Number(node.dataset.mathCurveFrame)));
    });
  }

  function buildTimeline() {
    timeline.innerHTML = currentCase.solutions.map((item, index) => `
      <button type="button" class="${item.status}" data-math-frame="${index}"
        title="${item.iteration === 0 ? "Seed" : `Round ${item.iteration}`} · ${statusLabel(item)}">
        ${item.iteration === 0 ? "S" : item.iteration}
      </button>`).join("");
    timeline.querySelectorAll("[data-math-frame]").forEach((button) => {
      button.addEventListener("click", () => showFrame(Number(button.dataset.mathFrame)));
    });
  }

  function updateTimeline() {
    timeline.querySelectorAll("[data-math-frame]").forEach((button, index) => {
      button.classList.toggle("active", index === frameIndex);
      button.classList.toggle("visited", index <= frameIndex);
    });
  }

  function showFrame(nextIndex) {
    frameIndex = Math.max(0, Math.min(currentCase.solutions.length - 1, nextIndex));
    const item = frame();
    const displayed = item.iteration === 0 ? null : visibleSolution(item);
    const aggregate = item.aggregate || {};
    const improvement = aggregate.candidate_improvement_percent;
    const bestImprovement = aggregate.best_improvement_percent;
    const junctions = displayed?.steiner_points?.length || 0;

    fields.round.textContent = item.iteration === 0 ? "SEED" : String(item.iteration).padStart(2, "0");
    fields.total.textContent = String(currentCase.solutions.length - 1).padStart(2, "0");
    fields.status.textContent = statusLabel(item);
    fields.status.dataset.status = item.status;
    fields.length.textContent = displayed?.length?.toFixed(5) || "—";
    fields.improvement.textContent = Number.isFinite(improvement) ? `${improvement.toFixed(3)}%` : "—";
    fields.best.textContent = Number.isFinite(bestImprovement) ? `${bestImprovement.toFixed(3)}%` : "0.000%";
    fields.terminals.textContent = formatInteger(currentCase.terminal_count);
    fields.junctions.textContent = formatInteger(junctions);
    fields.edges.textContent = formatInteger(displayed?.edges?.length || 0);
    fields.dimension.textContent = `${currentCase.dimension}D`;
    fields.scale.textContent = `${currentCase.dimension}D · ${formatInteger(currentCase.terminal_count)}`;
    fields.hint.textContent = currentCase.dimension === 3
      ? "Drag to rotate · Scroll to zoom"
      : "Drag to pan · Scroll to zoom";
    const proposal = steps.find((step) => step.iteration === item.iteration);
    fields.algorithm.textContent = proposal?.algorithm || "Seed baseline";
    fields.proposal.textContent = proposal?.summary || "No proposal recorded for the seed solution.";
    slider.value = String(frameIndex);
    slider.max = String(currentCase.solutions.length - 1);
    updateTimeline();
    drawCurve();
    requestDraw();

    document.querySelectorAll(".math-step").forEach((step) => step.classList.remove("synced"));
    if (item.iteration > 0) {
      document.querySelector(`#math-step-${item.iteration}`)?.classList.add("synced");
    }
  }

  function resetView() {
    Object.assign(view, {zoom: 1, panX: 0, panY: 0, yaw: -0.62, pitch: 0.42});
    fields.zoom.textContent = "1.0×";
    requestDraw();
  }

  function selectCase(caseId) {
    currentCase = cases.find((item) => item.id === caseId) || cases.at(-1);
    caseButtons.forEach((button) => button.classList.toggle(
      "active", button.dataset.mathCase === currentCase.id,
    ));
    frameIndex = 0;
    buildTimeline();
    resetView();
    showFrame(0);
  }

  function setPlaying(playing) {
    if (playTimer !== null) {
      window.clearInterval(playTimer);
      playTimer = null;
    }
    playButton.textContent = playing ? "❚❚ PAUSE" : "▶ PLAY";
    playButton.classList.toggle("active", playing);
    if (!playing) return;
    playTimer = window.setInterval(() => {
      const next = frameIndex >= currentCase.solutions.length - 1 ? 0 : frameIndex + 1;
      if (currentCase.dimension === 3) view.yaw += 0.055;
      showFrame(next);
    }, 1400);
  }

  caseButtons.forEach((button) => {
    button.addEventListener("click", () => selectCase(button.dataset.mathCase));
  });
  playButton.addEventListener("click", () => setPlaying(playTimer === null));
  root.querySelector("[data-math-previous]").addEventListener("click", () => showFrame(frameIndex - 1));
  root.querySelector("[data-math-next]").addEventListener("click", () => showFrame(frameIndex + 1));
  root.querySelector("[data-math-reset]").addEventListener("click", resetView);
  slider.addEventListener("input", () => showFrame(Number(slider.value)));

  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    view.zoom = Math.max(0.55, Math.min(6, view.zoom * Math.exp(-event.deltaY * 0.0012)));
    fields.zoom.textContent = `${view.zoom.toFixed(1)}×`;
    requestDraw();
  }, {passive: false});
  canvas.addEventListener("pointerdown", (event) => {
    drag = {x: event.clientX, y: event.clientY, panX: view.panX, panY: view.panY,
      yaw: view.yaw, pitch: view.pitch};
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!drag) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (currentCase.dimension === 3) {
      view.yaw = drag.yaw + dx * 0.009;
      view.pitch = Math.max(-1.2, Math.min(1.2, drag.pitch + dy * 0.009));
    } else {
      view.panX = drag.panX + dx;
      view.panY = drag.panY + dy;
    }
    requestDraw();
  });
  const releasePointer = (event) => {
    drag = null;
    if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
  };
  canvas.addEventListener("pointerup", releasePointer);
  canvas.addEventListener("pointercancel", releasePointer);

  new ResizeObserver(resizeCanvas).observe(canvas);
  selectCase(currentCase.id);
  if (!window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    window.setTimeout(() => setPlaying(true), 700);
  }
})();
