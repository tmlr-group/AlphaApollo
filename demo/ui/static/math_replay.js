"use strict";

(() => {
  const root = document.querySelector("[data-math-replay]");
  const payload = document.querySelector("#math-replay-data");
  if (!root || !payload) return;

  const replay = JSON.parse(payload.textContent);
  const {task_type: taskType, display, cases, steps = []} = replay;
  if (!Array.isArray(cases) || cases.length === 0) return;
  const exportMode = new URLSearchParams(window.location.search).get("export") === "1";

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
  const formatInteger = new Intl.NumberFormat("en-US").format;
  const formatScore = (value) => Number.isFinite(value)
    ? Math.abs(value) >= 1000 ? formatInteger(Math.round(value)) : value.toFixed(3)
    : "—";

  let currentCase = cases.at(-1);
  let frameIndex = 0;
  let roundTimer = null;
  let motionTimer = null;
  let width = 1;
  let height = 1;
  let pixelRatio = 1;
  let drag = null;
  let motionTick = 0;
  let mapfCache = null;
  let steinerCache = null;
  let topologyCache = null;
  let treeReveal = 1;
  let preferRetainedBest = false;
  const view = {zoom: 1, panX: 0, panY: 0, yaw: -0.62, pitch: 0.42};
  const exportSteinerStartYaw = view.yaw;

  const statusLabels = {
    unanswered: "START",
    improved: "NEW BEST",
    regressed: "REGRESSION",
    "matched-best": "PLATEAU",
    invalid: "INVALID",
  };

  function frame() {
    return currentCase.solutions[frameIndex];
  }

  function visibleEntry(item = frame()) {
    if (preferRetainedBest && item.best) return {solution: item.best, source: "best"};
    if (item.candidate) return {solution: item.candidate, source: "candidate"};
    if (item.best) return {solution: item.best, source: "best"};
    return {solution: null, source: null};
  }

  function visibleSolution(item = frame()) {
    return visibleEntry(item).solution;
  }

  function statusLabel(item) {
    return statusLabels[item.status] || String(item.status || "UNKNOWN").toUpperCase();
  }

  function clearCanvas() {
    context.fillStyle = "#050a12";
    context.fillRect(0, 0, width, height);
  }

  function normalizedPoint(point) {
    const span = Math.max(1, Math.min(width, height) - 44) * view.zoom;
    return [
      width / 2 + view.panX + (point[0] - 0.5) * span,
      height / 2 + view.panY + (0.5 - point[1]) * span,
      0,
    ];
  }

  function steinerPoint(point) {
    if (currentCase.dimension !== 3) return normalizedPoint(point);
    const exportScale = exportMode ? 0.74 : 1;
    const exportOffsetY = exportMode ? -height * 0.049 : 0;
    const span = Math.max(1, Math.min(width, height) - 44) * view.zoom * exportScale;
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
      height / 2 + view.panY + exportOffsetY - rotatedY * span * perspective,
      depth,
    ];
  }

  function resetSteinerCache(solution) {
    if (!solution) {
      steinerCache = {solution: null, edges: []};
      return;
    }
    const nodeCount = currentCase.terminals.length + (solution.steiner_points?.length || 0);
    const adjacency = Array.from({length: nodeCount}, () => []);
    (solution.edges || []).forEach(([from, to]) => {
      adjacency[from].push(to);
      adjacency[to].push(from);
    });
    adjacency.forEach((neighbors) => neighbors.sort((left, right) => left - right));
    const queue = [0];
    const seen = new Uint8Array(nodeCount);
    const edges = [];
    seen[0] = 1;
    for (let index = 0; index < queue.length; index += 1) {
      const from = queue[index];
      for (const to of adjacency[from]) {
        if (seen[to]) continue;
        seen[to] = 1;
        queue.push(to);
        edges.push([from, to]);
      }
    }
    steinerCache = {solution, edges};
  }

  function drawSteiner() {
    clearCanvas();
    const item = frame();
    const displayed = exportMode || item.iteration !== 0 ? visibleSolution(item) : null;
    if (steinerCache?.solution !== displayed) resetSteinerCache(displayed);
    const junctions = displayed?.steiner_points || [];
    const points = [...currentCase.terminals, ...junctions];
    const dense = currentCase.terminal_count >= 1000;
    const terminalRadius = dense ? 1.05 : currentCase.terminal_count >= 300 ? 1.5 : 2.2;
    const junctionRadius = dense ? 1.45 : currentCase.terminal_count >= 300 ? 1.9 : 2.75;
    const radiusScale = Math.max(0.72, Math.min(2.2, Math.sqrt(view.zoom)));

    if (currentCase.dimension === 3) {
      const corners = [
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
      ];
      const cubeEdges = [
        [0, 1], [0, 2], [1, 3], [2, 3], [4, 5], [4, 6],
        [5, 7], [6, 7], [0, 4], [1, 5], [2, 6], [3, 7],
      ];
      context.strokeStyle = exportMode
        ? "rgba(125,177,211,.62)" : "rgba(141,157,173,.17)";
      context.lineWidth = exportMode ? 1.7 : 0.8;
      context.beginPath();
      for (const [from, to] of cubeEdges) {
        const a = steinerPoint(corners[from]);
        const b = steinerPoint(corners[to]);
        context.moveTo(a[0], a[1]);
        context.lineTo(b[0], b[1]);
      }
      context.stroke();
    }

    const revealPosition = Math.max(0, Math.min(1, treeReveal)) * steinerCache.edges.length;
    const completeEdges = Math.floor(revealPosition);
    const partialEdge = revealPosition - completeEdges;
    const revealedNodes = new Set([0]);
    const projectedEdges = steinerCache.edges.slice(0, Math.ceil(revealPosition))
      .map(([from, to], index) => {
        const edgeProgress = index < completeEdges ? 1 : partialEdge;
        revealedNodes.add(from);
        if (edgeProgress > 0.9) revealedNodes.add(to);
        const a = steinerPoint(points[from]);
        const target = steinerPoint(points[to]);
        const b = target.map((value, axis) => a[axis] + (value - a[axis]) * edgeProgress);
        return {a, b, depth: (a[2] + b[2]) / 2};
      }).sort((left, right) => left.depth - right.depth);
    const edgeOpacity = exportMode ? 0.82 : dense ? 0.25 : 0.44;
    const edgeWidth = exportMode ? 1.45 : dense ? 0.58 : 0.86;
    context.strokeStyle = `rgba(66,216,255,${edgeOpacity})`;
    context.lineWidth = edgeWidth * Math.max(0.72, Math.sqrt(view.zoom));
    context.beginPath();
    for (const {a, b} of projectedEdges) {
      context.moveTo(a[0], a[1]);
      context.lineTo(b[0], b[1]);
    }
    context.stroke();

    context.fillStyle = "rgba(225,239,249,.9)";
    context.beginPath();
    for (const point of currentCase.terminals) {
      const [x, y] = steinerPoint(point);
      const radius = terminalRadius * radiusScale;
      context.moveTo(x + radius, y);
      context.arc(x, y, radius, 0, Math.PI * 2);
    }
    context.fill();

    context.fillStyle = item.status === "regressed" ? "#ff6f78" : "#ff9d52";
    context.beginPath();
    junctions.forEach((point, index) => {
      if (!revealedNodes.has(currentCase.terminals.length + index)) return;
      const [x, y] = steinerPoint(point);
      const radius = junctionRadius * radiusScale;
      context.moveTo(x + radius, y);
      context.arc(x, y, radius, 0, Math.PI * 2);
    });
    context.fill();

    const [rootX, rootY] = steinerPoint(currentCase.terminals[0]);
    context.fillStyle = "#43f5a6";
    context.beginPath();
    context.arc(rootX, rootY, terminalRadius * radiusScale * 2.2, 0, Math.PI * 2);
    context.fill();
  }

  function mapfKey(x, y) {
    return `${x},${y}`;
  }

  function resetMapfCache() {
    const plan = visibleSolution();
    const starts = new Int16Array(currentCase.agents.length * 2);
    currentCase.agents.forEach((agent, index) => {
      starts[index * 2] = agent.start[0];
      starts[index * 2 + 1] = agent.start[1];
    });
    mapfCache = {
      plan,
      positions: [starts],
      obstacles: new Set(currentCase.obstacles.map(([x, y]) => mapfKey(x, y))),
      horizon: plan ? plan.paths.reduce((maximum, path) => Math.max(maximum, path.length), 0) : 0,
    };
    motionTick = 0;
  }

  function mapfPositions(requestedTick) {
    if (!mapfCache) resetMapfCache();
    const target = Math.max(0, Math.min(mapfCache.horizon, requestedTick));
    while (mapfCache.positions.length <= target) {
      const step = mapfCache.positions.length;
      const previous = mapfCache.positions.at(-1);
      const current = new Int16Array(previous);
      mapfCache.plan.paths.forEach((path, index) => {
        const move = path[step - 1] || "W";
        let x = previous[index * 2];
        let y = previous[index * 2 + 1];
        if (move === "U") y -= 1;
        if (move === "D") y += 1;
        if (move === "L") x -= 1;
        if (move === "R") x += 1;
        if (
          x < 0 || x >= currentCase.width || y < 0 || y >= currentCase.height ||
          mapfCache.obstacles.has(mapfKey(x, y))
        ) {
          x = previous[index * 2];
          y = previous[index * 2 + 1];
        }
        current[index * 2] = x;
        current[index * 2 + 1] = y;
      });
      mapfCache.positions.push(current);
    }
    return mapfCache.positions[target];
  }

  function mapfConflicts(tick) {
    if (!mapfCache?.plan || tick === 0) return new Set();
    const positions = mapfPositions(tick);
    const occupants = new Map();
    currentCase.agents.forEach((_, index) => {
      const key = mapfKey(positions[index * 2], positions[index * 2 + 1]);
      if (!occupants.has(key)) occupants.set(key, []);
      occupants.get(key).push(index);
    });
    const conflicts = new Set();
    occupants.forEach((indices) => {
      if (indices.length > 1) indices.forEach((index) => conflicts.add(index));
    });
    return conflicts;
  }

  function mapfLayout() {
    const padding = 24;
    const base = Math.min(
      (width - padding * 2) / currentCase.width,
      (height - padding * 2) / currentCase.height,
    );
    const cellSize = base * view.zoom;
    return {
      cellSize,
      left: (width - currentCase.width * cellSize) / 2 + view.panX,
      top: (height - currentCase.height * cellSize) / 2 + view.panY,
    };
  }

  function drawMapf() {
    clearCanvas();
    if (!mapfCache) resetMapfCache();
    const {cellSize, left, top} = mapfLayout();
    const positions = mapfPositions(motionTick);
    const conflicts = mapfConflicts(motionTick);
    context.fillStyle = "#20313e";
    for (const [x, y] of currentCase.obstacles) {
      context.fillRect(left + x * cellSize, top + y * cellSize, cellSize + 0.3, cellSize + 0.3);
    }
    const goalRadius = Math.max(0.7, Math.min(2.8, cellSize * 0.25));
    context.strokeStyle = "rgba(85,216,255,.42)";
    context.lineWidth = Math.max(0.5, cellSize * 0.08);
    context.beginPath();
    for (const agent of currentCase.agents) {
      const x = left + (agent.goal[0] + 0.5) * cellSize;
      const y = top + (agent.goal[1] + 0.5) * cellSize;
      context.moveTo(x + goalRadius, y);
      context.arc(x, y, goalRadius, 0, Math.PI * 2);
    }
    context.stroke();
    const robotRadius = Math.max(0.8, Math.min(3.4, cellSize * 0.32));
    context.fillStyle = "rgba(84,227,164,.88)";
    context.beginPath();
    currentCase.agents.forEach((_, index) => {
      if (conflicts.has(index)) return;
      const x = left + (positions[index * 2] + 0.5) * cellSize;
      const y = top + (positions[index * 2 + 1] + 0.5) * cellSize;
      context.moveTo(x + robotRadius, y);
      context.arc(x, y, robotRadius, 0, Math.PI * 2);
    });
    context.fill();
    context.fillStyle = "#ff6877";
    context.beginPath();
    conflicts.forEach((index) => {
      const x = left + (positions[index * 2] + 0.5) * cellSize;
      const y = top + (positions[index * 2 + 1] + 0.5) * cellSize;
      context.moveTo(x + robotRadius * 1.45, y);
      context.arc(x, y, robotRadius * 1.45, 0, Math.PI * 2);
    });
    context.fill();
    fields.animation.textContent = mapfCache.plan
      ? `ROBOT TICK ${motionTick} / ${mapfCache.horizon} · ${conflicts.size} IN CONFLICT`
      : "NO PATHS TO REPLAY THIS ROUND";
  }

  function drawMesh() {
    clearCanvas();
    const solution = visibleSolution();
    if (!solution) return;
    const points = [...currentCase.fixed_points, ...(solution.added_points || [])];
    context.lineWidth = Math.max(0.35, Math.min(1.2, Math.sqrt(view.zoom) * 0.6));
    context.fillStyle = "rgba(255,104,119,.22)";
    (solution.triangles || []).forEach((triangle, index) => {
      if (!solution.obtuse?.[index]) return;
      const projected = triangle.map((pointIndex) => normalizedPoint(points[pointIndex]));
      context.beginPath();
      context.moveTo(projected[0][0], projected[0][1]);
      context.lineTo(projected[1][0], projected[1][1]);
      context.lineTo(projected[2][0], projected[2][1]);
      context.closePath();
      context.fill();
    });
    context.strokeStyle = "rgba(117,151,169,.34)";
    context.beginPath();
    (solution.triangles || []).forEach((triangle) => {
      const projected = triangle.map((pointIndex) => normalizedPoint(points[pointIndex]));
      context.moveTo(projected[0][0], projected[0][1]);
      context.lineTo(projected[1][0], projected[1][1]);
      context.lineTo(projected[2][0], projected[2][1]);
      context.closePath();
    });
    context.stroke();
    const pointRadius = Math.max(0.8, Math.min(3, 1.2 * Math.sqrt(view.zoom)));
    context.fillStyle = "rgba(225,239,249,.82)";
    context.beginPath();
    for (const point of currentCase.fixed_points) {
      const [x, y] = normalizedPoint(point);
      context.moveTo(x + pointRadius, y);
      context.arc(x, y, pointRadius, 0, Math.PI * 2);
    }
    context.fill();
    context.fillStyle = "#63d9ff";
    context.beginPath();
    for (const point of solution.added_points || []) {
      const [x, y] = normalizedPoint(point);
      context.moveTo(x + pointRadius * 1.3, y);
      context.arc(x, y, pointRadius * 1.3, 0, Math.PI * 2);
    }
    context.fill();
    fields.animation.textContent = `${formatInteger(solution.obtuse_count)} WIDE TRIANGLES · `
      + `${formatInteger(solution.added_points?.length || 0)} REPAIR POINTS`;
  }

  function parseGaussToken(token) {
    const match = /^([+-])([<>])(\d+)$/.exec(token);
    return match ? {
      pass: match[1] === "+" ? "over" : "under",
      otherDirection: match[2] === ">" ? "left-to-right" : "right-to-left",
      crossing: Number(match[3]),
    } : null;
  }

  function completeGaussTokens(rawGauss, crossingCount) {
    if (
      !Array.isArray(rawGauss)
      || !Number.isInteger(crossingCount)
      || crossingCount < 0
      || rawGauss.length !== 2 * crossingCount
    ) return [];
    const parsed = rawGauss.map(parseGaussToken);
    if (!parsed.every(Boolean)) return [];
    const passesByCrossing = new Map();
    for (const token of parsed) {
      if (token.crossing < 1 || token.crossing > crossingCount) return [];
      const passes = passesByCrossing.get(token.crossing) || [];
      passes.push(token.pass);
      passesByCrossing.set(token.crossing, passes);
    }
    const complete = passesByCrossing.size === crossingCount
      && [...passesByCrossing.values()].every(
        (passes) => passes.length === 2 && new Set(passes).size === 2,
      );
    if (!complete) return [];
    return parsed;
  }

  function drawKnot() {
    clearCanvas();
    const item = frame();
    const {solution, source} = visibleEntry();
    if (!solution) return;
    const tokens = completeGaussTokens(solution.oriented_gauss, solution.crossing_count);
    const centerX = width / 2 + view.panX;
    const centerY = height / 2 + view.panY;
    const radius = Math.max(28, Math.min(width, height) * 0.37 * view.zoom);
    context.strokeStyle = "rgba(116,157,181,.46)";
    context.lineWidth = 1.5;
    context.beginPath();
    context.arc(centerX, centerY, radius, 0, Math.PI * 2);
    context.stroke();

    const endpoints = tokens.map((token, index) => {
      const angle = -Math.PI / 2 + (index / Math.max(1, tokens.length)) * Math.PI * 2;
      return {...token, x: centerX + Math.cos(angle) * radius, y: centerY + Math.sin(angle) * radius};
    });
    const crossings = new Map();
    endpoints.forEach((endpoint) => {
      if (!crossings.has(endpoint.crossing)) crossings.set(endpoint.crossing, []);
      crossings.get(endpoint.crossing).push(endpoint);
    });
    crossings.forEach((pair) => {
      if (pair.length !== 2) return;
      context.strokeStyle = "rgba(116,157,181,.58)";
      context.lineWidth = 1.25;
      context.beginPath();
      context.moveTo(pair[0].x, pair[0].y);
      context.lineTo(pair[1].x, pair[1].y);
      context.stroke();
    });
    endpoints.forEach((endpoint) => {
      context.fillStyle = endpoint.pass === "over" ? "#43f5a6" : "#ff9d52";
      context.beginPath();
      context.arc(endpoint.x, endpoint.y, endpoint.pass === "over" ? 3.2 : 2.2, 0, Math.PI * 2);
      context.fill();
      context.fillStyle = "rgba(225,239,249,.76)";
      context.font = "8px ui-monospace, monospace";
      context.textAlign = "center";
      context.textBaseline = "middle";
      context.fillText(
        endpoint.otherDirection === "left-to-right" ? "›" : "‹",
        endpoint.x,
        endpoint.y - 7,
      );
    });
    if (tokens.length === 0) {
      const zeroCrossing = solution.crossing_count === 0;
      context.fillStyle = zeroCrossing ? "rgba(67,245,166,.9)" : "rgba(255,157,82,.92)";
      context.font = "11px ui-monospace, monospace";
      context.textAlign = "center";
      context.fillText(
        zeroCrossing ? "ZERO-CROSSING RETAINED STATE" : "GAUSS DATA UNAVAILABLE",
        centerX,
        centerY + 4,
      );
    }
    fields.animation.textContent = source === "candidate"
      ? `${formatInteger(solution.crossing_count)} CROSSINGS · `
        + `${formatInteger(solution.moves?.length || 0)} REPLAYED MOVES`
      : `${formatInteger(solution.crossing_count)} RETAINED CROSSINGS · NO CANDIDATE CERTIFICATE`;
  }


  function drawJobshop() {
    clearCanvas();
    const solution = visibleSolution();
    if (!solution) return;
    const padding = {left: 52, right: 20, top: 18, bottom: 22};
    const plotWidth = Math.max(1, width - padding.left - padding.right);
    const plotHeight = Math.max(1, height - padding.top - padding.bottom);
    const rowHeight = plotHeight / currentCase.machine_count;
    const xFor = (time) => padding.left + view.panX
      + (time / Math.max(1, solution.makespan)) * plotWidth * view.zoom;
    context.font = "8px ui-monospace, monospace";
    context.textAlign = "right";
    context.fillStyle = "rgba(190,204,218,.64)";
    for (let machine = 0; machine < currentCase.machine_count; machine += 1) {
      const y = padding.top + machine * rowHeight;
      context.fillText(`M${machine}`, padding.left - 7, y + rowHeight * 0.68);
      context.strokeStyle = "rgba(141,157,173,.10)";
      context.beginPath();
      context.moveTo(padding.left, y + rowHeight);
      context.lineTo(width - padding.right, y + rowHeight);
      context.stroke();
    }
    for (const assignment of solution.assignments || []) {
      const x = xFor(assignment.start);
      const end = xFor(assignment.start + assignment.duration);
      const y = padding.top + assignment.machine * rowHeight + 1;
      const hue = (assignment.job * 47) % 360;
      context.fillStyle = assignment.critical ? "#ff6877" : `hsla(${hue},70%,60%,.78)`;
      context.fillRect(x, y, Math.max(0.7, end - x), Math.max(1, rowHeight - 2));
    }
    context.fillStyle = "rgba(190,204,218,.7)";
    context.textAlign = "left";
    context.fillText("0", padding.left, height - 5);
    context.textAlign = "right";
    context.fillText(`FINISH ${Math.round(solution.makespan)}`, width - padding.right, height - 5);
    fields.animation.textContent = `${currentCase.machine_count} MACHINE ROWS · `
      + `${formatInteger(solution.assignments?.length || 0)} OPERATIONS`;
  }

  function cgalPoint([sourceX, sourceY, sourceZ]) {
    const yawX = sourceX * Math.cos(view.yaw) - sourceZ * Math.sin(view.yaw);
    const yawDepth = sourceX * Math.sin(view.yaw) + sourceZ * Math.cos(view.yaw);
    const pitchY = sourceY * Math.cos(view.pitch) - yawDepth * Math.sin(view.pitch);
    const depth = sourceY * Math.sin(view.pitch) + yawDepth * Math.cos(view.pitch);
    const span = Math.max(1, Math.min(width, height) - 64) * 0.42 * view.zoom;
    const perspective = 1 / (1.35 - depth * 0.16);
    return [
      width / 2 + view.panX + yawX * span * perspective,
      height / 2 + view.panY - pitchY * span * perspective,
      depth,
    ];
  }

  function cgalSurface() {
    const vertices = [];
    const triangles = [];
    const rings = 12;
    const segments = 24;
    for (let ring = 0; ring <= rings; ring += 1) {
      const latitude = -Math.PI / 2 + Math.PI * ring / rings;
      for (let segment = 0; segment < segments; segment += 1) {
        const longitude = Math.PI * 2 * segment / segments;
        const radius = Math.cos(latitude);
        vertices.push([
          -0.18 + 1.18 * radius * Math.cos(longitude),
          0.74 * Math.sin(latitude),
          0.62 * radius * Math.sin(longitude),
        ]);
      }
    }
    for (let ring = 0; ring < rings; ring += 1) {
      for (let segment = 0; segment < segments; segment += 1) {
        const next = (segment + 1) % segments;
        const a = ring * segments + segment;
        const b = ring * segments + next;
        const c = (ring + 1) * segments + segment;
        const d = (ring + 1) * segments + next;
        triangles.push([a, b, c], [b, d, c]);
      }
    }
    const headStart = vertices.length;
    const headRings = 7;
    const headSegments = 16;
    for (let ring = 0; ring <= headRings; ring += 1) {
      const latitude = -Math.PI / 2 + Math.PI * ring / headRings;
      for (let segment = 0; segment < headSegments; segment += 1) {
        const longitude = Math.PI * 2 * segment / headSegments;
        const radius = Math.cos(latitude);
        vertices.push([
          1.05 + 0.42 * radius * Math.cos(longitude),
          0.35 + 0.38 * Math.sin(latitude),
          0.34 * radius * Math.sin(longitude),
        ]);
      }
    }
    for (let ring = 0; ring < headRings; ring += 1) {
      for (let segment = 0; segment < headSegments; segment += 1) {
        const next = (segment + 1) % headSegments;
        const a = headStart + ring * headSegments + segment;
        const b = headStart + ring * headSegments + next;
        const c = headStart + (ring + 1) * headSegments + segment;
        const d = headStart + (ring + 1) * headSegments + next;
        triangles.push([a, b, c], [b, d, c]);
      }
    }
    return {vertices, triangles};
  }

  const cgalDiagnosticSurface = cgalSurface();

  function drawCgal() {
    clearCanvas();
    const item = frame();
    const solution = visibleSolution(item);
    if (!solution) return;
    const strategy = solution.strategy || {};
    const focus = strategy.focus || "baseline";
    const badRatio = Math.max(0, Math.min(1, solution.bad_triangles / solution.faces));
    const projected = cgalDiagnosticSurface.vertices.map(cgalPoint);
    const triangles = cgalDiagnosticSurface.triangles.map((indices, index) => {
      const points = indices.map((vertex) => projected[vertex]);
      return {indices, points, index, depth: points.reduce((sum, point) => sum + point[2], 0) / 3};
    }).sort((left, right) => left.depth - right.depth);

    for (const triangle of triangles) {
      const center = triangle.indices.reduce(
        (sum, vertex) => sum + cgalDiagnosticSurface.vertices[vertex][0], 0,
      ) / 3;
      const silhouette = Math.max(...triangle.indices.map(
        (vertex) => Math.abs(cgalDiagnosticSurface.vertices[vertex][2]),
      ));
      const focusMatch = (focus === "head" && center > 0.62)
        || (focus === "front" && center > 0.15)
        || (focus === "silhouette" && silhouette > 0.52)
        || (focus === "max_error" && triangle.index % 17 < 3)
        || (focus === "quality" && triangle.index % 13 < 3);
      const poor = ((triangle.index * 73 + item.iteration * 31) % 1000) / 1000 < badRatio;
      context.beginPath();
      context.moveTo(triangle.points[0][0], triangle.points[0][1]);
      context.lineTo(triangle.points[1][0], triangle.points[1][1]);
      context.lineTo(triangle.points[2][0], triangle.points[2][1]);
      context.closePath();
      context.fillStyle = item.status === "invalid" && triangle.index % 7 === 0
        ? "rgba(255,104,119,.18)"
        : focusMatch ? "rgba(66,216,255,.10)" : "rgba(45,74,94,.09)";
      context.fill();
      context.strokeStyle = poor
        ? "rgba(255,104,119,.88)"
        : focusMatch ? "rgba(66,216,255,.58)" : "rgba(130,166,184,.24)";
      context.lineWidth = poor ? 1.15 : 0.55;
      context.stroke();
    }
    context.fillStyle = item.status === "invalid" ? "#ff6877" : "#43f5a6";
    context.font = "10px ui-monospace, monospace";
    context.textAlign = "left";
    context.fillText(`FOCUS · ${String(focus).toUpperCase()}`, 18, 24);
    fields.animation.textContent = `${currentCase.engine_version} · `
      + `${formatInteger(solution.faces)} FACES · `
      + `${formatInteger(solution.bad_triangles)} POOR TRIANGLES`;
  }

  function topologyRaster(solution) {
    if (topologyCache?.solution === solution) return topologyCache.canvas;
    const raster = document.createElement("canvas");
    raster.width = currentCase.nelx;
    raster.height = currentCase.nely;
    const rasterContext = raster.getContext("2d");
    const image = rasterContext.createImageData(raster.width, raster.height);
    const density = solution?.density || [];
    for (let row = 0; row < raster.height; row += 1) {
      for (let column = 0; column < raster.width; column += 1) {
        const value = Math.max(0, Math.min(1, Number(density[row]?.[column]) || 0));
        const offset = 4 * (row * raster.width + column);
        image.data[offset] = Math.round(7 + 78 * value + 160 * value * value);
        image.data[offset + 1] = Math.round(15 + 205 * value);
        image.data[offset + 2] = Math.round(28 + 177 * (1 - Math.abs(2 * value - 1)));
        image.data[offset + 3] = 255;
      }
    }
    rasterContext.putImageData(image, 0, 0);
    topologyCache = {solution, canvas: raster};
    return raster;
  }

  function drawTopology() {
    clearCanvas();
    const solution = visibleSolution();
    if (!solution?.density) return;
    const padding = 28;
    const base = Math.min(
      (width - padding * 2) / currentCase.nelx,
      (height - padding * 2) / currentCase.nely,
    );
    const cell = Math.max(0.01, base * view.zoom);
    const gridWidth = currentCase.nelx * cell;
    const gridHeight = currentCase.nely * cell;
    const left = (width - gridWidth) / 2 + view.panX;
    const top = (height - gridHeight) / 2 + view.panY;
    context.imageSmoothingEnabled = false;
    context.drawImage(topologyRaster(solution), left, top, gridWidth, gridHeight);
    context.strokeStyle = "rgba(141,157,173,.45)";
    context.lineWidth = 1;
    context.strokeRect(left - 0.5, top - 0.5, gridWidth + 1, gridHeight + 1);
    const metrics = solution.metrics || {};
    fields.animation.textContent = `${formatInteger(currentCase.element_count)} ELEMENTS · `
      + `${Number(metrics.volume_fraction || 0).toFixed(3)} MATERIAL FRACTION`;
  }

  function spectralPoint(node) {
    const angle = -Math.PI / 2 + 2 * Math.PI * node / currentCase.node_count;
    const radius = Math.max(1, Math.min(width, height) * 0.39) * view.zoom;
    return [
      width / 2 + view.panX + Math.cos(angle) * radius,
      height / 2 + view.panY + Math.sin(angle) * radius,
    ];
  }

  function drawSpectral() {
    clearCanvas();
    const solution = visibleSolution();
    if (!solution?.edges) return;
    context.strokeStyle = "rgba(117,151,169,.34)";
    context.lineWidth = Math.max(0.5, Math.min(1.6, Math.sqrt(view.zoom)));
    context.beginPath();
    for (const [leftNode, rightNode] of solution.edges) {
      const left = spectralPoint(leftNode);
      const right = spectralPoint(rightNode);
      context.moveTo(left[0], left[1]);
      context.lineTo(right[0], right[1]);
    }
    context.stroke();
    const fiedler = solution.metrics?.fiedler_vector || [];
    const maximum = Math.max(1e-9, ...fiedler.map((value) => Math.abs(Number(value) || 0)));
    const radius = Math.max(2, Math.min(5, 2.7 * Math.sqrt(view.zoom)));
    for (let node = 0; node < currentCase.node_count; node += 1) {
      const [x, y] = spectralPoint(node);
      const value = (Number(fiedler[node]) || 0) / maximum;
      context.fillStyle = value >= 0
        ? `rgba(66,216,255,${0.45 + 0.5 * Math.abs(value)})`
        : `rgba(255,111,120,${0.45 + 0.5 * Math.abs(value)})`;
      context.beginPath();
      context.arc(x, y, radius, 0, Math.PI * 2);
      context.fill();
    }
    fields.animation.textContent = `${currentCase.node_count} NODES · `
      + `${solution.edges.length} EDGES · FIEDLER-SIGNED COLOR`;
  }

  const renderers = {
    steiner: drawSteiner,
    mapf: drawMapf,
    mesh: drawMesh,
    jobshop: drawJobshop,
    knot: drawKnot,
    cgal: drawCgal,
    topology: drawTopology,
    spectral: drawSpectral,
  };

  function drawNow() {
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    renderers[taskType]();
  }

  function requestDraw() {
    window.requestAnimationFrame(drawNow);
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
    let path = "";
    let connected = false;
    values.forEach((value, index) => {
      if (!Number.isFinite(value)) {
        connected = false;
        return;
      }
      path += `${connected ? " L" : " M"}${xFor(index).toFixed(2)},${yFor(value).toFixed(2)}`;
      connected = true;
    });
    return path;
  }

  function drawCurve() {
    const solutions = currentCase.solutions.slice(1);
    const rawCandidate = solutions.map((item) => item.candidate_score);
    const rawBest = solutions.map((item) => item.best_score);
    const transform = display.curve_scale === "log10"
      ? (value) => Number.isFinite(value) ? Math.log10(value + 1) : null
      : (value) => value;
    const candidate = rawCandidate.map(transform);
    const best = rawBest.map(transform);
    const rawBaseline = currentCase.benchmark?.baseline_score;
    const baseline = transform(rawBaseline);
    const numeric = [...candidate, ...best, baseline].filter(Number.isFinite);
    if (numeric.length === 0) {
      curve.innerHTML = "";
      return;
    }
    const low = Math.min(...numeric);
    const high = Math.max(...numeric);
    const padding = Math.max(0.001, (high - low) * 0.14);
    const minimum = low - padding;
    const maximum = high + padding;
    const xFor = (index) => 28 + index * (364 / Math.max(1, solutions.length - 1));
    const yFor = (value) => 126 - (value - minimum) / (maximum - minimum) * 96;
    const marks = candidate.map((value, index) => {
      const x = xFor(index);
      if (!Number.isFinite(value)) {
        return `<path data-math-curve-frame="${index + 1}" d="M${x - 4},122 L${x + 4},130 M${x + 4},122 L${x - 4},130" class="invalid-mark"/>`;
      }
      const active = index + 1 === frameIndex;
      return `<circle data-math-curve-frame="${index + 1}" cx="${x}" cy="${yFor(value)}" r="${active ? 5.5 : 3}" class="${active ? "active" : ""}"/>`;
    }).join("");
    const rawNumeric = [...rawCandidate, ...rawBest, rawBaseline].filter(Number.isFinite);
    const baselineLine = Number.isFinite(baseline)
      ? `<line x1="28" y1="${yFor(baseline)}" x2="392" y2="${yFor(baseline)}" class="baseline-line"/>`
      : "";
    curve.innerHTML = `
      <line x1="28" y1="126" x2="392" y2="126" class="axis"/>
      ${baselineLine}
      <path d="${curvePath(candidate, xFor, yFor)}" class="candidate-line"/>
      <path d="${curvePath(best, xFor, yFor)}" class="best-line"/>${marks}
      <text x="28" y="15">${formatScore(Math.max(...rawNumeric))}</text>
      <text x="28" y="144">${formatScore(Math.min(...rawNumeric))}</text>`;
    curve.querySelectorAll("[data-math-curve-frame]").forEach((node) => {
      node.addEventListener("click", () => {
        setPlaying(false);
        showFrame(Number(node.dataset.mathCurveFrame));
      });
    });
  }

  function buildTimeline() {
    timeline.style.setProperty("--frame-count", currentCase.solutions.length);
    timeline.innerHTML = currentCase.solutions.map((item, index) => `
      <button type="button" class="${item.status}" data-math-frame="${index}"
        title="${item.iteration === 0 ? "Start" : `Round ${item.iteration}`} · ${statusLabel(item)}">
        ${item.iteration === 0 ? "S" : item.iteration}
      </button>`).join("");
    timeline.querySelectorAll("[data-math-frame]").forEach((button) => {
      button.addEventListener("click", () => {
        setPlaying(false);
        showFrame(Number(button.dataset.mathFrame));
      });
    });
  }

  function updateTimeline() {
    timeline.querySelectorAll("[data-math-frame]").forEach((button, index) => {
      button.classList.toggle("active", index === frameIndex);
      button.classList.toggle("visited", index <= frameIndex);
    });
  }

  function firstCandidateScore() {
    return currentCase.solutions.find((item) => Number.isFinite(item.candidate_score))
      ?.candidate_score;
  }

  function improvement(item, score, key) {
    if (Number.isFinite(item[key])) return item[key];
    const first = firstCandidateScore();
    const direction = display.score_direction === "higher" ? -1 : 1;
    return Number.isFinite(first) && first !== 0 && Number.isFinite(score)
      ? direction * 100 * (1 - score / first)
      : null;
  }

  function snapshot(item) {
    const solution = visibleSolution(item) || {};
    const score = Number.isFinite(item.candidate_score) ? item.candidate_score : item.best_score;
    const candidateImprovement = improvement(item, score, "candidate_improvement");
    const bestImprovement = improvement(item, item.best_score, "best_improvement");
    if (taskType === "steiner") {
      return {
        score, candidateImprovement, bestImprovement,
        context: `${currentCase.dimension}D`,
        metrics: [
          ["fixed points", currentCase.terminal_count],
          ["added junctions", solution.steiner_points?.length || 0],
          ["tree edges", solution.edges?.length || 0],
          ["raw length", solution.length],
        ],
      };
    }
    if (taskType === "mapf") {
      const aggregate = item.aggregate || item.aggregate_best || {};
      return {
        score, candidateImprovement, bestImprovement,
        context: `${formatInteger(currentCase.agent_count)} ROBOTS`,
        metrics: [
          ["collisions", aggregate.collisions],
          ["warehouses solved", `${aggregate.feasible_cases ?? 0}/${aggregate.case_count ?? 3}`],
          ["visible makespan", solution.makespan],
          ["visible total cost", solution.total_cost],
        ],
      };
    }
    if (taskType === "mesh") {
      return {
        score, candidateImprovement, bestImprovement,
        context: `${formatInteger(currentCase.point_count)} FIXED`,
        metrics: [
          ["fixed points", currentCase.point_count],
          ["added points", solution.added_points?.length || 0],
          ["wide triangles", solution.obtuse_count],
          ["largest angle", Number.isFinite(solution.max_angle) ? `${solution.max_angle.toFixed(1)}°` : null],
        ],
      };
    }
    if (taskType === "knot") {
      const entry = visibleEntry(item);
      const candidate = entry.source === "candidate" ? item.candidate : null;
      return {
        score, candidateImprovement, bestImprovement,
        context: candidate
          ? "GAUSS CHORD DIAGRAM"
          : item.iteration === 0
            ? "TRUSTED START STATE"
            : item.status === "invalid" ? "RETAINED PRIOR BEST" : "RETAINED BEST",
        metrics: [
          [candidate ? "candidate crossings" : "retained crossings", solution.crossing_count],
          ["components", solution.component_count],
          ["certificate moves", candidate ? candidate.moves?.length || 0 : null],
          ["peak crossings", candidate?.peak_crossing_count],
        ],
      };
    }

    if (taskType === "cgal") {
      return {
        score, candidateImprovement, bestImprovement,
        context: currentCase.engine_version,
        metrics: [
          ["mesh faces", solution.faces],
          ["poor triangles", solution.bad_triangles],
          ["minimum angle", Number.isFinite(solution.minimum_angle_deg)
            ? `${solution.minimum_angle_deg.toFixed(3)}°` : null],
          ["feature drift", solution.features?.approx_symmetric_drift],
        ],
      };
    }
    if (taskType === "topology") {
      const metrics = solution.metrics || {};
      return {
        score, candidateImprovement, bestImprovement,
        context: `${currentCase.nelx} × ${currentCase.nely} GRID`,
        metrics: [
          ["elements", currentCase.element_count],
          ["material fraction", metrics.volume_fraction],
          ["max displacement", metrics.max_displacement],
          ["gray fraction", metrics.gray_fraction],
        ],
      };
    }
    if (taskType === "spectral") {
      const metrics = solution.metrics || {};
      return {
        score, candidateImprovement, bestImprovement,
        context: `${currentCase.node_count} NODES · ${currentCase.edge_budget} EDGES`,
        metrics: [
          ["nodes", currentCase.node_count],
          ["edges", solution.edges?.length || 0],
          ["maximum degree", metrics.max_degree],
          ["weak cut size", metrics.weak_cut_size],
        ],
      };
    }
    return {
      score, candidateImprovement, bestImprovement,
      context: `${currentCase.machine_count} MACHINES`,
      metrics: [
        ["operations", currentCase.operation_count],
        ["machines", currentCase.machine_count],
        ["jobs", currentCase.job_count],
        ["total idle", solution.total_idle],
      ],
    };
  }

  function showFrame(nextIndex) {
    frameIndex = Math.max(0, Math.min(currentCase.solutions.length - 1, nextIndex));
    const item = frame();
    const card = snapshot(item);
    motionTick = 0;
    mapfCache = null;
    steinerCache = null;
    topologyCache = null;
    fields.round.textContent = item.iteration === 0 ? "START" : String(item.iteration).padStart(2, "0");
    fields.total.textContent = String(currentCase.solutions.length - 1).padStart(2, "0");
    fields.status.textContent = statusLabel(item);
    fields.status.dataset.status = item.status;
    fields.scoreLabel.textContent = display.score_label.toUpperCase();
    fields.score.textContent = formatScore(card.score);
    fields.improvement.textContent = Number.isFinite(card.candidateImprovement)
      ? `${card.candidateImprovement.toFixed(2)}%` : "—";
    fields.best.textContent = formatScore(item.best_score);
    fields.context.textContent = card.context;
    fields.hint.textContent = display.visual_hint;
    card.metrics.forEach(([label, value], index) => {
      fields[`metric${index}Label`].textContent = label;
      fields[`metric${index}`].textContent = value === null || value === undefined
        ? "—" : typeof value === "number" ? formatScore(value) : value;
    });
    if (taskType !== "mapf") fields.animation.textContent = "REAL VERIFIER OUTPUT";
    const proposal = steps.find((step) => step.iteration === item.iteration);
    fields.algorithm.textContent = proposal?.algorithm || "Starting reference";
    fields.proposal.textContent = proposal?.summary || "No proposal recorded before round one.";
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

  function updateBenchmark() {
    const benchmark = currentCase.benchmark || {};
    fields.benchmarkCase.textContent = currentCase.label;
    fields.benchmarkStatus.textContent = benchmark.status || "NO COMPARISON";
    fields.benchmarkStatus.dataset.state = benchmark.state || "incomplete";
    fields.baselineName.textContent = benchmark.baseline_name || display.baseline?.name || "Baseline";
    fields.baselineScore.textContent = formatScore(benchmark.baseline_score);
    fields.baselineOrigin.textContent = benchmark.baseline_origin || "Reference";
    fields.bestBenchmarkScore.textContent = formatScore(benchmark.best_score);
    fields.baselineImprovement.textContent = Number.isFinite(benchmark.improvement_percent)
      ? `${benchmark.improvement_percent.toFixed(2)}%` : "—";
    fields.benchmarkDetail.textContent = benchmark.detail || "No comparison detail recorded.";
  }

  function selectCase(caseId) {
    currentCase = cases.find((item) => item.id === caseId) || cases.at(-1);
    caseButtons.forEach((button) => button.classList.toggle(
      "active", button.dataset.mathCase === currentCase.id,
    ));
    frameIndex = 0;
    updateBenchmark();
    buildTimeline();
    resetView();
    showFrame(0);
  }

  function clearPlayback() {
    if (roundTimer !== null) window.clearInterval(roundTimer);
    if (motionTimer !== null) window.clearInterval(motionTimer);
    roundTimer = null;
    motionTimer = null;
  }

  function setPlaying(playing) {
    clearPlayback();
    playButton.textContent = playing ? "❚❚ PAUSE" : "▶ PLAY";
    playButton.classList.toggle("active", playing);
    if (!playing) return;
    roundTimer = window.setInterval(() => {
      const next = frameIndex >= currentCase.solutions.length - 1 ? 0 : frameIndex + 1;
      if ((taskType === "steiner" && currentCase.dimension === 3) || taskType === "cgal") {
        view.yaw += 0.055;
      }
      showFrame(next);
    }, taskType === "mapf" ? 4500 : 1500);
    if (taskType === "mapf") {
      motionTimer = window.setInterval(() => {
        if (!mapfCache) resetMapfCache();
        motionTick = motionTick >= mapfCache.horizon ? 0 : motionTick + 1;
        requestDraw();
      }, currentCase.agent_count >= 1000 ? 35 : 55);
    }
  }

  caseButtons.forEach((button) => {
    button.addEventListener("click", () => {
      setPlaying(false);
      selectCase(button.dataset.mathCase);
    });
  });
  playButton.addEventListener("click", () => setPlaying(roundTimer === null));
  root.querySelector("[data-math-previous]").addEventListener("click", () => {
    setPlaying(false);
    showFrame(frameIndex - 1);
  });
  root.querySelector("[data-math-next]").addEventListener("click", () => {
    setPlaying(false);
    showFrame(frameIndex + 1);
  });
  root.querySelector("[data-math-reset]").addEventListener("click", resetView);
  slider.addEventListener("input", () => {
    setPlaying(false);
    showFrame(Number(slider.value));
  });

  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    view.zoom = Math.max(0.5, Math.min(8, view.zoom * Math.exp(-event.deltaY * 0.0012)));
    fields.zoom.textContent = `${view.zoom.toFixed(1)}×`;
    requestDraw();
  }, {passive: false});
  canvas.addEventListener("keydown", (event) => {
    const panStep = 20;
    if (event.key === "ArrowLeft") view.panX -= panStep;
    else if (event.key === "ArrowRight") view.panX += panStep;
    else if (event.key === "ArrowUp") view.panY -= panStep;
    else if (event.key === "ArrowDown") view.panY += panStep;
    else if (event.key === "+" || event.key === "=") {
      view.zoom = Math.min(8, view.zoom * 1.2);
    } else if (event.key === "-" || event.key === "_") {
      view.zoom = Math.max(0.5, view.zoom / 1.2);
    } else if (event.key === "0") {
      resetView();
      return;
    } else {
      return;
    }
    event.preventDefault();
    fields.zoom.textContent = String(view.zoom.toFixed(1)) + "×";
    requestDraw();
  });
  canvas.addEventListener("pointerdown", (event) => {
    drag = {
      x: event.clientX, y: event.clientY, panX: view.panX, panY: view.panY,
      yaw: view.yaw, pitch: view.pitch,
    };
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!drag) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if ((taskType === "steiner" && currentCase.dimension === 3) || taskType === "cgal") {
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
  if (exportMode) {
    window.__alphaApolloMathReplay = {
      load(caseId, iteration, retainedBest = true) {
        setPlaying(false);
        preferRetainedBest = retainedBest;
        selectCase(caseId);
        const index = currentCase.solutions.findIndex((item) => item.iteration === iteration);
        if (index < 0) throw new Error(`No iteration ${iteration} for ${caseId}`);
        showFrame(index);
        treeReveal = 0;
        steinerCache = null;
        mapfCache = null;
        if (taskType === "mapf") resetMapfCache();
        drawNow();
        const solution = visibleSolution();
        return {
          taskType,
          caseId: currentCase.id,
          iteration,
          score: frame().best_score,
          edgeCount: solution?.edges?.length || 0,
          horizon: mapfCache?.horizon || 0,
        };
      },
      render(progress) {
        const normalized = Math.max(0, Math.min(1, Number(progress) || 0));
        if (taskType === "steiner") {
          treeReveal = normalized;
          if (currentCase.dimension === 3) {
            view.yaw = exportSteinerStartYaw + normalized * Math.PI;
          }
        }
        if (taskType === "mapf") {
          if (!mapfCache) resetMapfCache();
          motionTick = Math.round(mapfCache.horizon * normalized);
        }
        drawNow();
        return {
          progress: normalized,
          tick: motionTick,
          horizon: mapfCache?.horizon || 0,
          revealedEdges: steinerCache
            ? Math.round(steinerCache.edges.length * treeReveal) : 0,
        };
      },
    };
  } else if (!window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    window.setTimeout(() => setPlaying(true), 700);
  }
})();
