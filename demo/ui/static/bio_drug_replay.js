(() => {
  "use strict";

  const root = document.querySelector("[data-bio-drug-replay]");
  const source = document.getElementById("bio-drug-data");
  if (!root || !source) return;
  const candidates = JSON.parse(source.textContent).candidates;
  const slider = root.querySelector("[data-drug-slider]");
  const matrixCells = Array.from(root.querySelectorAll("[data-drug-matrix] i"));
  let current = 0;
  let timer = null;

  const field = (name) => root.querySelector(`[data-drug-field=${name}]`);
  const text = (name, value) => { field(name).textContent = value; };
  const finite = (value, digits = 3) => Number(value).toFixed(digits);

  function structure(smiles) {
    const svg = root.querySelector("[data-drug-molecule]");
    const atoms = (smiles.match(/Cl|Br|[BCNOPSF]/g) || ["C"]).slice(0, 11);
    const count = Math.max(6, atoms.length);
    const points = Array.from({ length: count }, (_, index) => {
      const angle = (Math.PI * 2 * index) / count;
      const radius = index % 2 ? 48 : 58;
      return [130 + Math.cos(angle) * radius, 76 + Math.sin(angle) * radius];
    });
    const bonds = points.map((point, index) => {
      const next = points[(index + 1) % points.length];
      return `<line x1="${point[0]}" y1="${point[1]}" x2="${next[0]}" y2="${next[1]}"/>`;
    }).join("");
    const nodes = points.map((point, index) =>
      `<g><circle cx="${point[0]}" cy="${point[1]}" r="7"/><text x="${point[0]}" y="${point[1] + 3}">${atoms[index % atoms.length]}</text></g>`
    ).join("");
    svg.innerHTML = `${bonds}${nodes}`;
  }

  function render(index) {
    current = (index + candidates.length) % candidates.length;
    slider.value = current;
    const item = candidates[current];
    const chemistry = item.chemistry;
    const forward = item.gpu_forward;
    const released = item.released_state;
    const response = forward.response_matrix;
    text("position", `${String(current + 1).padStart(2, "0")} / ${String(candidates.length).padStart(2, "0")}`);
    text("compound", item.compound);
    text("dose", `${item.dose_um} µM`);
    text("smiles", chemistry.canonical_smiles);
    text("weight", `MW ${finite(chemistry.molecular_weight, 1)}`);
    text("logp", `LOGP ${finite(chemistry.logp, 2)}`);
    text("tpsa", `TPSA ${finite(chemistry.tpsa, 1)}`);
    text("effect", finite(forward.effect_rms, 4));
    text("features", response.feature_ids.join(" · "));
    structure(chemistry.canonical_smiles);

    const values = response.values.flat();
    const scale = Math.max(Number(response.scale), 0.000001);
    matrixCells.forEach((cell, cellIndex) => {
      const value = Number(values[cellIndex]);
      const strength = Math.min(Math.abs(value) / scale, 1);
      const hue = value >= 0 ? "185, 235, 255" : "195, 127, 255";
      cell.style.background = `rgba(${hue}, ${0.12 + strength * 0.88})`;
      cell.style.transform = `scale(${0.82 + strength * 0.18})`;
      cell.title = `${value >= 0 ? "+" : ""}${finite(value, 4)}`;
    });

    const failed = Boolean(released.model_failure);
    const evaluator = root.querySelector("[data-drug-evaluator]");
    evaluator.dataset.outcome = failed ? "failed" : "verified";
    text("verdict", failed ? "MODEL FAILURE" : "STATE VERIFIED");
    text("verdictCopy", failed
      ? "Released evaluator: STATE underperforms the no-change floor."
      : "Released evaluator: STATE beats the no-change floor.");
    text("stateLoss", finite(released.state_mse_delta, 4));
    text("floorLoss", finite(released.no_change_mse_delta, 4));
    const maximum = Math.max(Math.abs(released.state_mse_delta), Math.abs(released.no_change_mse_delta), 0.001);
    root.querySelector("[data-drug-state-bar]").style.width = `${Math.abs(released.state_mse_delta) / maximum * 100}%`;
    root.querySelector("[data-drug-floor-bar]").style.width = `${Math.abs(released.no_change_mse_delta) / maximum * 100}%`;
    root.classList.remove("animate-step");
    requestAnimationFrame(() => root.classList.add("animate-step"));
  }

  function stop() {
    if (timer !== null) window.clearInterval(timer);
    timer = null;
    root.querySelector("[data-drug-play]").textContent = "▶ PLAY";
  }
  slider.addEventListener("input", () => { stop(); render(Number(slider.value)); });
  root.querySelector("[data-drug-previous]").addEventListener("click", () => { stop(); render(current - 1); });
  root.querySelector("[data-drug-next]").addEventListener("click", () => { stop(); render(current + 1); });
  root.querySelector("[data-drug-play]").addEventListener("click", (event) => {
    if (timer !== null) { stop(); return; }
    event.currentTarget.textContent = "Ⅱ PAUSE";
    timer = window.setInterval(() => render(current + 1), 1800);
  });
  render(0);
})();
