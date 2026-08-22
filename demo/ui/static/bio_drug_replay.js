(() => {
  "use strict";

  const root = document.querySelector("[data-bio-drug-replay]");
  const source = document.getElementById("bio-drug-data");
  if (!root || !source) return;
  const candidates = JSON.parse(source.textContent).candidates;
  const slider = root.querySelector("[data-drug-slider]");
  const matrixCells = Array.from(root.querySelectorAll("[data-drug-matrix] i"));
  const descriptorKeys = [
    ["molecular_weight", "MW"], ["logp", "LOGP"], ["tpsa", "TPSA"],
    ["hydrogen_bond_donors", "HBD"], ["ring_count", "RINGS"],
    ["rotatable_bonds", "ROTORS"],
  ];
  const descriptorRanges = Object.fromEntries(descriptorKeys.map(([key]) => {
    const values = candidates.map((candidate) => Number(candidate.chemistry[key]));
    return [key, [Math.min(...values), Math.max(...values)]];
  }));
  let current = 0;
  let timer = null;

  const field = (name) => root.querySelector(`[data-drug-field=${name}]`);
  const text = (name, value) => { field(name).textContent = value; };
  const finite = (value, digits = 3) => Number(value).toFixed(digits);

  function descriptorProfile(chemistry) {
    const svg = root.querySelector("[data-drug-molecule]");
    const center = [130, 84];
    const axes = descriptorKeys.map(([key, label], index) => {
      const angle = -Math.PI / 2 + (Math.PI * 2 * index) / descriptorKeys.length;
      const outer = [center[0] + Math.cos(angle) * 58, center[1] + Math.sin(angle) * 58];
      const labelPoint = [center[0] + Math.cos(angle) * 76, center[1] + Math.sin(angle) * 76];
      const [minimum, maximum] = descriptorRanges[key];
      const normalized = maximum === minimum ? 0.5 : (Number(chemistry[key]) - minimum) / (maximum - minimum);
      const point = [center[0] + Math.cos(angle) * (16 + normalized * 42), center[1] + Math.sin(angle) * (16 + normalized * 42)];
      return { label, outer, labelPoint, point };
    });
    const rings = [0.33, 0.66, 1].map((scale) =>
      `<polygon class="profile-grid" points="${axes.map(({ outer }) => `${center[0] + (outer[0] - center[0]) * scale},${center[1] + (outer[1] - center[1]) * scale}`).join(" ")}"/>`
    ).join("");
    const lines = axes.map(({ outer }) => `<line class="profile-axis" x1="${center[0]}" y1="${center[1]}" x2="${outer[0]}" y2="${outer[1]}"/>`).join("");
    const labels = axes.map(({ label, labelPoint }) => `<text x="${labelPoint[0]}" y="${labelPoint[1] + 3}">${label}</text>`).join("");
    const value = `<polygon class="profile-value" points="${axes.map(({ point }) => point.join(",")).join(" ")}"/>`;
    svg.innerHTML = `${rings}${lines}${value}${labels}`;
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
    descriptorProfile(chemistry);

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
    evaluator.dataset.outcome = failed ? "high" : "lower";
    text("verdict", failed ? "HIGH REVIEW PRIORITY" : "LOWER REVIEW PRIORITY");
    text("verdictCopy", failed
      ? "STATE MSE does not beat the no-change MSE on measured response."
      : "STATE MSE is lower than the no-change MSE on measured response.");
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
