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
    text("formula", chemistry.molecular_formula);
    text("smiles", chemistry.canonical_smiles);
    text("weight", `MW ${finite(chemistry.molecular_weight, 1)}`);
    text("logp", `LOGP ${finite(chemistry.logp, 2)}`);
    text("tpsa", `TPSA ${finite(chemistry.tpsa, 1)}`);
    text("effect", finite(forward.effect_rms, 4));
    text("features", response.feature_ids.join(" · "));
    root.querySelector("[data-drug-molecule]").src =
      `data:image/svg+xml;charset=utf-8,${encodeURIComponent(chemistry.structure_svg)}`;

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
