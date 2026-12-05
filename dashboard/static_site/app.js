/* Static version of dashboard/dash_app/app.py for GitHub Pages.
 * EDA is computed in the browser from data/eda.json; regression results come from
 * data/models.json (precomputed by dashboard/build_static_data.py). */
(function () {
  "use strict";

  // ---------- constants (mirrors the Dash app) ----------
  const TARGET_VARS = [
    "Fuel Consumption for Electric Generation (MMBtu)",
    "Tons of CO2 Emissions",
    "EIA Model Estimates of SO2 Emissions (Tons)",
    "EIA Model Estimates of NOx Emissions (Tons)",
    "Pollution_Index_Standardized",
  ];
  const LABELS = {
    "Fuel Consumption for Electric Generation (MMBtu)": "Fuel consumption (MMBtu)",
    "Tons of CO2 Emissions": "CO2 emissions (tons)",
    "EIA Model Estimates of SO2 Emissions (Tons)": "SO2 emissions (tons)",
    "EIA Model Estimates of NOx Emissions (Tons)": "NOx emissions (tons)",
    "Pollution_Index_Standardized": "Pollution index (standardized)",
  };
  const label = (c) => LABELS[c] || c;
  const CATS = ["State", "Sector Group", "Sector Code", "Prime Mover Name", "Fuel Code",
    "Aggregated Fuel Group", "NERC Region", "Balancing Authority Code", "EIA Balancing Authority Region"];
  const NUMS = ["Generation (kWh)"].concat(TARGET_VARS);
  const PI = "Pollution_Index_Standardized";

  // reference palette: first three categorical slots, folded Other, diverging poles, chrome
  const SERIES = ["#257de0", "#f47230", "#00b894"];
  const OTHER = "#b3b3b3";
  const TRAIN_COLOR = SERIES[0], TEST_COLOR = SERIES[1];
  const POS = "#257de0", NEG = "#ec4647";
  const INK = "#191919", INK_2 = "#666666", GRID = "#e7e7e7", AXIS = "#c2c2c2";
  const FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif';
  const CONFIG = { displaylogo: false, responsive: true };

  let D = null;   // eda columns
  let N = 0;      // rows
  let M = null;   // model results

  // ---------- helpers ----------
  const $ = (id) => document.getElementById(id);

  function fmt(x) {
    if (x === null || x === undefined || Number.isNaN(x)) return "-";
    const ax = Math.abs(x);
    const n = (v, d) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
    if (ax >= 1e9) return n(x / 1e9, 2) + "B";
    if (ax >= 1e6) return n(x / 1e6, 2) + "M";
    if (ax >= 1e3) return n(x, 0);
    return n(ax < 0.0005 ? 0 : x, 3);   // avoid "-0.000"
  }
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function tile(lbl, value, sub) {
    return `<div class="tile"><div class="tile-label">${esc(lbl)}</div>` +
      `<div class="tile-value">${esc(value)}</div><div class="tile-sub">${esc(sub || "")}</div></div>`;
  }

  function axisStyle(extra) {
    return Object.assign({
      gridcolor: GRID, linecolor: AXIS, zerolinecolor: AXIS,
      tickfont: { color: INK_2 }, title: { font: { color: INK_2 } }, automargin: true,
    }, extra || {});
  }

  function baseLayout(height, extra) {
    return Object.assign({
      height: height, font: { family: FONT, color: INK, size: 13 },
      margin: { l: 60, r: 20, t: 50, b: 50 }, paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff",
      legend: { font: { color: INK_2 }, orientation: "h", y: -0.2, x: 0 },
      hoverlabel: { font: { family: FONT } },
      xaxis: axisStyle(), yaxis: axisStyle(),
    }, extra || {});
  }

  const sum = (a) => a.reduce((s, v) => s + v, 0);
  const mean = (a) => sum(a) / a.length;
  function quantile(sorted, q) {          // linear interpolation, same as pandas
    if (!sorted.length) return NaN;
    const pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }
  function std(a) {                        // sample std (ddof=1), same as pandas
    if (a.length < 2) return NaN;
    const m = mean(a);
    return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - 1));
  }
  function pearson(x, y) {
    const mx = mean(x), my = mean(y);
    let sxy = 0, sxx = 0, syy = 0;
    for (let i = 0; i < x.length; i++) {
      const dx = x[i] - mx, dy = y[i] - my;
      sxy += dx * dy; sxx += dx * dx; syy += dy * dy;
    }
    return sxy / Math.sqrt(sxx * syy);
  }
  const uniqueSorted = (col) => Array.from(new Set(D[col])).sort();
  const pick = (col, idx) => idx.map((i) => D[col][i]);

  // ---------- multi-select filter ----------
  function MultiSelect(el, options, onChange) {
    const selected = new Set();
    el.innerHTML =
      `<button type="button" class="multi-button placeholder">All</button>` +
      `<div class="multi-panel" hidden><input type="search" placeholder="Search">` +
      `<div class="multi-options">${options.map((o) =>
        `<label><input type="checkbox" value="${esc(o)}"> ${esc(o)}</label>`).join("")}</div>` +
      `<button type="button" class="multi-clear">Clear</button></div>`;
    const btn = el.querySelector(".multi-button"), panel = el.querySelector(".multi-panel");
    const search = panel.querySelector("input[type=search]");
    const refresh = () => {
      btn.textContent = selected.size === 0 ? "All" :
        selected.size <= 2 ? Array.from(selected).join(", ") : `${selected.size} selected`;
      btn.classList.toggle("placeholder", selected.size === 0);
      onChange();
    };
    btn.addEventListener("click", () => {
      document.querySelectorAll(".multi-panel").forEach((p) => { if (p !== panel) p.hidden = true; });
      panel.hidden = !panel.hidden;
      if (!panel.hidden) search.focus();
    });
    panel.addEventListener("change", (e) => {
      if (e.target.type !== "checkbox") return;
      e.target.checked ? selected.add(e.target.value) : selected.delete(e.target.value);
      refresh();
    });
    search.addEventListener("input", () => {
      const q = search.value.toLowerCase();
      panel.querySelectorAll(".multi-options label").forEach((l) => {
        l.style.display = l.textContent.toLowerCase().includes(q) ? "" : "none";
      });
    });
    panel.querySelector(".multi-clear").addEventListener("click", () => {
      selected.clear();
      panel.querySelectorAll("input[type=checkbox]").forEach((c) => { c.checked = false; });
      refresh();
    });
    document.addEventListener("click", (e) => { if (!el.contains(e.target)) panel.hidden = true; });
    return { values: () => selected };
  }

  function fillSelect(id, items, value) {
    $(id).innerHTML = items.map(([v, l]) =>
      `<option value="${esc(v)}"${v === value ? " selected" : ""}>${esc(l)}</option>`).join("");
  }

  // ---------- EDA ----------
  let fFuel, fPm, fState;

  function filteredIdx() {
    const fu = fFuel.values(), pm = fPm.values(), st = fState.values();
    const idx = [];
    for (let i = 0; i < N; i++) {
      if (fu.size && !fu.has(D["Aggregated Fuel Group"][i])) continue;
      if (pm.size && !pm.has(D["Prime Mover Name"][i])) continue;
      if (st.size && !st.has(D["State"][i])) continue;
      idx.push(i);
    }
    return idx;
  }

  function edaTiles(idx) {
    $("eda-tiles").innerHTML = [
      tile("Rows", idx.length.toLocaleString(), "plant / prime mover / fuel"),
      tile("Plants", new Set(pick("Plant Code", idx)).size.toLocaleString()),
      tile("States", String(new Set(pick("State", idx)).size)),
      tile("Total generation", Math.round(sum(pick("Generation (kWh)", idx)) / 1e9).toLocaleString() + " TWh"),
      tile("Total CO2", Math.round(sum(pick("Tons of CO2 Emissions", idx)) / 1e6).toLocaleString() + "M tons"),
    ].join("");
  }

  function piHist(idx) {
    let x = pick(PI, idx);
    if ($("pi-zoom").checked) x = x.filter((v) => v >= -1 && v <= 3);
    Plotly.react("pi-hist", [{
      type: "histogram", x: x, nbinsx: 80, histnorm: "probability density",
      marker: { color: SERIES[0], line: { color: "#ffffff", width: 1 } },
      hovertemplate: "Index %{x}<br>Density %{y:.3f}<extra></extra>",
    }], baseLayout(360, {
      bargap: 0.02,
      xaxis: axisStyle({ title: { text: "Pollution index", font: { color: INK_2 } } }),
      yaxis: axisStyle({ title: { text: "Density", font: { color: INK_2 } } }),
    }), CONFIG);
  }

  function foldTop3(values) {
    const counts = new Map();
    values.forEach((v) => counts.set(v, (counts.get(v) || 0) + 1));
    const top = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]).slice(0, 3).map((e) => e[0]);
    return top;
  }

  function genScatter(idx) {
    const ycol = $("sc-y").value, ccol = $("sc-color").value, log = $("sc-log").checked;
    const cat = pick(ccol, idx);
    const top = foldTop3(cat);
    const groups = top.concat(cat.some((v) => !top.includes(v)) ? ["Other"] : []);
    const traces = groups.map((g, gi) => {
      const rows = idx.filter((_, k) => (g === "Other" ? !top.includes(cat[k]) : cat[k] === g));
      return {
        type: "scattergl", mode: "markers", name: g,
        x: pick("Generation (kWh)", rows), y: pick(ycol, rows),
        customdata: rows.map((i) => [D["Plant Name"][i], D[ccol][i]]),
        marker: { size: 8, opacity: 0.75, color: g === "Other" ? OTHER : SERIES[gi], line: { color: "#ffffff", width: 1 } },
        hovertemplate: "<b>%{customdata[0]}</b><br>" + esc(ccol) + ": %{customdata[1]}" +
          "<br>Generation: %{x:,.0f} kWh<br>" + esc(label(ycol)) + ": %{y:,.3f}<extra></extra>",
      };
    });
    const type = log ? "log" : "linear";
    Plotly.react("gen-scatter", traces, baseLayout(480, {
      title: { text: "Electric generation vs. " + label(ycol), font: { size: 14, color: INK_2 } },
      xaxis: axisStyle({ type: type, title: { text: "Generation (kWh)", font: { color: INK_2 } } }),
      yaxis: axisStyle({ type: type, title: { text: label(ycol), font: { color: INK_2 } } }),
    }), CONFIG);
  }

  function catBar(idx) {
    const ycol = $("bar-y").value, xcol = $("bar-x").value;
    const agg = new Map();
    idx.forEach((i) => agg.set(D[xcol][i], (agg.get(D[xcol][i]) || 0) + D[ycol][i]));
    const rows = Array.from(agg.entries()).sort((a, b) => a[1] - b[1]).slice(-15);
    Plotly.react("cat-bar", [{
      type: "bar", orientation: "h", x: rows.map((r) => r[1]), y: rows.map((r) => r[0]),
      marker: { color: SERIES[0], cornerradius: 4 },
      hovertemplate: "%{y}<br>%{x:,.0f}<extra></extra>",
    }], baseLayout(420, {
      bargap: 0.25,
      title: { text: `Top ${rows.length} by total`, font: { size: 14, color: INK_2 } },
      xaxis: axisStyle({ title: { text: "Sum of " + label(ycol), font: { color: INK_2 } } }),
      yaxis: axisStyle({ type: "category" }),
    }), CONFIG);
  }

  function corrHeat(idx) {
    const cols = NUMS.map((c) => pick(c, idx));
    const z = cols.map((a) => cols.map((b) => pearson(a, b)));
    const labs = NUMS.map(label);
    Plotly.react("corr-heat", [{
      type: "heatmap", z: z, x: labs, y: labs, zmin: -1, zmax: 1,
      colorscale: [[0, NEG], [0.5, "#efefef"], [1, POS]],
      text: z.map((r) => r.map((v) => (Number.isFinite(v) ? v.toFixed(2) : ""))), texttemplate: "%{text}",
      hovertemplate: "%{y}<br>%{x}<br>r = %{z:.3f}<extra></extra>",
    }], baseLayout(420, {
      xaxis: axisStyle({ tickangle: -30 }), yaxis: axisStyle({ autorange: "reversed" }),
    }), CONFIG);
  }

  function renderTable(id, headers, rows, numericFrom) {
    const th = headers.map((h) => `<th>${esc(h)}</th>`).join("");
    const tr = rows.map((r) => "<tr>" + r.map((v, k) =>
      `<td${numericFrom !== undefined && k >= numericFrom ? ' class="num"' : ""}>${esc(v)}</td>`).join("") + "</tr>").join("");
    $(id).innerHTML = `<thead><tr>${th}</tr></thead><tbody>${tr}</tbody>`;
  }

  function top10(idx) {
    const cols = ["Plant Name", "State", "Prime Mover Name", "Aggregated Fuel Group", "Generation (kWh)",
      "Tons of CO2 Emissions", "EIA Model Estimates of SO2 Emissions (Tons)",
      "EIA Model Estimates of NOx Emissions (Tons)", PI];
    const rows = idx.slice().sort((a, b) => D[PI][b] - D[PI][a]).slice(0, 10)
      .map((i) => cols.map((c, k) => (k >= 4 ? fmt(D[c][i]) : D[c][i])));
    renderTable("top10", cols.map(label), rows, 4);
  }

  function describe(idx) {
    const headers = ["Variable", "count", "mean", "std", "min", "25%", "50%", "75%", "max"];
    const rows = NUMS.map((c) => {
      const v = pick(c, idx), s = v.slice().sort((a, b) => a - b);
      return [label(c), v.length.toLocaleString(), fmt(mean(v)), fmt(std(v)), fmt(s[0]),
        fmt(quantile(s, 0.25)), fmt(quantile(s, 0.5)), fmt(quantile(s, 0.75)), fmt(s[s.length - 1])];
    });
    renderTable("describe", headers, rows);
  }

  function updateEda() {
    const idx = filteredIdx();
    edaTiles(idx); piHist(idx); genScatter(idx); catBar(idx); corrHeat(idx); top10(idx); describe(idx);
  }

  // ---------- Regression ----------
  function r2(y, p) {
    const m = mean(y);
    let ssr = 0, sst = 0;
    for (let i = 0; i < y.length; i++) { ssr += (y[i] - p[i]) ** 2; sst += (y[i] - m) ** 2; }
    return 1 - ssr / sst;
  }
  function rmse(y, p) {
    let s = 0;
    for (let i = 0; i < y.length; i++) s += (y[i] - p[i]) ** 2;
    return Math.sqrt(s / y.length);
  }

  function updateModel() {
    const target = $("m-target").value, mKey = $("m-model").value, fsKey = $("m-fs").value;
    const r = M.results[`${target}|${mKey}|${fsKey}`];
    const lab = label(target);
    const yAll = D[target];
    const yt = M.train_idx.map((i) => yAll[i]), yv = M.test_idx.map((i) => yAll[i]);
    const pt = M.train_idx.map((i) => r.pred[i]), pv = M.test_idx.map((i) => r.pred[i]);
    const r2t = r2(yt, pt), r2v = r2(yv, pv);

    const tiles = [
      tile("Train R²", r2t.toFixed(3)),
      tile("Test R²", r2v.toFixed(3)),
      tile("Train RMSE", fmt(rmse(yt, pt)), lab),
      tile("Test RMSE", fmt(rmse(yv, pv)), lab),
      tile("Non-zero coefficients", r.nonzero.toLocaleString(), `of ${r.n_features.toLocaleString()} features`),
    ];
    if (r.alpha !== null) tiles.push(tile("Chosen alpha (λ)", Number(r.alpha.toPrecision(4)).toString(), "by cross-validation"));
    $("m-tiles").innerHTML = tiles.join("");

    // Predicted vs actual (train | test, shared axes)
    const log = $("m-log").checked;
    const all = yt.concat(yv, pt, pv);
    let lo = Math.min(...all);
    const hi = Math.max(...all);
    if (log) { const pos = all.filter((v) => v > 0); lo = pos.length ? Math.min(...pos) : 1e-3; }
    const type = log ? "log" : "linear";
    const splits = [[yt, pt, "Training", TRAIN_COLOR, "x", "y"], [yv, pv, "Test", TEST_COLOR, "x2", "y2"]];
    const predTraces = [];
    splits.forEach(([y, p, name, color, xa, ya], k) => {
      predTraces.push({
        type: "scattergl", mode: "markers", name: name, x: y, y: p, xaxis: xa, yaxis: ya,
        marker: { size: 8, color: color, opacity: 0.6, line: { color: "#ffffff", width: 1 } },
        hovertemplate: "Actual %{x:,.3f}<br>Predicted %{y:,.3f}<extra>" + name + "</extra>",
      });
      predTraces.push({
        type: "scatter", mode: "lines", name: "Perfect prediction", x: [lo, hi], y: [lo, hi],
        xaxis: xa, yaxis: ya, line: { color: INK_2, dash: "dash", width: 2 }, hoverinfo: "skip", showlegend: k === 0,
      });
    });
    const t = (s) => ({ text: s, font: { color: INK_2 } });
    const subTitle = (text, x) => ({ text: text, x: x, y: 1.06, xref: "paper", yref: "paper",
      showarrow: false, font: { size: 14, color: INK }, xanchor: "center" });
    Plotly.react("m-pred", predTraces, baseLayout(460, {
      xaxis: axisStyle({ domain: [0, 0.47], type: type, title: t("Actual " + lab) }),
      xaxis2: axisStyle({ domain: [0.53, 1], type: type, matches: "x", title: t("Actual " + lab) }),
      yaxis: axisStyle({ type: type, title: t("Predicted " + lab) }),
      yaxis2: axisStyle({ anchor: "x2", type: type, matches: "y", showticklabels: false }),
      annotations: [subTitle(`Training  (R² = ${r2t.toFixed(3)})`, 0.235), subTitle(`Test  (R² = ${r2v.toFixed(3)})`, 0.765)],
    }), CONFIG);

    // Residuals vs predicted (train | test, shared y)
    const residTraces = splits.map(([y, p, name, color, xa, ya]) => ({
      type: "scattergl", mode: "markers", name: name, x: p, y: y.map((v, i) => v - p[i]), xaxis: xa, yaxis: ya,
      marker: { size: 8, color: color, opacity: 0.6, line: { color: "#ffffff", width: 1 } },
      hovertemplate: "Predicted %{x:,.3f}<br>Residual %{y:,.3f}<extra>" + name + "</extra>",
    }));
    const zeroLine = (xa, ya) => ({ type: "line", xref: xa + " domain", yref: ya, x0: 0, x1: 1, y0: 0, y1: 0,
      line: { color: INK_2, dash: "dash", width: 2 } });
    Plotly.react("m-resid", residTraces, baseLayout(420, {
      xaxis: axisStyle({ domain: [0, 0.47], title: t("Predicted " + lab) }),
      xaxis2: axisStyle({ domain: [0.53, 1], title: t("Predicted " + lab) }),
      yaxis: axisStyle({ title: t("Residual") }),
      yaxis2: axisStyle({ anchor: "x2", matches: "y", showticklabels: false }),
      shapes: [zeroLine("x", "y"), zeroLine("x2", "y2")],
      annotations: [subTitle("Training", 0.235), subTitle("Test", 0.765)],
    }), CONFIG);

    // Largest coefficients
    const names = r.coef_names.slice().reverse(), vals = r.coef_values.slice().reverse();
    Plotly.react("m-coef", [{
      type: "bar", orientation: "h", x: vals, y: names,
      marker: { color: vals.map((v) => (v >= 0 ? POS : NEG)), cornerradius: 4 },
      hovertemplate: "%{y}<br>coef = %{x:,.4g}<extra></extra>",
    }], baseLayout(Math.max(360, 26 * names.length + 120), {
      bargap: 0.25,
      title: { text: `Top ${names.length} by |coefficient|  (blue = positive, red = negative)`, font: { size: 14, color: INK_2 } },
      xaxis: axisStyle({ title: t("Coefficient") }),
      yaxis: axisStyle({ type: "category", tickfont: { size: 11, color: INK_2 } }),
    }), CONFIG);
  }

  // ---------- tabs ----------
  function showTab(name) {
    document.querySelectorAll(".tab").forEach((b) => {
      const on = b.dataset.tab === name;
      b.classList.toggle("tab--selected", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    $("tab-eda").hidden = name !== "eda";
    $("tab-reg").hidden = name !== "reg";
    // Plotly sizes charts from their container; resize after a hidden tab becomes visible
    window.requestAnimationFrame(() => {
      document.querySelectorAll(`#tab-${name} .js-plotly-plot`).forEach((g) => Plotly.Plots.resize(g));
    });
  }

  // ---------- init ----------
  async function init() {
    const [eda, models] = await Promise.all([
      fetch("data/eda.json").then((r) => r.json()),
      fetch("data/models.json").then((r) => r.json()),
    ]);
    D = eda.data; N = eda.n; M = models;
    $("subtitle").textContent = "EIA 2024 plant-level generation, fuel use and CO2 / SO2 / NOx emissions " +
      `(${N.toLocaleString()} plant / prime mover / fuel combinations).`;

    fFuel = MultiSelect($("f-fuel"), uniqueSorted("Aggregated Fuel Group"), updateEda);
    fPm = MultiSelect($("f-pm"), uniqueSorted("Prime Mover Name"), updateEda);
    fState = MultiSelect($("f-state"), uniqueSorted("State"), updateEda);

    const numOpts = NUMS.map((c) => [c, label(c)]);
    fillSelect("sc-y", numOpts.slice(1), PI);
    fillSelect("sc-color", CATS.map((c) => [c, c]), "Prime Mover Name");
    fillSelect("bar-y", numOpts, "Tons of CO2 Emissions");
    fillSelect("bar-x", CATS.map((c) => [c, c]), "Aggregated Fuel Group");
    fillSelect("m-target", TARGET_VARS.map((c) => [c, label(c)]), PI);
    fillSelect("m-model", Object.entries(M.models), "lasso");
    fillSelect("m-fs", Object.entries(M.feature_spaces), "normal");

    ["pi-zoom"].forEach((id) => $(id).addEventListener("change", () => piHist(filteredIdx())));
    ["sc-y", "sc-color", "sc-log"].forEach((id) => $(id).addEventListener("change", () => genScatter(filteredIdx())));
    ["bar-y", "bar-x"].forEach((id) => $(id).addEventListener("change", () => catBar(filteredIdx())));
    ["m-target", "m-model", "m-fs", "m-log"].forEach((id) => $(id).addEventListener("change", updateModel));
    document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));

    $("loading").hidden = true;
    $("tab-eda").hidden = false;
    updateEda();
    $("tab-reg").hidden = false;     // render once while visible so Plotly gets real widths
    updateModel();
    $("tab-reg").hidden = true;
  }

  init().catch((err) => {
    $("loading").textContent = "Could not load the data files. If you opened index.html directly from disk, " +
      "serve the folder instead (e.g. `python -m http.server` inside dashboard/static_site). Error: " + err;
  });
})();
