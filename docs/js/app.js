(() => {
  const D = window.SARAP_DATA;
  const LABEL_COLORS = {
    Domestic: "#2b8a3e",
    Mixed: "#d97706",
    Industrial: "#c92a2a",
    Unclear: "#6b7280",
  };

  let mapInstance = null;
  let markersLayer = null;
  let wqChart = null;
  let benchChart = null;

  const fmt = (v, dec = 2) => (v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toFixed(dec));
  const pct = (v) => (v === null || v === undefined ? "—" : `${(Number(v) * 100).toFixed(2)}%`);

  // ── Folder Tab Switching ─────────────────────────────────────────────────
  document.querySelectorAll(".folder-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".folder-tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const target = document.getElementById(`tab-${btn.dataset.tab}`);
      target.classList.add("active");
      if (btn.dataset.tab === "map") {
        initOrUpdateMap();
        setTimeout(() => mapInstance && mapInstance.invalidateSize(), 60);
      }
    });
  });

  // ── 1. Overview KPIs & Charts ────────────────────────────────────────────
  function renderOverview() {
    const bestReg24 = [...D.results_regularized].sort((a, b) => b.loso_acc - a.loso_acc)[0];
    const bestWater3c = D.results_2019_2025_3c.filter((r) => !r.feature_set.includes("OSM"))
      .sort((a, b) => b.temp_acc - a.temp_acc)[0];
    const bestOsm3c = D.results_2019_2025_3c.filter((r) => r.feature_set.includes("OSM"))
      .sort((a, b) => b.temp_acc - a.temp_acc)[0];
    const best2cLoso = [...D.results_2019_2025_2c].sort((a, b) => b.loso_acc - a.loso_acc)[0];

    const kpis = [
      {
        label: "Real Monitoring Dataset",
        value: `${D.water_quality.length} rows`,
        sub: `${D.stations.length} stations × 7 years (2019–2025)`,
      },
      {
        label: "Best 2024–25 LOSO (Set C)",
        value: pct(bestReg24.loso_acc),
        sub: `${bestReg24.model} | Macro-F1 ${fmt(bestReg24.loso_macro_f1, 4)}`,
      },
      {
        label: "Best Water-Only Temporal (3-Class)",
        value: pct(bestWater3c.temp_acc),
        sub: `${bestWater3c.model} (${bestWater3c.feature_set}) | MF1 ${fmt(bestWater3c.temp_macro_f1, 4)}`,
      },
      {
        label: "Best Water + OSM Temporal (3-Class)",
        value: pct(bestOsm3c.temp_acc),
        sub: `${bestOsm3c.model} (${bestOsm3c.feature_set}) | MF1 ${fmt(bestOsm3c.temp_macro_f1, 4)}`,
      },
      {
        label: "Best 2-Class Unseen-Station LOSO",
        value: pct(best2cLoso.loso_acc),
        sub: `${best2cLoso.model} (${best2cLoso.feature_set}) | MF1 ${fmt(best2cLoso.loso_macro_f1, 4)}`,
      },
    ];

    const grid = document.getElementById("overview-kpis");
    grid.innerHTML = kpis
      .map(
        (k) => `
      <div class="kpi-card">
        <div class="kpi-label">${k.label}</div>
        <div class="kpi-value">${k.value}</div>
        <div class="kpi-sub">${k.sub}</div>
      </div>`
      )
      .join("");

    // Label counts bar chart
    const counts = { Domestic: 0, Mixed: 0, Industrial: 0, Unclear: 0 };
    D.stations.forEach((s) => {
      counts[s.final_label] = (counts[s.final_label] || 0) + 1;
    });
    new Chart(document.getElementById("chart-label-counts"), {
      type: "bar",
      data: {
        labels: Object.keys(counts),
        datasets: [
          {
            label: "Stations",
            data: Object.values(counts),
            backgroundColor: Object.keys(counts).map((k) => LABEL_COLORS[k]),
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: { y: { beginAtZero: true, ticks: { stepSize: 2 } } },
      },
    });

    // Overview models comparison (RF_reg, XGB_reg, CB_reg on W7, W10, W7+OSM)
    const suites = ["W7", "W10", "W7+OSM"];
    const models = ["RF_reg", "XGB_reg", "CB_reg"];
    const colors = { RF_reg: "#1d5fa8", XGB_reg: "#d97706", CB_reg: "#2b8a3e" };
    new Chart(document.getElementById("chart-overview-models"), {
      type: "bar",
      data: {
        labels: suites,
        datasets: models.map((m) => ({
          label: m,
          backgroundColor: colors[m],
          data: suites.map((fs) => {
            const row = D.results_2019_2025_3c.find((r) => r.model === m && r.feature_set === fs);
            return row ? row.temp_acc : 0;
          }),
        })),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { beginAtZero: true, max: 1.0 } },
      },
    });
  }

  // ── 2. Station Map & Table ───────────────────────────────────────────────
  function initOrUpdateMap() {
    const filter = document.getElementById("map-label-filter").value;
    const filtered = D.stations.filter((s) => filter === "ALL" || s.final_label === filter);

    if (!mapInstance && typeof L !== "undefined") {
      mapInstance = L.map("station-map").setView([13.632, 123.225], 13);
      L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
        attribution: "&copy; OpenStreetMap contributors",
      }).addTo(mapInstance);
      markersLayer = L.layerGroup().addTo(mapInstance);
    }

    if (markersLayer) {
      markersLayer.clearLayers();
      filtered.forEach((s) => {
        const w25 = D.water_quality.find((w) => w.Year === 2025 && w.Station === s.Station) || {};
        const color = LABEL_COLORS[s.final_label] || "#333";
        L.circleMarker([s.Latitude_Dec, s.Longitude_Dec], {
          radius: 8,
          fillColor: color,
          color: "#ffffff",
          weight: 2,
          fillOpacity: 0.92,
        })
          .bindPopup(
            `<strong>Station ${s.Station}: ${s.Location}</strong><br/>` +
              `Barangay: ${s.Barangay}<br/>` +
              `Audited Label: <b>${s.final_label}</b> (${s.label_status})<br/>` +
              `River dist: ${fmt(s.dist_to_river_m, 1)} m | Road dist: ${fmt(s.dist_road_m, 1)} m<br/>` +
              `2025: DO=${fmt(w25.DO_mgL, 1)}, BOD=${fmt(w25.BOD_mgL, 1)}, Chl=${fmt(w25.Chloride_mgL, 0)}`
          )
          .addTo(markersLayer);
      });
    }

    const tbody = document.querySelector("#station-table tbody");
    tbody.innerHTML = filtered
      .map((s) => {
        const w25 = D.water_quality.find((w) => w.Year === 2025 && w.Station === s.Station) || {};
        return `
        <tr>
          <td>${s.Station}</td>
          <td>${s.Location}</td>
          <td>${s.Barangay}</td>
          <td><span class="badge badge-${s.final_label}">${s.final_label}</span></td>
          <td>${s.label_status}</td>
          <td>${fmt(s.dist_to_river_m, 1)}</td>
          <td>${fmt(s.dist_road_m, 1)}</td>
          <td>${fmt(w25.DO_mgL, 1)} / ${fmt(w25.BOD_mgL, 1)}</td>
        </tr>`;
      })
      .join("");
  }

  document.getElementById("map-label-filter").addEventListener("change", initOrUpdateMap);

  // ── 3. Water Quality Explorer ────────────────────────────────────────────
  function initWqControls() {
    const stSelect = document.getElementById("wq-station-select");
    D.stations.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = String(s.Station);
      opt.textContent = `Station ${s.Station} — ${s.Barangay} (${s.final_label})`;
      stSelect.appendChild(opt);
    });
    ["wq-year-select", "wq-param-select", "wq-station-select"].forEach((id) => {
      document.getElementById(id).addEventListener("change", renderWaterQuality);
    });
    renderWaterQuality();
  }

  function renderWaterQuality() {
    const yearVal = document.getElementById("wq-year-select").value;
    const param = document.getElementById("wq-param-select").value;
    const stVal = document.getElementById("wq-station-select").value;
    const labelMap = Object.fromEntries(D.stations.map((s) => [s.Station, s.final_label]));

    let rows = D.water_quality.filter((r) => {
      const yOk = yearVal === "ALL" || r.Year === Number(yearVal);
      const sOk = stVal === "ALL" || r.Station === Number(stVal);
      return yOk && sOk;
    });

    // Chart logic: if single station selected, show 2019-2025 trend; else show selected year across 22 stations
    let chartLabels, chartValues, chartColors, chartType, title;
    if (stVal !== "ALL") {
      const trend = D.water_quality.filter((r) => r.Station === Number(stVal)).sort((a, b) => a.Year - b.Year);
      chartLabels = trend.map((r) => r.Year);
      chartValues = trend.map((r) => r[param]);
      chartColors = LABEL_COLORS[labelMap[Number(stVal)]];
      chartType = "line";
      title = `Station ${stVal} (${labelMap[Number(stVal)]}) — ${param} (2019–2025)`;
    } else {
      const yr = yearVal === "ALL" ? 2025 : Number(yearVal);
      const slice = D.water_quality.filter((r) => r.Year === yr).sort((a, b) => a.Station - b.Station);
      chartLabels = slice.map((r) => `St ${r.Station}`);
      chartValues = slice.map((r) => r[param]);
      chartColors = slice.map((r) => LABEL_COLORS[labelMap[r.Station]]);
      chartType = "bar";
      title = `${param} Across All 22 Stations (${yr})`;
    }

    document.getElementById("wq-chart-title").textContent = title;
    if (wqChart) wqChart.destroy();
    wqChart = new Chart(document.getElementById("chart-wq"), {
      type: chartType,
      data: {
        labels: chartLabels,
        datasets: [
          {
            label: param,
            data: chartValues,
            backgroundColor: chartColors,
            borderColor: typeof chartColors === "string" ? chartColors : "#1d5fa8",
            tension: 0.25,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
      },
    });

    const tbody = document.querySelector("#wq-table tbody");
    tbody.innerHTML = rows
      .map((r) => {
        const lbl = labelMap[r.Station] || "Unclear";
        return `
        <tr>
          <td>${r.Year}</td>
          <td>${r.Station}</td>
          <td>${r.Barangay}</td>
          <td><span class="badge badge-${lbl}">${lbl}</span></td>
          <td>${fmt(r.pH, 2)}</td>
          <td>${fmt(r.Temp_C, 2)}</td>
          <td>${fmt(r.DO_mgL, 2)}</td>
          <td>${fmt(r.BOD_mgL, 2)}</td>
          <td>${fmt(r.TSS_mgL, 1)}</td>
          <td>${fmt(r.Oil_Grease_mgL, 2)}</td>
          <td>${fmt(r.Phosphate_mgL, 3)}</td>
          <td>${fmt(r.Nitrate_mgL, 2)}</td>
          <td>${fmt(r.Chloride_mgL, 1)}</td>
          <td>${fmt(r.Color_TCU, 1)}</td>
        </tr>`;
      })
      .join("");
  }

  // ── 4. Model Benchmarks (Strictly No Hybrid Models) ──────────────────────
  function renderBenchmarks() {
    const suite = document.getElementById("bench-suite-select").value;
    let rows = [];
    let metricAcc = "loso_acc";
    let metricF1 = "loso_macro_f1";
    let title = "";

    if (suite === "2019_2025_3c") {
      rows = D.results_2019_2025_3c;
      metricAcc = "temp_acc";
      metricF1 = "temp_macro_f1";
      title = "2019–2025 3-Class Temporal (Train ≤2023 → Test 2024–25) | Baseline 60.0%";
    } else if (suite === "2019_2025_2c") {
      rows = D.results_2019_2025_2c;
      metricAcc = "loso_acc";
      metricF1 = "loso_macro_f1";
      title = "2019–2025 2-Class Companion (Unseen-Station LOSO) | Baseline 60.0%";
    } else if (suite === "2024_2025_reg") {
      rows = D.results_regularized;
      title = "2024–2025 Small-N Regularized + Set C (LOSO) | Baseline 52.38%";
    } else {
      rows = D.results_baseline;
      title = "2024–2025 Untuned Baseline Set A / B (LOSO) | Baseline 50.0%–52.38%";
    }

    document.getElementById("bench-chart-title").textContent = title;
    if (benchChart) benchChart.destroy();
    benchChart = new Chart(document.getElementById("chart-bench"), {
      type: "bar",
      data: {
        labels: rows.map((r) => `${r.model} (${r.feature_set})`),
        datasets: [
          { label: "Accuracy", data: rows.map((r) => r[metricAcc]), backgroundColor: "#1d5fa8" },
          { label: "Macro-F1", data: rows.map((r) => r[metricF1]), backgroundColor: "#2b8a3e" },
          { label: "Permutation Null", data: rows.map((r) => r.perm_mean_acc), backgroundColor: "#9ca3af" },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { beginAtZero: true, max: 1.0 } },
      },
    });

    const cols = Object.keys(rows[0] || {});
    document.querySelector("#bench-table thead").innerHTML =
      `<tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr>`;
    document.querySelector("#bench-table tbody").innerHTML = rows
      .map((r) => `<tr>${cols.map((c) => `<td>${r[c] === null ? "—" : r[c]}</td>`).join("")}</tr>`)
      .join("");
  }

  document.getElementById("bench-suite-select").addEventListener("change", renderBenchmarks);

  // Boot
  renderOverview();
  initOrUpdateMap();
  initWqControls();
  renderBenchmarks();
})();
