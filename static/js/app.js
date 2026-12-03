/* SUPERPREDICT AI — Frontend Interaction, API Integration & Charts */

(() => {
  "use strict";

  const LN2_TEMP_K = 77.0;

  let tcChartInstance = null;
  let maeChartInstance = null;
  let r2ChartInstance = null;

  // DOM Elements
  const navToggle = document.getElementById("navToggle");
  const navLinks = document.getElementById("navLinks");
  const startPredictionBtn = document.getElementById("startPredictionBtn");

  const modelStatusDot = document.getElementById("modelStatusDot");
  const modelStatusText = document.getElementById("modelStatusText");

  const tabFormula = document.getElementById("tabFormula");
  const tabCif = document.getElementById("tabCif");
  const panelFormula = document.getElementById("panelFormula");
  const panelCif = document.getElementById("panelCif");

  const predictForm = document.getElementById("predictForm");
  const formulaInput = document.getElementById("formulaInput");
  const experimentalTcInput = document.getElementById("experimentalTcInput");
  const predictBtn = document.getElementById("predictBtn");
  const predictSpinner = document.getElementById("predictSpinner");
  const clearBtn = document.getElementById("clearBtn");
  const formulaErrorBox = document.getElementById("formulaErrorBox");
  const formulaLoadingBox = document.getElementById("formulaLoadingBox");

  const cifForm = document.getElementById("cifForm");
  const cifFileInput = document.getElementById("cifFileInput");
  const cifFileName = document.getElementById("cifFileName");
  const cifTextarea = document.getElementById("cifTextarea");
  const cifExperimentalTcInput = document.getElementById("cifExperimentalTcInput");
  const predictCifBtn = document.getElementById("predictCifBtn");
  const cifSpinner = document.getElementById("cifSpinner");
  const clearCifBtn = document.getElementById("clearCifBtn");
  const cifErrorBox = document.getElementById("cifErrorBox");
  const cifLoadingBox = document.getElementById("cifLoadingBox");

  const resultsSection = document.getElementById("resultsSection");
  const resFormulaBadge = document.getElementById("resFormulaBadge");
  const resTcKelvin = document.getElementById("resTcKelvin");
  const resTcCelsius = document.getElementById("resTcCelsius");
  const resLn2Status = document.getElementById("resLn2Status");
  const resLn2Detail = document.getElementById("resLn2Detail");
  const resModelUsed = document.getElementById("resModelUsed");
  const resPredType = document.getElementById("resPredType");
  const resUncertaintyVal = document.getElementById("resUncertaintyVal");
  const resUncertaintyNote = document.getElementById("resUncertaintyNote");
  const resReducedFormula = document.getElementById("resReducedFormula");
  const resElementsGrid = document.getElementById("resElementsGrid");
  const resCrystalMeta = document.getElementById("resCrystalMeta");
  const resLn2Explanation = document.getElementById("resLn2Explanation");
  const resShortInterpretation = document.getElementById("resShortInterpretation");
  const analysisGrid = document.getElementById("analysisGrid");

  const resErrorBand = document.getElementById("resErrorBand");
  const expMetricsGrid = document.getElementById("expMetricsGrid");
  const resExpTc = document.getElementById("resExpTc");
  const resExpTcSub = document.getElementById("resExpTcSub");
  const resAbsError = document.getElementById("resAbsError");
  const resSignedError = document.getElementById("resSignedError");
  const resErrorPct = document.getElementById("resErrorPct");
  const resErrorNote = document.getElementById("resErrorNote");
  const resAccuracyPct = document.getElementById("resAccuracyPct");
  const resExpRange = document.getElementById("resExpRange");
  const expUnavailableNote = document.getElementById("expUnavailableNote");

  // Mobile Nav Toggle
  if (navToggle && navLinks) {
    navToggle.addEventListener("click", () => {
      const isOpen = navLinks.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", String(isOpen));
    });
    navLinks.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => {
        navLinks.classList.remove("open");
        navToggle.setAttribute("aria-expanded", "false");
      });
    });
  }

  // Start Prediction CTA
  if (startPredictionBtn) {
    startPredictionBtn.addEventListener("click", () => {
      activateTab("formula");
      const predictEl = document.getElementById("predict");
      if (predictEl) {
        predictEl.scrollIntoView({ behavior: "smooth", block: "start" });
      }
      setTimeout(() => formulaInput?.focus(), 350);
    });
  }

  // Tabs
  function activateTab(mode) {
    const isFormula = mode === "formula";
    tabFormula.classList.toggle("active", isFormula);
    tabFormula.setAttribute("aria-selected", String(isFormula));
    tabCif.classList.toggle("active", !isFormula);
    tabCif.setAttribute("aria-selected", String(!isFormula));
    panelFormula.classList.toggle("hidden", !isFormula);
    panelCif.classList.toggle("hidden", isFormula);
  }

  tabFormula?.addEventListener("click", () => activateTab("formula"));
  tabCif?.addEventListener("click", () => activateTab("cif"));

  // Example Formula Chips
  document.querySelectorAll(".example-chip[data-formula]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const f = btn.getAttribute("data-formula") || "";
      formulaInput.value = f;
      hideError(formulaErrorBox);
      formulaInput.focus();
    });
  });

  // Clear Formula Input
  clearBtn?.addEventListener("click", () => {
    formulaInput.value = "";
    if (experimentalTcInput) experimentalTcInput.value = "";
    hideError(formulaErrorBox);
    resultsSection.classList.add("hidden");
    formulaInput.focus();
  });

  // Sample CIF Buttons
  document.querySelectorAll(".cif-sample-btn[data-sample]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const sample = btn.getAttribute("data-sample");
      hideError(cifErrorBox);
      try {
        const resp = await fetch(`/sample-cifs/${encodeURIComponent(sample)}`);
        const data = await resp.json();
        if (!resp.ok) {
          showError(cifErrorBox, data.error || "Could not load sample CIF file.");
          return;
        }
        cifTextarea.value = data.cif_content || "";
        cifFileName.textContent = `Loaded sample: ${data.name}.cif (from NIST JARVIS-SuperconDB)`;
      } catch (err) {
        showError(cifErrorBox, "Network error while loading sample CIF.");
      }
    });
  });

  // Local CIF Upload
  cifFileInput?.addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    cifFileName.textContent = `Selected file: ${file.name}`;
    const reader = new FileReader();
    reader.onload = () => {
      cifTextarea.value = String(reader.result || "");
      hideError(cifErrorBox);
    };
    reader.readAsText(file);
  });

  clearCifBtn?.addEventListener("click", () => {
    cifTextarea.value = "";
    cifFileInput.value = "";
    if (cifExperimentalTcInput) cifExperimentalTcInput.value = "";
    cifFileName.textContent = "No file selected — upload a .cif or paste CIF text below";
    hideError(cifErrorBox);
    resultsSection.classList.add("hidden");
  });

  function showError(el, msg) {
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  function hideError(el) {
    el.textContent = "";
    el.classList.add("hidden");
  }

  function setFormulaLoading(loading) {
    predictBtn.disabled = loading;
    predictSpinner.classList.toggle("hidden", !loading);
    formulaLoadingBox.classList.toggle("hidden", !loading);
  }

  function setCifLoading(loading) {
    predictCifBtn.disabled = loading;
    cifSpinner.classList.toggle("hidden", !loading);
    cifLoadingBox.classList.toggle("hidden", !loading);
  }

  // Formula Prediction Submission
  predictForm?.addEventListener("submit", async (e) => {
    e.preventDefault();
    hideError(formulaErrorBox);

    const formula = formulaInput.value.trim();
    if (!formula) {
      showError(formulaErrorBox, "Please enter a chemical formula (for example, MgB2, YBa2Cu3O7, or Nb3Sn).");
      formulaInput.focus();
      return;
    }

    const rawExp = experimentalTcInput ? experimentalTcInput.value.trim() : "";
    const reqBody = { formula };
    if (rawExp !== "") {
      reqBody.experimental_tc_kelvin = rawExp;
    }

    setFormulaLoading(true);
    try {
      const resp = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(reqBody),
      });
      const data = await resp.json().catch(() => null);

      if (!resp.ok || !data || data.prediction_status !== "success") {
        const msg = data?.error || `Prediction request failed (HTTP ${resp.status}).`;
        showError(formulaErrorBox, msg);
        return;
      }

      renderPredictionResult(data);
    } catch (err) {
      showError(
        formulaErrorBox,
        "Unable to reach the SuperPredict AI backend server. Ensure the Flask service is running and try again."
      );
    } finally {
      setFormulaLoading(false);
    }
  });

  // CIF Prediction Submission
  cifForm?.addEventListener("submit", async (e) => {
    e.preventDefault();
    hideError(cifErrorBox);

    const cifContent = cifTextarea.value.trim();
    if (!cifContent) {
      showError(cifErrorBox, "Please upload a .cif file, load a sample CIF, or paste CIF crystal structure text.");
      return;
    }

    const rawCifExp = cifExperimentalTcInput ? cifExperimentalTcInput.value.trim() : "";
    const reqBody = { cif_content: cifContent };
    if (rawCifExp !== "") {
      reqBody.experimental_tc_kelvin = rawCifExp;
    }

    setCifLoading(true);
    try {
      const resp = await fetch("/predict-cif", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(reqBody),
      });
      const data = await resp.json().catch(() => null);

      if (!resp.ok || !data || data.prediction_status !== "success") {
        const msg = data?.error || `CIF prediction request failed (HTTP ${resp.status}).`;
        showError(cifErrorBox, msg);
        return;
      }

      renderPredictionResult(data);
    } catch (err) {
      showError(
        cifErrorBox,
        "Unable to reach the SuperPredict AI backend server for CGCNN prediction."
      );
    } finally {
      setCifLoading(false);
    }
  });

  function renderPredictionResult(data) {
    resultsSection.classList.remove("hidden");

    const tcK = Number(data.predicted_tc_kelvin);
    const tcC = Number(data.predicted_tc_celsius);
    const analysis = data.scientific_analysis || {};
    const aboveLn2 = Boolean(analysis.above_liquid_nitrogen_77k);

    resFormulaBadge.textContent = data.chemical_formula || "--";
    resTcKelvin.textContent = `${tcK.toFixed(2)} K`;
    resTcCelsius.textContent = `${tcC.toFixed(2)} °C`;

    resLn2Status.textContent = aboveLn2 ? "Above 77 K (HTS Regime)" : "Below 77 K (Cryogenic)";
    resLn2Status.className = `kpi-badge ${aboveLn2 ? "above" : "below"}`;
    resLn2Detail.textContent = analysis.detailed_analysis?.liquid_nitrogen_comparison || "";

    resModelUsed.textContent = data.model_used || "--";
    resPredType.textContent = data.prediction_type || "Computational ML Estimate";

    // Uncertainty (only when supported by the model)
    const unc = data.uncertainty;
    if (unc && unc.supported) {
      resUncertaintyVal.textContent = `± ${Number(unc.half_width_kelvin).toFixed(2)} K`;
      resUncertaintyNote.textContent = `${unc.confidence_level}: [${unc.lower_bound_kelvin} K, ${unc.upper_bound_kelvin} K]`;
    } else {
      resUncertaintyVal.textContent = "Not Provided";
      resUncertaintyNote.textContent = unc?.reason || "Uncertainty estimation not supported for this model configuration.";
    }

    // Identified Elements
    resReducedFormula.textContent = data.reduced_formula || data.chemical_formula;
    resElementsGrid.innerHTML = "";
    (data.identified_elements || []).forEach((el) => {
      const tile = document.createElement("div");
      tile.className = "element-tile";
      tile.innerHTML = `
        <div class="element-top">
          <span class="el-sym">${escapeHtml(el.symbol)}</span>
          <span class="el-z">Z = ${el.atomic_number}</span>
        </div>
        <div class="el-name">${escapeHtml(el.name)}</div>
        <div class="el-meta">Stoich: ${el.stoichiometry} (${(el.atomic_fraction * 100).toFixed(1)} at.%)</div>
      `;
      resElementsGrid.appendChild(tile);
    });

    // Optional Crystal Metadata (for CGCNN CIF mode)
    if (data.crystal_info) {
      const ci = data.crystal_info;
      resCrystalMeta.classList.remove("hidden");
      resCrystalMeta.innerHTML = `
        <strong>3D Crystal Graph Metadata:</strong> Space group <code>${escapeHtml(ci.spacegroup)}</code> ·
        ${ci.num_sites} atomic sites · ${ci.num_edges} graph edges ·
        Lattice: a=${ci.lattice_a_angstrom} Å, b=${ci.lattice_b_angstrom} Å, c=${ci.lattice_c_angstrom} Å
      `;
    } else {
      resCrystalMeta.classList.add("hidden");
      resCrystalMeta.innerHTML = "";
    }

    resShortInterpretation.textContent = data.scientific_interpretation || "";
    resLn2Explanation.textContent =
      aboveLn2
        ? `Predicted Tc (${tcK.toFixed(2)} K) exceeds the 77.0 K (-196.15 °C) boiling point of liquid nitrogen by ${(tcK - LN2_TEMP_K).toFixed(2)} K, placing it in the liquid-nitrogen-accessible regime.`
        : `Predicted Tc (${tcK.toFixed(2)} K) is ${(LN2_TEMP_K - tcK).toFixed(2)} K below the 77.0 K (-196.15 °C) liquid nitrogen boiling point, indicating cryogenic cooling below 77 K would be needed.`;

    renderExperimentalComparison(data.experimental_comparison);
    renderTemperatureChart(data.chemical_formula, tcK, data.experimental_comparison);
    renderScientificAnalysis(analysis.detailed_analysis || {});

    resultsSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function renderExperimentalComparison(exp) {
    if (!exp || !exp.available) {
      expMetricsGrid.classList.add("hidden");
      expUnavailableNote.classList.remove("hidden");
      expUnavailableNote.textContent =
        exp?.reason ||
        "No recorded experimental Tc found in the SuperCon database for this composition. Enter a known experimental Tc (K) above to calculate error percentage.";
      resErrorBand.textContent = "Experimental Reference Unavailable";
      resErrorBand.className = "error-band-badge";
      return;
    }

    expMetricsGrid.classList.remove("hidden");
    expUnavailableNote.classList.add("hidden");

    const expK = Number(exp.experimental_tc_kelvin);
    const expC = Number(exp.experimental_tc_celsius);
    const absErr = Number(exp.abs_error_kelvin);
    const signedErr = Number(exp.signed_error_kelvin);
    const signedStr = signedErr >= 0 ? `+${signedErr.toFixed(2)} K` : `${signedErr.toFixed(2)} K`;

    resExpTc.textContent = `${expK.toFixed(2)} K`;
    const dbCount = exp.database_record?.record_count
      ? ` · n=${exp.database_record.record_count}`
      : "";
    resExpTcSub.textContent = `${expC.toFixed(2)} °C · ${exp.source}${dbCount}`;

    resAbsError.textContent = `${absErr.toFixed(2)} K`;
    resSignedError.textContent = `Signed Error (Pred − Exp): ${signedStr}`;

    if (exp.error_percentage !== null && exp.error_percentage !== undefined) {
      resErrorPct.textContent = `${Number(exp.error_percentage).toFixed(2)}%`;
      resAccuracyPct.textContent = `${Number(exp.accuracy_percentage).toFixed(2)}%`;
    } else {
      resErrorPct.textContent = "N/A";
      resAccuracyPct.textContent = "N/A";
    }
    resErrorNote.textContent = exp.percentage_note || "|Predicted − Experimental| / Experimental × 100%";

    if (exp.database_record) {
      const rec = exp.database_record;
      resExpRange.textContent = `SuperCon range: ${Number(rec.min_tc_kelvin).toFixed(2)}–${Number(rec.max_tc_kelvin).toFixed(2)} K (median ${Number(rec.median_tc_kelvin).toFixed(2)} K)`;
    } else {
      resExpRange.textContent = "Compared against user-entered experimental Tc";
    }

    resErrorBand.textContent = exp.error_band || "Compared";
    const lvl = exp.error_band_level ? ` ${exp.error_band_level}` : "";
    resErrorBand.className = `error-band-badge${lvl}`;
  }

  function renderTemperatureChart(formula, predictedTc, expComparison) {
    const canvas = document.getElementById("tcComparisonChart");
    if (!canvas || typeof Chart === "undefined") return;

    if (tcChartInstance) {
      tcChartInstance.destroy();
    }

    const labels = [
      "Liquid Helium (4.2 K)",
      `Predicted: ${formula}`,
    ];
    const values = [4.2, predictedTc];
    const colors = [
      "#94A3B8",
      predictedTc >= 77.0 ? "#059669" : "#0EA5E9",
    ];

    if (expComparison && expComparison.available) {
      labels.push(`Experimental: ${formula}`);
      values.push(Number(expComparison.experimental_tc_kelvin));
      colors.push("#1D4ED8");
    }

    labels.push("Liquid Nitrogen Ref (77.0 K)", "YBCO Exp. Ref (~92 K)");
    values.push(77.0, 92.0);
    colors.push("#0A192F", "#64748B");

    tcChartInstance = new Chart(canvas, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "Temperature (K)",
            data: values,
            backgroundColor: colors,
            borderRadius: 6,
            barThickness: 28,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.parsed.x.toFixed(2)} K (${(ctx.parsed.x - 273.15).toFixed(2)} °C)`,
            },
          },
        },
        scales: {
          x: {
            beginAtZero: true,
            title: { display: true, text: "Temperature (Kelvin)" },
            grid: { color: "#E2E8F0" },
          },
          y: {
            grid: { display: false },
          },
        },
      },
    });
  }

  function renderScientificAnalysis(details) {
    const cards = [
      { title: "1. What Predicted Tc Means", body: details.meaning_of_tc },
      { title: "2. 77 K Liquid Nitrogen Threshold", body: details.liquid_nitrogen_comparison },
      { title: "3. Scientific Interest of Material", body: details.scientific_interest },
      { title: "4. Machine Learning Contribution", body: details.ml_contribution },
      { title: "5. Chemical Descriptors Considered", body: details.descriptors_considered },
      { title: "6. Limitations & Experimental Requirement", body: details.limitations_and_validation },
    ];

    analysisGrid.innerHTML = "";
    cards.forEach((c) => {
      const card = document.createElement("article");
      card.className = "analysis-card";
      card.innerHTML = `<h4>${escapeHtml(c.title)}</h4><p>${escapeHtml(c.body || "--")}</p>`;
      analysisGrid.appendChild(card);
    });
  }

  // Load Health & Model Performance on Page Load
  async function loadHealthAndPerformance() {
    try {
      const healthResp = await fetch("/health");
      if (healthResp.ok) {
        const h = await healthResp.json();
        const xgbOk = h?.models?.xgboost_formula === "ready";
        const cgcnnOk = h?.models?.cgcnn_cif === "ready";
        if (xgbOk) {
          modelStatusDot.style.background = "#059669";
          modelStatusText.textContent = cgcnnOk
            ? "XGBoost & CGCNN Models Loaded · Open Access (No Login)"
            : "XGBoost Formula Model Loaded · Open Access (No Login)";
        } else {
          modelStatusDot.style.background = "#dc2626";
          modelStatusText.textContent = "Trained Model Unavailable · Check Backend Artifacts";
        }
      }
    } catch {
      modelStatusDot.style.background = "#d97706";
      modelStatusText.textContent = "Backend Status Unknown";
    }

    try {
      const perfResp = await fetch("/model-performance");
      if (!perfResp.ok) return;
      const perf = await perfResp.json();
      renderModelPerformance(perf);
    } catch {
      // Leave default table fallback visible
    }
  }

  function renderModelPerformance(perf) {
    const reported = perf.project_reported_benchmark;
    const reproduced = perf.reproduced_deployed_evaluation;

    if (reported?.models) {
      const tbody = document.getElementById("reportedBenchmarkBody");
      tbody.innerHTML = reported.models
        .map(
          (m) => `
          <tr class="${m.name === reported.best_model ? "row-highlight" : ""}">
            <td><strong>${escapeHtml(m.name)}</strong></td>
            <td>${escapeHtml(m.input_type)}</td>
            <td>${m.mae_k} K</td>
            <td>${m.r2}</td>
          </tr>`
        )
        .join("");
      const bestExp = document.getElementById("reportedBestExplanation");
      if (bestExp && reported.best_explanation) {
        bestExp.textContent = reported.best_explanation;
      }
    }

    if (reproduced?.models) {
      const m = reproduced.models;
      const rows = [];
      if (m.random_forest) rows.push({ label: "Random Forest (SuperCon)", ...m.random_forest });
      if (m.xgboost) rows.push({ label: "XGBoost (Deployed Primary)", ...m.xgboost });
      if (m.cgcnn) rows.push({ label: "CGCNN (JARVIS 3D CIF)", ...m.cgcnn });

      const repBody = document.getElementById("reproducedMetricsBody");
      repBody.innerHTML = rows
        .map(
          (r) => `
          <tr class="${r.label.includes("XGBoost") ? "row-highlight" : ""}">
            <td><strong>${escapeHtml(r.label)}</strong></td>
            <td>${r.mae_k} K</td>
            <td>${r.rmse_k} K</td>
            <td>${r.r2}</td>
          </tr>`
        )
        .join("");

      const ds = reproduced.dataset;
      if (ds) {
        const metaDiv = document.getElementById("datasetValidationMeta");
        metaDiv.innerHTML = `
          <ul>
            <li><strong>Formula Dataset:</strong> ${escapeHtml(ds.formula_dataset)} (${ds.unique_reduced_compositions.toLocaleString()} unique reduced compositions from ${ds.raw_records.toLocaleString()} raw rows)</li>
            <li><strong>Split Protocol:</strong> ${escapeHtml(ds.split_protocol)} (Train+Cal: ${ds.train_records.toLocaleString()}, Held-Out Test: ${ds.test_records.toLocaleString()})</li>
            <li><strong>Pipeline:</strong> ${escapeHtml(ds.preprocessing)}</li>
          </ul>
        `;
      }

      renderPerformanceCharts(reported, reproduced);
    }
  }

  function renderPerformanceCharts(reported, reproduced) {
    if (typeof Chart === "undefined") return;

    const labels = ["Random Forest", "XGBoost", "CGCNN"];
    const repReported = reported?.models || [];
    const repMae = [
      repReported.find((x) => x.name === "Random Forest")?.mae_k ?? 11.4,
      repReported.find((x) => x.name === "XGBoost")?.mae_k ?? 9.2,
      repReported.find((x) => x.name === "CGCNN")?.mae_k ?? 7.4,
    ];
    const repR2 = [
      repReported.find((x) => x.name === "Random Forest")?.r2 ?? 0.81,
      repReported.find((x) => x.name === "XGBoost")?.r2 ?? 0.88,
      repReported.find((x) => x.name === "CGCNN")?.r2 ?? 0.91,
    ];

    const localModels = reproduced?.models || {};
    const localMae = [
      localModels.random_forest?.mae_k ?? null,
      localModels.xgboost?.mae_k ?? null,
      localModels.cgcnn?.mae_k ?? null,
    ];
    const localR2 = [
      localModels.random_forest?.r2 ?? null,
      localModels.xgboost?.r2 ?? null,
      localModels.cgcnn?.r2 ?? null,
    ];

    const maeCanvas = document.getElementById("maeChart");
    const r2Canvas = document.getElementById("r2Chart");

    if (maeCanvas) {
      if (maeChartInstance) maeChartInstance.destroy();
      maeChartInstance = new Chart(maeCanvas, {
        type: "bar",
        data: {
          labels,
          datasets: [
            {
              label: "Project-Reported Benchmark MAE (K)",
              data: repMae,
              backgroundColor: "#0A192F",
              borderRadius: 6,
            },
            {
              label: "Locally Reproduced Test MAE (K)",
              data: localMae,
              backgroundColor: "#38BDF8",
              borderRadius: 6,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: { beginAtZero: true, title: { display: true, text: "MAE (Kelvin)" } },
          },
        },
      });
    }

    if (r2Canvas) {
      if (r2ChartInstance) r2ChartInstance.destroy();
      r2ChartInstance = new Chart(r2Canvas, {
        type: "bar",
        data: {
          labels,
          datasets: [
            {
              label: "Project-Reported Benchmark R²",
              data: repR2,
              backgroundColor: "#0A192F",
              borderRadius: 6,
            },
            {
              label: "Locally Reproduced Test R²",
              data: localR2,
              backgroundColor: "#0EA5E9",
              borderRadius: 6,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: { suggestedMin: 0, max: 1.0, title: { display: true, text: "R² Score" } },
          },
        },
      });
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  loadHealthAndPerformance();
})();
