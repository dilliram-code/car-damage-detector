/**
 * AutoDamage AI • Frontend Application Logic
 * Production-ready Glassmorphic Car Damage Detection System
 */

document.addEventListener("DOMContentLoaded", () => {
  // --- Global Application State ---
  const state = {
    theme: localStorage.getItem("autodamage_theme") || "dark",
    currentResult: null,
    currentView: "heatmap", // 'heatmap', 'boxes', 'split', 'original'
    history: JSON.parse(localStorage.getItem("autodamage_history") || "[]"),
    multiFiles: {
      front: null,
      rear: null,
      side_left: null,
      side_right: null
    },
    webcamStream: null,
    laborRate: 95,
    deductible: 500
  };

  // --- DOM Elements ---
  const htmlEl = document.documentElement;
  const themeToggleBtn = document.getElementById("theme-toggle");
  const navTabs = document.querySelectorAll(".nav-tab");
  const tabPanes = document.querySelectorAll(".tab-pane");

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const btnBrowse = document.getElementById("btn-browse");
  const btnOpenCamera = document.getElementById("btn-open-camera");
  const btnNewScan = document.getElementById("btn-new-scan");
  const btnRetest = document.getElementById("btn-retest");

  const uploadWrapper = document.getElementById("upload-wrapper");
  const processingOverlay = document.getElementById("processing-overlay");
  const processingStatusText = document.getElementById("processing-status-text");
  const resultsDashboard = document.getElementById("results-dashboard");

  const samplesGrid = document.getElementById("samples-grid");

  // Visualizer DOM
  const viewTabs = document.querySelectorAll(".view-tab");
  const mainDisplayImg = document.getElementById("main-display-img");
  const singleViewWrap = document.getElementById("single-view-wrap");
  const splitViewWrap = document.getElementById("split-view-wrap");
  const splitUnderImg = document.getElementById("split-under-img");
  const splitOverImg = document.getElementById("split-over-img");
  const splitOverlayContainer = document.getElementById("split-overlay-container");
  const splitHandle = document.getElementById("split-handle");
  const opacitySlider = document.getElementById("heatmap-opacity-slider");
  const opacityVal = document.getElementById("opacity-val");

  const btnFullscreenImg = document.getElementById("btn-fullscreen-img");
  const btnDownloadImg = document.getElementById("btn-download-img");

  // Diagnostics DOM
  const resInspectionId = document.getElementById("res-inspection-id");
  const resTimestamp = document.getElementById("res-timestamp");
  const resHeadlineText = document.getElementById("res-headline-text");
  const resStatusPill = document.getElementById("res-status-pill");
  const resConfidenceValue = document.getElementById("res-confidence-value");

  const gaugeCircle = document.getElementById("gauge-circle");
  const gaugeScoreValue = document.getElementById("gauge-score-value");
  const severityLevelBadge = document.getElementById("severity-level-badge");
  const severityLevelText = document.getElementById("severity-level-text");
  const severityTitle = document.getElementById("severity-title");
  const severityDesc = document.getElementById("severity-desc");
  const driveabilityPill = document.getElementById("driveability-pill");
  const driveabilityText = document.getElementById("driveability-text");

  const specZone = document.getElementById("spec-zone");
  const specCondition = document.getElementById("spec-condition");
  const specLatency = document.getElementById("spec-latency");
  const boxCountText = document.getElementById("box-count-text");
  const aspectRatioText = document.getElementById("aspect-ratio-text");

  const probabilitiesList = document.getElementById("probabilities-list");
  const regionsList = document.getElementById("regions-list");
  const regionsCountCaption = document.getElementById("regions-count-caption");

  // Estimator DOM
  const costHeroTotal = document.getElementById("cost-hero-total");
  const costHeroRange = document.getElementById("cost-hero-range");
  const laborRateInput = document.getElementById("labor-rate-input");
  const laborRateDisplay = document.getElementById("labor-rate-display");
  const deductibleInput = document.getElementById("deductible-input");
  const deductibleDisplay = document.getElementById("deductible-display");
  const covOutOfPocket = document.getElementById("cov-out-of-pocket");
  const covInsurancePays = document.getElementById("cov-insurance-pays");
  const partsTableBody = document.getElementById("parts-table-body");
  const laborHoursSum = document.getElementById("labor-hours-sum");
  const laborCostSum = document.getElementById("labor-cost-sum");
  const grandTotalVal = document.getElementById("grand-total-val");
  const repairTurnaroundText = document.getElementById("repair-turnaround-text");
  const insuranceAdviceText = document.getElementById("insurance-advice-text");
  const driveabilityNoticeText = document.getElementById("driveability-notice-text");

  const btnPrintReport = document.getElementById("btn-print-report");
  const btnExportFullReport = document.getElementById("btn-export-full-report");

  // Modals
  const modalCamera = document.getElementById("modal-camera");
  const webcamVideo = document.getElementById("webcam-video");
  const webcamCanvas = document.getElementById("webcam-canvas");
  const btnCloseCamera = document.getElementById("btn-close-camera");
  const btnCancelCamera = document.getElementById("btn-cancel-camera");
  const btnCaptureShutter = document.getElementById("btn-capture-shutter");

  const modalReport = document.getElementById("modal-report");
  const btnCloseReport = document.getElementById("btn-close-report");
  const btnTriggerPrint = document.getElementById("btn-trigger-print");

  const modalLightbox = document.getElementById("modal-lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const btnCloseLightbox = document.getElementById("btn-close-lightbox");

  // History Tab
  const historyContainer = document.getElementById("history-container");
  const historyCountBadge = document.getElementById("history-count");
  const btnClearHistory = document.getElementById("btn-clear-history");

  // Multi-Angle Tab
  const btnRunMultiAudit = document.getElementById("btn-run-multi-audit");
  const multiResultsWrap = document.getElementById("multi-results-wrap");
  const multiTotCost = document.getElementById("multi-tot-cost");
  const multiCountInspected = document.getElementById("multi-count-inspected");
  const multiCountDamaged = document.getElementById("multi-count-damaged");
  const multiOverallSev = document.getElementById("multi-overall-sev");
  const multiWorstAngle = document.getElementById("multi-worst-angle");
  const multiBreakdownContainer = document.getElementById("multi-breakdown-container");

  // Toast container
  const toastContainer = document.getElementById("toast-container");

  // --- 1. Theme Management ---
  function applyTheme(theme) {
    state.theme = theme;
    htmlEl.setAttribute("data-theme", theme);
    localStorage.setItem("autodamage_theme", theme);
  }

  applyTheme(state.theme);

  themeToggleBtn.addEventListener("click", () => {
    const nextTheme = state.theme === "dark" ? "light" : "dark";
    applyTheme(nextTheme);
    showToast(`Switched to ${nextTheme} mode`, "info");
  });

  // --- 2. Tab Navigation ---
  navTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const targetTab = tab.getAttribute("data-tab");
      navTabs.forEach((t) => {
        t.classList.remove("active");
        t.setAttribute("aria-selected", "false");
      });
      tabPanes.forEach((p) => p.classList.remove("active"));

      tab.classList.add("active");
      tab.setAttribute("aria-selected", "true");
      const targetPane = document.getElementById(`tab-${targetTab}`);
      if (targetPane) targetPane.classList.add("active");

      if (targetTab === "metrics") loadMetricsData();
      if (targetTab === "history") renderHistory();
    });
  });

  // --- 3. Toast Notifications ---
  function showToast(message, type = "info", duration = 3500) {
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;

    let icon = "fa-circle-info";
    if (type === "success") icon = "fa-circle-check";
    if (type === "error") icon = "fa-triangle-exclamation";

    toast.innerHTML = `<i class="fa-solid ${icon}"></i><span>${message}</span>`;
    toastContainer.appendChild(toast);

    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transform = "translateX(50px)";
      setTimeout(() => toast.remove(), 300);
    }, duration);
  }

  // --- 4. Health Check on Startup ---
  async function checkEngineHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      const statusPill = document.getElementById("engine-status");
      if (data.status === "healthy") {
        statusPill.innerHTML = `
          <span class="status-dot pulse"></span>
          <span class="status-label">${data.model_loaded ? "Model Ready" : "Initializing Model"}</span>
        `;
      }
    } catch (err) {
      console.warn("Health check error:", err);
    }
  }
  checkEngineHealth();

  // --- 5. Sample Gallery ---
  async function loadSampleGallery() {
    try {
      const res = await fetch("/api/samples");
      const data = await res.json();
      if (data.samples && data.samples.length > 0) {
        samplesGrid.innerHTML = data.samples
          .map((s) => {
            const sevClass = s.severity.toLowerCase();
            return `
              <div class="sample-car-card" data-url="${s.sample_url}" data-name="${s.category}">
                <div class="sample-img-wrap">
                  <img src="${s.sample_url}" alt="${s.category}" loading="lazy">
                  <span class="sample-sev-tag ${sevClass}">${s.severity}</span>
                </div>
                <div class="sample-card-body">
                  <span class="sample-card-title">${s.category}</span>
                  <span class="sample-card-desc">${s.description}</span>
                  <div class="sample-btn-action">
                    <i class="fa-solid fa-play"></i> Test This Scenario
                  </div>
                </div>
              </div>
            `;
          })
          .join("");

        // Attach click listeners to sample cards
        document.querySelectorAll(".sample-car-card").forEach((card) => {
          card.addEventListener("click", () => {
            const url = card.getAttribute("data-url");
            const name = card.getAttribute("data-name");
            analyzeFromUrl(url, name);
          });
        });
      }
    } catch (err) {
      console.error("Failed loading samples:", err);
      samplesGrid.innerHTML = `<p class="text-dim">Could not load sample images.</p>`;
    }
  }
  loadSampleGallery();

  // --- 6. File Upload & Drag-and-Drop ---
  btnBrowse.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("click", (e) => {
    if (e.target !== btnBrowse && e.target !== btnOpenCamera && !btnOpenCamera.contains(e.target)) {
      fileInput.click();
    }
  });

  ["dragenter", "dragover"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropzone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag-over");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const dt = e.dataTransfer;
    if (dt && dt.files && dt.files.length > 0) {
      handleFileSelected(dt.files[0]);
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFileSelected(e.target.files[0]);
    }
  });

  function handleFileSelected(file) {
    if (!file.type.match(/image\/(jpeg|png|webp|bmp)/i)) {
      showToast("Please upload a valid image file (JPG, PNG, or WEBP).", "error");
      return;
    }
    if (file.size > 25 * 1024 * 1024) {
      showToast("File size exceeds 25MB limit.", "error");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);
    formData.append("labor_rate", state.laborRate);

    runPrediction(formData);
  }

  async function analyzeFromUrl(url, name) {
    try {
      showProcessing(true, `Fetching ${name} sample photo...`);
      const response = await fetch(url);
      const blob = await response.blob();
      const file = new File([blob], `${name.replace(/\s+/g, "_")}.jpg`, { type: "image/jpeg" });

      const formData = new FormData();
      formData.append("file", file);
      formData.append("labor_rate", state.laborRate);

      runPrediction(formData);
    } catch (err) {
      showProcessing(false);
      showToast(`Failed loading sample image: ${err.message}`, "error");
    }
  }

  // --- 7. Prediction Execution ---
  async function runPrediction(formData) {
    showProcessing(true, "Extracting features with CarDamageNet & generating Grad-CAM heatmaps...");

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        body: formData
      });

      const data = await res.json();
      if (!res.ok || data.error) {
        throw new Error(data.error || "Failed running damage analysis");
      }

      state.currentResult = data;
      renderResults(data);
      saveToHistory(data);
      showToast("Inspection completed successfully!", "success");
    } catch (err) {
      console.error(err);
      showToast(`Error: ${err.message}`, "error");
    } finally {
      showProcessing(false);
    }
  }

  function showProcessing(show, status = "") {
    if (show) {
      uploadWrapper.style.display = "none";
      resultsDashboard.style.display = "none";
      processingOverlay.style.display = "flex";
      processingStatusText.textContent = status;
    } else {
      processingOverlay.style.display = "none";
    }
  }

  btnNewScan.addEventListener("click", resetToUpload);
  btnRetest.addEventListener("click", resetToUpload);

  function resetToUpload() {
    uploadWrapper.style.display = "flex";
    resultsDashboard.style.display = "none";
    fileInput.value = "";
    state.currentResult = null;
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  // --- 8. Render Results Dashboard ---
  function renderResults(data) {
    uploadWrapper.style.display = "none";
    resultsDashboard.style.display = "flex";

    const pred = data.prediction;
    const est = data.repair_estimate;
    const images = data.images;
    const meta = data.image_meta;

    // Header Meta
    resInspectionId.textContent = data.inspection_id;
    resTimestamp.textContent = new Date(data.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    resHeadlineText.textContent = pred.label;
    resConfidenceValue.textContent = `${pred.confidence_percent}%`;

    // Status Pill Class
    resStatusPill.className = `damage-status-pill ${pred.severity_level.toLowerCase()}`;

    // Specs Row
    specZone.textContent = pred.location;
    specCondition.textContent = pred.damage_type;
    specLatency.textContent = `${data.inference_time_ms} ms`;
    aspectRatioText.textContent = `${meta.width} × ${meta.height}`;
    boxCountText.textContent = `${data.damage_regions_count} damage region${data.damage_regions_count === 1 ? "" : "s"}`;

    // Severity Gauge
    const score = pred.severity_score;
    gaugeScoreValue.textContent = `${score}%`;
    const circumference = 314.159; // 2 * PI * 50
    const offset = circumference - (score / 100) * circumference;
    gaugeCircle.style.strokeDashoffset = offset;

    // Color code gauge
    if (score < 15) {
      gaugeCircle.style.stroke = "var(--accent-green)";
    } else if (score < 50) {
      gaugeCircle.style.stroke = "var(--accent-blue)";
    } else if (score < 75) {
      gaugeCircle.style.stroke = "var(--accent-amber)";
    } else {
      gaugeCircle.style.stroke = "var(--accent-red)";
    }

    severityLevelBadge.className = `severity-level-badge ${pred.severity_level.toLowerCase()}`;
    severityLevelText.textContent = pred.severity_level;

    if (pred.damage_type === "Normal") {
      severityTitle.textContent = "Clean Exterior Verified";
      severityDesc.textContent = "Zero structural or exterior surface defects detected by deep neural activation.";
    } else if (pred.damage_type === "Breakage") {
      severityTitle.textContent = "Localized Impact / Breakage";
      severityDesc.textContent = "Component breakage detected (lamps, windshield, or bumper trim detachment).";
    } else {
      severityTitle.textContent = "Heavy Collision / Crushed Body";
      severityDesc.textContent = "Deep structural crushing, crumple zone deformation, or panel buckling confirmed.";
    }

    driveabilityText.textContent = est.driveability;

    // Probabilities List
    probabilitiesList.innerHTML = data.probabilities
      .map((p, idx) => {
        const isTop = idx === 0;
        return `
          <div class="prob-row">
            <div class="prob-label-wrap">
              <span>${p.label}</span>
              <span class="prob-pct">${p.probability}%</span>
            </div>
            <div class="prob-track">
              <div class="prob-fill ${isTop ? "is-top" : ""}" style="width: ${p.probability}%"></div>
            </div>
          </div>
        `;
      })
      .join("");

    // Damage Regions List
    if (data.damage_bounding_boxes.length === 0) {
      regionsCountCaption.textContent = "None";
      regionsList.innerHTML = `<div class="text-dim" style="padding: 0.5rem 0; font-size: 0.85rem;">No localized defect contours detected.</div>`;
    } else {
      regionsCountCaption.textContent = `${data.damage_bounding_boxes.length} detected`;
      regionsList.innerHTML = data.damage_bounding_boxes
        .map(
          (b, i) => `
            <div class="region-item">
              <span class="region-title">#${i + 1} ${b.damage_type}</span>
              <div class="region-stats">
                <span>Area: ${b.area_percent}%</span>
                <span>Sev: ${b.severity_score}%</span>
              </div>
            </div>
          `
        )
        .join("");
    }

    // Set View Images
    mainDisplayImg.src = images.heatmap;
    splitUnderImg.src = images.original;
    splitOverImg.src = images.heatmap;
    btnDownloadImg.href = images.annotated;

    // Default view to heatmap
    setViewMode("heatmap");

    // Repair Estimates
    renderEstimates(est);

    // Scroll smoothly to results
    resultsDashboard.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // --- 9. View Mode Switching (Heatmap / Boxes / Split / Original) ---
  viewTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const mode = tab.getAttribute("data-view");
      setViewMode(mode);
    });
  });

  function setViewMode(mode) {
    if (!state.currentResult) return;
    state.currentView = mode;

    viewTabs.forEach((t) => {
      if (t.getAttribute("data-view") === mode) {
        t.classList.add("active");
      } else {
        t.classList.remove("active");
      }
    });

    const imgs = state.currentResult.images;

    if (mode === "split") {
      singleViewWrap.style.display = "none";
      splitViewWrap.style.display = "block";
      splitUnderImg.src = imgs.original;
      splitOverImg.src = imgs.heatmap;
      setSplitPosition(50);
    } else {
      splitViewWrap.style.display = "none";
      singleViewWrap.style.display = "flex";

      if (mode === "heatmap") {
        mainDisplayImg.src = imgs.heatmap;
        mainDisplayImg.style.opacity = (opacitySlider.value / 100).toString();
      } else if (mode === "boxes") {
        mainDisplayImg.src = imgs.annotated;
        mainDisplayImg.style.opacity = "1";
      } else if (mode === "original") {
        mainDisplayImg.src = imgs.original;
        mainDisplayImg.style.opacity = "1";
      }
    }
  }

  // Heatmap Opacity Slider
  opacitySlider.addEventListener("input", (e) => {
    const val = e.target.value;
    opacityVal.textContent = `${val}%`;
    if (state.currentView === "heatmap") {
      mainDisplayImg.style.opacity = (val / 100).toString();
    }
  });

  // Split Comparison Slider Drag Logic
  let isDraggingSplit = false;

  splitHandle.addEventListener("mousedown", () => (isDraggingSplit = true));
  window.addEventListener("mouseup", () => (isDraggingSplit = false));
  window.addEventListener("mousemove", (e) => {
    if (!isDraggingSplit || state.currentView !== "split") return;
    updateSplitHandle(e.clientX);
  });

  splitHandle.addEventListener("touchstart", () => (isDraggingSplit = true));
  window.addEventListener("touchend", () => (isDraggingSplit = false));
  window.addEventListener("touchmove", (e) => {
    if (!isDraggingSplit || state.currentView !== "split") return;
    if (e.touches.length > 0) updateSplitHandle(e.touches[0].clientX);
  });

  function updateSplitHandle(clientX) {
    const rect = splitViewWrap.getBoundingClientRect();
    let x = clientX - rect.left;
    if (x < 10) x = 10;
    if (x > rect.width - 10) x = rect.width - 10;
    const pct = (x / rect.width) * 100;
    setSplitPosition(pct);
  }

  function setSplitPosition(pct) {
    splitHandle.style.left = `${pct}%`;
    splitOverlayContainer.style.width = `${pct}%`;
  }

  // --- 10. Lightbox Zoom ---
  btnFullscreenImg.addEventListener("click", () => {
    if (!state.currentResult) return;
    const src = mainDisplayImg.src || state.currentResult.images.heatmap;
    lightboxImg.src = src;
    modalLightbox.style.display = "flex";
  });

  btnCloseLightbox.addEventListener("click", () => {
    modalLightbox.style.display = "none";
  });

  modalLightbox.addEventListener("click", (e) => {
    if (e.target === modalLightbox) modalLightbox.style.display = "none";
  });

  // --- 11. Repair Cost Calculation & Adjusters ---
  function renderEstimates(est) {
    const cur = est.currency || "$";
    costHeroTotal.textContent = `${cur}${est.expected_cost.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
    costHeroRange.textContent = `Range: ${cur}${est.min_cost.toLocaleString()} - ${cur}${est.max_cost.toLocaleString()}`;

    laborHoursSum.textContent = est.labor_hours.toFixed(1);
    laborCostSum.textContent = `${cur}${est.labor_cost.toFixed(2)}`;
    grandTotalVal.textContent = `${cur}${est.expected_cost.toFixed(2)}`;

    repairTurnaroundText.textContent = est.repair_time;
    insuranceAdviceText.textContent = est.insurance_recommendation;
    driveabilityNoticeText.textContent = est.driveability;

    // Render Parts Table
    if (est.itemized_parts && est.itemized_parts.length > 0) {
      partsTableBody.innerHTML = est.itemized_parts
        .map(
          (item) => `
            <tr>
              <td><strong>${item.name}</strong></td>
              <td><span class="badge-pill">${item.category}</span></td>
              <td class="text-right font-mono">${cur}${item.cost.toFixed(2)}</td>
            </tr>
          `
        )
        .join("");
    } else {
      partsTableBody.innerHTML = `<tr><td colspan="3" class="text-center text-dim">No replacement parts required.</td></tr>`;
    }

    recalcDeductibleAndLabor();
  }

  laborRateInput.addEventListener("input", (e) => {
    state.laborRate = parseFloat(e.target.value);
    laborRateDisplay.textContent = `$${state.laborRate} / hr`;
    triggerEstimateRecalc();
  });

  deductibleInput.addEventListener("input", (e) => {
    state.deductible = parseFloat(e.target.value);
    deductibleDisplay.textContent = `$${state.deductible}`;
    recalcDeductibleAndLabor();
  });

  async function triggerEstimateRecalc() {
    if (!state.currentResult) return;
    try {
      const res = await fetch("/api/estimate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          class_name: state.currentResult.prediction.class_name,
          severity_score: state.currentResult.prediction.severity_score,
          labor_rate: state.laborRate,
          deductible: state.deductible
        })
      });
      const data = await res.json();
      state.currentResult.repair_estimate = data;
      renderEstimates(data);
    } catch (err) {
      console.error("Recalc failed:", err);
    }
  }

  function recalcDeductibleAndLabor() {
    if (!state.currentResult) return;
    const est = state.currentResult.repair_estimate;
    const isNormal = state.currentResult.prediction.damage_type === "Normal";

    const total = est.expected_cost;
    const ded = state.deductible;

    let outOfPocket = 0;
    let insurancePays = 0;

    if (!isNormal) {
      outOfPocket = Math.min(total, ded);
      insurancePays = Math.max(0, total - ded);
    }

    covOutOfPocket.textContent = `$${outOfPocket.toFixed(2)}`;
    covInsurancePays.textContent = `$${insurancePays.toFixed(2)}`;
  }

  // --- 12. History Persistence ---
  function saveToHistory(result) {
    const historyItem = {
      id: result.inspection_id,
      timestamp: result.timestamp,
      class_name: result.prediction.class_name,
      label: result.prediction.label,
      severity_score: result.prediction.severity_score,
      severity_level: result.prediction.severity_level,
      expected_cost: result.repair_estimate.expected_cost,
      thumb: result.images.original,
      fullResult: result
    };

    // Prepend and limit to 20 items
    state.history.unshift(historyItem);
    if (state.history.length > 20) state.history.pop();

    localStorage.setItem("autodamage_history", JSON.stringify(state.history));
    updateHistoryCount();
  }

  function updateHistoryCount() {
    historyCountBadge.textContent = state.history.length;
  }
  updateHistoryCount();

  function renderHistory() {
    if (state.history.length === 0) {
      historyContainer.innerHTML = `
        <div class="empty-history-state">
          <i class="fa-solid fa-folder-open empty-icon"></i>
          <h4>No vehicle scans yet</h4>
          <p>Upload a car image in the Inspection tab to record your first assessment.</p>
        </div>
      `;
      return;
    }

    historyContainer.innerHTML = state.history
      .map(
        (item, index) => `
        <div class="history-card glass-card">
          <div class="history-card-top">
            <img src="${item.thumb}" class="history-thumb" alt="History thumbnail">
            <div class="history-info">
              <span class="history-id">${item.id}</span>
              <span class="history-class">${item.label}</span>
              <span class="history-cost">$${item.expected_cost.toFixed(2)}</span>
              <span class="meta-time">${new Date(item.timestamp).toLocaleDateString()} ${new Date(item.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span>
            </div>
          </div>
          <div class="history-actions">
            <button class="btn btn-primary btn-sm btn-block btn-reload-hist" data-index="${index}">
              <i class="fa-solid fa-eye"></i> View Analysis
            </button>
          </div>
        </div>
      `
      )
      .join("");

    document.querySelectorAll(".btn-reload-hist").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = parseInt(btn.getAttribute("data-index"), 10);
        const item = state.history[idx];
        if (item && item.fullResult) {
          state.currentResult = item.fullResult;
          // Switch to single tab
          document.querySelector('.nav-tab[data-tab="single"]').click();
          renderResults(item.fullResult);
        }
      });
    });
  }

  btnClearHistory.addEventListener("click", () => {
    if (confirm("Are you sure you want to clear your inspection history?")) {
      state.history = [];
      localStorage.removeItem("autodamage_history");
      updateHistoryCount();
      renderHistory();
      showToast("History cleared", "info");
    }
  });

  // --- 13. Printable Report Modal ---
  btnPrintReport.addEventListener("click", openReportModal);
  btnExportFullReport.addEventListener("click", openReportModal);

  function openReportModal() {
    if (!state.currentResult) return;
    const r = state.currentResult;
    const pred = r.prediction;
    const est = r.repair_estimate;

    document.getElementById("rep-claim-id").textContent = r.inspection_id;
    document.getElementById("rep-date-str").textContent = new Date().toLocaleDateString(undefined, {
      year: "numeric",
      month: "long",
      day: "numeric"
    });

    document.getElementById("rep-zone-val").textContent = `${pred.location} Exterior Zone`;
    document.getElementById("rep-class-val").textContent = pred.label;
    document.getElementById("rep-conf-val").textContent = `${pred.confidence_percent}%`;

    document.getElementById("rep-img-original").src = r.images.original;
    document.getElementById("rep-img-heatmap").src = r.images.heatmap;
    document.getElementById("rep-img-annotated").src = r.images.annotated;

    document.getElementById("rep-severity-num").textContent = `${pred.severity_score}% (${pred.severity_level})`;
    document.getElementById("rep-drive-status").textContent = est.driveability;

    const repTableBody = document.getElementById("rep-table-body");
    repTableBody.innerHTML = est.itemized_parts
      .map(
        (i) => `
        <tr>
          <td>${i.name}</td>
          <td>${i.category}</td>
          <td class="text-right">$${i.cost.toFixed(2)}</td>
        </tr>
      `
      )
      .join("");

    document.getElementById("rep-labor-hrs").textContent = est.labor_hours.toFixed(1);
    document.getElementById("rep-labor-cost").textContent = `$${est.labor_cost.toFixed(2)}`;
    document.getElementById("rep-grand-total").textContent = `$${est.expected_cost.toFixed(2)}`;
    document.getElementById("rep-advice-text").textContent = est.insurance_recommendation;

    modalReport.style.display = "flex";
  }

  btnCloseReport.addEventListener("click", () => (modalReport.style.display = "none"));
  btnTriggerPrint.addEventListener("click", () => window.print());

  // --- 14. Live Webcam Capture ---
  btnOpenCamera.addEventListener("click", async () => {
    modalCamera.style.display = "flex";
    try {
      state.webcamStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } }
      });
      webcamVideo.srcObject = state.webcamStream;
    } catch (err) {
      console.error("Camera access failed:", err);
      showToast("Could not access camera. Please check browser permissions.", "error");
      modalCamera.style.display = "none";
    }
  });

  function closeCameraModal() {
    if (state.webcamStream) {
      state.webcamStream.getTracks().forEach((track) => track.stop());
      state.webcamStream = null;
    }
    modalCamera.style.display = "none";
  }

  btnCloseCamera.addEventListener("click", closeCameraModal);
  btnCancelCamera.addEventListener("click", closeCameraModal);

  btnCaptureShutter.addEventListener("click", () => {
    if (!state.webcamStream) return;
    const video = webcamVideo;
    const canvas = webcamCanvas;
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(
      (blob) => {
        closeCameraModal();
        const file = new File([blob], "camera_snapshot.jpg", { type: "image/jpeg" });
        const formData = new FormData();
        formData.append("file", file);
        formData.append("labor_rate", state.laborRate);
        runPrediction(formData);
      },
      "image/jpeg",
      0.9
    );
  });

  // --- 15. 360° Multi-Angle Inspector ---
  const angleCards = document.querySelectorAll(".angle-slot-card");
  angleCards.forEach((card) => {
    const angle = card.getAttribute("data-angle");
    const dropArea = card.querySelector(".slot-upload-area");
    const input = card.querySelector('input[type="file"]');
    const previewImg = card.querySelector(".slot-preview-img");
    const icon = card.querySelector(".slot-icon");
    const prompt = card.querySelector(".slot-prompt");
    const status = card.querySelector(".slot-status");
    const clearBtn = card.querySelector(".slot-clear-btn");

    dropArea.addEventListener("click", () => input.click());

    input.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) {
        const file = e.target.files[0];
        state.multiFiles[angle] = file;
        const reader = new FileReader();
        reader.onload = (re) => {
          previewImg.src = re.target.result;
          previewImg.style.display = "block";
          icon.style.display = "none";
          prompt.style.display = "none";
          status.textContent = `${file.name} (${Math.round(file.size / 1024)} KB)`;
          clearBtn.style.display = "block";
        };
        reader.readAsDataURL(file);
      }
    });

    clearBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      state.multiFiles[angle] = null;
      input.value = "";
      previewImg.src = "";
      previewImg.style.display = "none";
      icon.style.display = "block";
      prompt.style.display = "block";
      status.textContent = "No image loaded";
      clearBtn.style.display = "none";
    });
  });

  btnRunMultiAudit.addEventListener("click", async () => {
    const formData = new FormData();
    let hasFiles = false;

    for (const [key, file] of Object.entries(state.multiFiles)) {
      if (file) {
        formData.append(key, file);
        hasFiles = true;
      }
    }

    if (!hasFiles) {
      showToast("Please upload at least one vehicle angle photo.", "error");
      return;
    }

    showToast("Running multi-angle 360° vehicle assessment...", "info");
    try {
      const res = await fetch("/api/predict-multi", {
        method: "POST",
        body: formData
      });
      const data = await res.json();
      if (!res.ok || data.error) throw new Error(data.error || "Failed multi-audit");

      renderMultiAuditResults(data);
      showToast("360° Inspection Audit Complete!", "success");
    } catch (err) {
      showToast(`Multi-audit failed: ${err.message}`, "error");
    }
  });

  function renderMultiAuditResults(data) {
    multiResultsWrap.style.display = "flex";
    multiTotCost.textContent = `$${data.aggregate_repair_estimate.total_expected_cost.toFixed(2)}`;
    multiCountInspected.textContent = data.angles_inspected.length;
    multiCountDamaged.textContent = data.damaged_angles.length;
    multiOverallSev.textContent = data.overall_status;
    multiWorstAngle.textContent = data.worst_angle.replace("_", " ").toUpperCase();

    multiBreakdownContainer.innerHTML = Object.entries(data.angle_details)
      .map(([angle, res]) => {
        if (res.error) {
          return `
            <div class="multi-angle-res-item">
              <div><strong>${angle.toUpperCase()}</strong>: Failed (${res.error})</div>
            </div>
          `;
        }
        return `
          <div class="multi-angle-res-item">
            <img src="${res.images.heatmap}" class="multi-angle-thumb" alt="${angle}">
            <div style="display:flex; flex-direction:column; gap:0.25rem;">
              <span style="font-size:0.75rem; text-transform:uppercase; color:var(--text-accent); font-weight:700;">${angle.replace("_", " ")}</span>
              <strong>${res.prediction.label}</strong>
              <span style="font-size:0.8rem; color:var(--text-muted);">Severity: ${res.prediction.severity_score}% (${res.prediction.severity_level})</span>
              <strong style="color:var(--accent-cyan); font-family:var(--font-mono);">$${res.repair_estimate.expected_cost.toFixed(2)}</strong>
            </div>
          </div>
        `;
      })
      .join("");

    multiResultsWrap.scrollIntoView({ behavior: "smooth" });
  }

  // --- 16. Metrics Tab ---
  async function loadMetricsData() {
    try {
      const res = await fetch("/api/metrics");
      const data = await res.json();

      if (data.best_val_accuracy !== undefined) {
        document.getElementById("kpi-accuracy").textContent = `${data.best_val_accuracy}%`;
        document.getElementById("kpi-epochs").textContent = data.total_epochs || 10;

        const tableBody = document.getElementById("metrics-table-body");
        if (data.per_class_metrics) {
          tableBody.innerHTML = Object.entries(data.per_class_metrics)
            .map(
              ([cls, m]) => `
              <tr>
                <td>${m.label || cls}</td>
                <td>${m.precision}%</td>
                <td>${m.recall}%</td>
                <td><strong style="color:var(--accent-cyan);">${m.f1}%</strong></td>
                <td>${m.support}</td>
              </tr>
            `
            )
            .join("");
        }

        const historyBars = document.getElementById("history-bars");
        if (data.training_history) {
          historyBars.innerHTML = data.training_history
            .map(
              (h) => `
              <div class="history-epoch-row">
                <span>Epoch ${h.epoch}</span>
                <span>Loss: ${h.train_loss}</span>
                <strong style="color:var(--accent-green);">Val Acc: ${h.val_acc}%</strong>
              </div>
            `
            )
            .join("");
        }
      }
    } catch (err) {
      console.error("Failed loading metrics:", err);
    }
  }
});

