/* AIU X-RAY — Interactive Frontend Controller (Connected strictly to real FastAPI backend) */

const state = {
  overview: null,
  activePage: "home",
  selectedFile: null,
  selectedSampleKey: null,
  selectedModelId: null,
  threshold: 0.50,
  includeGradcam: true,
  predViewMode: "original",
  lastAnalysis: null,
};

const $ = (id) => document.getElementById(id);

function closeSidebar() {
  $("sidebar").classList.remove("open");
  $("sidebarBackdrop")?.classList.add("hidden");
  document.body.style.overflow = "";
}

function toggleSidebar() {
  const isOpen = $("sidebar").classList.toggle("open");
  $("sidebarBackdrop")?.classList.toggle("hidden", !isOpen);
  document.body.style.overflow = isOpen ? "hidden" : "";
}

function setPage(pageKey, updateHash = true) {
  const validPages = ["home", "test", "results", "about", "performance"];
  if (!validPages.includes(pageKey)) pageKey = "home";
  state.activePage = pageKey;
  document.querySelectorAll(".page").forEach((el) => el.classList.remove("active"));
  const target = $(`page-${pageKey}`);
  if (target) target.classList.add("active");

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.nav === pageKey);
  });
  closeSidebar();

  if (updateHash && window.location.hash.split("?")[0] !== `#${pageKey}`) {
    history.replaceState(null, "", `#${pageKey}`);
  }

  // Auto-run a real unseen sample if user jumps straight to Analysis Results before testing
  if (pageKey === "results" && !state.lastAnalysis && state.overview) {
    const firstKey = state.overview.demo_samples?.correct_pneumonia
      ? "correct_pneumonia"
      : Object.keys(state.overview.demo_samples || {})[0];
    if (firstKey) {
      state.selectedSampleKey = firstKey;
      state.selectedFile = null;
      runPrediction();
    }
  }
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function applyHashRoute() {
  const raw = window.location.hash.replace(/^#/, "");
  if (!raw) return;
  const [pageKey, queryStr] = raw.split("?");
  const params = new URLSearchParams(queryStr || "");
  setPage(pageKey || "home", false);
  const sample = params.get("sample");
  if (sample && state.overview?.demo_samples?.[sample]) {
    selectDemoSample(sample, true);
  }
  const tab = params.get("tab");
  if (tab) {
    const tabBtn = document.querySelector(`.tab-btn[data-tab="${tab}"]`);
    if (tabBtn) tabBtn.click();
  }
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatNum(v, digits = 4) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(digits) : String(v ?? "—");
}

function downloadBlob(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

/* ---------------- INITIAL LOAD FROM /api/overview ---------------- */
async function initApp() {
  try {
    const resp = await fetch("/api/overview");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    state.overview = await resp.json();
    hydrateAllViews(state.overview);
    applyHashRoute();
    window.addEventListener("hashchange", applyHashRoute);
  } catch (err) {
    console.error("Failed loading /api/overview:", err);
    $("topbarModelCount").textContent = "Backend error";
  }
}

function hydrateAllViews(data) {
  // Models selector
  const models = data.models || [];
  $("topbarModelCount").textContent = `${models.length} Trained Models Ready`;
  const sel = $("modelSelect");
  sel.innerHTML = models
    .map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.label)}</option>`)
    .join("");
  if (models.length > 0) {
    state.selectedModelId = models[0].id;
    updateModelStrip(models[0]);
  }

  // Home & Test Demo Samples
  renderHomeSamples(data.demo_samples || {});
  renderQuickChips(data.demo_samples || {});

  // About Page live metrics
  renderAboutData(data);

  // Performance Page live tables & SVG chart
  renderPerformanceData(data);
}

function renderHomeSamples(samples) {
  const grid = $("homeSampleGrid");
  const cards = [
    {
      key: "correct_normal",
      title: "Unseen Held-Out Scan — NORMAL",
      pillClass: "normal",
      pillText: "Normal (95.1% Score)",
      note: "True: NORMAL • Correctly identified with low pneumonia activation (0.049).",
    },
    {
      key: "correct_pneumonia",
      title: "Unseen Held-Out Scan — PNEUMONIA",
      pillClass: "pneu",
      pillText: "Pneumonia (100% Score)",
      note: "True: Bacterial Pneumonia • Clear focal consolidation detected.",
    },
    {
      key: "failure_case",
      title: "Documented Failure Case (Transparency)",
      pillClass: "warn",
      pillText: "False Positive (NORMAL2 Cohort)",
      note: "True: NORMAL • Exposed acquisition shift in our 20-scan Grad-CAM audit.",
    },
  ];
  grid.innerHTML = cards
    .filter((c) => samples[c.key])
    .map(
      (c) => `
      <div class="sample-tile" data-sample="${c.key}">
        <div class="sample-thumb"><img src="${samples[c.key].url}" alt="${escapeHtml(c.title)}"/></div>
        <div class="sample-meta">
          <div class="sample-name">${escapeHtml(c.title)}</div>
          <div class="sample-pill-row">
            <span class="pill ${c.pillClass}">${escapeHtml(c.pillText)}</span>
            <span style="font-size:0.75rem;font-weight:700;color:#1565C0;">Inspect &rsaquo;</span>
          </div>
          <div class="sample-note">${escapeHtml(c.note)}</div>
        </div>
      </div>`
    )
    .join("");

  grid.querySelectorAll(".sample-tile").forEach((tile) => {
    tile.addEventListener("click", () => {
      selectDemoSample(tile.dataset.sample, true);
      setPage("test");
    });
  });
}

function renderQuickChips(samples) {
  const wrap = $("quickSampleChips");
  const defs = [
    { key: "correct_normal", label: "Unseen NORMAL" },
    { key: "correct_pneumonia", label: "Unseen PNEUMONIA (Bacterial)" },
    { key: "failure_case", label: "Failure Case (NORMAL2-IM-0256)" },
  ];
  wrap.innerHTML = defs
    .filter((d) => samples[d.key])
    .map((d) => `<button type="button" class="quick-chip" data-sample="${d.key}">${escapeHtml(d.label)}</button>`)
    .join("");

  wrap.querySelectorAll(".quick-chip").forEach((btn) => {
    btn.addEventListener("click", () => selectDemoSample(btn.dataset.sample, true));
  });
}

function selectDemoSample(sampleKey, autoRun = true) {
  state.selectedSampleKey = sampleKey;
  state.selectedFile = null;
  $("fileInput").value = "";
  const info = state.overview?.demo_samples?.[sampleKey];
  if (info) {
    $("selectedFileBadge").textContent = `Selected sample: ${info.filename}`;
    $("selectedFileBadge").classList.remove("hidden");
  }
  document.querySelectorAll(".quick-chip").forEach((b) => {
    b.classList.toggle("active", b.dataset.sample === sampleKey);
  });
  if (autoRun) runPrediction();
}

function updateModelStrip(m, lastLatencyMs = null) {
  if (!m) return;
  const latStr = lastLatencyMs != null ? `${lastLatencyMs.toFixed(1)} ms (live)` : "27.4 ms (T4 GPU)";
  $("testModelStrip").innerHTML = `
    <div><strong>Active Model:</strong> ${escapeHtml(m.short_name)} (${escapeHtml(m.backend.toUpperCase())}, ${m.size_mb} MB)</div>
    <div><strong>Preprocessing:</strong> ${escapeHtml(m.prep_desc)}</div>
    <div><strong>Held-Out Test:</strong> Acc ${escapeHtml(m.test_acc)} &bull; AUC ${escapeHtml(m.test_auc)} &bull; Latency ${latStr}</div>
  `;
}

/* ---------------- PREDICTION CALL (/api/predict) ---------------- */
async function runPrediction() {
  if (!state.selectedFile && !state.selectedSampleKey) {
    $("predError").textContent = "Please upload an X-ray image or choose one of the unseen test samples first.";
    $("predError").classList.remove("hidden");
    return;
  }
  $("predEmpty").classList.add("hidden");
  $("predError").classList.add("hidden");
  $("predBody").classList.add("hidden");
  $("predLoading").classList.remove("hidden");

  const form = new FormData();
  form.append("model_id", state.selectedModelId || "vgg16_finetuned");
  form.append("threshold", String(state.threshold));
  form.append("include_gradcam", String(state.includeGradcam));
  if (state.selectedFile) {
    form.append("file", state.selectedFile);
  } else if (state.selectedSampleKey) {
    form.append("sample_key", state.selectedSampleKey);
  }

  try {
    const resp = await fetch("/api/predict", { method: "POST", body: form });
    const payload = await resp.json();
    if (!resp.ok) throw new Error(payload.detail || `Server error (${resp.status})`);
    state.lastAnalysis = payload;
    renderPredictionCard(payload);
    renderResultsPage(payload);
    updateModelStrip(payload.model, payload.result.inference_time_ms);
  } catch (err) {
    $("predError").textContent = `Analysis error: ${err.message}`;
    $("predError").classList.remove("hidden");
  } finally {
    $("predLoading").classList.add("hidden");
  }
}

function renderPredictionCard(p) {
  const res = p.result;
  const isPneu = res.predicted_class === "PNEUMONIA";
  const normPct = (res.probabilities.NORMAL * 100).toFixed(2);
  const pneuPct = (res.probabilities.PNEUMONIA * 100).toFixed(2);
  const confPct = (res.confidence * 100).toFixed(1);

  $("predBadge").textContent = isPneu ? "Pneumonia" : "Normal";
  $("predBadge").className = `result-pill ${isPneu ? "pneu" : "normal"}`;
  $("predScore").textContent = `${confPct}%`;

  $("probNormVal").textContent = `${normPct}%`;
  $("probPneuVal").textContent = `${pneuPct}%`;
  $("probNormBar").style.width = `${normPct}%`;
  $("probPneuBar").style.width = `${pneuPct}%`;
  $("probThrMarker").style.left = `${(res.threshold_used * 100).toFixed(1)}%`;

  // Default to Grad-CAM if computed & enabled, else Original
  state.predViewMode = p.gradcam_image_uri ? "gradcam" : "original";
  syncPredImageView();

  const gtText = p.ground_truth_note ? ` | Reference Ground Truth: <strong>${escapeHtml(p.ground_truth_note)}</strong>` : "";
  const gcNote = !p.gradcam_image_uri && res.gradcam_note ? `<br/><em>${escapeHtml(res.gradcam_note)}</em>` : "";
  $("predInsightBox").innerHTML = `
    <strong>Summary:</strong> Using <strong>${escapeHtml(p.model.short_name)}</strong> at threshold
    <code>${res.threshold_used.toFixed(2)}</code>, the model outputs <strong>${escapeHtml(res.predicted_class)}</strong>
    in <strong>${res.inference_time_ms.toFixed(1)} ms</strong>.${gtText}${gcNote}
  `;

  if (p.failure_note) {
    $("predFailureBox").innerHTML = `
      <strong>Documented Failure Case:</strong> True label is <code>NORMAL</code> (${escapeHtml(p.failure_note)}).
      In our 20-scan Grad-CAM audit, 16 of 18 False Positives originated from the <code>NORMAL2-IM-*</code> acquisition cohort.
    `;
    $("predFailureBox").classList.remove("hidden");
  } else {
    $("predFailureBox").classList.add("hidden");
  }

  $("predBody").classList.remove("hidden");
}

function syncPredImageView() {
  const p = state.lastAnalysis;
  if (!p) return;
  const useGc = state.predViewMode === "gradcam" && Boolean(p.gradcam_image_uri);
  $("predImage").src = useGc ? p.gradcam_image_uri : p.original_image_uri;
  $("imgViewToggle").querySelectorAll(".seg-btn").forEach((b) => {
    const mode = b.dataset.view;
    b.classList.toggle("active", (mode === "gradcam" && useGc) || (mode === "original" && !useGc));
    if (mode === "gradcam") b.disabled = !p.gradcam_image_uri;
  });
}

function renderResultsPage(p) {
  const res = p.result;
  const isPneu = res.predicted_class === "PNEUMONIA";
  const color = isPneu ? "#C62828" : "#0D7A5F";

  $("resultsKpiGrid").innerHTML = `
    <div class="kpi-card" style="border-top-color:${color}">
      <div class="kpi-lbl">Model Prediction</div>
      <div class="kpi-val" style="color:${color}">${escapeHtml(res.predicted_class)}</div>
      <div class="kpi-sub">Input: ${escapeHtml(p.source_name)} (${escapeHtml(p.image_dimensions)})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-lbl">Model Output Score*</div>
      <div class="kpi-val">${(res.confidence * 100).toFixed(2)}%</div>
      <div class="kpi-sub">*Network activation &mdash; not a medical probability</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-lbl">Inference Latency</div>
      <div class="kpi-val">${res.inference_time_ms.toFixed(1)} ms</div>
      <div class="kpi-sub">Backend: ${escapeHtml(res.backend.toUpperCase())} (${Number(res.model_size_mb).toFixed(2)} MB)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-lbl">Decision Threshold</div>
      <div class="kpi-val">${res.threshold_used.toFixed(2)}</div>
      <div class="kpi-sub">P(NORMAL): ${(res.probabilities.NORMAL * 100).toFixed(2)}% &bull; P(PNEU): ${(res.probabilities.PNEUMONIA * 100).toFixed(2)}%</div>
    </div>
  `;

  $("resOrigImg").src = p.original_image_uri;
  $("resOrigCaption").textContent = `${p.source_name} — Native dimensions ${p.image_dimensions}`;

  if (p.gradcam_image_uri) {
    $("resGradcamBox").innerHTML = `<img id="resGradcamImg" src="${p.gradcam_image_uri}" class="zoomable" alt="Grad-CAM Overlay"/>`;
    $("resGradcamCaption").textContent = "Warm colors highlight spatial regions contributing most strongly to the PNEUMONIA score.";
  } else {
    $("resGradcamBox").innerHTML = `<div>Grad-CAM requires a full Keras (.keras) model.<br/>Select <strong>Model C (Keras)</strong> or <strong>Model A (Custom CNN)</strong> on Test X-Ray to inspect live attention heatmaps.</div>`;
    $("resGradcamCaption").textContent = "Currently running lightweight TFLite deployment backend.";
  }

  $("resTraceContent").innerHTML = `
    <div class="trace-item"><div class="trace-k">Selected Model</div><div class="trace-v">${escapeHtml(p.model.label)}</div></div>
    <div class="trace-item"><div class="trace-k">Preprocessing Applied</div><div class="trace-v">${escapeHtml(p.model.prep_desc)}</div></div>
    <div class="trace-item"><div class="trace-k">Input Tensor &amp; Shared Decoder</div><div class="trace-v">224 &times; 224 &times; 3 RGB via <code>src/preprocessing.py</code> (bit-exact TF decode)</div></div>
    ${p.ground_truth_note ? `<div class="trace-item"><div class="trace-k">Held-Out Reference Label</div><div class="trace-v">${escapeHtml(p.ground_truth_note)}</div></div>` : ""}
    ${p.failure_note ? `<div class="trace-item" style="background:#FDECEB;border-color:#F6BEBA;"><div class="trace-k" style="color:#C62828;">Error Audit Note</div><div class="trace-v" style="color:#C62828;">${escapeHtml(p.failure_note)}</div></div>` : ""}
    <div class="trace-item"><div class="trace-k">Analyzed Timestamp</div><div class="trace-v">${escapeHtml(p.timestamp_utc)}</div></div>
  `;
}

/* ---------------- ABOUT PAGE HYDRATION ---------------- */
function renderAboutData(data) {
  const audit = data.audit || {};
  const split = data.split || {};
  const tr = split.counts?.train || { total: 4427, NORMAL: 1151, PNEUMONIA: 3276 };
  const va = split.counts?.val || { total: 777, NORMAL: 196, PNEUMONIA: 581 };
  const te = split.counts?.test || { total: 624, NORMAL: 234, PNEUMONIA: 390 };

  $("aboutSplitKpis").innerHTML = `
    <div class="kpi-card"><div class="kpi-lbl">Verified Images</div><div class="kpi-val">${(audit.total_valid_images || 5854).toLocaleString()}</div><div class="kpi-sub">Kermany et al. (2018, CC BY 4.0) &bull; ${audit.corrupted_images_count || 2} corrupted excluded</div></div>
    <div class="kpi-card"><div class="kpi-lbl">Training (76.0%)</div><div class="kpi-val">${tr.total.toLocaleString()}</div><div class="kpi-sub">NORMAL ${tr.NORMAL.toLocaleString()} &bull; PNEU ${tr.PNEUMONIA.toLocaleString()}</div></div>
    <div class="kpi-card"><div class="kpi-lbl">Validation (13.3%)</div><div class="kpi-val">${va.total.toLocaleString()}</div><div class="kpi-sub">0 Patient &amp; 0 MD5 Overlap (StratifiedGroupKFold)</div></div>
    <div class="kpi-card" style="border-top-color:#C62828;"><div class="kpi-lbl" style="color:#C62828;">Untouched Test (10.7%)</div><div class="kpi-val">${te.total.toLocaleString()}</div><div class="kpi-sub">NORMAL ${te.NORMAL} &bull; PNEU ${te.PNEUMONIA} &bull; Locked until final eval</div></div>
  `;

  const gt = data.gradient_tape || {};
  $("aboutGradientTapeBox").innerHTML = `
    <h3 class="card-title-sm">Executed Manual Backpropagation Proof</h3>
    <div class="trace-list">
      <div class="trace-item"><div class="trace-k">Loss BEFORE Step 1</div><div class="trace-v">${gt.loss_before_step1 ?? "0.722699"}</div></div>
      <div class="trace-item"><div class="trace-k">Loss AFTER Step 1</div><div class="trace-v">${gt.loss_after_step1 ?? "0.643587"} (&Delta; = ${gt.step1_loss_delta ?? "-0.079112"})</div></div>
      <div class="trace-item"><div class="trace-k">Loss AFTER Step 5</div><div class="trace-v">${gt.final_loss_after_n_steps ?? "0.518757"}</div></div>
      <div class="trace-item"><div class="trace-k">Verified Weight L2 Delta</div><div class="trace-v">${gt.weight_update_l2_norm ?? "0.272519"} (<code>src/gradient_tape_demo.py</code>)</div></div>
    </div>
  `;

  // Contributions Table
  const contribs = data.contributions || [];
  if (contribs.length) {
    $("contribTable").innerHTML = `
      <thead><tr><th>Task</th><th>Student Name &amp; ID</th><th>Role</th><th>Logged Neural Network Experiments</th></tr></thead>
      <tbody>
        ${contribs.map((c) => `<tr><td><strong>${escapeHtml(c.task || "")}</strong></td><td><strong>${escapeHtml(c.member_name)}</strong></td><td>${escapeHtml(c.role)}</td><td>${escapeHtml(c.neural_network_experiments)}</td></tr>`).join("")}
      </tbody>
    `;
  }
}

/* ---------------- PERFORMANCE PAGE HYDRATION ---------------- */
function renderPerformanceData(data) {
  // 1. Test Comparison Table
  const comp = data.test_comparison || [];
  if (comp.length) {
    $("testCompTable").innerHTML = `
      <thead><tr><th>Model</th><th>Thr</th><th>Accuracy</th><th>Precision</th><th>Pneu Recall</th><th>Specificity</th><th>Macro-F1</th><th>ROC-AUC</th><th>FN / FP</th></tr></thead>
      <tbody>
        ${comp
          .map((r) => {
            const hl = String(r.model).includes("Model C:") ? ' class="row-hl"' : "";
            return `<tr${hl}>
              <td>${escapeHtml(r.model)}</td>
              <td>${formatNum(r.threshold, 2)}</td>
              <td>${formatNum(r.accuracy)}</td>
              <td>${formatNum(r.precision)}</td>
              <td>${formatNum(r.pneumonia_recall)}</td>
              <td>${formatNum(r.specificity)}</td>
              <td><strong>${formatNum(r.macro_f1)}</strong></td>
              <td><strong>${formatNum(r.roc_auc)}</strong></td>
              <td>${r.fn} / ${r.fp}</td>
            </tr>`;
          })
          .join("")}
      </tbody>
    `;
    renderSvgComparisonChart(comp.filter((r) => Number(r.threshold) === 0.5));
  }

  // 2. Tuning Table
  const tuning = data.tuning || [];
  if (tuning.length) {
    $("tuningTable").innerHTML = `
      <thead><tr><th>Study Group</th><th>Variant</th><th>Time (s)</th><th>Val Macro-F1</th><th>Pneu Recall</th><th>Specificity</th><th>Val ROC-AUC</th></tr></thead>
      <tbody>
        ${tuning.map((r) => `<tr><td>${escapeHtml(r.study_group)}</td><td><strong>${escapeHtml(r.variant_label)}</strong></td><td>${formatNum(r.training_time_sec, 1)}</td><td>${formatNum(r.val_macro_f1)}</td><td>${formatNum(r.val_pneumonia_recall)}</td><td>${formatNum(r.val_specificity)}</td><td>${formatNum(r.val_roc_auc)}</td></tr>`).join("")}
      </tbody>
    `;
  }

  // 3. Ablations Table
  const abls = data.ablations || [];
  if (abls.length) {
    $("ablationTable").innerHTML = `
      <thead><tr><th>Ablation Study</th><th>Variant</th><th>Author</th><th>Time (s)</th><th>Val Macro-F1</th><th>Pneu Recall</th><th>Specificity</th><th>Val ROC-AUC</th></tr></thead>
      <tbody>
        ${abls.map((r) => `<tr><td>${escapeHtml(r.study_id)}</td><td><strong>${escapeHtml(r.variant_label)}</strong></td><td>${escapeHtml(r.author)}</td><td>${formatNum(r.training_time_sec, 1)}</td><td>${formatNum(r.val_macro_f1)}</td><td>${formatNum(r.val_pneumonia_recall)}</td><td><strong>${formatNum(r.val_specificity)}</strong></td><td>${formatNum(r.val_roc_auc)}</td></tr>`).join("")}
      </tbody>
    `;
  }

  // 4. Three-Seed Stability
  const s3Test = data.metadata?.three_seed_test_summary || {};
  const s3Val = data.metadata?.three_seed_val_summary || {};
  $("seedSummaryKpis").innerHTML = `
    <div class="kpi-card"><div class="kpi-lbl">Val ROC-AUC (3 Seeds)</div><div class="kpi-val">${formatNum(s3Val.val_roc_auc?.mean)}</div><div class="kpi-sub">&plusmn; ${formatNum(s3Val.val_roc_auc?.std)}</div></div>
    <div class="kpi-card"><div class="kpi-lbl">Test ROC-AUC (3 Seeds)</div><div class="kpi-val">${formatNum(s3Test.roc_auc?.mean)}</div><div class="kpi-sub">&plusmn; ${formatNum(s3Test.roc_auc?.std)}</div></div>
    <div class="kpi-card"><div class="kpi-lbl">Test Recall (Val Thr)</div><div class="kpi-val">${formatNum(s3Test.pneumonia_recall?.mean)}</div><div class="kpi-sub">&plusmn; ${formatNum(s3Test.pneumonia_recall?.std)}</div></div>
    <div class="kpi-card"><div class="kpi-lbl">Mean Fine-Tune Time</div><div class="kpi-val">${formatNum((s3Val.training_time_sec?.mean || 486.6) / 60, 1)} m</div><div class="kpi-sub">All 27 runs strictly &lt; 30 min</div></div>
  `;

  const seeds = data.three_seeds || [];
  if (seeds.length) {
    $("seedsTable").innerHTML = `
      <thead><tr><th>Run ID</th><th>Seed</th><th>Time (s)</th><th>Val Acc</th><th>Val Macro-F1</th><th>Val Recall</th><th>Val Spec</th><th>Val ROC-AUC</th><th>Opt Thr</th></tr></thead>
      <tbody>
        ${seeds.map((r) => `<tr><td>${escapeHtml(r.run_id)}</td><td><strong>${r.random_seed}</strong></td><td>${formatNum(r.training_time_sec, 1)}</td><td>${formatNum(r.val_accuracy)}</td><td>${formatNum(r.val_macro_f1)}</td><td>${formatNum(r.val_pneumonia_recall)}</td><td>${formatNum(r.val_specificity)}</td><td><strong>${formatNum(r.val_roc_auc)}</strong></td><td>${formatNum(r.val_opt_threshold, 2)}</td></tr>`).join("")}
      </tbody>
    `;
  }

  // 5. Error Analysis & TFLite Bonus
  const err = data.error_analysis || {};
  $("errorSummaryCallout").innerHTML = `
    <strong>20-Scan Grad-CAM Error Analysis Findings (Held-Out Test N = ${err.total_test_images || 624}):</strong><br/>
    &bull; Subtype Error Rates at val thr 0.12: <strong>Viral Pneumonia 0.00% (0/148)</strong>, <strong>Bacterial Pneumonia 0.83% (2/242)</strong>, <strong>NORMAL 37.61% (88/234)</strong>.<br/>
    &bull; <strong>Root Cause Discovered:</strong> 16 of 18 inspected False Positives belong to the <code>NORMAL2-IM-*</code> acquisition subgroup.<br/>
    &bull; <strong>Concrete Fix Evaluated:</strong> Recalibrating operating threshold to <code>0.50</code> cuts False Positives by <strong>55.7% (88 &rarr; 39)</strong>, raises Specificity <strong>+20.9 pp (62.4% &rarr; 83.3%)</strong>, and lifts Macro-F1 to <strong>0.9189</strong> while retaining 98.21% Recall.
  `;

  const tfb = data.metadata?.tflite_benchmark || {};
  const entries = Object.entries(tfb);
  if (entries.length) {
    $("tfliteTable").innerHTML = `
      <thead><tr><th>Model Format</th><th>Disk Size (MB)</th><th>Compression</th><th>Single-Image Latency</th><th>Test Macro-F1</th><th>Test ROC-AUC</th></tr></thead>
      <tbody>
        ${entries.map(([k, v]) => `<tr${k.includes("int8") ? ' class="row-hl"' : ""}><td><code>${escapeHtml(k)}</code></td><td>${formatNum(v.size_mb, 2)} MB</td><td>${v.size_reduction_pct ? `-${v.size_reduction_pct}%` : "Baseline"}</td><td>${formatNum(v.single_image_latency_ms, 1)} ms</td><td>${formatNum(v.test_macro_f1)}</td><td><strong>${formatNum(v.test_roc_auc)}</strong></td></tr>`).join("")}
      </tbody>
    `;
  }
}

/* Pure crisp responsive SVG Bar Chart (zero external CDN chart dependency!) */
function renderSvgComparisonChart(rows) {
  const container = $("modelComparisonChart");
  if (!rows.length) return;
  const W = 860, H = 290, padL = 52, padR = 20, padT = 36, padB = 56;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const metrics = [
    { key: "accuracy", label: "Accuracy", color: "#0B1F3A" },
    { key: "pneumonia_recall", label: "Pneu Recall", color: "#1565C0" },
    { key: "specificity", label: "Specificity", color: "#0D9488" },
    { key: "macro_f1", label: "Macro-F1", color: "#E76F51" },
  ];
  const groupW = plotW / rows.length;
  const barW = Math.min(24, (groupW - 24) / metrics.length);

  let gridLines = "";
  for (let v = 0; v <= 10; v += 2) {
    const frac = v / 10;
    const y = padT + plotH * (1 - frac);
    gridLines += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#DCE6F4" stroke-dasharray="4 4"/>`;
    gridLines += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#64748B">${(frac * 100).toFixed(0)}%</text>`;
  }

  let bars = "";
  rows.forEach((r, idx) => {
    const gx = padL + idx * groupW + groupW / 2;
    const totalBarsW = metrics.length * barW + (metrics.length - 1) * 4;
    const startX = gx - totalBarsW / 2;
    metrics.forEach((m, mi) => {
      const val = Math.max(0, Math.min(1, Number(r[m.key]) || 0));
      const bh = val * plotH;
      const bx = startX + mi * (barW + 4);
      const by = padT + plotH - bh;
      bars += `<rect x="${bx}" y="${by}" width="${barW}" height="${bh}" rx="3" fill="${m.color}"><title>${m.label}: ${(val * 100).toFixed(2)}%</title></rect>`;
    });
    const shortLbl = String(r.model)
      .replace("Baseline 1: ", "B1: ")
      .replace("Baseline 2: ", "B2: ")
      .replace("Model A: ", "A: ")
      .replace("Model B: ", "B: ")
      .replace("Model C: ", "C: ")
      .replace(" (thr=0.50)", "");
    bars += `<text x="${gx}" y="${H - 22}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0F172A">${escapeHtml(shortLbl)}</text>`;
  });

  const legend = metrics
    .map(
      (m, i) =>
        `<rect x="${padL + i * 135}" y="10" width="12" height="12" rx="3" fill="${m.color}"/>` +
        `<text x="${padL + i * 135 + 18}" y="20" font-size="11.5" font-weight="600" fill="#334155">${m.label}</text>`
    )
    .join("");

  container.innerHTML = `
    <div style="font-weight:800;font-size:0.92rem;color:#0B1F3A;margin-bottom:8px;">Held-Out Test Comparison: Baselines vs. Custom CNN vs. VGG16 (Threshold = 0.50)</div>
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${legend}${gridLines}${bars}</svg>
  `;
}

/* ---------------- EVENT BINDINGS ---------------- */
document.addEventListener("DOMContentLoaded", () => {
  // Navigation & Drawer
  document.querySelectorAll("[data-nav]").forEach((el) => {
    el.addEventListener("click", () => setPage(el.dataset.nav));
  });
  $("mobileMenuBtn").addEventListener("click", toggleSidebar);
  $("sidebarCloseBtn")?.addEventListener("click", closeSidebar);
  $("sidebarBackdrop")?.addEventListener("click", closeSidebar);

  // Segmented Tabs (About & Performance)
  document.querySelectorAll(".tabs-bar").forEach((bar) => {
    bar.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const card = bar.closest(".card");
        bar.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        card.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
        const pane = $(btn.dataset.tab);
        if (pane) pane.classList.add("active");
      });
    });
  });

  // Dropzone & File Input
  const dz = $("dropzone");
  const fi = $("fileInput");
  $("browseBtn").addEventListener("click", (e) => { e.stopPropagation(); fi.click(); });
  dz.addEventListener("click", () => fi.click());
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    if (e.dataTransfer.files?.length) handleFileChosen(e.dataTransfer.files[0]);
  });
  fi.addEventListener("change", () => {
    if (fi.files?.length) handleFileChosen(fi.files[0]);
  });

  function handleFileChosen(file) {
    state.selectedFile = file;
    state.selectedSampleKey = null;
    document.querySelectorAll(".quick-chip").forEach((b) => b.classList.remove("active"));
    $("selectedFileBadge").textContent = `Uploaded: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    $("selectedFileBadge").classList.remove("hidden");
    runPrediction();
  }

  // Model & Threshold Controls
  $("modelSelect").addEventListener("change", (e) => {
    state.selectedModelId = e.target.value;
    const m = (state.overview?.models || []).find((x) => x.id === state.selectedModelId);
    if (m) updateModelStrip(m);
    if (state.selectedFile || state.selectedSampleKey) runPrediction();
  });

  $("thresholdPresets").querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const val = Number(btn.dataset.thr);
      state.threshold = val;
      $("thresholdSlider").value = val;
      $("thresholdVal").textContent = val.toFixed(2);
      $("thresholdPresets").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      if (state.selectedFile || state.selectedSampleKey) runPrediction();
    });
  });

  $("thresholdSlider").addEventListener("input", (e) => {
    state.threshold = Number(e.target.value);
    $("thresholdVal").textContent = state.threshold.toFixed(2);
    $("thresholdPresets").querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", Math.abs(Number(b.dataset.thr) - state.threshold) < 0.005);
    });
  });
  $("thresholdSlider").addEventListener("change", () => {
    if (state.selectedFile || state.selectedSampleKey) runPrediction();
  });

  $("gradcamToggle").addEventListener("change", (e) => {
    state.includeGradcam = e.target.checked;
    if (state.selectedFile || state.selectedSampleKey) runPrediction();
  });

  $("runAnalysisBtn").addEventListener("click", runPrediction);

  // Original / Grad-CAM View Toggle inside Prediction Card
  $("imgViewToggle").querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.predViewMode = btn.dataset.view;
      syncPredImageView();
    });
  });

  // Download Report & JSON buttons
  function handleDownloadHtml() {
    if (!state.lastAnalysis) return;
    const stem = state.lastAnalysis.source_name.replace(/\.[^.]+$/, "");
    downloadBlob(state.lastAnalysis.report_html, `aiu_xray_report_${stem}.html`, "text/html;charset=utf-8");
  }
  $("downloadHtmlBtn").addEventListener("click", handleDownloadHtml);
  $("resDownloadHtmlBtn").addEventListener("click", handleDownloadHtml);
  $("downloadJsonBtn").addEventListener("click", () => {
    if (!state.lastAnalysis) return;
    const { report_html, original_image_uri, gradcam_image_uri, ...cleanJson } = state.lastAnalysis;
    const stem = state.lastAnalysis.source_name.replace(/\.[^.]+$/, "");
    downloadBlob(JSON.stringify(cleanJson, null, 2), `aiu_xray_result_${stem}.json`, "application/json");
  });

  // Image Lightbox Zoom
  document.addEventListener("click", (e) => {
    if (e.target.matches("img.zoomable, #predImage")) {
      $("lightboxImg").src = e.target.src;
      $("lightbox").classList.remove("hidden");
    }
  });
  $("lightboxClose").addEventListener("click", () => $("lightbox").classList.add("hidden"));
  $("lightbox").addEventListener("click", (e) => {
    if (e.target === $("lightbox")) $("lightbox").classList.add("hidden");
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      $("lightbox").classList.add("hidden");
      closeSidebar();
    }
  });

  initApp();
});
