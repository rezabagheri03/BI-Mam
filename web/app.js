/* BI-Mam workspace: local, dependency-free frontend for the FastAPI app. */
"use strict";

const VIEW_ORDER = ["right_cc", "left_cc", "right_mlo", "left_mlo"];
const BIRADS_ORDER = ["0A", "0B", "0C", "1", "2", "3", "4A", "4B", "4C", "5"];
const MODEL_NAMES = {
  medgemma_4b: "MedGemma 4B",
  llava_med_7b: "LLaVA-Med 7B",
  qwen25_vl_7b: "Qwen2.5-VL 7B",
};

const I18N = {
  en: {
    tagline: "Local mammography report workspace",
    checking: "Checking models…",
    model: "Model",
    tabStudy: "New study",
    tabHistory: "History",
    tabAdmin: "Admin",
    dropTitle: "Drop DICOM files here",
    dropHint: "1–4 views · CC and MLO · right and left",
    browse: "Choose files",
    loadSample: "Load example report",
    run: "Run analysis",
    running: "Running… {s}s",
    clear: "Clear",
    localOnly: "Everything runs on this machine. No image or report data is uploaded to any external service.",
    emptyTitle: "No report yet",
    emptyBody: "Add DICOM images and run the analysis, or load the example report to see the layout.",
    statusOnline: "{n} model(s) ready",
    statusOffline: "Ollama offline — degraded output",
    statusError: "API unreachable",
    historyTitle: "Saved studies",
    historySubtitle: "Reports stored on this machine under data/reports.",
    search: "Search",
    searchPlaceholder: "Patient or BI-RADS",
    refresh: "Refresh",
    colWhen: "When",
    colPatient: "Patient",
    colBirads: "BI-RADS",
    colRouting: "Routing",
    colModel: "Model",
    colActions: "Actions",
    colArtifact: "Artifact",
    colPath: "Path",
    colStatus: "Status",
    colSize: "Size",
    historyEmptyTitle: "No saved studies",
    historyEmptyBody: "Reports you generate appear here automatically.",
    artifactsTitle: "Pipeline artifacts",
    artifactsSubtitle: "Splits, indexes, calibration and checkpoints on disk.",
    calibrationTitle: "Conformal calibration",
    calibrationSubtitle: "Recalibrates prediction sets from validation predictions. Requires the admin token from .env.",
    dataset: "Dataset",
    adminToken: "Admin token",
    runCalibration: "Run calibration",
    downloadJson: "Download JSON",
    open: "Open",
    delete: "Delete",
    confirmDelete: "Delete this saved report?",
    reportTitle: "Study report",
    birads: "BI-RADS",
    suspicion: "Suspicion",
    routing: "Routing",
    predictionSet: "Prediction set",
    coverage: "Coverage target",
    qualityTitle: "Image quality",
    qualityOverall: "Overall",
    adequate: "Adequate",
    inadequate: "Inadequate",
    completenessTitle: "Completeness",
    findingsTitle: "Findings",
    density: "Density",
    uncertaintyTitle: "Uncertainty",
    consistencyTitle: "Consistency",
    explainTitle: "Explainability",
    provenanceTitle: "Provenance",
    drivingView: "Driving view",
    ragExamples: "RAG examples",
    cot: "Chain of thought",
    latency: "Latency",
    gpu: "GPU memory",
    stageErrors: "Stage errors",
    internalConsistency: "Internal consistency",
    contradiction: "Contradiction",
    nli: "NLI check",
    yes: "Yes",
    no: "No",
    none: "None",
    notAvailable: "Not available",
    structuredFindings: "Structured findings",
    noFindings: "No structured findings returned.",
    sampleLoaded: "Example report loaded",
    runDone: "Report generated",
    runFailed: "Processing failed",
    previewFailed: "Could not read that DICOM",
    maxFiles: "A study has at most 4 views",
    replacedView: "Replaced the existing {view} view",
    viewRemoved: "View removed",
    historyLoaded: "History refreshed",
    reportLoaded: "Saved report loaded",
    reportDeleted: "Report deleted",
    deleteFailed: "Could not delete the report",
    artifactsLoaded: "Artifacts refreshed",
    calibrationDone: "Calibration finished",
    calibrationFailed: "Calibration failed",
    tokenRequired: "Enter the admin token",
    noArtifacts: "Nothing found yet — run preprocessing, indexing or training first.",
    found: "Found",
    missing: "Missing",
    views: "Views",
    patient: "Patient",
    studyDate: "Study date",
    reportId: "Report id",
    routingDecision: {
      auto_proceed: "Auto proceed",
      radiologist_review_recommended: "Review recommended",
      radiologist_review_required: "Review required",
      urgent_human_review: "Urgent review",
    },
    qualityClass: {
      adequate: "Adequate",
      blur: "Blur",
      position_error: "Positioning",
      exposure_error: "Exposure",
    },
    viewName: {
      right_cc: "Right CC",
      left_cc: "Left CC",
      right_mlo: "Right MLO",
      left_mlo: "Left MLO",
    },
    validationCaveat: "Research prototype. Not for autonomous diagnosis — every report requires radiologist review.",
  },
  fa: {
    tagline: "فضای کار محلی گزارش ماموگرافی",
    checking: "بررسی مدل‌ها…",
    model: "مدل",
    tabStudy: "مطالعه جدید",
    tabHistory: "تاریخچه",
    tabAdmin: "مدیریت",
    dropTitle: "فایل‌های DICOM را اینجا رها کنید",
    dropHint: "۱ تا ۴ نما · CC و MLO · راست و چپ",
    browse: "انتخاب فایل",
    loadSample: "نمونه گزارش",
    run: "اجرای تحلیل",
    running: "در حال اجرا… {s} ثانیه",
    clear: "پاک کردن",
    localOnly: "همه‌چیز روی همین رایانه اجرا می‌شود؛ هیچ تصویر یا گزارشی به سرویس بیرونی ارسال نمی‌شود.",
    emptyTitle: "هنوز گزارشی نیست",
    emptyBody: "تصاویر DICOM را اضافه و تحلیل را اجرا کنید، یا گزارش نمونه را بارگذاری کنید.",
    statusOnline: "{n} مدل آماده است",
    statusOffline: "Ollama در دسترس نیست — خروجی محدود",
    statusError: "ارتباط با API برقرار نشد",
    historyTitle: "مطالعات ذخیره‌شده",
    historySubtitle: "گزارش‌ها روی همین رایانه در data/reports ذخیره می‌شوند.",
    search: "جستجو",
    searchPlaceholder: "بیمار یا BI-RADS",
    refresh: "به‌روزرسانی",
    colWhen: "زمان",
    colPatient: "بیمار",
    colBirads: "BI-RADS",
    colRouting: "مسیر ارجاع",
    colModel: "مدل",
    colActions: "عملیات",
    colArtifact: "مصنوع",
    colPath: "مسیر",
    colStatus: "وضعیت",
    colSize: "حجم",
    historyEmptyTitle: "مطالعه‌ای ذخیره نشده",
    historyEmptyBody: "گزارش‌های تولیدشده به‌صورت خودکار اینجا ظاهر می‌شوند.",
    artifactsTitle: "مصنوعات خط لوله",
    artifactsSubtitle: "تقسیم‌بندی‌ها، ایندکس‌ها، کالیبراسیون و چک‌پوینت‌ها روی دیسک.",
    calibrationTitle: "کالیبراسیون Conformal",
    calibrationSubtitle: "مجموعه‌های پیش‌بینی را از داده‌های اعتبارسنجی بازکالیبره می‌کند. توکن مدیر از .env لازم است.",
    dataset: "مجموعه داده",
    adminToken: "توکن مدیر",
    runCalibration: "اجرای کالیبراسیون",
    downloadJson: "دریافت JSON",
    open: "باز کردن",
    delete: "حذف",
    confirmDelete: "این گزارش ذخیره‌شده حذف شود؟",
    reportTitle: "گزارش مطالعه",
    birads: "BI-RADS",
    suspicion: "شک",
    routing: "مسیر ارجاع",
    predictionSet: "مجموعه پیش‌بینی",
    coverage: "هدف پوشش",
    qualityTitle: "کیفیت تصویر",
    qualityOverall: "کلی",
    adequate: "قابل قبول",
    inadequate: "نامناسب",
    completenessTitle: "کامل بودن",
    findingsTitle: "یافته‌ها",
    density: "تراکم",
    uncertaintyTitle: "عدم قطعیت",
    consistencyTitle: "سازگاری",
    explainTitle: "تفسیرپذیری",
    provenanceTitle: "منشأ",
    drivingView: "نمای تعیین‌کننده",
    ragExamples: "نمونه‌های RAG",
    cot: "زنجیره استدلال",
    latency: "زمان پردازش",
    gpu: "حافظه GPU",
    stageErrors: "خطاهای مرحله",
    internalConsistency: "سازگاری داخلی",
    contradiction: "تناقض",
    nli: "بررسی NLI",
    yes: "بله",
    no: "خیر",
    none: "هیچ",
    notAvailable: "ناموجود",
    structuredFindings: "یافته‌های ساختاریافته",
    noFindings: "یافته ساختاریافته‌ای برگشت داده نشد.",
    sampleLoaded: "گزارش نمونه بارگذاری شد",
    runDone: "گزارش تولید شد",
    runFailed: "پردازش ناموفق بود",
    previewFailed: "خواندن این DICOM ممکن نشد",
    maxFiles: "هر مطالعه حداکثر ۴ نما دارد",
    replacedView: "نمای {view} جایگزین شد",
    viewRemoved: "نما حذف شد",
    historyLoaded: "تاریخچه به‌روز شد",
    reportLoaded: "گزارش ذخیره‌شده بارگذاری شد",
    reportDeleted: "گزارش حذف شد",
    deleteFailed: "حذف گزارش ممکن نشد",
    artifactsLoaded: "مصنوعات به‌روز شد",
    calibrationDone: "کالیبراسیون انجام شد",
    calibrationFailed: "کالیبراسیون ناموفق بود",
    tokenRequired: "توکن مدیر را وارد کنید",
    noArtifacts: "چیزی یافت نشد — ابتدا پیش‌پردازش، ایندکس یا آموزش را اجرا کنید.",
    found: "موجود",
    missing: "ناموجود",
    views: "نماها",
    patient: "بیمار",
    studyDate: "تاریخ مطالعه",
    reportId: "شناسه گزارش",
    routingDecision: {
      auto_proceed: "ادامه خودکار",
      radiologist_review_recommended: "بازبینی توصیه می‌شود",
      radiologist_review_required: "بازبینی لازم است",
      urgent_human_review: "بررسی فوری",
    },
    qualityClass: {
      adequate: "قابل قبول",
      blur: "تاری",
      position_error: "پوزیشن",
      exposure_error: "نوردهی",
    },
    viewName: {
      right_cc: "راست CC",
      left_cc: "چپ CC",
      right_mlo: "راست MLO",
      left_mlo: "چپ MLO",
    },
    validationCaveat: "نمونه پژوهشی؛ برای تشخیص خودکار نیست — هر گزارش نیازمند بازبینی رادیولوژیست است.",
  },
};

const state = {
  lang: localStorage.getItem("bimam.lang") === "fa" ? "fa" : "en",
  models: [],
  status: null,
  slots: [],
  report: null,
  history: [],
  busy: false,
};

const $ = (selector, root = document) => root.querySelector(selector);

function t(key, vars) {
  const dict = I18N[state.lang] || I18N.en;
  let value = dict[key];
  if (value === undefined) value = I18N.en[key] !== undefined ? I18N.en[key] : key;
  if (typeof value === "string" && vars) {
    value = value.replace(/\{(\w+)\}/g, (_, name) => (vars[name] ?? ""));
  }
  return value;
}

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
    else if (key === "html") node.innerHTML = value; // only used with trusted static markup
    else node.setAttribute(key, value);
  }
  for (const child of [].concat(children)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function toast(message, kind = "info") {
  const host = $("#toasts");
  const node = el("div", { class: `toast ${kind}` }, [el("span", { class: "dot" }), el("span", { text: message })]);
  host.append(node);
  setTimeout(() => {
    node.classList.add("is-leaving");
    node.addEventListener("animationend", () => node.remove(), { once: true });
    setTimeout(() => node.remove(), 400);
  }, 4200);
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (body && body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch { /* not json */ }
    throw new Error(detail);
  }
  return response.json();
}

/* ---------------- language ---------------- */

function applyLanguage(lang) {
  state.lang = lang;
  localStorage.setItem("bimam.lang", lang);
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === "fa" ? "rtl" : "ltr";
  document.querySelectorAll("[data-i18n]").forEach((node) => {
    node.textContent = t(node.dataset.i18n);
  });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((node) => {
    node.setAttribute("placeholder", t(node.dataset.i18nPlaceholder));
  });
  document.querySelectorAll(".lang-toggle button").forEach((button) => {
    const active = button.dataset.lang === lang;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-pressed", String(active));
  });
  renderStatus();
  renderModelOptions();
  renderSlots();
  renderReport(state.report);
  renderHistory();
}

/* ---------------- status & models ---------------- */

function renderStatus() {
  const pill = $("#status-pill");
  const text = $("#status-text");
  if (!state.status) return;
  if (state.status.error) {
    pill.dataset.state = "error";
    text.textContent = t("statusError");
    pill.title = state.status.error;
    return;
  }
  const available = state.status.available_models || [];
  if (available.length > 0) {
    pill.dataset.state = "online";
    text.textContent = t("statusOnline", { n: available.length });
  } else {
    pill.dataset.state = "offline";
    text.textContent = t("statusOffline");
  }
}

function humanizeModel(name) {
  return MODEL_NAMES[name] || String(name).replace(/_/g, " ");
}

function renderModelOptions() {
  const select = $("#model-select");
  if (!select || state.models.length === 0) return;
  const current = select.value || state.models[0];
  select.textContent = "";
  for (const name of state.models) {
    select.append(el("option", { value: name, text: humanizeModel(name) }));
  }
  if (state.models.includes(current)) select.value = current;
}

async function loadHealth() {
  try {
    const [health, models] = await Promise.all([api("/health"), api("/models")]);
    state.status = health;
    state.models = models.models || [];
    renderStatus();
    renderModelOptions();
  } catch (error) {
    state.status = { error: String(error.message || error) };
    renderStatus();
  }
}

/* ---------------- uploads & previews ---------------- */

function viewLabel(view) {
  // Dynamic lookup so the label follows the current language.
  const dict = I18N[state.lang] || I18N.en;
  return (dict.viewName && dict.viewName[view]) || view;
}

async function previewFile(file) {
  const form = new FormData();
  form.append("dicom_file", file, file.name);
  return api("/preview", { method: "POST", body: form });
}

async function addFiles(fileList) {
  const files = Array.from(fileList || []).filter((file) => file.size > 0);
  if (files.length === 0) return;
  const room = 4 - state.slots.length;
  if (files.length > room) toast(t("maxFiles"), "error");

  for (const file of files.slice(0, Math.max(room, 0))) {
    try {
      const info = await previewFile(file);
      const slot = {
        id: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
        file,
        view: info.view_key,
        preview: `data:image/png;base64,${info.png_base64}`,
        patient: info.patient_id,
        studyDate: info.study_date,
      };
      const existing = state.slots.findIndex((item) => item.view === slot.view);
      if (existing >= 0) {
        state.slots[existing] = slot;
        toast(t("replacedView", { view: viewLabel(slot.view) }));
      } else {
        state.slots.push(slot);
        state.slots.sort((a, b) => VIEW_ORDER.indexOf(a.view) - VIEW_ORDER.indexOf(b.view));
      }
    } catch (error) {
      toast(`${file.name}: ${error.message || t("previewFailed")}`, "error");
    }
  }
  renderSlots();
}

function renderSlots() {
  const host = $("#slots");
  host.textContent = "";
  for (const slot of state.slots) {
    const select = el(
      "select",
      {
        "aria-label": "View",
        onchange: (event) => {
          slot.view = event.target.value;
          state.slots.sort((a, b) => VIEW_ORDER.indexOf(a.view) - VIEW_ORDER.indexOf(b.view));
          renderSlots();
        },
      },
      VIEW_ORDER.map((view) => el("option", { value: view, text: viewLabel(view), selected: view === slot.view }))
    );

    host.append(
      el("div", { class: "slot" }, [
        el("img", { src: slot.preview, alt: viewLabel(slot.view) }),
        el("div", { class: "slot-meta" }, [
          el("div", { class: "slot-view", text: viewLabel(slot.view) }),
          el("div", { class: "slot-file", title: slot.file.name, text: `${slot.file.name} · ${slot.patient}` }),
        ]),
        el("div", { class: "slot-actions" }, [
          select,
          el("button", {
            type: "button",
            class: "icon-btn",
            title: t("delete"),
            onclick: () => {
              state.slots = state.slots.filter((item) => item !== slot);
              renderSlots();
            },
            html: "&times;",
          }),
        ]),
      ])
    );
  }
  $("#run-btn").disabled = state.busy || state.slots.length === 0;
  $("#clear-btn").disabled = state.busy || (state.slots.length === 0 && !state.report);
}

function clearWorkspace() {
  state.slots = [];
  state.report = null;
  renderSlots();
  renderReport(null);
}

/* ---------------- run ---------------- */

async function runAnalysis() {
  if (state.busy || state.slots.length === 0) return;
  const button = $("#run-btn");
  const label = $(".btn-label", button);
  const started = Date.now();
  state.busy = true;
  button.disabled = true;
  button.classList.add("is-busy");
  label.textContent = t("running", { s: 0 });
  const timer = setInterval(() => {
    label.textContent = t("running", { s: Math.round((Date.now() - started) / 1000) });
  }, 500);

  try {
    const form = new FormData();
    for (const slot of state.slots) form.append("dicom_files", slot.file, slot.file.name);
    form.append("view_keys", JSON.stringify(state.slots.map((slot) => slot.view)));
    const model = $("#model-select").value;
    if (model) form.append("model_name", model);

    const report = await api("/process-study", { method: "POST", body: form });
    state.report = report;
    renderReport(report);
    toast(`${t("runDone")} · BI-RADS ${report.assessment?.birads ?? "?"}`, "ok");
    loadHistory({ silent: true });
  } catch (error) {
    toast(`${t("runFailed")}: ${error.message || error}`, "error");
  } finally {
    clearInterval(timer);
    state.busy = false;
    button.classList.remove("is-busy");
    button.disabled = state.slots.length === 0;
    label.textContent = t("run");
  }
}

/* ---------------- report ---------------- */

function chipToneForBirads(birads) {
  if (["1", "2"].includes(birads)) return "ok";
  if (birads === "5") return "danger";
  if (["4A", "4B", "4C"].includes(birads)) return "hot";
  if (["0A", "0B", "0C", "3"].includes(birads)) return "warn";
  return "";
}

function biradsTone(birads) {
  if (["1", "2"].includes(birads)) return "tone-ok";
  if (birads === "5") return "tone-danger";
  if (["4A", "4B", "4C"].includes(birads)) return "tone-hot";
  if (["0A", "0B", "0C", "3"].includes(birads)) return "tone-warn";
  return "";
}

function routingTone(routing) {
  if (routing === "auto_proceed") return "ok";
  if (routing === "radiologist_review_recommended") return "warn";
  if (routing === "radiologist_review_required") return "hot";
  if (routing === "urgent_human_review") return "danger";
  return "";
}

function formatDate(value) {
  if (!value) return t("notAvailable");
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString(state.lang === "fa" ? "fa-IR" : undefined);
}

function kvList(rows) {
  return el(
    "dl",
    { class: "kv" },
    rows.flatMap(([key, value]) => [el("dt", { text: key }), el("dd", { text: value ?? t("notAvailable") })])
  );
}

function renderReport(report) {
  const host = $("#report");
  host.textContent = "";
  if (!report) {
    host.append(
      el("div", { class: "empty-state", id: "empty-state" }, [
        el("div", { class: "empty-mark", "aria-hidden": "true", text: "BI" }),
        el("h2", { text: t("emptyTitle") }),
        el("p", { text: t("emptyBody") }),
      ])
    );
    return;
  }

  const meta = report.study_metadata || {};
  const assessment = report.assessment || {};
  const uncertainty = report.uncertainty || {};
  const provenance = report.provenance || {};

  const head = el("header", { class: "report-head" }, [
    el("div", { class: "report-title" }, [
      el("h2", { text: t("reportTitle") }),
      el("span", { class: "meta", text: `${t("patient")}: ${meta.patient_id || "?"} · ${t("studyDate")}: ${meta.study_date || "—"} · ${t("reportId")}: ${report.report_id || "—"}` }),
    ]),
    el("div", { class: "report-tools" }, [
      el("button", {
        type: "button",
        class: "btn ghost small",
        text: t("downloadJson"),
        onclick: () => downloadReport(report),
      }),
    ]),
  ]);

  const hero = el("div", { class: "hero" }, [
    el("div", { class: `birads-card ${biradsTone(assessment.birads)}` }, [
      el("span", { class: "label", text: t("birads") }),
      el("span", { class: "birads-value", text: assessment.birads || "—" }),
      el("span", { class: "sub", text: assessment.suspicion || "" }),
      el("div", { class: "chips" }, [
        el("span", { class: `chip ${routingTone(uncertainty.routing_decision)}`, text: t("routingDecision")[uncertainty.routing_decision] || uncertainty.routing_decision || "—" }),
      ]),
    ]),
    el("div", { class: "card" }, [
      el("div", { class: "card-head" }, [el("h3", { text: t("uncertaintyTitle") })]),
      el("div", { class: "chips" }, [
        el("span", { class: "chip", text: `${t("coverage")}: ${uncertainty.conformal_coverage_target ?? "—"}` }),
        ...(uncertainty.prediction_set || []).map((item) => el("span", { class: "chip ok", text: `BI-RADS ${item}` })),
      ]),
      renderProbabilityBars(uncertainty),
    ]),
  ]);

  const quality = report.image_quality || {};
  const qualityCard = el("section", { class: "card" }, [
    el("div", { class: "card-head" }, [
      el("h3", { text: t("qualityTitle") }),
      el("span", { class: `chip ${quality.overall_adequate ? "ok" : "danger"}`, text: quality.overall_adequate ? t("adequate") : t("inadequate") }),
    ]),
    el(
      "div",
      { class: "quality-list" },
      Object.entries(quality.per_view_quality || {}).map(([view, data]) => {
        const qualityLabel = (t("qualityClass") || {})[data.quality_class] || data.quality_class;
        return el("div", { class: "quality-row" }, [
          el("span", { class: "quality-view", text: viewLabel(view) }),
          el("span", { class: "chip", text: `${qualityLabel} · ${Math.round((data.confidence || 0) * 100)}%` }),
        ]);
      })
    ),
  ]);

  const completeness = report.completeness_assessment || {};
  const completenessCard = el("section", { class: "card" }, [
    el("div", { class: "card-head" }, [el("h3", { text: t("completenessTitle") })]),
    el("div", { class: "chips" }, [
      el("span", { class: `chip ${completeness.birads_0a ? "danger" : ""}`, text: `0A ${completeness.birads_0a ? t("yes") : t("no")}` }),
      el("span", { class: `chip ${completeness.birads_0b ? "warn" : ""}`, text: `0B ${completeness.birads_0b ? t("yes") : t("no")}` }),
      el("span", { class: `chip ${completeness.birads_0c ? "warn" : ""}`, text: `0C ${completeness.birads_0c ? t("yes") : t("no")}` }),
      el("span", { class: `chip ${completeness.proceed ? "ok" : "warn"}`, text: completeness.proceed ? t("yes") : t("no") }),
    ]),
    completeness.birads_0a_reason ? el("p", { class: "muted", text: completeness.birads_0a_reason }) : null,
    completeness.birads_0b_reason ? el("p", { class: "muted", text: completeness.birads_0b_reason }) : null,
    completeness.birads_0c_additional_imaging ? el("p", { class: "muted", text: `${completeness.birads_0c_additional_imaging} · ${completeness.birads_0c_target_region || ""}` }) : null,
  ]);

  const findings = report.findings || {};
  const structured = findings.structured_findings || [];
  const findingsCard = el("section", { class: "card" }, [
    el("div", { class: "card-head" }, [
      el("h3", { text: t("findingsTitle") }),
      findings.density ? el("span", { class: "chip", text: `${t("density")} ${findings.density}` }) : null,
    ]),
    el("p", { class: "narrative", text: findings.narrative || t("notAvailable") }),
    structured.length === 0
      ? el("p", { class: "muted", text: t("noFindings") })
      : el(
          "div",
          { class: "structured-list" },
          structured.map((finding) =>
            el("div", { class: "structured-item" }, [
              el("h4", { text: finding.finding_type || "finding" }),
              el("p", { class: "muted", text: [finding.view && viewLabel(finding.view), finding.location].filter(Boolean).join(" · ") || "—" }),
            ])
          )
        ),
  ]);

  const consistency = report.consistency_check || {};
  const consistencyCard = el("section", { class: "card" }, [
    el("div", { class: "card-head" }, [el("h3", { text: t("consistencyTitle") })]),
    kvList([
      [t("internalConsistency"), consistency.internal_consistency ? t("yes") : t("no")],
      [t("contradiction"), consistency.contradiction_type || t("none")],
      [t("nli"), consistency.nli_check_performed ? t("yes") : t("no")],
    ]),
  ]);

  const explain = report.explainability || {};
  const explainCard = el("section", { class: "card" }, [
    el("div", { class: "card-head" }, [el("h3", { text: t("explainTitle") })]),
    kvList([
      [t("drivingView"), explain.driving_view ? viewLabel(explain.driving_view) : t("notAvailable")],
      [t("ragExamples"), (explain.rag_examples_used || []).length],
    ]),
    (explain.rag_examples_used || []).length
      ? el("p", { class: "muted", text: explain.rag_examples_used.map((item) => String(item).slice(0, 120)).join(" · ") })
      : null,
  ]);

  const stageErrors = provenance.stage_errors || {};
  const provenanceCard = el("section", { class: "card" }, [
    el("div", { class: "card-head" }, [el("h3", { text: t("provenanceTitle") })]),
    kvList([
      [t("model"), humanizeModel(provenance.model_name)],
      ["Prompt", provenance.prompt_template || "—"],
      [t("latency"), provenance.processing_time_seconds != null ? `${Number(provenance.processing_time_seconds).toFixed(1)} s` : "—"],
      [t("gpu"), provenance.gpu_memory_mb != null ? `${Math.round(provenance.gpu_memory_mb)} MB` : "—"],
      [t("cot"), provenance.cot_used ? t("yes") : t("no")],
      [t("stageErrors"), Object.keys(stageErrors).length ? Object.entries(stageErrors).map(([k, v]) => `${k}: ${v}`).join(" · ") : t("none")],
    ]),
    el("details", { class: "raw" }, [
      el("summary", { text: "Raw JSON" }),
      el("pre", { class: "code-output", text: JSON.stringify(report, null, 2) }),
    ]),
  ]);

  const sheet = el("div", { class: "report-sheet" }, [
    head,
    hero,
    el("div", { class: "cards" }, [findingsCard, qualityCard, completenessCard, consistencyCard, explainCard, provenanceCard]),
    el("p", { class: "fineprint", text: t("validationCaveat") }),
  ]);
  host.append(sheet);
}

function renderProbabilityBars(uncertainty) {
  const probs = uncertainty.class_probabilities;
  if (!probs) return el("p", { class: "muted", text: t("notAvailable") });
  const predicted = new Set(uncertainty.prediction_set || []);
  const rows = BIRADS_ORDER.map((label, index) => {
    const value = Number(probs[String(index)] ?? 0);
    return el("div", { class: "bar-row" }, [
      el("span", { class: "bar-label", text: label }),
      el("div", { class: "bar-track" }, [
        el("div", { class: `bar-fill ${predicted.has(label) ? "is-predicted" : ""}`, style: `width:${Math.max(0, Math.min(100, value * 100))}%` }),
      ]),
      el("span", { class: "bar-value", text: `${(value * 100).toFixed(1)}%` }),
    ]);
  });
  return el("div", { class: "bars" }, rows);
}

function downloadReport(report) {
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = el("a", { href: url, download: `bimam_${report.study_metadata?.patient_id || "report"}_${report.report_id || "latest"}.json` });
  document.body.append(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

/* ---------------- history ---------------- */

async function loadHistory({ silent = false } = {}) {
  try {
    const data = await api("/history");
    state.history = data.reports || [];
    renderHistory();
    if (!silent) toast(t("historyLoaded"), "ok");
  } catch (error) {
    toast(`${t("runFailed")}: ${error.message || error}`, "error");
  }
}

function renderHistory() {
  const body = $("#history-body");
  if (!body) return;
  const query = ($("#history-search")?.value || "").trim().toLowerCase();
  const rows = state.history.filter((item) => {
    if (!query) return true;
    return [item.patient_id, item.birads, item.model_name].filter(Boolean).some((value) => String(value).toLowerCase().includes(query));
  });

  body.textContent = "";
  $("#history-empty").hidden = rows.length > 0;
  $("#history-table").hidden = rows.length === 0;

  for (const item of rows) {
    const row = el("tr", {}, [
      el("td", { text: formatDate(item.created_at) }),
      el("td", { text: item.patient_id || "—" }),
      el("td", {}, [el("span", { class: `chip ${chipToneForBirads(item.birads)}`, text: item.birads || "—" })]),
      el("td", { text: (t("routingDecision") || {})[item.routing_decision] || item.routing_decision || "—" }),
      el("td", { text: humanizeModel(item.model_name) }),
      el("td", { class: "col-actions" }, [
        el("div", { class: "row-actions" }, [
          el("button", { type: "button", class: "btn ghost small", text: t("open"), onclick: () => openHistory(item.id) }),
          el("button", {
            type: "button",
            class: "btn ghost small",
            text: t("delete"),
            onclick: async () => {
              if (!confirm(t("confirmDelete"))) return;
              try {
                await api(`/history/${encodeURIComponent(item.id)}`, { method: "DELETE" });
                state.history = state.history.filter((entry) => entry.id !== item.id);
                renderHistory();
                toast(t("reportDeleted"), "ok");
              } catch (error) {
                toast(`${t("deleteFailed")}: ${error.message || error}`, "error");
              }
            },
          }),
        ]),
      ]),
    ]);
    body.append(row);
  }
}

async function openHistory(id) {
  try {
    const report = await api(`/history/${encodeURIComponent(id)}`);
    state.report = report;
    setTab("study");
    renderReport(report);
    toast(t("reportLoaded"), "ok");
  } catch (error) {
    toast(`${t("runFailed")}: ${error.message || error}`, "error");
  }
}

/* ---------------- admin ---------------- */

function formatBytes(bytes) {
  if (bytes == null) return "—";
  const units = ["B", "KB", "MB", "GB"];
  let value = Number(bytes);
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(value >= 10 || unit === 0 ? 0 : 1)} ${units[unit]}`;
}

async function loadArtifacts({ silent = false } = {}) {
  try {
    const data = await api("/admin/artifacts");
    const body = $("#artifacts-body");
    body.textContent = "";
    const artifacts = data.artifacts || [];
    for (const artifact of artifacts) {
      body.append(
        el("tr", {}, [
          el("td", { text: artifact.label }),
          el("td", { class: "mono", text: artifact.path }),
          el("td", {}, [
            el("span", { class: `chip ${artifact.exists ? "ok" : "warn"}`, text: artifact.exists ? t("found") : t("missing") }),
          ]),
          el("td", { text: artifact.exists ? formatBytes(artifact.size_bytes) : "—" }),
        ])
      );
    }
    if (artifacts.length === 0) {
      body.append(el("tr", {}, [el("td", { colspan: "4", class: "muted", text: t("noArtifacts") })]));
    }
    if (!silent) toast(t("artifactsLoaded"), "ok");
  } catch (error) {
    toast(`${t("runFailed")}: ${error.message || error}`, "error");
  }
}

async function runCalibration(event) {
  event.preventDefault();
  const token = $("#calibration-token").value.trim();
  const output = $("#calibration-output");
  if (!token) {
    toast(t("tokenRequired"), "error");
    return;
  }
  const button = $("#calibration-submit");
  button.disabled = true;
  output.hidden = false;
  output.textContent = "…";
  try {
    const body = new URLSearchParams();
    body.set("dataset_name", $("#calibration-dataset").value);
    body.set("admin_token", token);
    const result = await api("/calibrate", { method: "POST", headers: { "Content-Type": "application/x-www-form-urlencoded" }, body });
    output.textContent = JSON.stringify(result, null, 2);
    toast(result.status === "calibration_complete" ? t("calibrationDone") : result.message || t("calibrationFailed"), result.status === "calibration_complete" ? "ok" : "error");
    loadArtifacts({ silent: true });
  } catch (error) {
    output.textContent = String(error.message || error);
    toast(`${t("calibrationFailed")}: ${error.message || error}`, "error");
  } finally {
    button.disabled = false;
  }
}

/* ---------------- tabs & wiring ---------------- */

function setTab(name) {
  document.querySelectorAll(".tabs [role=tab]").forEach((button) => {
    button.setAttribute("aria-selected", String(button.dataset.tab === name));
  });
  document.querySelectorAll(".panel").forEach((panel) => {
    panel.hidden = panel.id !== `panel-${name}`;
    panel.classList.toggle("is-active", panel.id === `panel-${name}`);
  });
  if (name === "history") loadHistory({ silent: true });
  if (name === "admin") loadArtifacts({ silent: true });
}

function wireEvents() {
  document.querySelectorAll(".tabs [role=tab]").forEach((button) => {
    button.addEventListener("click", () => setTab(button.dataset.tab));
  });

  document.querySelectorAll(".lang-toggle button").forEach((button) => {
    button.addEventListener("click", () => applyLanguage(button.dataset.lang));
  });

  const dropzone = $("#dropzone");
  const fileInput = $("#file-input");
  const openPicker = () => fileInput.click();

  dropzone.addEventListener("click", (event) => {
    if (event.target.closest("button")) return;
    openPicker();
  });
  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      openPicker();
    }
  });
  $("#browse-btn").addEventListener("click", openPicker);
  fileInput.addEventListener("change", async () => {
    await addFiles(fileInput.files);
    fileInput.value = "";
  });

  for (const type of ["dragenter", "dragover"]) {
    dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      dropzone.classList.add("is-dragging");
    });
  }
  for (const type of ["dragleave", "drop"]) {
    dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      dropzone.classList.remove("is-dragging");
    });
  }
  dropzone.addEventListener("drop", (event) => addFiles(event.dataTransfer.files));

  $("#run-btn").addEventListener("click", runAnalysis);
  $("#clear-btn").addEventListener("click", clearWorkspace);
  $("#sample-btn").addEventListener("click", async () => {
    try {
      const sample = await api("/sample");
      state.report = sample;
      renderReport(sample);
      toast(t("sampleLoaded"), "ok");
    } catch (error) {
      toast(`${t("runFailed")}: ${error.message || error}`, "error");
    }
  });

  $("#history-refresh").addEventListener("click", () => loadHistory());
  $("#history-search").addEventListener("input", renderHistory);
  $("#artifacts-refresh").addEventListener("click", () => loadArtifacts());
  $("#calibration-form").addEventListener("submit", runCalibration);

  setInterval(loadHealth, 30000);
}

function init() {
  applyLanguage(state.lang);
  wireEvents();
  loadHealth();
  loadHistory({ silent: true });
}

init();
