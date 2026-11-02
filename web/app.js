/* BI-Mam workstation: local, dependency-free frontend. */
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
    subtitle: "Mammography workstation",
    checking: "Checking",
    model: "Model",
    tabStudy: "Study",
    tabHistory: "History",
    tabAdmin: "Admin",
    intake: "Study intake",
    viewsHint: "1–4 views",
    viewsCount: "{n} views",
    run: "Run analysis",
    running: "Analyzing · {s}s",
    clear: "Clear",
    sample: "Load example report",
    privacy: "Local only — no image or report leaves this machine.",
    emptyKicker: "No study loaded",
    emptyTitle: "Awaiting a study.",
    emptyBody: "Drop DICOM files into the four frames, or load the example report to see the layout.",
    loadingKicker: "Analyzing study",
    loadingTitle: "Reading the images.",
    loadingNote: "Local inference · no external calls",
    elapsed: "{s}s elapsed",
    sheetKicker: "Mammography · BI-RADS assessment",
    sheetTitle: "Study report",
    patient: "Patient",
    study: "Study",
    reportId: "Report",
    birads: "BI-RADS",
    suspicion: "Suspicion",
    routing: "Routing",
    predictionSet: "Prediction set",
    coverage: "Coverage target",
    downloadJson: "Download JSON",
    findings: "Findings",
    density: "Density",
    quality: "Image quality",
    completeness: "Completeness",
    uncertainty: "Uncertainty",
    consistency: "Consistency",
    explainability: "Explainability",
    provenance: "Provenance",
    probabilities: "Class probabilities",
    yes: "Yes",
    no: "No",
    proceed: "Proceed",
    adequate: "Adequate",
    inadequate: "Inadequate",
    suspicionMap: {
      healthy: "Healthy",
      benign: "Benign",
      probably_benign: "Probably benign",
      suspicious: "Suspicious",
      highly_suspicious: "Highly suspicious",
      incomplete: "Incomplete",
    },
    none: "None",
    notAvailable: "Not available",
    structured: "Structured findings",
    noFindings: "No structured findings returned.",
    internalConsistency: "Internal consistency",
    contradiction: "Contradiction",
    nli: "NLI check",
    drivingView: "Driving view",
    ragExamples: "RAG examples",
    cot: "Chain of thought",
    latency: "Latency",
    gpu: "GPU memory",
    stageErrors: "Stage errors",
    validationCaveat: "Research prototype. Not for autonomous diagnosis — every report requires radiologist review.",
    historyTitle: "Saved studies",
    historySubtitle: "Reports are kept on this machine under data/reports.",
    searchPlaceholder: "Patient or BI-RADS",
    refresh: "Refresh",
    colWhen: "When",
    colPatient: "Patient",
    colBirads: "BI-RADS",
    colRouting: "Routing",
    colModel: "Model",
    colActions: "Actions",
    open: "Open",
    delete: "Delete",
    confirmDelete: "Delete this saved report?",
    historyEmpty: "No saved studies yet.",
    historyEmptyKicker: "Nothing saved",
    historyEmptyBody: "Reports you generate appear here automatically.",
    artifactsTitle: "Pipeline artifacts",
    artifactsSubtitle: "Splits, indexes, calibration and checkpoints on disk.",
    calibrationTitle: "Conformal calibration",
    calibrationSubtitle: "Rebuild prediction sets from validation predictions. Requires the admin token from .env.",
    dataset: "Dataset",
    adminToken: "Admin token",
    runCalibration: "Run calibration",
    found: "Present",
    missing: "Missing",
    noArtifacts: "Nothing found yet — run preprocessing, indexing or training first.",
    statusOnline: "{n} models ready",
    statusOffline: "Ollama offline",
    statusError: "API unreachable",
    sampleLoaded: "Example report loaded",
    runDone: "Report generated",
    runFailed: "Processing failed",
    previewFailed: "Could not read that DICOM",
    maxFiles: "A study has at most 4 views",
    replacedView: "Replaced the {view} view",
    historyLoaded: "History refreshed",
    reportLoaded: "Saved report loaded",
    reportDeleted: "Report deleted",
    deleteFailed: "Could not delete the report",
    artifactsLoaded: "Artifacts refreshed",
    calibrationDone: "Calibration finished",
    calibrationFailed: "Calibration failed",
    tokenRequired: "Enter the admin token",
    routes: {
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
  },
  fa: {
    subtitle: "ایستگاه ماموگرافی",
    checking: "بررسی",
    model: "مدل",
    tabStudy: "مطالعه",
    tabHistory: "تاریخچه",
    tabAdmin: "مدیریت",
    intake: "پذیرش مطالعه",
    viewsHint: "۱ تا ۴ نما",
    viewsCount: "{n} نما",
    run: "اجرای تحلیل",
    running: "در حال تحلیل · {s} ثانیه",
    clear: "پاک کردن",
    sample: "بارگذاری گزارش نمونه",
    privacy: "محلی — هیچ تصویر یا گزارشی از این دستگاه خارج نمی‌شود.",
    emptyKicker: "مطالعه‌ای بارگذاری نشده",
    emptyTitle: "در انتظار مطالعه.",
    emptyBody: "فایل‌های DICOM را در چهار کادر رها کنید یا گزارش نمونه را بارگذاری کنید.",
    loadingKicker: "تحلیل مطالعه",
    loadingTitle: "در حال خواندن تصاویر.",
    loadingNote: "استنتاج محلی · بدون تماس بیرونی",
    elapsed: "{s} ثانیه",
    sheetKicker: "ماموگرافی · ارزیابی BI-RADS",
    sheetTitle: "گزارش مطالعه",
    patient: "بیمار",
    study: "مطالعه",
    reportId: "گزارش",
    birads: "BI-RADS",
    suspicion: "شک",
    routing: "مسیر ارجاع",
    predictionSet: "مجموعه پیش‌بینی",
    coverage: "هدف پوشش",
    downloadJson: "دریافت JSON",
    findings: "یافته‌ها",
    density: "تراکم",
    quality: "کیفیت تصویر",
    completeness: "کامل بودن",
    uncertainty: "عدم قطعیت",
    consistency: "سازگاری",
    explainability: "تفسیرپذیری",
    provenance: "منشأ",
    probabilities: "احتمال کلاس‌ها",
    yes: "بله",
    no: "خیر",
    proceed: "ادامه",
    adequate: "قابل قبول",
    inadequate: "نامناسب",
    suspicionMap: {
      healthy: "سالم",
      benign: "خوش‌خیم",
      probably_benign: "احتمالاً خوش‌خیم",
      suspicious: "مشکوک",
      highly_suspicious: "بسیار مشکوک",
      incomplete: "ناقص",
    },
    none: "هیچ",
    notAvailable: "ناموجود",
    structured: "یافته‌های ساختاریافته",
    noFindings: "یافته ساختاریافته‌ای برگشت داده نشد.",
    internalConsistency: "سازگاری داخلی",
    contradiction: "تناقض",
    nli: "بررسی NLI",
    drivingView: "نمای تعیین‌کننده",
    ragExamples: "نمونه‌های RAG",
    cot: "زنجیره استدلال",
    latency: "زمان پردازش",
    gpu: "حافظه GPU",
    stageErrors: "خطاهای مرحله",
    validationCaveat: "نمونه پژوهشی؛ برای تشخیص خودکار نیست — هر گزارش نیازمند بازبینی رادیولوژیست است.",
    historyTitle: "مطالعات ذخیره‌شده",
    historySubtitle: "گزارش‌ها روی همین دستگاه در data/reports نگهداری می‌شوند.",
    searchPlaceholder: "بیمار یا BI-RADS",
    refresh: "به‌روزرسانی",
    colWhen: "زمان",
    colPatient: "بیمار",
    colBirads: "BI-RADS",
    colRouting: "مسیر ارجاع",
    colModel: "مدل",
    colActions: "عملیات",
    open: "باز کردن",
    delete: "حذف",
    confirmDelete: "این گزارش حذف شود؟",
    historyEmpty: "هنوز مطالعه‌ای ذخیره نشده است.",
    historyEmptyKicker: "چیزی ذخیره نشده",
    historyEmptyBody: "گزارش‌های تولیدشده به‌صورت خودکار اینجا ظاهر می‌شوند.",
    artifactsTitle: "مصنوعات خط لوله",
    artifactsSubtitle: "تقسیم‌بندی‌ها، ایندکس‌ها، کالیبراسیون و چک‌پوینت‌ها روی دیسک.",
    calibrationTitle: "کالیبراسیون Conformal",
    calibrationSubtitle: "بازسازی مجموعه‌های پیش‌بینی از داده‌های اعتبارسنجی. توکن مدیر از .env لازم است.",
    dataset: "مجموعه داده",
    adminToken: "توکن مدیر",
    runCalibration: "اجرای کالیبراسیون",
    found: "موجود",
    missing: "ناموجود",
    noArtifacts: "چیزی یافت نشد — ابتدا پیش‌پردازش، ایندکس یا آموزش را اجرا کنید.",
    statusOnline: "{n} مدل آماده",
    statusOffline: "Ollama آفلاین",
    statusError: "API در دسترس نیست",
    sampleLoaded: "گزارش نمونه بارگذاری شد",
    runDone: "گزارش تولید شد",
    runFailed: "پردازش ناموفق بود",
    previewFailed: "خواندن این DICOM ممکن نشد",
    maxFiles: "هر مطالعه حداکثر ۴ نما دارد",
    replacedView: "نمای {view} جایگزین شد",
    historyLoaded: "تاریخچه به‌روز شد",
    reportLoaded: "گزارش ذخیره‌شده بارگذاری شد",
    reportDeleted: "گزارش حذف شد",
    deleteFailed: "حذف گزارش ممکن نشد",
    artifactsLoaded: "مصنوعات به‌روز شد",
    calibrationDone: "کالیبراسیون انجام شد",
    calibrationFailed: "کالیبراسیون ناموفق بود",
    tokenRequired: "توکن مدیر را وارد کنید",
    routes: {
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
  },
};

const state = {
  lang: localStorage.getItem("bimam.lang") === "fa" ? "fa" : "en",
  models: [],
  status: null,
  slots: [],
  report: null,
  lastReport: null,
  history: [],
  artifacts: [],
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
    else node.setAttribute(key, value);
  }
  for (const child of [].concat(children)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function toast(message, kind = "") {
  const host = $("#toasts");
  const node = el("div", { class: `toast ${kind}` }, [
    el("span", { class: "mark" }),
    el("span", { text: message }),
  ]);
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
  document.querySelectorAll(".lang button").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.lang === lang));
  });
  renderStatus();
  renderModelOptions();
  renderFrames();
  renderReport(state.report);
  renderHistory();
  renderArtifacts();
}

/* ---------------- status & models ---------------- */

function renderStatus() {
  const pill = $("#status-pill");
  if (!state.status) return;
  if (state.status.error) {
    pill.dataset.state = "error";
    $("#status-text").textContent = t("statusError");
    pill.title = state.status.error;
    return;
  }
  const available = state.status.available_models || [];
  pill.dataset.state = available.length > 0 ? "online" : "offline";
  $("#status-text").textContent = available.length > 0 ? t("statusOnline", { n: available.length }) : t("statusOffline");
}

function humanizeModel(name) {
  return MODEL_NAMES[name] || String(name || "").replace(/_/g, " ");
}

function renderModelOptions() {
  const select = $("#model-select");
  if (!select || state.models.length === 0) return;
  const current = select.value || state.models[0];
  select.textContent = "";
  for (const name of state.models) select.append(el("option", { value: name, text: humanizeModel(name) }));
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

/* ---------------- intake frames ---------------- */

function viewLabel(view) {
  const dict = I18N[state.lang] || I18N.en;
  return (dict.viewName && dict.viewName[view]) || view;
}

function openPicker() {
  $("#file-input").click();
}

async function previewFile(file) {
  const form = new FormData();
  form.append("dicom_file", file, file.name);
  return api("/preview", { method: "POST", body: form });
}

async function addFiles(fileList) {
  const files = Array.from(fileList || []).filter((file) => file.size > 0);
  if (files.length === 0) return;
  for (const file of files) {
    try {
      const info = await previewFile(file);
      const slot = {
        file,
        view: info.view_key,
        preview: `data:image/png;base64,${info.png_base64}`,
        patient: info.patient_id,
      };
      const existing = state.slots.findIndex((item) => item.view === slot.view);
      if (existing < 0 && state.slots.length >= 4) {
        toast(t("maxFiles"), "error");
        continue;
      }
      if (existing >= 0) {
        state.slots[existing] = slot;
        toast(t("replacedView", { view: viewLabel(slot.view) }));
      } else {
        state.slots.push(slot);
      }
    } catch (error) {
      toast(`${file.name} — ${t("previewFailed")}`, "error");
    }
  }
  renderFrames();
  syncActions();
}

function moveSlot(slot, view) {
  if (slot.view === view) return;
  const occupant = state.slots.find((item) => item !== slot && item.view === view);
  if (occupant) occupant.view = slot.view;
  slot.view = view;
  renderFrames();
}

function renderFrames() {
  const host = $("#frames");
  const input = $("#file-input");
  host.querySelectorAll(".frame").forEach((node) => node.remove());

  for (const view of VIEW_ORDER) {
    const slot = state.slots.find((item) => item.view === view);
    const frame = el("figure", { class: `frame ${slot ? "is-loaded" : ""}`, dataset: { view } });

    const body = el("div", {
      class: "frame-body",
      role: slot ? "presentation" : "button",
      tabindex: slot ? "-1" : "0",
      "aria-label": slot ? viewLabel(view) : `${t("intake")} — ${viewLabel(view)}`,
      onclick: slot ? null : openPicker,
      onkeydown: slot ? null : (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          openPicker();
        }
      },
    });

    if (slot) {
      body.append(el("img", { src: slot.preview, alt: viewLabel(view) }));
    } else {
      body.append(
        el("div", { class: "frame-empty" }, [
          el("span", { class: "frame-plus", text: "+" }),
          el("span", { class: "frame-label", text: viewLabel(view) }),
        ])
      );
    }
    frame.append(body);

    const caption = el("figcaption", { class: "frame-caption" });
    if (slot) {
      const select = el(
        "select",
        {
          class: "view-select",
          "aria-label": `${t("intake")} — ${viewLabel(view)}`,
          onchange: (event) => moveSlot(slot, event.target.value),
        },
        VIEW_ORDER.map((option) => el("option", { value: option, text: viewLabel(option), selected: option === slot.view }))
      );
      caption.append(
        el("div", { class: "frame-caption-row" }, [
          select,
          el("button", {
            type: "button",
            class: "frame-remove",
            title: t("delete"),
            "aria-label": `${t("delete")} ${viewLabel(view)}`,
            text: "×",
            onclick: () => {
              state.slots = state.slots.filter((item) => item !== slot);
              renderFrames();
              syncActions();
            },
          }),
        ]),
        el("span", { class: "file", title: slot.file.name, text: slot.file.name })
      );
      frame.append(caption);
    }
    host.append(frame);
  }

  if (input) host.append(input);
}

function syncActions() {
  $("#run-btn").disabled = state.busy || state.slots.length === 0;
  $("#clear-btn").disabled = state.busy || (state.slots.length === 0 && !state.report);
}

/* ---------------- analysis ---------------- */

async function runAnalysis() {
  if (state.busy || state.slots.length === 0) return;
  const button = $("#run-btn");
  const label = $(".btn-label", button);
  const started = Date.now();
  state.busy = true;
  button.classList.add("is-busy");
  syncActions();
  renderLoading(0);
  label.textContent = t("running", { s: 0 });
  const timer = setInterval(() => {
    const seconds = Math.round((Date.now() - started) / 1000);
    label.textContent = t("running", { s: seconds });
    updateLoadingClock(seconds);
  }, 500);

  try {
    const form = new FormData();
    for (const slot of state.slots) form.append("dicom_files", slot.file, slot.file.name);
    form.append("view_keys", JSON.stringify(state.slots.map((slot) => slot.view)));
    const model = $("#model-select").value;
    if (model) form.append("model_name", model);

    const report = await api("/process-study", { method: "POST", body: form });
    state.report = report;
    state.lastReport = report;
    renderReport(report);
    toast(`${t("runDone")} · BI-RADS ${report.assessment?.birads ?? "?"}`, "ok");
    loadHistory({ silent: true });
  } catch (error) {
    renderReport(state.lastReport);
    toast(`${t("runFailed")} — ${error.message || error}`, "error");
  } finally {
    clearInterval(timer);
    state.busy = false;
    button.classList.remove("is-busy");
    label.textContent = t("run");
    syncActions();
  }
}

/* ---------------- report ---------------- */

function biradsTone(birads) {
  if (["1", "2"].includes(birads)) return "tone-ok";
  if (birads === "5") return "tone-danger";
  if (["4A", "4B", "4C"].includes(birads)) return "tone-hot";
  if (["0A", "0B", "0C", "3"].includes(birads)) return "tone-warn";
  return "";
}

function routeTone(route) {
  if (route === "auto_proceed") return "ok";
  if (route === "radiologist_review_recommended") return "warn";
  if (route === "radiologist_review_required") return "hot";
  if (route === "urgent_human_review") return "danger";
  return "";
}

function formatDate(value, withTime = true) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  const locale = state.lang === "fa" ? "fa-IR" : undefined;
  return withTime ? date.toLocaleString(locale) : date.toLocaleDateString(locale);
}

function suspicionLabel(value) {
  if (!value) return "—";
  const map = t("suspicionMap") || {};
  return map[value] || String(value).replace(/_/g, " ");
}

function pct(value) {
  return `${(Number(value || 0) * 100).toFixed(1)}%`;
}

function num(value) {
  const locale = state.lang === "fa" ? "fa-IR" : undefined;
  return Number(value).toLocaleString(locale);
}

function renderPlaceholder(kicker, title, body) {
  return el("div", { class: "placeholder" }, [
    el("span", { class: "micro", text: kicker }),
    el("h2", { text: title }),
    el("p", { text: body }),
  ]);
}

function renderLoading(seconds) {
  const host = $("#report");
  host.textContent = "";
  host.append(
    el("div", { class: "loading-sheet" }, [
      el("div", { class: "loading-copy" }, [
        el("span", { class: "micro", text: t("loadingKicker") }),
        el("h2", { text: t("loadingTitle") }),
        el("p", { class: "micro", text: t("loadingNote") }),
      ]),
      el("div", { class: "loading-foot" }, [
        el("div", { class: "progress" }, [el("span")]),
        el("div", { class: "loading-meta" }, [
          el("span", { id: "loading-clock", text: t("elapsed", { s: seconds }) }),
          el("span", { text: humanizeModel($("#model-select").value) }),
        ]),
      ]),
    ])
  );
}

function updateLoadingClock(seconds) {
  const clock = $("#loading-clock");
  if (clock) clock.textContent = t("elapsed", { s: seconds });
}

function listRow(left, right, tone = "") {
  return el("div", { class: "list-row" }, [
    el("span", { class: "left", text: left }),
    el("span", { class: `right ${tone}`, text: right }),
  ]);
}

function kv(rows) {
  return el(
    "dl",
    { class: "kv" },
    rows.flatMap(([key, value]) => [el("dt", { text: key }), el("dd", { text: value ?? t("notAvailable") })])
  );
}

function block(title, content, note) {
  return el("section", { class: "block" }, [
    el("div", { class: "block-head" }, [
      el("h2", { text: title }),
      note ? el("span", { class: "note", text: note }) : null,
    ]),
    ...[].concat(content),
  ]);
}

function renderReport(report) {
  const host = $("#report");
  host.textContent = "";
  if (!report) {
    host.append(renderPlaceholder(t("emptyKicker"), t("emptyTitle"), t("emptyBody")));
    return;
  }

  const meta = report.study_metadata || {};
  const assessment = report.assessment || {};
  const uncertainty = report.uncertainty || {};
  const provenance = report.provenance || {};
  const findings = report.findings || {};
  const quality = report.image_quality || {};
  const completeness = report.completeness_assessment || {};
  const consistency = report.consistency_check || {};
  const explain = report.explainability || {};

  const metaItem = (label, value, mono = false) =>
    el("span", { class: "item" }, [
      el("span", { class: "micro", text: label }),
      mono ? el("span", { class: "mono", text: value ?? "—" }) : el("b", { text: value ?? "—" }),
    ]);

  const metaItems = [metaItem(t("patient"), meta.patient_id || "—"), metaItem(t("study"), meta.study_date || "—")];
  if (report.report_id) {
    const idItem = metaItem(t("reportId"), report.report_id, true);
    idItem.title = report.report_id;
    metaItems.push(idItem);
  }

  const head = el("header", { class: "sheet-head" }, [
    el("div", { class: "sheet-kicker" }, [el("span", { class: "micro", text: t("sheetKicker") })]),
    el("h1", { class: "sheet-title", text: t("sheetTitle") }),
    el("div", { class: "sheet-meta" }, metaItems),
  ]);
  head.append(
    el("div", { class: "sheet-download" }, [
      el("button", { type: "button", class: "btn small", text: t("downloadJson"), onclick: () => downloadReport(report) }),
    ])
  );

  const predictionSet = uncertainty.prediction_set || [];
  const route = uncertainty.routing_decision;
  const signal = el("div", { class: "signal" }, [
    el("div", { class: "signal-main" }, [
      el("span", { class: "micro", text: t("birads") }),
      el("span", { class: `signal-number ${biradsTone(assessment.birads)}`, text: assessment.birads || "—" }),
      el("div", { class: "signal-desc" }, [
        el("span", { text: suspicionLabel(assessment.suspicion) }),
        el("span", { class: "sep", text: "·" }),
        el("span", { text: t("viewsCount", { n: num((meta.available_views || []).length) }) }),
      ]),
    ]),
    el("dl", { class: "signal-side" }, [
      el("div", { class: "signal-row" }, [
        el("dt", { text: t("predictionSet") }),
        el("dd", {}, [
          el(
            "span",
            { class: "set" },
            predictionSet.length
              ? predictionSet.map((item) => el("span", { class: item === assessment.birads ? "is-current" : "", text: item }))
              : [el("span", { text: t("notAvailable") })]
          ),
        ]),
      ]),
      el("div", { class: "signal-row" }, [
        el("dt", { text: t("routing") }),
        el("dd", {}, [el("span", { class: `route ${routeTone(route)}`, text: t("routes")[route] || route || "—" })]),
      ]),
      el("div", { class: "signal-row" }, [
        el("dt", { text: t("coverage") }),
        el("dd", { text: uncertainty.conformal_coverage_target != null ? pct(uncertainty.conformal_coverage_target) : "—" }),
      ]),
      el("div", { class: "signal-row" }, [
        el("dt", { text: t("model") }),
        el("dd", { text: humanizeModel(provenance.model_name) }),
      ]),
    ]),
  ]);

  const structured = findings.structured_findings || [];
  const findingsBody = [el("p", { class: "narrative", dir: "auto", text: findings.narrative || t("notAvailable") })];
  if (structured.length) {
    findingsBody.push(
      el(
        "div",
        { class: "list findings-list" },
        structured.map((finding) =>
          el("div", { class: "list-row" }, [
            el("span", { class: "left", text: (finding.finding_type || "finding").replace(/_/g, " ") }),
            el("span", { class: "right", dir: "auto", text: [finding.view && viewLabel(finding.view), finding.location].filter(Boolean).join(" · ") || "—" }),
          ])
        )
      )
    );
  } else {
    findingsBody.push(el("p", { class: "empty-inline", text: t("noFindings") }));
  }
  const findingsBlock = block(t("findings"), findingsBody, findings.density ? `${t("density")} ${findings.density}` : null);

  const qualityRows = Object.entries(quality.per_view_quality || {}).map(([view, data]) =>
    listRow(
      viewLabel(view),
      `${(t("qualityClass")[data.quality_class] || data.quality_class)} · ${Math.round(Number(data.confidence || 0) * 100)}%`,
      data.is_adequate ? "" : "warn"
    )
  );
  const completenessRows = [
    listRow("0A", completeness.birads_0a ? t("yes") : t("no"), completeness.birads_0a ? "danger" : ""),
    listRow("0B", completeness.birads_0b ? t("yes") : t("no"), completeness.birads_0b ? "warn" : ""),
    listRow("0C", completeness.birads_0c ? t("yes") : t("no"), completeness.birads_0c ? "warn" : ""),
    listRow(t("proceed"), completeness.proceed ? t("yes") : t("no"), completeness.proceed ? "ok" : "warn"),
  ];
  const reasons = [completeness.birads_0a_reason, completeness.birads_0b_reason, completeness.birads_0c_additional_imaging]
    .filter(Boolean)
    .map((text) => el("p", { class: "empty-inline", text }));

  const statusBlock = el("section", { class: "block" }, [
    el("div", { class: "subheads" }, [
      el("div", {}, [
        el("div", { class: "block-head" }, [
          el("h2", { text: t("quality") }),
          el("span", { class: "note", text: quality.overall_adequate ? t("adequate") : t("inadequate") }),
        ]),
        el("div", { class: "list" }, qualityRows.length ? qualityRows : [el("p", { class: "empty-inline", text: t("notAvailable") })]),
      ]),
      el("div", {}, [
        el("div", { class: "block-head" }, [el("h2", { text: t("completeness") })]),
        el("div", { class: "list" }, completenessRows),
        ...reasons,
      ]),
    ]),
  ]);

  const probs = uncertainty.class_probabilities;
  let probsNode;
  if (probs) {
    probsNode = el(
      "div",
      { class: "probs" },
      BIRADS_ORDER.map((label, index) => {
        const value = Number(probs[String(index)] ?? 0);
        const current = predictionSet.includes(label);
        return el("div", { class: `prob ${current ? "is-current" : ""}` }, [
          el("span", { class: "prob-label", text: label }),
          el("div", { class: "prob-track" }, [
            el("span", {
              class: "prob-marker",
              style: `inset-inline-start:${Math.max(0, Math.min(100, value * 100))}%`,
            }),
          ]),
          el("span", { class: "prob-value", text: pct(value) }),
        ]);
      })
    );
  } else {
    probsNode = el("p", { class: "empty-inline", text: t("notAvailable") });
  }
  const uncertaintyBlock = block(t("uncertainty"), probsNode, t("probabilities"));

  const consistencyBlock = el("section", { class: "block" }, [
    el("div", { class: "subheads" }, [
      el("div", {}, [
        el("div", { class: "block-head" }, [el("h2", { text: t("consistency") })]),
        el("div", { class: "list" }, [
          listRow(t("internalConsistency"), consistency.internal_consistency ? t("yes") : t("no"), consistency.internal_consistency ? "ok" : "danger"),
          listRow(t("contradiction"), consistency.contradiction_type || t("none")),
          listRow(t("nli"), consistency.nli_check_performed ? t("yes") : t("no")),
        ]),
      ]),
      el("div", {}, [
        el("div", { class: "block-head" }, [el("h2", { text: t("explainability") })]),
        el("div", { class: "list" }, [
          listRow(t("drivingView"), explain.driving_view ? viewLabel(explain.driving_view) : t("notAvailable")),
          listRow(t("ragExamples"), String((explain.rag_examples_used || []).length)),
        ]),
      ]),
    ]),
  ]);

  const stageErrors = provenance.stage_errors || {};
  const provenanceBlock = block(t("provenance"), [
    kv([
      [t("model"), humanizeModel(provenance.model_name)],
      ["Prompt", provenance.prompt_template || "—"],
      [t("latency"), provenance.processing_time_seconds != null ? `${Number(provenance.processing_time_seconds).toFixed(1)} s` : "—"],
      [t("gpu"), provenance.gpu_memory_mb != null ? `${Math.round(provenance.gpu_memory_mb)} MB` : "—"],
      [t("cot"), provenance.cot_used ? t("yes") : t("no")],
      [t("stageErrors"), Object.keys(stageErrors).length ? Object.entries(stageErrors).map(([key, value]) => `${key}: ${value}`).join(" · ") : t("none")],
    ]),
    el("details", { class: "raw" }, [
      el("summary", { text: "Raw JSON" }),
      el("pre", { class: "code-output", text: JSON.stringify(report, null, 2) }),
    ]),
  ]);

  const foot = el("footer", { class: "sheet-foot" }, [
    el("span", { class: "mono", text: `${humanizeModel(provenance.model_name)} · ${provenance.prompt_template || "—"}` }),
    el("span", { text: t("validationCaveat") }),
  ]);

  host.append(el("article", { class: "sheet" }, [head, signal, findingsBlock, statusBlock, uncertaintyBlock, consistencyBlock, provenanceBlock, foot]));
}

function downloadReport(report) {
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = el("a", {
    href: url,
    download: `bimam_${report.study_metadata?.patient_id || "report"}_${report.report_id || "latest"}.json`,
  });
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
    toast(`${t("runFailed")} — ${error.message || error}`, "error");
  }
}

function renderHistory() {
  const body = $("#history-body");
  if (!body) return;
  const query = ($("#history-search")?.value || "").trim().toLowerCase();
  const rows = state.history.filter((item) => {
    if (!query) return true;
    return [item.patient_id, item.birads, item.model_name]
      .filter(Boolean)
      .some((value) => String(value).toLowerCase().includes(query));
  });

  body.textContent = "";
  $("#history-empty").hidden = rows.length > 0;
  $("#history-wrap").hidden = rows.length === 0;

  for (const item of rows) {
    body.append(
      el("tr", {}, [
        el("td", { class: "when", text: formatDate(item.created_at) }),
        el("td", { class: "patient", text: item.patient_id || "—" }),
        el("td", {}, [el("span", { class: `birads ${biradsTone(item.birads)}`, text: item.birads || "—" })]),
        el("td", { text: (t("routes")[item.routing_decision] || item.routing_decision || "—") }),
        el("td", { text: humanizeModel(item.model_name) }),
        el("td", {}, [
          el("span", { class: "row-actions" }, [
            el("button", { type: "button", class: "linkbtn", text: t("open"), onclick: () => openHistory(item.id) }),
            el("button", {
              type: "button",
              class: "linkbtn danger",
              text: t("delete"),
              onclick: async () => {
                if (!confirm(t("confirmDelete"))) return;
                try {
                  await api(`/history/${encodeURIComponent(item.id)}`, { method: "DELETE" });
                  state.history = state.history.filter((entry) => entry.id !== item.id);
                  renderHistory();
                  toast(t("reportDeleted"), "ok");
                } catch (error) {
                  toast(`${t("deleteFailed")} — ${error.message || error}`, "error");
                }
              },
            }),
          ]),
        ]),
      ])
    );
  }
}

async function openHistory(id) {
  try {
    const report = await api(`/history/${encodeURIComponent(id)}`);
    state.report = report;
    state.lastReport = report;
    setTab("study");
    renderReport(report);
    syncActions();
    toast(t("reportLoaded"), "ok");
  } catch (error) {
    toast(`${t("runFailed")} — ${error.message || error}`, "error");
  }
}

/* ---------------- admin ---------------- */

function formatBytes(bytes) {
  if (bytes == null) return "";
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
    state.artifacts = data.artifacts || [];
    renderArtifacts();
    if (!silent) toast(t("artifactsLoaded"), "ok");
  } catch (error) {
    toast(`${t("runFailed")} — ${error.message || error}`, "error");
  }
}

function renderArtifacts() {
  const host = $("#artifacts-body");
  if (!host) return;
  host.textContent = "";
  if (!state.artifacts.length) {
    host.append(el("p", { class: "muted", text: t("noArtifacts") }));
    return;
  }
  for (const artifact of state.artifacts) {
    host.append(
      el("div", { class: "artifact-row" }, [
        el("div", {}, [
          el("div", { class: "name", text: artifact.label }),
          el("div", { class: "path", title: artifact.path, text: artifact.path }),
        ]),
        el("span", { class: "size", text: artifact.exists ? formatBytes(artifact.size_bytes) : "" }),
        el("span", { class: `state ${artifact.exists ? "found" : ""}`, text: artifact.exists ? t("found") : t("missing") }),
      ])
    );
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
    const result = await api("/calibrate", {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body,
    });
    output.textContent = JSON.stringify(result, null, 2);
    toast(result.status === "calibration_complete" ? t("calibrationDone") : result.message || t("calibrationFailed"), result.status === "calibration_complete" ? "ok" : "error");
    loadArtifacts({ silent: true });
  } catch (error) {
    output.textContent = String(error.message || error);
    toast(`${t("calibrationFailed")} — ${error.message || error}`, "error");
  } finally {
    button.disabled = false;
  }
}

/* ---------------- shell ---------------- */

function setTab(name) {
  document.querySelectorAll(".tabs [role=tab]").forEach((button) => {
    button.setAttribute("aria-selected", String(button.dataset.tab === name));
  });
  document.querySelectorAll(".panel").forEach((panel) => {
    const active = panel.id === `panel-${name}`;
    panel.hidden = !active;
    panel.classList.toggle("is-active", active);
  });
  if (name === "history") loadHistory({ silent: true });
  if (name === "admin") loadArtifacts({ silent: true });
}

function wireEvents() {
  document.querySelectorAll(".tabs [role=tab]").forEach((button) => {
    button.addEventListener("click", () => setTab(button.dataset.tab));
  });
  document.querySelectorAll(".lang button").forEach((button) => {
    button.addEventListener("click", () => applyLanguage(button.dataset.lang));
  });

  const frames = $("#frames");
  const input = $("#file-input");
  input.addEventListener("change", async () => {
    await addFiles(input.files);
    input.value = "";
  });

  frames.addEventListener("dragenter", (event) => {
    event.preventDefault();
    frames.querySelectorAll(".frame").forEach((frame) => frame.classList.add("is-dragging"));
  });
  frames.addEventListener("dragover", (event) => event.preventDefault());
  frames.addEventListener("dragleave", (event) => {
    if (frames.contains(event.relatedTarget)) return;
    frames.querySelectorAll(".frame").forEach((frame) => frame.classList.remove("is-dragging"));
  });
  frames.addEventListener("drop", (event) => {
    event.preventDefault();
    frames.querySelectorAll(".frame").forEach((frame) => frame.classList.remove("is-dragging"));
    addFiles(event.dataTransfer.files);
  });

  $("#run-btn").addEventListener("click", runAnalysis);
  $("#clear-btn").addEventListener("click", () => {
    state.slots = [];
    state.report = null;
    state.lastReport = null;
    renderFrames();
    renderReport(null);
    syncActions();
  });
  $("#sample-btn").addEventListener("click", async () => {
    try {
      const sample = await api("/sample");
      state.report = sample;
      state.lastReport = sample;
      renderReport(sample);
      syncActions();
      toast(t("sampleLoaded"), "ok");
    } catch (error) {
      toast(`${t("runFailed")} — ${error.message || error}`, "error");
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
