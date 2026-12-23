// P-Accept v4.2 GUI Workbench Controller
// Zero untrusted innerHTML: safe DOM construction with textContent exclusively.

import { api, createSession, extractHashToken, getSession, subscribeJobEvents } from "./api.js";
import { getLang, loadSavedLang, setLang, stageLabel, t } from "./i18n.js";
import { renderInlineRich, renderRichText } from "./rich_text.js";
import {
  renderCalibrationRuler,
  renderDimensionDotPlot,
  renderPipelineDag,
  renderProtocolSeal,
  renderVhQuadrant,
} from "./viz.js";

const FEEDBACK_FORM_URL = "https://docs.google.com/forms/d/e/1FAIpQLSdqP-5tZoQCueEXCd4qZYNE1FvcNoQRaAaaH6etKGUVtW-NAA/viewform?usp=header";
const GITHUB_REPO_URL = "https://github.com/mikutyan4/P-Accept";
const OFFICIAL_VIDEOS = [
  {
    titleKey: "videoCoreTitle",
    descKey: "videoCoreDesc",
    bilibili: "https://www.bilibili.com/video/BV1gtU5zcEC9",
    youtube: "https://youtu.be/ANQ8s4Qlc74",
  },
  {
    titleKey: "videoNoveltyTitle",
    descKey: "videoNoveltyDesc",
    bilibili: "https://www.bilibili.com/video/BV1URUBzfEJx/",
    youtube: "https://youtu.be/Ruo38LDmRMA",
  },
];

const STAGE_ORDER = [
  "preflight", "peers", "blinding", "stage_a", "stage_b", "sanity",
  "stage_c1", "stage_c2", "stage_c3", "stage_d", "stage_2", "pdf_render",
];

const state = {
  view: "configure", // configure | live | report
  viewerTab: "candidate", // candidate | report | peers | blind
  pdfRenderMode: "pages", // pages | native
  advancedOpen: false,
  pageNum: 1,
  pageWidth: 960,
  lowPower: false,
  highContrast: false,
  mobilePane: "workbench",

  config: null,
  presetsData: { venues: [], presets: [], total_conferences: 0, total_papers: 0 },
  resolvedVenueMeta: null,
  modelsData: { default_spec: "auto", recommended_models: [], detected_backends: [], codex_efforts: [] },
  examples: [],
  benchmarks: null,

  candidate: null, // file record
  pageCheckResult: null,
  blindPreview: null,
  peersResult: null,
  peersOralOnly: false,
  refMode: "preset", // preset | local
  uploadedRefPool: null, // { pool_id, refs_id, pdf_count }
  oralRefsId: "",

  form: {
    venue: "ICLR",
    customVenue: "",
    year: 2027,
    otherPresetKey: "",
    refYear: "",
    acceptRate: "",
    mainPageLimit: "",
    refSelection: "topic_matched",
    refTopic: "",
    tokenMode: "save",
    k: "",
    permutations: "",
    model: "auto",
    ensembleModel: "",
    codexEffort: "",
    lang: "en",
    vision: true,
    pairwise: true,
    swapPairwise: true,
    pairwiseAlpha: 0.35,
    noiseScaling: true,
    oral: true,
    oralK: "",
    oralAwards: 3,
    recencyOffset: "",
    maxChars: 70000,
    workers: 6,
    seed: 42,
    useCache: true,
  },

  preflight: null,
  pendingOverridePreflight: null,

  activeJob: null,
  jobLogs: [],
  pendingLogs: [],
  logFlushTimer: null,
  sseUnsub: null,
  elapsedTimer: null,
  handoff: null,

  activeReport: null, // { report_id, payload, artifacts }
  activeSampleId: null,
  reportPdfLang: "en",
  renderingPdf: false,
  serverDisconnected: false,
  busy: {
    sampleId: null,
    peers: false,
    blind: false,
    preflight: false,
    start: false,
  },
};

// ---------- Safe DOM Helper ----------
function el(tag, attrs = null, children = null) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null || v === false) continue;
      if (k === "text") node.textContent = String(v);
      else if (k === "class") node.className = String(v);
      else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
      else if (k === "checked" || k === "disabled" || k === "selected" || k === "open") node[k] = Boolean(v);
      else if (k === "value") node.value = String(v);
      else node.setAttribute(k, v === true ? "" : String(v));
    }
  }
  if (children !== null && children !== undefined) {
    const list = Array.isArray(children) ? children : [children];
    for (const ch of list) {
      if (ch === null || ch === undefined || ch === false) continue;
      node.appendChild(typeof ch === "string" || typeof ch === "number" ? document.createTextNode(String(ch)) : ch);
    }
  }
  return node;
}

function clearNode(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function replacePaneContent(host, nodes, { preserveScroll = true } = {}) {
  const pane = document.getElementById("pane-left");
  const savedPaneTop = preserveScroll && pane ? pane.scrollTop : null;
  const savedWinY = preserveScroll ? window.scrollY : null;
  const frag = document.createDocumentFragment();
  for (const n of nodes) {
    if (n) frag.appendChild(n);
  }
  host.replaceChildren(frag);
  if (savedPaneTop !== null && pane) {
    pane.scrollTop = savedPaneTop;
    requestAnimationFrame(() => {
      if (pane.scrollTop !== savedPaneTop) pane.scrollTop = savedPaneTop;
    });
  }
  if (savedWinY !== null && window.scrollY !== savedWinY) {
    window.scrollTo(window.scrollX, savedWinY);
  }
}

function fmtPct(val, digits = 1) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "-";
  return `${(Number(val) * 100).toFixed(digits)}%`;
}

function fmtNum(val, digits = 2) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "-";
  return Number(val).toFixed(digits);
}

function fmtElapsed(sec) {
  const s = Math.max(0, Math.floor(Number(sec) || 0));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

function vizOpts() {
  return { lang: getLang(), highContrast: state.highContrast, lowPower: state.lowPower };
}

let toastTimer = null;
function showToast(message, tone = "") {
  const node = document.getElementById("toast");
  node.textContent = message;
  node.className = tone ? `toast ${tone}` : "toast";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => node.classList.add("hidden"), 3400);
}

async function copyText(str) {
  try {
    await navigator.clipboard.writeText(str);
    showToast(t("copied"), "ok");
  } catch {
    showToast(String(str).slice(0, 80));
  }
}

function safeExternalUrl(url) {
  if (typeof url !== "string") return null;
  try {
    const u = new URL(url);
    return u.protocol === "https:" || u.protocol === "http:" ? u.href : null;
  } catch {
    return null;
  }
}

function isNetworkError(err) {
  if (!err) return false;
  if (err instanceof TypeError) return true;
  const msg = String(err.message || err);
  return /failed to fetch|networkerror|load failed|connection refused/i.test(msg);
}

function setDisconnected(disconnected) {
  state.serverDisconnected = Boolean(disconnected);
  const bar = document.getElementById("disconnect-bar");
  if (bar) bar.classList.toggle("hidden", !state.serverDisconnected);
}

function handleActionError(err) {
  if (isNetworkError(err)) {
    setDisconnected(true);
    showToast(t("serverDisconnected"), "error");
    return;
  }
  showToast(err?.message || "Request failed", "error");
}

function probeServerHealth() {
  getSession()
    .then(() => setDisconnected(false))
    .catch((err) => {
      if (isNetworkError(err)) setDisconnected(true);
    });
}

function createSafeMediaImage({ src, alt, className = "", loadingText = "", onRetry = null }) {
  const wrap = el("div", { style: "width:100%; max-width:100%; min-width:0; display:flex; flex-direction:column; align-items:center;" });
  const statusBox = el("div", { class: "media-status-box" }, [
    el("span", { text: loadingText || t("loadingPage") }),
  ]);
  const img = el("img", {
    class: `${className} hidden`.trim(),
    alt: alt || "",
    src,
  });
  img.addEventListener("load", () => {
    statusBox.remove();
    img.classList.remove("hidden");
  });
  img.addEventListener("error", () => {
    img.remove();
    clearNode(statusBox);
    statusBox.appendChild(el("div", { text: t("imgLoadFailed") }));
    if (typeof onRetry === "function") {
      statusBox.appendChild(el("button", {
        type: "button",
        class: "btn-secondary",
        text: t("btnRetryLoad"),
        onclick: onRetry,
      }));
    }
    probeServerHealth();
  });
  wrap.append(statusBox, img);
  return wrap;
}

function buildEmptyStage({ title, desc, actionLabel = "", onAction = null, busy = false }) {
  return el("div", { class: "empty-stage" }, [
    el("img", { class: "empty-emblem", src: "/assets/specimen_emblem.svg", alt: "" }),
    el("h3", { text: title }),
    el("p", { text: desc }),
    actionLabel && typeof onAction === "function" ? el("button", {
      type: "button",
      class: "btn-secondary",
      style: "margin-top:8px;",
      "aria-busy": busy ? "true" : null,
      disabled: busy,
      text: actionLabel,
      onclick: onAction,
    }) : null,
  ]);
}

// ---------- Mode & Preferences ----------
function applyModes() {
  document.documentElement.setAttribute("data-mode", state.lowPower ? "low-power" : "standard");
  document.documentElement.setAttribute("data-contrast", state.highContrast ? "high" : "normal");
  const lpBtn = document.getElementById("btn-low-power");
  const hcBtn = document.getElementById("btn-contrast");
  if (lpBtn) {
    lpBtn.setAttribute("aria-pressed", String(state.lowPower));
    lpBtn.setAttribute("aria-checked", String(state.lowPower));
  }
  if (hcBtn) {
    hcBtn.setAttribute("aria-pressed", String(state.highContrast));
    hcBtn.setAttribute("aria-checked", String(state.highContrast));
  }
  const gearBtn = document.getElementById("btn-display-settings");
  if (gearBtn) gearBtn.classList.toggle("has-active", Boolean(state.lowPower || state.highContrast));
  const langBtn = document.getElementById("btn-lang");
  if (langBtn) langBtn.textContent = t("langSwitch");
  const ghLink = document.getElementById("btn-github");
  if (ghLink) {
    ghLink.href = GITHUB_REPO_URL;
    ghLink.title = t("githubTitle");
    ghLink.setAttribute("aria-label", t("githubTitle"));
  }
  renderVideoPopover();
  applyStaticI18n();
}

function renderVideoPopover() {
  const body = document.getElementById("video-popover-body");
  if (!body) return;
  const isZh = getLang() === "zh";
  const nodes = OFFICIAL_VIDEOS.map((vid) => {
    const links = isZh
      ? [
        el("a", { class: "video-link-pill primary", href: vid.bilibili, target: "_blank", rel: "noopener noreferrer", text: t("watchBilibili") }),
        el("a", { class: "video-link-pill", href: vid.youtube, target: "_blank", rel: "noopener noreferrer", text: t("watchYoutube") }),
      ]
      : [
        el("a", { class: "video-link-pill primary", href: vid.youtube, target: "_blank", rel: "noopener noreferrer", text: t("watchYoutube") }),
        el("a", { class: "video-link-pill", href: vid.bilibili, target: "_blank", rel: "noopener noreferrer", text: t("watchBilibili") }),
      ];
    return el("div", { class: "video-item" }, [
      el("div", { class: "video-item-title", text: t(vid.titleKey) }),
      el("div", { class: "video-item-desc", text: t(vid.descKey) }),
      el("div", { class: "video-item-links" }, links),
    ]);
  });
  body.replaceChildren(...nodes);
}

function applyStaticI18n() {
  document.querySelectorAll("[data-i18n]").forEach((node) => {
    node.textContent = t(node.getAttribute("data-i18n"));
  });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((node) => {
    node.setAttribute("placeholder", t(node.getAttribute("data-i18n-placeholder")));
  });
}

function detectInitialModes() {
  loadSavedLang();
  try {
    const lpSaved = localStorage.getItem("p_accept_low_power");
    if (lpSaved === "true" || lpSaved === "false") state.lowPower = lpSaved === "true";
    else if (typeof navigator.hardwareConcurrency === "number" && navigator.hardwareConcurrency <= 4) {
      state.lowPower = true;
    }
    const hcSaved = localStorage.getItem("p_accept_contrast");
    if (hcSaved === "high" || hcSaved === "normal") state.highContrast = hcSaved === "high";
    else if (window.matchMedia && window.matchMedia("(prefers-contrast: more)").matches) {
      state.highContrast = true;
    }
    const split = localStorage.getItem("p_accept_left_pane");
    if (split) document.documentElement.style.setProperty("--left-pane", split);
  } catch {
    // ignore storage errors
  }
  applyModes();
}

// ---------- Navigation ----------
function setView(view) {
  const changed = state.view !== view;
  state.view = view;
  // On narrow screens, switching primary workflow tabs must reveal the workbench view
  if (window.innerWidth <= 860 && state.mobilePane !== "workbench") {
    setMobilePane("workbench");
  }
  ["configure", "live", "report"].forEach((name) => {
    const tab = document.getElementById(`tab-${name}`);
    const panel = document.getElementById(`view-${name}`);
    const active = name === view;
    tab.setAttribute("aria-selected", String(active));
    panel.classList.toggle("hidden", !active);
  });
  document.getElementById("progress-ribbon").classList.toggle("hidden", view !== "live");
  if (view === "report" && state.activeReport) {
    state.viewerTab = "report";
    state.pageNum = 1;
  } else if (view === "configure" && state.viewerTab === "report") {
    state.viewerTab = "candidate";
  }
  renderSampleButtons();
  renderAll();
  if (changed) {
    const pane = document.getElementById("pane-left");
    if (pane) pane.scrollTop = 0;
  }
}

function setViewerTab(tab) {
  state.viewerTab = tab;
  state.pageNum = 1;
  // Auto-run zero-token previews on tab click so users never hit an empty dead tab
  if (tab === "peers" && state.candidate && !state.peersResult && !state.busy.peers) {
    runPeerPreview();
    return;
  }
  if (tab === "blind" && state.candidate && !state.blindPreview && !state.busy.blind) {
    runBlindPreview();
    return;
  }
  renderViewer();
}

function setMobilePane(pane) {
  state.mobilePane = pane;
  document.getElementById("workspace").setAttribute("data-mobile-pane", pane);
  document.getElementById("mobile-btn-workbench").setAttribute("aria-selected", String(pane === "workbench"));
  document.getElementById("mobile-btn-specimen").setAttribute("aria-selected", String(pane === "specimen"));
}

// ---------- Request Builder ----------
function activeVenueName() {
  return state.form.venue === "__custom__"
    ? (state.form.customVenue.trim() || "ICLR")
    : state.form.venue;
}

function icmlPoolChoice() {
  return state.form.venue === "ICML" && Number(state.form.year) === 2027;
}

function sortedPresets() {
  const list = Array.isArray(state.presetsData.presets) ? state.presetsData.presets.slice() : [];
  return list.sort((a, b) => {
    const va = String(a.venue || "").toUpperCase();
    const vb = String(b.venue || "").toUpperCase();
    if (va !== vb) return va.localeCompare(vb);
    return Number(b.year || 0) - Number(a.year || 0);
  });
}

function findPresetByKey(key) {
  if (!key) return null;
  return (state.presetsData.presets || []).find((p) => p.key === key) || null;
}

function defaultOtherPresetKey() {
  const presets = sortedPresets();
  if (!presets.length) return "";
  const vName = activeVenueName().toUpperCase();
  if (icmlPoolChoice() && findPresetByKey("iclr_2027")) return "iclr_2027";
  if (vName !== "ICLR" && findPresetByKey("iclr_2027")) return "iclr_2027";
  if (vName === "ICLR" && findPresetByKey("icml_2026")) return "icml_2026";
  const other = presets.find((p) => String(p.venue || "").toUpperCase() !== vName);
  return (other || presets[0]).key || "";
}

function activeOtherPreset() {
  if (state.refMode !== "other_preset") return null;
  return findPresetByKey(state.form.otherPresetKey) || findPresetByKey(defaultOtherPresetKey());
}

function presetOptionLabel(p) {
  const base = `${p.venue} ${p.year}`;
  const papers = Number(p.count) ? `${Number(p.count).toLocaleString()} ${t("labelPapersCount")}` : "";
  const prov = p.provisional_top ? (getLang() === "zh" ? "暂定 4/4" : "provisional 4/4") : "";
  const meta = [papers, prov].filter(Boolean).join(" · ");
  return meta ? `${base} (${meta})` : base;
}

function referenceSelection() {
  if (state.refMode === "other_preset") {
    const p = activeOtherPreset();
    if (p) return { ref_venue: p.venue, ref_year: Number(p.year) };
  }
  if (icmlPoolChoice()) {
    return { ref_venue: "ICML", ref_year: 2026 };
  }
  return { ref_year: state.form.refYear ? Number(state.form.refYear) : null };
}

function renderConfigureKeepingFocus(focusId) {
  const active = focusId ? document.getElementById(focusId) : null;
  const hadFocus = Boolean(active && document.activeElement === active);
  renderConfigure();
  if (hadFocus) {
    const next = document.getElementById(focusId);
    if (next) next.focus({ preventScroll: true });
  }
}

function buildEvalRequest({ allowProtocol = null, allowWeak = null } = {}) {
  const f = state.form;
  const req = {
    candidate_id: state.candidate ? state.candidate.id : "",
    venue: activeVenueName(),
    year: f.year ? Number(f.year) : null,
    refs_id: state.refMode === "local" && state.uploadedRefPool ? state.uploadedRefPool.refs_id : null,
    oral_refs_id: state.oralRefsId || null,
    ...referenceSelection(),
    ref_topic: f.refTopic.trim(),
    ref_selection: f.refSelection,
    accept_rate: f.acceptRate !== "" ? Number(f.acceptRate) : null,
    main_page_limit: f.mainPageLimit !== "" ? Number(f.mainPageLimit) : null,
    token_mode: f.tokenMode,
    k: f.k !== "" ? Number(f.k) : null,
    permutations: f.permutations !== "" ? Number(f.permutations) : null,
    model: f.model || "auto",
    codex_reasoning_effort: f.codexEffort || null,
    ensemble_model: f.ensembleModel || null,
    lang: f.lang || "en",
    vision: Boolean(f.vision),
    pairwise: Boolean(f.pairwise),
    swap_pairwise: Boolean(f.swapPairwise),
    pairwise_alpha: Number(f.pairwiseAlpha),
    noise_scaling: Boolean(f.noiseScaling),
    oral: Boolean(f.oral),
    oral_k: f.oralK !== "" ? Number(f.oralK) : null,
    oral_awards: Number(f.oralAwards),
    recency_offset: f.recencyOffset !== "" ? Number(f.recencyOffset) : null,
    max_chars: Number(f.maxChars),
    workers: Number(f.workers),
    seed: Number(f.seed),
    use_cache: Boolean(f.useCache),
    allow_nonstandard_protocol: allowProtocol,
    allow_weak_model: allowWeak,
  };
  return req;
}

function buildCliPreviewString() {
  if (state.preflight && Array.isArray(state.preflight.cli_preview) && state.preflight.cli_preview.length) {
    return state.preflight.cli_preview.join(" ");
  }
  const f = state.form;
  const parts = ["p-accept", "evaluate"];
  parts.push("--candidate", state.candidate ? state.candidate.name : "<paper.pdf>");
  parts.push("--venue", activeVenueName());
  if (f.year) parts.push("--year", String(f.year));
  const refs = referenceSelection();
  if (refs.ref_venue) parts.push("--ref-venue", refs.ref_venue);
  if (refs.ref_year) parts.push("--ref-year", String(refs.ref_year));
  if (f.acceptRate !== "") parts.push("--accept-rate", String(f.acceptRate));
  if (f.tokenMode !== "save") parts.push("--token-mode", f.tokenMode);
  if (f.k !== "") parts.push("--k", String(f.k));
  if (f.permutations !== "") parts.push("--permutations", String(f.permutations));
  if (f.model && f.model !== "auto") parts.push("--model", f.model);
  if (f.codexEffort) parts.push("--codex-reasoning-effort", f.codexEffort);
  if (f.ensembleModel) parts.push("--ensemble-model", f.ensembleModel);
  if (f.lang !== "en") parts.push("--lang", f.lang);
  if (f.refSelection !== "topic_matched") parts.push("--ref-selection", f.refSelection);
  if (f.refTopic.trim()) parts.push("--ref-topic", f.refTopic.trim());
  if (!f.vision) parts.push("--no-vision");
  if (!f.pairwise) parts.push("--no-pairwise");
  if (!f.swapPairwise) parts.push("--no-swap-pairwise");
  if (!f.noiseScaling) parts.push("--no-noise-scaling");
  if (!f.oral) parts.push("--no-oral");
  if (f.oralK !== "") parts.push("--oral-k", String(f.oralK));
  if (Number(f.oralAwards) !== 3) parts.push("--oral-awards", String(f.oralAwards));
  if (!f.useCache) parts.push("--no-cache");
  parts.push("--out", "./p_accept_report.pdf");
  return parts.join(" ");
}

function updateCliPreviewDom() {
  const box = document.getElementById("cli-preview-box");
  if (box) box.textContent = buildCliPreviewString();
}

function subLabel(prefix, sym, subText, suffix = "") {
  const frag = document.createDocumentFragment();
  if (prefix) frag.appendChild(document.createTextNode(prefix));
  if (sym) frag.appendChild(document.createTextNode(sym));
  if (subText) frag.appendChild(el("sub", { text: subText }));
  if (suffix) frag.appendChild(document.createTextNode(suffix));
  return frag;
}

function statCellNode(labelContent, val) {
  const labelEl = el("div", { class: "stat-cell-label" });
  if (typeof labelContent === "string") labelEl.textContent = labelContent;
  else if (labelContent) labelEl.appendChild(labelContent);
  return el("div", { class: "stat-cell" }, [
    labelEl,
    el("div", { class: "stat-cell-val num", text: val }),
  ]);
}

function findVenueMeta(venueName, year = null) {
  const venues = state.presetsData.venues || [];
  const base = venues.find((v) => v.key === venueName || v.name === venueName || v.venue === venueName) || null;
  const yrKey = year != null && year !== "" ? String(year) : "";
  const resolved = state.resolvedVenueMeta;
  const matchResolved = resolved
    && (resolved.key === venueName || resolved.name === venueName || resolved.venue === venueName)
    && (!yrKey || String(resolved.year ?? "") === yrKey);
  const byYr = base?.by_year && yrKey ? base.by_year[yrKey] : null;
  if (!base && !matchResolved) return null;
  return { ...(base || {}), ...(byYr || {}), ...(matchResolved ? resolved : {}) };
}

async function refreshVenueMeta() {
  const venueName = activeVenueName();
  const yr = state.form.year ? Number(state.form.year) : "";
  if (!venueName || venueName === "__custom__") return;
  try {
    const res = await api.getPresets(venueName, yr);
    const venues = res.venues || [];
    const match = venues.find((v) => (v.key || v.name || v.venue || "").toUpperCase() === venueName.toUpperCase()) || res.selected_venue || null;
    if (match) {
      const byYr = match.by_year && yr ? match.by_year[String(yr)] : null;
      state.resolvedVenueMeta = { ...match, ...(byYr || {}), year: yr || match.year };
      renderConfigureKeepingFocus(document.activeElement?.id || null);
    }
  } catch {
    // fallback to cached presetsData venue metadata
  }
}

function closeEventStream() {
  if (state.sseUnsub) {
    state.sseUnsub();
    state.sseUnsub = null;
  }
}

function findPresetStats(venueName, refYear) {
  const presets = state.presetsData.presets || [];
  const matching = presets.filter((p) => (p.venue || "").toUpperCase() === venueName.toUpperCase()
    && (!refYear || Number(p.year) === refYear));
  const direct = matching.reduce((acc, p) => acc + (Number(p.direct_pdf_count ?? p.pdf_count ?? p.count) || 0), 0);
  return { count: matching.length, directPdfs: direct, presets: matching };
}

// ---------- Data Actions ----------
async function bootstrapApp() {
  const hashToken = extractHashToken();
  if (hashToken) {
    try {
      await createSession(hashToken);
      setDisconnected(false);
    } catch (err) {
      if (isNetworkError(err)) {
        handleActionError(err);
        return;
      }
      showAuthModal(err.message);
      return;
    }
  } else {
    try {
      await getSession();
      setDisconnected(false);
    } catch (err) {
      if (err.status === 401 || err.status === 403) {
        showAuthModal("");
        return;
      }
      handleActionError(err);
      return;
    }
  }
  try {
    await loadInitialData();
  } catch (err) {
    if (err.status === 401 || err.status === 403) showAuthModal("");
    else handleActionError(err);
  }
}

function showAuthModal(msg) {
  const modal = document.getElementById("auth-modal");
  const errBox = document.getElementById("auth-error");
  modal.classList.remove("hidden");
  if (msg) {
    errBox.textContent = msg;
    errBox.classList.remove("hidden");
  } else {
    errBox.classList.add("hidden");
  }
}

async function loadInitialData() {
  const [config, presetsData, modelsData, examplesResp, jobsResp] = await Promise.all([
    api.getConfig(),
    api.getPresets(),
    api.getModels(),
    api.getExamples(),
    api.listJobs(),
  ]);
  state.config = config;
  state.presetsData = presetsData || state.presetsData;
  state.modelsData = modelsData || state.modelsData;
  state.examples = Array.isArray(examplesResp) ? examplesResp : (examplesResp.examples || []);

  if (config.prefill) {
    if (config.prefill.venue) state.form.venue = config.prefill.venue;
    if (config.prefill.year) state.form.year = config.prefill.year;
    if (config.prefill.candidate_id) {
      state.candidate = await api.getFileMeta(config.prefill.candidate_id);
      runPageCheck();
    }
    if (config.prefill.refs_id) {
      state.refMode = "local";
      state.uploadedRefPool = { refs_id: config.prefill.refs_id, pool_id: config.prefill.refs_id, pdf_count: "?" };
    }
    if (config.prefill.report_id) {
      await openReport(config.prefill.report_id);
    }
  }
  const jobs = Array.isArray(jobsResp) ? jobsResp : (jobsResp.jobs || []);
  const latestActive = jobs.find((j) => j.state === "running" || j.state === "queued" || j.state === "awaiting_host");
  if (latestActive) attachToJob(latestActive.job_id);

  renderSampleButtons();
  refreshVenueMeta();
  renderAll();
}

async function selectCandidateFile(file) {
  try {
    const rec = await api.uploadFile(file, { role: "candidate" });
    setDisconnected(false);
    state.candidate = rec;
    state.blindPreview = null;
    state.peersResult = null;
    state.pageNum = 1;
    state.viewerTab = "candidate";
    await runPageCheck();
    renderAll();
    showToast(`${rec.name}`, "ok");
  } catch (err) {
    handleActionError(err);
  }
}

async function registerCandidatePath(rawPath) {
  try {
    const rec = await api.registerPath(rawPath, "candidate");
    setDisconnected(false);
    state.candidate = rec;
    state.blindPreview = null;
    state.peersResult = null;
    state.pageNum = 1;
    state.viewerTab = "candidate";
    await runPageCheck();
    renderAll();
    showToast(`${rec.name}`, "ok");
  } catch (err) {
    handleActionError(err);
  }
}

async function runPageCheck() {
  if (!state.candidate) return;
  try {
    state.pageCheckResult = await api.pageCheck(state.candidate.id, {
      venue: activeVenueName(),
      year: state.form.year ? Number(state.form.year) : null,
      main_page_limit: state.form.mainPageLimit !== "" ? Number(state.form.mainPageLimit) : null,
    });
    renderConfigure();
  } catch (err) {
    state.pageCheckResult = { status: "error", message: err.message };
    renderConfigure();
  }
}

async function runBlindPreview() {
  if (!state.candidate) {
    showToast(t("noFileSelected"), "error");
    return;
  }
  if (state.busy.blind) return;
  state.busy.blind = true;
  renderConfigure();
  renderViewer();
  try {
    state.blindPreview = await api.blindPreview(state.candidate.id);
    setDisconnected(false);
    state.viewerTab = "blind";
    if (window.innerWidth <= 860) setMobilePane("specimen");
    showToast(state.blindPreview.leakage_passed ? t("blindPassed") : t("blindFailed"), state.blindPreview.leakage_passed ? "ok" : "");
  } catch (err) {
    handleActionError(err);
  } finally {
    state.busy.blind = false;
    renderConfigure();
    renderViewer();
  }
}

async function runPeerPreview() {
  if (!state.candidate) {
    showToast(t("noFileSelected"), "error");
    return;
  }
  if (state.busy.peers) return;
  state.busy.peers = true;
  renderConfigure();
  renderViewer();
  try {
    state.peersResult = await api.searchPeers({
      candidate_id: state.candidate.id,
      venue: activeVenueName(),
      year: state.form.year ? Number(state.form.year) : null,
      ...referenceSelection(),
      top: 15,
      oral_only: state.peersOralOnly,
    });
    setDisconnected(false);
    state.viewerTab = "peers";
    if (window.innerWidth <= 860) setMobilePane("specimen");
    const n = (state.peersResult.matches || []).length;
    showToast(`${t("peersCount")}: ${n}`, "ok");
  } catch (err) {
    handleActionError(err);
  } finally {
    state.busy.peers = false;
    renderConfigure();
    renderViewer();
  }
}

async function runPreflight() {
  if (!state.candidate) {
    showToast(t("noFileSelected"), "error");
    return null;
  }
  if (state.busy.preflight) return null;
  state.busy.preflight = true;
  renderConfigure();
  try {
    const result = await api.preflightCheck(buildEvalRequest());
    setDisconnected(false);
    state.preflight = result;
    const ok = result.compliant && !result.requires_weak_override;
    showToast(ok ? t("preflightOk") : t("preflightWarn"), ok ? "ok" : "");
    return result;
  } catch (err) {
    handleActionError(err);
    return null;
  } finally {
    state.busy.preflight = false;
    renderConfigure();
  }
}

async function handleStartClick() {
  if (state.busy.start) return;
  const pre = await runPreflight();
  if (!pre) return;
  if (pre.requires_protocol_override || pre.requires_weak_override) {
    openOverrideModal(pre);
    return;
  }
  await launchEvaluation(buildEvalRequest());
}

async function launchEvaluation(req) {
  state.busy.start = true;
  renderConfigure();
  try {
    const created = await api.startJob(req);
    setDisconnected(false);
    await attachToJob(created.job_id);
    setView("live");
  } catch (err) {
    handleActionError(err);
  } finally {
    state.busy.start = false;
    renderConfigure();
  }
}

async function attachToJob(jobId) {
  closeEventStream();
  state.jobLogs = [];
  state.pendingLogs = [];
  state.handoff = null;
  try {
    const snap = await api.getJob(jobId);
    state.activeJob = snap;
    if (Array.isArray(snap.logs_tail)) state.jobLogs = snap.logs_tail.slice(-300);
    if (snap.handoff) state.handoff = snap.handoff;
    if (snap.state === "awaiting_host") {
      try {
        state.handoff = await api.getHandoff(jobId);
      } catch {
        // keep snapshot handoff
      }
      api.attachWatch(jobId).catch(() => {});
    }
    startElapsedTicker();
  } catch (err) {
    showToast(err.message, "error");
    return;
  }

  state.sseUnsub = subscribeJobEvents(jobId, {
    onEvent: (ev) => handleJobEvent(ev),
    onError: () => {
      // Browser EventSource auto-reconnects using Last-Event-ID.
    },
  });
  renderLive();
}

function handleJobEvent(ev) {
  if (!state.activeJob) return;
  if (ev.snapshot) {
    state.activeJob = ev.snapshot;
    if (ev.snapshot.handoff) state.handoff = ev.snapshot.handoff;
    renderLive();
    return;
  }
  if (ev.kind === "log" && ev.message) {
    state.pendingLogs.push(ev.message);
    scheduleLogFlush();
    return;
  }
  if (ev.kind === "stage" && ev.stage) {
    const stages = Array.isArray(state.activeJob.stages) ? state.activeJob.stages.slice() : [];
    const idx = stages.findIndex((s) => s.id === ev.stage);
    const updated = {
      id: ev.stage,
      state: ev.state || "running",
      completed: ev.completed ?? null,
      total: ev.total ?? null,
      unit: ev.unit || "",
      message: ev.message || "",
    };
    if (idx >= 0) stages[idx] = { ...stages[idx], ...updated };
    else stages.push(updated);
    state.activeJob.stages = stages;
    state.activeJob.current_stage = ev.stage;
  }
  if ((ev.kind === "state" && ev.state) || (ev.kind === "artifact" && ev.state === "succeeded")) {
    state.activeJob.state = ev.state;
    if (ev.state === "awaiting_host") {
      api.getHandoff(state.activeJob.job_id).then((h) => {
        state.handoff = h;
        renderLive();
      }).catch(() => {});
    }
    if (ev.state === "succeeded" || ev.state === "failed" || ev.state === "cancelled") {
      closeEventStream();
      stopElapsedTicker();
      api.getJob(state.activeJob.job_id).then(async (snap) => {
        state.activeJob = snap;
        renderLive();
        if (snap.report_id) {
          await openReport(snap.report_id);
          setView("report");
        }
      }).catch(() => {});
      return;
    }
  }
  if (ev.progress_pct !== undefined) state.activeJob.progress_pct = ev.progress_pct;
  if (ev.cache_hits !== undefined) state.activeJob.cache_hits = ev.cache_hits;
  renderLive();
}

function scheduleLogFlush() {
  if (state.logFlushTimer) return;
  const delay = state.lowPower ? 500 : 120;
  state.logFlushTimer = setTimeout(() => {
    state.logFlushTimer = null;
    if (state.pendingLogs.length) {
      state.jobLogs.push(...state.pendingLogs);
      state.pendingLogs = [];
      if (state.jobLogs.length > 400) state.jobLogs = state.jobLogs.slice(-400);
      const logEl = document.getElementById("live-log-drawer");
      if (logEl) {
        logEl.textContent = state.jobLogs.join("\n");
        logEl.scrollTop = logEl.scrollHeight;
      }
    }
  }, delay);
}

function startElapsedTicker() {
  stopElapsedTicker();
  state.elapsedTimer = setInterval(() => {
    const job = state.activeJob;
    if (!job || (job.state !== "running" && job.state !== "awaiting_host" && job.state !== "queued")) {
      stopElapsedTicker();
      return;
    }
    const base = job.started_at || job.created_at;
    const node = document.getElementById("ribbon-elapsed");
    if (node && base) {
      const elapsed = (Date.now() - new Date(base).getTime()) / 1000;
      node.textContent = fmtElapsed(elapsed);
    }
  }, 1000);
}

function stopElapsedTicker() {
  if (state.elapsedTimer) clearInterval(state.elapsedTimer);
  state.elapsedTimer = null;
}

async function openExample(ex) {
  if (state.busy.sampleId) return;
  state.busy.sampleId = ex.id || ex.title || "sample";
  renderSampleButtons();
  showToast(t("loadingSample"));
  try {
    if (ex.report_id) {
      await openReport(ex.report_id);
    } else if (ex.json_id) {
      const loaded = await api.loadReport(ex.json_id);
      state.activeReport = loaded;
    }
    if (state.activeReport) {
      setDisconnected(false);
      state.activeSampleId = ex.id || null;
      state.reportPdfLang = state.activeReport.artifacts?.pdf_id ? "en" : (state.activeReport.artifacts?.pdf_zh_id ? "zh" : "en");
      setView("report");
      const title = state.activeReport.payload?.candidate_title || ex.title || ex.short_label || "Report";
      showToast(title, "ok");
    }
  } catch (err) {
    handleActionError(err);
  } finally {
    state.busy.sampleId = null;
    renderSampleButtons();
  }
}

async function openReport(reportId) {
  const loaded = await api.getReport(reportId);
  setDisconnected(false);
  state.activeReport = loaded;
  state.pageNum = 1;
  renderReport();
  renderViewer();
}

async function triggerRenderReportPdf(lang) {
  if (!state.activeReport || state.renderingPdf) return;
  state.renderingPdf = true;
  state.reportPdfLang = lang;
  renderViewer();
  try {
    const res = await api.renderReportPdf(state.activeReport.report_id, lang);
    setDisconnected(false);
    if (!state.activeReport.artifacts) state.activeReport.artifacts = {};
    if (lang === "zh") state.activeReport.artifacts.pdf_zh_id = res.pdf_id;
    else state.activeReport.artifacts.pdf_id = res.pdf_id;
    state.viewerTab = "report";
    state.pageNum = 1;
    showToast(`${lang.toUpperCase()} PDF ready`, "ok");
  } catch (err) {
    handleActionError(err);
  } finally {
    state.renderingPdf = false;
    renderViewer();
  }
}

// ---------- Modals ----------
function syncModalScrollLock() {
  const anyOpen = ["auth-modal", "bench-modal", "feedback-modal", "override-modal"].some((id) => {
    const n = document.getElementById(id);
    return n && !n.classList.contains("hidden");
  });
  document.body.classList.toggle("modal-open", anyOpen);
}

function closeDismissibleModals() {
  ["bench-modal", "feedback-modal", "override-modal"].forEach((id) => {
    const node = document.getElementById(id);
    if (node) node.classList.add("hidden");
  });
  state.pendingOverridePreflight = null;
  syncModalScrollLock();
}

function openOverrideModal(pre) {
  state.pendingOverridePreflight = pre;
  const host = document.getElementById("override-deviations");
  clearNode(host);
  const items = [...(pre.protocol_deviations || []), ...(pre.model_deviations || [])];
  items.forEach((item) => {
    const msg = typeof item === "string" ? item : (item.message || item.reason || JSON.stringify(item));
    host.appendChild(el("div", { class: "banner warn", text: msg }));
  });
  document.getElementById("override-reason").value = "";
  document.getElementById("override-modal").classList.remove("hidden");
  syncModalScrollLock();
}

function buildDiagnosticSummary() {
  const lines = [
    `P-Accept GUI: v4.2`,
    `Target Venue: ${activeVenueName()} ${state.form.year || ""}`.trim(),
    `Protocol Mode: ${state.form.tokenMode} | Model: ${state.form.model || "auto"}`,
  ];
  const p = state.activeReport?.payload;
  if (p) {
    const cal = p.calibration || {};
    const pos = cal.positioning || {};
    lines.push(
      `Report Venue: ${p.venue || ""} ${p.year || ""} (ref ${p.ref_venue || p.venue || ""} ${p.ref_year || ""})`.trim(),
      `Verdict: ${pos.label || pos.tier_key || "N/A"} | P(Accept): ${fmtPct(cal.p_accept, 1)} | Single-Shot: ${fmtPct(cal.p_single_shot, 1)}`,
      `Pipeline: ${p.pipeline || "N/A"} | Evaluator: ${p.ranking?.model || "N/A"}`,
    );
  }
  return lines.join("\n");
}

function renderFeedbackBody() {
  const body = document.getElementById("feedback-body");
  if (!body) return;
  clearNode(body);
  const diagText = buildDiagnosticSummary();
  body.append(
    el("p", { style: "margin:0 0 10px; line-height:1.55;", text: t("feedbackLead") }),
    el("div", { class: "banner warn", text: t("feedbackPrivacy") }),
    el("div", { style: "margin-top:14px;" }, [
      el("div", { class: "field-hint", style: "font-weight:600; margin-bottom:4px;", text: t("feedbackDiagTitle") }),
      el("pre", { class: "feedback-diag-box num", text: diagText }),
    ]),
    el("div", { class: "banner info", text: t("feedbackRoadmap") }),
    el("div", { class: "feedback-actions" }, [
      el("button", {
        type: "button",
        class: "btn-secondary",
        text: t("btnCopyDiag"),
        onclick: () => copyText(diagText),
      }),
      el("a", {
        class: "btn-brass",
        href: FEEDBACK_FORM_URL,
        target: "_blank",
        rel: "noopener noreferrer",
        text: t("btnOpenFeedbackForm"),
      }),
    ]),
  );
}

function openFeedbackModal() {
  document.getElementById("toast")?.classList.add("hidden");
  renderFeedbackBody();
  document.getElementById("feedback-modal").classList.remove("hidden");
  syncModalScrollLock();
}

async function openBenchmarksModal() {
  document.getElementById("toast")?.classList.add("hidden");
  const modal = document.getElementById("bench-modal");
  const body = document.getElementById("bench-body");
  modal.classList.remove("hidden");
  syncModalScrollLock();
  clearNode(body);
  body.scrollTop = 0;
  body.appendChild(el("p", { class: "field-hint", text: t("loadingSample") }));
  try {
    if (!state.benchmarks) state.benchmarks = await api.getBenchmarks();
    setDisconnected(false);
    clearNode(body);
    renderBenchmarksContent(body, state.benchmarks);
  } catch (err) {
    clearNode(body);
    if (isNetworkError(err)) setDisconnected(true);
    body.appendChild(el("div", { class: "banner error", text: isNetworkError(err) ? t("serverDisconnected") : err.message }));
  }
}

function renderBenchmarksContent(host, data) {
  if (!data || typeof data !== "object") {
    host.appendChild(el("p", { text: "No benchmark summary available." }));
    return;
  }

  const headline = Array.isArray(data.headline) ? data.headline : [];
  const tiers = Array.isArray(data.iclr2025_tiers) ? data.iclr2025_tiers : [];
  const safeToyRow = headline.find((r) => r.id === "safe_toy_guard");

  // Compact top summary strip instead of raw JSON key dumps
  const metaCells = [
    statCell(t("benchVersion"), "v4.2"),
    data.source ? statCell(t("benchSource"), String(data.source).split("/").pop()) : null,
    headline.length ? statCell(t("benchSplits"), String(headline.length)) : null,
    safeToyRow ? statCell(t("benchSafeToy"), "0 / 243") : null,
  ].filter(Boolean);
  if (metaCells.length) {
    host.appendChild(el("div", { class: "stat-strip", style: "margin-top:0; margin-bottom:16px;" }, metaCells));
  }

  if (headline.length) {
    host.appendChild(el("h3", { class: "section-title", style: "margin:0 0 8px;", text: t("benchHeadlineTitle") }));
    const thead = el("thead", null, el("tr", null, [
      t("benchColSplit"),
      t("benchColN"),
      t("benchColMetric"),
      t("benchColValue"),
      t("benchColCi"),
      t("benchColNotes"),
    ].map((c) => el("th", { text: c }))));

    const tbody = el("tbody", null, headline.map((r) => {
      const ciStr = Array.isArray(r.ci95) && r.ci95.length === 2
        ? `[${Number(r.ci95[0]).toFixed(3)}, ${Number(r.ci95[1]).toFixed(3)}]`
        : "-";
      const valStr = r.value !== null && r.value !== undefined ? Number(r.value).toFixed(3) : "-";
      const notesTd = el("td", { class: "bench-notes-cell" });
      if (r.notes) notesTd.appendChild(renderInlineRich(String(r.notes)));
      return el("tr", null, [
        el("td", { style: "font-weight:600;", text: r.split || r.id || "" }),
        el("td", { class: "num", text: r.n != null ? String(r.n) : "-" }),
        el("td", { style: "white-space:nowrap;", text: r.metric || "" }),
        el("td", { class: "num", style: "font-weight:700;", text: valStr }),
        el("td", { class: "num", style: "white-space:nowrap;", text: ciStr }),
        notesTd,
      ]);
    }));
    host.appendChild(el("div", { class: "table-wrap", style: "margin-bottom:18px;" }, el("table", { class: "data-table" }, [thead, tbody])));
  }

  if (tiers.length) {
    host.appendChild(el("h3", { class: "section-title", style: "margin:0 0 8px;", text: t("benchTiersTitle") }));
    const tierCard = el("div", { class: "audit-block", style: "margin-bottom:0;" }, tiers.map((row) => {
      const pct = Math.max(0, Math.min(100, Number(row.p_oracle || 0) * 100));
      return el("div", { class: "bench-tier-row" }, [
        el("span", { style: "font-weight:600;", text: row.tier || "" }),
        el("div", { class: "bench-tier-bar-track" }, el("div", { class: "bench-tier-bar-fill", style: `width:${pct.toFixed(1)}%;` })),
        el("span", { class: "num", style: "text-align:right; font-weight:700;", text: `${pct.toFixed(1)}%` }),
      ]);
    }));
    host.appendChild(tierCard);
  }
}

// ---------- Masthead Samples ----------
function renderSampleButtons() {
  const host = document.getElementById("sample-buttons");
  clearNode(host);
  state.examples.slice(0, 4).forEach((ex) => {
    const raw = `${ex.short_label || ""} ${ex.id || ""} ${ex.title || ""}`;
    const label = /CLM/i.test(raw) ? "CLM"
      : /Oral|Kinetix/i.test(raw) ? "Kinetix"
        : /RPU/i.test(raw) ? "RPU"
          : /Scale|Shattering/i.test(raw) ? "Scale"
            : (ex.short_label || ex.title || "Sample").slice(0, 10);
    const isBusy = state.busy.sampleId === (ex.id || ex.title || "sample");
    const isSelected = Boolean(state.activeSampleId && state.activeSampleId === ex.id && state.view === "report");
    host.appendChild(el("button", {
      type: "button",
      class: "sample-pill",
      "aria-pressed": String(isSelected),
      "aria-busy": isBusy ? "true" : null,
      disabled: Boolean(state.busy.sampleId && !isBusy),
      title: `${ex.title || label} (${ex.venue || ""} ${ex.year || ""})`,
      text: label,
      onclick: () => openExample(ex),
    }));
  });
}

// ---------- STATE 1: Configure & Inspect ----------
function renderConfigure() {
  const host = document.getElementById("view-configure");
  replacePaneContent(host, [
    buildManuscriptSection(),
    buildVenueSection(),
    buildRefsSection(),
    buildProtocolSection(),
    buildAdvancedDetails(),
    buildLaunchSection(),
  ]);
}

function buildManuscriptSection() {
  const fileInput = el("input", {
    type: "file",
    accept: ".pdf,.md,.txt",
    class: "sr-only",
    onchange: (ev) => {
      const f = ev.target.files?.[0];
      if (f) selectCandidateFile(f);
    },
  });

  const drop = el("div", {
    class: "dropzone",
    ondragenter: (ev) => { ev.preventDefault(); ev.currentTarget.classList.add("drag-over"); },
    ondragover: (ev) => { ev.preventDefault(); ev.currentTarget.classList.add("drag-over"); },
    ondragleave: (ev) => {
      if (!ev.currentTarget.contains(ev.relatedTarget)) ev.currentTarget.classList.remove("drag-over");
    },
    ondrop: (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      ev.currentTarget.classList.remove("drag-over");
      const f = ev.dataTransfer?.files?.[0];
      if (f) selectCandidateFile(f);
    },
  }, [
    el("div", { style: "font-weight:600;", text: t("dropTitle") }),
    fileInput,
    el("div", { class: "dropzone-actions" }, [
      el("button", { type: "button", class: "btn-secondary", text: t("btnPickFile"), onclick: () => fileInput.click() }),
      el("button", {
        type: "button",
        class: "btn-secondary",
        disabled: !state.candidate || state.busy.blind,
        "aria-busy": state.busy.blind ? "true" : null,
        text: state.busy.blind ? t("loadingBlind") : t("btnBlindPreview"),
        onclick: () => runBlindPreview(),
      }),
    ]),
  ]);

  const wsFiles = (state.config?.workspace_files || []).slice(0, 8);
  const quickPick = wsFiles.length ? el("div", { class: "quick-pick-list" }, [
    el("span", { class: "field-hint", style: "width:100%;", text: t("cwdQuickLabel") }),
    ...wsFiles.map((wf) => el("button", {
      type: "button",
      class: "quick-pick-btn",
      title: wf.name,
      text: wf.name,
      onclick: () => registerCandidatePath(wf.path || wf.name),
    })),
  ]) : null;

  const metaParts = [];
  if (state.candidate) {
    if (state.candidate.pages != null) metaParts.push(`${t("pagesLabel")}: ${state.candidate.pages}`);
    if (state.candidate.main_body_pages != null) metaParts.push(`${t("mainBodyLabel")}: ${state.candidate.main_body_pages}`);
    if (state.candidate.size_bytes != null) metaParts.push(`${Math.max(1, Math.round(state.candidate.size_bytes / 1024))} KB`);
  }

  const summary = state.candidate ? el("div", { class: "file-summary-card" }, [
    el("div", null, [
      el("div", { class: "file-summary-name", text: state.candidate.name }),
      metaParts.length ? el("div", { class: "file-summary-meta num", text: metaParts.join(" · ") }) : null,
    ]),
    el("span", { class: "status-mark cobalt", text: (state.candidate.ext || "FILE").replace(/^\./, "").toUpperCase() }),
  ]) : el("p", { class: "field-hint", style: "margin:10px 0 0;", text: t("noFileSelected") });

  let pcBanner = null;
  if (state.pageCheckResult) {
    const pc = state.pageCheckResult;
    const tone = pc.will_reject || pc.status === "error" ? "error" : (pc.status === "warn" ? "warn" : "ok");
    const detail = pc.limit && pc.main_body_pages != null ? ` (${t("mainBodyLabel")}: ${pc.main_body_pages} / ${t("limitLabel")}: ${pc.limit})` : "";
    pcBanner = el("div", { class: `banner ${tone}`, text: `${pc.message || pc.status}${detail}` });
  }

  const specimenBadge = state.candidate
    ? `${(state.candidate.ext || "PDF").replace(/^\./, "").toUpperCase()}${state.candidate.pages != null ? ` · ${state.candidate.pages} pp` : ""}`
    : (state.activeReport ? t("specimenSampleActive") : t("specimenAwaiting"));

  return el("section", { class: "panel-section card-manuscript" }, [
    el("div", { class: "section-head" }, [
      el("h2", { class: "section-title", text: t("secManuscript") }),
      el("span", { class: `status-mark ${state.candidate ? "emerald" : (state.activeReport ? "cobalt" : "")}`, text: specimenBadge }),
    ]),
    drop,
    quickPick,
    summary,
    pcBanner,
  ]);
}

function buildVenueSection() {
  const venueOptions = (state.presetsData.venues || []).map((v) => {
    const name = v.key || v.name || v.venue;
    return el("option", { value: name, selected: state.form.venue === name, text: v.display_name || name });
  });
  venueOptions.push(el("option", { value: "__custom__", selected: state.form.venue === "__custom__", text: t("labelCustomVenue") }));

  const vName = activeVenueName();
  const vMeta = findVenueMeta(vName, state.form.year);
  const refs = referenceSelection();
  const otherPreset = activeOtherPreset();
  const pStats = findPresetStats(refs.ref_venue || vName, refs.ref_year);
  const totalConf = state.presetsData.total_conferences || 0;
  const totalPapers = state.presetsData.total_papers || 0;

  const applyYearChange = (rawVal, { commit = false } = {}) => {
    const wasIcml = icmlPoolChoice();
    state.form.year = rawVal;
    state.peersResult = null;
    state.preflight = null;
    state.resolvedVenueMeta = null;
    const isIcml = icmlPoolChoice();
    const isFourDigitYear = /^\d{4}$/.test(String(rawVal || "").trim());
    if (commit) {
      refreshVenueMeta();
      runPageCheck();
      renderConfigure();
      renderViewer();
      return;
    }
    if (wasIcml !== isIcml || isFourDigitYear) {
      if (isFourDigitYear) {
        refreshVenueMeta();
        runPageCheck();
      }
      renderConfigureKeepingFocus("inp-year");
      renderViewer();
    } else {
      updateCliPreviewDom();
    }
  };

  let refPoolField;
  if (icmlPoolChoice()) {
    const curVal = state.refMode === "other_preset" && otherPreset ? otherPreset.key : "icml_2026";
    const quickOpts = [
      el("option", { value: "icml_2026", selected: curVal === "icml_2026", text: "ICML 2026" }),
      el("option", { value: "iclr_2027", selected: curVal === "iclr_2027", text: "ICLR 2027" }),
    ];
    if (otherPreset && otherPreset.key !== "icml_2026" && otherPreset.key !== "iclr_2027") {
      quickOpts.push(el("option", {
        value: otherPreset.key,
        selected: true,
        text: `${otherPreset.venue} ${otherPreset.year}`,
      }));
    }
    refPoolField = el("div", { class: "field" }, [
      el("label", { for: "sel-ref-venue", text: t("labelReferencePool") }),
      el("select", {
        id: "sel-ref-venue",
        onchange: (ev) => {
          const val = ev.target.value;
          if (val === "icml_2026") {
            state.refMode = "preset";
            state.form.otherPresetKey = "";
          } else {
            state.refMode = "other_preset";
            state.form.otherPresetKey = val;
          }
          state.preflight = null;
          state.peersResult = null;
          renderConfigure();
          renderViewer();
        },
      }, quickOpts),
    ]);
  } else if (state.refMode === "other_preset" && otherPreset) {
    refPoolField = el("div", { class: "field" }, [
      el("label", { for: "sel-ref-venue", text: t("labelReferencePool") }),
      el("select", {
        id: "sel-ref-venue",
        onchange: (ev) => {
          const val = ev.target.value;
          if (val === "__default__") {
            state.refMode = "preset";
            state.form.otherPresetKey = "";
          } else {
            state.refMode = "other_preset";
            state.form.otherPresetKey = val;
          }
          state.preflight = null;
          state.peersResult = null;
          renderConfigure();
          renderViewer();
        },
      }, [
        el("option", { value: "__default__", selected: false, text: t("useDefaultPoolOption") }),
        ...sortedPresets().map((p) => el("option", {
          value: p.key,
          selected: p.key === otherPreset.key,
          text: `${p.venue} ${p.year}`,
        })),
      ]),
    ]);
  } else {
    refPoolField = el("div", { class: "field" }, [
      el("label", { for: "inp-ref-year", text: t("labelRefYear") }),
      el("input", {
        id: "inp-ref-year",
        type: "number",
        value: state.form.refYear,
        placeholder: "Auto",
        oninput: (ev) => { state.form.refYear = ev.target.value; state.preflight = null; state.peersResult = null; updateCliPreviewDom(); },
        onchange: (ev) => { state.form.refYear = ev.target.value; state.preflight = null; state.peersResult = null; updateCliPreviewDom(); },
      }),
    ]);
  }

  const grid = el("div", { class: "field-grid" }, [
    el("div", { class: "field" }, [
      el("label", { for: "sel-venue", text: t("labelVenue") }),
      el("select", {
        id: "sel-venue",
        onchange: (ev) => {
          state.form.venue = ev.target.value;
          if (state.refMode === "other_preset") {
            state.refMode = "preset";
            state.form.otherPresetKey = "";
          }
          state.peersResult = null;
          state.preflight = null;
          state.resolvedVenueMeta = null;
          refreshVenueMeta();
          runPageCheck();
          renderConfigure();
          renderViewer();
        },
      }, venueOptions),
    ]),
    el("div", { class: "field" }, [
      el("label", { for: "inp-year", text: t("labelYear") }),
      el("input", {
        id: "inp-year",
        type: "number",
        value: state.form.year,
        oninput: (ev) => applyYearChange(ev.target.value, { commit: false }),
        onchange: (ev) => applyYearChange(ev.target.value, { commit: true }),
      }),
    ]),
    state.form.venue === "__custom__" ? el("div", { class: "field field-span-2" }, [
      el("label", { for: "inp-custom-venue", text: t("labelCustomVenue") }),
      el("input", {
        id: "inp-custom-venue",
        type: "text",
        value: state.form.customVenue,
        oninput: (ev) => {
          state.form.customVenue = ev.target.value;
          state.preflight = null;
          updateCliPreviewDom();
        },
        onchange: (ev) => {
          state.form.customVenue = ev.target.value;
          state.preflight = null;
          state.resolvedVenueMeta = null;
          runPageCheck();
          renderConfigure();
        },
      }),
    ]) : null,
    refPoolField,
    el("div", { class: "field" }, [
      el("label", { for: "inp-accept-rate" }, [subLabel(`${t("labelAcceptRate")} `, "π", "v", " (opt.)")]),
      el("input", {
        id: "inp-accept-rate",
        type: "number",
        step: "0.01",
        min: "0.01",
        max: "0.99",
        value: state.form.acceptRate,
        placeholder: vMeta?.accept_rate ? String(vMeta.accept_rate) : "Auto",
        oninput: (ev) => { state.form.acceptRate = ev.target.value; state.preflight = null; updateCliPreviewDom(); },
        onchange: (ev) => { state.form.acceptRate = ev.target.value; state.preflight = null; updateCliPreviewDom(); },
      }),
    ]),
  ]);

  const statCells = [
    vMeta?.accept_rate != null ? statCellNode(subLabel(`${t("metricPi")} `, "π", "v"), fmtPct(vMeta.accept_rate, 1)) : null,
    vMeta?.noise_ratio_v != null ? statCellNode(subLabel(`${t("metricNoiseRatio")} `, "v", "v"), fmtNum(vMeta.noise_ratio_v, 2)) : null,
    vMeta?.arbuzov_gamma != null ? statCellNode(subLabel(`${t("metricGamma")} `, "γ", "v"), fmtNum(vMeta.arbuzov_gamma, 2)) : null,
    vMeta?.n_reviewers != null ? statCellNode(t("metricReviewers"), fmtNum(vMeta.n_reviewers, 2)) : null,
  ].filter(Boolean);
  const readout = statCells.length ? el("div", { class: "stat-strip" }, statCells) : null;
  const poolHint = (pStats.directPdfs > 0 || vMeta?.main_body_page_limit)
    ? el("p", {
      class: "field-hint num",
      style: "margin:8px 0 0;",
      text: [
        pStats.directPdfs > 0 ? `${t("metricDirectPdf")}: ${pStats.directPdfs}` : null,
        vMeta?.main_body_page_limit ? `${t("limitLabel")}: ${vMeta.main_body_page_limit}p` : null,
      ].filter(Boolean).join(" · "),
    })
    : null;

  return el("section", { class: "panel-section card-venue" }, [
    el("div", { class: "section-head" }, [
      el("h2", { class: "section-title", text: t("secVenue") }),
      el("span", {
        class: "section-sub num",
        text: totalPapers ? `${totalConf} ${t("labelVenuesCount")} · ${totalPapers.toLocaleString()} ${t("labelPapersCount")}` : "",
      }),
    ]),
    grid,
    icmlPoolChoice() ? el("p", { class: "field-hint", text: t("icmlPoolHint") }) : null,
    readout,
    poolHint,
  ]);
}

function buildRefsSection() {
  const presets = sortedPresets();
  const selectedOther = activeOtherPreset();
  const modeSeg = el("div", { class: "segmented", role: "group" }, [
    el("button", {
      type: "button",
      class: "seg-btn",
      "aria-pressed": String(state.refMode === "preset"),
      onclick: () => {
        state.refMode = "preset";
        state.form.otherPresetKey = "";
        state.preflight = null;
        state.peersResult = null;
        renderConfigure();
        renderViewer();
      },
    }, [el("strong", { text: t("modePreset") }), el("span", { text: t("modePresetSub") })]),
    el("button", {
      type: "button",
      class: "seg-btn",
      "aria-pressed": String(state.refMode === "other_preset"),
      onclick: () => {
        state.refMode = "other_preset";
        if (!findPresetByKey(state.form.otherPresetKey)) {
          state.form.otherPresetKey = defaultOtherPresetKey();
        }
        state.preflight = null;
        state.peersResult = null;
        renderConfigure();
        renderViewer();
      },
    }, [el("strong", { text: t("modeOtherPreset") }), el("span", { text: t("modeOtherPresetSub") })]),
    el("button", {
      type: "button",
      class: "seg-btn",
      "aria-pressed": String(state.refMode === "local"),
      onclick: () => {
        state.refMode = "local";
        state.preflight = null;
        renderConfigure();
      },
    }, [el("strong", { text: t("modeLocal") }), el("span", { text: t("modeLocalSub") })]),
  ]);

  const otherPresetBox = state.refMode === "other_preset" ? el("div", { style: "margin-top:10px;" }, [
    el("div", { class: "field" }, [
      el("label", { for: "sel-other-preset", text: t("labelOtherPreset") }),
      el("select", {
        id: "sel-other-preset",
        onchange: (ev) => {
          state.form.otherPresetKey = ev.target.value;
          state.preflight = null;
          state.peersResult = null;
          renderConfigure();
          renderViewer();
        },
      }, presets.map((p) => el("option", {
        value: p.key,
        selected: selectedOther ? p.key === selectedOther.key : false,
        text: presetOptionLabel(p),
      }))),
    ]),
    el("p", { class: "field-hint", style: "margin-top:6px;", text: t("otherPresetHint") }),
    selectedOther?.provisional_top
      ? el("p", { class: "field-hint", style: "margin-top:4px;", text: t("otherPresetProvisionalHint") })
      : null,
  ]) : null;

  const uploadRefFiles = async (files) => {
    if (!files.length) return;
    try {
      let poolId = state.uploadedRefPool?.pool_id || "";
      let last = null;
      for (const f of files) {
        last = await api.uploadFile(f, { role: "ref", poolId });
        poolId = last.pool_id || poolId;
      }
      if (last) {
        state.uploadedRefPool = { pool_id: last.pool_id, refs_id: last.refs_id || last.pool_id, pdf_count: last.pdf_count };
        renderConfigure();
        showToast(`${files.length} PDF(s) uploaded`, "ok");
      }
    } catch (err) {
      showToast(err.message, "error");
    }
  };

  const refUpload = el("input", {
    type: "file",
    accept: ".pdf",
    multiple: true,
    class: "sr-only",
    onchange: (ev) => uploadRefFiles(Array.from(ev.target.files || [])),
  });

  const pathInp = el("input", { type: "text", id: "inp-refs-path", placeholder: "/path/to/refs_dir" });

  const localBox = state.refMode === "local" ? el("div", {
    style: "margin-top:10px;",
    class: "dropzone",
    ondragenter: (ev) => { ev.preventDefault(); ev.currentTarget.classList.add("drag-over"); },
    ondragover: (ev) => { ev.preventDefault(); ev.currentTarget.classList.add("drag-over"); },
    ondragleave: (ev) => {
      if (!ev.currentTarget.contains(ev.relatedTarget)) ev.currentTarget.classList.remove("drag-over");
    },
    ondrop: (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      ev.currentTarget.classList.remove("drag-over");
      const files = Array.from(ev.dataTransfer?.files || []).filter((f) => f.name.toLowerCase().endsWith(".pdf"));
      if (files.length) uploadRefFiles(files);
    },
  }, [
    refUpload,
    el("div", { class: "field-hint", style: "margin-bottom:8px;", text: t("dropRefsTitle") }),
    el("div", { class: "field-grid" }, [
      el("button", { type: "button", class: "btn-secondary", text: t("labelUploadRefs"), onclick: () => refUpload.click() }),
      el("button", {
        type: "button",
        class: "btn-secondary",
        text: t("btnRegisterPath"),
        onclick: async () => {
          const val = pathInp.value.trim();
          if (!val) return;
          try {
            const rec = await api.registerPath(val, "refs_dir");
            state.uploadedRefPool = { pool_id: rec.id, refs_id: rec.id, pdf_count: rec.pdf_count };
            renderConfigure();
            showToast(rec.name, "ok");
          } catch (err) {
            showToast(err.message, "error");
          }
        },
      }),
    ]),
    el("div", { class: "field", style: "margin-top:8px; text-align:left;" }, [
      el("label", { for: "inp-refs-path", text: t("labelRegisterRefs") }),
      pathInp,
    ]),
    state.uploadedRefPool ? el("div", { class: "banner info num", style: "text-align:left;", text: `Pool ${state.uploadedRefPool.refs_id} · ${state.uploadedRefPool.pdf_count ?? "?"} PDFs` }) : null,
  ]) : null;

  return el("section", { class: "panel-section card-refs" }, [
    el("div", { class: "section-head" }, [
      el("h2", { class: "section-title", text: t("secRefs") }),
      el("button", {
        type: "button",
        class: "btn-secondary",
        disabled: !state.candidate || state.busy.peers,
        "aria-busy": state.busy.peers ? "true" : null,
        text: state.busy.peers ? t("loadingPeers") : t("btnPreviewPeers"),
        onclick: () => runPeerPreview(),
      }),
    ]),
    modeSeg,
    otherPresetBox,
    localBox,
    el("div", { class: "field-grid", style: "margin-top:12px;" }, [
      el("div", { class: "field" }, [
        el("label", { for: "sel-ref-strategy", text: t("labelRefSelection") }),
        el("select", {
          id: "sel-ref-strategy",
          onchange: (ev) => { state.form.refSelection = ev.target.value; state.preflight = null; updateCliPreviewDom(); },
        }, [
          el("option", { value: "topic_matched", selected: state.form.refSelection === "topic_matched", text: t("selTopicMatched") }),
          el("option", { value: "random", selected: state.form.refSelection === "random", text: t("selRandom") }),
        ]),
      ]),
      el("div", { class: "field" }, [
        el("label", { for: "inp-ref-topic", text: t("labelRefTopic") }),
        el("input", {
          id: "inp-ref-topic",
          type: "text",
          value: state.form.refTopic,
          oninput: (ev) => { state.form.refTopic = ev.target.value; updateCliPreviewDom(); },
          onchange: (ev) => { state.form.refTopic = ev.target.value; updateCliPreviewDom(); },
        }),
      ]),
    ]),
  ]);
}

function buildProtocolSection() {
  const tokenSeg = el("div", { class: "segmented", role: "group" }, [
    ["save", "tokenSave", "tokenSaveSub"],
    ["standard", "tokenStandard", "tokenStandardSub"],
    ["min", "tokenMin", "tokenMinSub"],
  ].map(([val, titleKey, subKey]) => el("button", {
    type: "button",
    class: "seg-btn",
    "aria-pressed": String(state.form.tokenMode === val),
    onclick: () => { state.form.tokenMode = val; state.preflight = null; renderConfigure(); },
  }, [el("strong", { text: t(titleKey) }), el("span", { text: t(subKey) })])));

  const rec = (state.modelsData.recommended_models || []).filter((m) => {
    const spec = typeof m === "string" ? m : (m.spec || m.model || "");
    return spec && spec !== "auto";
  });
  const modelOpts = [
    el("option", { value: "auto", selected: state.form.model === "auto", text: `auto (${state.modelsData.default_spec || "detected"})` }),
    ...rec.map((m) => {
      const spec = typeof m === "string" ? m : (m.spec || m.model || "");
      const label = typeof m === "string" ? m : `${spec}${m.tier ? ` [${m.tier}]` : ""}`;
      return el("option", { value: spec, selected: state.form.model === spec, text: label });
    }),
  ];
  const ensembleOpts = [
    el("option", { value: "", selected: !state.form.ensembleModel, text: t("noneOption") }),
    ...rec.map((m) => {
      const spec = typeof m === "string" ? m : (m.spec || m.model || "");
      return el("option", { value: spec, selected: state.form.ensembleModel === spec, text: spec });
    }),
  ];
  const effortList = state.modelsData.codex_efforts || ["low", "medium", "high"];
  const tier = state.modelsData.default_classification?.tier || state.preflight?.model_tier || "";
  const tierTone = tier === "frontier" ? "emerald" : (tier === "weak" ? "crimson" : "amber");

  return el("section", { class: "panel-section card-protocol" }, [
    el("div", { class: "section-head" }, [
      el("h2", { class: "section-title", text: t("secProtocol") }),
      tier ? el("span", { class: `status-mark ${tierTone}`, text: tier.toUpperCase() }) : null,
    ]),
    tokenSeg,
    el("div", { class: "field-grid", style: "margin-top:12px;" }, [
      el("div", { class: "field" }, [
        el("label", { for: "sel-model", text: t("labelBackendModel") }),
        el("select", { id: "sel-model", onchange: (ev) => { state.form.model = ev.target.value; state.preflight = null; updateCliPreviewDom(); } }, modelOpts),
      ]),
      el("div", { class: "field" }, [
        el("label", { for: "sel-ensemble", text: t("labelEnsembleModel") }),
        el("select", { id: "sel-ensemble", onchange: (ev) => { state.form.ensembleModel = ev.target.value; state.preflight = null; updateCliPreviewDom(); } }, ensembleOpts),
      ]),
      el("div", { class: "field" }, [
        el("label", { for: "sel-effort", text: t("labelCodexEffort") }),
        el("select", { id: "sel-effort", onchange: (ev) => { state.form.codexEffort = ev.target.value; state.preflight = null; updateCliPreviewDom(); } }, [
          el("option", { value: "", selected: !state.form.codexEffort, text: "Default" }),
          ...effortList.map((ef) => el("option", { value: ef, selected: state.form.codexEffort === ef, text: ef })),
        ]),
      ]),
      el("div", { class: "field" }, [
        el("label", { for: "sel-lang", text: t("labelReportLang") }),
        el("select", { id: "sel-lang", onchange: (ev) => { state.form.lang = ev.target.value; updateCliPreviewDom(); } }, [
          el("option", { value: "en", selected: state.form.lang === "en", text: "English (en)" }),
          el("option", { value: "zh", selected: state.form.lang === "zh", text: "简体中文 (zh)" }),
        ]),
      ]),
    ]),
  ]);
}

function buildAdvancedDetails() {
  const f = state.form;
  const chk = (key, labelKey) => el("label", { class: "checkbox-row" }, [
    el("input", {
      type: "checkbox",
      checked: Boolean(f[key]),
      onchange: (ev) => { f[key] = ev.target.checked; state.preflight = null; updateCliPreviewDom(); },
    }),
    el("span", { text: t(labelKey) }),
  ]);

  const numField = (key, labelKey, attrs = {}) => el("div", { class: "field" }, [
    el("label", { text: t(labelKey) }),
    el("input", {
      type: "number",
      value: f[key],
      ...attrs,
      oninput: (ev) => { f[key] = ev.target.value; state.preflight = null; updateCliPreviewDom(); },
      onchange: (ev) => { f[key] = ev.target.value; state.preflight = null; updateCliPreviewDom(); },
    }),
  ]);

  return el("details", {
    class: "archival-details",
    open: state.advancedOpen,
    ontoggle: (ev) => { state.advancedOpen = ev.target.open; },
  }, [
    el("summary", { text: t("secAdvanced") }),
    el("div", { class: "details-body" }, [
      el("div", { style: "display:grid; gap:8px; margin-bottom:12px;" }, [
        chk("vision", "optVision"),
        chk("pairwise", "optPairwise"),
        chk("swapPairwise", "optSwapPairwise"),
        chk("noiseScaling", "optNoiseScaling"),
        chk("oral", "optOral"),
        chk("useCache", "optUseCache"),
      ]),
      el("div", { class: "field-grid-3" }, [
        numField("pairwiseAlpha", "labelPairwiseAlpha", { step: "0.05", min: "0", max: "1" }),
        numField("k", "labelKOverride", { min: "2", max: "30", placeholder: "Auto" }),
        numField("permutations", "labelMOverride", { min: "1", max: "9", placeholder: "Auto" }),
        numField("oralK", "labelOralK", { min: "2", max: "20", placeholder: "Auto" }),
        numField("oralAwards", "labelOralAwards", { min: "0", max: "10" }),
        numField("recencyOffset", "labelRecencyOffset", { step: "0.05", placeholder: "Auto" }),
        numField("maxChars", "labelMaxChars", { min: "10000", step: "5000" }),
        numField("workers", "labelWorkers", { min: "1", max: "16" }),
        numField("seed", "labelSeed"),
      ]),
    ]),
  ]);
}

function buildLaunchSection() {
  const cliStr = buildCliPreviewString();
  let statusBanner = null;
  if (state.preflight) {
    const ok = state.preflight.compliant && !state.preflight.requires_weak_override;
    statusBanner = el("div", {
      class: `banner ${ok ? "ok" : "warn"}`,
      text: ok ? t("preflightOk") : t("preflightWarn"),
    });
  }
  return el("section", { class: "panel-section card-launch" }, [
    el("div", { class: "section-head" }, [
      el("h2", { class: "section-title", text: t("secLaunch") }),
      el("button", { type: "button", class: "btn-secondary", text: t("btnCopyCli"), onclick: () => copyText(cliStr) }),
    ]),
    el("pre", { id: "cli-preview-box", class: "cli-box cli-code", text: cliStr }),
    statusBanner,
    el("div", { class: "cta-bar" }, [
      el("button", {
        type: "button",
        class: "btn-secondary",
        disabled: !state.candidate || state.busy.preflight,
        "aria-busy": state.busy.preflight ? "true" : null,
        text: t("btnPreflight"),
        onclick: () => runPreflight(),
      }),
      el("button", {
        type: "button",
        class: "btn-primary",
        disabled: !state.candidate || state.busy.start,
        "aria-busy": state.busy.start ? "true" : null,
        text: t("btnStartEval"),
        onclick: () => handleStartClick(),
      }),
    ]),
  ]);
}

// ---------- STATE 2: Live Forensic Run ----------
function renderLive() {
  const ribbon = document.getElementById("progress-ribbon");
  const job = state.activeJob;
  if (state.view === "live") ribbon.classList.remove("hidden");

  const stageNode = document.getElementById("ribbon-stage");
  const dotNode = document.getElementById("ribbon-dot");
  const msgNode = document.getElementById("ribbon-msg");
  const progNode = document.getElementById("ribbon-progress");
  const cacheNode = document.getElementById("ribbon-cache");
  const fillNode = document.getElementById("progress-fill");
  const barRole = document.getElementById("progress-bar-role");
  const cancelBtn = document.getElementById("btn-cancel-job");

  if (!job) {
    if (dotNode) dotNode.className = "ribbon-dot state-idle";
    stageNode.textContent = t("stateIdle");
    msgNode.textContent = "";
    progNode.textContent = "0%";
    cacheNode.textContent = "0";
    fillNode.className = "progress-fill";
    fillNode.style.width = "0%";
    cancelBtn.disabled = true;
  } else {
    if (dotNode) dotNode.className = `ribbon-dot state-${job.state || "idle"}`;
    const curStage = job.current_stage ? stageLabel(job.current_stage) : (stateLabel(job.state));
    stageNode.textContent = curStage;
    const activeStageObj = (job.stages || []).find((s) => s.id === job.current_stage);
    msgNode.textContent = activeStageObj?.message || job.error || stateLabel(job.state);
    const pct = typeof job.progress_pct === "number" ? Math.round(job.progress_pct) : null;
    progNode.textContent = pct !== null ? `${pct}%` : "…";
    cacheNode.textContent = String(job.cache_hits || 0);
    barRole.setAttribute("aria-valuenow", String(pct ?? 0));
    fillNode.className = `progress-fill state-${job.state}${pct === null && job.state === "running" ? " indeterminate" : ""}`;
    fillNode.style.width = pct !== null ? `${Math.min(100, Math.max(0, pct))}%` : (job.state === "running" ? "35%" : "0%");
    cancelBtn.disabled = !["running", "queued", "awaiting_host"].includes(job.state);
  }

  const host = document.getElementById("view-live");
  if (!job) {
    replacePaneContent(host, [el("div", { class: "panel-section" }, buildEmptyStage({
      title: t("noActiveJobTitle"),
      desc: t("noActiveJobDesc"),
      actionLabel: t("tabConfigure"),
      onAction: () => setView("configure"),
    }))]);
    return;
  }

  const liveNodes = [];
  if (job.state === "awaiting_host" && state.handoff) {
    liveNodes.push(buildHandoffBanner(state.handoff));
  }

  const dagSection = el("section", { class: "panel-section" }, [
    el("div", { class: "section-head" }, [
      el("h2", { class: "section-title", text: t("secPipelineDag") }),
      el("span", { class: `status-mark ${job.state === "succeeded" ? "emerald" : job.state === "failed" ? "crimson" : "cobalt"}`, text: stateLabel(job.state) }),
    ]),
    el("div", { class: "dag-wrap", id: "live-dag-slot" }),
  ]);
  liveNodes.push(dagSection);

  const stageList = normalizeStages(job.stages || []);
  renderPipelineDag(dagSection.querySelector("#live-dag-slot"), stageList, vizOpts());

  const cards = el("section", { class: "panel-section" }, [
    el("div", { class: "section-head" }, [el("h2", { class: "section-title", text: t("secStageDetail") })]),
    el("div", { class: "stage-card-grid" }, stageList.map((s) => el("div", { class: `stage-card state-${s.state}` }, [
      el("div", { class: "stage-card-head" }, [
        el("span", { text: stageLabel(s.id) }),
        el("span", { class: "num", text: s.total != null ? `${s.completed ?? 0}/${s.total}` : s.state }),
      ]),
      el("div", { class: "stage-card-msg", text: s.message || (s.state === "pending" ? t("stageWaiting") : stateLabel(s.state)) }),
    ]))),
  ]);
  liveNodes.push(cards);

  const logSection = el("details", { class: "archival-details", open: true }, [
    el("summary", { text: t("secLogs") }),
    el("div", { class: "details-body" }, [
      el("pre", { class: "log-drawer", id: "live-log-drawer", text: state.jobLogs.join("\n") || t("noLogsYet") }),
    ]),
  ]);
  liveNodes.push(logSection);
  replacePaneContent(host, liveNodes);
}

function buildHandoffBanner(h) {
  const promptText = h.skill_prompt || `Run P-Accept host workflow with progress_file=${h.progress_file || ""}`;
  const argsText = JSON.stringify(h.evaluate_args || {}, null, 2);
  const handoffPath = h.handoff_path || h.tasks_path || (h.subagent_dir ? `${h.subagent_dir}/handoff.json` : "");
  const stages = state.activeJob?.stages || [];
  const completedCount = h.completed ?? stages.filter((s) => s.state === "completed").length;
  const totalCount = h.total ?? (stages.length || STAGE_ORDER.length);
  return el("section", { class: "panel-section", style: "border-left:4px solid var(--forensic-amber); background:var(--forensic-amber-bg);" }, [
    el("div", { class: "section-head" }, [
      el("h2", { class: "section-title", text: t("handoffTitle") }),
      el("span", { class: "status-mark amber num", text: `${t("handoffTasksLabel")}: ${completedCount} / ${totalCount}` }),
    ]),
    el("p", { style: "margin:0 0 8px; font-size:13px;", text: t("handoffDesc") }),
    handoffPath ? el("p", { class: "field-hint num", style: "margin:0 0 8px;", text: `${t("handoffFileLabel")}: ${handoffPath}` }) : null,
    el("pre", { class: "cli-box cli-code", text: promptText }),
    el("div", { class: "cta-bar" }, [
      el("button", { type: "button", class: "btn-primary", text: t("btnCopyHostCmd"), onclick: () => copyText(promptText) }),
      el("button", { type: "button", class: "btn-secondary", text: t("btnCopyArgs"), onclick: () => copyText(argsText) }),
      el("span", { class: "field-hint", text: t("watchingLabel") }),
    ]),
  ]);
}

function normalizeStages(stages) {
  const byId = new Map(stages.map((s) => [s.id, s]));
  return STAGE_ORDER.map((id) => byId.get(id) || { id, state: "pending", completed: null, total: null, unit: "", message: "" });
}

function stateLabel(st) {
  const map = {
    idle: t("stateIdle"),
    queued: t("stateQueued"),
    running: t("stateRunning"),
    awaiting_host: t("stateAwaitingHost"),
    succeeded: t("stateSucceeded"),
    failed: t("stateFailed"),
    cancelled: t("stateCancelled"),
  };
  return map[st] || st;
}

// ---------- STATE 3: Verdict & Forensic Report ----------
function renderReport() {
  const host = document.getElementById("view-report");
  if (!state.activeReport || !state.activeReport.payload) {
    const firstEx = state.examples[0] || null;
    replacePaneContent(host, [el("div", { class: "panel-section" }, buildEmptyStage({
      title: t("noReportTitle"),
      desc: t("noReportDesc"),
      actionLabel: firstEx ? `${t("archiveLabel")} ${firstEx.short_label || "CLM"}` : "",
      onAction: firstEx ? () => openExample(firstEx) : null,
    }))]);
    return;
  }
  const p = state.activeReport.payload;
  const nodes = [
    buildVerdictCard(p),
    p.provisional_top ? el("p", { class: "panel-section", text: t("provisionalIclr") }) : null,
    buildDiagnosticsCard(p),
    buildReceiptAndSanityCard(p),
    (p.pairwise && Array.isArray(p.pairwise.anchor_details) && p.pairwise.anchor_details.length) ? buildPairwiseCard(p.pairwise) : null,
    p.oral_comparison ? buildStage2Card(p.oral_comparison) : null,
    (Array.isArray(p.reference_pool) && p.reference_pool.length) ? buildCohortTableCard(p) : null,
    p.dossier ? buildDossierCard(p.dossier) : null,
  ];
  replacePaneContent(host, nodes);
}

function buildVerdictCard(p) {
  const cal = p.calibration || {};
  const pos = cal.positioning || {};
  const tierLabel = getLang() === "zh" ? (pos.label_zh || pos.label || "Verdict") : (pos.label || "Verdict");
  const sealSlot = el("div", { class: "seal-slot" });
  renderProtocolSeal(sealSlot, p.protocol_audit || {}, vizOpts());

  const rulerSlot = el("div", { style: "margin-top:8px;" });
  renderCalibrationRuler(rulerSlot, cal, vizOpts());

  const ciStr = cal.ci_low != null && cal.ci_high != null ? `${fmtPct(cal.ci_low, 0)}–${fmtPct(cal.ci_high, 0)}` : null;
  const liftStr = pos.lift_vs_prior != null ? `${fmtNum(pos.lift_vs_prior, 2)}×` : null;
  const tierKey = (pos.tier_key || "").toLowerCase();
  const tierToneClass = tierKey.includes("reject") ? "tone-crimson"
    : tierKey.includes("borderline") ? "tone-amber"
      : tierKey.includes("accept") ? "" : "tone-cobalt";
  const gammaVal = cal.venue_noise_gamma;
  const gammaStr = gammaVal != null ? fmtNum(gammaVal, 2) : null;

  const subParts = [
    [p.venue, p.year].filter(Boolean).join(" "),
    p.ref_year ? `ref ${p.ref_venue || p.venue} ${p.ref_year}` : "",
    p.ranking?.model || "",
    p.pipeline || "",
  ].filter(Boolean);

  const metaCells = [
    ciStr ? statCell(t("labelCi90"), ciStr) : null,
    cal.p_single_shot != null ? statCell(t("labelSingleShot"), fmtPct(cal.p_single_shot, 1)) : null,
    liftStr ? statCellNode(subLabel(`${t("labelLift")} `, "π", "v"), liftStr) : null,
    gammaStr ? statCellNode(subLabel(`${t("labelGamma")} `, "γ", "v"), gammaStr) : null,
  ].filter(Boolean);

  let summaryNode = null;
  const localizedSummary = getLang() === "zh"
    ? (pos.summary_zh || t("tierSummaries")?.[tierKey] || pos.summary)
    : pos.summary;
  if (localizedSummary) {
    summaryNode = el("p", { class: "field-hint", style: "margin:10px 0 0;" });
    summaryNode.appendChild(renderInlineRich(localizedSummary));
  }

  const feedbackBar = el("div", { class: "verdict-feedback-bar" }, [
    el("span", { text: t("verdictFeedbackPrompt") }),
    el("button", {
      type: "button",
      class: "btn-brass",
      text: t("verdictFeedbackCta"),
      onclick: () => openFeedbackModal(),
    }),
  ]);

  return el("section", { class: "panel-section card-verdict-luxury" }, [
    el("div", { class: "verdict-crest-band" }, [
      el("div", { class: "verdict-header" }, [
        el("div", null, [
          el("div", { class: `verdict-tier-deck ${tierToneClass}`, text: tierLabel }),
          el("h2", { class: "verdict-title", text: p.candidate_title || p.candidate || "Manuscript" }),
          subParts.length ? el("p", { class: "verdict-subtitle num", text: subParts.join(" · ") }) : null,
        ]),
        sealSlot,
      ]),
    ]),
    el("div", { class: "verdict-body-pad" }, [
      el("div", { class: "oracle-metric-row" }, [
        el("div", { class: "oracle-pct num", text: fmtPct(cal.p_accept, 1) }),
        metaCells.length ? el("div", { class: "oracle-meta-grid" }, metaCells) : null,
      ]),
      rulerSlot,
      summaryNode,
      feedbackBar,
    ]),
  ]);
}

function statCell(label, val) {
  return el("div", { class: "stat-cell" }, [
    el("div", { class: "stat-cell-label", text: label }),
    el("div", { class: "stat-cell-val num", text: val }),
  ]);
}

function buildDiagnosticsCard(p) {
  const vhBox = el("div", { class: "viz-box" });
  const dimBox = el("div", { class: "viz-box" });
  renderVhQuadrant(vhBox, p, vizOpts());
  renderDimensionDotPlot(dimBox, p.ranking || {}, vizOpts());
  return el("section", { class: "panel-section card-diagnostics" }, [
    el("div", { class: "section-head" }, [el("h2", { class: "section-title", text: t("secDimensions") })]),
    el("div", { class: "viz-grid-2" }, [vhBox, dimBox]),
  ]);
}

function buildReceiptAndSanityCard(p) {
  const audit = p.protocol_audit || {};
  const prov = audit.provenance_counts || {};
  const provStr = Object.entries(prov).filter(([, v]) => v != null && v !== 0).map(([k, v]) => `${k}: ${v}`).join(" · ");
  const receiptCells = [
    (audit.k_refs != null || audit.permutations != null) ? statCell("K / M", `${audit.k_refs ?? "-"} / ${audit.permutations ?? "-"}`) : null,
    audit.ref_selection ? statCell("Selection", audit.ref_selection) : null,
    audit.blinding_audit_passed !== undefined ? statCell("Blinding", audit.blinding_audit_passed ? "PASS" : "FAIL") : null,
    audit.vision !== undefined ? statCell("Vision", audit.vision ? "ON" : "OFF") : null,
  ].filter(Boolean);
  const receipt = receiptCells.length ? el("div", { class: "stat-strip" }, receiptCells) : null;

  let sanityBlock = null;
  const san = p.sanity_check || p.tier_concordance;
  if (san) {
    const sanParts = [
      san.somers_d != null ? `${t("sanitySomersD")} ${fmtNum(san.somers_d, 3)}` : null,
      san.concordance != null ? `${t("sanityConcordance")} ${fmtNum(san.concordance, 3)}` : null,
      san.p_value != null ? `${t("sanityPval")} ${fmtNum(san.p_value, 4)}` : null,
    ].filter(Boolean);
    if (sanParts.length) {
      sanityBlock = el("div", { class: "banner info", style: "margin-top:10px;" }, [
        el("strong", { text: `${t("secSanity")}: ` }),
        document.createTextNode(sanParts.join(" · ")),
      ]);
    }
  }

  return el("section", { class: "panel-section card-receipt" }, [
    el("div", { class: "section-head" }, [
      el("h2", { class: "section-title", text: t("secProtocolReceipt") }),
      el("span", { class: `status-mark ${audit.compliant ? "emerald" : "amber"}`, text: audit.status_label || (audit.compliant ? "VERIFIED" : "OVERRIDE") }),
    ]),
    receipt,
    provStr ? el("p", { class: "field-hint num", style: "margin:8px 0 0;", text: `Provenance: ${provStr}` }) : null,
    sanityBlock,
  ]);
}

function buildPairwiseCard(pw) {
  const mkRichCol = (cls, labelText, content) => {
    const body = el("div");
    renderRichText(body, content);
    return el("div", { class: cls }, [
      el("div", { class: "judicial-label", text: labelText }),
      body,
    ]);
  };
  const items = pw.anchor_details.map((a) => {
    const tone = a.cand_won ? "emerald" : "crimson";
    const splitCols = [
      a.advocate_cand ? mkRichCol("judicial-col prosecutor", t("pwAdvocate"), a.advocate_cand) : null,
      a.skeptic_cand ? mkRichCol("judicial-col defender", t("pwSkeptic"), a.skeptic_cand) : null,
    ].filter(Boolean);
    const judgeNode = a.verdict_reason ? mkRichCol("judicial-verdict", t("pwJudge"), a.verdict_reason) : null;
    return el("details", { class: "pairwise-card" }, [
      el("summary", null, [
        el("span", { text: a.ref_key }),
        el("span", { class: `status-mark ${tone} num`, text: `${a.outcome || (a.cand_won ? "WIN" : "LOSS")} · ${a.position_consistent ? "A/B=B/A" : "FLIP"}` }),
      ]),
      el("div", { class: "pairwise-body" }, [
        splitCols.length ? el("div", { class: "judicial-split" }, splitCols) : null,
        judgeNode,
      ]),
    ]);
  });

  const subMetrics = [
    pw.pw_win_rate != null ? `${t("pwWinRate")}: ${fmtPct(pw.pw_win_rate, 0)}` : null,
    pw.swap_consistency_rate != null ? `${t("pwConsistency")}: ${fmtPct(pw.swap_consistency_rate, 0)}` : null,
  ].filter(Boolean).join(" · ");

  return el("section", { class: "panel-section card-pairwise" }, [
    el("div", { class: "section-head" }, [
      el("h2", { class: "section-title", text: t("secPairwise") }),
      subMetrics ? el("span", { class: "section-sub num", text: subMetrics }) : null,
    ]),
    ...items,
  ]);
}

function buildStage2Card(s2) {
  if (!s2) return null;
  const st = String(s2.status || "").toLowerCase();
  if (st === "below_threshold" || st === "disabled" || st === "skipped") return null;
  const standingLabel = getLang() === "zh" ? (s2.standing?.label_zh || s2.standing?.label_en || "") : (s2.standing?.label_en || "");
  const basket = getLang() === "zh" ? (s2.basket_mix_zh || s2.basket_mix || "") : (s2.basket_mix || "");
  const awards = s2.award_standing && s2.award_standing.n_awards != null
    ? `${s2.award_standing.beaten ?? 0}/${s2.award_standing.n_awards}`
    : "";
  const refs = Array.isArray(s2.references) ? s2.references : [];
  if (!standingLabel && s2.accepted_score == null && !refs.length) return null;

  const statCells = [
    s2.accepted_score != null ? statCell(t("s2AcceptedScore"), fmtPct(s2.accepted_score, 1)) : null,
    basket ? statCell(t("s2Basket"), basket) : null,
    awards ? statCell(t("s2AwardsBeaten"), awards) : null,
    s2.overall_mean_rank != null ? statCell(t("colMeanRank"), fmtNum(s2.overall_mean_rank, 2)) : null,
  ].filter(Boolean);
  const table = refs.length ? buildPeerTable(refs, { showMeanRank: true }) : null;

  return el("section", { class: "panel-section card-stage2" }, [
    el("div", { class: "section-head" }, [
      el("h2", { class: "section-title", text: t("secStage2") }),
      standingLabel ? el("span", { class: "status-mark royal", text: standingLabel }) : null,
    ]),
    statCells.length ? el("div", { class: "stat-strip" }, statCells) : null,
    el("p", { class: "field-hint", style: "margin:8px 0 10px;", text: t("s2GateNote") }),
    table,
  ]);
}

function buildCohortTableCard(p) {
  const ranks = p.ranking?.ref_mean_ranks_overall || {};
  const enriched = p.reference_pool.map((r) => ({
    ...r,
    blind_mean_rank: r.blind_mean_rank ?? ranks[r.paper_id] ?? null,
  }));
  return el("section", { class: "panel-section card-cohort" }, [
    el("div", { class: "section-head" }, [el("h2", { class: "section-title", text: t("secCohort") })]),
    buildPeerTable(enriched, { showMeanRank: true }),
  ]);
}

function resolvePeerSource(r) {
  const pdfUrl = safeExternalUrl(r.pdf_url || (typeof r.source_url === "string" && r.source_url.endsWith(".pdf") ? r.source_url : ""));
  if (pdfUrl) return { href: pdfUrl, label: "PDF ↗" };
  const openRevUrl = r.openreview_id ? safeExternalUrl(`https://openreview.net/forum?id=${encodeURIComponent(r.openreview_id)}`) : null;
  if (openRevUrl) return { href: openRevUrl, label: "OpenReview ↗" };
  const rawUrl = safeExternalUrl(r.source_url || r.url);
  if (rawUrl) return { href: rawUrl, label: rawUrl.includes("openreview.net") ? "OpenReview ↗" : (rawUrl.includes("doi.org") ? "DOI ↗" : "Link ↗") };
  const doi = typeof r.doi === "string" && r.doi.trim() ? r.doi.trim() : "";
  const doiUrl = doi ? safeExternalUrl(doi.startsWith("http") ? doi : `https://doi.org/${doi}`) : null;
  if (doiUrl) return { href: doiUrl, label: "DOI ↗" };
  return null;
}

function buildPeerTable(rows, { showMeanRank = false } = {}) {
  const hasPages = rows.some((r) => r.pages != null);
  const headCols = [t("colRank"), t("colPaper"), t("colTier"), t("colSim")];
  if (hasPages) headCols.push(t("colPages"));
  headCols.push(t("colProvenance"));
  if (showMeanRank) headCols.push(t("colMeanRank"));
  const thead = el("thead", null, el("tr", null, headCols.map((c) => el("th", { text: c }))));
  const tbody = el("tbody", null, rows.map((r, i) => {
    const src = resolvePeerSource(r);
    const titleNode = src
      ? el("a", { href: src.href, target: "_blank", rel: "noopener noreferrer", text: r.title || r.paper_id || "Paper" })
      : el("span", { text: r.title || r.paper_id || "Paper" });
    const sim = Number(r.topic_similarity ?? r.similarity ?? 0);
    const simPct = Math.min(100, Math.max(0, sim * 100 * 2.5));
    const tier = r.award_name || r.tier || "accepted";
    const sourceNode = src
      ? el("a", { href: src.href, target: "_blank", rel: "noopener noreferrer", text: src.label })
      : el("span", { class: "field-hint", text: r.provenance || r.source || t("sourcePreset") });
    const cells = [
      el("td", { class: "num", text: String(i + 1) }),
      el("td", null, [titleNode, r.paper_id ? el("div", { class: "field-hint num", text: r.paper_id }) : null]),
      el("td", null, el("span", { class: `status-mark ${tier.toLowerCase().includes("award") || tier.toLowerCase().includes("outstanding") ? "royal" : ""}`, text: tier })),
      el("td", { class: "sim-bar-cell num" }, [
        el("div", { text: fmtNum(sim, 3) }),
        el("div", { class: "sim-track" }, el("div", { class: "sim-fill", style: `width:${simPct.toFixed(1)}%;` })),
      ]),
    ];
    if (hasPages) cells.push(el("td", { class: "num", text: r.pages != null ? String(r.pages) : "-" }));
    cells.push(el("td", null, sourceNode));
    if (showMeanRank) cells.push(el("td", { class: "num", text: r.blind_mean_rank != null ? fmtNum(r.blind_mean_rank, 2) : "-" }));
    return el("tr", null, cells);
  }));
  return el("div", { class: "table-wrap" }, el("table", { class: "data-table" }, [thead, tbody]));
}

function buildDossierCard(d) {
  const mkAudit = (titleKey, text) => {
    if (!text || !String(text).trim()) return null;
    const body = el("div");
    renderRichText(body, String(text));
    return el("div", { class: "audit-block" }, [
      el("h4", { text: t(titleKey) }),
      body,
    ]);
  };
  const mkList = (titleKey, items) => {
    const clean = Array.isArray(items)
      ? items.map((item) => (typeof item === "string" ? item : (item?.summary || item?.action || ""))).filter((s) => s && s.trim())
      : [];
    if (!clean.length) return null;
    return el("div", { class: "audit-block" }, [
      el("h4", { text: t(titleKey) }),
      el("ul", { class: "dossier-list" }, clean.map((txt) => {
        const li = el("li");
        li.appendChild(renderInlineRich(txt));
        return li;
      })),
    ]);
  };

  const fatalBanner = d.fatal_flaw_reason ? el("div", { class: `banner ${d.fatal_flaw_severity === "major" ? "warn" : "info"}`, style: "margin-bottom:10px;" }, [
    el("strong", { text: d.fatal_flaw_severity ? `${t("dossierFatalFlaw")} (${d.fatal_flaw_severity}): ` : `${t("dossierFatalFlaw")}: ` }),
    renderInlineRich(d.fatal_flaw_reason),
  ]) : null;

  const champBanner = d.champion_reason ? el("div", { class: "banner ok", style: "margin-bottom:10px;" }, [
    el("strong", { text: d.champion_strength ? `${t("dossierChampion")} (${d.champion_strength}): ` : `${t("dossierChampion")}: ` }),
    renderInlineRich(d.champion_reason),
  ]) : null;

  const blocks = [
    fatalBanner,
    champBanner,
    mkList("dossierStrengths", d.key_strengths),
    mkList("dossierWeaknesses", d.key_weaknesses_and_gaps),
    mkList("dossierPriorities", d.revision_priorities),
    mkAudit("auditNovelty", d.novelty_and_delta_audit),
    mkAudit("auditMethodology", d.methodology_and_soundness_audit),
    mkAudit("auditEvaluation", d.full_evaluation_and_visual_audit),
    mkAudit("auditWriting", d.writing_and_presentation_audit),
  ].filter(Boolean);

  if (!blocks.length) return null;

  return el("section", { class: "panel-section card-dossier" }, [
    el("div", { class: "section-head" }, [
      el("h2", { class: "section-title", text: t("secDossier") }),
      d.research_area ? el("span", { class: "section-sub", text: d.research_area }) : null,
    ]),
    ...blocks,
  ]);
}

// ---------- Right Pane Specimen Viewer ----------
function getVisibleViewerTabs() {
  const hasCandidate = Boolean(state.candidate || state.activeReport?.artifacts?.candidate_id);
  const hasReport = Boolean(state.activeReport);
  const visible = {
    candidate: hasCandidate || !hasReport,
    report: hasReport,
    peers: Boolean(state.candidate || state.peersResult),
    blind: Boolean(state.candidate || state.blindPreview),
  };
  return visible;
}

function renderViewer() {
  const visible = getVisibleViewerTabs();
  if (!visible[state.viewerTab]) {
    state.viewerTab = (state.view === "report" && visible.report)
      ? "report"
      : (visible.candidate ? "candidate" : (visible.report ? "report" : "candidate"));
  }
  ["candidate", "report", "peers", "blind"].forEach((name) => {
    const btn = document.getElementById(`vtab-${name}`);
    if (!btn) return;
    btn.classList.toggle("hidden", !visible[name]);
    btn.setAttribute("aria-selected", String(state.viewerTab === name));
  });
  const tools = document.getElementById("viewer-tools");
  const body = document.getElementById("viewer-body");
  clearNode(tools);
  clearNode(body);

  if (state.viewerTab === "peers") {
    renderPeersViewer(tools, body);
    return;
  }
  if (state.viewerTab === "blind") {
    renderBlindViewer(tools, body);
    return;
  }

  const isReport = state.viewerTab === "report";
  let fileId = null;
  let totalPages = null;
  let fileExt = ".pdf";
  if (isReport && state.activeReport) {
    const arts = state.activeReport.artifacts || {};
    fileId = state.reportPdfLang === "zh" ? (arts.pdf_zh_id || arts.pdf_id) : (arts.pdf_id || arts.pdf_zh_id);
    tools.appendChild(el("button", { type: "button", class: "btn-control", disabled: state.renderingPdf, "aria-busy": state.renderingPdf && state.reportPdfLang === "en" ? "true" : null, text: t("btnRenderEn"), onclick: () => triggerRenderReportPdf("en") }));
    tools.appendChild(el("button", { type: "button", class: "btn-control", disabled: state.renderingPdf, "aria-busy": state.renderingPdf && state.reportPdfLang === "zh" ? "true" : null, text: t("btnRenderZh"), onclick: () => triggerRenderReportPdf("zh") }));
    if (fileId) tools.appendChild(el("a", { class: "btn-control", href: api.fileContentUrl(fileId), download: "", text: t("btnDlPdf") }));
    if (arts.md_id) tools.appendChild(el("a", { class: "btn-control", href: api.fileContentUrl(arts.md_id), download: "", text: t("btnDlMd") }));
    if (arts.json_id) tools.appendChild(el("a", { class: "btn-control", href: api.fileContentUrl(arts.json_id), download: "", text: t("btnDlJson") }));
  } else if (state.candidate) {
    fileId = state.candidate.id;
    totalPages = state.candidate.pages || null;
    fileExt = (state.candidate.ext || ".pdf").toLowerCase();
  } else if (state.activeReport?.artifacts?.candidate_id) {
    fileId = state.activeReport.artifacts.candidate_id;
  }

  const isPdfFile = fileExt === ".pdf";
  if (fileId && isPdfFile) {
    tools.appendChild(el("div", { class: "pdf-mode-seg", role: "group", "aria-label": "PDF display mode" }, [
      el("button", {
        type: "button",
        class: "btn-control",
        "aria-pressed": String(state.pdfRenderMode === "pages"),
        text: t("btnPageView"),
        onclick: () => { state.pdfRenderMode = "pages"; renderViewer(); },
      }),
      el("button", {
        type: "button",
        class: "btn-control",
        "aria-pressed": String(state.pdfRenderMode === "native"),
        text: t("btnNativeView"),
        onclick: () => { state.pdfRenderMode = "native"; renderViewer(); },
      }),
    ]));
    tools.appendChild(el("a", {
      class: "btn-control",
      href: api.fileContentUrl(fileId),
      target: "_blank",
      rel: "noopener noreferrer",
      text: t("btnOpenTab"),
    }));
  } else if (fileId) {
    tools.appendChild(el("a", {
      class: "btn-control",
      href: api.fileContentUrl(fileId),
      download: "",
      text: fileExt.replace(/^\./, "").toUpperCase(),
    }));
  }

  if (isReport && state.renderingPdf) {
    body.appendChild(buildEmptyStage({ title: t("renderingPdf"), desc: t("loadingPage") }));
    return;
  }

  if (!fileId) {
    const firstEx = state.examples[0] || null;
    body.appendChild(buildEmptyStage({
      title: isReport ? t("noReportTitle") : t("emptyCandidateTitle"),
      desc: isReport ? t("noReportDesc") : t("emptyCandidateDesc"),
      actionLabel: isReport && firstEx ? `${t("archiveLabel")} ${firstEx.short_label || "CLM"}` : "",
      onAction: isReport && firstEx ? () => openExample(firstEx) : null,
    }));
    return;
  }

  if (!isPdfFile) {
    const sheet = el("article", { class: "text-specimen-sheet" }, [
      el("p", { class: "field-hint", text: t("loadingPage") }),
    ]);
    body.appendChild(el("div", { class: "page-view-wrap" }, sheet));
    const currentId = fileId;
    fetch(api.fileContentUrl(fileId), { credentials: "same-origin" })
      .then((resp) => (resp.ok ? resp.text() : Promise.reject(new Error(`HTTP ${resp.status}`))))
      .then((txt) => {
        setDisconnected(false);
        if (state.candidate?.id === currentId || state.viewerTab === "candidate") {
          renderRichText(sheet, txt.slice(0, 80000));
        }
      })
      .catch((err) => {
        if (isNetworkError(err)) setDisconnected(true);
        clearNode(sheet);
        sheet.appendChild(el("div", { class: "banner error", text: isNetworkError(err) ? t("serverDisconnected") : err.message }));
      });
    return;
  }

  if (state.pdfRenderMode === "pages") {
    const pageInput = el("input", {
      type: "number",
      min: "1",
      class: "page-input num",
      value: String(state.pageNum),
      onchange: (ev) => { state.pageNum = Math.max(1, Number(ev.target.value) || 1); renderViewer(); },
    });
    const zoomSel = el("select", {
      style: "width:auto; min-height:30px;",
      onchange: (ev) => { state.pageWidth = Number(ev.target.value) || 960; renderViewer(); },
    }, [640, 960, 1280, 1520].map((w) => el("option", { value: String(w), selected: state.pageWidth === w, text: `${w}px` })));

    body.appendChild(el("div", { class: "page-view-wrap" }, [
      el("div", { class: "page-toolbar" }, [
        el("button", { type: "button", class: "btn-control", disabled: state.pageNum <= 1, text: t("btnPrevPage"), onclick: () => { state.pageNum = Math.max(1, state.pageNum - 1); renderViewer(); } }),
        pageInput,
        totalPages ? el("span", { class: "field-hint num", text: `${t("pageOf")} ${totalPages}` }) : null,
        el("button", { type: "button", class: "btn-control", disabled: Boolean(totalPages && state.pageNum >= totalPages), text: t("btnNextPage"), onclick: () => { state.pageNum += 1; renderViewer(); } }),
        zoomSel,
      ]),
      createSafeMediaImage({
        src: api.filePageUrl(fileId, state.pageNum, state.pageWidth),
        alt: `PDF page ${state.pageNum}`,
        className: "pdf-page-img",
        loadingText: t("loadingPage"),
        onRetry: () => renderViewer(),
      }),
    ]));
  } else {
    body.appendChild(el("iframe", {
      class: "pdf-frame",
      title: isReport ? "Report PDF viewer" : "Candidate PDF viewer",
      src: api.fileContentUrl(fileId),
    }));
  }
}

function renderPeersViewer(tools, body) {
  if (state.candidate || state.peersResult) {
    tools.appendChild(el("label", { class: "checkbox-row" }, [
      el("input", {
        type: "checkbox",
        checked: state.peersOralOnly,
        onchange: (ev) => { state.peersOralOnly = ev.target.checked; runPeerPreview(); },
      }),
      el("span", { text: t("oralOnlyFilter") }),
    ]));
  }

  if (!state.peersResult) {
    body.appendChild(buildEmptyStage({
      title: state.busy.peers ? t("loadingPeers") : t("emptyPeersTitle"),
      desc: t("emptyPeersDesc"),
      actionLabel: state.candidate ? t("btnPreviewPeers") : "",
      onAction: state.candidate ? () => runPeerPreview() : null,
      busy: state.busy.peers,
    }));
    return;
  }
  const matches = state.peersResult.matches || [];
  const rawPreset = state.peersResult.preset;
  const presetLabel = typeof rawPreset === "string"
    ? rawPreset
    : (rawPreset && typeof rawPreset === "object"
      ? (rawPreset.label || [rawPreset.venue, rawPreset.year].filter(Boolean).join(" ") || rawPreset.name || rawPreset.id || "")
      : "");
  const bannerText = presetLabel
    ? `${t("peersCount")}: ${matches.length} · ${presetLabel}`
    : `${t("peersCount")}: ${matches.length}`;
  body.appendChild(el("div", { class: "blind-preview-pane" }, [
    el("div", { class: "banner info num", text: bannerText }),
    matches.length ? el("div", { style: "margin-top:12px;" }, buildPeerTable(matches, { showMeanRank: false })) : null,
  ]));
}

function renderBlindViewer(tools, body) {
  if (!state.blindPreview) {
    body.appendChild(buildEmptyStage({
      title: state.busy.blind ? t("loadingBlind") : t("emptyBlindTitle"),
      desc: t("emptyBlindDesc"),
      actionLabel: state.candidate ? t("btnBlindPreview") : "",
      onAction: state.candidate ? () => runBlindPreview() : null,
      busy: state.busy.blind,
    }));
    return;
  }
  const bp = state.blindPreview;
  const montages = Array.isArray(bp.montage_ids) ? bp.montage_ids.filter(Boolean) : [];
  const blindStats = [
    bp.main_body_pages != null ? statCell(t("mainBodyLabel"), String(bp.main_body_pages)) : null,
    bp.redacted_chars != null ? statCell(t("redactedChars"), String(bp.redacted_chars)) : null,
    bp.raw_chars != null ? statCell(t("rawChars"), String(bp.raw_chars)) : null,
    montages.length > 0 ? statCell("Montages", String(montages.length)) : null,
  ].filter(Boolean);

  const montageGrid = montages.length ? el("div", { class: "montage-grid" }, montages.map((mid, idx) => el("figure", { class: "montage-card", style: "margin:0;" }, [
    createSafeMediaImage({
      src: api.fileContentUrl(mid),
      alt: `Blind-masked page montage ${idx + 1}`,
      loadingText: t("loadingPage"),
      onRetry: () => renderViewer(),
    }),
  ]))) : null;

  let excerptBlock = null;
  if (bp.preview_excerpt && String(bp.preview_excerpt).trim()) {
    const excerptBody = el("div");
    renderRichText(excerptBody, String(bp.preview_excerpt));
    excerptBlock = el("div", { class: "audit-block", style: "margin-top:12px;" }, [
      el("h4", { text: t("anonymizedExcerpt") }),
      excerptBody,
    ]);
  }

  body.appendChild(el("div", { class: "blind-preview-pane" }, [
    el("div", { class: `banner ${bp.leakage_passed ? "ok" : "warn"}`, text: bp.leakage_passed ? t("blindPassed") : t("blindFailed") }),
    blindStats.length ? el("div", { class: "stat-strip" }, blindStats) : null,
    montageGrid,
    excerptBlock,
  ]));
}

function renderAll() {
  renderConfigure();
  renderLive();
  renderReport();
  renderViewer();
}

// ---------- Split-Pane Resizer ----------
function initResizer() {
  const handle = document.getElementById("pane-resizer");
  let dragging = false;
  handle.addEventListener("pointerdown", (ev) => {
    dragging = true;
    handle.classList.add("dragging");
    handle.setPointerCapture(ev.pointerId);
  });
  handle.addEventListener("pointermove", (ev) => {
    if (!dragging) return;
    const pct = Math.min(72, Math.max(28, (ev.clientX / window.innerWidth) * 100));
    const val = `${pct.toFixed(1)}%`;
    document.documentElement.style.setProperty("--left-pane", val);
  });
  const stop = () => {
    if (!dragging) return;
    dragging = false;
    handle.classList.remove("dragging");
    try {
      const val = getComputedStyle(document.documentElement).getPropertyValue("--left-pane").trim();
      localStorage.setItem("p_accept_left_pane", val);
    } catch {
      // ignore storage errors
    }
  };
  handle.addEventListener("pointerup", stop);
  handle.addEventListener("pointercancel", stop);
}

// ---------- Event Wiring ----------
function wireEvents() {
  ["configure", "live", "report"].forEach((view) => {
    document.getElementById(`tab-${view}`).addEventListener("click", () => setView(view));
  });
  ["candidate", "report", "peers", "blind"].forEach((vt) => {
    document.getElementById(`vtab-${vt}`).addEventListener("click", () => setViewerTab(vt));
  });
  document.getElementById("mobile-btn-workbench").addEventListener("click", () => setMobilePane("workbench"));
  document.getElementById("mobile-btn-specimen").addEventListener("click", () => setMobilePane("specimen"));
  document.getElementById("btn-benchmarks").addEventListener("click", () => openBenchmarksModal());
  document.getElementById("bench-close").addEventListener("click", () => closeDismissibleModals());
  document.getElementById("btn-feedback").addEventListener("click", () => openFeedbackModal());
  document.getElementById("feedback-close").addEventListener("click", () => closeDismissibleModals());
  document.getElementById("btn-retry-connect").addEventListener("click", () => bootstrapApp());

  const switchLang = (lang) => {
    setLang(lang);
    applyModes();
    renderSampleButtons();
    renderAll();
    if (!document.getElementById("feedback-modal").classList.contains("hidden")) {
      renderFeedbackBody();
    }
    if (!document.getElementById("bench-modal").classList.contains("hidden") && state.benchmarks) {
      const body = document.getElementById("bench-body");
      clearNode(body);
      renderBenchmarksContent(body, state.benchmarks);
    }
  };
  document.getElementById("btn-lang").addEventListener("click", () => {
    switchLang(getLang() === "en" ? "zh" : "en");
  });

  const settingsBtn = document.getElementById("btn-display-settings");
  const settingsPop = document.getElementById("settings-popover");
  const videoBtn = document.getElementById("btn-videos");
  const videoPop = document.getElementById("video-popover");

  const closeSettingsPopover = () => {
    if (settingsPop) settingsPop.classList.add("hidden");
    if (settingsBtn) settingsBtn.setAttribute("aria-expanded", "false");
  };
  const closeVideoPopover = () => {
    if (videoPop) videoPop.classList.add("hidden");
    if (videoBtn) videoBtn.setAttribute("aria-expanded", "false");
  };

  if (settingsBtn && settingsPop) {
    settingsBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      closeVideoPopover();
      const willOpen = settingsPop.classList.contains("hidden");
      settingsPop.classList.toggle("hidden", !willOpen);
      settingsBtn.setAttribute("aria-expanded", String(willOpen));
    });
  }
  if (videoBtn && videoPop) {
    videoBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      closeSettingsPopover();
      renderVideoPopover();
      const willOpen = videoPop.classList.contains("hidden");
      videoPop.classList.toggle("hidden", !willOpen);
      videoBtn.setAttribute("aria-expanded", String(willOpen));
    });
  }
  document.addEventListener("click", (ev) => {
    if (settingsPop && !settingsPop.classList.contains("hidden") && !settingsPop.contains(ev.target) && !settingsBtn.contains(ev.target)) {
      closeSettingsPopover();
    }
    if (videoPop && !videoPop.classList.contains("hidden") && !videoPop.contains(ev.target) && !videoBtn.contains(ev.target)) {
      closeVideoPopover();
    }
  });

  ["bench-modal", "feedback-modal", "override-modal"].forEach((id) => {
    const backdrop = document.getElementById(id);
    backdrop.addEventListener("click", (ev) => {
      if (ev.target === backdrop) closeDismissibleModals();
    });
  });

  window.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      closeDismissibleModals();
      closeSettingsPopover();
      closeVideoPopover();
    }
  });
  document.getElementById("btn-low-power").addEventListener("click", () => {
    state.lowPower = !state.lowPower;
    try { localStorage.setItem("p_accept_low_power", String(state.lowPower)); } catch { /* ignore */ }
    applyModes();
    renderAll();
  });
  document.getElementById("btn-contrast").addEventListener("click", () => {
    state.highContrast = !state.highContrast;
    try { localStorage.setItem("p_accept_contrast", state.highContrast ? "high" : "normal"); } catch { /* ignore */ }
    applyModes();
    renderAll();
  });

  document.getElementById("btn-cancel-job").addEventListener("click", async () => {
    if (!state.activeJob) return;
    try {
      const snap = await api.cancelJob(state.activeJob.job_id);
      if (snap && snap.job_id) {
        state.activeJob = snap;
        closeEventStream();
        stopElapsedTicker();
        renderLive();
      }
      showToast("Cancellation requested", "ok");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  document.getElementById("auth-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const tok = document.getElementById("auth-token-input").value.trim();
    if (!tok) return;
    try {
      await createSession(tok);
      document.getElementById("auth-modal").classList.add("hidden");
      await loadInitialData();
    } catch (err) {
      showAuthModal(err.message || t("authError"));
    }
  });

  document.getElementById("override-cancel").addEventListener("click", () => {
    closeDismissibleModals();
  });

  document.getElementById("override-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const reason = document.getElementById("override-reason").value.trim();
    if (!reason || !state.pendingOverridePreflight) return;
    const pre = state.pendingOverridePreflight;
    closeDismissibleModals();
    await launchEvaluation(buildEvalRequest({
      allowProtocol: pre.requires_protocol_override ? reason : null,
      allowWeak: pre.requires_weak_override ? reason : null,
    }));
  });

  window.addEventListener("dragover", (ev) => {
    ev.preventDefault();
  });
  window.addEventListener("drop", (ev) => {
    ev.preventDefault();
  });

  window.addEventListener("pagehide", () => {
    closeEventStream();
    stopElapsedTicker();
  });

  initResizer();
}

detectInitialModes();
wireEvents();
bootstrapApp();
