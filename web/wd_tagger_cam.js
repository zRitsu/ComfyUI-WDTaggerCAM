import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import {
  CATEGORY_FILTERS,
  OVERLAY_MODES,
  QUICK_GROUP_PRESETS,
  SEMANTIC_GROUPS,
  SEMANTIC_GROUP_MAP,
  decodeCams,
  formatTagName,
  getSemanticGroupInfo,
  normalizeTagKey,
  paintTaggerCanvas,
  parseTagKeySet,
  queryTagsAtPoint,
  strengthTierForScore,
  unpadCamToImageAspect,
} from "./cam_renderer.js";

const STYLESHEET_ID = "comfyui-wd-tagger-cam-styles";
const CSS_URL = new URL("./wd_tagger_cam.css", import.meta.url).href;
const MIN_WIDGET_HEIGHT = 310;
const GENERAL_CATEGORIES = new Set([0]);
const CHARACTER_CATEGORIES = new Set([4]);
const WIDGET_NODE_NAMES = new Set(["WDTaggerCAM", "WDTaggerCAMInspector"]);

let modalUidCounter = 0;
const ACTIVE_CONTROLLERS = new Set();

function ensureStylesheet() {
  if (typeof document === "undefined") {
    return;
  }
  if (document.getElementById(STYLESHEET_ID)) {
    return;
  }
  const link = document.createElement("link");
  link.id = STYLESHEET_ID;
  link.rel = "stylesheet";
  link.href = CSS_URL;
  document.head.appendChild(link);
}

function stopCanvasPropagation(el) {
  for (const evt of ["pointerdown", "mousedown", "wheel", "contextmenu"]) {
    el.addEventListener(evt, (e) => {
      e.stopPropagation();
    });
  }
  el.addEventListener("keydown", (e) => {
    e.stopPropagation();
  });
}

function buildViewUrl(info) {
  if (!info || !info.filename) {
    return "";
  }
  const fname = encodeURIComponent(info.filename);
  const ftype = encodeURIComponent(info.type || "temp");
  const sub = info.subfolder ? `&subfolder=${encodeURIComponent(info.subfolder)}` : "";
  return `/view?filename=${fname}${sub}&type=${ftype}`;
}

function installLightDismissFallback(dialog) {
  if ("closedBy" in HTMLDialogElement.prototype) {
    return;
  }
  let pressedOutside = false;
  const isOutside = (e) => {
    const r = dialog.getBoundingClientRect();
    return (
      e.clientX < r.left ||
      e.clientX > r.right ||
      e.clientY < r.top ||
      e.clientY > r.bottom
    );
  };
  dialog.addEventListener("pointerdown", (e) => {
    pressedOutside = isOutside(e);
  });
  dialog.addEventListener("pointerup", (e) => {
    if (pressedOutside && isOutside(e)) {
      dialog.close();
    }
    pressedOutside = false;
  });
}

function createWDTaggerCAMController(node, inputName) {
  ensureStylesheet();
  modalUidCounter += 1;
  const uid = modalUidCounter;

  const state = {
    image: null, // { filename, subfolder, type }
    imageUrl: "",
    imageHash: "",
    sessionId: "",
    uncheckedTags: new Set(), // normalized raw_name keys
    pinnedTags: [], // array of normalized raw_name keys (preserves pin order)
    hoveredIndex: null,
    inspectMode: false,
    cursorNorm: null,
    lockedPoint: null,
    pointFilterHits: new Map(), // tag.index -> localVal
    pointHits: [], // [{ label, localVal, index }]
    result: null, // payload from /wd_tagger_cam/analyze or /session
    camsU8: new Uint8Array(0),
    camCache: new Map(), // tag.index -> { data, w, h }
    modelsInfo: [],
    downloadState: { running: false, model_key: "", percent: 0, message: "" },
    analyzing: false,
    imgEl: null,
    inlineRect: { x: 0, y: 0, w: 0, h: 0 },
    modalRect: { x: 0, y: 0, w: 0, h: 0 },
    inlineOverlayCache: { key: "", canvases: [] },
    modalOverlayCache: { key: "", canvases: [] },
    syncingWidgets: false,
    upstreamParams: {},
    upstreamIgnoredTags: new Set(),
    upstreamExcludedTags: new Set(),
    activeGroupFilter: "all",
    modalEls: null,
    destroyed: false,
  };

  function getNodeWidget(name) {
    return node?.widgets?.find((w) => w.name === name) || null;
  }

  function getParam(name, fallback) {
    const w = getNodeWidget(name);
    if (w !== undefined && w !== null && w.value !== undefined) {
      return w.value;
    }
    if (Object.prototype.hasOwnProperty.call(state.upstreamParams, name)) {
      return state.upstreamParams[name];
    }
    return fallback;
  }

  function setParam(name, value) {
    const w = getNodeWidget(name);
    if (!w) {
      state.upstreamParams[name] = value;
      return;
    }
    if (w.value === value) {
      return;
    }
    state.syncingWidgets = true;
    try {
      w.value = value;
      if (typeof w.callback === "function") {
        w.callback(value);
      }
      node.setDirtyCanvas?.(true, true);
    } finally {
      state.syncingWidgets = false;
    }
  }

  function hookNodeWidgets() {
    if (!Array.isArray(node?.widgets)) {
      return;
    }
    const watched = [
      "model",
      "general_threshold",
      "character_threshold",
      "replace_underscores",
      "include_characters",
      "overlay_mode",
      "overlay_opacity",
      "ignore_tags",
    ];
    for (const name of watched) {
      const w = getNodeWidget(name);
      if (!w) {
        continue;
      }
      if (!w._wdtHooked) {
        w._wdtHooked = true;
        const origCb = w.callback;
        w.callback = function (...args) {
          const ret = origCb ? origCb.apply(this, args) : undefined;
          if (!state.syncingWidgets) {
            onExternalParamChanged();
          }
          return ret;
        };
      }
      if (name === "ignore_tags" && w.inputEl && !w.inputEl._wdtInputHooked) {
        w.inputEl._wdtInputHooked = true;
        w.inputEl.addEventListener("input", () => {
          if (!state.syncingWidgets) {
            onExternalParamChanged();
          }
        });
      }
    }
  }

  function serializeState() {
    return JSON.stringify({
      image: state.image,
      session_id: state.sessionId,
      image_hash: state.imageHash,
      unchecked_tags: Array.from(state.uncheckedTags),
      pinned_tags: state.pinnedTags,
      upstream_ignored_tags: Array.from(state.upstreamIgnoredTags),
      upstream_excluded_tags: Array.from(state.upstreamExcludedTags),
      upstream_params: state.upstreamParams,
    });
  }

  function notifyDirty() {
    node?.setDirtyCanvas?.(true, false);
    app?.graph?.setDirtyCanvas?.(true, false);
  }

  function getIgnoredTagKeys() {
    const merged = parseTagKeySet(getParam("ignore_tags", ""));
    for (const key of state.upstreamIgnoredTags) {
      merged.add(key);
    }
    return merged;
  }

  function isTagIgnored(tag, ignoredKeys = getIgnoredTagKeys()) {
    if (!tag || ignoredKeys.size === 0) {
      return false;
    }
    const rawKey = normalizeTagKey(tag.raw_name);
    if (rawKey && ignoredKeys.has(rawKey)) {
      return true;
    }
    const fmtKey = normalizeTagKey(formatTagName(tag.raw_name, true));
    return Boolean(fmtKey && ignoredKeys.has(fmtKey));
  }

  function isTagExcludedUpstream(tag) {
    if (!tag || state.upstreamExcludedTags.size === 0) {
      return false;
    }
    const rawKey = normalizeTagKey(tag.raw_name);
    if (rawKey && state.upstreamExcludedTags.has(rawKey)) {
      return true;
    }
    const fmtKey = normalizeTagKey(formatTagName(tag.raw_name, true));
    return Boolean(fmtKey && state.upstreamExcludedTags.has(fmtKey));
  }

  function isTagDisabled(tag) {
    if (!tag) {
      return false;
    }
    const rawKey = normalizeTagKey(tag.raw_name);
    return state.uncheckedTags.has(rawKey) || isTagExcludedUpstream(tag);
  }

  function matchesThresholds(t) {
    const genThresh = Number(getParam("general_threshold", 0.35));
    const charThresh = Number(getParam("character_threshold", 0.85));
    const includeChars = Boolean(getParam("include_characters", true));
    if (CHARACTER_CATEGORIES.has(t.category)) {
      return includeChars && t.score >= charThresh;
    }
    return t.score >= genThresh;
  }

  function getActivePredictions() {
    const res = state.result;
    if (!res || !Array.isArray(res.tags)) {
      return [];
    }
    const ignoredKeys = getIgnoredTagKeys();
    return res.tags.filter((t) => matchesThresholds(t) && !isTagIgnored(t, ignoredKeys));
  }

  function countIgnoredAboveThreshold() {
    const res = state.result;
    if (!res || !Array.isArray(res.tags)) {
      return 0;
    }
    const ignoredKeys = getIgnoredTagKeys();
    if (ignoredKeys.size === 0) {
      return 0;
    }
    let count = 0;
    for (const t of res.tags) {
      if (matchesThresholds(t) && isTagIgnored(t, ignoredKeys)) {
        count += 1;
      }
    }
    return count;
  }

  function getCamForTag(tag) {
    if (!tag || !state.result || state.camsU8.length === 0) {
      return null;
    }
    if (state.camCache.has(tag.index)) {
      return state.camCache.get(tag.index);
    }
    const tagPos = state.result.tags.indexOf(tag);
    if (tagPos < 0) {
      return null;
    }
    const [gridH, gridW] = state.result.cam_grid_size || [0, 0];
    if (gridH <= 0 || gridW <= 0) {
      return null;
    }
    const hm = unpadCamToImageAspect(
      state.camsU8,
      tagPos,
      gridH,
      gridW,
      state.result.pad_info,
      160,
    );
    state.camCache.set(tag.index, hm);
    return hm;
  }

  function findTagByNormKey(normKey) {
    const tags = state.result?.tags || [];
    return tags.find((t) => normalizeTagKey(t.raw_name) === normKey) || null;
  }

  function buildOverlaysList() {
    const res = state.result;
    if (!res || !Array.isArray(res.tags)) {
      return { overlays: [], cacheKey: "empty" };
    }
    const mode = String(getParam("overlay_mode", "both") || "both");
    const opacity = Number(getParam("overlay_opacity", 0.6));
    const replaceUs = Boolean(getParam("replace_underscores", true));

    if (mode === "none") {
      return { overlays: [], cacheKey: "none" };
    }

    if (mode === "all_boxes") {
      const ranked = [...getActivePredictions()]
        .sort(
          (a, b) =>
            b.localization_score - a.localization_score || b.score - a.score,
        )
        .slice(0, 10);
      const overlays = [];
      for (const pred of ranked) {
        const hm = getCamForTag(pred);
        if ((!pred.regions || pred.regions.length === 0) && !hm) {
          continue;
        }
        overlays.push({
          label: formatTagName(pred.raw_name, replaceUs),
          score: pred.score,
          color: strengthTierForScore(pred.score).accent,
          heatmap: hm,
          regions: pred.regions || [],
          active: pred.index === state.hoveredIndex,
        });
      }
      return {
        overlays,
        cacheKey: `all_boxes:${opacity.toFixed(2)}:${overlays.map((o) => o.label).join(",")}`,
      };
    }

    const ignoredKeys = getIgnoredTagKeys();
    const orderedIds = [];
    for (const normKey of state.pinnedTags) {
      const pred = findTagByNormKey(normKey);
      if (pred && !isTagIgnored(pred, ignoredKeys) && !orderedIds.includes(pred.index)) {
        orderedIds.push(pred.index);
      }
    }
    if (
      state.hoveredIndex !== null &&
      !orderedIds.includes(state.hoveredIndex)
    ) {
      const hoveredPred = res.tags.find((t) => t.index === state.hoveredIndex);
      if (hoveredPred && !isTagIgnored(hoveredPred, ignoredKeys)) {
        orderedIds.push(state.hoveredIndex);
      }
    }

    const overlays = [];
    for (const tagIdx of orderedIds) {
      const pred = res.tags.find((t) => t.index === tagIdx);
      if (!pred) {
        continue;
      }
      const hm = getCamForTag(pred);
      overlays.push({
        label: formatTagName(pred.raw_name, replaceUs),
        score: pred.score,
        color: strengthTierForScore(pred.score).accent,
        heatmap: hm,
        regions: pred.regions || [],
        active: tagIdx === state.hoveredIndex,
      });
    }
    return {
      overlays,
      cacheKey: `${mode}:${opacity.toFixed(2)}:${orderedIds.join(",")}`,
    };
  }

  function loadPreviewImage(url) {
    if (!url) {
      state.imgEl = null;
      renderCanvases();
      return;
    }
    const img = new Image();
    img.onload = () => {
      if (state.destroyed) {
        return;
      }
      state.imgEl = img;
      renderCanvases();
    };
    img.onerror = () => {
      if (state.destroyed) {
        return;
      }
      state.imgEl = null;
      renderCanvases();
    };
    img.src = url;
  }

  function applyPayload(payload, { preserveSelection = false } = {}) {
    if (!payload || !Array.isArray(payload.tags)) {
      return;
    }
    const prevHash = state.imageHash;
    state.result = payload;
    state.sessionId = payload.session_id || state.sessionId;
    if (payload.image_info && payload.image_info.filename) {
      state.image = payload.image_info;
    }
    if (payload.image_url) {
      state.imageUrl = payload.image_url;
      if (!state.imgEl || state.imgEl.getAttribute("data-url") !== payload.image_url) {
        const img = new Image();
        img.setAttribute("data-url", payload.image_url);
        img.onload = () => {
          if (!state.destroyed) {
            state.imgEl = img;
            renderCanvases();
          }
        };
        img.src = payload.image_url;
      }
    }
    const newHash = payload.image_hash || "";
    const sameImage = Boolean(preserveSelection || (prevHash && newHash && prevHash === newHash));
    state.imageHash = newHash || prevHash;

    const [gridH, gridW] = payload.cam_grid_size || [0, 0];
    state.camsU8 = decodeCams(payload.cams_b64 || "", payload.tags.length, gridH, gridW);
    state.camCache.clear();
    state.inlineOverlayCache = { key: "", canvases: [] };
    state.modalOverlayCache = { key: "", canvases: [] };

    if (!sameImage) {
      state.uncheckedTags.clear();
      state.pinnedTags = [];
      state.hoveredIndex = null;
      state.lockedPoint = null;
      state.pointFilterHits.clear();
      state.pointHits = [];
    }

    refreshAllUI();
    notifyDirty();
  }

  async function fetchSession(sessionId) {
    if (!sessionId) {
      return false;
    }
    try {
      const resp = await api.fetchApi(`/wd_tagger_cam/session/${encodeURIComponent(sessionId)}`);
      if (!resp.ok) {
        return false;
      }
      const payload = await resp.json();
      applyPayload(payload, { preserveSelection: true });
      return true;
    } catch {
      return false;
    }
  }

  async function refreshModels() {
    try {
      const resp = await api.fetchApi("/wd_tagger_cam/models");
      if (!resp.ok) {
        return;
      }
      const data = await resp.json();
      state.modelsInfo = Array.isArray(data.models) ? data.models : [];
      if (data.download) {
        state.downloadState = data.download;
      }
      updateModelStatusUI();
    } catch {
      // Ignore offline/init errors
    }
  }

  async function uploadImageFile(file, { autoAnalyze = false } = {}) {
    if (!file) {
      return;
    }
    const form = new FormData();
    form.append("image", file, file.name || "image.png");
    setInlineStatus("Uploading...");
    try {
      const resp = await api.fetchApi("/wd_tagger_cam/upload", {
        method: "POST",
        body: form,
      });
      const data = await resp.json();
      if (!resp.ok) {
        setInlineStatus(data.error || "Upload failed");
        return;
      }
      state.image = {
        filename: data.filename,
        subfolder: data.subfolder || "",
        type: data.type || "temp",
      };
      state.imageUrl = data.image_url || buildViewUrl(state.image);
      state.imageHash = data.image_hash || "";
      state.sessionId = "";
      state.result = null;
      state.camsU8 = new Uint8Array(0);
      state.camCache.clear();
      state.uncheckedTags.clear();
      state.pinnedTags = [];
      state.hoveredIndex = null;
      state.lockedPoint = null;
      state.pointFilterHits.clear();
      state.pointHits = [];

      loadPreviewImage(state.imageUrl);
      refreshAllUI();
      notifyDirty();
      setRegionInfo(`Loaded: ${data.filename} - click "Analyze Tags" to run WD Tagger v3.`);

      if (autoAnalyze) {
        await runAnalyze();
      }
    } catch (err) {
      setInlineStatus(`Upload error: ${err?.message || err}`);
    }
  }

  async function runAnalyze() {
    if (!state.image || !state.image.filename) {
      setInlineStatus("Load an image first");
      return;
    }
    if (state.analyzing) {
      return;
    }
    const modelKey = String(getParam("model", "wd-convnext-tagger-v3"));
    state.analyzing = true;
    setProgressUI(true, null, "Analyzing image & spatial CAMs...");
    updateModelStatusUI();

    try {
      const resp = await api.fetchApi("/wd_tagger_cam/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: state.image.filename,
          subfolder: state.image.subfolder || "",
          type: state.image.type || "temp",
          model_key: modelKey,
        }),
      });
      const data = await resp.json();
      if (resp.status === 409 && data.error === "model_not_downloaded") {
        state.analyzing = false;
        setProgressUI(false, 0, "");
        updateModelStatusUI();
        const shouldDl = window.confirm(
          `Model "${data.label || modelKey}" (~${data.approx_size_mb || 395} MB) is not downloaded yet.\n\nDownload it now into ComfyUI/models/taggers/ and analyze automatically?`,
        );
        if (shouldDl) {
          await startDownload(modelKey, { analyzeAfter: true });
        }
        return;
      }
      if (!resp.ok) {
        setInlineStatus(data.error || "Analysis failed");
        setRegionInfo(`Analysis failed: ${data.error || resp.statusText}`);
        return;
      }
      applyPayload(data, { preserveSelection: false });
      const activeCount = getActivePredictions().length;
      setRegionInfo(
        `Ready (${data.elapsed_ms} ms) · ${activeCount} active tags. Hover or click a tag to highlight its region.`,
      );
    } catch (err) {
      setInlineStatus(`Error: ${err?.message || err}`);
      setRegionInfo(`Analysis error: ${err?.message || err}`);
    } finally {
      state.analyzing = false;
      if (!state.downloadState.running) {
        setProgressUI(false, 0, "");
      }
      updateModelStatusUI();
    }
  }

  let pendingAnalyzeAfterDownload = false;

  async function startDownload(modelKey, { analyzeAfter = false } = {}) {
    pendingAnalyzeAfterDownload = Boolean(analyzeAfter);
    setProgressUI(true, 0, "Starting model download...");
    try {
      const resp = await api.fetchApi("/wd_tagger_cam/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_key: modelKey }),
      });
      const data = await resp.json();
      if (data.already_ready) {
        pendingAnalyzeAfterDownload = false;
        setProgressUI(false, 100, "");
        await refreshModels();
        if (analyzeAfter) {
          await runAnalyze();
        }
      } else if (data.status) {
        handleDownloadProgress(data.status);
      }
    } catch (err) {
      pendingAnalyzeAfterDownload = false;
      setProgressUI(false, 0, `Download error: ${err?.message || err}`);
    }
  }

  async function cancelDownload() {
    pendingAnalyzeAfterDownload = false;
    try {
      await api.fetchApi("/wd_tagger_cam/download/cancel", { method: "POST" });
    } catch {
      // Ignore
    }
  }

  function handleDownloadProgress(snap) {
    if (!snap) {
      return;
    }
    state.downloadState = snap;
    if (snap.running) {
      setProgressUI(true, snap.total > 0 ? snap.percent : null, snap.message || "Downloading...");
      updateModelStatusUI();
    } else {
      if (!state.analyzing) {
        setProgressUI(false, snap.percent || 0, snap.message || "");
      }
      refreshModels().then(() => {
        if (snap.ok && pendingAnalyzeAfterDownload) {
          pendingAnalyzeAfterDownload = false;
          runAnalyze();
        } else {
          pendingAnalyzeAfterDownload = false;
        }
      });
    }
  }

  // --- Inline DOM Widget ---
  const root = document.createElement("div");
  root.className = "wdt-root";
  stopCanvasPropagation(root);

  const fileInput = document.createElement("input");
  fileInput.type = "file";
  fileInput.accept = "image/png,image/jpeg,image/webp,image/bmp";
  fileInput.hidden = true;
  root.appendChild(fileInput);

  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    fileInput.value = "";
    if (file) {
      uploadImageFile(file);
    }
  });

  const inlineBar = document.createElement("div");
  inlineBar.className = "wdt-inline-bar";

  const btnInlineUpload = document.createElement("button");
  btnInlineUpload.type = "button";
  btnInlineUpload.className = "wdt-btn";
  btnInlineUpload.textContent = "Upload";
  btnInlineUpload.title = "Select an image file from disk";
  btnInlineUpload.addEventListener("click", () => fileInput.click());

  const btnInlinePaste = document.createElement("button");
  btnInlinePaste.type = "button";
  btnInlinePaste.className = "wdt-btn";
  btnInlinePaste.textContent = "Paste";
  btnInlinePaste.title = "Paste image from clipboard";
  btnInlinePaste.addEventListener("click", () => handleClipboardPaste());

  const btnInlineAnalyze = document.createElement("button");
  btnInlineAnalyze.type = "button";
  btnInlineAnalyze.className = "wdt-btn wdt-btn-primary";
  btnInlineAnalyze.textContent = "Analyze";
  btnInlineAnalyze.title = "Run WD Tagger v3 & extract spatial CAM maps";
  btnInlineAnalyze.addEventListener("click", () => runAnalyze());

  const inlineStatusEl = document.createElement("span");
  inlineStatusEl.className = "wdt-inline-status";
  inlineStatusEl.textContent = "No image";

  inlineBar.append(
    btnInlineUpload,
    btnInlinePaste,
    btnInlineAnalyze,
    inlineStatusEl,
  );
  root.appendChild(inlineBar);

  const inlineProgressWrap = document.createElement("div");
  inlineProgressWrap.className = "wdt-progress-wrap";
  const inlineProgressTrack = document.createElement("div");
  inlineProgressTrack.className = "wdt-progress-track";
  const inlineProgressFill = document.createElement("div");
  inlineProgressFill.className = "wdt-progress-fill";
  inlineProgressTrack.appendChild(inlineProgressFill);
  inlineProgressWrap.appendChild(inlineProgressTrack);
  root.appendChild(inlineProgressWrap);

  const inlineCanvasWrap = document.createElement("button");
  inlineCanvasWrap.type = "button";
  inlineCanvasWrap.className = "wdt-inline-canvas-wrap";
  inlineCanvasWrap.setAttribute("aria-label", "Open CAM Inspector");
  inlineCanvasWrap.title = "Click to open CAM Inspector, or drag & drop an image";
  const inlineCanvas = document.createElement("canvas");
  inlineCanvas.className = "wdt-canvas";
  inlineCanvasWrap.appendChild(inlineCanvas);
  root.appendChild(inlineCanvasWrap);

  wireDropTarget(inlineCanvasWrap, uploadImageFile);
  inlineCanvasWrap.addEventListener("click", () => openModal());

  const inlineMeta = document.createElement("div");
  inlineMeta.className = "wdt-inline-meta";
  const inlineRatings = document.createElement("div");
  inlineRatings.className = "wdt-ratings-row";
  const inlineCountEl = document.createElement("span");
  inlineCountEl.className = "wdt-count-label";
  inlineCountEl.textContent = "0 tags";
  inlineMeta.append(inlineRatings, inlineCountEl);
  root.appendChild(inlineMeta);

  const inlinePillsEl = document.createElement("div");
  inlinePillsEl.className = "wdt-inline-pills";
  root.appendChild(inlinePillsEl);

  function setInlineStatus(msg) {
    inlineStatusEl.textContent = msg;
    if (state.modalEls) {
      state.modalEls.lblStatus.textContent = msg;
    }
  }

  function setRegionInfo(msg) {
    if (state.modalEls) {
      state.modalEls.lblRegionInfo.textContent = msg;
    }
  }

  function setProgressUI(visible, percent, msg) {
    const applyBar = (wrap, fill) => {
      wrap.classList.toggle("is-visible", Boolean(visible));
      if (percent === null || percent === undefined) {
        fill.classList.add("is-indeterminate");
        fill.style.width = "45%";
      } else {
        fill.classList.remove("is-indeterminate");
        fill.style.width = `${Math.max(0, Math.min(100, percent))}%`;
      }
    };
    applyBar(inlineProgressWrap, inlineProgressFill);
    if (state.modalEls) {
      applyBar(state.modalEls.progressWrap, state.modalEls.progressFill);
      state.modalEls.btnCancelDl.hidden = !state.downloadState.running;
    }
    if (msg) {
      setInlineStatus(msg);
    }
  }

  function updateModelStatusUI() {
    const modelKey = String(getParam("model", "wd-convnext-tagger-v3"));
    const info = state.modelsInfo.find((m) => m.key === modelKey);
    const ready = info ? Boolean(info.downloaded) : false;
    const dlRunning = Boolean(state.downloadState.running);
    const hasImg = Boolean(state.image && state.image.filename);

    btnInlineAnalyze.disabled = !hasImg || dlRunning || state.analyzing;

    if (!dlRunning && !state.analyzing) {
      if (state.result && state.result.model_key === modelKey) {
        inlineStatusEl.textContent = `${state.result.elapsed_ms} ms · ${state.result.tags.length} CAMs`;
      } else if (info && !ready) {
        inlineStatusEl.textContent = "Model not downloaded";
      } else if (hasImg) {
        inlineStatusEl.textContent = ready ? "Ready to analyze" : "Image loaded";
      } else {
        inlineStatusEl.textContent = "No image";
      }
    }

    if (state.modalEls) {
      const m = state.modalEls;
      m.comboModel.value = modelKey;
      m.comboModel.disabled = dlRunning || state.analyzing;
      m.btnAnalyze.disabled = !hasImg || dlRunning || state.analyzing;
      m.btnDownload.disabled = ready || dlRunning || state.analyzing;
      m.btnCancelDl.hidden = !dlRunning;
      if (ready) {
        m.btnDownload.textContent = "Model Ready";
        if (!dlRunning && !state.analyzing) {
          if (state.result && state.result.model_key === modelKey) {
            m.lblStatus.textContent = `Analyzed in ${state.result.elapsed_ms} ms (${state.result.tags.length} CAM maps)`;
          } else {
            m.lblStatus.textContent = "Model ready (models/taggers)";
          }
        }
      } else {
        const sizeMb = info?.approx_size_mb || 395;
        m.btnDownload.textContent = `Download (~${sizeMb} MB)`;
        if (!dlRunning && !state.analyzing) {
          m.lblStatus.textContent = "Model not downloaded yet";
        }
      }
    }
  }

  function renderRatingsInto(container) {
    container.innerHTML = "";
    const ratings = state.result?.ratings || [];
    const byName = new Map(ratings.map((r) => [r.raw_name, r.score]));
    const topName = ratings.length > 0 ? ratings[0].raw_name : "";
    const defs = [
      ["general", "Gen", "General"],
      ["sensitive", "Sens", "Sensitive"],
      ["questionable", "Quest", "Questionable"],
      ["explicit", "Expl", "Explicit"],
    ];
    for (const [key, shortLabel, fullLabel] of defs) {
      const badge = document.createElement("span");
      badge.className = "wdt-rating-badge";
      if (byName.has(key)) {
        const pct = Math.round(byName.get(key) * 100);
        badge.textContent = `${shortLabel}: ${pct}%`;
        badge.title = `${fullLabel}: ${pct}%`;
        badge.classList.add(key === topName ? "is-top" : "is-present");
      } else {
        badge.textContent = `${shortLabel}: —`;
        badge.title = fullLabel;
      }
      container.appendChild(badge);
    }
  }

  function toggleTagChecked(pred) {
    if (isTagExcludedUpstream(pred)) {
      setRegionInfo(
        `"${formatTagName(pred.raw_name, true)}" is excluded by an upstream Filter/Category Split node.`,
      );
      return;
    }
    const key = normalizeTagKey(pred.raw_name);
    if (state.uncheckedTags.has(key)) {
      state.uncheckedTags.delete(key);
    } else {
      state.uncheckedTags.add(key);
    }
    refreshAllUI();
    notifyDirty();
  }

  function applyGroupEnabledSet(enabledSet, statusLabel) {
    const active = getActivePredictions();
    for (const pred of active) {
      if (isTagExcludedUpstream(pred)) {
        continue;
      }
      const key = normalizeTagKey(pred.raw_name);
      const grp = getSemanticGroupInfo(pred).key;
      if (enabledSet.has(grp)) {
        state.uncheckedTags.delete(key);
      } else {
        state.uncheckedTags.add(key);
      }
    }
    refreshAllUI();
    notifyDirty();
    if (statusLabel) {
      setRegionInfo(statusLabel);
    }
  }

  function setGroupEnabled(groupKey, enabled) {
    const active = getActivePredictions();
    for (const pred of active) {
      if (isTagExcludedUpstream(pred)) {
        continue;
      }
      if (getSemanticGroupInfo(pred).key !== groupKey) {
        continue;
      }
      const key = normalizeTagKey(pred.raw_name);
      if (enabled) {
        state.uncheckedTags.delete(key);
      } else {
        state.uncheckedTags.add(key);
      }
    }
    refreshAllUI();
    notifyDirty();
    const info = SEMANTIC_GROUP_MAP.get(groupKey);
    const label = info ? info.label : groupKey;
    setRegionInfo(`${enabled ? "Enabled" : "Disabled"} all ${label} tags.`);
  }

  function pinGroupTags(groupKey) {
    const active = getActivePredictions();
    let added = 0;
    for (const pred of active) {
      if (getSemanticGroupInfo(pred).key !== groupKey) {
        continue;
      }
      const key = normalizeTagKey(pred.raw_name);
      if (!state.pinnedTags.includes(key)) {
        state.pinnedTags.push(key);
        added += 1;
      }
    }
    refreshAllUI();
    notifyDirty();
    const info = SEMANTIC_GROUP_MAP.get(groupKey);
    const label = info ? info.label : groupKey;
    setRegionInfo(
      added > 0
        ? `Pinned ${added} ${label} tag(s) for CAM overlay/mask.`
        : `All active ${label} tags are already pinned.`,
    );
  }

  function toggleTagPinned(pred) {
    const key = normalizeTagKey(pred.raw_name);
    const idx = state.pinnedTags.indexOf(key);
    if (idx >= 0) {
      state.pinnedTags.splice(idx, 1);
    } else {
      state.pinnedTags.push(key);
    }
    refreshTagListOnly();
    renderCanvases();
    renderInlinePills();
    notifyDirty();
  }

  function renderPillsInto(container, { maxCount = 0 } = {}) {
    container.innerHTML = "";
    const activePreds = getActivePredictions();
    if (activePreds.length === 0) {
      const empty = document.createElement("span");
      empty.className = "wdt-pill-empty";
      empty.textContent = state.result
        ? "No tags above active thresholds."
        : "Analyze an image to preview & toggle tags.";
      container.appendChild(empty);
      return;
    }

    const replaceUs = Boolean(getParam("replace_underscores", true));
    const list = maxCount > 0 ? activePreds.slice(0, maxCount) : activePreds;
    for (const pred of list) {
      const tier = strengthTierForScore(pred.score);
      const grpInfo = getSemanticGroupInfo(pred);
      const normKey = normalizeTagKey(pred.raw_name);
      const excludedUpstream = isTagExcludedUpstream(pred);
      const isChecked = !isTagDisabled(pred);
      const isPinned = state.pinnedTags.includes(normKey);

      const pill = document.createElement("button");
      pill.type = "button";
      pill.className = `wdt-pill${isChecked ? "" : " is-inactive"}`;
      pill.style.setProperty("--pill-accent", tier.accent);
      pill.style.setProperty("--pill-bg", tier.bg);
      pill.style.setProperty("--pill-bg-hover", tier.bgHover);
      pill.style.setProperty("--pill-border", tier.border);
      const disp = formatTagName(pred.raw_name, replaceUs);
      pill.textContent = isPinned ? `● ${disp}` : disp;
      pill.title = excludedUpstream
        ? `${disp} [${grpInfo.label}] (${Math.round(pred.score * 100)}%) - Excluded upstream`
        : `${disp} [${grpInfo.label}] (${Math.round(pred.score * 100)}%) - click to ${isChecked ? "disable" : "enable"}`;
      pill.addEventListener("click", () => toggleTagChecked(pred));
      pill.addEventListener("pointerenter", () => {
        state.hoveredIndex = pred.index;
        renderCanvases();
      });
      pill.addEventListener("pointerleave", () => {
        if (state.hoveredIndex === pred.index) {
          state.hoveredIndex = null;
          renderCanvases();
        }
      });
      container.appendChild(pill);
    }
  }

  function renderInlinePills() {
    renderRatingsInto(inlineRatings);
    const active = getActivePredictions();
    const enabledCount = active.filter((p) => !isTagDisabled(p)).length;
    const pinCount = state.pinnedTags.filter((key) => {
      const pred = findTagByNormKey(key);
      return !pred || !isTagIgnored(pred);
    }).length;
    const ignoredCount = countIgnoredAboveThreshold();
    const parts = [`${enabledCount}/${active.length} tags`];
    if (pinCount > 0) {
      parts.push(`${pinCount} pinned`);
    }
    if (ignoredCount > 0) {
      parts.push(`${ignoredCount} ignored`);
    }
    inlineCountEl.textContent = parts.join(" · ");
    renderPillsInto(inlinePillsEl);
  }

  function renderCanvasElement(canvas, wrap, { compact, cacheObj }) {
    if (!canvas || !wrap) {
      return { x: 0, y: 0, w: 0, h: 0 };
    }
    const rect = wrap.getBoundingClientRect();
    const cssW = Math.max(1, Math.floor(rect.width || wrap.clientWidth || 260));
    const cssH = Math.max(1, Math.floor(rect.height || wrap.clientHeight || 150));
    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.max(1, Math.round(cssW * dpr));
    const targetH = Math.max(1, Math.round(cssH * dpr));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return { x: 0, y: 0, w: 0, h: 0 };
    }
    const { overlays, cacheKey } = buildOverlaysList();
    return paintTaggerCanvas(ctx, cssW, cssH, dpr, state.imgEl, {
      compact,
      overlayMode: String(getParam("overlay_mode", "both") || "both"),
      overlayOpacity: Number(getParam("overlay_opacity", 0.6)),
      overlays,
      cacheKey,
      overlayCache: cacheObj,
      inspectMode: !compact && state.inspectMode,
      cursorNorm: state.cursorNorm,
      lockedPoint: state.lockedPoint,
      pointHits: state.pointHits,
      emptyText: compact
        ? "Drop an image here\nor click to open Inspector"
        : "Drop an image here\nor click Open Image… / Paste (Ctrl+V)",
    });
  }

  function renderCanvases() {
    state.inlineRect = renderCanvasElement(inlineCanvas, inlineCanvasWrap, {
      compact: true,
      cacheObj: state.inlineOverlayCache,
    });
    if (state.modalEls && state.modalEls.dialog.open) {
      state.modalRect = renderCanvasElement(
        state.modalEls.canvas,
        state.modalEls.canvasWrap,
        {
          compact: false,
          cacheObj: state.modalOverlayCache,
        },
      );
    }
  }

  function renderGroupControls() {
    if (!state.modalEls) {
      return;
    }
    const m = state.modalEls;
    const active = getActivePredictions();
    const counts = new Map();
    for (const pred of active) {
      const grpKey = getSemanticGroupInfo(pred).key;
      counts.set(grpKey, (counts.get(grpKey) || 0) + 1);
    }

    if (
      state.activeGroupFilter !== "all" &&
      !SEMANTIC_GROUP_MAP.has(state.activeGroupFilter)
    ) {
      state.activeGroupFilter = "all";
    }

    m.groupBar.innerHTML = "";
    const allChip = document.createElement("button");
    allChip.type = "button";
    const isAll = state.activeGroupFilter === "all";
    allChip.className = `wdt-group-chip${isAll ? " is-active" : ""}`;
    allChip.setAttribute("aria-pressed", String(isAll));
    allChip.textContent = `All (${active.length})`;
    allChip.addEventListener("click", () => {
      state.activeGroupFilter = "all";
      renderGroupControls();
      refreshTagListOnly();
    });
    m.groupBar.appendChild(allChip);

    for (const grp of SEMANTIC_GROUPS) {
      const count = counts.get(grp.key) || 0;
      if (count === 0 && state.activeGroupFilter !== grp.key) {
        continue;
      }
      const isSelected = state.activeGroupFilter === grp.key;
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = `wdt-group-chip${isSelected ? " is-active" : ""}`;
      chip.setAttribute("aria-pressed", String(isSelected));
      chip.style.setProperty("--grp-accent", grp.color);
      chip.style.setProperty("--grp-bg", grp.bg);
      chip.title = `Filter ${grp.label} tags (${count})`;

      const dot = document.createElement("span");
      dot.className = "wdt-group-dot";
      dot.setAttribute("aria-hidden", "true");
      chip.append(dot, document.createTextNode(`${grp.label} (${count})`));
      chip.addEventListener("click", () => {
        state.activeGroupFilter = isSelected ? "all" : grp.key;
        renderGroupControls();
        refreshTagListOnly();
      });
      m.groupBar.appendChild(chip);
    }

    m.groupActions.innerHTML = "";
    const disabledAll = active.length === 0;
    if (state.activeGroupFilter === "all") {
      for (const preset of QUICK_GROUP_PRESETS) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "wdt-action-btn";
        btn.textContent = preset.label;
        btn.title = preset.title;
        btn.disabled = disabledAll;
        btn.addEventListener("click", () => {
          applyGroupEnabledSet(
            preset.enabledGroups,
            `Applied preset "${preset.label}" to active tags.`,
          );
        });
        m.groupActions.appendChild(btn);
      }
      const btnReset = document.createElement("button");
      btnReset.type = "button";
      btnReset.className = "wdt-action-btn";
      btnReset.textContent = "Reset All";
      btnReset.title = "Re-enable all unchecked tags";
      btnReset.disabled = disabledAll || state.uncheckedTags.size === 0;
      btnReset.addEventListener("click", () => {
        state.uncheckedTags.clear();
        refreshAllUI();
        notifyDirty();
        setRegionInfo("Re-enabled all unchecked tags.");
      });
      m.groupActions.appendChild(btnReset);
    } else {
      const grpInfo = SEMANTIC_GROUP_MAP.get(state.activeGroupFilter);
      const label = grpInfo ? grpInfo.label : state.activeGroupFilter;

      const btnDisable = document.createElement("button");
      btnDisable.type = "button";
      btnDisable.className = "wdt-action-btn";
      btnDisable.textContent = `Disable ${label}`;
      btnDisable.disabled = disabledAll;
      btnDisable.addEventListener("click", () => setGroupEnabled(state.activeGroupFilter, false));

      const btnEnable = document.createElement("button");
      btnEnable.type = "button";
      btnEnable.className = "wdt-action-btn";
      btnEnable.textContent = `Enable ${label}`;
      btnEnable.disabled = disabledAll;
      btnEnable.addEventListener("click", () => setGroupEnabled(state.activeGroupFilter, true));

      const btnKeepOnly = document.createElement("button");
      btnKeepOnly.type = "button";
      btnKeepOnly.className = "wdt-action-btn";
      btnKeepOnly.textContent = `Keep Only ${label}`;
      btnKeepOnly.disabled = disabledAll;
      btnKeepOnly.addEventListener("click", () => {
        applyGroupEnabledSet(
          new Set([state.activeGroupFilter]),
          `Kept only ${label} tags active.`,
        );
      });

      const btnPinGroup = document.createElement("button");
      btnPinGroup.type = "button";
      btnPinGroup.className = "wdt-action-btn";
      btnPinGroup.textContent = `Pin ${label}`;
      btnPinGroup.disabled = disabledAll;
      btnPinGroup.addEventListener("click", () => pinGroupTags(state.activeGroupFilter));

      m.groupActions.append(btnDisable, btnEnable, btnKeepOnly, btnPinGroup);
    }
  }

  function refreshTagListOnly() {
    if (!state.modalEls) {
      return;
    }
    const m = state.modalEls;
    const listEl = m.tagList;
    listEl.innerHTML = "";
    if (!state.result) {
      m.lblTagCount.textContent = "0 tags";
      return;
    }

    const replaceUs = Boolean(getParam("replace_underscores", true));
    const query = m.searchInput.value.trim().toLowerCase();
    const catFilter = m.comboCategory.value || "all";

    let preds = [...getActivePredictions()];
    if (catFilter === "general") {
      preds = preds.filter((p) => GENERAL_CATEGORIES.has(p.category));
    } else if (catFilter === "character") {
      preds = preds.filter((p) => CHARACTER_CATEGORIES.has(p.category));
    } else if (catFilter === "localized") {
      preds.sort(
        (a, b) => b.localization_score - a.localization_score || b.score - a.score,
      );
    }

    if (state.activeGroupFilter && state.activeGroupFilter !== "all") {
      preds = preds.filter(
        (p) => getSemanticGroupInfo(p).key === state.activeGroupFilter,
      );
    }

    if (state.pointFilterHits.size > 0) {
      preds.sort((a, b) => {
        const ha = state.pointFilterHits.has(a.index) ? 1 : 0;
        const hb = state.pointFilterHits.has(b.index) ? 1 : 0;
        if (hb !== ha) {
          return hb - ha;
        }
        const va = state.pointFilterHits.get(a.index) || 0;
        const vb = state.pointFilterHits.get(b.index) || 0;
        if (vb !== va) {
          return vb - va;
        }
        return b.score - a.score;
      });
    }

    let shown = 0;
    const frag = document.createDocumentFragment();
    for (const pred of preds) {
      const disp = formatTagName(pred.raw_name, replaceUs);
      if (
        query &&
        !disp.toLowerCase().includes(query) &&
        !pred.raw_name.toLowerCase().includes(query)
      ) {
        continue;
      }
      shown += 1;
      const tier = strengthTierForScore(pred.score);
      const grpInfo = getSemanticGroupInfo(pred);
      const normKey = normalizeTagKey(pred.raw_name);
      const excludedUpstream = isTagExcludedUpstream(pred);
      const checked = !isTagDisabled(pred);
      const pinned = state.pinnedTags.includes(normKey);
      const pointAct = state.pointFilterHits.get(pred.index);

      const row = document.createElement("div");
      row.className = `wdt-tag-row${pinned ? " is-pinned" : ""}${checked ? "" : " is-unchecked"}`;
      row.style.setProperty("--tier-accent", tier.accent);
      row.style.setProperty("--tier-bg", tier.bg);
      row.title = `${disp} (${pred.raw_name}) · Group: ${grpInfo.label}\nStrength: ${tier.label} - ${(pred.score * 100).toFixed(1)}%\nSpatial focus: ${Math.round(pred.localization_score * 100)}%${excludedUpstream ? "\nExcluded upstream" : ""}`;

      const cbBtn = document.createElement("button");
      cbBtn.type = "button";
      cbBtn.className = `wdt-row-check${checked ? " is-checked" : ""}`;
      cbBtn.textContent = checked ? "✓" : "";
      cbBtn.setAttribute(
        "aria-label",
        excludedUpstream ? `${disp} (excluded upstream)` : `Toggle ${disp}`,
      );
      cbBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        toggleTagChecked(pred);
      });

      const pinBtn = document.createElement("button");
      pinBtn.type = "button";
      pinBtn.className = `wdt-row-pin${pinned ? " is-pinned" : ""}`;
      pinBtn.textContent = pinned ? "●" : "○";
      pinBtn.setAttribute("aria-label", `Pin ${disp} region`);
      pinBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        toggleTagPinned(pred);
      });

      const catBadge = document.createElement("span");
      catBadge.className = "wdt-cat-badge is-group";
      catBadge.style.setProperty("--grp-bg", grpInfo.bg);
      catBadge.style.setProperty("--grp-color", grpInfo.color);
      catBadge.textContent = grpInfo.shortLabel;
      catBadge.title = `Group: ${grpInfo.label}`;

      const nameEl = document.createElement("span");
      nameEl.className = "wdt-row-name";
      nameEl.textContent = disp;

      const barWrap = document.createElement("div");
      barWrap.className = "wdt-row-bar";
      const barFill = document.createElement("div");
      barFill.className = "wdt-row-bar-fill";
      barFill.style.width = `${Math.max(3, Math.round(pred.score * 100))}%`;
      barWrap.appendChild(barFill);

      const pctEl = document.createElement("span");
      pctEl.className = `wdt-row-pct${pointAct !== undefined ? " is-point" : ""}`;
      pctEl.textContent =
        pointAct !== undefined
          ? `${Math.round(pointAct * 100)}%`
          : `${Math.round(pred.score * 100)}%`;

      row.append(cbBtn, pinBtn, catBadge, nameEl, barWrap, pctEl);

      row.addEventListener("pointerenter", () => {
        state.hoveredIndex = pred.index;
        renderCanvases();
        if (!state.inspectMode) {
          const regs = pred.regions || [];
          const locPct = Math.round(pred.localization_score * 100);
          setRegionInfo(
            `Highlighted tag: ${disp} (${(pred.score * 100).toFixed(1)}% · ${regs.length} region(s) · focus ${locPct}%)`,
          );
        }
      });
      row.addEventListener("click", () => toggleTagPinned(pred));

      frag.appendChild(row);
    }

    listEl.appendChild(frag);
    const ignoredCount = countIgnoredAboveThreshold();
    m.lblTagCount.textContent =
      ignoredCount > 0 ? `${shown} tags · ${ignoredCount} ignored` : `${shown} tags`;
  }

  function refreshModalUI() {
    if (!state.modalEls) {
      return;
    }
    const m = state.modalEls;
    const genThresh = Number(getParam("general_threshold", 0.35));
    const charThresh = Number(getParam("character_threshold", 0.85));
    const opacity = Number(getParam("overlay_opacity", 0.6));

    m.sliderGeneral.value = String(Math.round(genThresh * 100));
    m.lblGeneralVal.textContent = genThresh.toFixed(2);
    m.sliderChar.value = String(Math.round(charThresh * 100));
    m.lblCharVal.textContent = charThresh.toFixed(2);
    m.chkReplaceUs.checked = Boolean(getParam("replace_underscores", true));
    m.chkIncludeChars.checked = Boolean(getParam("include_characters", true));
    m.comboOverlayMode.value = String(getParam("overlay_mode", "both") || "both");
    m.sliderOpacity.value = String(Math.round(opacity * 100));
    m.chkInspectPoint.checked = state.inspectMode;

    renderRatingsInto(m.ratingsRow);
    renderGroupControls();
    refreshTagListOnly();
    renderPillsInto(m.outputPills);
    updateModelStatusUI();
  }

  function refreshAllUI() {
    renderInlinePills();
    updateModelStatusUI();
    refreshModalUI();
    renderCanvases();
  }

  function onExternalParamChanged() {
    state.inlineOverlayCache = { key: "", canvases: [] };
    state.modalOverlayCache = { key: "", canvases: [] };
    refreshAllUI();
  }

  function collectActiveTagsCsv() {
    const replaceUs = Boolean(getParam("replace_underscores", true));
    const active = getActivePredictions();
    const out = [];
    for (const pred of active) {
      if (isTagDisabled(pred)) {
        continue;
      }
      out.push(formatTagName(pred.raw_name, replaceUs));
    }
    return out.join(", ");
  }

  async function handleClipboardPaste() {
    if (!navigator.clipboard || typeof navigator.clipboard.read !== "function") {
      setInlineStatus("Use Ctrl+V to paste an image");
      return;
    }
    try {
      const items = await navigator.clipboard.read();
      for (const item of items) {
        const imgType = item.types.find((t) => t.startsWith("image/"));
        if (imgType) {
          const blob = await item.getType(imgType);
          const ext = imgType.split("/")[1] || "png";
          const file = new File([blob], `pasted.${ext}`, { type: imgType });
          await uploadImageFile(file);
          return;
        }
      }
      setInlineStatus("No image in clipboard");
    } catch {
      setInlineStatus("Press Ctrl+V to paste image");
    }
  }

  function wireDropTarget(el, onFile) {
    el.addEventListener("dragover", (e) => {
      e.preventDefault();
      e.stopPropagation();
      el.classList.add("is-dragover");
    });
    el.addEventListener("dragleave", (e) => {
      e.stopPropagation();
      el.classList.remove("is-dragover");
    });
    el.addEventListener("drop", (e) => {
      e.preventDefault();
      e.stopPropagation();
      el.classList.remove("is-dragover");
      const file = e.dataTransfer?.files?.[0];
      if (file && file.type.startsWith("image/")) {
        onFile(file);
      }
    });
  }

  function pointNormFromEvent(canvas, rect, e) {
    if (!rect || rect.w <= 0 || rect.h <= 0) {
      return null;
    }
    const br = canvas.getBoundingClientRect();
    const x = e.clientX - br.left;
    const y = e.clientY - br.top;
    if (x < rect.x || x > rect.x + rect.w || y < rect.y || y > rect.y + rect.h) {
      return null;
    }
    return [
      Math.max(0, Math.min(1, (x - rect.x) / rect.w)),
      Math.max(0, Math.min(1, (y - rect.y) / rect.h)),
    ];
  }

  function queryPoint(nx, ny) {
    const active = getActivePredictions();
    const replaceUs = Boolean(getParam("replace_underscores", true));
    const hits = queryTagsAtPoint(nx, ny, active, getCamForTag, 0.3, 10);
    return hits.map(({ tag, localVal }) => ({
      tag,
      index: tag.index,
      label: formatTagName(tag.raw_name, replaceUs),
      localVal,
    }));
  }

  function ensureModalBuilt() {
    if (state.modalEls) {
      return state.modalEls;
    }
    const titleId = `wdt-modal-title-${uid}`;
    const dialog = document.createElement("dialog");
    dialog.className = "wdt-modal";
    dialog.setAttribute("closedby", "any");
    dialog.setAttribute("aria-labelledby", titleId);
    installLightDismissFallback(dialog);
    stopCanvasPropagation(dialog);

    dialog.addEventListener("close", () => {
      dialog.returnValue = "";
    });

    dialog.addEventListener("paste", (e) => {
      const items = e.clipboardData?.items;
      if (!items) {
        return;
      }
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) {
            e.preventDefault();
            uploadImageFile(file);
            return;
          }
        }
      }
    });

    // Header
    const header = document.createElement("div");
    header.className = "wdt-modal-header";
    const h1 = document.createElement("h1");
    h1.id = titleId;
    h1.className = "wdt-modal-title";
    h1.textContent = "WD Tagger CAM Inspector";
    const btnCloseTop = document.createElement("button");
    btnCloseTop.type = "button";
    btnCloseTop.className = "wdt-btn";
    btnCloseTop.textContent = "✕";
    btnCloseTop.setAttribute("aria-label", "Close inspector");
    btnCloseTop.addEventListener("click", () => dialog.close());
    header.append(h1, btnCloseTop);

    // Toolbar
    const toolbar = document.createElement("div");
    toolbar.className = "wdt-modal-toolbar";
    const toolbarRow = document.createElement("div");
    toolbarRow.className = "wdt-toolbar-row";

    const btnOpen = document.createElement("button");
    btnOpen.type = "button";
    btnOpen.className = "wdt-btn";
    btnOpen.textContent = "Open Image…";
    btnOpen.addEventListener("click", () => fileInput.click());

    const btnPaste = document.createElement("button");
    btnPaste.type = "button";
    btnPaste.className = "wdt-btn";
    btnPaste.textContent = "Paste (Ctrl+V)";
    btnPaste.addEventListener("click", () => handleClipboardPaste());

    const btnAnalyze = document.createElement("button");
    btnAnalyze.type = "button";
    btnAnalyze.className = "wdt-btn wdt-btn-primary";
    btnAnalyze.textContent = "Analyze Tags";
    btnAnalyze.addEventListener("click", () => runAnalyze());

    const lblModel = document.createElement("span");
    lblModel.className = "wdt-label";
    lblModel.textContent = "Model:";

    const comboModel = document.createElement("select");
    comboModel.className = "wdt-select";
    comboModel.setAttribute("aria-label", "WD Tagger model");
    const modelDefs =
      state.modelsInfo.length > 0
        ? state.modelsInfo
        : [
            { key: "wd-convnext-tagger-v3", label: "WD ConvNeXt v3 (Best localization)" },
            { key: "wd-vit-tagger-v3", label: "WD ViT v3 (28x28 grid)" },
          ];
    for (const m of modelDefs) {
      const opt = document.createElement("option");
      opt.value = m.key;
      opt.textContent = m.label;
      comboModel.appendChild(opt);
    }
    comboModel.addEventListener("change", () => {
      setParam("model", comboModel.value);
      updateModelStatusUI();
    });

    const btnDownload = document.createElement("button");
    btnDownload.type = "button";
    btnDownload.className = "wdt-btn";
    btnDownload.textContent = "Download (~395 MB)";
    btnDownload.addEventListener("click", () => startDownload(comboModel.value));

    const btnCancelDl = document.createElement("button");
    btnCancelDl.type = "button";
    btnCancelDl.className = "wdt-btn";
    btnCancelDl.textContent = "Cancel";
    btnCancelDl.hidden = true;
    btnCancelDl.addEventListener("click", () => cancelDownload());

    const lblStatus = document.createElement("span");
    lblStatus.className = "wdt-modal-status";
    lblStatus.textContent = "";

    toolbarRow.append(
      btnOpen,
      btnPaste,
      btnAnalyze,
      lblModel,
      comboModel,
      btnDownload,
      btnCancelDl,
      lblStatus,
    );

    const progressWrap = document.createElement("div");
    progressWrap.className = "wdt-progress-wrap";
    const progressTrack = document.createElement("div");
    progressTrack.className = "wdt-progress-track";
    const progressFill = document.createElement("div");
    progressFill.className = "wdt-progress-fill";
    progressTrack.appendChild(progressFill);
    progressWrap.appendChild(progressTrack);

    toolbar.append(toolbarRow, progressWrap);

    // Body (Left Canvas + Right Controls/List/Output)
    const body = document.createElement("div");
    body.className = "wdt-modal-body";

    // Left pane
    const leftPane = document.createElement("div");
    leftPane.className = "wdt-left-pane";

    const canvasWrap = document.createElement("div");
    canvasWrap.className = "wdt-modal-canvas-wrap";
    const canvas = document.createElement("canvas");
    canvas.className = "wdt-canvas";
    canvasWrap.appendChild(canvas);
    wireDropTarget(canvasWrap, uploadImageFile);

    canvas.addEventListener("pointermove", (e) => {
      const norm = pointNormFromEvent(canvas, state.modalRect, e);
      state.cursorNorm = norm;
      if (!state.inspectMode || !state.result || state.lockedPoint) {
        if (state.inspectMode) {
          renderCanvases();
        }
        return;
      }
      if (norm) {
        state.pointHits = queryPoint(norm[0], norm[1]);
      } else {
        state.pointHits = [];
      }
      renderCanvases();
    });

    canvas.addEventListener("pointerleave", () => {
      state.cursorNorm = null;
      if (!state.lockedPoint) {
        state.pointHits = [];
      }
      if (state.inspectMode) {
        renderCanvases();
      }
    });

    canvas.addEventListener("click", (e) => {
      if (!state.result) {
        return;
      }
      const norm = pointNormFromEvent(canvas, state.modalRect, e);
      if (!norm) {
        return;
      }
      if (!state.inspectMode) {
        state.inspectMode = true;
        chkInspectPoint.checked = true;
      }
      if (state.lockedPoint) {
        const [lx, ly] = state.lockedPoint;
        if (Math.abs(lx - norm[0]) < 0.03 && Math.abs(ly - norm[1]) < 0.03) {
          state.lockedPoint = null;
          state.pointFilterHits.clear();
          state.pointHits = queryPoint(norm[0], norm[1]);
          refreshTagListOnly();
          renderCanvases();
          setRegionInfo("Point unlocked.");
          return;
        }
      }
      const hits = queryPoint(norm[0], norm[1]);
      state.lockedPoint = norm;
      state.pointHits = hits;
      state.pointFilterHits = new Map(hits.map((h) => [h.index, h.localVal]));
      refreshTagListOnly();
      renderCanvases();
      if (hits.length > 0) {
        const topNames = hits.slice(0, 4).map((h) => h.label).join(", ");
        setRegionInfo(
          `Locked point (${Math.round(norm[0] * 100)}%, ${Math.round(norm[1] * 100)}%) - local tags: ${topNames}`,
        );
      } else {
        setRegionInfo(
          `Point (${Math.round(norm[0] * 100)}%, ${Math.round(norm[1] * 100)}%) - no active tag above threshold at this location.`,
        );
      }
    });

    const overlayControls = document.createElement("div");
    overlayControls.className = "wdt-overlay-controls";

    const comboOverlayMode = document.createElement("select");
    comboOverlayMode.className = "wdt-select";
    comboOverlayMode.setAttribute("aria-label", "Spatial overlay mode");
    for (const mode of OVERLAY_MODES) {
      const opt = document.createElement("option");
      opt.value = mode.key;
      opt.textContent = mode.label;
      comboOverlayMode.appendChild(opt);
    }
    comboOverlayMode.addEventListener("change", () => {
      setParam("overlay_mode", comboOverlayMode.value);
      state.inlineOverlayCache = { key: "", canvases: [] };
      state.modalOverlayCache = { key: "", canvases: [] };
      renderCanvases();
    });

    const lblOpacity = document.createElement("span");
    lblOpacity.className = "wdt-label";
    lblOpacity.textContent = "Opacity:";

    const sliderOpacity = document.createElement("input");
    sliderOpacity.type = "range";
    sliderOpacity.className = "wdt-slider";
    sliderOpacity.min = "15";
    sliderOpacity.max = "95";
    sliderOpacity.value = "60";
    sliderOpacity.style.width = "100px";
    sliderOpacity.setAttribute("aria-label", "Overlay opacity");
    sliderOpacity.addEventListener("input", () => {
      setParam("overlay_opacity", Number(sliderOpacity.value) / 100);
      state.inlineOverlayCache = { key: "", canvases: [] };
      state.modalOverlayCache = { key: "", canvases: [] };
      renderCanvases();
    });

    const chkInspectLabel = document.createElement("label");
    chkInspectLabel.className = "wdt-check";
    const chkInspectPoint = document.createElement("input");
    chkInspectPoint.type = "checkbox";
    chkInspectPoint.addEventListener("change", () => {
      state.inspectMode = chkInspectPoint.checked;
      if (!state.inspectMode) {
        state.lockedPoint = null;
        state.pointHits = [];
        state.pointFilterHits.clear();
        refreshTagListOnly();
        setRegionInfo("Hover or click a tag in the list to highlight its region.");
      } else {
        setRegionInfo(
          "Point inspection active: hover over the image to see local tags (click to lock).",
        );
      }
      renderCanvases();
    });
    chkInspectLabel.append(chkInspectPoint, document.createTextNode("Inspect point"));

    const btnClearPins = document.createElement("button");
    btnClearPins.type = "button";
    btnClearPins.className = "wdt-btn";
    btnClearPins.textContent = "Clear pins";
    btnClearPins.style.marginLeft = "auto";
    btnClearPins.addEventListener("click", () => {
      state.pinnedTags = [];
      state.hoveredIndex = null;
      state.lockedPoint = null;
      state.pointHits = [];
      state.pointFilterHits.clear();
      refreshAllUI();
      notifyDirty();
      setRegionInfo("Pins and point lock cleared.");
    });

    overlayControls.append(
      comboOverlayMode,
      lblOpacity,
      sliderOpacity,
      chkInspectLabel,
      btnClearPins,
    );

    const lblRegionInfo = document.createElement("div");
    lblRegionInfo.className = "wdt-region-info";
    lblRegionInfo.textContent =
      "Drop an image above or click Open Image… to detect tags and spatial activation regions.";

    leftPane.append(canvasWrap, overlayControls, lblRegionInfo);

    // Right pane
    const rightPane = document.createElement("div");
    rightPane.className = "wdt-right-pane";

    // Thresholds card
    const threshCard = document.createElement("div");
    threshCard.className = "wdt-panel-card";
    const threshGrid = document.createElement("div");
    threshGrid.className = "wdt-thresh-grid";

    const lblGenT = document.createElement("span");
    lblGenT.className = "wdt-label";
    lblGenT.textContent = "General Threshold:";
    const sliderGeneral = document.createElement("input");
    sliderGeneral.type = "range";
    sliderGeneral.className = "wdt-slider";
    sliderGeneral.min = "10";
    sliderGeneral.max = "95";
    sliderGeneral.value = "35";
    const lblGeneralVal = document.createElement("span");
    lblGeneralVal.className = "wdt-thresh-val";
    lblGeneralVal.textContent = "0.35";
    sliderGeneral.addEventListener("input", () => {
      const val = Number(sliderGeneral.value) / 100;
      lblGeneralVal.textContent = val.toFixed(2);
      setParam("general_threshold", val);
      refreshAllUI();
    });

    const lblCharT = document.createElement("span");
    lblCharT.className = "wdt-label";
    lblCharT.textContent = "Character Threshold:";
    const sliderChar = document.createElement("input");
    sliderChar.type = "range";
    sliderChar.className = "wdt-slider";
    sliderChar.min = "10";
    sliderChar.max = "98";
    sliderChar.value = "85";
    const lblCharVal = document.createElement("span");
    lblCharVal.className = "wdt-thresh-val";
    lblCharVal.textContent = "0.85";
    sliderChar.addEventListener("input", () => {
      const val = Number(sliderChar.value) / 100;
      lblCharVal.textContent = val.toFixed(2);
      setParam("character_threshold", val);
      refreshAllUI();
    });

    threshGrid.append(
      lblGenT,
      sliderGeneral,
      lblGeneralVal,
      lblCharT,
      sliderChar,
      lblCharVal,
    );

    const checksRow = document.createElement("div");
    checksRow.className = "wdt-checks-row";

    const lblRepUs = document.createElement("label");
    lblRepUs.className = "wdt-check";
    const chkReplaceUs = document.createElement("input");
    chkReplaceUs.type = "checkbox";
    chkReplaceUs.checked = true;
    chkReplaceUs.addEventListener("change", () => {
      setParam("replace_underscores", chkReplaceUs.checked);
      refreshAllUI();
    });
    lblRepUs.append(chkReplaceUs, document.createTextNode("Replace _ with space"));

    const lblIncChars = document.createElement("label");
    lblIncChars.className = "wdt-check";
    const chkIncludeChars = document.createElement("input");
    chkIncludeChars.type = "checkbox";
    chkIncludeChars.checked = true;
    chkIncludeChars.addEventListener("change", () => {
      setParam("include_characters", chkIncludeChars.checked);
      refreshAllUI();
    });
    lblIncChars.append(chkIncludeChars, document.createTextNode("Include characters"));

    checksRow.append(lblRepUs, lblIncChars);
    threshCard.append(threshGrid, checksRow);

    // Ratings card
    const ratingsCard = document.createElement("div");
    ratingsCard.className = "wdt-panel-card";
    const ratingsRow = document.createElement("div");
    ratingsRow.className = "wdt-ratings-row";
    ratingsCard.appendChild(ratingsRow);

    // Filter row
    const filterRow = document.createElement("div");
    filterRow.className = "wdt-filter-row";
    const searchInput = document.createElement("input");
    searchInput.type = "search";
    searchInput.className = "wdt-input";
    searchInput.placeholder = "Filter detected tags...";
    searchInput.setAttribute("aria-label", "Filter detected tags");
    searchInput.addEventListener("input", () => refreshTagListOnly());

    const comboCategory = document.createElement("select");
    comboCategory.className = "wdt-select";
    comboCategory.setAttribute("aria-label", "Tag category filter");
    for (const cf of CATEGORY_FILTERS) {
      const opt = document.createElement("option");
      opt.value = cf.key;
      opt.textContent = cf.label;
      comboCategory.appendChild(opt);
    }
    comboCategory.addEventListener("change", () => refreshTagListOnly());

    const lblTagCount = document.createElement("span");
    lblTagCount.className = "wdt-count-label";
    lblTagCount.textContent = "0 tags";

    filterRow.append(searchInput, comboCategory, lblTagCount);

    // Semantic group filter chips + quick curation presets
    const groupBar = document.createElement("div");
    groupBar.className = "wdt-group-bar";
    groupBar.setAttribute("role", "group");
    groupBar.setAttribute("aria-label", "Filter by semantic tag group");

    const groupActions = document.createElement("div");
    groupActions.className = "wdt-group-actions";
    groupActions.setAttribute("role", "group");
    groupActions.setAttribute("aria-label", "Quick group curation actions");

    // Tag list
    const tagList = document.createElement("div");
    tagList.className = "wdt-tag-list";
    tagList.addEventListener("pointerleave", () => {
      state.hoveredIndex = null;
      renderCanvases();
    });

    // Output card
    const outputCard = document.createElement("div");
    outputCard.className = "wdt-panel-card";
    const outputHeader = document.createElement("div");
    outputHeader.className = "wdt-output-header";
    const outputTitle = document.createElement("span");
    outputTitle.className = "wdt-output-title";
    outputTitle.textContent = "Selected Tags (active output)";

    const outputActions = document.createElement("div");
    outputActions.className = "wdt-output-actions";

    const btnCopyTags = document.createElement("button");
    btnCopyTags.type = "button";
    btnCopyTags.className = "wdt-btn";
    btnCopyTags.textContent = "Copy tags";
    let copyFlashTimer = null;
    btnCopyTags.addEventListener("click", async () => {
      const csv = collectActiveTagsCsv();
      if (!csv) {
        return;
      }
      try {
        await navigator.clipboard.writeText(csv);
        btnCopyTags.textContent = "✓ Copied!";
        if (copyFlashTimer) {
          clearTimeout(copyFlashTimer);
        }
        copyFlashTimer = setTimeout(() => {
          btnCopyTags.textContent = "Copy tags";
        }, 1400);
      } catch {
        setRegionInfo("Clipboard write blocked by browser.");
      }
    });

    const btnSaveTxt = document.createElement("button");
    btnSaveTxt.type = "button";
    btnSaveTxt.className = "wdt-btn";
    btnSaveTxt.textContent = "Save .txt";
    btnSaveTxt.addEventListener("click", () => {
      const csv = collectActiveTagsCsv();
      if (!csv) {
        return;
      }
      const baseName = state.image?.filename
        ? state.image.filename.replace(/\.[^.]+$/, "")
        : "tags";
      const blob = new Blob([csv], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${baseName}.txt`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });

    outputActions.append(btnCopyTags, btnSaveTxt);
    outputHeader.append(outputTitle, outputActions);

    const outputPills = document.createElement("div");
    outputPills.className = "wdt-pills-box";
    outputCard.append(outputHeader, outputPills);

    rightPane.append(
      threshCard,
      ratingsCard,
      filterRow,
      groupBar,
      groupActions,
      tagList,
      outputCard,
    );
    body.append(leftPane, rightPane);

    // Footer
    const footer = document.createElement("div");
    footer.className = "wdt-modal-footer";
    const btnDone = document.createElement("button");
    btnDone.type = "button";
    btnDone.className = "wdt-btn wdt-btn-primary";
    btnDone.textContent = "Done";
    btnDone.addEventListener("click", () => dialog.close());
    footer.appendChild(btnDone);

    dialog.append(header, toolbar, body, footer);
    document.body.appendChild(dialog);

    if (typeof ResizeObserver === "function") {
      const ro = new ResizeObserver(() => renderCanvases());
      ro.observe(canvasWrap);
    }

    state.modalEls = {
      dialog,
      btnAnalyze,
      comboModel,
      btnDownload,
      btnCancelDl,
      lblStatus,
      progressWrap,
      progressFill,
      canvasWrap,
      canvas,
      comboOverlayMode,
      sliderOpacity,
      chkInspectPoint,
      lblRegionInfo,
      sliderGeneral,
      lblGeneralVal,
      sliderChar,
      lblCharVal,
      chkReplaceUs,
      chkIncludeChars,
      ratingsRow,
      searchInput,
      comboCategory,
      groupBar,
      groupActions,
      lblTagCount,
      tagList,
      outputPills,
    };

    return state.modalEls;
  }

  function openModal() {
    const m = ensureModalBuilt();
    refreshModalUI();
    if (!m.dialog.open) {
      m.dialog.showModal();
    }
    requestAnimationFrame(() => renderCanvases());
  }

  if (typeof ResizeObserver === "function") {
    const ro = new ResizeObserver(() => renderCanvases());
    ro.observe(inlineCanvasWrap);
  }

  const widget = node.addDOMWidget(inputName, "WD_TAGGER_CAM_WIDGET", root, {
    getValue: () => serializeState(),
    setValue: (rawVal) => {
      let parsed = {};
      if (rawVal && typeof rawVal === "object") {
        parsed = rawVal;
      } else if (typeof rawVal === "string" && rawVal.trim()) {
        try {
          parsed = JSON.parse(rawVal);
        } catch {
          parsed = {};
        }
      }
      state.image = parsed.image && parsed.image.filename ? parsed.image : null;
      state.imageUrl = state.image ? buildViewUrl(state.image) : "";
      state.imageHash = String(parsed.image_hash || "");
      state.sessionId = String(parsed.session_id || "");
      state.uncheckedTags = new Set(
        Array.isArray(parsed.unchecked_tags)
          ? parsed.unchecked_tags.map((t) => normalizeTagKey(t)).filter(Boolean)
          : [],
      );
      state.pinnedTags = Array.isArray(parsed.pinned_tags)
        ? parsed.pinned_tags.map((t) => normalizeTagKey(t)).filter(Boolean)
        : [];
      state.upstreamIgnoredTags = new Set(
        Array.isArray(parsed.upstream_ignored_tags)
          ? parsed.upstream_ignored_tags.map((t) => normalizeTagKey(t)).filter(Boolean)
          : [],
      );
      state.upstreamExcludedTags = new Set(
        Array.isArray(parsed.upstream_excluded_tags)
          ? parsed.upstream_excluded_tags.map((t) => normalizeTagKey(t)).filter(Boolean)
          : [],
      );
      state.upstreamParams =
        parsed.upstream_params && typeof parsed.upstream_params === "object"
          ? { ...parsed.upstream_params }
          : {};

      if (state.imageUrl) {
        loadPreviewImage(state.imageUrl);
      } else {
        state.imgEl = null;
      }
      if (state.sessionId) {
        fetchSession(state.sessionId);
      }
      refreshAllUI();
    },
    getMinHeight: () => MIN_WIDGET_HEIGHT,
    hideOnZoom: false,
    selectOn: ["click", "focus"],
    hideInPanel: true,
  });

  widget.serializeValue = () => serializeState();

  const controller = {
    widget,
    onExecuted(info) {
      if (!info || info.empty) {
        return;
      }
      const nextUpstream = {};
      if (typeof info.model_key === "string" && info.model_key) {
        nextUpstream.model = info.model_key;
      }
      if (typeof info.general_threshold === "number") {
        nextUpstream.general_threshold = info.general_threshold;
      }
      if (typeof info.character_threshold === "number") {
        nextUpstream.character_threshold = info.character_threshold;
      }
      if (typeof info.replace_underscores === "boolean") {
        nextUpstream.replace_underscores = info.replace_underscores;
      }
      if (typeof info.include_characters === "boolean") {
        nextUpstream.include_characters = info.include_characters;
      }
      state.upstreamParams = nextUpstream;
      state.upstreamIgnoredTags = new Set(
        Array.isArray(info.ignored_tags)
          ? info.ignored_tags.map((t) => normalizeTagKey(t)).filter(Boolean)
          : [],
      );
      state.upstreamExcludedTags = new Set(
        Array.isArray(info.excluded_tags)
          ? info.excluded_tags.map((t) => normalizeTagKey(t)).filter(Boolean)
          : [],
      );
      if (info.image_info && info.image_info.filename) {
        state.image = info.image_info;
      }
      if (info.image_url) {
        state.imageUrl = info.image_url;
        loadPreviewImage(info.image_url);
      }
      if (info.session_id && (info.session_id !== state.sessionId || !state.result)) {
        fetchSession(info.session_id);
      } else {
        state.inlineOverlayCache = { key: "", canvases: [] };
        state.modalOverlayCache = { key: "", canvases: [] };
        refreshAllUI();
      }
    },
    onDownloadProgress(snap) {
      handleDownloadProgress(snap);
    },
    destroy() {
      state.destroyed = true;
      ACTIVE_CONTROLLERS.delete(controller);
      if (state.modalEls?.dialog) {
        if (state.modalEls.dialog.open) {
          state.modalEls.dialog.close();
        }
        state.modalEls.dialog.remove();
      }
    },
  };

  ACTIVE_CONTROLLERS.add(controller);
  node._wdTaggerCamController = controller;

  const origRemoved = node.onRemoved;
  node.onRemoved = function (...args) {
    controller.destroy();
    return origRemoved ? origRemoved.apply(this, args) : undefined;
  };

  requestAnimationFrame(() => {
    hookNodeWidgets();
    refreshModels();
    renderCanvases();
  });

  return widget;
}

app.registerExtension({
  name: "ComfyUI.WDTaggerCAM",

  setup() {
    api.addEventListener("wd_tagger_cam.download_progress", (event) => {
      const snap = event?.detail;
      for (const ctrl of ACTIVE_CONTROLLERS) {
        ctrl.onDownloadProgress(snap);
      }
    });
  },

  getCustomWidgets() {
    return {
      WD_TAGGER_CAM_WIDGET(node, inputName) {
        return createWDTaggerCAMController(node, inputName);
      },
    };
  },

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (!WIDGET_NODE_NAMES.has(nodeData?.name)) {
      return;
    }
    const origExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      const ret = origExecuted ? origExecuted.call(this, message) : undefined;
      const items = message?.wd_tagger_cam;
      if (Array.isArray(items) && items.length > 0 && this._wdTaggerCamController) {
        this._wdTaggerCamController.onExecuted(items[0]);
      }
      return ret;
    };
  },
});
