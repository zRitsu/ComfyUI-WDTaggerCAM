/**
 * Pure ES module for WD Tagger v3 CAM decoding, spatial unpadding,
 * RGBA overlay generation, point inspection, and HTML5 Canvas painting.
 *
 * Safe to import in Node.js unit tests (no top-level DOM access).
 */

export const STRENGTH_TIERS = [
  {
    minScore: 0.85,
    key: "very_high",
    label: "Very strong (>=85%)",
    accent: "#22c55e",
    bg: "#15803d",
    bgHover: "#166534",
    border: "#4ade80",
  },
  {
    minScore: 0.65,
    key: "high",
    label: "Strong (65-84%)",
    accent: "#06b6d4",
    bg: "#0e7490",
    bgHover: "#155e75",
    border: "#22d3ee",
  },
  {
    minScore: 0.45,
    key: "medium",
    label: "Medium (45-64%)",
    accent: "#f59e0b",
    bg: "#b45309",
    bgHover: "#92400e",
    border: "#fbbf24",
  },
  {
    minScore: 0.25,
    key: "low",
    label: "Moderate (25-44%)",
    accent: "#f97316",
    bg: "#c2410c",
    bgHover: "#9a3412",
    border: "#fb923c",
  },
  {
    minScore: 0.0,
    key: "very_low",
    label: "Weak (<25%)",
    accent: "#ef4444",
    bg: "#b91c1c",
    bgHover: "#991b1b",
    border: "#f87171",
  },
];

export const OVERLAY_MODES = [
  { key: "both", label: "Region + Box (tag color)" },
  { key: "tint", label: "Region only (tag color)" },
  { key: "boxes", label: "Boxes only" },
  { key: "heatmap_box", label: "Thermal Heatmap + Box" },
  { key: "heatmap", label: "Thermal Heatmap only" },
  { key: "all_boxes", label: "All Regions (Top 10)" },
  { key: "none", label: "No overlay" },
];

export const CATEGORY_FILTERS = [
  { key: "all", label: "All" },
  { key: "general", label: "General" },
  { key: "character", label: "Character" },
  { key: "localized", label: "Most localized" },
];

export const SEMANTIC_GROUPS = [
  { key: "subject", label: "Subject", shortLabel: "Subj", color: "#38bdf8", bg: "#0c4a6e" },
  { key: "appearance", label: "Appearance", shortLabel: "App", color: "#f472b6", bg: "#831843" },
  { key: "expression", label: "Expression", shortLabel: "Expr", color: "#fbbf24", bg: "#78350f" },
  { key: "pose", label: "Pose", shortLabel: "Pose", color: "#34d399", bg: "#064e3b" },
  { key: "clothing", label: "Clothing", shortLabel: "Cloth", color: "#c084fc", bg: "#581c87" },
  { key: "camera", label: "Camera", shortLabel: "Cam", color: "#818cf8", bg: "#312e81" },
  { key: "background", label: "Background", shortLabel: "Bg", color: "#2dd4bf", bg: "#134e4a" },
  { key: "style", label: "Style", shortLabel: "Style", color: "#fb923c", bg: "#7c2d12" },
  { key: "character", label: "Character", shortLabel: "Char", color: "#a78bfa", bg: "#4c1d95" },
  { key: "other", label: "Other", shortLabel: "Other", color: "#cbd5e1", bg: "#334155" },
];

export const SEMANTIC_GROUP_MAP = new Map(
  SEMANTIC_GROUPS.map((g) => [g.key, g]),
);

export const QUICK_GROUP_PRESETS = [
  {
    key: "swap_character",
    label: "Swap Char",
    title: "Disable character, appearance, and style tags (keep pose, clothing, expression, camera, background)",
    enabledGroups: new Set([
      "subject",
      "expression",
      "pose",
      "clothing",
      "camera",
      "background",
      "other",
    ]),
  },
  {
    key: "pose_and_scene",
    label: "Pose + Scene",
    title: "Keep only subject, expression, pose, camera, and background tags",
    enabledGroups: new Set([
      "subject",
      "expression",
      "pose",
      "camera",
      "background",
    ]),
  },
  {
    key: "no_appearance",
    label: "No Appearance",
    title: "Disable appearance and character tags while keeping everything else",
    enabledGroups: new Set([
      "subject",
      "expression",
      "pose",
      "clothing",
      "camera",
      "background",
      "style",
      "other",
    ]),
  },
];

export function getSemanticGroupInfo(tag) {
  const key = String(tag?.group || "").trim().toLowerCase();
  if (key && SEMANTIC_GROUP_MAP.has(key)) {
    return SEMANTIC_GROUP_MAP.get(key);
  }
  if (Number(tag?.category) === 4) {
    return SEMANTIC_GROUP_MAP.get("character");
  }
  return SEMANTIC_GROUP_MAP.get("other");
}

export const KAOMOJI = new Set([
  "0_0",
  "(o)_(o)",
  "+_+",
  "+_-",
  "._.",
  "<o>_<o>",
  "<|>_<|>",
  "=_=",
  ">_<",
  "3_3",
  "6_9",
  ">_o",
  "@_@",
  "^_^",
  "o_o",
  "u_u",
  "x_x",
  "|_|",
  "||_||",
  "0_o",
  "o_0",
  "n_n",
  "-_-",
  ";_;",
  "T_T",
  "Q_Q",
  "X_X",
  "U_U",
]);

export function strengthTierForScore(score) {
  const val = Number(score || 0);
  for (const tier of STRENGTH_TIERS) {
    if (val >= tier.minScore) {
      return tier;
    }
  }
  return STRENGTH_TIERS[STRENGTH_TIERS.length - 1];
}

export function formatTagName(rawName, replaceUnderscores = true) {
  const name = String(rawName || "").trim();
  if (!replaceUnderscores || !name || KAOMOJI.has(name)) {
    return name;
  }
  return name.replaceAll("_", " ");
}

export function normalizeTagKey(tag) {
  return String(tag || "").trim().toLowerCase().replaceAll("_", " ");
}

export function parseTagKeySet(rawText) {
  const out = new Set();
  for (const part of String(rawText || "").split(/[,\r\n]+/)) {
    const key = normalizeTagKey(part);
    if (key) {
      out.add(key);
    }
  }
  return out;
}

export function hexToRgb(hexColor) {
  const raw = String(hexColor || "#22c55e").trim().replace(/^#/, "");
  const full = raw.length === 3 ? raw.split("").map((c) => c + c).join("") : raw;
  if (full.length !== 6) {
    return [34, 197, 94];
  }
  return [
    Number.parseInt(full.slice(0, 2), 16) || 0,
    Number.parseInt(full.slice(2, 4), 16) || 0,
    Number.parseInt(full.slice(4, 6), 16) || 0,
  ];
}

export function lightenRgb(rgb, factor = 1.35) {
  return [
    Math.min(255, Math.round(rgb[0] * factor)),
    Math.min(255, Math.round(rgb[1] * factor)),
    Math.min(255, Math.round(rgb[2] * factor)),
  ];
}

export function decodeCams(camsB64, count, gridH, gridW) {
  if (!camsB64 || count <= 0 || gridH <= 0 || gridW <= 0) {
    return new Uint8Array(0);
  }
  const expected = count * gridH * gridW;
  let bytes;
  if (typeof atob === "function") {
    const bin = atob(camsB64);
    bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) {
      bytes[i] = bin.charCodeAt(i);
    }
  } else if (typeof Buffer !== "undefined") {
    bytes = new Uint8Array(Buffer.from(camsB64, "base64"));
  } else {
    return new Uint8Array(0);
  }
  if (bytes.length < expected) {
    const padded = new Uint8Array(expected);
    padded.set(bytes);
    return padded;
  }
  return bytes;
}

const GAUSSIAN_RADIUS = 3;
const GAUSSIAN_KERNEL = (() => {
  const sigma = 1.15;
  const k = new Float32Array(GAUSSIAN_RADIUS * 2 + 1);
  let sum = 0;
  for (let i = -GAUSSIAN_RADIUS; i <= GAUSSIAN_RADIUS; i += 1) {
    const val = Math.exp(-0.5 * (i / sigma) * (i / sigma));
    k[i + GAUSSIAN_RADIUS] = val;
    sum += val;
  }
  for (let i = 0; i < k.length; i += 1) {
    k[i] /= sum;
  }
  return k;
})();

export function unpadCamToImageAspect(
  camsU8,
  tagPos,
  gridH,
  gridW,
  padInfo,
  outLongSide = 160,
) {
  if (!camsU8 || camsU8.length === 0 || gridH <= 0 || gridW <= 0 || tagPos < 0) {
    return { data: new Float32Array([0]), w: 1, h: 1 };
  }
  const planeSize = gridH * gridW;
  const offset = tagPos * planeSize;
  if (offset + planeSize > camsU8.length) {
    return { data: new Float32Array([0]), w: 1, h: 1 };
  }

  const side = Math.max(32, Math.trunc(outLongSide));
  const up = new Float32Array(side * side);

  // 1) Bilinear upsample from (gridH, gridW) to (side, side)
  for (let oy = 0; oy < side; oy += 1) {
    const sy = Math.max(0, Math.min(gridH - 1, ((oy + 0.5) * gridH) / side - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(gridH - 1, y0 + 1);
    const fy = sy - y0;
    const row0 = offset + y0 * gridW;
    const row1 = offset + y1 * gridW;
    const outRow = oy * side;

    for (let ox = 0; ox < side; ox += 1) {
      const sx = Math.max(0, Math.min(gridW - 1, ((ox + 0.5) * gridW) / side - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(gridW - 1, x0 + 1);
      const fx = sx - x0;

      const v00 = camsU8[row0 + x0] / 255.0;
      const v10 = camsU8[row0 + x1] / 255.0;
      const v01 = camsU8[row1 + x0] / 255.0;
      const v11 = camsU8[row1 + x1] / 255.0;

      const top = v00 + (v10 - v00) * fx;
      const bot = v01 + (v11 - v01) * fx;
      up[outRow + ox] = top + (bot - top) * fy;
    }
  }

  // 2) Separable Gaussian smooth (sigma=1.15)
  const tmp = new Float32Array(side * side);
  for (let y = 0; y < side; y += 1) {
    const row = y * side;
    for (let x = 0; x < side; x += 1) {
      let acc = 0;
      for (let d = -GAUSSIAN_RADIUS; d <= GAUSSIAN_RADIUS; d += 1) {
        const cx = Math.max(0, Math.min(side - 1, x + d));
        acc += up[row + cx] * GAUSSIAN_KERNEL[d + GAUSSIAN_RADIUS];
      }
      tmp[row + x] = acc;
    }
  }
  const smooth = new Float32Array(side * side);
  for (let y = 0; y < side; y += 1) {
    const row = y * side;
    for (let x = 0; x < side; x += 1) {
      let acc = 0;
      for (let d = -GAUSSIAN_RADIUS; d <= GAUSSIAN_RADIUS; d += 1) {
        const cy = Math.max(0, Math.min(side - 1, y + d));
        acc += tmp[cy * side + x] * GAUSSIAN_KERNEL[d + GAUSSIAN_RADIUS];
      }
      smooth[row + x] = acc;
    }
  }

  // 3) Crop padded square back to original image aspect
  const maxDim = Math.max(Number(padInfo?.max_dim || 1), 1);
  const padLeft = Number(padInfo?.pad_left || 0);
  const padTop = Number(padInfo?.pad_top || 0);
  const origW = Math.max(Number(padInfo?.orig_w || maxDim), 1);
  const origH = Math.max(Number(padInfo?.orig_h || maxDim), 1);

  const scale = side / maxDim;
  let x0 = Math.floor(padLeft * scale);
  let y0 = Math.floor(padTop * scale);
  let x1 = Math.ceil((padLeft + origW) * scale);
  let y1 = Math.ceil((padTop + origH) * scale);

  x0 = Math.max(0, Math.min(side - 1, x0));
  y0 = Math.max(0, Math.min(side - 1, y0));
  x1 = Math.max(x0 + 1, Math.min(side, x1));
  y1 = Math.max(y0 + 1, Math.min(side, y1));

  const cw = x1 - x0;
  const ch = y1 - y0;
  const cropped = new Float32Array(cw * ch);
  let cmax = 0;
  for (let y = 0; y < ch; y += 1) {
    const srcRow = (y0 + y) * side + x0;
    const dstRow = y * cw;
    for (let x = 0; x < cw; x += 1) {
      const val = smooth[srcRow + x];
      cropped[dstRow + x] = val;
      if (val > cmax) {
        cmax = val;
      }
    }
  }

  if (cmax <= 1e-6) {
    cropped.fill(0);
    return { data: cropped, w: cw, h: ch };
  }
  for (let i = 0; i < cropped.length; i += 1) {
    cropped[i] = Math.max(0, Math.min(1, cropped[i] / cmax));
  }
  return { data: cropped, w: cw, h: ch };
}

export function queryTagsAtPoint(
  nx,
  ny,
  activeTags,
  camGetter,
  minLocal = 0.3,
  topK = 10,
) {
  const nxc = Math.max(0, Math.min(1, Number(nx || 0)));
  const nyc = Math.max(0, Math.min(1, Number(ny || 0)));
  const hits = [];

  for (const tag of activeTags) {
    const hm = camGetter(tag);
    if (!hm || !hm.data || hm.w <= 0 || hm.h <= 0) {
      continue;
    }
    const { data, w, h } = hm;
    const py = Math.max(0, Math.min(h - 1, Math.round(nyc * (h - 1))));
    const px = Math.max(0, Math.min(w - 1, Math.round(nxc * (w - 1))));
    const y0 = Math.max(0, py - 1);
    const y1 = Math.min(h - 1, py + 1);
    const x0 = Math.max(0, px - 1);
    const x1 = Math.min(w - 1, px + 1);

    let localVal = 0;
    for (let y = y0; y <= y1; y += 1) {
      const row = y * w;
      for (let x = x0; x <= x1; x += 1) {
        const v = data[row + x];
        if (v > localVal) {
          localVal = v;
        }
      }
    }
    if (localVal >= minLocal) {
      hits.push({ tag, localVal });
    }
  }

  hits.sort((a, b) => {
    const scoreA = a.localVal * (0.45 + 0.55 * a.tag.score);
    const scoreB = b.localVal * (0.45 + 0.55 * b.tag.score);
    if (scoreB !== scoreA) {
      return scoreB - scoreA;
    }
    return b.tag.score - a.tag.score;
  });

  return topK > 0 ? hits.slice(0, topK) : hits;
}

export function buildSingleColorRegionRgba(hm, w, h, hexColor, opacity) {
  const n = w * h;
  const rgba = new Uint8ClampedArray(n * 4);
  if (!hm || n <= 0) {
    return rgba;
  }

  const [r, g, b] = hexToRgb(hexColor);
  const [lr, lg, lb] = lightenRgb([r, g, b], 1.35);
  const op = Math.max(0.05, Math.min(1.0, Number(opacity || 0.6)));
  const mask = new Uint8Array(n);

  for (let i = 0; i < n; i += 1) {
    const v = Math.max(0, Math.min(1, hm[i]));
    const t = Math.max(0, Math.min(1, (v - 0.24) / 0.26));
    const smooth = t * t * (3.0 - 2.0 * t);
    const core = 0.72 + 0.28 * Math.max(0, Math.min(1, (v - 0.45) / 0.55));
    const alpha = smooth * core * (op * 0.8);

    const p = i * 4;
    rgba[p] = r;
    rgba[p + 1] = g;
    rgba[p + 2] = b;
    rgba[p + 3] = Math.round(Math.max(0, Math.min(255, alpha * 255)));

    if (v >= 0.42) {
      mask[i] = 1;
    }
  }

  // 2 iterations of 4-connected erosion to draw a crisp region contour
  let curr = mask;
  for (let iter = 0; iter < 2; iter += 1) {
    const next = new Uint8Array(n);
    for (let y = 1; y < h - 1; y += 1) {
      const row = y * w;
      for (let x = 1; x < w - 1; x += 1) {
        const idx = row + x;
        if (
          curr[idx] &&
          curr[idx - 1] &&
          curr[idx + 1] &&
          curr[idx - w] &&
          curr[idx + w]
        ) {
          next[idx] = 1;
        }
      }
    }
    curr = next;
  }

  const borderAlpha = Math.round(Math.min(1.0, op + 0.3) * 255);
  for (let i = 0; i < n; i += 1) {
    if (mask[i] && !curr[i]) {
      const p = i * 4;
      rgba[p] = lr;
      rgba[p + 1] = lg;
      rgba[p + 2] = lb;
      rgba[p + 3] = Math.max(rgba[p + 3], borderAlpha);
    }
  }

  return rgba;
}

export function buildTurboColormapRgba(hm, w, h, opacity) {
  const n = w * h;
  const rgba = new Uint8ClampedArray(n * 4);
  if (!hm || n <= 0) {
    return rgba;
  }

  const op = Math.max(0.05, Math.min(1.0, Number(opacity || 0.6)));
  for (let i = 0; i < n; i += 1) {
    const v = Math.max(0, Math.min(1, hm[i]));
    const t = Math.max(0, Math.min(1, (v - 0.16) / 0.84));
    const r = Math.max(0, Math.min(1, 1.6 * t - 0.35));
    const g = Math.max(0, Math.min(1, Math.sin(Math.PI * Math.pow(t, 0.85)) * 1.15));
    const b = t > 0 ? Math.max(0, Math.min(1, 1.0 - 1.7 * t)) : 0;
    const alpha = Math.pow(t, 0.85) * op;

    const p = i * 4;
    rgba[p] = Math.round(r * 255);
    rgba[p + 1] = Math.round(g * 255);
    rgba[p + 2] = Math.round(b * 255);
    rgba[p + 3] = Math.round(alpha * 255);
  }
  return rgba;
}

function rgbaToOffscreenCanvas(rgba, w, h) {
  if (typeof document === "undefined") {
    return null;
  }
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const octx = c.getContext("2d");
  if (!octx) {
    return null;
  }
  const imgData = new ImageData(rgba, w, h);
  octx.putImageData(imgData, 0, 0);
  return c;
}

function drawRoundedRectPath(ctx, x, y, w, h, radius) {
  const r = Math.max(0, Math.min(radius, w * 0.5, h * 0.5));
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function rectsIntersect(a, b) {
  return !(
    a.x + a.w <= b.x ||
    a.x >= b.x + b.w ||
    a.y + a.h <= b.y ||
    a.y >= b.y + b.h
  );
}

export function computeImageRect(cssW, cssH, imgW, imgH, pad = 10) {
  const aw = Math.max(0, cssW - pad * 2);
  const ah = Math.max(0, cssH - pad * 2);
  if (aw <= 2 || ah <= 2 || imgW <= 0 || imgH <= 0) {
    return { x: 0, y: 0, w: 0, h: 0 };
  }
  const scale = Math.min(aw / imgW, ah / imgH);
  const dw = imgW * scale;
  const dh = imgH * scale;
  return {
    x: pad + (aw - dw) * 0.5,
    y: pad + (ah - dh) * 0.5,
    w: dw,
    h: dh,
  };
}

export function paintTaggerCanvas(ctx, cssW, cssH, dpr, imgEl, renderState) {
  const w = Math.max(1, cssW);
  const h = Math.max(1, cssH);
  const scale = Math.max(1, dpr || 1);

  ctx.save();
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.fillStyle = "#12141a";
  ctx.fillRect(0, 0, w, h);

  if (!imgEl || !imgEl.complete || !imgEl.naturalWidth) {
    const pad = Math.min(18, w * 0.08, h * 0.08);
    ctx.save();
    ctx.strokeStyle = "#2f3748";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 5]);
    drawRoundedRectPath(ctx, pad, pad, Math.max(20, w - pad * 2), Math.max(20, h - pad * 2), 10);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "#8b93a7";
    ctx.font = "13px system-ui, -apple-system, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const lines = (renderState?.emptyText || "Drop an image here\nor click Open Image / Paste").split("\n");
    const lineH = 19;
    const startY = h * 0.5 - ((lines.length - 1) * lineH) * 0.5;
    lines.forEach((line, i) => {
      ctx.fillText(line, w * 0.5, startY + i * lineH);
    });
    ctx.restore();
    return { x: 0, y: 0, w: 0, h: 0 };
  }

  const pad = renderState?.compact ? 6 : 10;
  const rect = computeImageRect(w, h, imgEl.naturalWidth, imgEl.naturalHeight, pad);
  if (rect.w <= 0 || rect.h <= 0) {
    ctx.restore();
    return rect;
  }

  ctx.drawImage(imgEl, rect.x, rect.y, rect.w, rect.h);
  ctx.strokeStyle = "#2f3442";
  ctx.lineWidth = 1;
  ctx.strokeRect(rect.x, rect.y, rect.w, rect.h);

  const overlayMode = renderState?.overlayMode || "both";
  const overlayOpacity = Number(renderState?.overlayOpacity ?? 0.6);
  const overlays = renderState?.overlays || [];
  const cacheKey = renderState?.cacheKey || "";
  const cache = renderState?.overlayCache;

  // 1) Spatial CAM overlays
  if (
    overlays.length > 0 &&
    ["both", "tint", "heatmap_box", "heatmap", "all_boxes"].includes(overlayMode)
  ) {
    let offscreens = null;
    if (cache && cache.key === cacheKey && Array.isArray(cache.canvases)) {
      offscreens = cache.canvases;
    } else {
      offscreens = [];
      if (["both", "tint", "all_boxes"].includes(overlayMode)) {
        const opScale = overlayMode === "all_boxes" ? 0.55 : 1.0;
        for (const entry of overlays) {
          if (!entry.heatmap || !entry.heatmap.data) {
            continue;
          }
          const rgba = buildSingleColorRegionRgba(
            entry.heatmap.data,
            entry.heatmap.w,
            entry.heatmap.h,
            entry.color,
            overlayOpacity * opScale,
          );
          const oc = rgbaToOffscreenCanvas(rgba, entry.heatmap.w, entry.heatmap.h);
          if (oc) {
            offscreens.push(oc);
          }
        }
      } else {
        const valid = overlays.filter((e) => e.heatmap && e.heatmap.data);
        if (valid.length > 0) {
          const hw = valid[0].heatmap.w;
          const hh = valid[0].heatmap.h;
          const combined = new Float32Array(hw * hh);
          for (const entry of valid) {
            const d = entry.heatmap.data;
            const len = Math.min(combined.length, d.length);
            for (let i = 0; i < len; i += 1) {
              if (d[i] > combined[i]) {
                combined[i] = d[i];
              }
            }
          }
          const rgba = buildTurboColormapRgba(combined, hw, hh, overlayOpacity);
          const oc = rgbaToOffscreenCanvas(rgba, hw, hh);
          if (oc) {
            offscreens.push(oc);
          }
        }
      }
      if (cache) {
        cache.key = cacheKey;
        cache.canvases = offscreens;
      }
    }

    ctx.save();
    ctx.imageSmoothingEnabled = true;
    for (const oc of offscreens) {
      ctx.drawImage(oc, rect.x, rect.y, rect.w, rect.h);
    }
    ctx.restore();
  }

  // 2) Bounding boxes + corner ticks + non-overlapping pill labels
  if (
    overlays.length > 0 &&
    ["both", "boxes", "heatmap_box", "all_boxes"].includes(overlayMode)
  ) {
    const placedPills = [];
    const compact = Boolean(renderState?.compact);
    ctx.save();
    ctx.font = compact
      ? "600 10px system-ui, -apple-system, Segoe UI, sans-serif"
      : "700 11px system-ui, -apple-system, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    for (const entry of overlays) {
      const regions = entry.regions || [];
      if (regions.length === 0) {
        continue;
      }
      const [r, g, b] = hexToRgb(entry.color);
      const [lr, lg, lb] = lightenRgb([r, g, b], 1.35);
      const isActive = Boolean(entry.active);
      const labelText = `${entry.label} ${Math.round(entry.score * 100)}%`;

      for (let regIdx = 0; regIdx < regions.length; regIdx += 1) {
        const reg = regions[regIdx];
        const rx1 = Array.isArray(reg) ? reg[0] : reg.x1;
        const ry1 = Array.isArray(reg) ? reg[1] : reg.y1;
        const rx2 = Array.isArray(reg) ? reg[2] : reg.x2;
        const ry2 = Array.isArray(reg) ? reg[3] : reg.y2;

        const bx = Math.max(rect.x, rect.x + rx1 * rect.w);
        const by = Math.max(rect.y, rect.y + ry1 * rect.h);
        const bw = Math.min(rect.x + rect.w - bx, Math.max(8, (rx2 - rx1) * rect.w));
        const bh = Math.min(rect.y + rect.h - by, Math.max(8, (ry2 - ry1) * rect.h));

        let fillAlpha;
        if (overlayMode === "both" || overlayMode === "all_boxes") {
          fillAlpha = isActive ? 14 / 255 : 8 / 255;
        } else {
          fillAlpha = isActive ? 38 / 255 : 20 / 255;
        }
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${fillAlpha})`;
        drawRoundedRectPath(ctx, bx, by, bw, bh, 4);
        ctx.fill();

        const penW = isActive ? 2.4 : 1.7;
        ctx.strokeStyle = entry.color;
        ctx.lineWidth = penW;
        drawRoundedRectPath(ctx, bx, by, bw, bh, 4);
        ctx.stroke();

        const tick = Math.min(12, bw * 0.25, bh * 0.25);
        if (tick >= 4) {
          ctx.strokeStyle = `rgb(${lr}, ${lg}, ${lb})`;
          ctx.lineWidth = penW + 0.8;
          ctx.beginPath();
          // Top-left
          ctx.moveTo(bx, by + tick);
          ctx.lineTo(bx, by);
          ctx.lineTo(bx + tick, by);
          // Top-right
          ctx.moveTo(bx + bw - tick, by);
          ctx.lineTo(bx + bw, by);
          ctx.lineTo(bx + bw, by + tick);
          // Bottom-left
          ctx.moveTo(bx, by + bh - tick);
          ctx.lineTo(bx, by + bh);
          ctx.lineTo(bx + tick, by + bh);
          // Bottom-right
          ctx.moveTo(bx + bw - tick, by + bh);
          ctx.lineTo(bx + bw, by + bh);
          ctx.lineTo(bx + bw, by + bh - tick);
          ctx.stroke();
        }

        if (compact || (regIdx > 0 && !isActive)) {
          continue;
        }

        const tw = ctx.measureText(labelText).width + 14;
        const th = 20;
        const px = Math.min(Math.max(rect.x + 2, bx), rect.x + rect.w - tw - 2);
        let py = by - th - 3;
        if (py < rect.y + 2) {
          py = by + 4;
        }
        const pill = { x: px, y: py, w: tw, h: th };
        for (let step = 0; step < 8; step += 1) {
          if (!placedPills.some((prev) => rectsIntersect(pill, prev))) {
            break;
          }
          pill.y += th + 3;
          if (pill.y + pill.h > rect.y + rect.h - 2) {
            pill.y = Math.max(rect.y + 2, by + 4);
            break;
          }
        }
        placedPills.push(pill);

        ctx.fillStyle = "rgba(13, 17, 26, 0.88)";
        drawRoundedRectPath(ctx, pill.x, pill.y, pill.w, pill.h, 5);
        ctx.fill();
        ctx.strokeStyle = entry.color;
        ctx.lineWidth = 1.2;
        ctx.stroke();

        ctx.fillStyle = "#f8fafc";
        ctx.fillText(labelText, pill.x + pill.w * 0.5, pill.y + pill.h * 0.5 + 0.5);
      }
    }
    ctx.restore();
  }

  // 3) Point-inspection reticle & floating HUD
  const lockedPt = renderState?.lockedPoint;
  const cursorPt = renderState?.cursorNorm;
  const activePt = lockedPt || (renderState?.inspectMode ? cursorPt : null);
  if (renderState?.inspectMode && activePt) {
    const px = rect.x + activePt[0] * rect.w;
    const py = rect.y + activePt[1] * rect.h;
    const ringColor = lockedPt ? "#fbbf24" : "#38bdf8";

    ctx.save();
    ctx.strokeStyle = "#0d111a";
    ctx.lineWidth = 3.2;
    ctx.beginPath();
    ctx.arc(px, py, 8, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = ringColor;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(px, py, 8, 0, Math.PI * 2);
    ctx.moveTo(px - 13, py);
    ctx.lineTo(px - 4, py);
    ctx.moveTo(px + 4, py);
    ctx.lineTo(px + 13, py);
    ctx.moveTo(px, py - 13);
    ctx.lineTo(px, py - 4);
    ctx.moveTo(px, py + 4);
    ctx.lineTo(px, py + 13);
    ctx.stroke();

    const hits = renderState?.pointHits || [];
    if (hits.length > 0) {
      const lines = hits.slice(0, 5).map((item) => `${item.label} (${Math.round(item.localVal * 100)}%)`);
      ctx.font = "11px system-ui, -apple-system, Segoe UI, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      let maxW = 0;
      for (const line of lines) {
        const mw = ctx.measureText(line).width;
        if (mw > maxW) {
          maxW = mw;
        }
      }
      const hudW = maxW + 18;
      const lineH = 16;
      const hudH = lineH * lines.length + 12;

      let hx = px + 16;
      if (hx + hudW > rect.x + rect.w - 4) {
        hx = px - hudW - 16;
      }
      hx = Math.max(rect.x + 4, hx);
      let hy = py - hudH * 0.5;
      hy = Math.max(rect.y + 4, Math.min(rect.y + rect.h - hudH - 4, hy));

      ctx.fillStyle = "rgba(11, 15, 23, 0.9)";
      drawRoundedRectPath(ctx, hx, hy, hudW, hudH, 7);
      ctx.fill();
      ctx.strokeStyle = ringColor;
      ctx.lineWidth = 1.1;
      ctx.stroke();

      ctx.fillStyle = "#e2e8f0";
      let yCursor = hy + 6 + lineH * 0.5;
      for (const line of lines) {
        ctx.fillText(line, hx + 9, yCursor);
        yCursor += lineH;
      }
    }
    ctx.restore();
  }

  ctx.restore();
  return rect;
}
