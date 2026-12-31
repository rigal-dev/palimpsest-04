/**
 * Palimpsest 04 — Layered Whole-Body Human Radiographs & 0.5px Anatomical Line Drawings
 *
 * Loads and overlays curated full-body human X-ray projections (physics-based Beer-Lambert DRRs)
 * and 0.5px single-line anatomical contours derived from the open-access ENHANCE.PET 1.6k
 * whole-body CT collection.
 *
 * Renders on a HiDPI HTML5 <canvas> using pre-compiled Path2D geometry and a dual-tinted
 * radiographic atlas for sustained 60fps interaction:
 *   - Real Beer-Lambert X-ray radiograph film layer moving in lockstep with vector contours
 *   - 0.5px crisp screen-space hairlines at every zoom level (50%–600%)
 *   - Smooth retargetable 800ms easeInOutCubic alignment transitions across 6 anatomical anchors
 *   - Smooth element visibility fades (X-Ray, Body, Skeleton, Ribs, Heart, Lungs)
 *   - Demand-driven RAF loop (0% idle CPU once settled)
 */

const LOGICAL_W = 760;
const LOGICAL_H = 1400;
const LOGICAL_CX = LOGICAL_W * 0.5;
const LOGICAL_CY = LOGICAL_H * 0.5;

const TRANSITION_MS = 800;
const LAYER_FADE_MS = 220;
const THEME_FADE_MS = 260;
const ZOOM_TWEEN_MS = 140;
const REVEAL_SPAN_MS = 950;
const REVEAL_FADE_MS = 260;

const STROKE_PX = 0.5;

const LIGHT_INK = [29, 26, 23];
const DARK_INK = [235, 227, 213];

const ALIGN_MODES = ["height", "skull", "heart", "spine", "pelvis", "scale"];
const LAYER_KEYS = ["skeleton", "lungs", "xray", "body", "ribs", "heart"];

const LAYER_WEIGHTS = {
  body: 0.9,
  skeleton: 1.0,
  ribs: 0.65,
  heart: 1.15,
  lungs: 0.72,
};

const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
const lerp = (a, b, t) => a + (b - a) * t;
const easeInOutCubic = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const easeOutCubic = (t) => 1 - Math.pow(1 - t, 3);

const el = {
  surface: document.getElementById("canvas-surface"),
  canvas: document.getElementById("palimpsest-canvas"),
  subtitle: document.getElementById("app-subtitle"),
  alignControls: document.getElementById("align-controls"),
  layerControls: document.getElementById("layer-controls"),
  btnTheme: document.getElementById("btn-theme"),
  btnZoomIn: document.getElementById("btn-zoom-in"),
  btnZoomOut: document.getElementById("btn-zoom-out"),
  btnZoomReset: document.getElementById("btn-zoom-reset"),
};

const ctx = el.canvas.getContext("2d", { alpha: true });

/* --------------------------------------------------------------------------
   Viewport & HiDPI Canvas Sizing
   -------------------------------------------------------------------------- */

let vw = window.innerWidth;
let vh = window.innerHeight;
let dpr = Math.min(window.devicePixelRatio || 1, 2);
let baseScale = 1;

function resizeCanvas() {
  vw = window.innerWidth;
  vh = window.innerHeight;
  dpr = Math.min(window.devicePixelRatio || 1, 2);

  const pw = Math.max(1, Math.round(vw * dpr));
  const ph = Math.max(1, Math.round(vh * dpr));
  if (el.canvas.width !== pw || el.canvas.height !== ph) {
    el.canvas.width = pw;
    el.canvas.height = ph;
  }

  const isMobile = vw <= 720;
  const maxBoxH = isMobile ? Math.min(vh * 0.68, 640) : Math.min(vh * 0.78, 820);
  const maxBoxW = isMobile ? vw * 0.94 : vw * 0.9;
  baseScale = Math.min(maxBoxH / LOGICAL_H, maxBoxW / LOGICAL_W);

  applyZoomClamp();
  requestRender();
}

window.addEventListener("resize", resizeCanvas);

/* --------------------------------------------------------------------------
   Dual-Tinted Radiographic Film Atlas (Light Carbon & Dark Luminous Bone)
   -------------------------------------------------------------------------- */

let atlasMeta = null;
let atlasLightCanvas = null;
let atlasDarkCanvas = null;

async function buildTintedAtlas(sourceImg, rgb) {
  const c = document.createElement("canvas");
  c.width = sourceImg.naturalWidth || sourceImg.width;
  c.height = sourceImg.naturalHeight || sourceImg.height;
  const cctx = c.getContext("2d", { willReadFrequently: true });
  cctx.drawImage(sourceImg, 0, 0);
  const imgData = cctx.getImageData(0, 0, c.width, c.height);
  const d = imgData.data;
  const [r, g, b] = rgb;
  for (let i = 0; i < d.length; i += 4) {
    const lum = d[i]; // grayscale radiograph intensity 0..255
    d[i] = r;
    d[i + 1] = g;
    d[i + 2] = b;
    d[i + 3] = lum;
  }
  cctx.putImageData(imgData, 0, 0);
  if (typeof createImageBitmap === "function") {
    try {
      return await createImageBitmap(c);
    } catch {
      return c;
    }
  }
  return c;
}

function loadAtlasImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = url;
  });
}

/* --------------------------------------------------------------------------
   Dataset, Pre-Compiled Path2D Slots & Demand-Driven Render Loop
   -------------------------------------------------------------------------- */

let slots = [];
let baseLineAlpha = 0.09;
let baseXrayAlpha = 0.032;
let activeAlign = "height";

let alignAnimating = false;
let alignStart = -Infinity;

let revealActive = false;
let revealOrigin = -Infinity;

const visibleLayers = {
  skeleton: true,
  lungs: true,
  xray: false,
  body: false,
  ribs: false,
  heart: false,
};

const layerTweens = {
  skeleton: { cur: 1, from: 1, to: 1, start: -Infinity, active: false },
  lungs: { cur: 1, from: 1, to: 1, start: -Infinity, active: false },
  xray: { cur: 0, from: 0, to: 0, start: -Infinity, active: false },
  body: { cur: 0, from: 0, to: 0, start: -Infinity, active: false },
  ribs: { cur: 0, from: 0, to: 0, start: -Infinity, active: false },
  heart: { cur: 0, from: 0, to: 0, start: -Infinity, active: false },
};

let rafId = null;

function shuffleCopy(arr) {
  const copy = [...arr];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

function getAlignTransform(item, mode) {
  if (mode === "height" || !item.al || !item.al[mode]) {
    return [0, 0, 1];
  }
  return item.al[mode];
}

function targetLineOpacity(count) {
  return Number(Math.max(0.042, Math.min(0.18, 8.6 / Math.max(count, 24))).toFixed(4));
}

function targetXrayOpacity(count) {
  return Number(Math.max(0.012, Math.min(0.09, 2.55 / Math.max(count, 20))).toFixed(4));
}

function compileSlots(items) {
  const shuffled = shuffleCopy(items);
  const count = shuffled.length;
  baseLineAlpha = targetLineOpacity(count);
  baseXrayAlpha = targetXrayOpacity(count);

  const now = performance.now();
  revealOrigin = now;
  revealActive = true;

  const staggerStep = count > 1 ? REVEAL_SPAN_MS / (count - 1) : 0;

  slots = shuffled.map((item, idx) => {
    const [tx, ty, s] = getAlignTransform(item, activeAlign);
    return {
      item,
      bodyPath: item.b ? new Path2D(item.b) : null,
      skeletonPath: item.sk ? new Path2D(item.sk) : null,
      ribsPath: item.r ? new Path2D(item.r) : null,
      heartPath: item.h ? new Path2D(item.h) : null,
      lungsPath: item.lu ? new Path2D(item.lu) : null,
      atlasRect: item.ar || null, // [sx, sy, sw, sh, dx, dy, dw, dh]
      curTx: tx,
      curTy: ty,
      curS: s,
      fromTx: tx,
      fromTy: ty,
      fromS: s,
      toTx: tx,
      toTy: ty,
      toS: s,
      revealDelay: idx * staggerStep,
      fade: 0,
      _a: 1,
      _e: 0,
      _f: 0,
      _lw: 0.5,
    };
  });

  el.canvas.dataset.count = String(count);
  el.canvas.dataset.align = activeAlign;
  requestRender();
}

function requestRender() {
  if (rafId === null) {
    rafId = requestAnimationFrame(renderFrame);
  }
}

function renderFrame(now) {
  rafId = null;
  const t0 = performance.now();
  let needsMore = false;

  // 1. Theme transition
  if (themeTween.active) {
    const rawT = clamp01((now - themeTween.start) / THEME_FADE_MS);
    themeTween.cur = lerp(themeTween.from, themeTween.to, easeOutCubic(rawT));
    if (rawT < 1) {
      needsMore = true;
    } else {
      themeTween.cur = themeTween.to;
      themeTween.active = false;
    }
  }

  // 2. Zoom & pan transition
  if (zoomTween.active) {
    const rawT = clamp01((now - zoomTween.start) / ZOOM_TWEEN_MS);
    const e = easeOutCubic(rawT);
    curZoom = lerp(zoomTween.fromZoom, zoom, e);
    curPanX = lerp(zoomTween.fromPanX, panX, e);
    curPanY = lerp(zoomTween.fromPanY, panY, e);
    if (rawT < 1) {
      needsMore = true;
    } else {
      curZoom = zoom;
      curPanX = panX;
      curPanY = panY;
      zoomTween.active = false;
    }
  }

  // 3. Layer visibility fades
  for (let i = 0; i < LAYER_KEYS.length; i++) {
    const lt = layerTweens[LAYER_KEYS[i]];
    if (lt.active) {
      const rawT = clamp01((now - lt.start) / LAYER_FADE_MS);
      lt.cur = lerp(lt.from, lt.to, easeOutCubic(rawT));
      if (rawT < 1) {
        needsMore = true;
      } else {
        lt.cur = lt.to;
        lt.active = false;
      }
    }
  }

  // 4. Retargetable alignment transition (800ms easeInOutCubic)
  if (alignAnimating) {
    const rawT = clamp01((now - alignStart) / TRANSITION_MS);
    const e = easeInOutCubic(rawT);
    for (let i = 0; i < slots.length; i++) {
      const slot = slots[i];
      slot.curTx = lerp(slot.fromTx, slot.toTx, e);
      slot.curTy = lerp(slot.fromTy, slot.toTy, e);
      slot.curS = lerp(slot.fromS, slot.toS, e);
    }
    if (rawT < 1) {
      needsMore = true;
    } else {
      alignAnimating = false;
    }
  }

  // 5. Progressive initial reveal
  if (revealActive) {
    let stillRevealing = false;
    for (let i = 0; i < slots.length; i++) {
      const slot = slots[i];
      const elapsed = now - revealOrigin - slot.revealDelay;
      if (elapsed <= 0) {
        slot.fade = 0;
        stillRevealing = true;
      } else if (elapsed < REVEAL_FADE_MS) {
        slot.fade = easeOutCubic(elapsed / REVEAL_FADE_MS);
        stillRevealing = true;
      } else {
        slot.fade = 1;
      }
    }
    revealActive = stillRevealing;
    if (stillRevealing) needsMore = true;
  }

  // 6. Clear canvas & compute per-slot transforms
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1;
  ctx.clearRect(0, 0, el.canvas.width, el.canvas.height);

  if (slots.length > 0) {
    const tm = themeTween.cur;
    const r = Math.round(lerp(LIGHT_INK[0], DARK_INK[0], tm));
    const g = Math.round(lerp(LIGHT_INK[1], DARK_INK[1], tm));
    const b = Math.round(lerp(LIGHT_INK[2], DARK_INK[2], tm));
    ctx.strokeStyle = `rgb(${r},${g},${b})`;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    const viewScale = baseScale * curZoom;
    const originX = vw * 0.5 + curPanX - LOGICAL_CX * viewScale;
    const originY = vh * 0.478 + curPanY - LOGICAL_CY * viewScale;
    const viewScaleDpr = viewScale * dpr;

    for (let i = 0; i < slots.length; i++) {
      const slot = slots[i];
      const totalScale = viewScale * slot.curS;
      slot._a = viewScaleDpr * slot.curS;
      slot._e = (originX + slot.curTx * viewScale) * dpr;
      slot._f = (originY + slot.curTy * viewScale) * dpr;
      slot._lw = STROKE_PX / totalScale;
    }

    // 6a. Real Beer-Lambert X-Ray Film Layer (behind crisp hairlines)
    const xrayVis = layerTweens.xray.cur;
    if (xrayVis > 0.001 && atlasLightCanvas && atlasDarkCanvas) {
      drawXrayPass(xrayVis, tm);
    }

    // 6b. 0.5px Anatomical Hairline Vector Layers
    ctx.globalCompositeOperation = "source-over";
    drawLayerPass("bodyPath", baseLineAlpha * LAYER_WEIGHTS.body * layerTweens.body.cur);
    drawLayerPass("lungsPath", baseLineAlpha * LAYER_WEIGHTS.lungs * layerTweens.lungs.cur);
    drawLayerPass("ribsPath", baseLineAlpha * LAYER_WEIGHTS.ribs * layerTweens.ribs.cur);
    drawLayerPass("skeletonPath", baseLineAlpha * LAYER_WEIGHTS.skeleton * layerTweens.skeleton.cur);
    drawLayerPass("heartPath", baseLineAlpha * LAYER_WEIGHTS.heart * layerTweens.heart.cur);
  }

  const renderMs = performance.now() - t0;
  el.canvas.dataset.renderMs = renderMs.toFixed(1);

  if (needsMore) {
    rafId = requestAnimationFrame(renderFrame);
  }
}

function drawXrayPass(xrayVis, themeMix) {
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "medium";

  // Dark mode: additive luminous radiograph; Light mode: archival carbon-density wash
  const darkWeight = themeMix;
  const lightWeight = 1 - themeMix;

  if (darkWeight > 0.01) {
    ctx.globalCompositeOperation = "lighter";
    const alpha = baseXrayAlpha * xrayVis * darkWeight * 0.6;
    drawAtlasSlots(atlasDarkCanvas, alpha);
  }
  if (lightWeight > 0.01) {
    ctx.globalCompositeOperation = "source-over";
    const alpha = baseXrayAlpha * xrayVis * lightWeight * 0.85;
    drawAtlasSlots(atlasLightCanvas, alpha);
  }
  ctx.globalCompositeOperation = "source-over";
}

function drawAtlasSlots(atlasCanvas, layerAlpha) {
  if (layerAlpha <= 0.0004) return;
  if (!revealActive) {
    ctx.globalAlpha = layerAlpha;
    for (let i = 0; i < slots.length; i++) {
      const slot = slots[i];
      const ar = slot.atlasRect;
      if (!ar) continue;
      ctx.setTransform(slot._a, 0, 0, slot._a, slot._e, slot._f);
      ctx.drawImage(atlasCanvas, ar[0], ar[1], ar[2], ar[3], ar[4], ar[5], ar[6], ar[7]);
    }
    return;
  }

  for (let i = 0; i < slots.length; i++) {
    const slot = slots[i];
    if (slot.fade <= 0.001) continue;
    const ar = slot.atlasRect;
    if (!ar) continue;
    ctx.globalAlpha = layerAlpha * slot.fade;
    ctx.setTransform(slot._a, 0, 0, slot._a, slot._e, slot._f);
    ctx.drawImage(atlasCanvas, ar[0], ar[1], ar[2], ar[3], ar[4], ar[5], ar[6], ar[7]);
  }
}

function drawLayerPass(pathProp, layerAlpha) {
  if (layerAlpha <= 0.0005) return;

  if (!revealActive) {
    ctx.globalAlpha = layerAlpha;
    for (let i = 0; i < slots.length; i++) {
      const slot = slots[i];
      const path = slot[pathProp];
      if (!path) continue;
      ctx.setTransform(slot._a, 0, 0, slot._a, slot._e, slot._f);
      ctx.lineWidth = slot._lw;
      ctx.stroke(path);
    }
    return;
  }

  for (let i = 0; i < slots.length; i++) {
    const slot = slots[i];
    if (slot.fade <= 0.001) continue;
    const path = slot[pathProp];
    if (!path) continue;
    ctx.globalAlpha = layerAlpha * slot.fade;
    ctx.setTransform(slot._a, 0, 0, slot._a, slot._e, slot._f);
    ctx.lineWidth = slot._lw;
    ctx.stroke(path);
  }
}

/* --------------------------------------------------------------------------
   Smooth Retargetable Alignment Transition
   -------------------------------------------------------------------------- */

function updateAlignButtonsUi() {
  if (!el.alignControls) return;
  el.alignControls.querySelectorAll("[data-align]").forEach((btn) => {
    const active = btn.dataset.align === activeAlign;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
}

function transitionToAlignment(mode) {
  if (!ALIGN_MODES.includes(mode) || mode === activeAlign) return;
  activeAlign = mode;
  el.canvas.dataset.align = mode;
  updateAlignButtonsUi();

  const now = performance.now();
  for (let i = 0; i < slots.length; i++) {
    const slot = slots[i];
    const [tx, ty, s] = getAlignTransform(slot.item, mode);
    slot.fromTx = slot.curTx;
    slot.fromTy = slot.curTy;
    slot.fromS = slot.curS;
    slot.toTx = tx;
    slot.toTy = ty;
    slot.toS = s;
  }
  alignStart = now;
  alignAnimating = true;
  requestRender();
}

/* --------------------------------------------------------------------------
   Element Visibility Toggles
   -------------------------------------------------------------------------- */

function updateLayerButtonsUi() {
  if (!el.layerControls) return;
  el.layerControls.querySelectorAll("[data-layer]").forEach((btn) => {
    const key = btn.dataset.layer;
    const isOn = Boolean(visibleLayers[key]);
    btn.classList.toggle("is-on", isOn);
    btn.setAttribute("aria-pressed", String(isOn));
  });
}

function toggleLayerElement(key) {
  if (!(key in visibleLayers)) return;
  visibleLayers[key] = !visibleLayers[key];
  const lt = layerTweens[key];
  lt.from = lt.cur;
  lt.to = visibleLayers[key] ? 1 : 0;
  lt.start = performance.now();
  lt.active = true;
  updateLayerButtonsUi();
  requestRender();
}

/* --------------------------------------------------------------------------
   Zoom & Pan (Mouse Wheel, Pinch, Drag, Keyboard)
   -------------------------------------------------------------------------- */

const MIN_ZOOM = 0.5;
const MAX_ZOOM = 6.0;
const ZOOM_STEP = 1.25;

let zoom = 1;
let panX = 0;
let panY = 0;
let curZoom = 1;
let curPanX = 0;
let curPanY = 0;

const zoomTween = {
  active: false,
  start: -Infinity,
  fromZoom: 1,
  fromPanX: 0,
  fromPanY: 0,
};

const activePointers = new Map();
let dragState = null;
let pinchState = null;

function clampZoom(z) {
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, z));
}

function clampPan(x, y, z) {
  if (z <= 1) return { x: 0, y: 0 };
  const maxX = vw * 0.48 * (z - 1);
  const maxY = vh * 0.48 * (z - 1);
  return {
    x: Math.min(maxX, Math.max(-maxX, x)),
    y: Math.min(maxY, Math.max(-maxY, y)),
  };
}

function applyZoomClamp() {
  const clamped = clampPan(panX, panY, zoom);
  panX = clamped.x;
  panY = clamped.y;
  if (!zoomTween.active) {
    curPanX = panX;
    curPanY = panY;
  }
}

function updateZoomUi() {
  el.surface.classList.toggle("is-zoomed", zoom > 1.01);
  if (el.btnZoomReset) {
    el.btnZoomReset.textContent = `${Math.round(zoom * 100)}%`;
  }
}

function commitView(immediate) {
  const clamped = clampPan(panX, panY, zoom);
  panX = clamped.x;
  panY = clamped.y;

  if (immediate) {
    zoomTween.active = false;
    curZoom = zoom;
    curPanX = panX;
    curPanY = panY;
  } else {
    zoomTween.fromZoom = curZoom;
    zoomTween.fromPanX = curPanX;
    zoomTween.fromPanY = curPanY;
    zoomTween.start = performance.now();
    zoomTween.active = true;
  }

  updateZoomUi();
  requestRender();
}

function zoomAt(nextZoom, clientX = null, clientY = null, immediate = false) {
  const clamped = clampZoom(nextZoom);
  if (clamped === zoom) return;

  if (clientX !== null && clientY !== null) {
    const rect = el.surface.getBoundingClientRect();
    const mx = clientX - (rect.left + rect.width / 2);
    const my = clientY - (rect.top + rect.height / 2);
    const ratio = clamped / zoom;
    panX = mx - (mx - panX) * ratio;
    panY = my - (my - panY) * ratio;
  } else {
    const ratio = clamped / zoom;
    panX *= ratio;
    panY *= ratio;
  }

  zoom = clamped;
  commitView(immediate);
}

function resetZoom() {
  zoom = 1;
  panX = 0;
  panY = 0;
  commitView(false);
}

el.surface.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    const sensitivity = e.ctrlKey ? 0.01 : 0.0022;
    const factor = Math.exp(-e.deltaY * sensitivity);
    zoomAt(zoom * factor, e.clientX, e.clientY, true);
  },
  { passive: false }
);

el.surface.addEventListener("pointerdown", (e) => {
  if (e.button !== 0 && e.pointerType === "mouse") return;
  activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

  if (activePointers.size === 2) {
    const pts = Array.from(activePointers.values());
    const dx = pts[0].x - pts[1].x;
    const dy = pts[0].y - pts[1].y;
    pinchState = {
      startDist: Math.hypot(dx, dy) || 1,
      startZoom: zoom,
    };
    dragState = null;
    el.surface.classList.add("is-panning");
    return;
  }

  if (zoom > 1.01) {
    dragState = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      startPanX: panX,
      startPanY: panY,
      moved: false,
    };
  }
});

el.surface.addEventListener("pointermove", (e) => {
  if (!activePointers.has(e.pointerId)) return;
  activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

  if (pinchState && activePointers.size === 2) {
    const pts = Array.from(activePointers.values());
    const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y) || 1;
    const midX = (pts[0].x + pts[1].x) / 2;
    const midY = (pts[0].y + pts[1].y) / 2;
    zoomAt(pinchState.startZoom * (dist / pinchState.startDist), midX, midY, true);
    return;
  }

  if (dragState && dragState.pointerId === e.pointerId) {
    const dx = e.clientX - dragState.startX;
    const dy = e.clientY - dragState.startY;
    if (!dragState.moved && Math.hypot(dx, dy) > 5) {
      dragState.moved = true;
      el.surface.classList.add("is-panning");
      try {
        el.surface.setPointerCapture(e.pointerId);
      } catch {
        // Ignore capture failures
      }
    }
    if (dragState.moved) {
      panX = dragState.startPanX + dx;
      panY = dragState.startPanY + dy;
      commitView(true);
    }
  }
});

function endPointer(e) {
  activePointers.delete(e.pointerId);
  if (activePointers.size < 2) pinchState = null;
  if (dragState && dragState.pointerId === e.pointerId) {
    dragState = null;
  }
  if (activePointers.size === 0) {
    el.surface.classList.remove("is-panning");
  }
}

el.surface.addEventListener("pointerup", endPointer);
el.surface.addEventListener("pointercancel", endPointer);

window.addEventListener("keydown", (e) => {
  if (e.code === "Escape") {
    if (zoom !== 1 || panX !== 0 || panY !== 0) {
      resetZoom();
    }
  } else if (e.key === "+" || e.key === "=") {
    e.preventDefault();
    zoomAt(zoom * ZOOM_STEP, null, null, false);
  } else if (e.key === "-" || e.key === "_") {
    e.preventDefault();
    zoomAt(zoom / ZOOM_STEP, null, null, false);
  } else if (e.key === "0") {
    e.preventDefault();
    resetZoom();
  } else if (e.key === "d" || e.key === "D") {
    toggleDarkMode();
  } else if (e.key >= "1" && e.key <= "6") {
    transitionToAlignment(ALIGN_MODES[Number(e.key) - 1]);
  }
});

/* --------------------------------------------------------------------------
   Light & Dark Modes (defaults to Dark radiographic lightbox mode)
   -------------------------------------------------------------------------- */

let isDarkMode = true;
try {
  const saved = localStorage.getItem("palimpsest-04-theme");
  if (saved === "dark" || saved === "light") {
    isDarkMode = saved === "dark";
  }
} catch {
  isDarkMode = true;
}

const themeTween = {
  cur: isDarkMode ? 1 : 0,
  from: isDarkMode ? 1 : 0,
  to: isDarkMode ? 1 : 0,
  start: -Infinity,
  active: false,
};

function applyDarkMode(animate = false) {
  document.body.classList.toggle("is-dark", isDarkMode);
  if (el.btnTheme) {
    el.btnTheme.classList.toggle("is-dark", isDarkMode);
    el.btnTheme.setAttribute("aria-pressed", String(isDarkMode));
    el.btnTheme.setAttribute(
      "aria-label",
      isDarkMode ? "Dark mode. Switch to light mode." : "Light mode. Switch to dark mode."
    );
    el.btnTheme.title = isDarkMode
      ? "Dark mode — click for light"
      : "Light mode — click for dark";
  }

  const target = isDarkMode ? 1 : 0;
  if (animate) {
    themeTween.from = themeTween.cur;
    themeTween.to = target;
    themeTween.start = performance.now();
    themeTween.active = true;
  } else {
    themeTween.cur = target;
    themeTween.from = target;
    themeTween.to = target;
    themeTween.active = false;
  }
  requestRender();
}

function toggleDarkMode() {
  isDarkMode = !isDarkMode;
  try {
    localStorage.setItem("palimpsest-04-theme", isDarkMode ? "dark" : "light");
  } catch {
    // Ignore storage failures
  }
  applyDarkMode(true);
}

applyDarkMode(false);

/* --------------------------------------------------------------------------
   Control Bindings & Initialization
   -------------------------------------------------------------------------- */

el.alignControls?.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-align]");
  if (!btn) return;
  e.stopPropagation();
  transitionToAlignment(btn.dataset.align);
});

el.layerControls?.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-layer]");
  if (!btn) return;
  e.stopPropagation();
  toggleLayerElement(btn.dataset.layer);
});

el.btnTheme?.addEventListener("click", (e) => {
  e.stopPropagation();
  toggleDarkMode();
});

el.btnZoomIn?.addEventListener("click", (e) => {
  e.stopPropagation();
  zoomAt(zoom * ZOOM_STEP, null, null, false);
});

el.btnZoomOut?.addEventListener("click", (e) => {
  e.stopPropagation();
  zoomAt(zoom / ZOOM_STEP, null, null, false);
});

el.btnZoomReset?.addEventListener("click", (e) => {
  e.stopPropagation();
  resetZoom();
});

async function init() {
  resizeCanvas();
  updateAlignButtonsUi();
  updateLayerButtonsUi();
  updateZoomUi();

  const res = await fetch("./data/bodies.json?v=8");
  const dataset = await res.json();
  const items = Array.isArray(dataset.items) ? dataset.items : [];
  atlasMeta = dataset.atlas || null;

  if (el.subtitle && dataset.subtitle) {
    el.subtitle.textContent = dataset.subtitle;
  }

  if (atlasMeta && atlasMeta.src) {
    try {
      const img = await loadAtlasImage(`./data/${atlasMeta.src}?v=8`);
      [atlasLightCanvas, atlasDarkCanvas] = await Promise.all([
        buildTintedAtlas(img, LIGHT_INK),
        buildTintedAtlas(img, DARK_INK),
      ]);
    } catch (err) {
      console.warn("Could not load radiograph atlas:", err);
    }
  }

  compileSlots(items);
}

init();
