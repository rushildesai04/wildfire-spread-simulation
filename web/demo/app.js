/* Wildfire Spread Benchmark + live simulator. Data: manifest.json + scenes/<id>/ from
   scripts/build_demo.py. No build step; MapLibre GL 4.7.1 from unpkg (pinned).
   Files: sim.js (OUR model's engine, parity-tested against Python), gl-field.js (smooth GPU
   rendering of fields), app.js (UI/state). Previous PNG-overlay version: .archive/. */
"use strict";

const FAMILY_COLOR = { baseline: "#9aa5b1", physics: "#ff9f1c", learned: "#8c9bff", hybrid: "#2ec4b6" };
const OURS_COLOR = "#ff5a36";
const NEW_MODELS = ["buffer_tuned", "wind_buffer", "front_logistic", "front_logistic_phys"];
const METRIC_HINT = {
  new_iou: "IoU over cells not burning at as-of: spread skill, persistence scores 0.",
  far_iou: "IoU over new cells > 500 m from the current fire: needs real spread, not footprint-size matching.",
  iou: "IoU over every target cell, including cells that keep burning.",
};
const STEP_MS = 2600;
const BASEMAPS = {
  sat: { tiles: ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"],
         attribution: "Imagery © Esri, Maxar, Earthstar Geographics", maxzoom: 19 },
  dark: { tiles: ["https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"],
          attribution: "Basemap © Esri, HERE, Garmin, © OpenStreetMap contributors", maxzoom: 16 },
  topo: { tiles: ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}"],
          attribution: "Basemap © Esri, HERE, Garmin, USGS, © OpenStreetMap contributors", maxzoom: 19 },
};
// raster image overlays (scene PNGs), bottom -> top
const IMAGES = [
  { id: "truecolor", label: "Sentinel-2 true colour (60 m, as-of)", on: false, opacity: 0.85 },
  { id: "swir", label: "Sentinel-2 SWIR false colour (60 m)", on: false, opacity: 0.7 },
  { id: "fuels", label: "Vegetation / fuels (LANDFIRE FBFM40)", on: false, opacity: 0.55 },
];
const TOGGLES = [
  { id: "hillshade", label: "Terrain shading (DEM)", on: true },
  { id: "field", label: "Forecast / simulation layer", on: true },
  { id: "observed", label: "Observed next-24 h outline", on: true },
  { id: "current", label: "Fire at as-of (perimeter)", on: true },
  { id: "wind", label: "Wind particles", on: true },
  { id: "iso", label: "Simulation isochrones (6 h)", on: true },
];

const S = {
  manifest: null, split: "fire", fire: null, sceneIdx: 0, model: null, view: "prob", mode: "bench",
  metric: "new_iou", playing: false, timer: null,
  on: Object.fromEntries([...IMAGES, ...TOGGLES].map((o) => [o.id, o.on])),
  opacity: Object.fromEntries(IMAGES.map((o) => [o.id, o.opacity])),
  sim: { ca: null, running: false, clock: 0, speed: 3, windMode: "forecast", windSpeed: 6, windFrom: 225,
         rosMult: 1, igniteOnClick: true, dirty: true, wind: [], sceneId: null, display: null },
};
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const base = (m) => m.replace(/-(fire|year)$/, "");
const fmt = (v, d = 3) => (v == null || Number.isNaN(v) ? "–" : v.toFixed(d));
const isOurs = (m) => base(m || "").startsWith("ours_ca"); // ours_ca (v1) or ours_ca_v2
const isNew = (m) => NEW_MODELS.includes(base(m));
const colorOf = (m) => (isOurs(m) ? OURS_COLOR : FAMILY_COLOR[S.manifest.families[m]] || "#999");
const label = (m) => (isOurs(m) ? "OURS · learned spread CA" : base(m));
const badge = (m) => (isOurs(m) ? '<em class="ours">OURS</em>' : isNew(m) ? '<em class="new">NEW</em>' : "");
const scene = () => S.fire.scenes[S.sceneIdx];

let map, field;
const imgCache = new Map();
function loadImage(url) {
  if (!imgCache.has(url)) {
    imgCache.set(url, new Promise((res, rej) => {
      const im = new Image();
      im.onload = () => res(im);
      im.onerror = () => rej(new Error(`image ${url}`));
      im.src = url;
    }));
  }
  return imgCache.get(url);
}
const sceneUrl = (sc, name, ext = "png") => `scenes/${encodeURIComponent(sc.scene_id)}/${name}.${ext}`;

// ------------------------------------------------------------------ bootstrap
async function main() {
  const res = await fetch("manifest.json");
  if (!res.ok) throw new Error(`manifest.json: HTTP ${res.status}`);
  S.manifest = await res.json();
  $("#ref-name").textContent = base(S.manifest.reference_model);
  initMap();
  bindUI();
  map.on("load", () => {
    field = new FieldLayer();
    map.addLayer(field);
    selectSplit("fire", true);
    $("#loader").classList.add("hide");
    requestAnimationFrame(animate);
  });
}

function initMap() {
  const b = BASEMAPS.sat;
  map = new maplibregl.Map({
    container: "map",
    style: {
      version: 8,
      sources: {
        basemap: { type: "raster", tiles: b.tiles, tileSize: 256, attribution: b.attribution, maxzoom: b.maxzoom },
        dem: { type: "raster-dem", encoding: "terrarium", tileSize: 256, maxzoom: 15,
               tiles: ["https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"],
               attribution: "Terrain: Mapzen / AWS Open Data" },
      },
      layers: [
        { id: "bg", type: "background", paint: { "background-color": "#07090d" } },
        { id: "basemap", type: "raster", source: "basemap", paint: { "raster-saturation": -0.25, "raster-brightness-max": 0.85 } },
        { id: "hillshade", type: "hillshade", source: "dem",
          paint: { "hillshade-exaggeration": 0.45, "hillshade-shadow-color": "#000000", "hillshade-highlight-color": "#ffffff",
                   "hillshade-accent-color": "#000000" } },
      ],
    },
    center: [-120.5, 38.5], zoom: 5.4, maxZoom: 16.5, attributionControl: { compact: true },
  });
  map.addControl(new maplibregl.NavigationControl({ showCompass: true }), "bottom-right");
  map.addControl(new maplibregl.ScaleControl({ unit: "metric" }), "bottom-left");
  map.on("click", onMapClick);
}

function setBasemap(key) {
  const b = BASEMAPS[key];
  map.removeLayer("basemap");
  map.removeSource("basemap");
  map.addSource("basemap", { type: "raster", tiles: b.tiles, tileSize: 256, attribution: b.attribution, maxzoom: b.maxzoom });
  map.addLayer({ id: "basemap", type: "raster", source: "basemap",
    paint: key === "sat" ? { "raster-saturation": -0.25, "raster-brightness-max": 0.85 } : {} }, "hillshade");
}

// ------------------------------------------------------------------ selection
const testFires = () => S.manifest.fires.filter((f) => f.splits.includes(S.split));
const ours = () => (S.manifest.ours || {})[S.split];

function selectSplit(split, first = false) {
  S.split = split;
  $$("#split-seg button").forEach((b) => b.classList.toggle("on", b.dataset.split === split));
  const info = S.manifest.split_info[split];
  $("#split-note").textContent =
    `Train ${info.train_fires} fires / ${info.train_scenes} scenes · test ${info.test_fires} fires / ${info.test_scenes} scenes · 20 km spatial buffer`;
  const board = S.manifest.leaderboard[split] || [];
  const want = S.model ? base(S.model) : "ours_ca";
  S.model = (board.find((r) => base(r.model) === want) || board.find((r) => isOurs(r.model)) || board[0] || {}).model || null;
  renderFires();
  renderBoard();
  renderOursCard();
  const fires = testFires();
  const keep = fires.find((f) => S.fire && f.fire_id === S.fire.fire_id);
  selectFire(keep || fires[0], first || !keep);
}

function selectFire(fire, fly = true) {
  if (!fire) return;
  S.fire = fire;
  $$("#fires li").forEach((li) => li.classList.toggle("on", li.dataset.id === fire.fire_id));
  const idx = fire.scenes.findIndex((s) => s.metrics[S.split] && s.current_km2 > 0);
  renderTicks();
  selectScene(Math.max(0, idx));
  if (fly) flyToScene(scene());
}

function selectScene(i) {
  const sc = S.fire.scenes[i];
  if (!sc) return;
  S.sceneIdx = i;
  $$(".tick").forEach((t, j) => {
    t.classList.toggle("on", j === i);
    t.style.setProperty("--dur", `${STEP_MS}ms`);
    t.classList.toggle("playing-off", j === i && !S.playing);
    if (j === i) { const f = $(".fill", t); f.style.animation = "none"; void f.offsetWidth; f.style.animation = ""; }
  });
  $("#tl-date").textContent = new Date(sc.as_of).toISOString().slice(0, 16).replace("T", " ") + " UTC";
  $("#tl-meta").textContent =
    `${S.fire.fire_id} · scene ${i + 1}/${S.fire.scenes.length} · burning ${sc.current_km2} km² → observed ${sc.observed_km2} km²` +
    (sc.metrics[S.split] ? "" : " · not scored (nothing burning at as-of)");
  renderChips();
  loadSceneLayers(sc);
  renderScenePanel();
  windParticles.reset(sc);
  if (S.mode === "sim") loadSim(sc, true);
}

function selectModel(m) {
  S.model = m;
  renderChips();
  renderBoard();
  renderScenePanel();
  if (S.mode === "bench") loadField(scene());
}

// ------------------------------------------------------------------ layers
async function loadSceneLayers(sc) {
  for (const o of IMAGES) {
    if (!sc.layers.includes(o.id)) continue;
    const src = map.getSource(`src-${o.id}`);
    if (src) { src.updateImage({ url: sceneUrl(sc, o.id), coordinates: sc.corners }); continue; }
    // created lazily with a real URL (a placeholder image gets aborted mid-load and logs errors)
    map.addSource(`src-${o.id}`, { type: "image", url: sceneUrl(sc, o.id), coordinates: sc.corners });
    map.addLayer({ id: `lyr-${o.id}`, type: "raster", source: `src-${o.id}`,
      paint: { "raster-opacity": 0, "raster-resampling": o.id === "fuels" ? "nearest" : "linear", "raster-fade-duration": 300 } },
      "field");
  }
  field.setQuad(sc.corners);
  const [obs, cur] = await Promise.all([
    loadImage(sceneUrl(sc, "mask_observed")),
    loadImage(sceneUrl(sc, "mask_current")).catch(() => null),
  ]);
  if (scene() !== sc) return;
  field.setImage("obs", obs);
  if (cur) field.setImage("cur", cur); else field.clear("cur");
  if (S.mode === "bench") await loadField(sc);
  applyToggles();
}

async function loadField(sc) {
  const models = sc.models[S.split] || [];
  if (S.view !== "off" && S.model && models.includes(S.model)) {
    const img = await loadImage(sceneUrl(sc, `prob_${S.model}`));
    if (scene() !== sc || S.mode !== "bench") return;
    field.setImage("field", img);
    field.u.thr = ((sc.thresholds || {})[S.split] || {})[S.model] ?? 0.5;
  }
  applyToggles();
}

function applyToggles() {
  if (!field) return;
  const sc = scene();
  for (const o of IMAGES) {
    if (!map.getLayer(`lyr-${o.id}`)) continue;
    map.setPaintProperty(`lyr-${o.id}`, "raster-opacity", sc && sc.layers.includes(o.id) && S.on[o.id] ? S.opacity[o.id] : 0);
  }
  map.setLayoutProperty("hillshade", "visibility", S.on.hillshade ? "visible" : "none");
  const benchField = S.view !== "off" && S.model && (sc.models[S.split] || []).includes(S.model);
  const showField = S.on.field && (S.mode === "sim" ? !!S.sim.ca : benchField);
  if (!showField) field.u.mode = 3; // outlines only
  else if (S.mode === "sim") field.u.mode = 2;
  else field.u.mode = S.view === "err" ? 1 : 0;
  field.u.showObs = S.on.observed ? 1 : 0;
  field.u.showCur = S.on.current && S.mode === "bench" ? 1 : 0;
  field.u.iso = S.on.iso ? 1 : 0;
  field.visible = showField || S.on.observed || field.u.showCur > 0;
  field.animate = S.mode === "sim" || field.u.showCur > 0;
  map.triggerRepaint();
}

function flyToScene(sc) {
  const lons = sc.corners.map((c) => c[0]), lats = sc.corners.map((c) => c[1]);
  map.fitBounds([[Math.min(...lons), Math.min(...lats)], [Math.max(...lons), Math.max(...lats)]], {
    padding: { top: 60, bottom: 170, left: 340, right: 420 }, duration: 2200, essential: true,
  });
}

// ------------------------------------------------------------------ live simulation (OUR model)
const simCache = new Map();
async function fetchSim(sc) {
  const meta = (sc.sim || {})[S.split];
  if (!meta) return null;
  const key = `${sc.scene_id}|${S.split}`;
  if (!simCache.has(key)) {
    simCache.set(key, fetch(sceneUrl(sc, meta.file.replace(/\.bin$/, ""), "bin")).then((r) => {
      if (!r.ok) throw new Error(`${meta.file}: HTTP ${r.status}`);
      return r.arrayBuffer();
    }));
  }
  const buf = await simCache.get(key);
  const [h, w] = sc.shape, n = h * w;
  if (buf.byteLength !== 7 * n) throw new Error(`${meta.file}: ${buf.byteLength} bytes, expected ${7 * n}`);
  const i16 = new Int16Array(buf, 0, 3 * n);
  const b0 = new Uint8Array(buf, 6 * n, n);
  const a = new Float32Array(n), se = new Float32Array(n), sn = new Float32Array(n);
  for (let i = 0; i < n; i++) { a[i] = i16[i] / meta.scale_a; se[i] = i16[n + i] / meta.scale_s; sn[i] = i16[2 * n + i] / meta.scale_s; }
  return { h, w, a, se, sn, b0, wind: meta.wind, growth: meta.growth || [0, 0] };
}

async function loadSim(sc, fromFire) {
  const o = ours();
  const d = o && (await fetchSim(sc).catch((e) => { console.error(e); return null; }));
  if (scene() !== sc || S.mode !== "sim") return;
  if (!d) { S.sim.ca = null; setSimStatus("Our model has no simulator inputs for this split"); applyToggles(); return; }
  const ca = new SpreadCAEngine.SpreadCA({ h: d.h, w: d.w, res: sc.resolution_m, a: d.a, se: d.se, sn: d.sn,
    params: o.params, growth: d.growth });
  ca.aOffset = Math.log(S.sim.rosMult);
  ca.reset(fromFire ? d.b0 : null);
  Object.assign(S.sim, { ca, clock: 0, wind: d.wind, dirty: true, sceneId: sc.scene_id, display: new Float32Array(d.h * d.w) });
  field.u.thr = o.decision_threshold;
  applyToggles();
  uploadSim();
  renderSimClock();
}

function simWind(k) {
  if (S.sim.windMode === "forecast" && S.sim.wind.length) return S.sim.wind[Math.min(k, S.sim.wind.length - 1)];
  const fr = (S.sim.windFrom * Math.PI) / 180, s = S.sim.windSpeed;
  return [-s * Math.sin(fr), -s * Math.cos(fr)];
}

/** Arrival times -> display texture. Unburned cells next to the front get their predicted
 *  arrival, so the front interpolates smoothly between steps; the rest a far-future value. */
function uploadSim() {
  const { ca, display } = S.sim;
  if (!ca) return;
  ca.setWind(...simWind(ca.k));
  const { T, h, w, travel } = ca, far = ca.t + 48;
  const off = SpreadCAEngine.OFFSETS;
  for (let r = 0; r < h; r++) for (let c = 0; c < w; c++) {
    const i = r * w + c;
    if (T[i] !== Infinity) { display[i] = T[i]; continue; }
    let best = far;
    for (let d = 0; d < 8; d++) {
      const rr = r + off[d][0], cc = c + off[d][1];
      if (rr < 0 || cc < 0 || rr >= h || cc >= w) continue;
      const tj = T[rr * w + cc];
      if (tj !== Infinity) best = Math.min(best, tj + travel[d][i]);
    }
    display[i] = best;
  }
  field.setFloat("field", w, h, display);
  S.sim.dirty = false;
}

function simTick(dtReal) {
  const sim = S.sim;
  if (!sim.ca) return;
  if (sim.running) {
    sim.clock += dtReal * sim.speed;
    let steps = 0;
    while (sim.ca.t < sim.clock + sim.ca.params.dt_h && steps < 40) {
      sim.ca.step(...simWind(sim.ca.k));
      steps++;
      sim.dirty = true;
    }
  }
  if (sim.dirty) uploadSim();
  field.u.now = sim.clock;
  renderSimClock();
}

let lastClockText = "";
function renderSimClock() {
  const sim = S.sim;
  if (!sim.ca) return;
  const hh = Math.floor(sim.clock), mm = Math.floor((sim.clock - hh) * 60);
  const text = `T+${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}`;
  if (text === lastClockText && !sim.dirty) return;
  lastClockText = text;
  $("#sim-clock").textContent = text;
  $("#sim-area").textContent = `${sim.ca.burnedKm2(sim.clock).toFixed(1)} km² burned`;
  const [u, v] = simWind(sim.ca.k);
  const to = (Math.atan2(u, v) * 180) / Math.PI;
  $("#sim-wind").textContent = `${Math.hypot(u, v).toFixed(1)} m/s from ${Math.round((to + 540) % 360)}°`;
  $("#sim-compass i").style.transform = `translate(-50%,-100%) rotate(${to}deg)`;
  $("#sim-horizon").classList.toggle("warn", sim.clock > 24);
}

function setSimStatus(t) { $("#sim-status").textContent = t; }

function onMapClick(e) {
  if (S.mode !== "sim" || !S.sim.ca) return;
  const sc = scene();
  const m = (c) => maplibregl.MercatorCoordinate.fromLngLat(c);
  const [tl, tr, , bl] = sc.corners.map(m), p = m([e.lngLat.lng, e.lngLat.lat]);
  const ex = [tr.x - tl.x, tr.y - tl.y], ey = [bl.x - tl.x, bl.y - tl.y], q = [p.x - tl.x, p.y - tl.y];
  const det = ex[0] * ey[1] - ex[1] * ey[0];
  const s = (q[0] * ey[1] - q[1] * ey[0]) / det, t = (ex[0] * q[1] - ex[1] * q[0]) / det;
  if (s < 0 || s > 1 || t < 0 || t > 1) { setSimStatus("Click inside the scene box to ignite"); return; }
  S.sim.ca.ignite(Math.floor(t * S.sim.ca.h), Math.floor(s * S.sim.ca.w), 1.6);
  S.sim.dirty = true;
  setSimStatus(`Ignition at ${e.lngLat.lat.toFixed(4)}, ${e.lngLat.lng.toFixed(4)} (T+${S.sim.clock.toFixed(1)} h)`);
  if (!S.sim.running) toggleSim(true);
}

function toggleSim(on = !S.sim.running) {
  S.sim.running = on && !!S.sim.ca;
  $("#sim-run").textContent = S.sim.running ? "❚❚ Pause" : "▶ Run";
  $("#play").textContent = S.sim.running ? "❚❚" : "▶";
}

function setMode(mode) {
  stop();
  S.mode = mode;
  $$("#mode-seg button").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
  document.body.classList.toggle("sim-mode", mode === "sim");
  const tab = mode === "sim" ? "sim" : "board";
  $$(".tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === tab));
  $$(".tab").forEach((t) => t.classList.toggle("on", t.id === `tab-${tab}`));
  if (mode === "sim") loadSim(scene(), true);
  else { toggleSim(false); S.sim.ca = null; loadField(scene()); }
  applyToggles();
}

// ------------------------------------------------------------------ rendering (panels)
function sparkline(values, w = 64, h = 22) {
  const max = Math.max(...values, 1e-6);
  const pts = values.map((v, i) => [(i / Math.max(values.length - 1, 1)) * w, h - 2 - (v / max) * (h - 4)]);
  const line = pts.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join("");
  return `<svg class="spark" width="${w}" height="${h}"><path class="area" d="${line}L${w},${h}L0,${h}Z"/><path d="${line}"/></svg>`;
}

function renderFires() {
  const ul = $("#fires");
  ul.innerHTML = "";
  for (const f of testFires()) {
    const li = document.createElement("li");
    li.dataset.id = f.fire_id;
    const scored = f.scenes.filter((s) => s.metrics[S.split]).length;
    li.innerHTML = `<span class="fid">${f.fire_id}</span>${sparkline(f.scenes.map((s) => s.observed_km2))}
      <span class="fmeta">${f.year} · ${f.region || "—"} · ${f.scenes.length} scenes (${scored} scored)</span>`;
    li.onclick = () => { stop(); selectFire(f); };
    ul.appendChild(li);
  }
}

function renderTicks() {
  const el = $("#ticks");
  el.innerHTML = "";
  S.fire.scenes.forEach((sc, i) => {
    const t = document.createElement("div");
    t.className = "tick" + (sc.metrics[S.split] ? "" : " unscored");
    const d = new Date(sc.as_of);
    t.innerHTML = `<div class="fill"></div><small>${String(d.getUTCMonth() + 1).padStart(2, "0")}-${String(d.getUTCDate()).padStart(2, "0")}</small>`;
    t.onclick = () => { stop(); selectScene(i); };
    el.appendChild(t);
  });
}

function renderChips() {
  const sc = S.fire && scene();
  const avail = new Set(sc ? sc.models[S.split] || [] : []);
  const order = (S.manifest.leaderboard[S.split] || []).map((r) => r.model).filter((m) => avail.has(m));
  order.sort((a, b) => isOurs(b) - isOurs(a));
  const el = $("#models");
  el.innerHTML = "";
  for (const m of order) {
    const b = document.createElement("button");
    b.className = "chip" + (m === S.model ? " on" : "") + (isOurs(m) ? " chip-ours" : "");
    b.style.color = colorOf(m);
    b.innerHTML = `<i class="dot" style="background:${colorOf(m)}"></i><span>${label(m)}</span>${isOurs(m) ? "" : badge(m)}`;
    b.title = `${S.manifest.families[m]} model`;
    b.onclick = () => { if (S.mode === "sim") setMode("bench"); selectModel(m); };
    el.appendChild(b);
  }
  const on = $(".chip.on", el);
  if (on) el.scrollTo({ left: on.offsetLeft - el.clientWidth / 2 + on.clientWidth / 2, behavior: "smooth" });
}

function renderBoard() {
  const rows = (S.manifest.leaderboard[S.split] || []).filter((r) => r[S.metric]);
  rows.sort((a, b) => (b[S.metric].mean ?? -1) - (a[S.metric].mean ?? -1));
  const max = Math.max(0.05, ...rows.map((r) => r[S.metric].ci_high ?? 0)) * 1.08;
  const ref = rows.find((r) => r.model === S.manifest.reference_model);
  const el = $("#board");
  const prev = new Map($$(".bar-row", el).map((n) => [n.dataset.model, n]));
  el.innerHTML = "";
  for (const r of rows) {
    const v = r[S.metric];
    const row = document.createElement("div");
    row.className = "bar-row" + (r.model === S.model ? " on" : "") + (isOurs(r.model) ? " ours-row" : "");
    row.dataset.model = r.model;
    const old = prev.get(r.model);
    const prevW = old ? $(".bar-fill", old).style.width : "0%";
    const dcls = v.diff == null ? "" : v.diff_ci_low > 0 ? "pos" : v.diff_ci_high < 0 ? "neg" : "";
    row.innerHTML = `
      <div class="bar-name"><i class="dot" style="background:${colorOf(r.model)}"></i>${isOurs(r.model) ? "ours_ca" : base(r.model)}${badge(r.model)}</div>
      <div class="bar-track">
        <div class="bar-fill" style="width:${prevW};background:${colorOf(r.model)}"></div>
        <div class="whisker"></div>
        ${ref ? `<div class="refline" style="left:${(100 * ref[S.metric].mean) / max}%"></div>` : ""}
      </div>
      <div class="bar-val">${fmt(v.mean)}</div>
      ${v.diff == null ? "" : `<div class="delta ${dcls}" title="paired difference vs reference, 95 % CI">Δ ${v.diff >= 0 ? "+" : ""}${fmt(v.diff)} [${fmt(v.diff_ci_low)}, ${fmt(v.diff_ci_high)}]</div>`}`;
    row.onclick = () => { if (S.mode === "sim") setMode("bench"); selectModel(r.model); };
    el.appendChild(row);
    requestAnimationFrame(() => requestAnimationFrame(() => {
      $(".bar-fill", row).style.width = `${(100 * (v.mean ?? 0)) / max}%`;
      const w = $(".whisker", row);
      w.style.left = `${(100 * (v.ci_low ?? 0)) / max}%`;
      w.style.width = `${(100 * ((v.ci_high ?? 0) - (v.ci_low ?? 0))) / max}%`;
    }));
  }
  $("#metric-hint").textContent = METRIC_HINT[S.metric];
}

function renderOursCard() {
  const o = ours();
  const el = $("#ours-card");
  if (!o) { el.innerHTML = '<p class="empty">Our model is not trained for this split yet.</p>'; return; }
  const c = o.coefficients || {};
  const per = Object.entries(c).filter(([k]) => k.startsWith("w.")).sort((a, b) => b[1] - a[1]);
  const sg = (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}`;
  el.innerHTML = `
    <p>Each 60 m cell gets a rate of spread <code>exp(bias + w·f)</code> from fuels, canopy, fuel moisture and
      Sentinel-2. Spread is faster in strong wind, downwind and upslope. Fire moves cell to cell as a minimum-travel-time
      front, trained end to end on ${o.fit_fires} training fires (train new-burn IoU ${fmt(o.train_new_iou)}).</p>
    <div class="coefs">
      <span>base rate of spread</span><b>${Math.exp(c.bias ?? o.params.bias).toFixed(0)} m/h</b>
      <span>wind speed</span><b>${sg(c.b_wind_speed ?? 0)} per m/s</b>
      <span>downwind alignment</span><b>${sg(c.b_wind_align ?? 0)} per m/s</b>
      <span>upslope alignment</span><b>${sg(c.b_slope ?? 0)} per tan</b>
      <span>arrival-time spread τ</span><b>${(c.tau_h ?? o.params.tau_h).toFixed(2)} h</b>
    </div>
    <details><summary>Per-cell log-rate coefficients</summary><div class="coefs">${per
      .map(([k, v]) => `<span>${k.slice(2)}</span><b>${sg(v)}</b>`).join("")}</div></details>`;
}

function renderScenePanel() {
  const sc = scene();
  const w = sc.wind;
  const towards = (Math.atan2(w.u, w.v) * 180) / Math.PI;
  const recs = sc.metrics[S.split] || {};
  const own = recs[S.model] || {};
  $("#scene-head").innerHTML = `
    <div><div class="fid">${sc.scene_id}</div><div class="fmeta">as-of ${sc.as_of.replace("T", " ").replace(":00Z", " UTC")} · 24 h horizon</div></div>
    <div class="compass" title="mean HRRR 10 m wind over the horizon (${w.source})"><i style="transform:translate(-50%,-100%) rotate(${towards}deg)"></i><small>${fmt(w.speed, 1)} m/s</small></div>
    <div class="kpis">
      <div class="kpi"><b>${fmt(own.new_iou)}</b><span>new-burn IoU · ${isOurs(S.model) ? "ours" : base(S.model || "")}</span></div>
      <div class="kpi"><b>${fmt(own.far_iou)}</b><span>far-front IoU</span></div>
      <div class="kpi"><b>${sc.current_km2}→${sc.observed_km2}</b><span>km² burning → observed</span></div>
    </div>`;
  const names = Object.keys(recs);
  if (!names.length) {
    $("#scene-table").innerHTML = `<p class="empty">Not scored: nothing was burning at as-of, so the spread task is undefined. Forecasts are still shown.</p>`;
    return;
  }
  names.sort((a, b) => (isOurs(b) - isOurs(a)) || (recs[b].new_iou ?? -1) - (recs[a].new_iou ?? -1));
  const max = Math.max(0.05, ...names.map((n) => recs[n].new_iou ?? 0));
  $("#scene-table").innerHTML = `<table><thead><tr><th>model</th><th>new IoU</th><th>far IoU</th><th>IoU</th><th>P</th><th>R</th></tr></thead><tbody>${names
    .map((n) => {
      const r = recs[n];
      return `<tr data-m="${n}" class="${n === S.model ? "on" : ""}${isOurs(n) ? " ours-row" : ""}"><td><i class="dot" style="display:inline-block;background:${colorOf(n)}"></i> ${isOurs(n) ? "ours_ca" : base(n)}</td>
        <td><span class="cellbar" style="width:${(36 * (r.new_iou ?? 0)) / max}px;background:${colorOf(n)}"></span>${fmt(r.new_iou)}</td>
        <td>${fmt(r.far_iou)}</td><td>${fmt(r.iou)}</td><td>${fmt(r.precision, 2)}</td><td>${fmt(r.recall, 2)}</td></tr>`;
    })
    .join("")}</tbody></table>`;
  $$("#scene-table tr[data-m]").forEach((tr) => (tr.onclick = () => { if (S.mode === "sim") setMode("bench"); selectModel(tr.dataset.m); }));
}

function renderLayerToggles() {
  const el = $("#layer-toggles");
  el.innerHTML = "";
  for (const o of [...TOGGLES, ...IMAGES]) {
    const row = document.createElement("div");
    row.className = "toggle";
    const slider = S.opacity[o.id] != null
      ? `<input type="range" min="0" max="1" step="0.05" value="${S.opacity[o.id]}" aria-label="${o.label} opacity">` : "";
    row.innerHTML = `<label><input type="checkbox" class="switch" ${S.on[o.id] ? "checked" : ""}> ${o.label}</label>${slider}`;
    $("input.switch", row).onchange = (e) => {
      S.on[o.id] = e.target.checked;
      if (o.id === "wind") windParticles.clear();
      applyToggles();
    };
    const r = $("input[type=range]", row);
    if (r) r.oninput = (e) => { S.opacity[o.id] = +e.target.value; applyToggles(); };
    el.appendChild(row);
  }
}

// ------------------------------------------------------------------ playback (benchmark)
function play() {
  if (S.mode === "sim") return;
  S.playing = true;
  $("#play").textContent = "❚❚";
  selectScene(S.sceneIdx);
  S.timer = setInterval(() => {
    if (S.sceneIdx + 1 >= S.fire.scenes.length) {
      const fires = testFires();
      const k = fires.findIndex((f) => f.fire_id === S.fire.fire_id);
      S.fire = fires[(k + 1) % fires.length];
      $$("#fires li").forEach((li) => li.classList.toggle("on", li.dataset.id === S.fire.fire_id));
      renderTicks();
      selectScene(0);
      flyToScene(scene());
    } else selectScene(S.sceneIdx + 1);
  }, STEP_MS);
}
function stop() {
  S.playing = false;
  clearInterval(S.timer);
  if (S.mode !== "sim") $("#play").textContent = "▶";
  $$(".tick.on").forEach((t) => t.classList.add("playing-off"));
}

// ------------------------------------------------------------------ wind particles
const windParticles = (() => {
  const canvas = $("#wind");
  const ctx = canvas.getContext("2d");
  let parts = [], sc = null;
  function resize() {
    const dpr = window.devicePixelRatio || 1;
    canvas.width = innerWidth * dpr; canvas.height = innerHeight * dpr;
    canvas.style.width = innerWidth + "px"; canvas.style.height = innerHeight + "px";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  addEventListener("resize", resize); resize();
  function lonlat(s, t) {
    const [tl, tr, br, bl] = sc.corners;
    const top = [tl[0] + (tr[0] - tl[0]) * s, tl[1] + (tr[1] - tl[1]) * s];
    const bot = [bl[0] + (br[0] - bl[0]) * s, bl[1] + (br[1] - bl[1]) * s];
    return [top[0] + (bot[0] - top[0]) * t, top[1] + (bot[1] - top[1]) * t];
  }
  const spawn = () => ({ s: Math.random(), t: Math.random(), age: Math.floor(Math.random() * 120) });
  return {
    reset(scene) { sc = scene; parts = Array.from({ length: 600 }, spawn); this.clear(); },
    clear() { ctx.clearRect(0, 0, canvas.width, canvas.height); },
    step() {
      if (!sc || !S.on.wind) return;
      ctx.globalCompositeOperation = "destination-out";
      ctx.fillStyle = "rgba(0,0,0,0.09)";
      ctx.fillRect(0, 0, innerWidth, innerHeight);
      ctx.globalCompositeOperation = "source-over";
      let [u, v] = [sc.wind.u, sc.wind.v];
      if (S.mode === "sim" && S.sim.ca) [u, v] = simWind(S.sim.ca.k);
      const sizeM = sc.shape[1] * sc.resolution_m, sizeN = sc.shape[0] * sc.resolution_m;
      const k = 7, ds = (u * k) / sizeM, dt = (-v * k) / sizeN;
      ctx.lineWidth = 1.2;
      ctx.strokeStyle = "rgba(200, 240, 255, 0.5)";
      ctx.beginPath();
      for (const p of parts) {
        const a = map.project(lonlat(p.s, p.t));
        p.s += ds; p.t += dt; p.age++;
        if (p.s < 0 || p.s > 1 || p.t < 0 || p.t > 1 || p.age > 160) { Object.assign(p, spawn(), { age: 0 }); continue; }
        const b = map.project(lonlat(p.s, p.t));
        ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y);
      }
      ctx.stroke();
    },
  };
})();

let lastTs = 0;
function animate(ts) {
  const dt = lastTs ? Math.min((ts - lastTs) / 1000, 0.1) : 0;
  lastTs = ts;
  if (S.mode === "sim") simTick(dt);
  windParticles.step();
  requestAnimationFrame(animate);
}

// ------------------------------------------------------------------ UI wiring
function bindUI() {
  $$("#split-seg button").forEach((b) => (b.onclick = () => { stop(); selectSplit(b.dataset.split); }));
  $$("#mode-seg button").forEach((b) => (b.onclick = () => setMode(b.dataset.mode)));
  $$("#metric-seg button").forEach((b) => (b.onclick = () => {
    S.metric = b.dataset.metric;
    $$("#metric-seg button").forEach((x) => x.classList.toggle("on", x === b));
    renderBoard();
  }));
  $$("#view-seg button").forEach((b) => (b.onclick = () => {
    S.view = b.dataset.view;
    $$("#view-seg button").forEach((x) => x.classList.toggle("on", x === b));
    if (S.mode === "sim") setMode("bench"); else loadField(scene());
  }));
  $$("#base-seg button").forEach((b) => (b.onclick = () => {
    setBasemap(b.dataset.base);
    $$("#base-seg button").forEach((x) => x.classList.toggle("on", x === b));
  }));
  $$(".tabs button").forEach((b) => (b.onclick = () => {
    $$(".tabs button").forEach((x) => x.classList.toggle("on", x === b));
    $$(".tab").forEach((t) => t.classList.toggle("on", t.id === `tab-${b.dataset.tab}`));
  }));
  $("#play").onclick = () => (S.mode === "sim" ? toggleSim() : S.playing ? stop() : play());
  $("#sim-run").onclick = () => toggleSim();
  $("#sim-reset").onclick = () => { loadSim(scene(), true); setSimStatus("Reset to the fire at as-of"); };
  $("#sim-clear").onclick = () => { loadSim(scene(), false); setSimStatus("Cleared: click the map to ignite"); };
  $("#sim-speed").oninput = (e) => { S.sim.speed = +e.target.value; $("#sim-speed-v").textContent = `${S.sim.speed} h/s`; };
  $$("#wind-seg button").forEach((b) => (b.onclick = () => {
    S.sim.windMode = b.dataset.wind;
    $$("#wind-seg button").forEach((x) => x.classList.toggle("on", x === b));
    $("#manual-wind").classList.toggle("off", S.sim.windMode !== "manual");
    S.sim.dirty = true;
  }));
  $("#wind-speed").oninput = (e) => { S.sim.windSpeed = +e.target.value; $("#wind-speed-v").textContent = `${S.sim.windSpeed} m/s`; S.sim.dirty = true; };
  $("#wind-from").oninput = (e) => { S.sim.windFrom = +e.target.value; $("#wind-from-v").textContent = `${S.sim.windFrom}°`; S.sim.dirty = true; };
  $("#ros-mult").oninput = (e) => {
    S.sim.rosMult = 2 ** +e.target.value;
    $("#ros-mult-v").textContent = `×${S.sim.rosMult.toFixed(2)}`;
    if (S.sim.ca) { S.sim.ca.aOffset = Math.log(S.sim.rosMult); S.sim.dirty = true; }
  };
  addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT") return;
    if (e.code === "Space") { e.preventDefault(); $("#play").click(); }
    if (e.code === "ArrowRight") { stop(); selectScene(Math.min(S.sceneIdx + 1, S.fire.scenes.length - 1)); }
    if (e.code === "ArrowLeft") { stop(); selectScene(Math.max(S.sceneIdx - 1, 0)); }
    if (e.key === "e") $(`#view-seg button[data-view=${S.view === "err" ? "prob" : "err"}]`).click();
    if (e.key === "s") setMode(S.mode === "sim" ? "bench" : "sim");
  });
  map.on("movestart", () => windParticles.clear());
  renderLayerToggles();
}

main().catch((err) => {
  $("#loader").innerHTML = `<p style="color:#ff8fa3">Failed to load: ${String(err.message || err)}</p>
    <p>Build the data first: <code>python scripts/build_demo.py</code>, then serve <code>data/demo/</code>.</p>`;
  console.error(err);
});
