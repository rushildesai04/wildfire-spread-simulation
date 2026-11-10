/* Wildfire Spread Benchmark demo. Data: manifest.json + scenes/<id>/*.png from
   scripts/build_demo.py. No build step; MapLibre GL 4.7.1 from unpkg (pinned). */
"use strict";

const FAMILY_COLOR = { baseline: "#9aa5b1", physics: "#ff9f1c", learned: "#8c9bff", hybrid: "#2ec4b6" };
const NEW_MODELS = ["buffer_tuned", "wind_buffer", "front_logistic", "front_logistic_phys"];
const METRIC_HINT = {
  new_iou: "IoU over cells not burning at as-of: spread skill, persistence scores 0.",
  far_iou: "IoU over new cells > 500 m from the current fire: needs real spread, not footprint-size matching.",
  iou: "IoU over every target cell, including cells that keep burning.",
};
const STEP_MS = 2600;
const BASEMAPS = {
  dark: { tiles: ["https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"],
          attribution: "Basemap © Esri, HERE, Garmin, © OpenStreetMap contributors" },
  sat: { tiles: ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"],
         attribution: "Imagery © Esri, Maxar, Earthstar Geographics" },
  topo: { tiles: ["a", "b", "c"].map((s) => `https://${s}.tile.opentopomap.org/{z}/{x}/{y}.png`),
          attribution: "© OpenStreetMap contributors, SRTM | © OpenTopoMap (CC-BY-SA)" },
};
// Scene overlays, bottom -> top. id, label, default on, opacity, resampling
const OVERLAYS = [
  { id: "truecolor", label: "Sentinel-2 true colour", on: false, opacity: 0.9, res: "linear" },
  { id: "swir", label: "Sentinel-2 SWIR false colour", on: true, opacity: 0.6, res: "linear" },
  { id: "hillshade", label: "Terrain hillshade", on: true, opacity: 0.35, res: "linear" },
  { id: "fuels", label: "Fuels (LANDFIRE FBFM40)", on: false, opacity: 0.6, res: "nearest" },
  { id: "observed", label: "Observed next 24 h", on: true, opacity: 0.55, res: "nearest" },
  { id: "pred", label: "Model forecast / errors", on: true, opacity: 0.85, res: "nearest" },
  { id: "current", label: "Burning at as-of", on: true, opacity: 1, res: "nearest" },
];
const EXTRA_TOGGLES = [
  { id: "wind", label: "Wind particles (HRRR)", on: true },
  { id: "terrain3d", label: "3D terrain", on: false },
];

const S = {
  manifest: null, split: "fire", fire: null, sceneIdx: 0, model: null, view: "prob",
  metric: "new_iou", playing: false, timer: null,
  on: Object.fromEntries([...OVERLAYS, ...EXTRA_TOGGLES].map((o) => [o.id, o.on])),
  opacity: Object.fromEntries(OVERLAYS.map((o) => [o.id, o.opacity])),
};
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const base = (m) => m.replace(/-(fire|year)$/, "");
const fmt = (v, d = 3) => (v == null || Number.isNaN(v) ? "–" : v.toFixed(d));
const isNew = (m) => NEW_MODELS.includes(base(m));

let map;

// ------------------------------------------------------------------ bootstrap
async function main() {
  const res = await fetch("manifest.json");
  if (!res.ok) throw new Error(`manifest.json: HTTP ${res.status}`);
  S.manifest = await res.json();
  $("#ref-name").textContent = base(S.manifest.reference_model);
  initMap();
  bindUI();
  map.on("load", () => {
    addOverlayLayers();
    selectSplit("fire", true);
    $("#loader").classList.add("hide");
    requestAnimationFrame(animate);
  });
}

function initMap() {
  map = new maplibregl.Map({
    container: "map",
    style: {
      version: 8,
      glyphs: "https://demotiles.maplibre.org/font/{fontstack}/{range}.pbf",
      sources: {
        basemap: { type: "raster", tiles: BASEMAPS.dark.tiles, tileSize: 256, attribution: BASEMAPS.dark.attribution },
        dem: { type: "raster-dem", encoding: "terrarium", tileSize: 256, maxzoom: 14,
               tiles: ["https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"],
               attribution: "Terrain: Mapzen / AWS Open Data" },
      },
      layers: [
        { id: "bg", type: "background", paint: { "background-color": "#07090d" } },
        { id: "basemap", type: "raster", source: "basemap", paint: { "raster-opacity": 0.95 } },
      ],
    },
    center: [-120.5, 38.5], zoom: 5.4, pitch: 0, maxPitch: 75, attributionControl: { compact: true },
  });
  map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "bottom-right");
  map.addControl(new maplibregl.ScaleControl({ unit: "metric" }), "bottom-left");
}

function addOverlayLayers() {
  const blank = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";
  const c = [[-121, 39], [-120.9, 39], [-120.9, 38.9], [-121, 38.9]];
  for (const o of OVERLAYS) {
    map.addSource(`src-${o.id}`, { type: "image", url: blank, coordinates: c });
    map.addLayer({
      id: `lyr-${o.id}`, type: "raster", source: `src-${o.id}`,
      paint: { "raster-opacity": 0, "raster-fade-duration": 450, "raster-resampling": o.res,
               "raster-opacity-transition": { duration: 450 } },
    });
  }
}

// ------------------------------------------------------------------ selection
function testFires() {
  return S.manifest.fires.filter((f) => f.splits.includes(S.split));
}

function selectSplit(split, first = false) {
  S.split = split;
  $$("#split-seg button").forEach((b) => b.classList.toggle("on", b.dataset.split === split));
  const info = S.manifest.split_info[split];
  $("#split-note").textContent =
    `Train ${info.train_fires} fires / ${info.train_scenes} scenes · test ${info.test_fires} fires / ${info.test_scenes} scenes · 20 km spatial buffer`;
  const board = S.manifest.leaderboard[split] || [];
  const preferred = board.find((r) => base(r.model) === base(S.model || "front_logistic"));
  S.model = (preferred || board[0] || {}).model || null;
  renderFires();
  renderBoard();
  const fires = testFires();
  const keep = fires.find((f) => S.fire && f.fire_id === S.fire.fire_id);
  selectFire(keep || fires[0], first || !keep);
}

function selectFire(fire, fly = true) {
  if (!fire) return;
  S.fire = fire;
  $$("#fires li").forEach((li) => li.classList.toggle("on", li.dataset.id === fire.fire_id));
  // start on the first scored scene (one with a current fire)
  const idx = fire.scenes.findIndex((s) => (s.metrics[S.split] || null) && s.current_km2 > 0);
  renderTicks();
  selectScene(Math.max(0, idx));
  if (fly) flyToScene(fire.scenes[S.sceneIdx]);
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
  const d = new Date(sc.as_of);
  $("#tl-date").textContent = d.toISOString().slice(0, 16).replace("T", " ") + " UTC";
  const scored = !!sc.metrics[S.split];
  $("#tl-meta").textContent =
    `${S.fire.fire_id} · scene ${i + 1}/${S.fire.scenes.length} · burning ${sc.current_km2} km² → observed ${sc.observed_km2} km²` +
    (scored ? "" : " · not scored (nothing burning at as-of)");
  renderChips();
  updateImages(true);
  renderScenePanel();
  wind.reset(sc);
}

function selectModel(m) {
  S.model = m;
  renderChips();
  renderBoard();
  renderScenePanel();
  updateImages(false);
}

// ------------------------------------------------------------------ map images
function sceneUrl(sc, name) { return `scenes/${encodeURIComponent(sc.scene_id)}/${name}.png`; }

function updateImages(sceneChanged) {
  const sc = S.fire.scenes[S.sceneIdx];
  const models = sc.models[S.split] || [];
  for (const o of OVERLAYS) {
    let file = null;
    if (o.id === "pred") {
      if (S.view !== "off" && S.model && models.includes(S.model)) file = `${S.view === "err" ? "err" : "pred"}_${S.model}`;
    } else if (sc.layers.includes(o.id)) file = o.id;
    const visible = S.on[o.id] && file && !(o.id === "observed" && S.view === "err");
    const src = map.getSource(`src-${o.id}`);
    if (file && (sceneChanged || o.id === "pred")) src.updateImage({ url: sceneUrl(sc, file), coordinates: sc.corners });
    map.setPaintProperty(`lyr-${o.id}`, "raster-opacity", visible ? S.opacity[o.id] : 0);
  }
  // staged "reveal": forecast fades in after the current front, observed after the forecast
  if (sceneChanged && S.playing) {
    map.setPaintProperty("lyr-pred", "raster-opacity", 0);
    map.setPaintProperty("lyr-observed", "raster-opacity", 0);
    setTimeout(() => S.on.pred && S.view !== "off" && map.setPaintProperty("lyr-pred", "raster-opacity", S.opacity.pred), 500);
    setTimeout(() => S.on.observed && S.view !== "err" && map.setPaintProperty("lyr-observed", "raster-opacity", S.opacity.observed), 1100);
  }
}

function flyToScene(sc) {
  const lons = sc.corners.map((c) => c[0]), lats = sc.corners.map((c) => c[1]);
  map.fitBounds([[Math.min(...lons), Math.min(...lats)], [Math.max(...lons), Math.max(...lats)]], {
    padding: { top: 60, bottom: 180, left: 340, right: 420 }, duration: 2200, essential: true,
    pitch: S.on.terrain3d ? 55 : 0, bearing: S.on.terrain3d ? -15 : 0,
  });
}

function setBasemap(key) {
  const b = BASEMAPS[key];
  const style = map.getStyle();
  map.removeLayer("basemap");
  map.removeSource("basemap");
  map.addSource("basemap", { type: "raster", tiles: b.tiles, tileSize: 256, attribution: b.attribution });
  map.addLayer({ id: "basemap", type: "raster", source: "basemap", paint: { "raster-opacity": 0.95 } },
               style.layers[2] ? style.layers[2].id : undefined);
}

function setTerrain(on) {
  if (on) {
    map.setTerrain({ source: "dem", exaggeration: 1.6 });
    map.easeTo({ pitch: 55, bearing: -15, duration: 1400 });
  } else {
    map.setTerrain(null);
    map.easeTo({ pitch: 0, bearing: 0, duration: 1000 });
  }
}

// ------------------------------------------------------------------ rendering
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
  const sc = S.fire && S.fire.scenes[S.sceneIdx];
  const avail = new Set(sc ? sc.models[S.split] || [] : []);
  const order = (S.manifest.leaderboard[S.split] || []).map((r) => r.model);
  const el = $("#models");
  el.innerHTML = "";
  for (const m of order.filter((m) => avail.has(m))) {
    const fam = S.manifest.families[m];
    const b = document.createElement("button");
    b.className = "chip" + (m === S.model ? " on" : "");
    b.style.color = FAMILY_COLOR[fam];
    b.innerHTML = `<i class="dot" style="background:${FAMILY_COLOR[fam]}"></i><span>${base(m)}</span>${isNew(m) ? '<em class="new">NEW</em>' : ""}`;
    b.title = `${fam} model`;
    b.onclick = () => selectModel(m);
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
  const existing = new Map($$(".bar-row", el).map((n) => [n.dataset.model, n]));
  el.innerHTML = "";
  for (const r of rows) {
    const v = r[S.metric];
    const fam = r.family;
    const row = existing.get(r.model) || document.createElement("div");
    row.className = "bar-row" + (r.model === S.model ? " on" : "");
    row.dataset.model = r.model;
    const prevW = $(".bar-fill", row)?.style.width || "0%";
    const prevWl = $(".whisker", row)?.style.left || "0%";
    const prevWw = $(".whisker", row)?.style.width || "0%";
    const diff = v.diff;
    const dcls = diff == null ? "" : v.diff_ci_low > 0 ? "pos" : v.diff_ci_high < 0 ? "neg" : "";
    row.innerHTML = `
      <div class="bar-name"><i class="dot" style="background:${FAMILY_COLOR[fam]}"></i>${base(r.model)}${isNew(r.model) ? '<em class="new">NEW</em>' : ""}</div>
      <div class="bar-track">
        <div class="bar-fill" style="width:${prevW};background:${FAMILY_COLOR[fam]}"></div>
        <div class="whisker" style="left:${prevWl};width:${prevWw}"></div>
        ${ref ? `<div class="refline" style="left:${(100 * ref[S.metric].mean) / max}%"></div>` : ""}
      </div>
      <div class="bar-val">${fmt(v.mean)}</div>
      ${diff == null ? "" : `<div class="delta ${dcls}" title="paired difference vs reference, 95 % CI">Δ ${diff >= 0 ? "+" : ""}${fmt(diff)} [${fmt(v.diff_ci_low)}, ${fmt(v.diff_ci_high)}]</div>`}`;
    row.onclick = () => selectModel(r.model);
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

function renderScenePanel() {
  const sc = S.fire.scenes[S.sceneIdx];
  const w = sc.wind;
  const towards = (Math.atan2(w.u, w.v) * 180) / Math.PI; // bearing the wind blows towards
  const recs = sc.metrics[S.split] || {};
  const own = recs[S.model] || {};
  $("#scene-head").innerHTML = `
    <div><div class="fid">${sc.scene_id}</div><div class="fmeta">as-of ${sc.as_of.replace("T", " ").replace(":00Z", " UTC")} · 24 h horizon</div></div>
    <div class="compass" title="mean HRRR 10 m wind over the horizon (${w.source})"><i style="transform:translate(-50%,-100%) rotate(${towards}deg)"></i><small>${fmt(w.speed, 1)} m/s</small></div>
    <div class="kpis">
      <div class="kpi"><b>${fmt(own.new_iou)}</b><span>new-burn IoU · ${base(S.model || "")}</span></div>
      <div class="kpi"><b>${fmt(own.far_iou)}</b><span>far-front IoU</span></div>
      <div class="kpi"><b>${sc.current_km2}→${sc.observed_km2}</b><span>km² burning → observed</span></div>
    </div>`;
  const names = Object.keys(recs);
  if (!names.length) {
    $("#scene-table").innerHTML = `<p class="empty">Not scored: nothing was burning at as-of, so the spread task is undefined. Forecasts are still shown.</p>`;
    return;
  }
  names.sort((a, b) => (recs[b].new_iou ?? -1) - (recs[a].new_iou ?? -1));
  const max = Math.max(0.05, ...names.map((n) => recs[n].new_iou ?? 0));
  $("#scene-table").innerHTML = `<table><thead><tr><th>model</th><th>new IoU</th><th>far IoU</th><th>IoU</th><th>P</th><th>R</th></tr></thead><tbody>${names
    .map((n) => {
      const r = recs[n], fam = S.manifest.families[n];
      return `<tr data-m="${n}" class="${n === S.model ? "on" : ""}"><td><i class="dot" style="display:inline-block;background:${FAMILY_COLOR[fam]}"></i> ${base(n)}</td>
        <td><span class="cellbar" style="width:${(40 * (r.new_iou ?? 0)) / max}px;background:${FAMILY_COLOR[fam]}"></span>${fmt(r.new_iou)}</td>
        <td>${fmt(r.far_iou)}</td><td>${fmt(r.iou)}</td><td>${fmt(r.precision, 2)}</td><td>${fmt(r.recall, 2)}</td></tr>`;
    })
    .join("")}</tbody></table>`;
  $$("#scene-table tr[data-m]").forEach((tr) => (tr.onclick = () => selectModel(tr.dataset.m)));
}

function renderLayerToggles() {
  const el = $("#layer-toggles");
  el.innerHTML = "";
  for (const o of [...OVERLAYS.slice().reverse(), ...EXTRA_TOGGLES]) {
    const row = document.createElement("div");
    row.className = "toggle";
    const slider = S.opacity[o.id] != null
      ? `<input type="range" min="0" max="1" step="0.05" value="${S.opacity[o.id]}" aria-label="${o.label} opacity">` : "";
    row.innerHTML = `<label><input type="checkbox" class="switch" ${S.on[o.id] ? "checked" : ""}> ${o.label}</label>${slider}`;
    $("input.switch", row).onchange = (e) => {
      S.on[o.id] = e.target.checked;
      if (o.id === "terrain3d") setTerrain(S.on[o.id]);
      else if (o.id === "wind") wind.clear();
      else updateImages(false);
    };
    const r = $("input[type=range]", row);
    if (r) r.oninput = (e) => { S.opacity[o.id] = +e.target.value; updateImages(false); };
    el.appendChild(row);
  }
}

// ------------------------------------------------------------------ playback
function play() {
  S.playing = true;
  $("#play").textContent = "❚❚";
  selectScene(S.sceneIdx);
  S.timer = setInterval(() => {
    const n = S.fire.scenes.length;
    if (S.sceneIdx + 1 >= n) {
      // move on to the next fire, so the demo can run unattended
      const fires = testFires();
      const k = fires.findIndex((f) => f.fire_id === S.fire.fire_id);
      S.fire = fires[(k + 1) % fires.length];
      $$("#fires li").forEach((li) => li.classList.toggle("on", li.dataset.id === S.fire.fire_id));
      renderTicks();
      selectScene(0);
      flyToScene(S.fire.scenes[0]);
    } else selectScene(S.sceneIdx + 1);
  }, STEP_MS);
}
function stop() {
  S.playing = false;
  clearInterval(S.timer);
  $("#play").textContent = "▶";
  $$(".tick.on").forEach((t) => t.classList.add("playing-off"));
}

// ------------------------------------------------------------------ wind particles
const wind = (() => {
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
  function lonlat(s, t) { // bilinear in the scene's corner quad (TL, TR, BR, BL)
    const [tl, tr, br, bl] = sc.corners;
    const top = [tl[0] + (tr[0] - tl[0]) * s, tl[1] + (tr[1] - tl[1]) * s];
    const bot = [bl[0] + (br[0] - bl[0]) * s, bl[1] + (br[1] - bl[1]) * s];
    return [top[0] + (bot[0] - top[0]) * t, top[1] + (bot[1] - top[1]) * t];
  }
  function spawn() { return { s: Math.random(), t: Math.random(), age: Math.floor(Math.random() * 120) }; }
  return {
    reset(scene) { sc = scene; parts = Array.from({ length: 700 }, spawn); this.clear(); },
    clear() { ctx.clearRect(0, 0, canvas.width, canvas.height); },
    step() {
      if (!sc || !S.on.wind) return;
      ctx.globalCompositeOperation = "destination-out";
      ctx.fillStyle = "rgba(0,0,0,0.09)";
      ctx.fillRect(0, 0, innerWidth, innerHeight);
      ctx.globalCompositeOperation = "source-over";
      const sizeM = sc.shape[1] * sc.resolution_m, sizeN = sc.shape[0] * sc.resolution_m;
      const k = 7; // visual time compression: metres moved per frame per (m/s)
      const ds = (sc.wind.u * k) / sizeM, dt = (-sc.wind.v * k) / sizeN;
      ctx.lineWidth = 1.3;
      ctx.strokeStyle = "rgba(190, 235, 255, 0.55)";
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

// pulsing fire front + wind
let lastPulse = 0;
function animate(ts) {
  if (S.on.current && ts - lastPulse > 50 && S.fire) {
    lastPulse = ts;
    const v = 0.72 + 0.28 * (0.5 + 0.5 * Math.sin(ts / 380));
    map.setPaintProperty("lyr-current", "raster-opacity", v * S.opacity.current);
  }
  wind.step();
  requestAnimationFrame(animate);
}

// ------------------------------------------------------------------ UI wiring
function bindUI() {
  $$("#split-seg button").forEach((b) => (b.onclick = () => { stop(); selectSplit(b.dataset.split); }));
  $$("#metric-seg button").forEach((b) => (b.onclick = () => {
    S.metric = b.dataset.metric;
    $$("#metric-seg button").forEach((x) => x.classList.toggle("on", x === b));
    renderBoard();
  }));
  $$("#view-seg button").forEach((b) => (b.onclick = () => {
    S.view = b.dataset.view;
    $$("#view-seg button").forEach((x) => x.classList.toggle("on", x === b));
    updateImages(false);
  }));
  $$("#base-seg button").forEach((b) => (b.onclick = () => {
    setBasemap(b.dataset.base);
    $$("#base-seg button").forEach((x) => x.classList.toggle("on", x === b));
  }));
  $$(".tabs button").forEach((b) => (b.onclick = () => {
    $$(".tabs button").forEach((x) => x.classList.toggle("on", x === b));
    $$(".tab").forEach((t) => t.classList.toggle("on", t.id === `tab-${b.dataset.tab}`));
  }));
  $("#play").onclick = () => (S.playing ? stop() : play());
  addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT") return;
    if (e.code === "Space") { e.preventDefault(); S.playing ? stop() : play(); }
    if (e.code === "ArrowRight") { stop(); selectScene(Math.min(S.sceneIdx + 1, S.fire.scenes.length - 1)); }
    if (e.code === "ArrowLeft") { stop(); selectScene(Math.max(S.sceneIdx - 1, 0)); }
    if (e.key === "e") $(`#view-seg button[data-view=${S.view === "err" ? "prob" : "err"}]`).click();
  });
  map.on("movestart", () => wind.clear());
  renderLayerToggles();
}

main().catch((err) => {
  $("#loader").innerHTML = `<p style="color:#ff8fa3">Failed to load: ${String(err.message || err)}</p>
    <p>Build the data first: <code>python scripts/build_demo.py</code>, then serve <code>data/demo/</code>.</p>`;
  console.error(err);
});
