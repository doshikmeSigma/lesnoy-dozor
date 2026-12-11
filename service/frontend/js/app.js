const $ = s => document.querySelector(s);
const state = { districts: [], selected: new Set(), vector: {}, dgeom: {}, relief: [],
                reliefVar: "", fires: null, burned: null, firesData: null, risk: [],
                settings: null, reliefMeta: null };
const PANE_Z = { relief: 340, risk: 350, forest: 405, settlements: 410, roads: 420,
                 water: 430, rail: 440, power: 450, airports: 460, burned: 465, fires: 470, boundary: 480 };
const LAYER_RU = { settlements: "Населённые пункты", roads: "Дороги", water: "Гидрография",
                   airports: "Аэропорты", rail: "Ж/д", power: "ЛЭП", forest: "Лес",
                   fires: "Пожары", burned: "Выгорания", relief: "Рельеф" };
const RES_LABELS = [[0.0009, "100 м"], [0.0027, "300 м"], [0.0045, "500 м"], [0.009, "1 км"]];
let map, osm, sat, regionLayer, boundaryLayer;

function resLabel(r) {
  let best = RES_LABELS[0];
  for (const c of RES_LABELS) if (Math.abs(c[0] - r) < Math.abs(best[0] - r)) best = c;
  return best[1];
}
function fmtElapsed(ms) {
  const s = Math.floor(ms / 1000);
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
}
function jobStatus(text) {
  const el = $("#jobStatus");
  if (!text) { el.classList.add("hidden"); el.textContent = ""; return; }
  el.textContent = text; el.classList.remove("hidden");
}

async function init() {
  const me = await api("/api/auth/me");
  state.settings = me.settings;
  $("#userName").textContent = me.full_name || me.login;
  $("#horizon").value = String(me.settings.horizon);
  map = L.map("map", { center: [57.5, 105], zoom: 5, zoomControl: false, doubleClickZoom: false });
  map.doubleClickZoom.disable();
  map.getContainer().addEventListener("dblclick", e => { e.stopPropagation(); e.preventDefault(); }, true);
  map.attributionControl.setPrefix("");
  osm = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    { maxZoom: 19, crossOrigin: true, attribution: "© OpenStreetMap" }).addTo(map);
  sat = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    { maxZoom: 19, crossOrigin: true, attribution: "© Esri" });
  for (const [name, z] of Object.entries(PANE_Z)) {
    map.createPane(name); map.getPane(name).style.zIndex = z;
  }
  document.querySelectorAll(".mapctl, #legend, #jobStatus, #drawer").forEach(el => {
    L.DomEvent.disableClickPropagation(el);
    L.DomEvent.disableScrollPropagation(el);
  });
  try {
    state.districts = await api("/api/geo/districts");
  } catch (e) { toast(e.message, false); }
  renderDistricts();
  bindUI();
  loadSources();
  await showRegion();
  mountFooter();
}

async function showRegion() {
  if (regionLayer) { map.removeLayer(regionLayer); regionLayer = null; }
  if (!$("#regionChk").checked) return;
  try {
    const gj = await api("/api/geo/region");
    regionLayer = L.geoJSON(gj, { style: { color: "#1b5e20", weight: 2.5, fill: false, interactive: false }, pane: "boundary" }).addTo(map);
    map.fitBounds(regionLayer.getBounds());
  } catch (e) { toast(e.message, false); }
}

function renderDistricts() {
  $("#districtList").innerHTML = state.districts.map(d =>
    `<label class="chk"><input type="checkbox" value="${d.id}" class="dchk"> ${d.name}</label>`).join("");
  document.querySelectorAll(".dchk").forEach(ch => ch.onchange = async () => {
    ch.checked ? state.selected.add(+ch.value) : state.selected.delete(+ch.value);
    await updateSelection();
  });
}

const ids = () => [...state.selected];
const idsParam = () => ids().join(",");

async function updateSelection() {
  if (boundaryLayer) { map.removeLayer(boundaryLayer); boundaryLayer = null; }
  if (ids().length) {
    const feats = [];
    for (const id of ids()) {
      if (!state.dgeom[id]) state.dgeom[id] = await api(`/api/geo/districts/${id}`);
      feats.push(state.dgeom[id]);
    }
    boundaryLayer = L.geoJSON({ type: "FeatureCollection", features: feats },
      { style: { color: "#ef6c00", weight: 2, fill: false, interactive: false }, pane: "boundary" }).addTo(map);
    map.fitBounds(boundaryLayer.getBounds());
  }
  for (const name of Object.keys(state.vector)) await reloadVector(name);
  if (state.reliefVar) await showRelief(state.reliefVar);
  if ($("#firesChk").checked) await applyFires();
}

function styleFor(name, f) {
  const p = f.properties || {};
  if (name === "roads") {
    const cls = { motorway: "#e65100", trunk: "#e65100", primary: "#f9a825", secondary: "#9e9d24" };
    return { color: cls[p.highway] || "#8d6e63", weight: ["motorway", "trunk", "primary"].includes(p.highway) ? 2.5 : 1.2 };
  }
  if (name === "water") return { color: "#1565c0", weight: 1.5, fillColor: "#90caf9", fillOpacity: .5 };
  if (name === "rail") return { color: "#424242", weight: 1.5, dashArray: "6 4" };
  if (name === "power") return { color: "#6a1b9a", weight: 1, dashArray: "2 4" };
  if (name === "forest") return { color: "#1b5e20", weight: 0, fillColor: "#2e7d32", fillOpacity: .25 };
  return { color: "#33691e", weight: 1 };
}
function popupHtml(p) {
  return "<table>" + Object.entries(p).filter(([k, v]) => v !== null && k !== "note")
    .map(([k, v]) => `<tr><td><b>${k}</b></td><td>${v}</td></tr>`).join("") + "</table>";
}
async function reloadVector(name) {
  if (state.vector[name]) { map.removeLayer(state.vector[name]); delete state.vector[name]; }
  const chk = document.querySelector(`input[data-layer="${name}"]`);
  if (!chk || !chk.checked) { fillPlaceAfter(); return; }
  try {
    const url = `/api/geo/layers/${name}` + (ids().length ? `?districts=${idsParam()}` : "");
    const gj = await api(url);
    state.vector[name] = L.geoJSON(gj, {
      pane: name, style: f => styleFor(name, f),
      pointToLayer: (f, ll) => {
        const pop = f.properties.population || 0;
        const r = name === "airports" ? 6 : pop > 100000 ? 8 : pop > 10000 ? 6 : pop > 1000 ? 4 : 3;
        return L.circleMarker(ll, { radius: r, pane: name,
          color: name === "airports" ? "#0d47a1" : "#333",
          fillColor: name === "airports" ? "#fff" : "#ffd54f", fillOpacity: .9, weight: 1 });
      },
      onEachFeature: (f, l) => l.bindPopup(popupHtml(f.properties), { maxWidth: 340 })
    }).addTo(map);
  } catch (e) { toast(e.message, false); chk.checked = false; }
  fillPlaceAfter();
}

async function showRelief(v) {
  state.relief.forEach(o => map.removeLayer(o)); state.relief = [];
  state.reliefVar = v;
  if (!v) { $("#legend").classList.add("hidden"); fillPlaceAfter(); return; }
  try {
    if (!state.reliefMeta) state.reliefMeta = await api("/api/rasters/relief/meta");
    const keys = ids().length ? ids().map(String) : ["region"];
    for (const k of keys) {
      const info = (state.reliefMeta.vars[v] || {})[k];
      if (!info) continue;
      const b = info.bounds;
      const ov = L.imageOverlay(`/api/rasters/relief/${v}/${k}.png`,
        [[b[1], b[0]], [b[3], b[2]]], { pane: "relief", opacity: .75, interactive: false }).addTo(map);
      state.relief.push(ov);
    }
    legend(state.reliefMeta.legends[v]);
  } catch (e) { toast(e.message, false); }
  fillPlaceAfter();
}

function legend(obj) {
  if (!obj) { $("#legend").classList.add("hidden"); return; }
  $("#legend").innerHTML = obj.classes.map(c =>
    `<div><span class="chip" style="background:${c.color}"></span>${c.label}</div>`).join("");
  $("#legend").classList.remove("hidden");
}

function firesQuery() {
  const ex = [...$("#exMonths").selectedOptions].map(o => o.value).join(",");
  return `start=${$("#fireStart").value}&end=${$("#fireEnd").value}&exclude=${ex}` +
         (ids().length ? `&districts=${idsParam()}` : "");
}
async function applyFires() {
  [state.fires, state.burned].forEach(l => l && map.removeLayer(l));
  state.fires = state.burned = null;
  if (!$("#firesChk").checked) { fillPlaceAfter(); return; }
  try {
    const q = firesQuery();
    const pts = await api(`/api/fires/points?${q}`);
    const brn = await api(`/api/fires/burned?${q}`);
    state.firesData = pts.features;
    state.burned = L.geoJSON(brn, { pane: "burned",
      style: { color: "#bf360c", weight: 1, fillColor: "#ff8a65", fillOpacity: .4 },
      onEachFeature: (f, l) => l.bindPopup(popupHtml(f.properties), { maxWidth: 340 }) }).addTo(map);
    state.fires = L.geoJSON(pts, { pane: "fires",
      pointToLayer: (f, ll) => L.circleMarker(ll, { radius: 4, pane: "fires",
        color: "#b71c1c", fillColor: "#ff5252", fillOpacity: .9, weight: 1 }),
      onEachFeature: (f, l) => l.bindPopup(popupHtml(f.properties), { maxWidth: 340 }) }).addTo(map);
    toast(`Пожаров по запросу: ${pts.features.length}`);
  } catch (e) { toast(e.message, false); }
  fillPlaceAfter();
}
function showTable() {
  if (!state.firesData) { toast("Сначала примените запрос истории пожаров", false); return; }
  const cols = ["id", "date", "area_ha", "district_id", "dist_settl", "dist_road", "dist_water", "elev", "slope", "month"];
  $("#tblWrap").innerHTML = `<table class="tbl"><tr>${cols.map(c => `<th>${c}</th>`).join("")}</tr>` +
    state.firesData.slice(0, 500).map(f =>
      `<tr>${cols.map(c => `<td>${f.properties[c] ?? ""}</td>`).join("")}</tr>`).join("") + "</table>" +
    `<div class="muted">Показано до 500 строк из ${state.firesData.length}</div>`;
  $("#drawer").classList.remove("hidden");
}

async function loadSources() {
  try {
    const src = await api("/api/weather/sources");
    $("#wxSource").innerHTML = src.map(s =>
      `<option value="${s.id}" ${s.available ? "" : "disabled"}>${s.name}${s.available ? "" : " — нет ключа"}</option>`).join("");
  } catch (e) {}
}
async function poll(url, ms, onTick) {
  for (;;) {
    const j = await api(url);
    if (onTick) onTick(j);
    if (j.status !== "running") return j;
    await new Promise(r => setTimeout(r, ms));
  }
}
async function loadWeather() {
  try {
    const t0 = Date.now();
    jobStatus("Загрузка прогноза погоды…");
    const { job } = await api("/api/weather/load", { method: "POST",
      body: JSON.stringify({ source: $("#wxSource").value, districts: ids() }) });
    const st = await poll(`/api/weather/jobs/${job}`, 2000,
      j => jobStatus(`Загрузка прогноза погоды… ${j.progress || 0}% · ${fmtElapsed(Date.now() - t0)}`));
    jobStatus("");
    toast(st.status === "done" ? "Данные сформированы" : st.message, st.status === "done");
  } catch (e) { jobStatus(""); toast(e.message, false); }
}
async function runRisk() {
  $("#confirmModal").classList.add("hidden");
  try {
    const t0 = Date.now();
    const { job } = await api("/api/forecast/run", { method: "POST", body: JSON.stringify({
      horizon: +$("#horizon").value, model: state.settings.model,
      districts: ids(), res: state.settings.risk_res }) });
    jobStatus("Расчёт рисков… 0%");
    const j = await poll(`/api/forecast/jobs/${job}`, 2000,
      x => jobStatus(`Расчёт рисков… ${x.progress || 0}%${x.stage ? " · " + x.stage : ""} · ${fmtElapsed(Date.now() - t0)}`));
    jobStatus("");
    if (j.status !== "done") { toast(j.error || "Ошибка расчёта", false); return; }
    state.risk.forEach(o => map.removeLayer(o)); state.risk = [];
    map.getPane("risk").style.zIndex = PANE_Z.risk;
    $("#placeAfter").value = "";
    for (const d of j.result.districts) {
      const b = d.bounds;
      state.risk.push(L.imageOverlay(`/api/forecast/jobs/${job}/png/${d.id}`,
        [[b[1], b[0]], [b[3], b[2]]], { pane: "risk", opacity: .8, interactive: false }).addTo(map));
    }
    legend(j.result.legend);
    toast(`Карта рисков готова (${j.horizon} ч, ${j.model === "gb" ? "бустинг" : "лог. регрессия"})`);
  } catch (e) { jobStatus(""); toast(e.message, false); }
}
function fillPlaceAfter() {
  const active = [...Object.keys(state.vector),
    ...(state.reliefVar ? ["relief"] : []), ...(state.fires ? ["fires", "burned"] : [])];
  $("#placeAfter").innerHTML = `<option value="">(под всеми слоями)</option>` +
    active.map(n => `<option value="${n}">${LAYER_RU[n] || n}</option>`).join("");
}
async function makeReport() {
  try {
    const canvas = await html2canvas($("#map"), { useCORS: true, logging: false });
    const r = await api("/api/storage/report", { method: "POST", body: JSON.stringify({
      name: "map_" + new Date().toISOString().slice(0, 10),
      format: state.settings.export_format, data_url: canvas.toDataURL("image/jpeg", 0.9) }) });
    toast("Отчёт сохранён в хранилище: " + r.name);
  } catch (e) { toast(e.message, false); }
}

function bindUI() {
  $("#zin").onclick = () => map.zoomIn();
  $("#zout").onclick = () => map.zoomOut();
  $("#layersBtn").onclick = () => $("#layersPop").classList.toggle("hidden");
  let pan = true;
  $("#panBtn").onclick = () => {
    pan = !pan;
    pan ? map.dragging.enable() : map.dragging.disable();
    $("#panBtn").style.background = pan ? "#fff" : "#c8e6c9";
  };
  document.querySelectorAll('input[name="base"]').forEach(r => r.onchange = () => {
    if (r.value === "osm") { map.removeLayer(sat); osm.addTo(map); }
    else { map.removeLayer(osm); sat.addTo(map); }
  });
  document.querySelectorAll("input[data-layer]").forEach(ch => ch.onchange = () => reloadVector(ch.dataset.layer));
  document.querySelectorAll('input[name="relief"]').forEach(r => r.onchange = () => showRelief(r.value));
  $("#regionChk").onchange = showRegion;
  $("#firesApply").onclick = applyFires;
  $("#firesChk").onchange = applyFires;
  $("#tableBtn").onclick = showTable;
  $("#drawerClose").onclick = () => $("#drawer").classList.add("hidden");
  $("#csvBtn").onclick = () => { window.open(`/api/fires/points?${firesQuery()}&format=csv&save=1`); };
  $("#wxLoad").onclick = loadWeather;
  $("#riskBtn").onclick = () => {
    const r = +state.settings.risk_res;
    const n = ids().length || state.districts.length;
    $("#confirmText").textContent = `Карта ${resLabel(r)}/пиксель · районов: ${n}. Расчёт может потребовать времени.`;
    $("#confirmHint").textContent = (r <= 0.001 && n > 1)
      ? "100 м для нескольких районов — очень тяжёлый расчёт. Рекомендуется 500 м — 1 км в настройках."
      : "";
    $("#confirmModal").classList.remove("hidden");
  };
  $("#confirmYes").onclick = runRisk;
  $("#confirmNo").onclick = () => $("#confirmModal").classList.add("hidden");
  $("#placeAfter").onchange = () => {
    const v = $("#placeAfter").value;
    map.getPane("risk").style.zIndex = v ? PANE_Z[v] - 1 : PANE_Z.risk;
    state.risk.forEach(o => { map.removeLayer(o); o.addTo(map); });
    toast(v ? `Карта рисков размещена под слоем «${LAYER_RU[v] || v}»` : "Карта рисков размещена под всеми слоями");
  };
  $("#reportBtn").onclick = makeReport;
  $("#settingsBtn").onclick = () => {
    $("#setModel").value = state.settings.model;
    $("#setHorizon").value = String(state.settings.horizon);
    $("#setFormat").value = state.settings.export_format;
    $("#setRes").value = String(state.settings.risk_res);
    $("#settingsModal").classList.remove("hidden");
  };
  $("#setClose").onclick = () => $("#settingsModal").classList.add("hidden");
  $("#setSave").onclick = async () => {
    try {
      state.settings = await api("/api/auth/settings", { method: "PUT", body: JSON.stringify({
        model: $("#setModel").value, horizon: +$("#setHorizon").value,
        export_format: $("#setFormat").value, risk_res: +$("#setRes").value }) });
      $("#horizon").value = String(state.settings.horizon);
      $("#settingsModal").classList.add("hidden");
      toast("Настройки сохранены");
    } catch (e) { toast(e.message, false); }
  };
}
init();