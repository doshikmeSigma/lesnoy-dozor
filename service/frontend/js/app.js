const $ = s => document.querySelector(s);
const state = { districts: [], selected: new Set(), vector: {}, dgeom: {}, relief: [],
                reliefVar: "", fires: null, burned: null, firesData: null, risk: [],
                settings: null, reliefMeta: null, placeAfter: "" };
const LAYER_RU = { settlements: "Населённые пункты", roads: "Дороги", water: "Гидрография",
                   airports: "Аэропорты", rail: "Ж/д", power: "ЛЭП", forest: "Лес",
                   fires: "Пожары", burned: "Выгорания", relief: "Рельеф" };
const RES_LABELS = [[0.0009, "100 м"], [0.0027, "300 м"], [0.0045, "500 м"], [0.009, "1 км"]];
const ATTR_RU = {
  name: "Название", place: "Тип", population: "Население, чел.", highway: "Тип дороги", surface: "Покрытие",
  waterway: "Тип водотока", water: "Тип водоёма", natural: "Объект", landuse: "Назначение", aeroway: "Объект",
  railway: "Объект", power: "Объект", voltage: "Напряжение, В", date: "Дата", date_start: "Дата начала",
  area_ha: "Площадь, га", district_id: "Район", lesnichestvo: "Лесничество", aviation_zone: "Зона авиаохраны",
  det_method: "Способ обнаружения", days: "Длительность, дн. (оценка)", means: "Силы тушения", note: "Примечание",
  dist_settl: "До населённого пункта, км", dist_road: "До дороги, м", dist_water: "До воды, м",
  elev: "Высота, м", slope: "Уклон, °", month: "Месяц"
};
const VAL_RU = {
  city: "город", town: "город (малый)", village: "деревня, село", hamlet: "посёлок, хутор",
  motorway: "автомагистраль", trunk: "магистраль", primary: "главная", secondary: "второстепенная",
  tertiary: "местная", unclassified: "прочая", residential: "жилая", track: "грунтовая (полевая, лесная)",
  asphalt: "асфальт", paved: "твёрдое", unpaved: "без покрытия", gravel: "гравий", ground: "грунт",
  dirt: "грунт", concrete: "бетон", compacted: "уплотнённый грунт", sand: "песок",
  river: "река", stream: "ручей", canal: "канал", lake: "озеро", reservoir: "водохранилище", pond: "пруд",
  water: "водоём", wood: "лес", forest: "лес", aerodrome: "аэродром", rail: "железная дорога", line: "линия электропередачи"
};
const POLY = ["match", ["geometry-type"], ["Polygon", "MultiPolygon"], true, false];
const LINE = ["match", ["geometry-type"], ["LineString", "MultiLineString"], true, false];
const LAYER_SPECS = {
  forest: [{ id: "forest", type: "fill", paint: { "fill-color": "#2e7d32", "fill-opacity": 0.25 } }],
  water: [
    { id: "water-fill", type: "fill", filter: POLY, paint: { "fill-color": "#90caf9", "fill-opacity": 0.5 } },
    { id: "water-line", type: "line", filter: LINE, paint: { "line-color": "#1565c0", "line-width": ["match", ["get", "waterway"], "river", 2.0, "stream", 1.0, 1.2] } }],
  roads: [{ id: "roads", type: "line", layout: { "line-cap": "round" }, paint: { "line-color": "#37474f", "line-width": ["match", ["get", "highway"], ["motorway", "trunk"], 3.0, "primary", 2.2, "secondary", 1.6, "tertiary", 1.2, 0.8] } }],
  rail: [{ id: "rail", type: "line", paint: { "line-color": "#424242", "line-width": 1.5, "line-dasharray": [6, 4] } }],
  power: [{ id: "power", type: "line", paint: { "line-color": "#6a1b9a", "line-width": 1, "line-dasharray": [2, 4] } }],
  settlements: [{ id: "settlements", type: "circle", paint: { "circle-color": "#ffffff", "circle-stroke-color": "#000000", "circle-stroke-width": 1.2, "circle-radius": ["step", ["get", "population"], 3, 1000, 4, 10000, 6, 100000, 8] } }],
  airports: [{ id: "airports", type: "circle", paint: { "circle-color": "#ffffff", "circle-stroke-color": "#0d47a1", "circle-stroke-width": 2, "circle-radius": 6 } }],
  burned: [
    { id: "burned", type: "fill", filter: POLY, paint: { "fill-color": "#ff8a65", "fill-opacity": 0.4 } },
    { id: "burned-line", type: "line", filter: POLY, paint: { "line-color": "#bf360c", "line-width": 1 } }],
  fires: [{ id: "fires", type: "circle", paint: { "circle-color": "#ff5252", "circle-stroke-color": "#b71c1c", "circle-stroke-width": 1, "circle-radius": 4 } }]
};
const BASE_RANK = { forest: 3, "water-fill": 4, "water-line": 5, roads: 6, rail: 7, power: 8,
                    settlements: 9, airports: 10, burned: 11, "burned-line": 11.5, fires: 12,
                    "region-line": 13, "district-line": 14 };
const INTERACTIVE = ["forest", "water-fill", "water-line", "roads", "rail", "power",
                     "settlements", "airports", "burned", "burned-line", "fires"];
let map;

function fmtDate(s){if(!s)return"";const p=s.split("-");return p[2]+"-"+p[1]+"-"+p[0].slice(2);}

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
function today(){const d=new Date();return d.getFullYear()+"-"+String(d.getMonth()+1).padStart(2,"0")+"-"+String(d.getDate()).padStart(2,"0");}
function addDays(s, d) {
  const dt = new Date(s + "T00:00:00Z");
  dt.setUTCDate(dt.getUTCDate() + d);
  return dt.toISOString().slice(0, 10);
}
function eachCoord(g, cb) {
  if (!g) return;
  const c = g.coordinates;
  if (g.type === "Point") cb(c);
  else if (g.type === "MultiPoint" || g.type === "LineString") c.forEach(cb);
  else if (g.type === "MultiLineString" || g.type === "Polygon") c.forEach(r => r.forEach(cb));
  else if (g.type === "MultiPolygon") c.forEach(p => p.forEach(r => r.forEach(cb)));
}
function bbox(gj) {
  let w = 180, s = 90, e = -180, n = -90;
  const fs = gj.features || [gj];
  for (const f of fs) eachCoord(f.geometry || f, c => {
    if (c[0] < w) w = c[0]; if (c[0] > e) e = c[0];
    if (c[1] < s) s = c[1]; if (c[1] > n) n = c[1];
  });
  return [[w, s], [e, n]];
}
function riskRank() {
  const v = state.placeAfter;
  if (!v) return 2;
  const m = { forest: 3, water: 4, roads: 6, rail: 7, power: 8, settlements: 9,
              airports: 10, fires: 12, relief: 1, burned: 11 };
  return (m[v] ?? 2) - 0.5;
}
function rank(id) {
  if (id.startsWith("relief")) return 1;
  if (id.startsWith("risk")) return riskRank();
  return BASE_RANK[id] ?? 0;
}
function reorder() {
  const ids = map.getStyle().layers.map(l => l.id).filter(id => id !== "osm" && id !== "sat");
  ids.sort((a, b) => rank(a) - rank(b));
  for (const id of ids) map.moveLayer(id);
}
function ruValue(key, p) {
  let v = key === "name" ? (p["name:ru"] || p.name) : p[key];
  if (v === null || v === undefined || v === "") return null;
  if (key === "district_id") return (state.districts.find(d => d.id === +v) || {}).name || null;
  if (key === "date" || key === "date_start") return String(v).split("-").reverse().join(".");
  if (VAL_RU[v]) return VAL_RU[v];
  // латиницу без перевода не показываем
  return /[a-z]/i.test(v) && !/[а-яё]/i.test(v) ? null : v;
}
function popupHtml(p, layerId) {
  const title = LAYER_RU[layerId.split("-")[0]] || "Объект";
  const rows = Object.entries(ATTR_RU).map(([k, label]) => [label, ruValue(k, p || {})])
    .filter(([, v]) => v !== null).map(([label, v]) => `<tr><td><b>${label}</b></td><td>${escapeHtml(v)}</td></tr>`);
  return `<b>${title}</b><table>${rows.join("")}</table>`;
}
function escapeHtml(v) { return String(v).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
function removeGeoJson(name) {
  for (const s of LAYER_SPECS[name] || []) if (map.getLayer(s.id)) map.removeLayer(s.id);
  if (map.getSource("src_" + name)) map.removeSource("src_" + name);
}
function addGeoJson(name, gj) {
  removeGeoJson(name);
  map.addSource("src_" + name, { type: "geojson", data: gj });
  for (const s of LAYER_SPECS[name]) {
    const layer = { id: s.id, type: s.type, source: "src_" + name, paint: s.paint };
    if (s.filter) layer.filter = s.filter;
    if (s.layout) layer.layout = s.layout;
    map.addLayer(layer);
  }
  reorder();
}
function removeImage(id) {
  if (map.getLayer(id)) map.removeLayer(id);
  if (map.getSource(id)) map.removeSource(id);
}
function addImage(id, url, b, opacity) {
  removeImage(id);
  map.addSource(id, { type: "image", url, coordinates: [[b[0], b[3]], [b[2], b[3]], [b[2], b[1]], [b[0], b[1]]] });
  map.addLayer({ id, type: "raster", source: id, paint: { "raster-opacity": opacity, "raster-fade-duration": 0, "raster-resampling": "nearest" } });
}
function registerLayerEvents() {
  for (const id of INTERACTIVE) {
    map.on("click", id, e => {
      if (!e.features || !e.features.length) return;
      new maplibregl.Popup({ maxWidth: "340px" }).setLngLat(e.lngLat)
        .setHTML(popupHtml(e.features[0].properties, id)).addTo(map);
    });
    map.on("mouseenter", id, () => { map.getCanvas().style.cursor = "pointer"; });
    map.on("mouseleave", id, () => { map.getCanvas().style.cursor = ""; });
  }
}

let whyPopup = null, whyTimer = null, whySeq = 0;
function hideTip() {
  whySeq++; clearTimeout(whyTimer);
  if (whyPopup) { whyPopup.remove(); whyPopup = null; }
}
function closeWhy() { hideTip(); $("#whyCard").classList.add("hidden"); }
function whyHtml(r) {
  const level = r.prob >= 0.5 ? "высокий риск" : "повышенный риск";
  const list = r.factors.map(f => `<li><div class="why-row"><span>${f.title}</span><b>${f.share}%</b></div>
    <div class="why-bar"><i style="width:${f.share}%"></i></div><small>${f.details.join(" · ")}</small></li>`).join("");
  return `<button class="why-close" onclick="closeWhy()" aria-label="Закрыть">×</button>
    <div class="why-prob">${Math.round(r.prob * 100)}%<span>${level}</span></div>
    <p>Вероятная причина: <b>${r.factors[0].cause}</b></p>
    <h4>Вклад факторов в повышение риска</h4><ul>${list}</ul>
    <small>Проценты показывают долю каждого фактора среди тех, что повышают риск (вместе около 100%). Это оценка модели, не установленная причина пожара.</small>`;
}
async function showWhy(at, pinned) {
  const seq = ++whySeq;
  try {
    const r = await api(`/api/forecast/jobs/${state.riskJob}/explain?lon=${at.lng}&lat=${at.lat}`);
    if (seq !== whySeq) return;
    if (whyPopup) { whyPopup.remove(); whyPopup = null; }
    if (r.prob === null || !r.factors.length) return;
    if (pinned) {
      const card = $("#whyCard");
      card.innerHTML = whyHtml(r); card.className = "why" + (r.prob >= 0.5 ? " high" : "");
      card.scrollTop = 0;
    } else {
      whyPopup = new maplibregl.Popup({ className: "tip", closeButton: false, closeOnClick: false, offset: 14 })
        .setLngLat(at).setHTML(`<b>${Math.round(r.prob * 100)}% · ${r.factors[0].cause}</b><br>Нажмите, чтобы увидеть все факторы`).addTo(map);
    }
  } catch (e) { if (pinned) toast(e.message, false); }
}
function registerWhyEvents() {
  map.on("mousemove", e => {
    if (!state.riskJob) return;
    hideTip();
    whyTimer = setTimeout(() => showWhy(e.lngLat, false), 250);
  });
  map.on("click", e => {
    if (!state.riskJob) return;
    hideTip();
    const layers = INTERACTIVE.filter(id => map.getLayer(id));
    if (!map.queryRenderedFeatures(e.point, { layers }).length) showWhy(e.lngLat, true);
  });
  map.getCanvas().addEventListener("mouseleave", hideTip);
}

async function init() {
  const me = await api("/api/auth/me");
  state.settings = me.settings;
  $("#userName").textContent = me.full_name || me.login;
  $("#horizon").value = String(me.settings.horizon);
  $("#baseDate").value = today();
  try { state.fireRange = await api("/api/fires/range"); } catch (e) { state.fireRange = { min: "2016-01-01", max: today() }; }
  const mn = state.fireRange.min || "2016-01-01", t = today();
  const fs = $("#fireStart"), fe = $("#fireEnd"), bd = $("#baseDate");
  fs.min = mn; fs.max = t; fe.min = mn; fe.max = t; bd.min = mn; bd.max = t;
  fs.value = mn; fe.value = t;
  map = new maplibregl.Map({
    container: "map",
    style: {
      version: 8,
      sources: {
        osm: { type: "raster", tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"], tileSize: 256, attribution: "© OpenStreetMap" },
        sat: { type: "raster", tiles: ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"], tileSize: 256, attribution: "© Esri" }
      },
      layers: [
        { id: "osm", type: "raster", source: "osm" },
        { id: "sat", type: "raster", source: "sat", layout: { visibility: "none" } }
      ]
    },
    center: [105, 57.5], zoom: 5, attributionControl: false,
    preserveDrawingBuffer: true, doubleClickZoom: false
  });
  map.addControl(new maplibregl.AttributionControl({ compact: true }));
  map.doubleClickZoom.disable();
  bindUI();
  map.on("load", async () => {
    registerLayerEvents();
    registerWhyEvents();
    try { state.districts = await api("/api/geo/districts"); } catch (e) { toast(e.message, false); }
    renderDistricts();
    loadSources();
    await showRegion();
    mountFooter();
  });
}

async function showRegion() {
  if (map.getLayer("region-line")) map.removeLayer("region-line");
  if (map.getSource("region")) map.removeSource("region");
  if (!$("#regionChk").checked) return;
  try {
    const gj = await api("/api/geo/region");
    map.addSource("region", { type: "geojson", data: gj });
    map.addLayer({ id: "region-line", type: "line", source: "region",
      paint: { "line-color": "#1b5e20", "line-width": 2.5 } });
    reorder();
    map.fitBounds(bbox(gj), { padding: 40, duration: 0 });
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
  if (map.getLayer("district-line")) map.removeLayer("district-line");
  if (map.getSource("districts")) map.removeSource("districts");
  if (ids().length) {
    const feats = [];
    for (const id of ids()) {
      if (!state.dgeom[id]) state.dgeom[id] = await api(`/api/geo/districts/${id}`);
      feats.push(state.dgeom[id]);
    }
    const fc = { type: "FeatureCollection", features: feats };
    map.addSource("districts", { type: "geojson", data: fc });
    map.addLayer({ id: "district-line", type: "line", source: "districts",
      paint: { "line-color": "#ef6c00", "line-width": 2 } });
    reorder();
    map.fitBounds(bbox(fc), { padding: 40, duration: 0 });
  }
  for (const name of Object.keys(state.vector)) await reloadVector(name);
  if (state.reliefVar) await showRelief(state.reliefVar);
  if ($("#firesChk").checked) await applyFires();
}

async function reloadVector(name) {
  const chk = document.querySelector(`input[data-layer="${name}"]`);
  if (!chk || !chk.checked) { removeGeoJson(name); delete state.vector[name]; fillPlaceAfter(); return; }
  try {
    const url = `/api/geo/layers/${name}` + (ids().length ? `?districts=${idsParam()}` : "");
    const gj = await api(url);
    state.vector[name] = gj;
    addGeoJson(name, gj);
  } catch (e) { toast(e.message, false); chk.checked = false; }
  fillPlaceAfter();
}

async function showRelief(v) {
  state.relief.forEach(removeImage); state.relief = [];
  state.reliefVar = v;
  if (!v) { $("#legend").classList.add("hidden"); fillPlaceAfter(); return; }
  try {
    if (!state.reliefMeta) state.reliefMeta = await api("/api/rasters/relief/meta");
    const keys = ids().length ? ids().map(String) : ["region"];
    for (const k of keys) {
      const info = (state.reliefMeta.vars[v] || {})[k];
      if (!info) continue;
      const id = "relief_" + k;
      addImage(id, `/api/rasters/relief/${v}/${k}.png`, info.bounds, 0.75);
      state.relief.push(id);
    }
    reorder();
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
  return `start=${$("#fireStart").value}&end=${$("#fireEnd").value}` +
         (ids().length ? `&districts=${idsParam()}` : "");
}
let fireSeq = 0, fireTimer = null;
function scheduleFires() {
  clearTimeout(fireTimer);
  fireTimer = setTimeout(() => {
    const fs = $("#fireStart"), fe = $("#fireEnd");
    if (!fs.value || !fe.value) return;
    fs.value = [fs.min, fs.value, fs.max].sort()[1];
    fe.value = [fe.min, fe.value, fe.max].sort()[1];
    if (fs.value > fe.value) { toast("Начальная дата позже конечной", false); return; }
    $("#firesChk").checked = true;
    applyFires();
  }, 700);
}
async function applyFires() {
  const seq = ++fireSeq;
  ["fires", "burned"].forEach(removeGeoJson);
  state.fires = state.burned = null;
  if (!$("#firesChk").checked) { fillPlaceAfter(); return; }
  try {
    const q = firesQuery();
    const pts = await api(`/api/fires/points?${q}`);
    const brn = await api(`/api/fires/burned?${q}`);
    if (seq !== fireSeq) return;
    state.firesData = pts.features;
    addGeoJson("burned", brn); state.burned = true;
    addGeoJson("fires", pts); state.fires = true;
    toast(`Пожаров по запросу: ${pts.features.length}`);
    if (!$("#drawer").classList.contains("hidden")) showTable();
  } catch (e) { toast(e.message, false); }
  fillPlaceAfter();
}
function showTable() {
  if (!state.firesData) { toast("Сначала примените запрос истории пожаров", false); return; }
  const cols = ["id", "date", "area_ha", "district_id", "dist_settl", "dist_road", "dist_water", "elev", "slope", "month"];
  $("#tblWrap").innerHTML = `<table class="tbl"><tr>${cols.map(c => `<th>${ATTR_RU[c] || c}</th>`).join("")}</tr>` +
    state.firesData.slice(0, 500).map(f =>
      `<tr>${cols.map(c => `<td>${escapeHtml((c === "district_id" ? ruValue(c, f.properties) : f.properties[c]) ?? "")}</td>`).join("")}</tr>`).join("") + "</table>" +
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
async function runRisk(){
  $("#confirmModal").classList.add("hidden");
  const hind=$("#hindcast").checked;
  const t=today();
  let base=hind?($("#baseDate").value||t):t;
  if(base>t)base=t;
  const h=+$("#horizon").value;
  try{
    const t0=Date.now();
    const body={horizon:h,model:"cat",districts:ids(),res:state.settings.risk_res};
    if(hind){body.base_date=base;body.hindcast=true;}
    const {job}=await api("/api/forecast/run",{method:"POST",body:JSON.stringify(body)});
    jobStatus("Расчёт рисков… 0%");
    const j=await poll(`/api/forecast/jobs/${job}`,2000,x=>jobStatus(`Расчёт рисков… ${x.progress||0}%${x.stage?" · "+x.stage:""} · ${fmtElapsed(Date.now()-t0)}`));
    jobStatus("");
    if(j.status!=="done"){toast(j.error||"Ошибка расчёта",false);return;}
    closeWhy();state.risk.forEach(removeImage);state.risk=[];state.riskJob=job;
    state.placeAfter="";$("#placeAfter").value="";
    for(const d of j.result.districts){const id="risk_"+d.id;addImage(id,`/api/forecast/jobs/${job}/png/${d.id}`,d.bounds,0.8);state.risk.push(id);}
    reorder();
    legend(j.result.legend);
    const target=addDays(base,Math.round(h/24));
    $("#forecastInfo").textContent=`Прогноз на ${fmtDate(target)} · база ${fmtDate(base)} · ${h} ч`;
    if(hind){
      $("#fireStart").value=base;
      $("#fireEnd").value=target;
      $("#firesChk").checked=true;
      await applyFires();
      toast(`Режим проверки: показаны реальные пожары окна ${fmtDate(base)}…${fmtDate(target)}`);
    }else{toast(`Карта готова. Нажмите на очаг, чтобы увидеть факторы`);}
  }catch(e){jobStatus("");toast(e.message,false);}
}
function fillPlaceAfter() {
  const active = [...Object.keys(state.vector),
    ...(state.reliefVar ? ["relief"] : []), ...(state.fires ? ["fires", "burned"] : [])];
  $("#placeAfter").innerHTML = `<option value="">(под всеми слоями)</option>` +
    active.map(n => `<option value="${n}">${LAYER_RU[n] || n}</option>`).join("");
}
async function makeReport() {
  const format = $("#reportFormat").value;
  try {
    let dataUrl = "";
    if (format === "pdf" || format === "jpeg") {
      const idle = new Promise(r => map.once("idle", r));
      map.triggerRepaint();
      await idle;
      dataUrl = map.getCanvas().toDataURL("image/jpeg", 0.9);
    }
    const r = await api("/api/storage/report", { method: "POST", body: JSON.stringify({
      name: "map_" + today(), format, data_url: dataUrl, job: state.riskJob || "",
      meta: { horizon: +$("#horizon").value, base_date: $("#baseDate").value, districts: ids() } }) });
    const a = document.createElement("a");
    a.href = r.url; a.download = r.name; document.body.appendChild(a); a.click(); a.remove();
    toast("Отчёт скачан и сохранён в хранилище: " + r.name);
  } catch (e) { toast(e.message, false); }
}
function syncSegments() {
  document.querySelectorAll("#horizonSeg button").forEach(b => b.classList.toggle("on", b.dataset.v === $("#horizon").value));
  if (state.settings) { $("#reportFormat").value = state.settings.export_format; $("#riskRes").value = String(state.settings.risk_res); }
}

function bindUI(){
  document.querySelectorAll("#horizonSeg button").forEach(b=>b.onclick=()=>{$("#horizon").value=b.dataset.v;document.querySelectorAll("#horizonSeg button").forEach(x=>x.classList.toggle("on",x===b));saveSettings({horizon:+b.dataset.v});});
  $("#districtSearch").oninput=e=>{const q=e.target.value.toLowerCase();document.querySelectorAll("#districtList label").forEach(l=>l.classList.toggle("hidden",!l.textContent.toLowerCase().includes(q)));};
  syncSegments();
  const bd=$("#baseDate"),hc=$("#hindcast"),fs=$("#fireStart"),fe=$("#fireEnd");
  const mn=()=>(state.fireRange&&state.fireRange.min)||"2016-01-01";
  const clampFire=()=>{const t=today(),m=mn();if(fs.value){if(fs.value<m)fs.value=m;if(fs.value>t)fs.value=t;}if(fe.value){if(fe.value<m)fe.value=m;if(fe.value>t)fe.value=t;}};
  const syncDate=()=>{const t=today(),m=mn();bd.max=t;bd.min=m;if(!hc.checked){bd.value=t;bd.disabled=true;fs.value=m;fe.value=t;clampFire();if($("#firesChk").checked)applyFires();}else{bd.disabled=false;if(!bd.value||bd.value>t)bd.value=t;if(bd.value<m)bd.value=m;}};
  hc.onchange=syncDate;
  bd.onchange=()=>{const t=today(),m=mn();if(bd.value>t)bd.value=t;if(bd.value<m)bd.value=m;};
  fs.onchange=scheduleFires;
  fe.onchange=scheduleFires;
  $("#fireStartBtn").onclick=()=>{fs.value=mn();scheduleFires();};
  $("#fireEndBtn").onclick=()=>{fe.value=today();scheduleFires();};
  syncDate();
  $("#zin").onclick=()=>map.zoomIn();
  $("#zout").onclick=()=>map.zoomOut();
  $("#layersBtn").onclick=()=>$("#layersPop").classList.toggle("hidden");
  document.querySelectorAll('input[name="base"]').forEach(r=>r.onchange=()=>{const osm=r.value==="osm";map.setLayoutProperty("osm","visibility",osm?"visible":"none");map.setLayoutProperty("sat","visibility",osm?"none":"visible");});
  document.querySelectorAll("input[data-layer]").forEach(ch=>ch.onchange=()=>reloadVector(ch.dataset.layer));
  document.querySelectorAll('input[name="relief"]').forEach(r=>r.onchange=()=>showRelief(r.value));
  $("#regionChk").onchange=showRegion;
  $("#firesChk").onchange=applyFires;
  $("#tableBtn").onclick=showTable;
  $("#drawerClose").onclick=()=>$("#drawer").classList.add("hidden");
  $("#csvBtn").onclick=()=>{window.open(`/api/fires/points?${firesQuery()}&format=csv&save=1`);};
  $("#wxLoad").onclick=loadWeather;
  $("#riskBtn").onclick=()=>{const r=+state.settings.risk_res;const n=ids().length||state.districts.length;$("#confirmText").textContent=`Карта ${resLabel(r)}/пиксель · районов: ${n}. Расчёт может потребовать времени.`;$("#confirmHint").textContent=(r<=0.001&&n>1)?"100 м для нескольких районов — очень тяжёлый расчёт. Рекомендуется 500 м — 1 км в настройках.":"";$("#confirmModal").classList.remove("hidden");};
  $("#confirmYes").onclick=runRisk;
  $("#confirmNo").onclick=()=>$("#confirmModal").classList.add("hidden");
  $("#placeAfter").onchange=()=>{state.placeAfter=$("#placeAfter").value;reorder();toast(state.placeAfter?`Карта рисков размещена под слоем «${LAYER_RU[state.placeAfter]||state.placeAfter}»`:"Карта рисков размещена под всеми слоями");};
  $("#reportBtn").onclick=makeReport;
  $("#riskRes").onchange=()=>saveSettings({risk_res:+$("#riskRes").value});
  $("#reportFormat").onchange=()=>saveSettings({export_format:$("#reportFormat").value});
  window.addEventListener("hashchange",showPage);
  document.querySelectorAll("header.top nav a, header.top .brand").forEach(a=>a.onclick=e=>{
    e.preventDefault();
    const page=a.getAttribute("href").slice(1).replace(".html","");
    location.hash=page==="app"?"":page;
  });
  showPage();
}
async function saveSettings(change) {
  Object.assign(state.settings, change);
  try { await api("/api/auth/settings", { method: "PUT", body: JSON.stringify(change) }); }
  catch (e) { toast(e.message, false); }
}
// Разделы открываются поверх карты: сама карта не перезагружается и ничего не теряет
function showPage() {
  const page = location.hash.slice(1), known = ["data", "methods", "storage", "cabinet"].includes(page);
  const view = $("#pageView");
  view.classList.toggle("hidden", !known);
  if (known) view.contentWindow.location.replace(`/${page}.html`);
  document.querySelectorAll("header.top nav a").forEach(a =>
    a.classList.toggle("on", a.getAttribute("href") === `/${known ? page : "app"}.html`));
}
init();
