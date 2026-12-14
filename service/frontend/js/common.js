async function api(path, opts = {}) {
  const r = await fetch(path, { credentials: "same-origin",
    headers: { "Content-Type": "application/json" }, ...opts });
  const ct = r.headers.get("content-type") || "";
  const data = ct.includes("json") ? await r.json() : await r.text();
  if (r.status === 401) { location.href = "/index.html"; throw new Error("Требуется вход"); }
  if (!r.ok) throw new Error((data && data.detail) || r.statusText);
  return data;
}
function toast(msg, ok = true) {
  const t = document.createElement("div");
  t.className = "toast" + (ok ? "" : " err"); t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 6000);
}
async function logout() {
  await api("/api/auth/logout", { method: "POST" });
  location.href = "/index.html";
}
const ICON_ASU = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 21h18M4 21V10l8-6 8 6v11M9 21v-6h6v6"/></svg>`;
const ICON_IMIT = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 5H7l6 7-6 7h11"/></svg>`;
const FOOTER = `<footer class="bottom">
  <span>© Алтайский государственный университет</span>
  <a href="https://asu.ru" target="_blank" style="display:inline-flex;align-items:center;gap:4px">${ICON_ASU}АлтГУ</a>
  <a href="https://www.math.asu.ru/" target="_blank" style="display:inline-flex;align-items:center;gap:4px">${ICON_IMIT}ИМИТ</a>
  <span class="muted">Лесной дозор — веб-сервис оценки и прогноза пожароопасности</span>
</footer>`;
function mountFooter() { document.body.insertAdjacentHTML("beforeend", FOOTER); }