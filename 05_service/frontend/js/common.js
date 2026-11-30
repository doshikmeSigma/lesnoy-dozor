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
  setTimeout(() => t.remove(), 5000);
}
async function logout() {
  await api("/api/auth/logout", { method: "POST" });
  location.href = "/index.html";
}
const FOOTER = `<footer class="bottom">
  <span>© Алтайский государственный университет</span>
  <a href="https://asu.ru" target="_blank">АлтГУ</a>
  <a href="https://asu.ru/university/structure/institutes/imt/" target="_blank">ИМИТ АлтГУ</a>
  <span class="muted">Лесной дозор — прототип веб-сервиса оценки и прогноза пожароопасности</span>
</footer>`;
function mountFooter() { document.body.insertAdjacentHTML("beforeend", FOOTER); }