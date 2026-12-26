async function api(path, opts = {}) {
  const r = await fetch(path, { credentials: "same-origin",
    headers: { "Content-Type": "application/json" }, ...opts });
  const ct = r.headers.get("content-type") || "";
  const data = ct.includes("json") ? await r.json() : await r.text();
  if (r.status === 401) { window.top.location.href = "/index.html"; throw new Error("Требуется вход"); }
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
  window.top.location.href = "/index.html";
}
const FOOTER = `<footer class="site-footer">
<div>© Алтайский государственный университет · <a href="https://asu.ru" target="_blank" rel="noopener">АлтГУ</a> · <a href="https://www.math.asu.ru/" target="_blank" rel="noopener">ИМИТ</a></div>
<div class="sub">Лесной дозор — веб-сервис оценки и прогноза пожароопасности</div>
</footer>`;
function mountFooter() { document.body.insertAdjacentHTML("beforeend", FOOTER); }
if (window.self !== window.top) {
  document.documentElement.classList.add("embed");
  document.addEventListener("click", e => {
    if (e.target.closest('a[href="/app.html"]')) { e.preventDefault(); window.parent.location.hash = ""; }
  });
}
