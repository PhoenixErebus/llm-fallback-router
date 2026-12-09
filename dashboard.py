DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>llm-fallback-router Dashboard</title>
<style>
  :root {
    --bg: #0b1020; --panel: #131a2e; --border: #24304f;
    --text: #e6ecff; --muted: #94a3c7; --accent: #6366f1;
    --ok: #22c55e; --warn: #f59e0b; --err: #ef4444; --cache: #38bdf8;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); padding: 20px; line-height: 1.45;
  }
  .wrap { max-width: 1180px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 20px; padding-bottom: 14px; border-bottom: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand h1 { font-size: 1.25rem; font-weight: 700; letter-spacing: -0.01em; }
  .pill {
    font-size: 0.75rem; font-weight: 600; padding: 3px 9px; border-radius: 999px;
    background: rgba(99,102,241,0.18); color: #a5b4fc; border: 1px solid rgba(99,102,241,0.35);
  }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  input[type="password"] {
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 10px; font-size: 0.82rem; width: 175px;
  }
  button {
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 12px; font-size: 0.82rem; font-weight: 600;
    cursor: pointer; transition: border-color 0.15s, background 0.15s;
  }
  button:hover { border-color: var(--accent); background: #1a2340; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  button.primary:hover { background: #4f46e5; }
  .grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px; margin-bottom: 20px;
  }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px;
  }
  .card .label { font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
  .card .val { font-size: 1.55rem; font-weight: 700; margin-top: 6px; font-variant-numeric: tabular-nums; }
  .section {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px; margin-bottom: 18px; overflow-x: auto;
  }
  .section-head {
    display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;
  }
  .section h2 { font-size: 0.98rem; font-weight: 600; }
  .muted { color: var(--muted); font-size: 0.82rem; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }
  th { color: var(--muted); font-weight: 600; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; }
  td.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.8rem; }
  tr:last-child td { border-bottom: none; }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
  }
  .b-ok { background: rgba(34,197,94,0.16); color: var(--ok); }
  .b-warn { background: rgba(245,158,11,0.16); color: var(--warn); }
  .b-err { background: rgba(239,68,68,0.16); color: var(--err); }
  .b-cache { background: rgba(56,189,248,0.16); color: var(--cache); }
  #banner {
    display: none; margin-bottom: 14px; padding: 10px 14px; border-radius: 8px;
    background: rgba(239,68,68,0.14); border: 1px solid rgba(239,68,68,0.35);
    color: #fca5a5; font-size: 0.85rem;
  }
  footer { text-align: center; color: var(--muted); font-size: 0.78rem; margin-top: 12px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <h1>llm-fallback-router</h1>
      <span class="pill" id="versionPill">v1.0.0</span>
      <span class="pill" id="strategyPill">strategy: priority</span>
    </div>
    <div class="controls">
      <input type="password" id="apiKeyInput" placeholder="Proxy API key (optional)">
      <button onclick="refreshAll()">Refresh</button>
      <button onclick="reloadConfig()">Reload Config</button>
      <button class="primary" onclick="resetRouter()">Reset Cache &amp; Cooldowns</button>
    </div>
  </header>

  <div id="banner"></div>

  <div class="grid">
    <div class="card"><div class="label">Total Requests</div><div class="val" id="kpiReqs">0</div></div>
    <div class="card"><div class="label">Cache Hits</div><div class="val" id="kpiCache">0</div></div>
    <div class="card"><div class="label">Estimated Spend</div><div class="val" id="kpiSpend">$0.000000</div></div>
    <div class="card"><div class="label">Ready Providers</div><div class="val" id="kpiReady">0 / 0</div></div>
  </div>

  <div class="section">
    <div class="section-head">
      <h2>Providers</h2>
      <span class="muted" id="lastUpdated">Auto-refreshing every 3s</span>
    </div>
    <table>
      <thead>
        <tr>
          <th>Provider</th><th>Status</th><th>Requests</th><th>Success</th>
          <th>Failures</th><th>Cache Hits</th><th>Avg Latency</th><th>Tokens</th><th>Spend (USD)</th>
        </tr>
      </thead>
      <tbody id="providersBody"><tr><td colspan="9" class="muted">Loading...</td></tr></tbody>
    </table>
  </div>

  <div class="section">
    <div class="section-head">
      <h2>Recent Requests</h2>
      <span class="muted" id="logCount">0 events</span>
    </div>
    <table>
      <thead>
        <tr>
          <th>Time</th><th>Status</th><th>Provider</th><th>Model</th>
          <th>Latency</th><th>Tokens</th><th>Cost</th><th>Detail</th>
        </tr>
      </thead>
      <tbody id="logsBody"><tr><td colspan="8" class="muted">No requests yet.</td></tr></tbody>
    </table>
  </div>

  <footer>Zero-dependency local OpenAI proxy &bull; Phoenix who?</footer>
</div>
<script>
const keyInput = document.getElementById("apiKeyInput");
keyInput.value = sessionStorage.getItem("router_api_key") || "";
keyInput.addEventListener("input", () => {
  sessionStorage.setItem("router_api_key", keyInput.value.trim());
});

function esc(str) {
  return String(str == null ? "" : str)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;")
    .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function authHeaders() {
  const k = keyInput.value.trim();
  return k ? { "Authorization": "Bearer " + k } : {};
}

function showBanner(msg) {
  const el = document.getElementById("banner");
  if (!msg) { el.style.display = "none"; el.textContent = ""; return; }
  el.textContent = msg;
  el.style.display = "block";
}

async function apiFetch(url, opts = {}) {
  const res = await fetch(url, { ...opts, headers: { ...authHeaders(), ...(opts.headers || {}) } });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = (data.error && data.error.message) || ("HTTP " + res.status);
    throw new Error(msg);
  }
  return data;
}

async function refreshAll() {
  try {
    const [stats, logsData] = await Promise.all([apiFetch("/stats"), apiFetch("/logs")]);
    showBanner("");
    if (stats.version) document.getElementById("versionPill").textContent = "v" + stats.version;
    if (stats.strategy) document.getElementById("strategyPill").textContent = "strategy: " + stats.strategy;

    const providers = stats.providers || {};
    const names = Object.keys(providers);
    let totalReqs = 0, readyCount = 0;
    const rows = names.map(name => {
      const s = providers[name];
      totalReqs += s.requests || 0;
      const inCd = (s.cooldown_remaining_s || 0) > 0;
      if (!inCd) readyCount += 1;
      const statusHtml = inCd
        ? `<span class="badge b-warn">COOLDOWN ${esc(s.cooldown_remaining_s)}s</span>`
        : `<span class="badge b-ok">READY</span>`;
      return `<tr>
        <td class="mono">${esc(name)}</td>
        <td>${statusHtml}</td>
        <td>${esc(s.requests)}</td>
        <td>${esc(s.successes)}</td>
        <td>${esc(s.failures)}</td>
        <td>${esc(s.cache_hits)}</td>
        <td class="mono">${esc(s.avg_latency_ms)} ms</td>
        <td class="mono">${esc(s.total_tokens)}</td>
        <td class="mono">$${Number(s.estimated_cost_usd || 0).toFixed(6)}</td>
      </tr>`;
    });
    document.getElementById("providersBody").innerHTML = rows.length
      ? rows.join("")
      : '<tr><td colspan="9" class="muted">No providers configured.</td></tr>';

    document.getElementById("kpiReqs").textContent = totalReqs;
    document.getElementById("kpiCache").textContent = stats.total_cache_hits || 0;
    document.getElementById("kpiSpend").textContent = "$" + Number(stats.total_spend_usd || 0).toFixed(6);
    document.getElementById("kpiReady").textContent = readyCount + " / " + names.length;

    const logs = logsData.logs || [];
    document.getElementById("logCount").textContent = logs.length + " event(s)";
    const logRows = logs.map(item => {
      let cls = "b-ok";
      if (item.status === "cached") cls = "b-cache";
      else if (item.status === "error") cls = "b-err";
      return `<tr>
        <td class="mono">${esc(item.time)}</td>
        <td><span class="badge ${cls}">${esc(item.status)}</span></td>
        <td class="mono">${esc(item.provider)}</td>
        <td class="mono">${esc(item.model)}</td>
        <td class="mono">${esc(item.latency_ms)} ms</td>
        <td class="mono">${esc(item.tokens)}</td>
        <td class="mono">$${Number(item.cost_usd || 0).toFixed(6)}</td>
        <td class="mono muted">${esc(item.error || "")}</td>
      </tr>`;
    });
    document.getElementById("logsBody").innerHTML = logRows.length
      ? logRows.join("")
      : '<tr><td colspan="8" class="muted">No requests yet.</td></tr>';
    document.getElementById("lastUpdated").textContent = "Updated " + new Date().toLocaleTimeString();
  } catch (err) {
    showBanner("Dashboard fetch error: " + err.message);
  }
}

async function resetRouter() {
  try {
    await apiFetch("/admin/reset", { method: "POST" });
    await refreshAll();
  } catch (err) {
    showBanner("Reset failed: " + err.message);
  }
}

async function reloadConfig() {
  try {
    await apiFetch("/admin/reload", { method: "POST" });
    await refreshAll();
  } catch (err) {
    showBanner("Reload failed: " + err.message);
  }
}

refreshAll();
setInterval(refreshAll, 3000);
</script>
</body>
</html>
"""