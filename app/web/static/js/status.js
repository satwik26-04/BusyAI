// Fills the hero cards from /readyz. Everything shown is real service state, nothing is mocked.
(() => {
  const $ = (name) => document.querySelector(`[data-bind="${name}"]`);
  const MODELS = ["gemini", "groq", "openrouter"];
  const LABELS = { ok: "ok", fail: "unreachable", not_configured: "not configured" };

  function render(data, latencyMs) {
    const checks = Object.values(data.checks || {});
    const passing = checks.filter((c) => c.status === "ok").length;
    $("checks-pct").textContent = checks.length ? `${Math.round((passing / checks.length) * 100)}%` : "--";

    const line = $("status-text").parentElement;
    const anyFail = checks.some((c) => c.status === "fail");
    line.dataset.state = anyFail ? "fail" : passing === checks.length ? "ok" : "idle";
    $("status-text").textContent = anyFail
      ? "A dependency is failing"
      : passing === checks.length
        ? "All checks passing"
        : `Ready, ${checks.length - passing} not configured yet`;

    const db = data.checks?.database;
    $("db").textContent = db ? (db.latency_ms != null ? `${LABELS[db.status]} · ${db.latency_ms} ms` : LABELS[db.status]) : "–";
    $("latency").textContent = `${Math.round(latencyMs)}ms`;

    const chain = data.model_chain || [];
    $("models-count").textContent = `${chain.length}/${MODELS.length}`;
    for (const name of MODELS) {
      document.querySelector(`[data-model="${name}"]`)?.classList.toggle("is-off", !chain.includes(name));
    }
  }

  async function refresh() {
    const started = performance.now();
    try {
      const res = await fetch("/readyz", { cache: "no-store" });
      render(await res.json(), performance.now() - started);
    } catch {
      const line = $("status-text").parentElement;
      line.dataset.state = "fail";
      $("status-text").textContent = "Service unreachable";
    }
  }

  refresh();
  setInterval(refresh, 30000);
})();
