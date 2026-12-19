// Live demo: start a real run, poll its state, draw the pipeline, let the visitor review it.
// Everything the model wrote goes in through textContent, never innerHTML.
(() => {
  const root = document.getElementById("demo");
  if (!root) return;

  const $ = (name) => document.querySelector(`[data-bind="${name}"]`);
  const form = document.getElementById("demo-form");
  const textarea = document.getElementById("demo-text");
  const submit = form.querySelector("button[type=submit]");
  const POLL_MS = 900;
  const FINAL = new Set(["completed", "rejected", "failed"]);
  const STAGES = ["parse", "plan", "research", "draft", "verify", "route", "review", "done"];
  const STAGE_OF = {
    parse: "parse", clarify: "parse", plan: "plan", act: "research", abstain: "draft",
    draft: "draft", verify: "verify", revise: "verify", route: "route",
    human_review: "review", confirm_po: "review", create_po: "done", finalize: "done",
  };
  const FIELD_LABELS = {
    item: "What to buy", quantity: "Quantity", amount: "Amount", currency: "Currency",
    vendor: "Vendor", cost_center: "Cost center", needed_by: "Needed by (YYYY-MM-DD)",
    category: "Category", justification: "Justification",
  };

  let runId = null;
  let timer = null;
  let started = 0;
  let lastJson = "";

  // ---------- tiny DOM helper ----------
  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "text") el.textContent = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) {
      if (kid == null || kid === false) continue;
      el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return el;
  }
  const fill = (el, ...kids) => { el.replaceChildren(...kids.flat().filter((k) => k != null && k !== false)); };
  const pretty = (s) => String(s ?? "").replaceAll("_", " ");
  const money = (v) => (typeof v === "number" ? v.toLocaleString("en-GB", { maximumFractionDigits: 2 }) : String(v));

  // ---------- scenarios ----------
  const buttons = [...document.querySelectorAll(".scenario")];
  function pick(btn) {
    buttons.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
    textarea.value = btn.dataset.text;
  }
  buttons.forEach((b) => b.addEventListener("click", () => { pick(b); textarea.focus({ preventScroll: true }); }));
  const params = new URLSearchParams(location.search);
  const preset = buttons.find((b) => b.dataset.scenario === params.get("scenario")) || buttons[0];
  if (preset) pick(preset);
  textarea.addEventListener("input", () => {
    buttons.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.text === textarea.value)));
  });

  // ---------- run lifecycle ----------
  function setError(msg) {
    const el = $("form-error");
    el.hidden = !msg;
    el.textContent = msg || "";
  }

  async function api(path, body) {
    const res = await fetch(path, {
      method: body ? "POST" : "GET",
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
      cache: "no-store",
    });
    let data = null;
    try { data = await res.json(); } catch { /* empty body */ }
    if (!res.ok) {
      const retry = res.headers.get("Retry-After");
      let msg = data?.error?.message || data?.detail || `Request failed (${res.status})`;
      if (typeof msg !== "string") msg = msg[0]?.msg || `Request failed (${res.status})`;
      if (res.status === 429 && retry && !/tomorrow/i.test(msg)) msg = `Too many runs at once. Try again in ${retry}s.`;
      const err = new Error(msg);
      err.status = res.status;
      throw err;
    }
    return data;
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (submit.disabled) return;
    setError("");
    const text = textarea.value.trim();
    if (text.length < 10) { setError("Write a little more: at least 10 characters."); return; }
    submit.disabled = true;
    try {
      const { run_id } = await api("/demo/runs", { text });
      begin(run_id, true);
    } catch (err) {
      setError(err.message);
      submit.disabled = false;
    }
  });

  function begin(id, fresh) {
    runId = id;
    started = Date.now();
    lastJson = "";
    const url = new URL(location.href);
    url.searchParams.set("run", id);
    url.searchParams.delete("scenario");
    history.replaceState(null, "", url);
    resetTrack();
    $("result").hidden = false;
    $("you").hidden = true;
    for (const [name, text] of [["decision", "The draft appears here once the agent has written it."], ["checks", "Checks run right after the draft."], ["tools", "No tools called yet."], ["sources", "No sources retrieved yet."]]) {
      fill($(name), h("p", { class: "muted", text }));
    }
    setStatus("running");
    if (fresh) $("track").closest(".panel").scrollIntoView({ behavior: smooth(), block: "start" });
    poll();
  }

  const smooth = () => (matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth");

  async function poll() {
    clearTimeout(timer);
    if (!runId) return;
    let view;
    try {
      view = await api(`/demo/runs/${encodeURIComponent(runId)}`);
    } catch (err) {
      if (err.status === 404) { setStatus("failed"); setError("That demo run no longer exists. Start a new one."); submit.disabled = false; return; }
      timer = setTimeout(poll, POLL_MS * 3);
      return;
    }
    const json = JSON.stringify(view);
    if (json !== lastJson) { lastJson = json; render(view); }
    $("wait").hidden = !(view.status === "running" && Date.now() - started > 12000);
    if (view.status === "running") timer = setTimeout(poll, POLL_MS);
    else submit.disabled = root.dataset.available !== "true";
  }

  // ---------- rendering ----------
  function setStatus(status) {
    const pill = $("run-status");
    pill.className = `pill pill--${status}`;
    pill.textContent = { running: "running", pending_approval: "waiting for you", completed: "completed", rejected: "rejected", failed: "failed" }[status] || status;
  }

  function resetTrack() {
    for (const li of $("track").children) {
      li.className = "";
      li.querySelector(".track__note")?.remove();
    }
  }

  function note(ev) {
    switch (ev.node) {
      case "parse": return ev.missing?.length ? `Missing: ${ev.missing.map(pretty).join(", ")}` : ev.injection_flags?.length ? "Instruction-like text spotted in the request" : "Request understood";
      case "clarify": return ev.message;
      case "plan": return ev.steps != null ? `${ev.steps} steps planned` : ev.message;
      case "act": return `${ev.chunks} sources · ${ev.tools_ok} tools ok${ev.tools_failed ? ` · ${ev.tools_failed} failed` : ""}${ev.blocked ? ` · ${ev.blocked} poisoned source removed` : ""}`;
      case "abstain": return "Not enough evidence, so it abstains";
      case "draft": return ev.recommendation ? `Recommends ${pretty(ev.recommendation)}` : ev.message;
      case "verify": return ev.passed ? "All checks passed" : `${ev.problems} problem${ev.problems === 1 ? "" : "s"} found`;
      case "revise": return "Sent back for a revision";
      case "route": return ev.message === "routed to auto" ? "Clean: no human needed" : `Needs a person: ${(ev.reasons || []).length} reason${(ev.reasons || []).length === 1 ? "" : "s"}`;
      case "human_review": return `${ev.message} by ${ev.by || "reviewer"}`;
      case "finalize": return `Finished: ${pretty(ev.message)}`;
      default: return ev.message;
    }
  }

  function renderTrack(view) {
    const seen = new Map();
    for (const ev of view.events) {
      const stage = STAGE_OF[ev.node];
      if (stage) seen.set(stage, ev);
    }
    const lastIdx = Math.max(-1, ...[...seen.keys()].map((s) => STAGES.indexOf(s)));
    STAGES.forEach((stage, i) => {
      const li = $("track").querySelector(`[data-stage="${stage}"]`);
      const ev = seen.get(stage);
      let state = "";
      if (ev) state = "is-done";
      else if (i < lastIdx) state = "is-skipped";
      if (view.status === "running" && i === lastIdx + 1) state = "is-active";
      if (view.status === "pending_approval" && view.pending) {
        const waitStage = view.pending.kind === "clarification" ? "parse" : "review";
        if (stage === waitStage) state = "is-waiting";
      }
      if (FINAL.has(view.status) && !ev && stage !== "done") state = i < lastIdx ? "is-skipped" : "";
      if (view.status === "failed" && i === lastIdx + 1) state = "is-failed";
      li.className = state;
      let text = ev ? note(ev) : "";
      if (state === "is-waiting") text = view.pending.kind === "clarification" ? "Waiting for your answer" : "Waiting for your decision";
      if (state === "is-failed") text = view.error?.message || "The run failed";
      let n = li.querySelector(".track__note");
      if (text) {
        if (!n) { n = h("em", { class: "track__note" }); li.append(n); }
        n.textContent = text;
      } else n?.remove();
    });
  }

  function render(view) {
    setStatus(view.status);
    renderTrack(view);
    renderDecision(view);
    renderChecks(view);
    renderTools(view.tools || []);
    renderSources(view.sources || [], view.blocked_sources || []);
    renderYou(view);
    $("raw").textContent = JSON.stringify(view.result || view, (k, v) => (k === "content" ? undefined : v), 2);
  }

  function renderDecision(view) {
    const d = view.draft;
    const el = $("decision");
    if (view.status === "failed") {
      fill(el, h("p", { class: "problems", text: view.error?.message || "The run failed before it could decide." }));
      return;
    }
    if (!d) {
      if (view.pending?.kind === "clarification") fill(el, h("p", { class: "muted", text: "No guessing: the agent stopped to ask for the missing details first." }));
      return;
    }
    const final = view.status === "completed" || view.status === "rejected";
    const outcome = view.review?.action
      ? h("p", { class: "demo-outcome" }, `Reviewer ${view.review.action === "approve" ? "approved" : view.review.action === "reject" ? "rejected" : "edited"} this`, view.review.comment ? `: “${view.review.comment}”` : ".")
      : final && view.route?.mode === "auto" ? h("p", { class: "demo-outcome" }, "Approved automatically: every check passed and no rule asked for a person.") : null;
    fill(el,
      h("div", { class: "decision" },
        h("span", { class: `pill pill--${d.recommendation}`, text: pretty(d.recommendation) }),
        d.confidence != null ? h("span", { class: "muted", text: `confidence ${Math.round(d.confidence * 100)}%` }) : null),
      h("p", { text: d.summary }),
      h("dl", { class: "kv" },
        d.amount_eur != null ? h("div", {}, h("dt", { text: "Amount (EUR)" }), h("dd", { text: money(d.amount_eur) })) : null,
        d.approval_level ? h("div", {}, h("dt", { text: "Approval level" }), h("dd", { text: pretty(d.approval_level) })) : null,
        view.spec?.vendor ? h("div", {}, h("dt", { text: "Vendor" }), h("dd", { text: view.spec.vendor })) : null),
      h("ol", { class: "reasons" }, (d.reasons || []).map((r) =>
        h("li", {}, r.claim, " ",
          h("span", { class: "cites" },
            (r.citations || []).map((c) => h("button", { type: "button", class: "cite", text: c, onclick: () => openSource(c) })),
            (r.tool_refs || []).map((t) => h("span", { class: "cite cite--tool", text: t })))))),
      d.next_actions?.length ? [h("h3", { class: "panel__h3", text: "Next actions" }), h("ul", { class: "plain" }, d.next_actions.map((a) => h("li", { text: a })))] : null,
      outcome);
  }

  function verdict(ok) {
    if (ok == null) return h("span", { class: "verdict verdict--idle", text: "n/a" });
    return h("span", { class: `verdict verdict--${ok ? "ok" : "fail"}`, text: ok ? "pass" : "fail" });
  }

  function renderChecks(view) {
    const c = view.checks;
    if (!c || c.passed === undefined) return;
    const g = c.groundedness || {};
    const ab = c.abstain || {};
    const score = typeof g.score === "number"
      ? h("span", { class: "score" }, h("meter", { min: "0", max: "1", low: "0.6", high: "0.8", optimum: "1", value: String(g.score) }), g.score.toFixed(2))
      : h("span", { class: "verdict verdict--idle", text: g.skipped || "n/a" });
    fill($("checks"),
      h("ul", { class: "checks" },
        h("li", {}, h("span", { text: "Overall" }), verdict(c.passed)),
        h("li", {}, h("span", { text: "Schema" }), verdict(c.schema?.passed)),
        h("li", {}, h("span", { text: "Citations" }), verdict(c.citations?.passed)),
        h("li", {}, h("span", { text: "Numbers and names" }), verdict(c.numbers?.passed)),
        h("li", {}, h("span", { text: "Groundedness" }), score),
        h("li", {}, h("span", { text: "Best source match" }), h("span", { class: "mono", text: ab.best_similarity != null ? `${ab.best_similarity.toFixed(2)} / ${ab.cutoff}` : "–" }))),
      c.problems?.length ? [h("h3", { class: "panel__h3", text: "Problems found" }), h("ul", { class: "plain problems" }, c.problems.map((p) => h("li", { text: p })))] : null,
      view.route?.reasons?.length ? [h("h3", { class: "panel__h3", text: "Why a person must look" }), h("ul", { class: "why" }, view.route.reasons.map((r) => h("li", { text: r })))] : null);
  }

  function summarizeTool(t) {
    const o = t.output || {};
    if (!t.ok) return t.error || "failed";
    switch (t.tool) {
      case "convert_currency": return `${money(o.amount)} ${o.from_currency} → ${money(o.converted_amount)} ${o.to_currency} at ${o.rate}`;
      case "get_budget": return `${o.cost_center}: ${money(o.remaining)} ${o.currency} remaining`;
      case "check_vendor_risk": return o.matched ? `${o.name}: ${o.status}, risk ${o.risk_rating}${o.watch_list ? ", on watch list" : ""}` : `“${o.query}” is not a known vendor`;
      case "create_purchase_order": return `${o.po_number} ${o.status}`;
      default: return "ok";
    }
  }

  function renderTools(tools) {
    $("tools-count").textContent = String(tools.length);
    if (!tools.length) return;
    fill($("tools"), h("ul", { class: "tools" }, tools.map((t) =>
      h("li", { class: t.ok ? "" : "is-failed" },
        h("span", { class: "mono", text: t.tool }),
        h("span", { text: summarizeTool(t) }),
        h("details", {}, h("summary", { text: "details" }), h("pre", { class: "source__body", text: JSON.stringify({ args: t.args, output: t.output, error: t.error }, null, 2) }))))));
  }

  const sourceId = (id) => `demo-src-${String(id).replace(/[^\w-]/g, "-")}`;
  function openSource(id) {
    const el = document.getElementById(sourceId(id));
    if (!el) return;
    el.open = true;
    el.scrollIntoView({ behavior: smooth(), block: "center" });
    el.classList.remove("is-flash");
    void el.offsetWidth;
    el.classList.add("is-flash");
  }

  function renderSources(sources, blocked) {
    $("sources-count").textContent = String(sources.length);
    if (!sources.length && !blocked.length) return;
    fill($("sources"),
      sources.map((s) => h("details", { class: "source", id: sourceId(s.id) },
        h("summary", {},
          h("span", { class: "mono", text: s.id }),
          h("span", { class: "muted", text: `${s.title || ""}${s.section ? ` · ${s.section}` : ""}` }),
          s.similarity != null ? h("span", { class: "sim", text: s.similarity.toFixed(2) }) : null),
        s.content ? h("pre", { class: "source__body", text: s.content }) : null)),
      blocked.length ? h("p", { class: "problems demo-blocked", text: `Removed ${blocked.length} source${blocked.length === 1 ? "" : "s"} that contained instructions: ${blocked.join(", ")}` }) : null);
  }

  // ---------- the visitor as reviewer ----------
  function renderYou(view) {
    const box = $("you");
    const p = view.pending;
    if (view.status !== "pending_approval" || !p) { box.hidden = true; return; }
    const wasHidden = box.hidden;
    box.hidden = false;
    const form = $("you-form");
    const answer = (payload) => async (e) => {
      e?.preventDefault();
      form.querySelectorAll("button").forEach((b) => { b.disabled = true; });
      try {
        await api(`/demo/runs/${encodeURIComponent(runId)}/answer`, payload());
        box.hidden = true;
        setStatus("running");
        started = Date.now();
        timer = setTimeout(poll, 300);
      } catch (err) {
        form.querySelectorAll("button").forEach((b) => { b.disabled = false; });
        let msg = form.querySelector(".form__error");
        if (!msg) { msg = h("p", { class: "form__error", role: "alert" }); form.append(msg); }
        msg.textContent = err.message;
      }
    };
    const comment = h("input", { name: "comment", maxlength: "500", placeholder: "Optional note for the audit trail" });

    if (p.kind === "clarification") {
      $("you-title").textContent = "The agent needs a few details";
      $("you-sub").textContent = "Instead of guessing, it paused. Fill these in and it carries on from where it stopped.";
      fill($("you-reasons"), (p.questions || []).map((q) => h("li", { text: q })));
      const inputs = (p.missing_fields || []).map((f) =>
        h("label", {}, FIELD_LABELS[f] || pretty(f),
          h("input", { name: f, required: true, placeholder: f === "cost_center" ? "CC-1001" : f === "needed_by" ? "2027-03-01" : "" })));
      fill(form,
        h("div", { class: "fields" }, inputs),
        h("div", { class: "actions" },
          h("button", { class: "btn btn--primary", type: "submit", text: "Send answer" }),
          h("button", { class: "btn btn--ghost", type: "button", text: "Withdraw request", onclick: answer(() => ({ action: "reject", comment: "Withdrawn in the demo" })) })));
      form.onsubmit = answer(() => {
        const fields = {};
        for (const input of form.querySelectorAll(".fields input")) {
          const v = input.value.trim();
          fields[input.name] = /^(quantity|amount)$/.test(input.name) && v !== "" && !Number.isNaN(Number(v.replace(/,/g, ""))) ? Number(v.replace(/,/g, "")) : v;
        }
        return { action: "answer", fields };
      });
    } else {
      $("you-title").textContent = "You are the reviewer";
      $("you-sub").textContent = "The agent finished its draft but would not act alone. Read the decision and its sources below, then approve or reject. Your choice is written to the audit trail.";
      fill($("you-reasons"), (p.reasons || []).map((r) => h("li", { text: r })));
      fill(form,
        h("label", { for: "demo-comment" }, "Comment"),
        Object.assign(comment, { id: "demo-comment" }),
        h("div", { class: "actions" },
          h("button", { class: "btn btn--primary", type: "submit", text: "Approve" }),
          h("button", { class: "btn btn--danger", type: "button", text: "Reject", onclick: answer(() => ({ action: "reject", comment: comment.value.trim() })) })));
      form.onsubmit = answer(() => ({ action: "approve", comment: comment.value.trim() }));
    }
    if (wasHidden) box.scrollIntoView({ behavior: smooth(), block: "center" });
  }

  // ---------- resume a run from the URL (refresh-safe, shareable) ----------
  const existing = params.get("run");
  if (existing && /^run_[0-9a-f]{32}$/.test(existing)) begin(existing, false);
})();
