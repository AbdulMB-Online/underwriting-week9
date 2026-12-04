"use strict";

const tableBody = document.getElementById("cases");
const filter = document.getElementById("filter");

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function badge(text) {
  return el("span", text, "badge " + text);
}

function section(title, ...children) {
  const box = el("div");
  box.append(el("h3", title), ...children);
  return box;
}

function pre(value) {
  return el("pre", JSON.stringify(value, null, 2));
}

function list(items) {
  const ul = el("ul");
  for (const item of items) ul.append(el("li", item));
  return ul;
}

function table(headers, rows) {
  const t = el("table");
  const head = el("tr");
  for (const h of headers) head.append(el("th", h));
  t.append(head);
  for (const cells of rows) {
    const row = el("tr");
    for (const cell of cells) {
      const td = el("td");
      td.append(cell instanceof Node ? cell : document.createTextNode(String(cell ?? "")));
      row.append(td);
    }
    t.append(row);
  }
  return t;
}

function showError(message) {
  document.getElementById("error").textContent = message;
}

// True when the response was a failure that has been dealt with (the caller should stop).
function failed(response, what) {
  if (response.status === 401 || response.status === 403) {
    window.location.href = "/"; // no session, or not an underwriter: sign in again
    return true;
  }
  if (!response.ok) {
    showError("Could not load " + what + " (error " + response.status + "). Please try again.");
    return true;
  }
  showError("");
  return false;
}

async function loadCases() {
  const query = filter.value ? "?status=" + encodeURIComponent(filter.value) : "";
  let response;
  try {
    response = await fetch("/cases" + query);
  } catch (e) {
    showError("Could not reach the server.");
    return;
  }
  if (failed(response, "the cases")) return;
  const cases = await response.json();
  const rows = cases.map((c) => {
    const row = el("tr", undefined, "row");
    const outcome = el("td");
    if (c.outcome) outcome.append(badge(c.outcome));
    const status = el("td");
    status.append(badge(c.status));
    const flags = el("td");
    if (c.used_fallback) flags.append(el("span", "fallback model", "badge flag"));
    row.append(
      el("td", c.application_id),
      status,
      outcome,
      el("td", c.risk_score === null ? "" : c.risk_score + " (" + c.risk_tier + ")"),
      el("td", c.submitted_by || "unknown"),
      el("td", new Date(c.created_at).toLocaleString()),
      flags,
    );
    row.addEventListener("click", () => openCase(c.case_id));
    return row;
  });
  tableBody.replaceChildren(...rows);
  document.getElementById("cases-empty").textContent = cases.length ? "" : "No cases.";
}

function decisionSection(decision) {
  if (!decision) return section("Decision", el("p", "No decision: the case did not complete.", "muted"));
  const parts = [badge(decision.outcome), el("p", decision.rationale)];
  if (decision.reasons.length) parts.push(el("h4", "Reasons"), list(decision.reasons));
  if (decision.conditions.length) parts.push(el("h4", "Conditions"), list(decision.conditions));
  if (decision.adverse_action_codes.length) {
    parts.push(el("h4", "Adverse action codes"), list(decision.adverse_action_codes));
  }
  if (decision.guardrail_override) parts.push(el("p", "A guardrail changed the recommended outcome.", "muted"));
  return section("Decision", ...parts);
}

function riskSection(risk) {
  if (!risk) return section("Risk score", el("p", "Not scored.", "muted"));
  const rows = risk.factors.map((f) => [f.factor, f.points, f.explanation]);
  const parts = [el("p", "Score " + risk.score + ", tier " + risk.tier + " (scorecard " + risk.scorecard_version + ")")];
  if (risk.explanation) parts.push(el("p", risk.explanation));
  parts.push(table(["Factor", "Points", "Explanation"], rows));
  if (risk.referral_triggers.length) {
    parts.push(el("h4", "Referral triggers"), list(risk.referral_triggers.map((t) => t.code + ": " + t.description)));
  }
  return section("Risk score and factors", ...parts);
}

function traceSection(spans) {
  const rows = spans.map((s) => [
    s.agent_name,
    s.status + (s.attempt > 1 ? " (attempt " + s.attempt + ")" : ""),
    s.model || "",
    s.fallback ? "fallback" : "",
    s.duration_ms + " ms",
    s.input_tokens + " in / " + s.output_tokens + " out",
    s.error || "",
  ]);
  const details = spans.map((s) => {
    const d = el("details");
    d.append(el("summary", s.agent_name + " input and output"), pre({ input: s.input, output: s.output }));
    return d;
  });
  return section("Trace", table(["Step", "Status", "Model", "Flag", "Time", "Tokens", "Error"], rows), ...details);
}

async function openCase(caseId) {
  let caseResponse, traceResponse;
  try {
    [caseResponse, traceResponse] = await Promise.all([
      fetch("/cases/" + caseId),
      fetch("/cases/" + caseId + "/trace"),
    ]);
  } catch (e) {
    showError("Could not reach the server.");
    return;
  }
  if (failed(caseResponse, "the case")) return;
  const c = await caseResponse.json();
  const spans = traceResponse.ok ? await traceResponse.json() : [];
  document.getElementById("detail-title").textContent =
    "Case " + c.application_id + " (v" + c.version + (c.is_current ? "" : ", superseded") + ")";

  const parts = [];
  const head = el("p", "Status ");
  head.append(badge(c.status), document.createTextNode(" submitted by " + (c.submitted_by || "unknown")));
  parts.push(head);
  if (c.escalation_reason) parts.push(section("Escalation reason", el("p", c.escalation_reason)));
  if (c.fallback_models.length) {
    parts.push(section("Fallback model used", el("p", "Answered by: " + c.fallback_models.join(", "), "badge flag")));
  }
  parts.push(decisionSection(c.decision), riskSection(c.risk));
  parts.push(section("Enrichment", c.enrichment ? pre(c.enrichment) : el("p", "None.", "muted")));
  parts.push(section("Submitted application", pre(c.raw_application)));
  parts.push(traceSection(spans));

  document.getElementById("detail").replaceChildren(...parts);
  const card = document.getElementById("detail-card");
  card.hidden = false;
  card.scrollIntoView({ behavior: "smooth" });
}

filter.addEventListener("change", loadCases);

document.getElementById("logout").addEventListener("click", async () => {
  await fetch("/auth/logout", { method: "POST" });
  window.location.href = "/";
});

async function start() {
  const response = await fetch("/me");
  const me = response.ok ? await response.json() : null;
  if (!me || me.role !== "underwriter") {
    window.location.href = "/";
    return;
  }
  document.getElementById("who").textContent = "Signed in as " + me.username;
  await loadCases();
}

start();
