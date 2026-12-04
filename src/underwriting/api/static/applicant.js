"use strict";

const form = document.getElementById("application-form");
const submitButton = document.getElementById("submit");
const progress = document.getElementById("progress");
const formError = document.getElementById("form-error");
const resultBox = document.getElementById("result");
let base = null; // the chosen sample, so fields the form does not show are kept

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function getPath(object, path) {
  return path.split(".").reduce((o, k) => (o == null ? undefined : o[k]), object);
}

function setPath(object, path, value) {
  const keys = path.split(".");
  const last = keys.pop();
  const parent = keys.reduce((o, k) => (o[k] = o[k] || {}), object);
  parent[last] = value;
}

function fields() {
  return Array.from(form.querySelectorAll("input[name], textarea[name]"));
}

function fillForm(application) {
  for (const field of fields()) {
    const value = getPath(application, field.name);
    field.value = value === undefined || value === null ? "" : value;
  }
}

function collect() {
  const application = base ? JSON.parse(JSON.stringify(base)) : { structured: {} };
  for (const field of fields()) {
    if (field.value === "") continue;
    setPath(application, field.name, field.type === "number" ? Number(field.value) : field.value);
  }
  return application;
}

const STATUS_TEXT = { approved: "Approved", denied: "Denied", under_review: "Under review" };

function statusBadge(status) {
  return el("span", STATUS_TEXT[status] || status, "badge " + status);
}

function showResult(view) {
  resultBox.replaceChildren();
  const box = el("div", undefined, "result");
  box.append(statusBadge(view.status), el("p", view.message));
  if (view.reason) box.append(el("p", view.reason, "muted"));
  resultBox.append(box);
}

async function loadMine() {
  const response = await fetch("/cases");
  if (!response.ok) return;
  const cases = await response.json();
  const rows = cases.map((c) => {
    const row = document.createElement("tr");
    const status = document.createElement("td");
    status.append(statusBadge(c.status));
    row.append(el("td", c.application_id), el("td", new Date(c.submitted_at).toLocaleString()), status);
    return row;
  });
  document.getElementById("mine").replaceChildren(...rows);
  document.getElementById("mine-empty").textContent = cases.length ? "" : "No applications yet.";
}

async function loadSamples() {
  const response = await fetch("/scenarios");
  if (!response.ok) return;
  const select = document.getElementById("sample");
  const scenarios = await response.json();
  for (const scenario of scenarios) {
    const option = el("option", scenario.key.replace(/_/g, " ") + ": " + scenario.description);
    option.value = scenario.key;
    select.append(option);
  }
  select.addEventListener("change", () => {
    const chosen = scenarios.find((s) => s.key === select.value);
    base = chosen ? chosen.application : null;
    if (chosen) fillForm(chosen.application);
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (submitButton.disabled) return;
  formError.textContent = "";
  resultBox.replaceChildren();
  submitButton.disabled = true;
  progress.textContent = "Reviewing your application. This takes about 10 seconds...";
  try {
    const response = await fetch("/applications", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(collect()),
    });
    if (response.status === 409) {
      formError.textContent = "This application ID is already in use. Choose another.";
    } else if (!response.ok) {
      formError.textContent = "Your application could not be submitted. Please check the form.";
    } else {
      showResult(await response.json());
      await loadMine();
    }
  } catch (e) {
    formError.textContent = "Could not reach the server.";
  } finally {
    submitButton.disabled = false;
    progress.textContent = "";
  }
});

document.getElementById("logout").addEventListener("click", async () => {
  await fetch("/auth/logout", { method: "POST" });
  window.location.href = "/";
});

async function start() {
  const response = await fetch("/me");
  const me = response.ok ? await response.json() : null;
  if (!me || me.role !== "applicant") {
    window.location.href = "/";
    return;
  }
  document.getElementById("who").textContent = "Signed in as " + me.username;
  form.elements["application_id"].value = "APP-" + Date.now();
  await Promise.all([loadSamples(), loadMine()]);
}

start();
