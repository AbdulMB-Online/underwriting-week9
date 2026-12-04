"use strict";

const HOME = { applicant: "/static/applicant.html", underwriter: "/static/underwriter.html" };

document.getElementById("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = document.getElementById("login-submit");
  const error = document.getElementById("login-error");
  error.textContent = "";
  button.disabled = true;
  try {
    const response = await fetch("/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username: document.getElementById("username").value.trim(),
        password: document.getElementById("password").value,
      }),
    });
    if (!response.ok) {
      error.textContent = "Invalid username or password.";
      return;
    }
    const me = await response.json();
    window.location.href = HOME[me.role] || "/";
  } catch (e) {
    error.textContent = "Could not reach the server.";
  } finally {
    button.disabled = false;
  }
});
