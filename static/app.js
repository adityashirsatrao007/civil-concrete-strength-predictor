const form = document.getElementById("pred-form");
const result = document.getElementById("result");

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const data = Object.fromEntries(new FormData(form).entries());

  result.className = "result show";
  result.innerHTML = '<div class="grade">Calculating&hellip;</div>';

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    const json = await res.json();
    if (!res.ok) throw new Error(json.error || "Prediction failed");

    let html = `
      <div class="value">${json.strength_mpa} MPa</div>
      <div class="grade">Predicted compressive strength &mdash; ${json.grade}</div>
    `;
    if (json.warnings && json.warnings.length) {
      html += `<ul class="warn">${json.warnings.map(w => `<li>${w}</li>`).join("")}</ul>`;
    }
    result.innerHTML = html;
  } catch (err) {
    result.innerHTML = `<div class="grade error">${err.message}</div>`;
  }
});