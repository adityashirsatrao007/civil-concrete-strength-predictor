// Concrete Strength Predictor — browser-side demo
// Loads model.json (exported from the trained scikit-learn model) and runs
// inference entirely in your browser. No server, no install.

var features = ["cement", "slag", "ash", "water", "superplasticizer", "coarse_agg", "fine_agg", "age"];

fetch("model.json")
  .then(function (r) { return r.json(); })
  .then(function (M) {
    document.getElementById("status").remove();
    window.__MODEL__ = M;
    document.getElementById("predict").disabled = false;
  })
  .catch(function () {
    document.getElementById("status").textContent = "Failed to load model.json";
  });

function grade(s) {
  // model predicts MEAN strength; IS 456 M-grades are characteristic (fck),
  // which run lower than the mean — treat the label as approximate.
  if (s >= 40) return "High strength (mean ≈ M40+)";
  if (s >= 20) return "Normal strength (mean ≈ M20–M40)";
  return "Low strength";
}

document.getElementById("predict").addEventListener("click", function () {
  if (!window.__MODEL__) return;
  var row = features.map(function (f) {
    return Number(document.getElementById(f).value);
  });
  var s = gbPredict(window.__MODEL__, row);
  document.getElementById("value").textContent = s.toFixed(2) + " MPa";
  document.getElementById("grade").textContent = grade(s);

  var mass = row[0] + row[1] + row[2] + row[3] + row[4] + row[5] + row[6];
  var warn = document.getElementById("warn");
  if (mass < 2000 || mass > 2600) {
    warn.textContent = "Heads up: total mix mass = " + mass.toFixed(0) +
      " kg/m³, outside the usual 2,300–2,450 kg/m³ for real concrete — this mix may not be placeable.";
    warn.style.display = "block";
  } else {
    warn.style.display = "none";
  }

  document.getElementById("result").classList.add("show");
});