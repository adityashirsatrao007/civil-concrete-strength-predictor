(function (root) {
  // Pure-JS inference of a scikit-learn GradientBoostingRegressor
  // (trained on StandardScaled features). No dependencies, works in any browser.
  function gbPredict(model, row) {
    var x = row.map(function (v, i) {
      return (v - model.mean[i]) / model.scale[i];
    });
    var y = model.init;
    for (var k = 0; k < model.trees.length; k++) {
      var t = model.trees[k];
      var node = 0;
      while (t.f[node] >= 0) { // feature >= 0 means "not a leaf"
        node = x[t.f[node]] <= t.th[node] ? t.cl[node] : t.cr[node];
      }
      y += model.learning_rate * t.v[node];
    }
    return y;
  }
  root.gbPredict = gbPredict;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = gbPredict;
  }
})(typeof self !== "undefined" ? self : globalThis);