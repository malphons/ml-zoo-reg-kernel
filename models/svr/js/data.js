/* ============================================================
   SVR — Support Vector Regression Data & Configuration
   Generates nonlinear data (sine curve + noise), computes an
   approximate RBF-kernel SVR fit, epsilon tube, and identifies
   support vector indices.
   ============================================================ */
(function () {
    'use strict';

    // Seeded pseudo-random number generator
    var seed = 77;
    function pseudoRandom() {
        seed = (seed * 16807 + 0) % 2147483647;
        return (seed - 1) / 2147483646;
    }

    // Generate nonlinear data: y = sin(x) + 0.3*cos(2x) + noise
    var points = [];
    var N = 40;
    for (var i = 0; i < N; i++) {
        var x = 0.2 + (i / (N - 1)) * 5.8;
        var noise = (pseudoRandom() - 0.5) * 0.8;
        var y = Math.sin(x) + 0.3 * Math.cos(2 * x) + noise;
        points.push({ x: Math.round(x * 1000) / 1000, y: Math.round(y * 1000) / 1000 });
    }

    // ---- RBF kernel function ----
    function rbfKernel(x1, x2, gamma) {
        var diff = x1 - x2;
        return Math.exp(-gamma * diff * diff);
    }

    // ---- Approximate SVR prediction via Nadaraya-Watson kernel regression ----
    // (A JavaScript-side approximation that visually represents SVR behavior)
    function computeSVR(eps, C, gamma) {
        gamma = gamma || 1.0;

        // Build kernel matrix
        var n = points.length;
        var K = [];
        for (var i = 0; i < n; i++) {
            K[i] = [];
            for (var j = 0; j < n; j++) {
                K[i][j] = rbfKernel(points[i].x, points[j].x, gamma);
            }
        }

        // Solve via kernel ridge-like approach with epsilon-insensitive weighting
        // We use iteratively reweighted approach to approximate SVR
        var alpha = new Array(n);
        for (var a = 0; a < n; a++) alpha[a] = 0;

        var reg = 1.0 / Math.max(C, 0.01);

        // Simple iterative solver (coordinate descent style for approximation)
        for (var iter = 0; iter < 30; iter++) {
            for (var ii = 0; ii < n; ii++) {
                var pred = 0;
                for (var jj = 0; jj < n; jj++) {
                    pred += alpha[jj] * K[ii][jj];
                }
                var residual = points[ii].y - pred;

                // Epsilon-insensitive: only update if outside tube
                if (Math.abs(residual) > eps) {
                    var sign = residual > 0 ? 1 : -1;
                    var target = sign * (Math.abs(residual) - eps);
                    alpha[ii] += 0.1 * target / (K[ii][ii] + reg);
                    // Clip to [-C, C]
                    alpha[ii] = Math.max(-C, Math.min(C, alpha[ii]));
                } else {
                    // Shrink alpha inside tube
                    alpha[ii] *= 0.95;
                }
            }
        }

        // Predict function
        function predict(xVal) {
            var result = 0;
            for (var j = 0; j < n; j++) {
                result += alpha[j] * rbfKernel(xVal, points[j].x, gamma);
            }
            return result;
        }

        // Generate smooth curve
        var curvePoints = [];
        var nCurve = 120;
        for (var ci = 0; ci < nCurve; ci++) {
            var cx = 0.2 + (ci / (nCurve - 1)) * 5.8;
            curvePoints.push({ x: Math.round(cx * 1000) / 1000, y: Math.round(predict(cx) * 1000) / 1000 });
        }

        // Epsilon tube bounds
        var tubeUpper = curvePoints.map(function (p) {
            return { x: p.x, y: Math.round((p.y + eps) * 1000) / 1000 };
        });
        var tubeLower = curvePoints.map(function (p) {
            return { x: p.x, y: Math.round((p.y - eps) * 1000) / 1000 };
        });

        // Identify support vectors (points outside or on the boundary of epsilon tube)
        var svIndices = [];
        for (var si = 0; si < n; si++) {
            var predSV = predict(points[si].x);
            if (Math.abs(points[si].y - predSV) >= eps * 0.85) {
                svIndices.push(si);
            }
        }

        // Compute RMSE
        var sse = 0;
        for (var ri = 0; ri < n; ri++) {
            var diff = points[ri].y - predict(points[ri].x);
            sse += diff * diff;
        }
        var rmse = Math.sqrt(sse / n);

        return {
            curve: curvePoints,
            tubeUpper: tubeUpper,
            tubeLower: tubeLower,
            svIndices: svIndices,
            predict: predict,
            rmse: Math.round(rmse * 1000) / 1000,
            numSV: svIndices.length
        };
    }

    // Default parameters
    var defaultEpsilon = 0.3;
    var defaultC = 10;
    var defaultGamma = 1.0;

    var initialFit = computeSVR(defaultEpsilon, defaultC, defaultGamma);

    window.MLZoo = window.MLZoo || {};
    window.MLZoo.modelData = {
        config: {
            width: 800,
            height: 380,
            xDomain: [0, 6.2],
            yDomain: [-2.0, 2.2],
            accentColor: '#f0883e',
            xLabel: 'Feature (x)',
            yLabel: 'Target (y)'
        },
        points: points,
        params: {
            epsilon: defaultEpsilon,
            C: defaultC,
            gamma: defaultGamma
        },
        fit: initialFit,
        computeSVR: computeSVR
    };
})();
