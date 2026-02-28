/* ============================================================
   Kernel Ridge Regression — Data & Configuration
   Generates nonlinear data, computes KRR fit with RBF kernel,
   and provides confidence band.
   ============================================================ */
(function () {
    'use strict';

    // Seeded pseudo-random number generator
    var seed = 91;
    function pseudoRandom() {
        seed = (seed * 16807 + 0) % 2147483647;
        return (seed - 1) / 2147483646;
    }

    // Generate nonlinear data: y = sin(1.5x) + 0.5*cos(x) + noise
    var points = [];
    var N = 35;
    for (var i = 0; i < N; i++) {
        var x = 0.2 + (i / (N - 1)) * 5.8;
        var noise = (pseudoRandom() - 0.5) * 0.7;
        var y = Math.sin(1.5 * x) + 0.5 * Math.cos(x) + noise;
        points.push({ x: Math.round(x * 1000) / 1000, y: Math.round(y * 1000) / 1000 });
    }

    // ---- RBF kernel function ----
    function rbfKernel(x1, x2, gamma) {
        var diff = x1 - x2;
        return Math.exp(-gamma * diff * diff);
    }

    // ---- Kernel Ridge Regression solver ----
    function computeKRR(alpha, gamma) {
        var n = points.length;

        // Build kernel matrix K
        var K = [];
        for (var i = 0; i < n; i++) {
            K[i] = [];
            for (var j = 0; j < n; j++) {
                K[i][j] = rbfKernel(points[i].x, points[j].x, gamma);
            }
        }

        // Solve (K + alpha * I) * w = y  via simple inversion
        // Build (K + alpha * I)
        var A = [];
        for (var ai = 0; ai < n; ai++) {
            A[ai] = [];
            for (var aj = 0; aj < n; aj++) {
                A[ai][aj] = K[ai][aj] + (ai === aj ? alpha : 0);
            }
        }

        // Extract y vector
        var yVec = points.map(function (p) { return p.y; });

        // Solve using Gauss-Jordan elimination
        var w = solveLinearSystem(A, yVec);

        // Prediction function
        function predict(xVal) {
            var result = 0;
            for (var j = 0; j < n; j++) {
                result += w[j] * rbfKernel(xVal, points[j].x, gamma);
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

        // Compute residual variance for confidence band
        var sse = 0;
        for (var ri = 0; ri < n; ri++) {
            var diff = points[ri].y - predict(points[ri].x);
            sse += diff * diff;
        }
        var sigma = Math.sqrt(sse / n);
        var rmse = sigma;

        // Approximate confidence band via kernel variance
        // Var(f(x*)) approx proportional to k(x*,x*) - k_*^T (K + alpha I)^{-1} k_*
        // We approximate with a simpler distance-based heuristic
        var bandUpper = [];
        var bandLower = [];
        for (var bi = 0; bi < nCurve; bi++) {
            var bx = curvePoints[bi].x;
            var by = curvePoints[bi].y;

            // Compute predictive uncertainty: distance-weighted from nearest training points
            var minDist = Infinity;
            for (var bj = 0; bj < n; bj++) {
                var d = Math.abs(bx - points[bj].x);
                if (d < minDist) minDist = d;
            }
            // Scale band width by distance to nearest point + residual variance
            var bandWidth = sigma * (1.0 + 2.0 * minDist) * 1.2;
            bandWidth = Math.min(bandWidth, 1.5); // cap for visual clarity

            bandUpper.push({ x: bx, y: Math.round((by + bandWidth) * 1000) / 1000 });
            bandLower.push({ x: bx, y: Math.round((by - bandWidth) * 1000) / 1000 });
        }

        // R-squared
        var meanY = 0;
        for (var mi = 0; mi < n; mi++) meanY += points[mi].y;
        meanY /= n;
        var tss = 0;
        for (var ti = 0; ti < n; ti++) tss += Math.pow(points[ti].y - meanY, 2);
        var rSquared = 1 - sse / tss;

        return {
            curve: curvePoints,
            bandUpper: bandUpper,
            bandLower: bandLower,
            predict: predict,
            rmse: Math.round(rmse * 1000) / 1000,
            rSquared: Math.round(rSquared * 1000) / 1000,
            weights: w
        };
    }

    // ---- Gauss-Jordan elimination for Ax = b ----
    function solveLinearSystem(A, b) {
        var n = b.length;
        // Build augmented matrix
        var aug = [];
        for (var i = 0; i < n; i++) {
            aug[i] = A[i].slice();
            aug[i].push(b[i]);
        }

        // Forward elimination with partial pivoting
        for (var col = 0; col < n; col++) {
            // Find pivot
            var maxVal = Math.abs(aug[col][col]);
            var maxRow = col;
            for (var row = col + 1; row < n; row++) {
                if (Math.abs(aug[row][col]) > maxVal) {
                    maxVal = Math.abs(aug[row][col]);
                    maxRow = row;
                }
            }
            // Swap rows
            var tmp = aug[col];
            aug[col] = aug[maxRow];
            aug[maxRow] = tmp;

            // Eliminate below
            var pivot = aug[col][col];
            if (Math.abs(pivot) < 1e-12) continue;
            for (var row2 = col + 1; row2 < n; row2++) {
                var factor = aug[row2][col] / pivot;
                for (var c = col; c <= n; c++) {
                    aug[row2][c] -= factor * aug[col][c];
                }
            }
        }

        // Back substitution
        var x = new Array(n);
        for (var i2 = n - 1; i2 >= 0; i2--) {
            x[i2] = aug[i2][n];
            for (var j = i2 + 1; j < n; j++) {
                x[i2] -= aug[i2][j] * x[j];
            }
            x[i2] /= aug[i2][i2] || 1;
        }
        return x;
    }

    // Default parameters
    var defaultAlpha = 0.1;
    var defaultGamma = 1.5;

    var initialFit = computeKRR(defaultAlpha, defaultGamma);

    window.MLZoo = window.MLZoo || {};
    window.MLZoo.modelData = {
        config: {
            width: 800,
            height: 380,
            xDomain: [0, 6.2],
            yDomain: [-2.2, 2.5],
            accentColor: '#f0883e',
            xLabel: 'Feature (x)',
            yLabel: 'Target (y)'
        },
        points: points,
        params: {
            alpha: defaultAlpha,
            gamma: defaultGamma
        },
        fit: initialFit,
        computeKRR: computeKRR
    };
})();
