/* ============================================================
   ML Zoo — Shared Scatter + Curve Diagram for Kernel Models
   Reusable D3 visualization for kernel regression models.
   Includes epsilon-tube and support-vector drawing.
   ============================================================ */
(function () {
    'use strict';

    var svg, g, width, height, xScale, yScale, zoom;
    var config = {};
    var margin = { top: 20, right: 30, bottom: 45, left: 55 };

    function init(containerSelector, cfg) {
        config = cfg || {};
        var container = document.querySelector(containerSelector);
        if (!container) return;

        width  = config.width  || container.clientWidth || 800;
        height = config.height || 380;

        svg = d3.select(containerSelector)
            .append('svg')
            .attr('viewBox', '0 0 ' + width + ' ' + height)
            .attr('preserveAspectRatio', 'xMidYMid meet')
            .style('width', '100%')
            .style('max-height', height + 'px');

        // Clip path
        svg.append('defs')
            .append('clipPath')
            .attr('id', 'plot-clip')
            .append('rect')
            .attr('x', margin.left)
            .attr('y', margin.top)
            .attr('width', width - margin.left - margin.right)
            .attr('height', height - margin.top - margin.bottom);

        g = svg.append('g').attr('clip-path', 'url(#plot-clip)');

        var xDomain = config.xDomain || [0, 10];
        var yDomain = config.yDomain || [-2, 2];

        xScale = d3.scaleLinear().domain(xDomain).range([margin.left, width - margin.right]);
        yScale = d3.scaleLinear().domain(yDomain).range([height - margin.bottom, margin.top]);

        // Grid lines
        var xGrid = svg.append('g')
            .attr('transform', 'translate(0,' + (height - margin.bottom) + ')')
            .call(d3.axisBottom(xScale).ticks(8).tickSize(-(height - margin.top - margin.bottom)).tickFormat(''))
            .attr('opacity', 0.08);
        xGrid.select('.domain').remove();

        var yGrid = svg.append('g')
            .attr('transform', 'translate(' + margin.left + ',0)')
            .call(d3.axisLeft(yScale).ticks(6).tickSize(-(width - margin.left - margin.right)).tickFormat(''))
            .attr('opacity', 0.08);
        yGrid.select('.domain').remove();

        // Axes
        var axisColor = getComputedStyle(document.documentElement).getPropertyValue('--text-muted') || '#6e7681';

        svg.append('g')
            .attr('class', 'x-axis')
            .attr('transform', 'translate(0,' + (height - margin.bottom) + ')')
            .call(d3.axisBottom(xScale).ticks(8))
            .selectAll('text,line,path')
            .attr('stroke', axisColor).attr('fill', axisColor);

        svg.append('g')
            .attr('class', 'y-axis')
            .attr('transform', 'translate(' + margin.left + ',0)')
            .call(d3.axisLeft(yScale).ticks(6))
            .selectAll('text,line,path')
            .attr('stroke', axisColor).attr('fill', axisColor);

        // Axis labels
        if (config.xLabel) {
            svg.append('text')
                .attr('x', width / 2).attr('y', height - 5)
                .attr('text-anchor', 'middle')
                .attr('fill', axisColor).attr('font-size', '12px')
                .text(config.xLabel);
        }
        if (config.yLabel) {
            svg.append('text')
                .attr('x', -height / 2).attr('y', 15)
                .attr('transform', 'rotate(-90)')
                .attr('text-anchor', 'middle')
                .attr('fill', axisColor).attr('font-size', '12px')
                .text(config.yLabel);
        }

        // Zoom
        zoom = d3.zoom()
            .scaleExtent([0.5, 5])
            .on('zoom', function (event) {
                g.attr('transform', event.transform);
            });
        svg.call(zoom);
    }

    /* ---------- Draw data points ---------- */

    function drawPoints(points, opts) {
        opts = opts || {};
        var color = opts.color || config.accentColor || '#f0883e';
        var radius = opts.radius || 5;

        g.selectAll('.data-point').remove();

        var pts = g.selectAll('.data-point')
            .data(points)
            .enter()
            .append('circle')
            .attr('class', 'data-point')
            .attr('cx', function (d) { return xScale(d.x); })
            .attr('cy', function (d) { return yScale(d.y); })
            .attr('r', 0)
            .attr('fill', function (d) { return d.color || color; })
            .attr('opacity', 0.75)
            .attr('stroke', function (d) { return d.color || color; })
            .attr('stroke-width', 1.5);

        // Animate in
        pts.transition()
            .duration(400)
            .delay(function (d, i) { return i * 20; })
            .attr('r', radius);

        // Tooltip
        pts.on('mouseover', function (event, d) {
                d3.select(this).attr('r', radius + 3).attr('opacity', 1);
                showTooltip(event, d);
            })
            .on('mouseout', function () {
                d3.select(this).attr('r', radius).attr('opacity', 0.75);
                hideTooltip();
            });
    }

    /* ---------- Draw curve (fitted line for nonlinear models) ---------- */

    function drawCurve(curvePoints, opts) {
        opts = opts || {};
        g.selectAll('.fit-curve').remove();

        var lineGen = d3.line()
            .x(function (d) { return xScale(d.x); })
            .y(function (d) { return yScale(d.y); })
            .curve(d3.curveBasis);

        var path = g.append('path')
            .attr('class', 'fit-curve')
            .attr('d', lineGen(curvePoints))
            .attr('fill', 'none')
            .attr('stroke', opts.color || config.accentColor || '#f0883e')
            .attr('stroke-width', opts.width || 2.5)
            .attr('opacity', 0);

        // Animate draw
        var totalLen = path.node().getTotalLength();
        path.attr('stroke-dasharray', totalLen + ' ' + totalLen)
            .attr('stroke-dashoffset', totalLen)
            .attr('opacity', opts.opacity || 0.9)
            .transition()
            .duration(800)
            .attr('stroke-dashoffset', 0);
    }

    /* ---------- Draw confidence / prediction band ---------- */

    function drawBand(upper, lower, opts) {
        opts = opts || {};
        g.selectAll('.confidence-band').remove();

        var area = d3.area()
            .x(function (d, i) { return xScale(upper[i].x); })
            .y0(function (d, i) { return yScale(lower[i].y); })
            .y1(function (d) { return yScale(d.y); })
            .curve(d3.curveBasis);

        g.append('path')
            .attr('class', 'confidence-band')
            .attr('d', area(upper))
            .attr('fill', opts.color || config.accentColor || '#f0883e')
            .attr('opacity', 0)
            .transition()
            .duration(500)
            .attr('opacity', opts.opacity || 0.12);
    }

    /* ---------- Draw residual lines ---------- */

    function drawResiduals(points, predictFn, opts) {
        opts = opts || {};
        g.selectAll('.residual-line').remove();

        g.selectAll('.residual-line')
            .data(points)
            .enter()
            .append('line')
            .attr('class', 'residual-line')
            .attr('x1', function (d) { return xScale(d.x); })
            .attr('y1', function (d) { return yScale(d.y); })
            .attr('x2', function (d) { return xScale(d.x); })
            .attr('y2', function (d) { return yScale(d.y); })
            .attr('stroke', opts.color || '#f85149')
            .attr('stroke-width', 1.2)
            .attr('stroke-dasharray', '4 2')
            .attr('opacity', 0.6)
            .transition()
            .duration(400)
            .delay(function (d, i) { return i * 30; })
            .attr('y2', function (d) { return yScale(predictFn(d.x)); });
    }

    /* ---------- Draw epsilon-insensitive tube (SVR) ---------- */

    function drawEpsilonTube(curveUpper, curveLower, opts) {
        opts = opts || {};
        g.selectAll('.epsilon-tube').remove();

        var areaGen = d3.area()
            .x(function (d, i) { return xScale(curveUpper[i].x); })
            .y0(function (d, i) { return yScale(curveLower[i].y); })
            .y1(function (d) { return yScale(d.y); })
            .curve(d3.curveBasis);

        // Filled band
        g.append('path')
            .attr('class', 'epsilon-tube')
            .attr('d', areaGen(curveUpper))
            .attr('fill', opts.color || '#f0883e')
            .attr('opacity', 0)
            .transition()
            .duration(500)
            .attr('opacity', opts.opacity || 0.10);

        // Upper boundary line
        var lineGen = d3.line()
            .x(function (d) { return xScale(d.x); })
            .y(function (d) { return yScale(d.y); })
            .curve(d3.curveBasis);

        g.append('path')
            .attr('class', 'epsilon-tube')
            .attr('d', lineGen(curveUpper))
            .attr('fill', 'none')
            .attr('stroke', opts.borderColor || '#f0883e')
            .attr('stroke-width', 1.2)
            .attr('stroke-dasharray', '5 3')
            .attr('opacity', 0)
            .transition()
            .duration(500)
            .attr('opacity', 0.5);

        // Lower boundary line
        g.append('path')
            .attr('class', 'epsilon-tube')
            .attr('d', lineGen(curveLower))
            .attr('fill', 'none')
            .attr('stroke', opts.borderColor || '#f0883e')
            .attr('stroke-width', 1.2)
            .attr('stroke-dasharray', '5 3')
            .attr('opacity', 0)
            .transition()
            .duration(500)
            .attr('opacity', 0.5);
    }

    /* ---------- Draw support vectors (highlighted points) ---------- */

    function drawSupportVectors(points, svIndices, opts) {
        opts = opts || {};
        g.selectAll('.support-vector').remove();

        var svPoints = svIndices.map(function (i) { return points[i]; });
        var color = opts.color || '#e3b341';
        var radius = opts.radius || 9;

        var svCircles = g.selectAll('.support-vector')
            .data(svPoints)
            .enter()
            .append('circle')
            .attr('class', 'support-vector')
            .attr('cx', function (d) { return xScale(d.x); })
            .attr('cy', function (d) { return yScale(d.y); })
            .attr('r', 0)
            .attr('fill', 'none')
            .attr('stroke', color)
            .attr('stroke-width', 2.5)
            .attr('stroke-dasharray', '3 2')
            .attr('opacity', 0.9);

        svCircles.transition()
            .duration(400)
            .delay(function (d, i) { return i * 40; })
            .attr('r', radius);

        // Tooltip for support vectors
        svCircles.on('mouseover', function (event, d) {
                d3.select(this).attr('r', radius + 3).attr('stroke-width', 3.5);
                showTooltip(event, d, 'SV');
            })
            .on('mouseout', function () {
                d3.select(this).attr('r', radius).attr('stroke-width', 2.5);
                hideTooltip();
            });
    }

    /* ---------- Tooltip ---------- */

    var tooltipEl = null;

    function showTooltip(event, d, prefix) {
        if (!tooltipEl) {
            tooltipEl = document.createElement('div');
            tooltipEl.style.cssText = 'position:fixed;padding:6px 10px;background:rgba(0,0,0,.85);' +
                'color:#fff;font-size:12px;border-radius:4px;pointer-events:none;z-index:999;';
            document.body.appendChild(tooltipEl);
        }
        var label = prefix ? prefix + ' ' : '';
        tooltipEl.textContent = label + '(' + d.x.toFixed(2) + ', ' + d.y.toFixed(2) + ')';
        tooltipEl.style.left = event.clientX + 12 + 'px';
        tooltipEl.style.top = event.clientY - 28 + 'px';
        tooltipEl.style.display = 'block';
    }

    function hideTooltip() {
        if (tooltipEl) tooltipEl.style.display = 'none';
    }

    /* ---------- Clear & reset ---------- */

    function clear() {
        if (g) g.selectAll('.data-point,.fit-curve,.residual-line,.confidence-band,.epsilon-tube,.support-vector').remove();
    }

    function resetZoom() {
        if (svg && zoom) svg.transition().duration(500).call(zoom.transform, d3.zoomIdentity);
    }

    /* ---------- Public API ---------- */

    window.MLZoo = window.MLZoo || {};
    window.MLZoo.diagram = {
        init: init,
        drawPoints: drawPoints,
        drawCurve: drawCurve,
        drawBand: drawBand,
        drawResiduals: drawResiduals,
        drawEpsilonTube: drawEpsilonTube,
        drawSupportVectors: drawSupportVectors,
        clear: clear,
        resetZoom: resetZoom,
        getScales: function () { return { x: xScale, y: yScale }; },
        getGroup: function () { return g; },
        getSvg: function () { return svg; }
    };
})();
