/**
 * VectorTrade — Self-Hosted Overlapping Dual-Stock Pair Comparison & Spread Modal
 * Uses locally vendored LightweightCharts v4.2.1 (/static/js/lightweight-charts.standalone.production.js).
 * Displays:
 *  - Single overlapping chart with 2 distinct colors for Stock Y & Stock X across the exact
 *    ~630-day formation window used to discover the pair (zero holdout leakage).
 *  - Starts zoomed to the trailing 2-3 months (~63 trading days) with full horizontal drag/zoom,
 *    vertical axis drag/scale/reset, price-scale modes (Normal / % / Log), and 2M/3M/6M/1Y/ALL presets.
 *  - Synchronized Spread S_t / 20D Z-Score lower chart + full cointegration constraint scorecard.
 */
(function () {
    "use strict";

    let modalEl = null;
    let mainChart = null;
    let subChart = null;
    let seriesY = null;
    let seriesX = null;
    let subSeries = null;
    let subMeanLine = null;
    let resizeObserver = null;
    let isSyncingRange = false;

    let currentPayload = null;
    let currentViewMode = "base100";   // "base100" | "hedged" | "raw"
    let currentSubMode = "zscore";     // "zscore" | "spread"
    let currentScaleMode = 0;          // 0=Normal, 2=Percentage, 1=Logarithmic
    let currentRangeBars = 63;         // Default ~3 months (63 trading days)

    function escapeHtml(str) {
        return String(str || "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");
    }

    function fmtNum(v, dec = 2) {
        if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
        return Number(v).toFixed(dec);
    }

    function ensureStyles() {
        if (document.getElementById("vt-pair-modal-styles")) return;
        const st = document.createElement("style");
        st.id = "vt-pair-modal-styles";
        st.textContent = `
            #vtPairModal {
                position: fixed; inset: 0; z-index: 120;
                display: none; align-items: center; justify-content: center;
                background: rgba(5, 8, 14, 0.84); padding: 14px;
                font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            }
            #vtPairModal.open { display: flex; }
            #vtPairModal .vpm-dialog {
                width: 100%; max-width: 1180px; max-height: 94vh;
                background: #0D121C; border: 1px solid #2A354D; border-radius: 14px;
                box-shadow: 0 24px 70px rgba(0,0,0,0.65);
                display: flex; flex-direction: column; overflow: hidden;
                color: #F1F5F9;
            }
            #vtPairModal .vpm-mono {
                font-family: 'JetBrains Mono', Menlo, Monaco, Consolas, monospace;
                font-variant-numeric: tabular-nums;
            }
            #vtPairModal .vpm-header {
                padding: 14px 20px; background: #121826; border-bottom: 1px solid #242E42;
                display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
            }
            #vtPairModal .vpm-body {
                padding: 16px 20px; overflow-y: auto; flex: 1; display: flex; flex-direction: column; gap: 14px;
            }
            #vtPairModal .vpm-metrics-grid {
                display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px;
            }
            #vtPairModal .vpm-stat-card {
                background: #141B29; border: 1px solid #232D42; border-radius: 9px; padding: 9px 11px;
            }
            #vtPairModal .vpm-stat-label {
                font-size: 10px; text-transform: uppercase; letter-spacing: 0.05em; color: #94A3B8; font-weight: 600;
            }
            #vtPairModal .vpm-stat-val {
                margin-top: 3px; font-size: 13px; font-weight: 700; color: #F8FAFC;
            }
            #vtPairModal .vpm-stat-gate {
                margin-top: 2px; font-size: 10px; color: #10B981;
            }
            #vtPairModal .vpm-toolbar {
                display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
                padding: 10px 12px; background: #121826; border: 1px solid #232D42; border-radius: 10px;
            }
            #vtPairModal .vpm-btn-group {
                display: inline-flex; align-items: center; gap: 3px;
                background: #090D14; padding: 3px; border-radius: 8px; border: 1px solid #232D42;
            }
            #vtPairModal .vpm-btn {
                border: none; background: transparent; color: #94A3B8; font-size: 11px; font-weight: 600;
                padding: 4px 9px; border-radius: 6px; cursor: pointer; font-family: 'JetBrains Mono', monospace;
                transition: background-color 120ms ease, color 120ms ease;
            }
            #vtPairModal .vpm-btn:hover { color: #F8FAFC; background: #1E2738; }
            #vtPairModal .vpm-btn.active { background: #2563EB; color: #FFFFFF; }
            #vtPairModal .vpm-legend-bar {
                display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
                padding: 7px 12px; background: #0A0E17; border: 1px solid #1E2738; border-radius: 8px;
                font-size: 12px;
            }
            #vtPairModal .vpm-chart-box {
                background: #090D14; border: 1px solid #232D42; border-radius: 10px; overflow: hidden;
            }
            #vtPairModal .vpm-footer {
                padding: 10px 20px; background: #121826; border-top: 1px solid #242E42;
                display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
                font-size: 11px; color: #94A3B8;
            }
        `;
        document.head.appendChild(st);
    }

    function ensureModal() {
        if (modalEl) return modalEl;
        ensureStyles();
        const wrap = document.createElement("div");
        wrap.id = "vtPairModal";
        wrap.innerHTML = `
            <div class="vpm-dialog" onclick="event.stopPropagation()">
                <div class="vpm-header">
                    <div>
                        <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
                            <span id="vpmTitle" class="vpm-mono" style="font-size:18px; font-weight:800; color:#FFFFFF;">-- &harr; --</span>
                            <span id="vpmSectorBadge" class="vpm-mono" style="font-size:11px; padding:2px 8px; border-radius:6px; background:rgba(56,189,248,0.12); color:#38BDF8; border:1px solid rgba(56,189,248,0.28);">--</span>
                            <span id="vpmFnoBadge" class="vpm-mono" style="font-size:11px; padding:2px 8px; border-radius:6px; background:rgba(16,185,129,0.14); color:#10B981; border:1px solid rgba(16,185,129,0.3);">NSE F&amp;O</span>
                        </div>
                        <div id="vpmSubtitle" class="vpm-mono" style="font-size:11px; color:#94A3B8; margin-top:4px;">
                            Discovery Window: -- | Holdout Locked: --
                        </div>
                    </div>
                    <button type="button" id="vpmCloseBtn" class="vpm-btn" style="padding:6px 12px; border:1px solid #2E3A54; background:#19202E; color:#E2E8F0;">Close &times;</button>
                </div>

                <div class="vpm-body">
                    <!-- Statistical Validation Metrics -->
                    <div id="vpmMetricsGrid" class="vpm-metrics-grid"></div>

                    <!-- Overlapping Chart Toolbar -->
                    <div class="vpm-toolbar">
                        <div style="display:flex; flex-wrap:wrap; align-items:center; gap:8px;">
                            <span class="vpm-mono" style="font-size:11px; color:#94A3B8;">Range:</span>
                            <div class="vpm-btn-group">
                                <button type="button" class="vpm-btn vpm-range-btn" data-bars="42">2M</button>
                                <button type="button" class="vpm-btn vpm-range-btn active" data-bars="63">3M</button>
                                <button type="button" class="vpm-btn vpm-range-btn" data-bars="126">6M</button>
                                <button type="button" class="vpm-btn vpm-range-btn" data-bars="252">1Y</button>
                                <button type="button" class="vpm-btn vpm-range-btn" data-bars="0">ALL (2.5Y)</button>
                            </div>

                            <span class="vpm-mono" style="font-size:11px; color:#94A3B8; margin-left:4px;">Compare:</span>
                            <div class="vpm-btn-group">
                                <button type="button" class="vpm-btn vpm-view-btn active" data-view="base100">Base-100</button>
                                <button type="button" class="vpm-btn vpm-view-btn" data-view="hedged">&beta;-Fitted</button>
                                <button type="button" class="vpm-btn vpm-view-btn" data-view="raw">Price &rupee;</button>
                            </div>
                        </div>

                        <div style="display:flex; flex-wrap:wrap; align-items:center; gap:8px;">
                            <span class="vpm-mono" style="font-size:11px; color:#94A3B8;">Y-Scale:</span>
                            <div class="vpm-btn-group">
                                <button type="button" class="vpm-btn vpm-scale-btn active" data-scale="0">Auto</button>
                                <button type="button" class="vpm-btn vpm-scale-btn" data-scale="2">%</button>
                                <button type="button" class="vpm-btn vpm-scale-btn" data-scale="1">Log</button>
                            </div>
                            <div class="vpm-btn-group">
                                <button type="button" class="vpm-btn" id="vpmZoomInBtn" title="Horizontal Zoom In">Zoom +</button>
                                <button type="button" class="vpm-btn" id="vpmZoomOutBtn" title="Horizontal Zoom Out">Zoom -</button>
                                <button type="button" class="vpm-btn" id="vpmResetBtn" title="Reset Vertical & Horizontal Scale">Reset</button>
                            </div>
                        </div>
                    </div>

                    <!-- Live Crosshair Readout + Two Color Legend -->
                    <div class="vpm-legend-bar vpm-mono">
                        <div style="display:flex; align-items:center; gap:16px; flex-wrap:wrap;">
                            <span style="display:inline-flex; align-items:center; gap:6px;">
                                <span style="width:10px; height:10px; border-radius:50%; background:#38BDF8; display:inline-block;"></span>
                                <span id="vpmLegendY" style="color:#38BDF8; font-weight:700;">STOCK_Y: --</span>
                            </span>
                            <span style="display:inline-flex; align-items:center; gap:6px;">
                                <span style="width:10px; height:10px; border-radius:50%; background:#F59E0B; display:inline-block;"></span>
                                <span id="vpmLegendX" style="color:#F59E0B; font-weight:700;">STOCK_X: --</span>
                            </span>
                        </div>
                        <div id="vpmCrosshairMeta" style="color:#CBD5E1; font-size:11px;">
                            Drag chart left/right to pan &bull; Scroll to zoom horizontally &bull; Drag right axis to zoom vertically
                        </div>
                    </div>

                    <!-- Main Single Overlapping Two-Color Chart -->
                    <div class="vpm-chart-box">
                        <div id="vpmMainChart" style="width:100%; height:350px;"></div>
                    </div>

                    <!-- Synchronized Spread / Z-Score Sub-Chart -->
                    <div class="vpm-toolbar" style="padding:7px 12px;">
                        <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
                            <span class="vpm-mono" style="font-size:11px; font-weight:700; color:#E2E8F0;">Spread &amp; Mean-Reversion Signal</span>
                            <span id="vpmFormulaText" class="vpm-mono" style="font-size:11px; color:#94A3B8;">S_t = ln(Y) - (α + β·ln(X))</span>
                        </div>
                        <div class="vpm-btn-group">
                            <button type="button" class="vpm-btn vpm-sub-btn active" data-sub="zscore">20D Z-Score (&sigma;)</button>
                            <button type="button" class="vpm-btn vpm-sub-btn" data-sub="spread">Log Spread (S_t)</button>
                        </div>
                    </div>
                    <div class="vpm-chart-box">
                        <div id="vpmSubChart" style="width:100%; height:175px;"></div>
                    </div>
                </div>

                <div class="vpm-footer vpm-mono">
                    <span id="vpmFooterWindow">Strictly isolated discovery dataset (252 trading days out-of-sample locked)</span>
                    <span>Mouse wheel = H-Zoom &bull; Drag chart = Pan &bull; Drag right axis = V-Zoom &bull; Double-click axis = Reset</span>
                </div>
            </div>
        `;
        document.body.appendChild(wrap);
        modalEl = wrap;

        wrap.addEventListener("click", closeValidatedPairModal);
        document.getElementById("vpmCloseBtn").addEventListener("click", closeValidatedPairModal);
        document.addEventListener("keydown", (e) => {
            if (e.key === "Escape" && modalEl && modalEl.classList.contains("open")) {
                closeValidatedPairModal();
            }
        });

        wrap.querySelectorAll(".vpm-range-btn").forEach((btn) => {
            btn.addEventListener("click", () => {
                currentRangeBars = parseInt(btn.getAttribute("data-bars") || "63", 10);
                wrap.querySelectorAll(".vpm-range-btn").forEach((b) => b.classList.toggle("active", b === btn));
                applyVisibleRange(currentRangeBars);
            });
        });

        wrap.querySelectorAll(".vpm-view-btn").forEach((btn) => {
            btn.addEventListener("click", () => {
                currentViewMode = btn.getAttribute("data-view") || "base100";
                wrap.querySelectorAll(".vpm-view-btn").forEach((b) => b.classList.toggle("active", b === btn));
                updateMainSeriesData();
            });
        });

        wrap.querySelectorAll(".vpm-scale-btn").forEach((btn) => {
            btn.addEventListener("click", () => {
                currentScaleMode = parseInt(btn.getAttribute("data-scale") || "0", 10);
                wrap.querySelectorAll(".vpm-scale-btn").forEach((b) => b.classList.toggle("active", b === btn));
                if (mainChart) {
                    mainChart.priceScale("right").applyOptions({ mode: currentScaleMode, autoScale: true });
                }
            });
        });

        wrap.querySelectorAll(".vpm-sub-btn").forEach((btn) => {
            btn.addEventListener("click", () => {
                currentSubMode = btn.getAttribute("data-sub") || "zscore";
                wrap.querySelectorAll(".vpm-sub-btn").forEach((b) => b.classList.toggle("active", b === btn));
                updateSubSeriesData();
            });
        });

        document.getElementById("vpmZoomInBtn").addEventListener("click", () => zoomHorizontal(0.65));
        document.getElementById("vpmZoomOutBtn").addEventListener("click", () => zoomHorizontal(1.45));
        document.getElementById("vpmResetBtn").addEventListener("click", () => {
            if (mainChart) {
                mainChart.priceScale("right").applyOptions({ autoScale: true, mode: currentScaleMode });
            }
            if (subChart) {
                subChart.priceScale("right").applyOptions({ autoScale: true });
            }
            applyVisibleRange(currentRangeBars);
        });

        return modalEl;
    }

    function destroyCharts() {
        if (resizeObserver) {
            try { resizeObserver.disconnect(); } catch (_) {}
            resizeObserver = null;
        }
        if (mainChart) {
            try { mainChart.remove(); } catch (_) {}
            mainChart = null;
        }
        if (subChart) {
            try { subChart.remove(); } catch (_) {}
            subChart = null;
        }
        seriesY = null;
        seriesX = null;
        subSeries = null;
        subMeanLine = null;
    }

    function closeValidatedPairModal() {
        if (!modalEl) return;
        modalEl.classList.remove("open");
        destroyCharts();
    }

    function zoomHorizontal(factor) {
        if (!mainChart || !currentPayload) return;
        const ts = mainChart.timeScale();
        const range = ts.getVisibleLogicalRange();
        const total = currentPayload.series.dates.length;
        if (!range || !total) return;
        const span = Math.max(10, (range.to - range.from) * factor);
        const right = Math.min(total - 1, range.to);
        const left = Math.max(0, right - span);
        ts.setVisibleLogicalRange({ from: left, to: right });
    }

    function applyVisibleRange(bars) {
        if (!mainChart || !currentPayload) return;
        const n = currentPayload.series.dates.length;
        if (!n) return;
        if (!bars || bars <= 0 || bars >= n) {
            mainChart.timeScale().setVisibleLogicalRange({ from: 0, to: n - 1 });
        } else {
            mainChart.timeScale().setVisibleLogicalRange({ from: Math.max(0, n - bars), to: n - 1 });
        }
    }

    function renderMetrics(pair, win) {
        const grid = document.getElementById("vpmMetricsGrid");
        const items = [
            { label: "Correlation (ρ)", val: fmtNum(pair.correlation, 4), gate: "Gate ≥ 0.45 (Trend ≥ 0.78) ✓" },
            { label: "Hedge Ratio (β)", val: fmtNum(pair.hedge_ratio_beta, 4), gate: `0.4–2.5 ✓ (α=${fmtNum(pair.intercept_alpha, 3)})` },
            { label: "Engle-Granger p", val: fmtNum(pair.coint_pvalue, 4), gate: "Gate < 0.14 ✓" },
            { label: "ADF Spread p", val: fmtNum(pair.adf_pvalue, 5), gate: "Gate < 0.05 ✓" },
            { label: "Half-Life (HL)", val: `${fmtNum(pair.half_life_days, 2)}d`, gate: "Gate 3.0–26.0d ✓" },
            { label: "Hurst Exponent", val: fmtNum(pair.hurst_exponent, 4), gate: "Gate < 0.48 ✓" },
            { label: "Crossings / Yr", val: `${fmtNum(pair.zero_crossings_per_year, 1)}x`, gate: "Gate ≥ 12.0/yr ✓" },
            { label: "Latest Spread / Z", val: `${fmtNum(pair.zscore_latest, 2)}σ`, gate: `S_t=${fmtNum(pair.spread_latest, 4)} (Aligned ${pair.alignment_pct || 100}%)` },
        ];
        grid.innerHTML = items.map((it) => `
            <div class="vpm-stat-card">
                <div class="vpm-stat-label">${escapeHtml(it.label)}</div>
                <div class="vpm-stat-val vpm-mono">${escapeHtml(it.val)}</div>
                <div class="vpm-stat-gate vpm-mono">${escapeHtml(it.gate)}</div>
            </div>
        `).join("");

        document.getElementById("vpmTitle").innerHTML = `${escapeHtml(pair.stock_y)} &harr; ${escapeHtml(pair.stock_x)}`;
        document.getElementById("vpmSectorBadge").textContent = pair.sector || "Sector";
        const fnoEl = document.getElementById("vpmFnoBadge");
        fnoEl.textContent = pair.is_fno ? "NSE F&O Eligible ✓" : "Cash Only (Non-F&O)";
        document.getElementById("vpmSubtitle").textContent =
            `Discovery Window: ${win.formation_start || "--"} to ${win.formation_end || "--"} (${pair.aligned_days || win.total_points || 0} trading days) · Out-of-Sample Locked: ${win.holdout_start || "--"} to ${win.holdout_end || "--"}`;
        document.getElementById("vpmFormulaText").textContent =
            `S_t = ln(${pair.stock_y}) - (${fmtNum(pair.intercept_alpha, 4)} + ${fmtNum(pair.hedge_ratio_beta, 4)} · ln(${pair.stock_x}))`;
        document.getElementById("vpmFooterWindow").textContent =
            `Chart shows exact ${win.formation_start} → ${win.formation_end} formation dataset (${win.total_points} sessions)`;
    }

    function updateMainSeriesData() {
        if (!seriesY || !seriesX || !currentPayload) return;
        const s = currentPayload.series;
        const dates = s.dates || [];
        let valsY = s.norm_y;
        let valsX = s.norm_x;
        if (currentViewMode === "hedged") {
            valsY = s.norm_y;
            valsX = s.norm_x_hedged;
        } else if (currentViewMode === "raw") {
            valsY = s.close_y;
            valsX = s.close_x;
        }
        seriesY.setData(dates.map((d, i) => ({ time: d, value: valsY[i] })));
        seriesX.setData(dates.map((d, i) => ({ time: d, value: valsX[i] })));
        if (mainChart) {
            mainChart.priceScale("right").applyOptions({ autoScale: true, mode: currentScaleMode });
        }
        updateLegendAtIndex(dates.length - 1);
    }

    function updateSubSeriesData() {
        if (!subSeries || !currentPayload) return;
        const s = currentPayload.series;
        const dates = s.dates || [];
        if (currentSubMode === "spread") {
            subSeries.applyOptions({ title: "Spread S_t", color: "#A78BFA" });
            subSeries.setData(dates.map((d, i) => ({ time: d, value: s.spread[i] })));
            if (subMeanLine) {
                subMeanLine.setData(
                    dates.map((d, i) => s.spread_mean_20[i] !== null ? ({ time: d, value: s.spread_mean_20[i] }) : null).filter(Boolean)
                );
            }
        } else {
            subSeries.applyOptions({ title: "20D Z-Score", color: "#34D399" });
            subSeries.setData(dates.map((d, i) => ({ time: d, value: s.zscore[i] })));
            if (subMeanLine) {
                subMeanLine.setData(dates.map((d) => ({ time: d, value: 0.0 })));
            }
        }
        if (subChart) {
            subChart.priceScale("right").applyOptions({ autoScale: true });
        }
    }

    function updateLegendAtIndex(idx) {
        if (!currentPayload) return;
        const p = currentPayload.pair;
        const s = currentPayload.series;
        if (idx < 0 || idx >= s.dates.length) return;
        const dt = s.dates[idx];
        const yInr = s.close_y[idx];
        const xInr = s.close_x[idx];
        const yIdx = s.norm_y[idx];
        const xIdx = currentViewMode === "hedged" ? s.norm_x_hedged[idx] : s.norm_x[idx];
        const z = s.zscore[idx];
        const sp = s.spread[idx];

        document.getElementById("vpmLegendY").textContent =
            currentViewMode === "raw"
                ? `${p.stock_y}: ₹${fmtNum(yInr, 2)}`
                : `${p.stock_y}: ₹${fmtNum(yInr, 2)} (Idx ${fmtNum(yIdx, 2)})`;
        document.getElementById("vpmLegendX").textContent =
            currentViewMode === "raw"
                ? `${p.stock_x}: ₹${fmtNum(xInr, 2)}`
                : `${p.stock_x}: ₹${fmtNum(xInr, 2)} (${currentViewMode === "hedged" ? "β-Idx" : "Idx"} ${fmtNum(xIdx, 2)})`;
        document.getElementById("vpmCrosshairMeta").textContent =
            `${dt} | Spread: ${fmtNum(sp, 4)} | 20D Z: ${fmtNum(z, 2)}σ`;
    }

    function renderCharts(payload) {
        destroyCharts();
        if (typeof window.LightweightCharts === "undefined") {
            throw new Error("Local LightweightCharts library is missing.");
        }
        const mainEl = document.getElementById("vpmMainChart");
        const subEl = document.getElementById("vpmSubChart");
        const p = payload.pair;
        const s = payload.series;

        const baseOpts = {
            layout: {
                background: { type: "solid", color: "#090D14" },
                textColor: "#94A3B8",
                fontFamily: "'JetBrains Mono', monospace",
                fontSize: 11,
            },
            grid: {
                vertLines: { color: "rgba(255, 255, 255, 0.04)" },
                horzLines: { color: "rgba(255, 255, 255, 0.05)" },
            },
            crosshair: {
                mode: window.LightweightCharts.CrosshairMode.Normal,
                vertLine: { color: "rgba(148, 163, 184, 0.45)", width: 1, style: 2 },
                horzLine: { color: "rgba(148, 163, 184, 0.45)", width: 1, style: 2 },
            },
            handleScroll: {
                mouseWheel: true,
                pressedMouseMove: true,
                horzTouchDrag: true,
                vertTouchDrag: true,
            },
            handleScale: {
                mouseWheel: true,
                pinch: true,
                axisPressedMouseMove: { time: true, price: true },
                axisDoubleClickReset: { time: true, price: true },
            },
            rightPriceScale: {
                borderColor: "rgba(255, 255, 255, 0.10)",
                scaleMargins: { top: 0.08, bottom: 0.08 },
                mode: currentScaleMode,
            },
            timeScale: {
                borderColor: "rgba(255, 255, 255, 0.10)",
                timeVisible: false,
                rightOffset: 4,
            },
        };

        mainChart = window.LightweightCharts.createChart(mainEl, {
            ...baseOpts,
            width: mainEl.clientWidth || 1000,
            height: 350,
        });

        seriesY = mainChart.addLineSeries({
            color: "#38BDF8",
            lineWidth: 2,
            title: p.stock_y,
            priceLineVisible: false,
        });
        seriesX = mainChart.addLineSeries({
            color: "#F59E0B",
            lineWidth: 2,
            title: p.stock_x,
            priceLineVisible: false,
        });

        subChart = window.LightweightCharts.createChart(subEl, {
            ...baseOpts,
            width: subEl.clientWidth || 1000,
            height: 175,
            rightPriceScale: {
                borderColor: "rgba(255, 255, 255, 0.10)",
                scaleMargins: { top: 0.10, bottom: 0.10 },
            },
        });

        subSeries = subChart.addLineSeries({
            color: "#34D399",
            lineWidth: 1.8,
            title: "20D Z-Score",
            priceLineVisible: false,
        });
        subMeanLine = subChart.addLineSeries({
            color: "rgba(148, 163, 184, 0.55)",
            lineWidth: 1,
            lineStyle: 2,
            priceLineVisible: false,
            lastValueVisible: false,
        });
        subSeries.createPriceLine({ price: 2.0, color: "rgba(239,68,68,0.65)", lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: "+2σ" });
        subSeries.createPriceLine({ price: -2.0, color: "rgba(16,185,129,0.65)", lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: "-2σ" });

        updateMainSeriesData();
        updateSubSeriesData();
        applyVisibleRange(currentRangeBars);
        if (currentRangeBars > 0 && s.dates.length) {
            subChart.timeScale().setVisibleLogicalRange({
                from: Math.max(0, s.dates.length - currentRangeBars),
                to: s.dates.length - 1,
            });
        } else {
            subChart.timeScale().fitContent();
        }

        // Bidirectional time scale sync
        mainChart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
            if (isSyncingRange || !range || !subChart) return;
            isSyncingRange = true;
            try { subChart.timeScale().setVisibleLogicalRange(range); } finally { isSyncingRange = false; }
        });
        subChart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
            if (isSyncingRange || !range || !mainChart) return;
            isSyncingRange = true;
            try { mainChart.timeScale().setVisibleLogicalRange(range); } finally { isSyncingRange = false; }
        });

        // Crosshair readout
        const dateIndex = {};
        s.dates.forEach((d, idx) => { dateIndex[d] = idx; });
        mainChart.subscribeCrosshairMove((param) => {
            if (!param || !param.time) {
                updateLegendAtIndex(s.dates.length - 1);
                return;
            }
            const idx = dateIndex[String(param.time)];
            if (idx !== undefined) updateLegendAtIndex(idx);
        });

        resizeObserver = new ResizeObserver(() => {
            if (mainChart && mainEl.clientWidth > 50) mainChart.applyOptions({ width: mainEl.clientWidth });
            if (subChart && subEl.clientWidth > 50) subChart.applyOptions({ width: subEl.clientWidth });
        });
        resizeObserver.observe(mainEl);
        resizeObserver.observe(subEl);
    }

    async function openValidatedPairModal(pairId) {
        const modal = ensureModal();
        currentRangeBars = 63; // Default 3 months view
        currentViewMode = "base100";
        currentSubMode = "zscore";
        currentScaleMode = 0;

        modal.querySelectorAll(".vpm-range-btn").forEach((b) => b.classList.toggle("active", b.getAttribute("data-bars") === "63"));
        modal.querySelectorAll(".vpm-view-btn").forEach((b) => b.classList.toggle("active", b.getAttribute("data-view") === "base100"));
        modal.querySelectorAll(".vpm-scale-btn").forEach((b) => b.classList.toggle("active", b.getAttribute("data-scale") === "0"));
        modal.querySelectorAll(".vpm-sub-btn").forEach((b) => b.classList.toggle("active", b.getAttribute("data-sub") === "zscore"));

        modal.classList.add("open");
        document.getElementById("vpmTitle").textContent = `Loading ${pairId}...`;
        document.getElementById("vpmMetricsGrid").innerHTML = "";

        try {
            const resp = await fetch(`/api/pairs/validated/${encodeURIComponent(pairId)}/chart`);
            const data = await resp.json();
            if (!resp.ok || data.status !== "SUCCESS") {
                throw new Error(data.message || "Failed to load pair chart series.");
            }
            currentPayload = data;
            renderMetrics(data.pair, data.window);
            requestAnimationFrame(() => renderCharts(data));
        } catch (err) {
            document.getElementById("vpmTitle").textContent = `${pairId} — Load Error`;
            document.getElementById("vpmSubtitle").textContent = err.message || String(err);
        }
    }

    window.openValidatedPairModal = openValidatedPairModal;
    window.closeValidatedPairModal = closeValidatedPairModal;
})();
