/**
 * VectorTrade — Self-Hosted TradingView-Style Stock Candlestick Chart Modal
 * Uses locally vendored LightweightCharts (/static/js/lightweight-charts.standalone.production.js).
 * Zero external requests to tradingview.com. Displays Daily OHLCV, Price, 50 MA,
 * BB Lower 20 (plus BB Middle/Upper 20), Volume, Crosshair OHLCV Legend, and Order Levels.
 */
(function () {
    "use strict";

    let modalEl = null;
    let chart = null;
    let candleSeries = null;
    let ma50Series = null;
    let bbLowerSeries = null;
    let bbMiddleSeries = null;
    let bbUpperSeries = null;
    let volumeSeries = null;
    let resizeObserver = null;

    let currentSymbol = "";
    let currentDays = 180;
    let currentMeta = {};
    let currentPayload = null;
    let priceLines = [];

    const visibleState = {
        ma50: true,
        bbLower: true,
        bbBand: true,
        volume: true,
    };

    function fmtInr(v) {
        if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
        return "₹" + Number(v).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    }

    function fmtVol(v) {
        const n = Number(v || 0);
        if (!n) return "--";
        if (n >= 1e7) return (n / 1e7).toFixed(2) + " Cr";
        if (n >= 1e5) return (n / 1e5).toFixed(2) + " L";
        if (n >= 1e3) return (n / 1e3).toFixed(1) + " K";
        return String(n);
    }

    function escapeHtml(str) {
        return String(str || "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");
    }

    function ensureStyles() {
        if (document.getElementById("vt-stock-chart-modal-styles")) return;
        const style = document.createElement("style");
        style.id = "vt-stock-chart-modal-styles";
        style.textContent = `
            #vtStockChartModal { font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif; }
            #vtStockChartModal .vt-mono { font-family: 'JetBrains Mono', Menlo, Monaco, Consolas, monospace; font-variant-numeric: tabular-nums; }
            tr[data-chart-symbol], .vt-chart-clickable { cursor: pointer; }
            tr[data-chart-symbol]:hover td:first-child, tr.vt-chart-row-hover:hover td:first-child { color: #60A5FA; }
        `;
        document.head.appendChild(style);
    }

    function ensureModal() {
        if (modalEl) return modalEl;
        ensureStyles();

        const wrap = document.createElement("div");
        wrap.id = "vtStockChartModal";
        wrap.className = "fixed inset-0 z-[100] hidden flex items-center justify-center bg-black/80 p-3 sm:p-6";
        wrap.innerHTML = `
            <div class="relative w-full max-w-6xl bg-[#0B0F17] border border-white/[0.10] rounded-2xl shadow-2xl overflow-hidden flex flex-col max-h-[94vh]" onclick="event.stopPropagation()">
                <!-- TradingView-Style Top Toolbar -->
                <div class="px-4 sm:px-5 py-3 bg-[#111622] border-b border-white/[0.08] flex flex-wrap items-center justify-between gap-3">
                    <div class="flex flex-wrap items-center gap-3 min-w-0">
                        <div class="flex items-center space-x-2">
                            <span id="vtChartSymbol" class="vt-mono text-base sm:text-lg font-bold text-[#F1F5F9] tracking-tight">--</span>
                            <span class="px-2 py-0.5 rounded text-[10px] vt-mono font-semibold bg-[#19202E] text-[#94A3B8] border border-white/[0.08]">NSE &bull; 1D</span>
                        </div>
                        <span id="vtChartCompany" class="text-xs text-[#94A3B8] truncate max-w-[200px] sm:max-w-[260px]"></span>
                        <div class="flex items-center space-x-2 pl-2 border-l border-white/[0.08]">
                            <span id="vtChartLtp" class="vt-mono text-base font-bold text-[#F1F5F9]">--</span>
                            <span id="vtChartChange" class="vt-mono text-xs font-semibold px-2 py-0.5 rounded bg-white/[0.04] text-[#94A3B8]">--</span>
                        </div>
                    </div>

                    <div class="flex flex-wrap items-center gap-2">
                        <!-- Range Buttons -->
                        <div class="flex items-center bg-[#0A0D14] p-0.5 rounded-lg border border-white/[0.08] text-[11px] vt-mono">
                            <button type="button" data-vt-days="65" class="vt-range-btn px-2 py-1 rounded text-[#94A3B8] hover:text-white">3M</button>
                            <button type="button" data-vt-days="130" class="vt-range-btn px-2 py-1 rounded text-[#94A3B8] hover:text-white">6M</button>
                            <button type="button" data-vt-days="180" class="vt-range-btn px-2 py-1 rounded bg-[#19202E] text-[#F1F5F9] font-semibold">9M</button>
                            <button type="button" data-vt-days="220" class="vt-range-btn px-2 py-1 rounded text-[#94A3B8] hover:text-white">1Y</button>
                        </div>

                        <!-- Indicator Toggles -->
                        <div class="flex items-center gap-1.5 text-[11px] vt-mono">
                            <button type="button" id="vtToggleMa50" class="px-2.5 py-1 rounded-lg border border-[#38BDF8]/40 bg-[#38BDF8]/10 text-[#38BDF8] flex items-center space-x-1.5">
                                <span class="h-2 w-2 rounded-full bg-[#38BDF8]"></span><span>50 MA</span>
                            </button>
                            <button type="button" id="vtToggleBbLower" class="px-2.5 py-1 rounded-lg border border-[#F59E0B]/40 bg-[#F59E0B]/10 text-[#F59E0B] flex items-center space-x-1.5">
                                <span class="h-2 w-2 rounded-full bg-[#F59E0B]"></span><span>BB Lower 20</span>
                            </button>
                            <button type="button" id="vtToggleBbBand" class="px-2.5 py-1 rounded-lg border border-indigo-400/35 bg-indigo-500/10 text-indigo-300 hidden sm:flex items-center space-x-1.5">
                                <span class="h-2 w-2 rounded-full bg-indigo-400"></span><span>BB Band</span>
                            </button>
                            <button type="button" id="vtToggleVol" class="px-2.5 py-1 rounded-lg border border-emerald-400/35 bg-emerald-500/10 text-emerald-300 hidden md:flex items-center space-x-1.5">
                                <span>Vol</span>
                            </button>
                        </div>

                        <button type="button" id="vtChartRefreshBtn" title="Refresh live candle &amp; indicator data" class="px-2.5 py-1 rounded-lg bg-[#19202E] hover:bg-[#222B3D] border border-white/[0.10] text-xs text-[#E2E8F0]">↻</button>
                        <button type="button" id="vtChartCloseBtn" title="Close (Esc)" class="h-8 w-8 rounded-lg bg-[#19202E] hover:bg-rose-500/20 border border-white/[0.10] text-[#94A3B8] hover:text-rose-300 flex items-center justify-center text-sm font-bold">&times;</button>
                    </div>
                </div>

                <!-- Main TradingView-Style Chart Canvas Container -->
                <div class="relative flex-1 bg-[#0B0F17] min-h-[380px] sm:min-h-[450px]">
                    <!-- Floating OHLCV + Indicator Legend -->
                    <div id="vtChartLegend" class="absolute top-2.5 left-3 right-16 z-20 pointer-events-none flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] vt-mono bg-[#0B0F17]/80 px-2.5 py-1 rounded-md border border-white/[0.06] w-fit max-w-[calc(100%-5rem)]">
                        <span id="vtLegDate" class="text-[#94A3B8]">--</span>
                        <span>O <strong id="vtLegO" class="text-[#E2E8F0]">--</strong></span>
                        <span>H <strong id="vtLegH" class="text-[#E2E8F0]">--</strong></span>
                        <span>L <strong id="vtLegL" class="text-[#E2E8F0]">--</strong></span>
                        <span>C <strong id="vtLegC" class="text-[#E2E8F0]">--</strong></span>
                        <span class="text-[#38BDF8]">50MA <strong id="vtLegMa50">--</strong></span>
                        <span class="text-[#F59E0B]">BB Lower 20 <strong id="vtLegBbLow">--</strong></span>
                        <span class="text-indigo-300 hidden sm:inline">BB Mid <strong id="vtLegBbMid">--</strong></span>
                        <span class="text-[#94A3B8] hidden md:inline">Vol <strong id="vtLegVol">--</strong></span>
                    </div>

                    <!-- Loading Overlay -->
                    <div id="vtChartLoading" class="absolute inset-0 z-30 flex items-center justify-center bg-[#0B0F17]/90">
                        <div class="flex flex-col items-center space-y-2 text-xs vt-mono text-[#94A3B8]">
                            <div class="h-6 w-6 rounded-full border-2 border-[#38BDF8] border-t-transparent animate-spin"></div>
                            <span>Loading daily candles, 50 MA &amp; BB Lower 20...</span>
                        </div>
                    </div>

                    <!-- Error Overlay -->
                    <div id="vtChartError" class="hidden absolute inset-0 z-30 flex items-center justify-center bg-[#0B0F17]/95 p-6 text-center">
                        <div class="max-w-md space-y-2">
                            <div class="text-sm font-semibold text-rose-400">Chart Data Unavailable</div>
                            <p id="vtChartErrorMsg" class="text-xs text-[#94A3B8]"></p>
                        </div>
                    </div>

                    <!-- Chart Mount -->
                    <div id="vtChartCanvas" class="w-full h-[380px] sm:h-[450px]"></div>
                </div>

                <!-- Bottom Technical & Order Context Strip -->
                <div class="px-4 sm:px-5 py-2.5 bg-[#111622] border-t border-white/[0.08] flex flex-wrap items-center justify-between gap-3 text-[11px] vt-mono">
                    <div class="flex flex-wrap items-center gap-x-4 gap-y-1 text-[#94A3B8]">
                        <span>Price vs 50MA: <strong id="vtStatMaDist" class="text-[#F1F5F9]">--</strong></span>
                        <span>Low - BB Lower(20): <strong id="vtStatBbDist" class="text-[#F59E0B]">--</strong></span>
                        <span id="vtOrderLevelsText" class="hidden text-emerald-300"></span>
                    </div>
                    <div class="flex items-center space-x-2 text-[#64748B]">
                        <span id="vtChartCacheBadge" class="px-2 py-0.5 rounded bg-[#19202E] text-[#94A3B8] border border-white/[0.06]">--</span>
                    </div>
                </div>
            </div>
        `;
        document.body.appendChild(wrap);
        modalEl = wrap;

        wrap.addEventListener("click", closeModal);
        wrap.querySelector("#vtChartCloseBtn").addEventListener("click", closeModal);
        wrap.querySelector("#vtChartRefreshBtn").addEventListener("click", () => {
            if (currentSymbol) loadAndRender(currentSymbol, currentDays, true, currentMeta);
        });

        wrap.querySelectorAll(".vt-range-btn").forEach((btn) => {
            btn.addEventListener("click", () => {
                const d = Number(btn.getAttribute("data-vt-days") || 180);
                currentDays = d;
                wrap.querySelectorAll(".vt-range-btn").forEach((b) => {
                    b.className = "vt-range-btn px-2 py-1 rounded text-[#94A3B8] hover:text-white";
                });
                btn.className = "vt-range-btn px-2 py-1 rounded bg-[#19202E] text-[#F1F5F9] font-semibold";
                if (currentSymbol) loadAndRender(currentSymbol, currentDays, false, currentMeta);
            });
        });

        wrap.querySelector("#vtToggleMa50").addEventListener("click", () => {
            visibleState.ma50 = !visibleState.ma50;
            if (ma50Series) ma50Series.applyOptions({ visible: visibleState.ma50 });
            wrap.querySelector("#vtToggleMa50").style.opacity = visibleState.ma50 ? "1" : "0.45";
        });
        wrap.querySelector("#vtToggleBbLower").addEventListener("click", () => {
            visibleState.bbLower = !visibleState.bbLower;
            if (bbLowerSeries) bbLowerSeries.applyOptions({ visible: visibleState.bbLower });
            wrap.querySelector("#vtToggleBbLower").style.opacity = visibleState.bbLower ? "1" : "0.45";
        });
        wrap.querySelector("#vtToggleBbBand").addEventListener("click", () => {
            visibleState.bbBand = !visibleState.bbBand;
            if (bbMiddleSeries) bbMiddleSeries.applyOptions({ visible: visibleState.bbBand });
            if (bbUpperSeries) bbUpperSeries.applyOptions({ visible: visibleState.bbBand });
            wrap.querySelector("#vtToggleBbBand").style.opacity = visibleState.bbBand ? "1" : "0.45";
        });
        wrap.querySelector("#vtToggleVol").addEventListener("click", () => {
            visibleState.volume = !visibleState.volume;
            if (volumeSeries) volumeSeries.applyOptions({ visible: visibleState.volume });
            wrap.querySelector("#vtToggleVol").style.opacity = visibleState.volume ? "1" : "0.45";
        });

        document.addEventListener("keydown", (e) => {
            if (e.key === "Escape" && modalEl && !modalEl.classList.contains("hidden")) {
                closeModal();
            }
        });

        return modalEl;
    }

    function updateLegend(bar) {
        if (!bar || !modalEl) return;
        const isUp = Number(bar.close) >= Number(bar.open);
        modalEl.querySelector("#vtLegDate").textContent = bar.time || "--";
        modalEl.querySelector("#vtLegO").textContent = fmtInr(bar.open);
        modalEl.querySelector("#vtLegH").textContent = fmtInr(bar.high);
        modalEl.querySelector("#vtLegL").textContent = fmtInr(bar.low);
        const closeEl = modalEl.querySelector("#vtLegC");
        closeEl.textContent = fmtInr(bar.close);
        closeEl.className = isUp ? "text-[#10B981]" : "text-[#F43F5E]";
        modalEl.querySelector("#vtLegMa50").textContent = fmtInr(bar.ma50);
        modalEl.querySelector("#vtLegBbLow").textContent = fmtInr(bar.bb_lower_20);
        modalEl.querySelector("#vtLegBbMid").textContent = fmtInr(bar.bb_middle_20);
        modalEl.querySelector("#vtLegVol").textContent = fmtVol(bar.volume);
    }

    function initChartInstance() {
        const container = modalEl.querySelector("#vtChartCanvas");
        if (chart) {
            try { chart.remove(); } catch (_) {}
            chart = null;
        }
        if (resizeObserver) {
            try { resizeObserver.disconnect(); } catch (_) {}
            resizeObserver = null;
        }
        container.innerHTML = "";
        priceLines = [];

        if (typeof window.LightweightCharts === "undefined") {
            throw new Error("Local charting engine failed to load.");
        }

        chart = window.LightweightCharts.createChart(container, {
            width: container.clientWidth || 900,
            height: container.clientHeight || 430,
            layout: {
                background: { type: "solid", color: "#0B0F17" },
                textColor: "#94A3B8",
                fontFamily: "'JetBrains Mono', monospace",
                fontSize: 11,
            },
            grid: {
                vertLines: { color: "rgba(255, 255, 255, 0.04)" },
                horzLines: { color: "rgba(255, 255, 255, 0.04)" },
            },
            crosshair: {
                mode: window.LightweightCharts.CrosshairMode.Normal,
                vertLine: { color: "rgba(148, 163, 184, 0.4)", width: 1, style: 2 },
                horzLine: { color: "rgba(148, 163, 184, 0.4)", width: 1, style: 2 },
            },
            rightPriceScale: {
                borderColor: "rgba(255, 255, 255, 0.08)",
                scaleMargins: { top: 0.14, bottom: 0.20 },
            },
            timeScale: {
                borderColor: "rgba(255, 255, 255, 0.08)",
                timeVisible: false,
                rightOffset: 6,
            },
        });

        volumeSeries = chart.addHistogramSeries({
            priceFormat: { type: "volume" },
            priceScaleId: "",
            visible: visibleState.volume,
        });
        volumeSeries.priceScale().applyOptions({
            scaleMargins: { top: 0.84, bottom: 0 },
        });

        bbUpperSeries = chart.addLineSeries({
            color: "rgba(129, 140, 248, 0.45)",
            lineWidth: 1,
            lineStyle: 2,
            priceLineVisible: false,
            lastValueVisible: false,
            visible: visibleState.bbBand,
        });
        bbMiddleSeries = chart.addLineSeries({
            color: "rgba(148, 163, 184, 0.55)",
            lineWidth: 1,
            lineStyle: 2,
            priceLineVisible: false,
            lastValueVisible: false,
            visible: visibleState.bbBand,
        });
        bbLowerSeries = chart.addLineSeries({
            color: "#F59E0B",
            lineWidth: 2,
            title: "BB Low 20",
            priceLineVisible: false,
            visible: visibleState.bbLower,
        });
        ma50Series = chart.addLineSeries({
            color: "#38BDF8",
            lineWidth: 2,
            title: "50 MA",
            priceLineVisible: false,
            visible: visibleState.ma50,
        });
        candleSeries = chart.addCandlestickSeries({
            upColor: "#10B981",
            downColor: "#F43F5E",
            borderUpColor: "#10B981",
            borderDownColor: "#F43F5E",
            wickUpColor: "#10B981",
            wickDownColor: "#F43F5E",
        });

        chart.subscribeCrosshairMove((param) => {
            if (!currentPayload || !currentPayload.candles || !currentPayload.candles.length) return;
            if (!param || !param.time) {
                updateLegend(currentPayload.latest_candle || currentPayload.candles[currentPayload.candles.length - 1]);
                return;
            }
            const tStr = typeof param.time === "string" ? param.time : "";
            const found = currentPayload.candles.find((c) => c.time === tStr);
            if (found) updateLegend(found);
        });

        if (typeof ResizeObserver !== "undefined") {
            resizeObserver = new ResizeObserver((entries) => {
                if (!chart || !entries.length) return;
                const { width, height } = entries[0].contentRect;
                if (width > 50 && height > 100) {
                    chart.applyOptions({ width: Math.floor(width), height: Math.floor(height) });
                }
            });
            resizeObserver.observe(container);
        }
    }

    async function loadAndRender(symbol, days, force, meta) {
        const loadingEl = modalEl.querySelector("#vtChartLoading");
        const errEl = modalEl.querySelector("#vtChartError");
        loadingEl.classList.remove("hidden");
        errEl.classList.add("hidden");

        modalEl.querySelector("#vtChartSymbol").textContent = symbol;
        modalEl.querySelector("#vtChartCompany").textContent = meta.name || "";
        modalEl.querySelector("#vtChartLtp").textContent = "--";
        modalEl.querySelector("#vtChartChange").textContent = "--";

        try {
            const url = `/api/stocks/${encodeURIComponent(symbol)}/chart?days=${encodeURIComponent(days)}&force=${force ? "true" : "false"}`;
            const resp = await fetch(url);
            const data = await resp.json();
            if (!resp.ok || data.status !== "SUCCESS" || !Array.isArray(data.candles) || !data.candles.length) {
                throw new Error(data.message || `HTTP ${resp.status}`);
            }

            currentPayload = data;
            const candles = data.candles;
            const latest = data.latest_candle || candles[candles.length - 1];

            modalEl.querySelector("#vtChartSymbol").textContent = data.symbol;
            modalEl.querySelector("#vtChartCompany").textContent = data.company_name && data.company_name !== data.symbol ? data.company_name : (meta.name || "");
            modalEl.querySelector("#vtChartLtp").textContent = fmtInr(data.live_ltp || latest.close);

            const chg = Number(data.day_change || 0);
            const chgPct = Number(data.day_change_pct || 0);
            const chgEl = modalEl.querySelector("#vtChartChange");
            const sign = chg >= 0 ? "+" : "";
            chgEl.textContent = `${sign}${chg.toFixed(2)} (${sign}${chgPct.toFixed(2)}%)`;
            chgEl.className = chg >= 0
                ? "vt-mono text-xs font-semibold px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-400 border border-emerald-500/25"
                : "vt-mono text-xs font-semibold px-2 py-0.5 rounded bg-rose-500/15 text-rose-400 border border-rose-500/25";

            initChartInstance();

            candleSeries.setData(candles.map((c) => ({
                time: c.time, open: c.open, high: c.high, low: c.low, close: c.close,
            })));
            volumeSeries.setData(candles.map((c) => ({
                time: c.time,
                value: c.volume || 0,
                color: c.close >= c.open ? "rgba(16, 185, 129, 0.28)" : "rgba(244, 63, 94, 0.28)",
            })));
            ma50Series.setData(candles.filter((c) => c.ma50 !== null).map((c) => ({ time: c.time, value: c.ma50 })));
            bbLowerSeries.setData(candles.filter((c) => c.bb_lower_20 !== null).map((c) => ({ time: c.time, value: c.bb_lower_20 })));
            bbMiddleSeries.setData(candles.filter((c) => c.bb_middle_20 !== null).map((c) => ({ time: c.time, value: c.bb_middle_20 })));
            bbUpperSeries.setData(candles.filter((c) => c.bb_upper_20 !== null).map((c) => ({ time: c.time, value: c.bb_upper_20 })));

            // Merge clicked row Entry/SL/Target with backend order_context
            const ctx = data.order_context || {};
            const entryPx = Number(meta.entry || ctx.entry_price || 0);
            const slPx = Number(meta.sl || ctx.sl_price || 0);
            const targetPx = Number(meta.target || ctx.target_price || 0);

            if (entryPx > 0) {
                priceLines.push(candleSeries.createPriceLine({
                    price: entryPx, color: "#38BDF8", lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: "Entry",
                }));
            }
            if (slPx > 0) {
                priceLines.push(candleSeries.createPriceLine({
                    price: slPx, color: "#F43F5E", lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: "SL",
                }));
            }
            if (targetPx > 0) {
                priceLines.push(candleSeries.createPriceLine({
                    price: targetPx, color: "#10B981", lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: "Target",
                }));
            }

            chart.timeScale().fitContent();
            updateLegend(latest);

            // Bottom stats
            const maDistEl = modalEl.querySelector("#vtStatMaDist");
            if (latest.ma50) {
                const pct = ((Number(data.live_ltp || latest.close) - Number(latest.ma50)) / Number(latest.ma50)) * 100;
                maDistEl.textContent = `${fmtInr(latest.ma50)} (${pct >= 0 ? "+" : ""}${pct.toFixed(2)}%)`;
                maDistEl.className = pct >= 0 ? "text-emerald-400" : "text-rose-400";
            } else {
                maDistEl.textContent = "--";
            }

            const bbDistEl = modalEl.querySelector("#vtStatBbDist");
            if (latest.bb_lower_20) {
                const dist = Number(latest.low) - Number(latest.bb_lower_20);
                bbDistEl.textContent = `${fmtInr(latest.bb_lower_20)} (Diff: ${dist >= 0 ? "+" : ""}${dist.toFixed(2)})`;
            } else {
                bbDistEl.textContent = "--";
            }

            const ordLevelsEl = modalEl.querySelector("#vtOrderLevelsText");
            if (entryPx > 0 || slPx > 0 || targetPx > 0) {
                const parts = [];
                if (entryPx > 0) parts.push(`Entry: ${fmtInr(entryPx)}`);
                if (slPx > 0) parts.push(`SL: ${fmtInr(slPx)}`);
                if (targetPx > 0) parts.push(`Target: ${fmtInr(targetPx)}`);
                ordLevelsEl.textContent = parts.join(" • ");
                ordLevelsEl.classList.remove("hidden");
            } else {
                ordLevelsEl.classList.add("hidden");
            }

            const badgeEl = modalEl.querySelector("#vtChartCacheBadge");
            const srcTag = data.data_source === "LOCAL_5Y_LIVE_SYNC" || data.data_source === "LOCAL_5Y_ARCHIVE"
                ? "Local 5Y + Live"
                : "Live Daily";
            badgeEl.textContent = `${data.cache_hit ? "Cached Today" : "Fresh"} (${data.cache_date}) • ${srcTag}`;
        } catch (err) {
            errEl.classList.remove("hidden");
            modalEl.querySelector("#vtChartErrorMsg").textContent = err.message || "Failed to load chart.";
        } finally {
            loadingEl.classList.add("hidden");
        }
    }

    function openStockChartModal(symbol, meta) {
        const clean = String(symbol || "").trim().toUpperCase().replace(/\.(NS|BO)$/i, "").replace(/-EQ$/i, "");
        if (!clean || clean === "--" || clean === "CASH" || clean === "UNKNOWN") return;
        ensureModal();
        currentSymbol = clean;
        currentMeta = meta || {};
        modalEl.classList.remove("hidden");
        document.body.style.overflow = "hidden";
        loadAndRender(clean, currentDays, false, currentMeta);
    }

    function closeModal() {
        if (!modalEl) return;
        modalEl.classList.add("hidden");
        document.body.style.overflow = "";
    }

    function extractSymbolFromRow(tr) {
        if (!tr) return "";
        if (tr.dataset && tr.dataset.chartSymbol) return tr.dataset.chartSymbol;
        // Skip transaction ledger rows or modal summary rows
        if (tr.closest("#modalThresholdTbody") || tr.closest("#vtStockChartModal")) return "";
        const candidates = tr.querySelectorAll("td");
        for (let i = 0; i < Math.min(3, candidates.length); i++) {
            const cell = candidates[i];
            // Explicit symbol elements used across VectorTrade tables
            const symNode = cell.querySelector("span.font-bold, div.font-bold, strong");
            if (symNode) {
                const txt = (symNode.textContent || "").trim().split(/\s+/)[0].replace(/[^A-Za-z0-9&-]/g, "");
                if (/^[A-Z0-9&-]{2,15}$/.test(txt) && !/^(CASH|BUY|SELL|LONG|SHORT|HOLD|CNC|MIS|MKT|LIMIT|ARMED|RUNNING|COMPLETED)$/.test(txt)) {
                    return txt;
                }
            }
        }
        return "";
    }

    document.addEventListener("click", function (ev) {
        if (ev.target.closest("#vtStockChartModal")) return;
        // Ignore clicks on buttons, links, inputs, or explicitly excluded elements
        if (ev.target.closest("button, a, input, select, textarea, label, .no-chart-click")) return;

        const explicit = ev.target.closest("[data-chart-symbol]");
        if (explicit) {
            const sym = explicit.getAttribute("data-chart-symbol");
            openStockChartModal(sym, {
                name: explicit.getAttribute("data-chart-name") || "",
                entry: explicit.getAttribute("data-chart-entry") || "",
                sl: explicit.getAttribute("data-chart-sl") || "",
                target: explicit.getAttribute("data-chart-target") || "",
            });
            return;
        }

        const tr = ev.target.closest("tbody tr");
        if (!tr) return;
        // Only auto-trigger on stock/order tables (skip non-stock summary tables)
        if (
            tr.closest("#confirmedTableBody, #waitlistTableBody, #allOrdersTableBody, #tradebookTableBody, #allocationTableBody, #ordersTableBody, #analysisTableBody, #table50MABody, #tradeLedgerTableBody50ma, #tradeLedgerTableBodyGlobal") ||
            tr.closest("[data-stock-table='true']") ||
            tr.hasAttribute("data-symbol")
        ) {
            const sym = tr.getAttribute("data-symbol") || extractSymbolFromRow(tr);
            if (sym) openStockChartModal(sym, {});
        }
    });

    window.openStockChartModal = openStockChartModal;
    window.closeStockChartModal = closeModal;
})();
