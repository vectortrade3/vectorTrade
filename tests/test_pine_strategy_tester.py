"""
Comprehensive verification tests for TradingView Pine Script Strategy Tester (Offline App)
and manual-only offline execution guarantees.
"""

from __future__ import annotations

import os
import time

from offline.app import app
from offline.pine_engine import PineValidationError, compile_and_validate_pine
from offline.scheduler import OfflineDailyScheduler
import offline.strategy_tester as st_mod
from offline.strategy_tester import build_excel_workbook_bytes, execute_strategy_backtest, validate_script_payload


EMA40_USER_SCRIPT = """//@version=6
strategy(
     "EMA 40 Pullback Pyramid Strategy",
     overlay              = true,
     initial_capital      = 1000,
     default_qty_type     = strategy.percent_of_equity,
     default_qty_value    = 33,
     pyramiding           = 3,
     commission_type      = strategy.commission.percent,
     commission_value     = 0.1,
     slippage             = 1,
     margin_long          = 0,
     margin_short         = 0,
     use_bar_magnifier    = false,
     calc_on_order_fills  = false,
     calc_on_every_tick   = false,
     process_orders_on_close = false)

startDate = input.time(timestamp("2018-01-01T00:00:00"), "Start Date")
endDate   = input.time(timestamp("2069-12-31T00:00:00"), "End Date")
timeCondition = time >= startDate and time <= endDate

fastLen = input.int(40, "Fast EMA length")
diLen     = input.int(14, "DI length")
adxSmooth = input.int(14, "ADX smoothing")
adxThresh = input.float(20, "ADX min. to trade")
usePullback = input.bool(true, "Enable pullback re-entry")
pullbackAtr = input.float(1.0, "Pullback distance x ATR", minval = 0.0, step = 0.1, active = usePullback)
atrLen      = input.int(14, "ATR length", active = usePullback)
minBarsBetweenEntries = input.int(5, "Minimum bars between entries", minval = 0)
useEmaCrossSignals = input.bool(true, "Use EMA 40 cross buy/sell signals")
emaCrossMode       = input.string("Close", "EMA cross detection mode", options = ["Close", "Wick"])
emaCrossForOrders  = input.bool(true, "Use EMA cross signals in strategy orders")

fast = ta.ema(close, fastLen)
[diP, diM, adxV] = ta.dmi(diLen, adxSmooth)
atrV = ta.atr(atrLen)

colUp   = fast > fast[1]
colDown = fast < fast[1]
bullFlip = colUp and not colUp[1]
bearFlip = colDown and not colDown[1]
trendIn = colUp and adxV > adxThresh
baseEntry = bullFlip and adxV > adxThresh
touchedFast = low <= fast + atrV * pullbackAtr
recovered   = close > fast and close > open

var bool pullbackArmed = false
pullbackCandidate = usePullback and trendIn and (pullbackArmed or touchedFast) and recovered and not baseEntry

emaBuyClose  = ta.crossover(close, fast)
emaSellClose = ta.crossunder(close, fast)
emaBuyWick  = low <= fast and close > fast
emaSellWick = high >= fast and close < fast
emaBuySignal = useEmaCrossSignals and timeCondition and (emaCrossMode == "Close" ? emaBuyClose : emaBuyWick)
emaSellSignal = useEmaCrossSignals and timeCondition and (emaCrossMode == "Close" ? emaSellClose : emaSellWick)
exitSignal = bearFlip

var int lastEntryBar = na
canEnter = na(lastEntryBar) or bar_index - lastEntryBar >= minBarsBetweenEntries

longCond = (baseEntry or pullbackCandidate or (emaCrossForOrders and emaBuySignal)) and canEnter and timeCondition
exitCond = (exitSignal or (emaCrossForOrders and emaSellSignal)) and timeCondition

if longCond
    strategy.entry("L", strategy.long)
    lastEntryBar := bar_index

if exitCond
    strategy.close_all()

if not trendIn or exitCond
    pullbackArmed := false
else if pullbackCandidate
    pullbackArmed := false
else if touchedFast
    pullbackArmed := true

plotshape(baseEntry and canEnter and timeCondition, title = "Base entry", style = shape.triangleup, location = location.belowbar, color = color.new(color.green, 0), size = size.tiny, text = "BUY")
plotshape(pullbackCandidate and canEnter and timeCondition, title = "Pullback entry", style = shape.triangleup, location = location.belowbar, color = color.new(color.aqua, 0), size = size.tiny, text = "ADD")
plotshape(exitSignal and timeCondition, title = "Original EMA slope sell", style = shape.triangledown, location = location.abovebar, color = color.new(color.red, 0), size = size.small, text = "SELL", display = display.none)
plotshape(emaBuySignal, title = "Buy signal", style = shape.triangleup, location = location.belowbar, color = color.new(color.blue, 0), size = size.small, text = "BUY")
plotshape(emaSellSignal, title = "Sell signal", style = shape.triangledown, location = location.abovebar, color = color.new(color.orange, 0), size = size.small, text = "SELL")
"""


def test_validation_catches_incomplete_and_invalid_scripts():
    assert not validate_script_payload("")["valid"]

    # Unclosed parenthesis
    bad_paren = '//@version=5\nstrategy("Broken", overlay=true\nfast = ta.ema(close, 20)'
    res = validate_script_payload(bad_paren)
    assert not res["valid"]
    assert "unclosed" in res["message"].lower()

    # Empty if-block (incomplete copy-paste)
    bad_if = '//@version=5\nstrategy("BrokenIf")\nb = ta.crossover(close, ta.sma(close, 20))\nif b\n'
    res_if = validate_script_payload(bad_if)
    assert not res_if["valid"]

    # Trailing operator at EOF
    bad_op = '//@version=5\nstrategy("TrailingOp")\na = ta.sma(close, 20) +'
    res_op = validate_script_payload(bad_op)
    assert not res_op["valid"]

    # Complete Pine syntax, but NO buy/sell signal or label
    no_sig = '//@version=5\nindicator("Just MA")\nm = ta.sma(close, 20)\nplot(m)'
    res_ns = validate_script_payload(no_sig)
    assert not res_ns["valid"]
    assert "no entry/exit" in res_ns["message"].lower() or "signals" in res_ns["message"].lower()

    # Undefined variable caught by dry-run
    undef = '//@version=5\nindicator("Undef")\nplotshape(unknownSeries > 0, text="BUY")'
    res_ud = validate_script_payload(undef)
    assert not res_ud["valid"]


def test_ema40_user_script_single_stock_and_overrides():
    vm, info = compile_and_validate_pine(EMA40_USER_SCRIPT)
    assert info["title"] == "EMA 40 Pullback Pyramid Strategy"
    assert info["pine_version"] == 6
    assert info["signal_mode"] == "STRATEGY_ORDERS"
    assert len(info["inputs"]) == 13
    assert any(l["label"] == "BUY" and l["intent"] == "BUY" for l in info["label_signals"])
    assert any(l["label"] == "ADD" and l["intent"] == "BUY" for l in info["label_signals"])
    assert any(l["label"] == "SELL" and l["intent"] == "SELL" for l in info["label_signals"])

    res_default = execute_strategy_backtest(EMA40_USER_SCRIPT, symbol_scope="RELIANCE", initial_capital=100000.0)
    res_fast20 = execute_strategy_backtest(
        EMA40_USER_SCRIPT,
        symbol_scope="RELIANCE",
        initial_capital=100000.0,
        input_overrides={"fastLen": 20},
    )
    assert set(res_default["horizons"].keys()) == {"1Y", "3Y", "5Y"}
    assert res_default["horizons"]["5Y"]["total_trades"] > 0
    assert res_default["horizons"]["5Y"]["total_trades"] != res_fast20["horizons"]["5Y"]["total_trades"]


def test_indicator_plotshape_and_label_new_adaptation():
    supertrend_indicator = """//@version=5
indicator("Supertrend Plotshape Indicator", overlay=true)
[st, dir] = ta.supertrend(3.0, 10)
buySig = ta.crossunder(dir, 0)
sellSig = ta.crossover(dir, 0)
plotshape(buySig, title="Buy", style=shape.triangleup, location=location.belowbar, text="BUY")
plotshape(sellSig, title="Sell", style=shape.triangledown, location=location.abovebar, text="SELL")
"""
    res_st = execute_strategy_backtest(supertrend_indicator, symbol_scope="TCS", initial_capital=100000.0)
    assert res_st["inspection"]["signal_mode"] == "LABEL_PLOTSHAPE_SIGNALS"
    assert res_st["horizons"]["5Y"]["total_trades"] > 0
    assert res_st["horizons"]["5Y"]["total_signals_detected"] > 0

    label_new_script = """//@version=4
study("EMA Cross Label.new Test", overlay=true)
fast = ema(close, 12)
slow = ema(close, 26)
if crossover(fast, slow)
    label.new(bar_index, low, "BUY")
if crossunder(fast, slow)
    label.new(bar_index, high, "SELL")
"""
    res_ln = execute_strategy_backtest(label_new_script, symbol_scope="INFY", initial_capital=100000.0)
    assert res_ln["inspection"]["signal_mode"] == "LABEL_PLOTSHAPE_SIGNALS"
    assert res_ln["horizons"]["3Y"]["total_trades"] > 0


def test_offline_scheduler_disabled_by_default_manual_only():
    os.environ.pop("OFFLINE_AUTO_SCHEDULER_ENABLED", None)
    sched = OfflineDailyScheduler(check_interval_seconds=60)
    sched.start()
    assert sched._running is False


def test_flask_strategy_tester_routes_and_nav():
    client = app.test_client()

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "/strategy-tester" in r_home.get_data(as_text=True)

    r_tester = client.get("/strategy-tester")
    assert r_tester.status_code == 200
    html = r_tester.get_data(as_text=True)
    assert "TradingView Pine Script Strategy Tester" in html
    assert "/strategy-tester" in html
    assert "allHorizonKpiSections" in html
    assert "Executed Trades" not in html
    assert "detailTable" not in html

    from offline.strategy_tester import list_available_symbols
    syms = list_available_symbols()
    assert len(syms) == 207
    assert "360ONE" in syms and "RELIANCE" in syms

    # Validation endpoint rejects incomplete script with HTTP 400
    r_bad = client.post("/api/strategy-tester/validate", json={"source": "strategy('x'"})
    assert r_bad.status_code == 400
    assert r_bad.get_json()["valid"] is False

    # Validation endpoint accepts complete script
    r_ok = client.post("/api/strategy-tester/validate", json={"source": EMA40_USER_SCRIPT})
    assert r_ok.status_code == 200
    assert r_ok.get_json()["valid"] is True

    # Run endpoint triggers job ONLY on explicit click & completes on single symbol
    r_run = client.post("/api/strategy-tester/run", json={
        "source": EMA40_USER_SCRIPT,
        "symbol_scope": "SBIN",
        "initial_capital": 100000,
    })
    assert r_run.status_code == 200
    assert r_run.get_json()["status"] == "STARTED"

    deadline = time.time() + 15.0
    final_job = None
    while time.time() < deadline:
        st_res = client.get("/api/strategy-tester/status").get_json()["job"]
        if st_res["status"] in ("COMPLETED", "ERROR"):
            final_job = st_res
            break
        time.sleep(0.15)
    assert final_job is not None and final_job["status"] == "COMPLETED"
    assert final_job["result"]["horizons"]["1Y"]["total_trades"] >= 0
    assert final_job["result"]["horizons"]["5Y"]["total_trades"] > 0


def test_community_script_hex_import_partial_close_and_trade_stats():
    community_script = """//@version=6
strategy("Dow Hex & Partial TP", overlay=true, initial_capital=16600, commission_value=0.055)
import TradingView/ta/7
lenFast = input.int(20, "Fast EMA")
lenSlow = input.int(40, "Slow EMA")
e1 = ta.ema(close, lenFast)
e2 = ta.ema(close, lenSlow)
var float tp1 = na
lastPx = strategy.opentrades.entry_price(strategy.opentrades - 1)
if strategy.position_size == 0 and ta.crossover(e1, e2)
    strategy.entry("Long", strategy.long)
    alert('{"Side":"Buy"}', alert.freq_once_per_bar)
    tp1 := close * 1.03
if strategy.position_size > 0 and high > tp1
    strategy.close("Long", "Long TP1", qty_percent=30)
    tp1 := na
if strategy.position_size > 0 and ta.crossunder(e1, e2)
    strategy.close("Long", "Exit")
colHex = strategy.position_size > 0 ? color.lime : #e42c2c
plot(tp1, color=colHex, style=plot.style_linebr)
if strategy.closedtrades > 0
    lastPct = strategy.closedtrades.profit_percent(strategy.closedtrades - 1)
    bar_msg = str.tostring(math.round(lastPct, 1))
    label.new(bar_index, high, text=bar_msg, style=label.style_label_down)
"""
    val = validate_script_payload(community_script)
    assert val["valid"] is True
    res = execute_strategy_backtest(community_script, symbol_scope="RELIANCE", initial_capital=100000.0)
    assert res["horizons"]["5Y"]["total_trades"] > 0


def test_batch_validation_and_single_traversal_unbiased_parity():
    from offline.strategy_tester import validate_batch_scripts, execute_batch_strategy_backtests

    s_pine = """//@version=5
strategy("Batch EMA Cross", overlay=true, commission_value=0.1)
e1 = ta.ema(close, 20)
e2 = ta.ema(close, 50)
if ta.crossover(e1, e2)
    strategy.entry("L", strategy.long)
if ta.crossunder(e1, e2)
    strategy.close_all()
"""
    s_txt = """//@version=5
indicator("Batch RSI Label", overlay=true)
r = ta.rsi(close, 14)
plotshape(ta.crossover(r, 35), title="Buy", style=shape.triangleup, location=location.belowbar, text="BUY")
plotshape(ta.crossunder(r, 70), title="Sell", style=shape.triangledown, location=location.abovebar, text="SELL")
"""
    s_broken = '//@version=5\nstrategy("Broken"\na = ta.ema(close, 20)'

    vr = validate_batch_scripts([
        {"filename": "EMA_Cross.pine", "source": s_pine},
        {"filename": "RSI_Label.txt", "source": s_txt},
        {"filename": "Broken_File.txt", "source": s_broken},
        {"filename": "NotAllowed.csv", "source": s_pine},
    ])
    assert vr["valid_count"] == 2
    assert vr["invalid_count"] == 2
    assert vr["results"][0]["valid"] is True
    assert vr["results"][1]["valid"] is True
    assert vr["results"][2]["valid"] is False
    assert vr["results"][3]["valid"] is False
    assert "extension" in vr["results"][3]["message"].lower()

    # Single-traversal batch vs individual runs must yield IDENTICAL metrics (zero bias)
    batch = execute_batch_strategy_backtests(
        [
            {"filename": "EMA_Cross.pine", "source": s_pine},
            {"filename": "RSI_Label.txt", "source": s_txt},
            {"filename": "Broken_File.txt", "source": s_broken},
        ],
        symbol_scope="RELIANCE",
        initial_capital=100000.0,
    )
    assert batch["files_valid"] == 2
    assert batch["files_invalid"] == 1
    assert [st["tab_name"] for st in batch["strategies"]] == ["EMA_Cross.pine", "RSI_Label.txt"]

    single1 = execute_strategy_backtest(s_pine, symbol_scope="RELIANCE", initial_capital=100000.0)
    single2 = execute_strategy_backtest(s_txt, symbol_scope="RELIANCE", initial_capital=100000.0)
    for h in ("1Y", "3Y", "5Y"):
        assert batch["strategies"][0]["horizons"][h]["net_return_pct"] == single1["horizons"][h]["net_return_pct"]
        assert batch["strategies"][0]["horizons"][h]["total_trades"] == single1["horizons"][h]["total_trades"]
        assert batch["strategies"][1]["horizons"][h]["net_return_pct"] == single2["horizons"][h]["net_return_pct"]
        assert batch["strategies"][1]["horizons"][h]["total_trades"] == single2["horizons"][h]["total_trades"]


def test_flask_batch_endpoints_and_ui():
    client = app.test_client()
    r_page = client.get("/strategy-tester")
    assert r_page.status_code == 200
    html = r_page.get_data(as_text=True)
    assert "batchDropzone" in html
    assert "strategyTabsBar" in html
    assert ".pine" in html and ".txt" in html

    s_a = """//@version=5
strategy("FlaskBatchA", overlay=true)
if ta.crossover(ta.ema(close, 15), ta.ema(close, 45))
    strategy.entry("L", strategy.long)
if ta.crossunder(ta.ema(close, 15), ta.ema(close, 45))
    strategy.close_all()
"""
    s_bad = "strategy('broken'"

    r_val = client.post("/api/strategy-tester/validate-batch", json={
        "scripts": [
            {"filename": "A.pine", "source": s_a},
            {"filename": "Bad.txt", "source": s_bad},
        ]
    })
    assert r_val.status_code == 200
    vjson = r_val.get_json()
    assert vjson["valid_count"] == 1
    assert vjson["invalid_count"] == 1

    r_run = client.post("/api/strategy-tester/run-batch", json={
        "scripts": [
            {"filename": "A.pine", "source": s_a},
            {"filename": "Bad.txt", "source": s_bad},
        ],
        "symbol_scope": "TCS",
        "initial_capital": 100000,
    })
    assert r_run.status_code == 200
    assert r_run.get_json()["status"] == "STARTED"

    deadline = time.time() + 15.0
    final_job = None
    while time.time() < deadline:
        st_res = client.get("/api/strategy-tester/status").get_json()["job"]
        if st_res["status"] in ("COMPLETED", "ERROR"):
            final_job = st_res
            break
        time.sleep(0.15)
    assert final_job is not None and final_job["status"] == "COMPLETED"
    res = final_job["result"]
    assert res["files_valid"] == 1 and res["files_invalid"] == 1
    assert res["strategies"][0]["tab_name"] == "A.pine"


def test_excel_export_guard_and_workbook():
    from io import BytesIO
    import openpyxl

    client = app.test_client()

    # 1. Before any strategy is analyzed, button is disabled and API returns 400
    with st_mod._JOB_LOCK:
        saved_job = dict(st_mod._JOB_STATE)
        st_mod._JOB_STATE.update({
            "status": "IDLE",
            "progress": 0,
            "stage": "IDLE",
            "message": "",
            "started_at": None,
            "finished_at": None,
            "result": None,
        })
    try:
        r_page = client.get("/strategy-tester")
        assert r_page.status_code == 200
        html = r_page.get_data(as_text=True)
        assert 'id="btnExportExcel"' in html
        assert 'onclick="exportResultsExcel()" disabled' in html

        r_guard = client.get("/api/strategy-tester/export-excel")
        assert r_guard.status_code == 400
        assert r_guard.get_json()["status"] == "ERROR"
    finally:
        with st_mod._JOB_LOCK:
            st_mod._JOB_STATE.update(saved_job)

    # 2. Single-strategy export: 1 worksheet with merged title, bold headers, and red drawdown styling
    s_alpha = """//@version=5
strategy("StratAlpha", overlay=true)
if ta.crossover(ta.ema(close, 12), ta.ema(close, 36))
    strategy.entry("L", strategy.long)
if ta.crossunder(ta.ema(close, 12), ta.ema(close, 36))
    strategy.close_all()
"""
    s_beta = """//@version=5
strategy("StratBeta", overlay=true)
if ta.crossover(ta.sma(close, 20), ta.sma(close, 50))
    strategy.entry("L", strategy.long)
if ta.crossunder(ta.sma(close, 20), ta.sma(close, 50))
    strategy.close_all()
"""

    single_res = execute_strategy_backtest(s_alpha, symbol_scope="RELIANCE", initial_capital=100000.0)
    built_single = build_excel_workbook_bytes(single_res)
    assert built_single is not None
    single_bytes, single_fname = built_single
    assert single_fname.endswith(".xlsx")
    wb_single = openpyxl.load_workbook(BytesIO(single_bytes))
    assert len(wb_single.sheetnames) == 1
    ws1 = wb_single[wb_single.sheetnames[0]]
    assert len(ws1.merged_cells.ranges) >= 4
    assert ws1["A1"].font.bold is True
    assert "Net Return %" in [ws1.cell(row=5, column=c).value for c in range(1, 13)]
    assert ws1.cell(row=5, column=4).font.bold is True
    # Max Drawdown % column (col 10 on rows 6..8) uses subtle red fill (#FEE2E2)
    dd_fill = ws1.cell(row=6, column=10).fill.start_color.rgb or ""
    assert dd_fill.endswith("FEE2E2")
    net_val = ws1.cell(row=6, column=4).value or 0.0
    net_fill = ws1.cell(row=6, column=4).fill.start_color.rgb or ""
    if net_val > 0:
        assert net_fill.endswith("DCFCE7")
    elif net_val < 0:
        assert net_fill.endswith("FEE2E2")

    # 3. Multi-strategy batch via Flask endpoint -> All Strategies summary + 1 sheet per strategy
    r_run = client.post("/api/strategy-tester/run-batch", json={
        "scripts": [
            {"filename": "StratAlpha.pine", "source": s_alpha},
            {"filename": "StratBeta.txt", "source": s_beta},
        ],
        "symbol_scope": "RELIANCE",
        "initial_capital": 100000,
    })
    assert r_run.status_code == 200
    deadline = time.time() + 15.0
    final_job = None
    while time.time() < deadline:
        st_res = client.get("/api/strategy-tester/status").get_json()["job"]
        if st_res["status"] in ("COMPLETED", "ERROR"):
            final_job = st_res
            break
        time.sleep(0.15)
    assert final_job is not None and final_job["status"] == "COMPLETED"

    r_xlsx = client.get("/api/strategy-tester/export-excel")
    assert r_xlsx.status_code == 200
    assert "spreadsheetml.sheet" in (r_xlsx.content_type or "")
    wb_batch = openpyxl.load_workbook(BytesIO(r_xlsx.data))
    assert wb_batch.sheetnames[0] == "All Strategies"
    assert len(wb_batch.sheetnames) == 3
    ws_sum = wb_batch["All Strategies"]
    assert len(ws_sum.merged_cells.ranges) >= 2
    assert ws_sum["A6"].value == "StratAlpha.pine"
    assert ws_sum["A7"].value == "StratBeta.txt"
    # Verify per-strategy worksheets exist, carry bold headers, and are center-aligned
    for sname in wb_batch.sheetnames[1:]:
        ws_s = wb_batch[sname]
        assert ws_s["A1"].font.bold is True
        assert ws_s["A1"].alignment.horizontal == "center"
        assert ws_s["A5"].font.bold is True
        assert ws_s["A5"].alignment.horizontal == "center"
        assert ws_s["B6"].alignment.horizontal == "center"
        assert len(ws_s.merged_cells.ranges) >= 4
        # Section 2 trade breakdown columns
        sec2_hdr_vals = [ws_s.cell(row=11, column=c).value for c in range(1, 14)]
        assert "Profit Trades" in sec2_hdr_vals
        assert "SL / Loss Trades" in sec2_hdr_vals
        assert "Neutral Trades" in sec2_hdr_vals
        assert "Avg Hold (All)" in sec2_hdr_vals
        assert "Avg Hold (Profit)" in sec2_hdr_vals


def test_10y_analysis_trade_metrics_and_saved_library(tmp_path):
    from io import BytesIO
    import openpyxl

    client = app.test_client()
    orig_saved_dir = st_mod.SAVED_STRATEGIES_DIR
    st_mod.SAVED_STRATEGIES_DIR = tmp_path / "saved_strategies"
    try:
        # 0. Guard: exporting saved strategies returns 400 when library is empty
        r_empty_exp = client.get("/api/strategy-tester/saved/export-excel")
        assert r_empty_exp.status_code == 400

        s1 = """//@version=5
strategy("SavedStratOne", overlay=true)
if ta.crossover(ta.ema(close, 15), ta.ema(close, 45))
    strategy.entry("L", strategy.long)
if ta.crossunder(ta.ema(close, 15), ta.ema(close, 45))
    strategy.close_all()
"""
        s2 = """//@version=5
strategy("SavedStratTwo", overlay=true)
if ta.crossover(ta.sma(close, 10), ta.sma(close, 30))
    strategy.entry("L", strategy.long)
if ta.crossunder(ta.sma(close, 10), ta.sma(close, 30))
    strategy.close_all()
"""
        # 1. Run batch on RELIANCE (which has ~2,527 rows = full 10Y)
        r_run = client.post("/api/strategy-tester/run-batch", json={
            "scripts": [
                {"filename": "GoodStrat1.pine", "source": s1},
                {"filename": "OtherStrat2.pine", "source": s2},
            ],
            "symbol_scope": "RELIANCE",
            "initial_capital": 100000,
        })
        assert r_run.status_code == 200
        deadline = time.time() + 15.0
        final_job = None
        while time.time() < deadline:
            st_res = client.get("/api/strategy-tester/status").get_json()["job"]
            if st_res["status"] in ("COMPLETED", "ERROR"):
                final_job = st_res
                break
            time.sleep(0.15)
        assert final_job is not None and final_job["status"] == "COMPLETED"

        # Verify partitioned trade stats, holding times, and unconstrained all_triggers metrics
        h5 = final_job["result"]["strategies"][0]["horizons"]["5Y"]
        assert h5["total_trades"] == h5["profit_trades"] + h5["sl_trades"] + h5["neutral_trades"]
        assert "avg_holding_days" in h5 and "avg_hold_profit_days" in h5
        at5 = h5.get("all_triggers")
        assert at5 is not None
        assert at5["total_trades"] >= h5["total_trades"]
        assert at5["total_trades"] == at5["profit_trades"] + at5["sl_trades"] + at5["neutral_trades"]

        # 2. Save ONLY strategy 1 (GoodStrat1.pine) into app-managed saved_strategies folder
        r_save = client.post("/api/strategy-tester/saved/save", json={"tab_ids": ["strat_0"]})
        assert r_save.status_code == 200
        s_json = r_save.get_json()
        assert len(s_json["saved"]) == 1
        saved_id = s_json["saved"][0]["saved_id"]
        saved_folder = st_mod.SAVED_STRATEGIES_DIR / saved_id
        assert (saved_folder / "GoodStrat1.pine").exists()
        assert (saved_folder / "strategy_result.json").exists()

        # Verify list + get endpoints
        r_list = client.get("/api/strategy-tester/saved").get_json()
        assert len(r_list["saved_strategies"]) == 1
        assert r_list["saved_strategies"][0]["has_10y"] is False

        r_get = client.get(f"/api/strategy-tester/saved/{saved_id}").get_json()
        assert r_get["strategy"]["filename"] == "GoodStrat1.pine"
        assert "SavedStratOne" in r_get["strategy"]["source"]

        # 3. Trigger on-demand 10-Year (2520d) analysis for this saved strategy
        r_10y = client.post("/api/strategy-tester/run-10y", json={
            "strategy_index": 0,
            "saved_id": saved_id,
        })
        assert r_10y.status_code == 200
        deadline10 = time.time() + 20.0
        final_10y = None
        while time.time() < deadline10:
            st_res = client.get("/api/strategy-tester/status").get_json()["job"]
            if st_res["status"] in ("COMPLETED", "ERROR"):
                final_10y = st_res
                break
            time.sleep(0.15)
        assert final_10y is not None and final_10y["status"] == "COMPLETED"
        h10 = final_10y["result"]["strategies"][0]["horizons"].get("10Y")
        assert h10 is not None
        assert h10["trading_days"] >= 2400
        assert h10["total_trades"] == h10["profit_trades"] + h10["sl_trades"] + h10["neutral_trades"]

        # Saved library entry should also now reflect 10Y analyzed!
        r_list2 = client.get("/api/strategy-tester/saved").get_json()
        assert r_list2["saved_strategies"][0]["has_10y"] is True

        # 4. Export Excel strictly for Saved Strategies Only -> includes 10Y row cleanly & center aligned
        r_saved_xlsx = client.get("/api/strategy-tester/saved/export-excel")
        assert r_saved_xlsx.status_code == 200
        wb_sv = openpyxl.load_workbook(BytesIO(r_saved_xlsx.data))
        assert len(wb_sv.sheetnames) == 1
        ws_sv = wb_sv[wb_sv.sheetnames[0]]
        horizons_col = [ws_sv.cell(row=r, column=1).value for r in range(6, 10)]
        assert horizons_col == ["1Y", "3Y", "5Y", "10Y"]
        assert ws_sv["A1"].alignment.horizontal == "center"
        assert ws_sv["D9"].alignment.horizontal == "center"

        # 5. Simulate legacy saved strategy (old schema_version=1 without all_triggers)
        import json as _json
        rec_raw = _json.loads((saved_folder / "strategy_result.json").read_text(encoding="utf-8"))
        rec_raw.pop("schema_version", None)
        for hk_old in rec_raw["horizons"].values():
            hk_old.pop("all_triggers", None)
        (saved_folder / "strategy_result.json").write_text(_json.dumps(rec_raw), encoding="utf-8")

        r_stale_list = client.get("/api/strategy-tester/saved").get_json()
        assert r_stale_list["saved_strategies"][0]["needs_update"] is True
        r_stale_open = client.get(f"/api/strategy-tester/saved/{saved_id}")
        assert r_stale_open.status_code == 409
        assert r_stale_open.get_json()["needs_update"] is True
        r_stale_exp = client.get("/api/strategy-tester/saved/export-excel")
        assert r_stale_exp.status_code == 400

        # Trigger Update endpoint -> recalculates with latest schema & unblocks Open
        r_upd = client.post(f"/api/strategy-tester/saved/{saved_id}/update")
        assert r_upd.status_code == 200
        deadline_upd = time.time() + 20.0
        upd_job = None
        while time.time() < deadline_upd:
            st_res = client.get("/api/strategy-tester/status").get_json()["job"]
            if st_res["status"] in ("COMPLETED", "ERROR"):
                upd_job = st_res
                break
            time.sleep(0.15)
        assert upd_job is not None and upd_job["status"] == "COMPLETED"
        r_fresh_list = client.get("/api/strategy-tester/saved").get_json()
        assert r_fresh_list["saved_strategies"][0]["needs_update"] is False
        assert r_fresh_list["saved_strategies"][0]["has_10y"] is True
        r_fresh_open = client.get(f"/api/strategy-tester/saved/{saved_id}")
        assert r_fresh_open.status_code == 200
        assert "all_triggers" in r_fresh_open.get_json()["strategy"]["horizons"]["5Y"]

        # 6. Clean delete saved strategy
        r_del = client.delete(f"/api/strategy-tester/saved/{saved_id}")
        assert r_del.status_code == 200
        assert len(r_del.get_json()["saved_strategies"]) == 0
    finally:
        st_mod.SAVED_STRATEGIES_DIR = orig_saved_dir


def test_all_triggers_exceeds_capped_portfolio_across_universe():
    # Use a low-cap max_positions=1 across ALL stocks so Portfolio skips concurrent entries
    # while All Triggers tests every single signal across stocks cleanly.
    s_break = """//@version=5
strategy("AllTriggersMultiStock", overlay=true)
if ta.crossover(ta.ema(close, 10), ta.ema(close, 30))
    strategy.entry("L", strategy.long)
if ta.crossunder(ta.ema(close, 10), ta.ema(close, 30))
    strategy.close_all()
"""
    res = execute_strategy_backtest(s_break, symbol_scope="ALL", initial_capital=100000.0, max_positions=2)
    h1 = res["horizons"]["1Y"]
    at1 = h1["all_triggers"]
    assert at1["total_trades"] > h1["total_trades"]
    assert at1["peak_concurrent_positions"] > 2
    assert len(at1["equity_curve"]) > 10
    assert at1["total_trades"] == at1["profit_trades"] + at1["sl_trades"] + at1["neutral_trades"]




