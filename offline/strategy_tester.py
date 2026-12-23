"""
VectorTrade Offline - TradingView Pine Script Strategy Tester (1Y / 3Y / 5Y NSE Backtester)

Runs STRICTLY on explicit user click (zero background automation or scheduled tasks).
Loads local daily OHLCV datasets from `stocks_past_data/raw/*.csv`, compiles & validates
user-pasted TradingView Pine Script via `offline.pine_engine`, and runs 1Y (252d),
3Y (756d), and 5Y (1260d) portfolio & per-stock backtests with real progress reporting.
"""

from __future__ import annotations

import copy
import glob
import json
import os
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from offline.pine_engine import PineValidationError, compile_and_validate_pine

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "stocks_past_data" / "raw"
GEN_DATA_DIR = BASE_DIR / "5_year_data" / "generated"
SAVED_STRATEGIES_DIR = BASE_DIR / "offline" / "saved_strategies"

HORIZON_BARS = {
    "1Y": 252,
    "3Y": 756,
    "5Y": 1260,
    "10Y": 2520,
}
DEFAULT_HORIZONS = ("1Y", "3Y", "5Y")
ALL_HORIZON_ORDER = ("1Y", "3Y", "5Y", "10Y")
NEUTRAL_PCT_THRESHOLD = 0.25
RESULT_SCHEMA_VERSION = 2
WARMUP_BARS = 250
ALLOWED_SCRIPT_EXTENSIONS = {".pine", ".txt", ".pinescript"}

_MP_VMS: List[Tuple[str, Any, float, float, str]] = []

_UNIVERSE_CACHE_LOCK = threading.Lock()
_UNIVERSE_CACHE: Optional[Dict[str, Dict[str, Any]]] = None
_BENCHMARK_CACHE: Optional[Dict[str, float]] = None  # date -> Nifty50 close

_JOB_LOCK = threading.Lock()
_JOB_THREAD: Optional[threading.Thread] = None
_JOB_STATE: Dict[str, Any] = {
    "status": "IDLE",
    "progress": 0,
    "stage": "IDLE",
    "message": "Paste a TradingView Pine Script strategy and click Validate & Run Backtest.",
    "error": None,
    "started_at": None,
    "finished_at": None,
    "elapsed_sec": 0.0,
    "result": None,
}


def _discover_stock_files() -> Dict[str, Path]:
    """
    Dynamically discovers all local NSE stock CSVs across `5_year_data/generated`
    and `stocks_past_data/raw` without hardcoding universe size.
    Prefers `stocks_past_data/raw` when a symbol exists in both (more recent dates).
    """
    discovered: Dict[str, Path] = {}
    for folder in (GEN_DATA_DIR, RAW_DATA_DIR):
        if folder.exists():
            for fp in sorted(folder.glob("*_data.csv")):
                sym = fp.name.replace("_data.csv", "").upper()
                discovered[sym] = fp
    return dict(sorted(discovered.items()))


def load_market_universe() -> tuple[Dict[str, Dict[str, Any]], Dict[str, float]]:
    """Loads local NSE daily OHLCV CSVs into memory once for fast repeated testing."""
    global _UNIVERSE_CACHE, _BENCHMARK_CACHE
    with _UNIVERSE_CACHE_LOCK:
        if _UNIVERSE_CACHE is not None and _BENCHMARK_CACHE is not None:
            return _UNIVERSE_CACHE, _BENCHMARK_CACHE

        universe: Dict[str, Dict[str, Any]] = {}
        bench: Dict[str, float] = {}
        files_map = _discover_stock_files()

        # Sort so RAW_DATA_DIR files load early, ensuring Nifty50_Close covers the latest calendar dates
        ordered_items = sorted(
            files_map.items(),
            key=lambda kv: (0 if kv[1].parent == RAW_DATA_DIR else 1, kv[0]),
        )

        for sym, fp in ordered_items:
            try:
                df = pd.read_csv(fp)
                if df.empty or "Date" not in df.columns or "Close" not in df.columns:
                    continue
                # Keep full history up to 10Y + warmup + slack (~2,800 bars) so 10Y on-demand runs have full data
                if len(df) > 2800:
                    df = df.tail(2800).reset_index(drop=True)
                dates = df["Date"].astype(str).str[:10].tolist()
                opens = pd.to_numeric(df["Open"], errors="coerce").ffill().fillna(0.0).astype(float).tolist()
                highs = pd.to_numeric(df["High"], errors="coerce").ffill().fillna(0.0).astype(float).tolist()
                lows = pd.to_numeric(df["Low"], errors="coerce").ffill().fillna(0.0).astype(float).tolist()
                closes = pd.to_numeric(df["Close"], errors="coerce").ffill().fillna(0.0).astype(float).tolist()
                vols = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0).astype(float).tolist()
                sector = str(df["Sector"].iloc[0]) if "Sector" in df.columns and len(df) else "Unknown"
                times_ms = [
                    datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000.0
                    for d in dates
                ]
                close_by_date = dict(zip(dates, closes))
                open_by_date = dict(zip(dates, opens))

                if "Nifty50_Close" in df.columns:
                    n50 = pd.to_numeric(df["Nifty50_Close"], errors="coerce")
                    for dt_s, nv in zip(dates, n50):
                        if dt_s not in bench and pd.notna(nv) and float(nv) > 0:
                            bench[dt_s] = float(nv)

                universe[sym] = {
                    "symbol": sym,
                    "sector": sector,
                    "dates": dates,
                    "opens": opens,
                    "highs": highs,
                    "lows": lows,
                    "closes": closes,
                    "volumes": vols,
                    "times_ms": times_ms,
                    "close_by_date": close_by_date,
                    "open_by_date": open_by_date,
                }
            except Exception:
                continue

        _UNIVERSE_CACHE = universe
        _BENCHMARK_CACHE = bench
        return universe, bench


def list_available_symbols() -> List[str]:
    return sorted(_discover_stock_files().keys())


def validate_script_payload(source: str, input_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Validates Pine Script completeness, syntax, signal detection, and dry-run execution."""
    try:
        _, info = compile_and_validate_pine(source, input_overrides=input_overrides)
        return {
            "status": "VALID",
            "valid": True,
            "message": f"Script validated ({info['script_type'].upper()} · Pine v{info['pine_version']}) — Ready for 1Y / 3Y / 5Y backtest.",
            "inspection": info,
        }
    except PineValidationError as pe:
        return {
            "status": "ERROR",
            "valid": False,
            "message": str(pe),
            "line": pe.line,
            "snippet": pe.snippet,
        }
    except Exception as exc:
        return {
            "status": "ERROR",
            "valid": False,
            "message": f"Validation error: {exc}",
            "line": None,
            "snippet": "",
        }


def _simulate_all_triggers_horizon(
    window_dates: List[str],
    events_by_date: Dict[str, List[tuple[str, Dict[str, Any]]]],
    universe: Dict[str, Dict[str, Any]],
    bench_closes: Dict[str, float],
    bench_start: Optional[float],
    bench_return_pct: float,
    initial_capital: float,
    commission_pct: float,
    max_positions: int,
    pyramiding: int,
    single_symbol_mode: bool,
    single_symbol_qty_pct: float,
) -> Dict[str, Any]:
    """
    Replays EVERY valid entry trigger independently across all stocks in the horizon window
    WITHOUT any max_positions slot limit or portfolio cash cap (fixed per-trade unit capital).
    """
    if single_symbol_mode:
        unit_slot_total = initial_capital * min(1.0, max(0.05, single_symbol_qty_pct / 100.0))
    else:
        unit_slot_total = initial_capital / max(1, max_positions)
    unit_leg_budget = unit_slot_total / max(1, pyramiding)

    positions_all: Dict[str, Dict[str, Any]] = {}
    trades_all: List[Dict[str, Any]] = []
    realized_net_pnl = 0.0
    total_comm_all = 0.0
    total_gross_all = 0.0
    peak_concurrent = 0
    curve_full: List[Dict[str, Any]] = []

    def _close_all_pos(sym: str, exit_date: str, exit_px: float, reason: str, qty_percent: float = 100.0) -> None:
        nonlocal realized_net_pnl, total_comm_all, total_gross_all
        pos = positions_all.get(sym)
        if not pos:
            return
        frac = min(1.0, max(0.01, float(qty_percent) / 100.0))
        qty = pos["qty"] * frac
        cost_part = pos["cost"] * frac
        entry_comm_part = pos["entry_comm"] * frac
        direction = pos["direction"]
        exit_comm = qty * exit_px * (commission_pct / 100.0)
        total_comm_all += exit_comm
        if direction == "long":
            gross_pnl = (exit_px - pos["avg_px"]) * qty
        else:
            gross_pnl = (pos["avg_px"] - exit_px) * qty
        total_gross_all += gross_pnl
        net_pnl = gross_pnl - entry_comm_part - exit_comm
        # Entry commission was already deducted from realized_net_pnl on entry
        realized_net_pnl += (gross_pnl - exit_comm)
        net_pct = (net_pnl / cost_part * 100.0) if cost_part > 0 else 0.0
        try:
            hd = max(1, (datetime.strptime(exit_date, "%Y-%m-%d") - datetime.strptime(pos["entry_date"], "%Y-%m-%d")).days)
        except Exception:
            hd = 1
        trades_all.append({
            "holding_days": hd,
            "net_pnl": net_pnl,
            "net_pct": net_pct,
            "exit_reason": reason,
        })
        if frac >= 0.999:
            positions_all.pop(sym, None)
        else:
            rem = 1.0 - frac
            pos["qty"] *= rem
            pos["cost"] *= rem
            pos["entry_comm"] *= rem

    for dt_s in window_dates:
        day_evs = events_by_date.get(dt_s, [])
        for sym, ev in day_evs:
            if ev["kind"] == "CLOSE" and sym in positions_all:
                _close_all_pos(sym, dt_s, ev["price"], ev.get("label", "EXIT"), qty_percent=ev.get("qty_percent", 100.0))

        for sym, ev in day_evs:
            if ev["kind"] != "ENTRY":
                continue
            px = ev["price"]
            if px <= 0:
                continue
            d_dir = ev.get("direction", "long")
            if sym in positions_all:
                cur_pos = positions_all[sym]
                if cur_pos["direction"] != d_dir:
                    _close_all_pos(sym, dt_s, px, f"FLIP_{d_dir.upper()}")
                elif cur_pos["legs"] >= pyramiding:
                    continue
                else:
                    qty_add = unit_leg_budget / px
                    comm_add = unit_leg_budget * (commission_pct / 100.0)
                    total_comm_all += comm_add
                    realized_net_pnl -= comm_add
                    new_qty = cur_pos["qty"] + qty_add
                    cur_pos["avg_px"] = ((cur_pos["avg_px"] * cur_pos["qty"]) + (px * qty_add)) / new_qty
                    cur_pos["qty"] = new_qty
                    cur_pos["cost"] += unit_leg_budget
                    cur_pos["entry_comm"] += comm_add
                    cur_pos["legs"] += 1
                    continue

            qty = unit_leg_budget / px
            comm = unit_leg_budget * (commission_pct / 100.0)
            total_comm_all += comm
            realized_net_pnl -= comm
            positions_all[sym] = {
                "direction": d_dir,
                "qty": qty,
                "avg_px": px,
                "last_close": px,
                "cost": unit_leg_budget,
                "entry_comm": comm,
                "legs": 1,
                "entry_date": dt_s,
            }

        if len(positions_all) > peak_concurrent:
            peak_concurrent = len(positions_all)

        unrealized_mtm = 0.0
        for psym, p in positions_all.items():
            c_px = universe[psym]["close_by_date"].get(dt_s, p["last_close"])
            p["last_close"] = c_px
            if p["direction"] == "long":
                unrealized_mtm += (c_px - p["avg_px"]) * p["qty"]
            else:
                unrealized_mtm += (p["avg_px"] - c_px) * p["qty"]

        tot_eq = round(initial_capital + realized_net_pnl + unrealized_mtm, 2)
        b_eq = round(initial_capital * (bench_closes[dt_s] / bench_start), 2) if (bench_start and dt_s in bench_closes) else initial_capital
        curve_full.append({"date": dt_s, "strategy_equity": tot_eq, "benchmark_equity": b_eq})

    final_eq = curve_full[-1]["strategy_equity"] if curve_full else initial_capital
    net_profit_rs = round(final_eq - initial_capital, 2)
    net_return_pct = round((net_profit_rs / initial_capital * 100.0), 2) if initial_capital > 0 else 0.0
    gross_return_pct = round(((net_profit_rs + total_comm_all) / initial_capital * 100.0), 2) if initial_capital > 0 else 0.0

    peak = initial_capital
    max_dd = 0.0
    for pt in curve_full:
        eq = pt["strategy_equity"]
        if eq > peak:
            peak = eq
        dd = ((peak - eq) / peak * 100.0) if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    wins = [tr for tr in trades_all if tr["net_pnl"] > 0]
    losses = [tr for tr in trades_all if tr["net_pnl"] <= 0]
    profit_list = [tr for tr in trades_all if tr["net_pct"] > NEUTRAL_PCT_THRESHOLD]
    neutral_list = [tr for tr in trades_all if -NEUTRAL_PCT_THRESHOLD <= tr["net_pct"] <= NEUTRAL_PCT_THRESHOLD]
    sl_list = [tr for tr in trades_all if tr["net_pct"] < -NEUTRAL_PCT_THRESHOLD]

    win_rate = round((len(wins) / len(trades_all) * 100.0), 2) if trades_all else 0.0
    sum_wins = sum(tr["net_pnl"] for tr in wins)
    sum_losses = abs(sum(tr["net_pnl"] for tr in losses))
    pf = round((sum_wins / sum_losses), 2) if sum_losses > 0 else (99.99 if sum_wins > 0 else 0.0)
    avg_ret_pct = round(sum(tr["net_pct"] for tr in trades_all) / len(trades_all), 2) if trades_all else 0.0
    avg_hold = round(sum(tr["holding_days"] for tr in trades_all) / len(trades_all), 1) if trades_all else 0.0
    hold_src = profit_list if profit_list else wins
    avg_hold_profit = round(sum(tr["holding_days"] for tr in hold_src) / len(hold_src), 1) if hold_src else 0.0

    if len(curve_full) > 140:
        step = max(1, len(curve_full) // 138)
        eq_sampled = curve_full[::step]
        if eq_sampled[-1]["date"] != curve_full[-1]["date"]:
            eq_sampled.append(curve_full[-1])
    else:
        eq_sampled = curve_full

    return {
        "start_date": window_dates[0],
        "end_date": window_dates[-1],
        "initial_capital": round(initial_capital, 2),
        "unit_trade_capital": round(unit_slot_total, 2),
        "final_equity": round(final_eq, 2),
        "net_profit_rs": net_profit_rs,
        "net_return_pct": net_return_pct,
        "gross_return_pct": gross_return_pct,
        "commission_paid_rs": round(total_comm_all, 2),
        "benchmark_return_pct": bench_return_pct,
        "alpha_vs_nifty_pct": round(net_return_pct - bench_return_pct, 2),
        "win_rate_pct": win_rate,
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "profit_trades": len(profit_list),
        "sl_trades": len(sl_list),
        "neutral_trades": len(neutral_list),
        "total_trades": len(trades_all),
        "open_positions_count": len(positions_all),
        "peak_concurrent_positions": peak_concurrent,
        "profit_factor": pf,
        "max_drawdown_pct": round(max_dd, 2),
        "avg_return_per_trade_pct": avg_ret_pct,
        "avg_holding_days": avg_hold,
        "avg_hold_profit_days": avg_hold_profit,
        "equity_curve": eq_sampled,
    }


def _replay_portfolio_horizon(
    horizon_label: str,
    window_dates: List[str],
    per_stock_events: Dict[str, List[Dict[str, Any]]],
    per_stock_signals: Dict[str, List[Dict[str, Any]]],
    universe: Dict[str, Dict[str, Any]],
    bench_closes: Dict[str, float],
    initial_capital: float,
    commission_pct: float,
    max_positions: int,
    pyramiding: int,
    single_symbol_mode: bool,
    single_symbol_qty_pct: float,
) -> Dict[str, Any]:
    """Replays chronological portfolio execution cleanly inside [start_date .. end_date] for one horizon."""
    if not window_dates:
        return {}

    start_date, end_date = window_dates[0], window_dates[-1]
    date_set = set(window_dates)
    events_by_date: Dict[str, List[tuple[str, Dict[str, Any]]]] = {}
    in_window_signals: List[Dict[str, Any]] = []

    for sym in sorted(per_stock_events.keys()):
        for ev in per_stock_events[sym]:
            d = ev["date"]
            if d in date_set:
                events_by_date.setdefault(d, []).append((sym, ev))

    recent_cutoff = window_dates[-min(5, len(window_dates))]
    latest_signals: List[Dict[str, Any]] = []
    for sym, sigs in per_stock_signals.items():
        for sg in sigs:
            d = sg["date"]
            if d in date_set:
                in_window_signals.append({**sg, "symbol": sym})
                if d >= recent_cutoff:
                    latest_signals.append({**sg, "symbol": sym})

    cash = float(initial_capital)
    positions: Dict[str, Dict[str, Any]] = {}  # sym -> {direction, qty, avg_px, cost, comm, legs, entry_date, label}
    trades_out: List[Dict[str, Any]] = []
    total_commission = 0.0
    total_gross_pnl = 0.0
    equity_curve_full: List[Dict[str, Any]] = []

    bench_start = next((bench_closes[d] for d in window_dates if d in bench_closes), None)

    def _close_pos(sym: str, exit_date: str, exit_px: float, reason: str, qty_percent: float = 100.0) -> None:
        nonlocal cash, total_commission, total_gross_pnl
        pos = positions.get(sym)
        if not pos:
            return
        frac = min(1.0, max(0.01, float(qty_percent) / 100.0))
        qty = pos["qty"] * frac
        cost_part = pos["cost"] * frac
        entry_comm_part = pos["entry_comm"] * frac
        direction = pos["direction"]
        exit_comm = qty * exit_px * (commission_pct / 100.0)
        total_commission += exit_comm
        if direction == "long":
            gross_pnl = (exit_px - pos["avg_px"]) * qty
            cash += (qty * exit_px - exit_comm)
        else:
            gross_pnl = (pos["avg_px"] - exit_px) * qty
            cash += (cost_part + gross_pnl - exit_comm)
        total_gross_pnl += gross_pnl
        net_pnl = gross_pnl - entry_comm_part - exit_comm
        gross_pct = (gross_pnl / cost_part * 100.0) if cost_part > 0 else 0.0
        net_pct = (net_pnl / cost_part * 100.0) if cost_part > 0 else 0.0
        try:
            hd = max(1, (datetime.strptime(exit_date, "%Y-%m-%d") - datetime.strptime(pos["entry_date"], "%Y-%m-%d")).days)
        except Exception:
            hd = 1
        trades_out.append({
            "symbol": sym,
            "sector": universe[sym]["sector"],
            "direction": direction.upper(),
            "signal_label": pos["label"],
            "entry_date": pos["entry_date"],
            "exit_date": exit_date,
            "entry_price": round(pos["avg_px"], 2),
            "exit_price": round(exit_px, 2),
            "legs": pos["legs"],
            "holding_days": hd,
            "capital_put": round(cost_part, 2),
            "gross_pnl": round(gross_pnl, 2),
            "net_pnl": round(net_pnl, 2),
            "gross_pct": round(gross_pct, 2),
            "net_pct": round(net_pct, 2),
            "exit_reason": reason,
        })
        if frac >= 0.999:
            positions.pop(sym, None)
        else:
            rem = 1.0 - frac
            pos["qty"] *= rem
            pos["cost"] *= rem
            pos["entry_comm"] *= rem

    for dt_s in window_dates:
        day_evs = events_by_date.get(dt_s, [])
        # Process exits first to free cash/slots, then entries cleanly
        day_exits = [(s, e) for s, e in day_evs if e["kind"] == "CLOSE"]
        day_entries = [(s, e) for s, e in day_evs if e["kind"] == "ENTRY"]

        for sym, ev in day_exits:
            if sym in positions:
                _close_pos(sym, dt_s, ev["price"], ev.get("label", "EXIT"), qty_percent=ev.get("qty_percent", 100.0))

        for sym, ev in day_entries:
            px = ev["price"]
            if px <= 0:
                continue
            d_dir = ev.get("direction", "long")
            if sym in positions:
                cur_pos = positions[sym]
                if cur_pos["direction"] != d_dir:
                    _close_pos(sym, dt_s, px, f"FLIP_{d_dir.upper()}")
                elif cur_pos["legs"] >= pyramiding:
                    continue
                else:
                    # Add pyramid leg within slot
                    leg_alloc = min(cash / (1.0 + commission_pct / 100.0), cur_pos["slot_leg_budget"])
                    if leg_alloc <= 10.0:
                        continue
                    qty_add = leg_alloc / px
                    comm_add = leg_alloc * (commission_pct / 100.0)
                    cash -= (leg_alloc + comm_add)
                    total_commission += comm_add
                    new_qty = cur_pos["qty"] + qty_add
                    cur_pos["avg_px"] = ((cur_pos["avg_px"] * cur_pos["qty"]) + (px * qty_add)) / new_qty
                    cur_pos["qty"] = new_qty
                    cur_pos["cost"] += leg_alloc
                    cur_pos["entry_comm"] += comm_add
                    cur_pos["legs"] += 1
                    continue

            if len(positions) >= max_positions:
                continue

            # Compute mark-to-market equity for sizing
            mtm_pos = 0.0
            for psym, p in positions.items():
                c_px = universe[psym]["close_by_date"].get(dt_s, p["last_close"])
                p["last_close"] = c_px
                if p["direction"] == "long":
                    mtm_pos += p["qty"] * c_px
                else:
                    mtm_pos += p["cost"] + (p["avg_px"] - c_px) * p["qty"]
            eq_now = cash + mtm_pos

            if single_symbol_mode:
                slot_total = eq_now * min(1.0, max(0.05, single_symbol_qty_pct / 100.0))
                leg_budget = slot_total
            else:
                slot_total = eq_now / max(1, max_positions)
                leg_budget = slot_total / max(1, pyramiding)

            alloc = min(cash / (1.0 + commission_pct / 100.0), leg_budget)
            if alloc <= 10.0:
                continue
            qty = alloc / px
            comm = alloc * (commission_pct / 100.0)
            cash -= (alloc + comm)
            total_commission += comm
            positions[sym] = {
                "direction": d_dir,
                "qty": qty,
                "avg_px": px,
                "last_close": px,
                "cost": alloc,
                "entry_comm": comm,
                "slot_leg_budget": leg_budget,
                "legs": 1,
                "entry_date": dt_s,
                "label": ev.get("label", "BUY"),
            }

        # End-of-day portfolio equity
        mtm_eod = 0.0
        for psym, p in positions.items():
            c_px = universe[psym]["close_by_date"].get(dt_s, p["last_close"])
            p["last_close"] = c_px
            if p["direction"] == "long":
                mtm_eod += p["qty"] * c_px
            else:
                mtm_eod += p["cost"] + (p["avg_px"] - c_px) * p["qty"]
        tot_eq = round(cash + mtm_eod, 2)
        b_eq = round(initial_capital * (bench_closes[dt_s] / bench_start), 2) if (bench_start and dt_s in bench_closes) else initial_capital
        equity_curve_full.append({"date": dt_s, "strategy_equity": tot_eq, "benchmark_equity": b_eq})

    # Force mark-to-market close of any still-open positions at end of horizon? Keep separate unrealized & total!
    final_equity = equity_curve_full[-1]["strategy_equity"] if equity_curve_full else initial_capital
    bench_final = equity_curve_full[-1]["benchmark_equity"] if equity_curve_full else initial_capital
    net_profit_rs = round(final_equity - initial_capital, 2)
    net_return_pct = round((net_profit_rs / initial_capital * 100.0), 2) if initial_capital > 0 else 0.0
    gross_return_pct = round(((net_profit_rs + total_commission) / initial_capital * 100.0), 2) if initial_capital > 0 else 0.0
    bench_return_pct = round(((bench_final - initial_capital) / initial_capital * 100.0), 2) if initial_capital > 0 else 0.0

    # Max drawdown
    peak = initial_capital
    max_dd = 0.0
    for pt in equity_curve_full:
        eq = pt["strategy_equity"]
        if eq > peak:
            peak = eq
        dd = ((peak - eq) / peak * 100.0) if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    # Trade stats (partitioned cleanly into Profit, SL/Loss, and Neutral breakeven buckets)
    wins = [tr for tr in trades_out if tr["net_pnl"] > 0]
    losses = [tr for tr in trades_out if tr["net_pnl"] <= 0]
    profit_trades_list = [tr for tr in trades_out if float(tr.get("net_pct", 0.0)) > NEUTRAL_PCT_THRESHOLD]
    neutral_trades_list = [tr for tr in trades_out if -NEUTRAL_PCT_THRESHOLD <= float(tr.get("net_pct", 0.0)) <= NEUTRAL_PCT_THRESHOLD]
    sl_loss_trades_list = [tr for tr in trades_out if float(tr.get("net_pct", 0.0)) < -NEUTRAL_PCT_THRESHOLD]
    explicit_sl_list = [
        tr for tr in trades_out
        if any(k in str(tr.get("exit_reason", "")).lower() for k in ("stop", "sl"))
    ]

    win_rate = round((len(wins) / len(trades_out) * 100.0), 2) if trades_out else 0.0
    sum_wins = sum(tr["net_pnl"] for tr in wins)
    sum_losses = abs(sum(tr["net_pnl"] for tr in losses))
    pf = round((sum_wins / sum_losses), 2) if sum_losses > 0 else (99.99 if sum_wins > 0 else 0.0)
    avg_ret_pct = round(sum(tr["net_pct"] for tr in trades_out) / len(trades_out), 2) if trades_out else 0.0
    avg_hold = round(sum(tr["holding_days"] for tr in trades_out) / len(trades_out), 1) if trades_out else 0.0
    avg_hold_src = profit_trades_list if profit_trades_list else wins
    avg_hold_profit = round(sum(tr["holding_days"] for tr in avg_hold_src) / len(avg_hold_src), 1) if avg_hold_src else 0.0

    # Per-stock breakdown
    by_sym: Dict[str, Dict[str, Any]] = {}
    for tr in trades_out:
        s = tr["symbol"]
        rec = by_sym.setdefault(s, {"symbol": s, "sector": tr["sector"], "trades": 0, "wins": 0, "net_pnl": 0.0, "pct_sum": 0.0})
        rec["trades"] += 1
        if tr["net_pnl"] > 0:
            rec["wins"] += 1
        rec["net_pnl"] += tr["net_pnl"]
        rec["pct_sum"] += tr["net_pct"]
    stock_breakdown = []
    for rec in by_sym.values():
        t_cnt = rec["trades"]
        stock_breakdown.append({
            "symbol": rec["symbol"],
            "sector": rec["sector"],
            "trades": t_cnt,
            "win_rate_pct": round((rec["wins"] / t_cnt * 100.0), 1) if t_cnt else 0.0,
            "net_pnl": round(rec["net_pnl"], 2),
            "avg_pct": round(rec["pct_sum"] / t_cnt, 2) if t_cnt else 0.0,
        })
    stock_breakdown.sort(key=lambda x: x["net_pnl"], reverse=True)

    # Downsample equity curve smoothly to ~140 points keeping first and last
    if len(equity_curve_full) > 140:
        step = max(1, len(equity_curve_full) // 138)
        eq_sampled = equity_curve_full[::step]
        if eq_sampled[-1]["date"] != equity_curve_full[-1]["date"]:
            eq_sampled.append(equity_curve_full[-1])
    else:
        eq_sampled = equity_curve_full

    latest_signals_sorted = sorted(latest_signals, key=lambda x: (x["date"], x["symbol"]), reverse=True)[:100]
    trades_sorted = sorted(trades_out, key=lambda x: (x["exit_date"], x["symbol"]), reverse=True)

    all_triggers_res = _simulate_all_triggers_horizon(
        window_dates=window_dates,
        events_by_date=events_by_date,
        universe=universe,
        bench_closes=bench_closes,
        bench_start=bench_start,
        bench_return_pct=bench_return_pct,
        initial_capital=initial_capital,
        commission_pct=commission_pct,
        max_positions=max_positions,
        pyramiding=pyramiding,
        single_symbol_mode=single_symbol_mode,
        single_symbol_qty_pct=single_symbol_qty_pct,
    )

    return {
        "horizon": horizon_label,
        "start_date": start_date,
        "end_date": end_date,
        "trading_days": len(window_dates),
        "initial_capital": round(initial_capital, 2),
        "final_equity": round(final_equity, 2),
        "net_profit_rs": net_profit_rs,
        "net_return_pct": net_return_pct,
        "gross_return_pct": gross_return_pct,
        "commission_paid_rs": round(total_commission, 2),
        "benchmark_return_pct": bench_return_pct,
        "alpha_vs_nifty_pct": round(net_return_pct - bench_return_pct, 2),
        "win_rate_pct": win_rate,
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "profit_trades": len(profit_trades_list),
        "sl_trades": len(sl_loss_trades_list),
        "neutral_trades": len(neutral_trades_list),
        "explicit_sl_trades": len(explicit_sl_list),
        "total_trades": len(trades_out),
        "open_positions_count": len(positions),
        "profit_factor": pf,
        "max_drawdown_pct": round(max_dd, 2),
        "avg_return_per_trade_pct": avg_ret_pct,
        "avg_holding_days": avg_hold,
        "avg_hold_profit_days": avg_hold_profit,
        "total_signals_detected": len(in_window_signals),
        "all_triggers": all_triggers_res,
        "equity_curve": eq_sampled,
        "stock_breakdown": stock_breakdown,
        "trade_log": trades_sorted[:500],
        "latest_signals": latest_signals_sorted,
    }


def _mp_worker_init(strat_specs: List[Dict[str, Any]]) -> None:
    """Initializes compiled Pine VMs once per worker process for batch single-traversal evaluation."""
    global _MP_VMS
    _MP_VMS = []
    for sp in strat_specs:
        vm, _ = compile_and_validate_pine(sp["source"], input_overrides=sp.get("input_overrides"))
        _MP_VMS.append((
            sp["tab_id"],
            vm,
            float(sp["eff_comm"]),
            float(sp["initial_capital"]),
            str(sp["direction_mode"]),
        ))


def _mp_worker_eval_chunk(chunk: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Evaluates all compiled strategies in a single pass across a chunk of stocks."""
    out: Dict[str, Dict[str, Any]] = {sp[0]: {} for sp in _MP_VMS}
    for s_item in chunk:
        sym = s_item["symbol"]
        opens = s_item["opens"]
        highs = s_item["highs"]
        lows = s_item["lows"]
        closes = s_item["closes"]
        vols = s_item["volumes"]
        times_ms = s_item["times_ms"]
        eval_start = s_item["eval_start"]
        dates_slice = s_item["dates_slice"]

        for tab_id, vm, eff_comm, init_cap, dir_mode in _MP_VMS:
            res = vm.run_on_bars(
                opens, highs, lows, closes, vols, times_ms,
                eval_start_idx=eval_start,
                symbol=sym,
                dry_run=False,
                custom_initial_capital=init_cap,
                custom_commission_pct=eff_comm,
                signal_direction_mode=dir_mode,
            )
            ev_list: List[Dict[str, Any]] = []
            for ev in res.get("bar_events", []):
                bi = ev["bar_index"]
                if 0 <= bi < len(dates_slice):
                    ev_list.append({**ev, "date": dates_slice[bi]})
            sig_list: List[Dict[str, Any]] = []
            for sg in res.get("signals", []):
                bi = sg["bar_index"]
                if 0 <= bi < len(dates_slice):
                    sig_list.append({**sg, "date": dates_slice[bi], "close": round(closes[bi], 2)})
            out[tab_id][sym] = (ev_list, sig_list)
    return out


def _deduplicate_filenames(scripts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: Dict[str, int] = {}
    normalized: List[Dict[str, Any]] = []
    for idx, item in enumerate(scripts):
        raw_name = str(item.get("filename") or f"strategy_{idx + 1}.pine").strip()
        base_name = Path(raw_name).name or f"strategy_{idx + 1}.pine"
        count = seen.get(base_name, 0) + 1
        seen[base_name] = count
        if count > 1:
            stem = Path(base_name).stem
            suf = Path(base_name).suffix
            disp_name = f"{stem} ({count}){suf}"
        else:
            disp_name = base_name
        normalized.append({
            "tab_id": f"strat_{idx}",
            "filename": disp_name,
            "source": str(item.get("source") or ""),
            "input_overrides": item.get("input_overrides") if isinstance(item.get("input_overrides"), dict) else None,
        })
    return normalized


def validate_batch_scripts(scripts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Validates multiple uploaded TradingView script files (.pine / .txt) upfront.
    Reports broken/incomplete files individually while preserving valid files for batch testing.
    """
    items = _deduplicate_filenames(scripts or [])
    if not items:
        return {
            "status": "ERROR",
            "valid": False,
            "message": "No strategy files provided.",
            "results": [],
            "valid_count": 0,
            "invalid_count": 0,
        }

    results: List[Dict[str, Any]] = []
    valid_count = 0
    invalid_count = 0

    for item in items:
        fname = item["filename"]
        ext = Path(fname).suffix.lower()
        if ext and ext not in ALLOWED_SCRIPT_EXTENSIONS:
            invalid_count += 1
            results.append({
                "tab_id": item["tab_id"],
                "filename": fname,
                "status": "ERROR",
                "valid": False,
                "message": f"Unsupported file extension '{ext}'. Please use .pine or .txt TradingView script files.",
                "line": None,
                "snippet": "",
                "inspection": None,
            })
            continue

        val = validate_script_payload(item["source"], input_overrides=item["input_overrides"])
        if val.get("valid"):
            valid_count += 1
            results.append({
                "tab_id": item["tab_id"],
                "filename": fname,
                "status": "VALID",
                "valid": True,
                "message": val.get("message", "Validated"),
                "line": None,
                "snippet": "",
                "inspection": val["inspection"],
            })
        else:
            invalid_count += 1
            results.append({
                "tab_id": item["tab_id"],
                "filename": fname,
                "status": "ERROR",
                "valid": False,
                "message": val.get("message", "Validation failed."),
                "line": val.get("line"),
                "snippet": val.get("snippet", ""),
                "inspection": None,
            })

    overall_ok = valid_count > 0
    return {
        "status": "VALID" if invalid_count == 0 else ("PARTIAL" if overall_ok else "ERROR"),
        "valid": overall_ok,
        "all_valid": invalid_count == 0,
        "message": (
            f"All {valid_count} file(s) validated cleanly."
            if invalid_count == 0
            else f"{valid_count} valid file(s), {invalid_count} broken/invalid file(s) flagged."
        ),
        "results": results,
        "valid_count": valid_count,
        "invalid_count": invalid_count,
    }


def _run_batch_core(
    valid_specs: List[Dict[str, Any]],
    universe: Dict[str, Dict[str, Any]],
    bench: Dict[str, float],
    target_symbols: List[str],
    initial_capital: float,
    max_positions: int,
    direction_mode: str,
    single_mode: bool,
    horizons_to_run: Tuple[str, ...] = DEFAULT_HORIZONS,
    progress_cb: Optional[Any] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Runs ALL validated strategies over the prepared stock universe in a SINGLE traversal
    across multiple CPU cores cleanly (zero redundant CSV loading or stock slicing).
    """
    eval_bars_max = max(HORIZON_BARS[hk] for hk in horizons_to_run)
    prepared_stocks: List[Dict[str, Any]] = []
    for sym in target_symbols:
        sdata = universe[sym]
        n_bars = len(sdata["closes"])
        if n_bars < 60:
            continue
        slice_len = min(n_bars, eval_bars_max + WARMUP_BARS)
        offset = n_bars - slice_len
        eval_start = max(0, slice_len - min(eval_bars_max, slice_len))
        prepared_stocks.append({
            "symbol": sym,
            "opens": sdata["opens"][offset:],
            "highs": sdata["highs"][offset:],
            "lows": sdata["lows"][offset:],
            "closes": sdata["closes"][offset:],
            "volumes": sdata["volumes"][offset:],
            "times_ms": sdata["times_ms"][offset:],
            "eval_start": eval_start,
            "dates_slice": sdata["dates"][offset:],
        })

    total_prepared = len(prepared_stocks)
    events_by_strat: Dict[str, Dict[str, List[Dict[str, Any]]]] = {sp["tab_id"]: {} for sp in valid_specs}
    signals_by_strat: Dict[str, Dict[str, List[Dict[str, Any]]]] = {sp["tab_id"]: {} for sp in valid_specs}

    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    use_mp = bool(
        total_prepared >= 12
        and (os.cpu_count() or 1) >= 2
        and main_file
        and os.path.isfile(str(main_file))
    )
    if use_mp:
        workers = min(8, max(2, (os.cpu_count() or 4) - 2))
        chunk_size = max(4, (total_prepared + workers * 3 - 1) // (workers * 3))
        chunks = [prepared_stocks[i:i + chunk_size] for i in range(0, total_prepared, chunk_size)]
        try:
            done_stocks = 0
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_mp_worker_init,
                initargs=(valid_specs,),
            ) as executor:
                futs = {executor.submit(_mp_worker_eval_chunk, ch): len(ch) for ch in chunks}
                for fut in as_completed(futs):
                    res_chunk = fut.result()
                    for tab_id, sym_map in res_chunk.items():
                        for sym, (ev_l, sig_l) in sym_map.items():
                            events_by_strat[tab_id][sym] = ev_l
                            signals_by_strat[tab_id][sym] = sig_l
                    done_stocks += futs[fut]
                    if progress_cb:
                        pct = 12 + int((done_stocks / max(1, total_prepared)) * 70)
                        progress_cb(
                            pct,
                            "SCANNING_BATCH",
                            f"Single-pass scan across {len(valid_specs)} strategy(s): {done_stocks}/{total_prepared} stocks evaluated ({workers} cores)",
                        )
            use_mp = True
        except Exception:
            use_mp = False

    if not use_mp:
        _mp_worker_init(valid_specs)
        for idx, st_item in enumerate(prepared_stocks, start=1):
            res_one = _mp_worker_eval_chunk([st_item])
            for tab_id, sym_map in res_one.items():
                for sym, (ev_l, sig_l) in sym_map.items():
                    events_by_strat[tab_id][sym] = ev_l
                    signals_by_strat[tab_id][sym] = sig_l
            if progress_cb and (idx == 1 or idx % 3 == 0 or idx == total_prepared):
                pct = 12 + int((idx / max(1, total_prepared)) * 70)
                progress_cb(
                    pct,
                    "SCANNING_BATCH",
                    f"Single-pass scan across {len(valid_specs)} strategy(s): {st_item['symbol']} ({idx}/{total_prepared})",
                )

    ref_dates_sym = max(target_symbols, key=lambda s: len(universe[s]["dates"]))
    all_dates = universe[ref_dates_sym]["dates"]

    results_by_tab: Dict[str, Dict[str, Any]] = {}
    total_strats = len(valid_specs)
    for s_idx, sp in enumerate(valid_specs):
        tab_id = sp["tab_id"]
        if progress_cb:
            pct = 84 + int(((s_idx + 1) / max(1, total_strats)) * 15)
            h_lbl = " / ".join(horizons_to_run)
            progress_cb(pct, "SIMULATING", f"Building {h_lbl} portfolio metrics for {sp['filename']}...")
        horizons_out: Dict[str, Any] = {}
        for h_key in horizons_to_run:
            h_bars = HORIZON_BARS[h_key]
            win_dates = all_dates[-min(h_bars, len(all_dates)):]
            horizons_out[h_key] = _replay_portfolio_horizon(
                horizon_label=h_key,
                window_dates=win_dates,
                per_stock_events=events_by_strat[tab_id],
                per_stock_signals=signals_by_strat[tab_id],
                universe=universe,
                bench_closes=bench,
                initial_capital=initial_capital,
                commission_pct=sp["eff_comm"],
                max_positions=max_positions,
                pyramiding=sp["eff_pyramiding"],
                single_symbol_mode=single_mode,
                single_symbol_qty_pct=sp["eff_qty_pct"],
            )
        results_by_tab[tab_id] = horizons_out
    return results_by_tab


def execute_batch_strategy_backtests(
    scripts: List[Dict[str, Any]],
    symbol_scope: str = "ALL",
    initial_capital: float = 100000.0,
    commission_pct: Optional[float] = None,
    max_positions: int = 10,
    direction_mode: str = "long_only",
    horizons_to_run: Tuple[str, ...] = DEFAULT_HORIZONS,
    progress_cb: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Validates all uploaded strategy files individually, filters valid vs broken files,
    and executes a single-traversal multi-core backtest across 1Y / 3Y / 5Y for all valid scripts.
    """
    t0 = time.time()
    if progress_cb:
        progress_cb(3, "VALIDATING", "Checking all strategy files for completeness & signals...")

    items = _deduplicate_filenames(scripts or [])
    val_report = validate_batch_scripts(items)
    if val_report["valid_count"] == 0:
        raise PineValidationError("No valid strategy scripts found. Fix the flagged file errors and try again.")

    if progress_cb:
        progress_cb(8, "LOADING_DATA", "Loading local NSE OHLCV universe once...")
    universe, bench = load_market_universe()
    if not universe:
        raise PineValidationError("No local NSE OHLCV CSV files found.")

    scope = str(symbol_scope or "ALL").strip().upper()
    if scope == "ALL":
        target_symbols = sorted(universe.keys())
        single_mode = False
    else:
        if scope not in universe:
            raise PineValidationError(f"Stock symbol '{scope}' not found in local dataset.")
        target_symbols = [scope]
        single_mode = True
    eff_max_pos = 1 if single_mode else max(1, int(max_positions or 10))

    item_by_tab = {it["tab_id"]: it for it in items}
    valid_specs: List[Dict[str, Any]] = []
    for vr in val_report["results"]:
        if not vr["valid"]:
            continue
        it = item_by_tab[vr["tab_id"]]
        info = vr["inspection"]
        scfg = info["strategy_config"]
        eff_comm = float(commission_pct if commission_pct is not None else scfg.get("commission_value", 0.1))
        eff_pyr = max(1, int(scfg.get("pyramiding", 1) or 1))
        eff_qty = float(scfg.get("default_qty_value", 100.0) or 100.0)
        valid_specs.append({
            "tab_id": vr["tab_id"],
            "filename": vr["filename"],
            "source": it["source"],
            "input_overrides": it.get("input_overrides"),
            "initial_capital": initial_capital,
            "eff_comm": eff_comm,
            "eff_pyramiding": eff_pyr,
            "eff_qty_pct": eff_qty,
            "direction_mode": direction_mode,
            "inspection": info,
        })

    horizons_map = _run_batch_core(
        valid_specs=valid_specs,
        universe=universe,
        bench=bench,
        target_symbols=target_symbols,
        initial_capital=initial_capital,
        max_positions=eff_max_pos,
        direction_mode=direction_mode,
        single_mode=single_mode,
        horizons_to_run=horizons_to_run,
        progress_cb=progress_cb,
    )

    strategies_out: List[Dict[str, Any]] = []
    for sp in valid_specs:
        tid = sp["tab_id"]
        strategies_out.append({
            "tab_id": tid,
            "tab_name": sp["filename"],
            "filename": sp["filename"],
            "strategy_title": sp["inspection"]["title"],
            "symbol_scope": scope,
            "symbols_tested": len(target_symbols),
            "initial_capital": round(initial_capital, 2),
            "commission_pct": sp["eff_comm"],
            "max_positions": eff_max_pos,
            "pyramiding": sp["eff_pyramiding"],
            "direction_mode": direction_mode,
            "schema_version": RESULT_SCHEMA_VERSION,
            "source": sp["source"],
            "input_overrides": sp.get("input_overrides"),
            "inspection": sp["inspection"],
            "horizons": horizons_map[tid],
        })

    elapsed = round(time.time() - t0, 2)
    return {
        "status": "SUCCESS",
        "mode": "BATCH",
        "elapsed_sec": elapsed,
        "symbol_scope": scope,
        "symbols_tested": len(target_symbols),
        "initial_capital": round(initial_capital, 2),
        "max_positions": eff_max_pos,
        "direction_mode": direction_mode,
        "files_total": len(items),
        "files_valid": val_report["valid_count"],
        "files_invalid": val_report["invalid_count"],
        "validation_results": val_report["results"],
        "strategies": strategies_out,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def execute_strategy_backtest(
    source: str,
    symbol_scope: str = "ALL",
    initial_capital: float = 100000.0,
    commission_pct: Optional[float] = None,
    max_positions: int = 10,
    direction_mode: str = "long_only",
    input_overrides: Optional[Dict[str, Any]] = None,
    progress_cb: Optional[Any] = None,
) -> Dict[str, Any]:
    """Single-script entrypoint using the same fast single-pass multi-core engine."""
    batch_res = execute_batch_strategy_backtests(
        scripts=[{"filename": "Pasted Script.pine", "source": source, "input_overrides": input_overrides}],
        symbol_scope=symbol_scope,
        initial_capital=initial_capital,
        commission_pct=commission_pct,
        max_positions=max_positions,
        direction_mode=direction_mode,
        progress_cb=progress_cb,
    )
    st = batch_res["strategies"][0]
    return {
        "status": "SUCCESS",
        "mode": "SINGLE",
        "elapsed_sec": batch_res["elapsed_sec"],
        "symbol_scope": st["symbol_scope"],
        "symbols_tested": st["symbols_tested"],
        "initial_capital": st["initial_capital"],
        "commission_pct": st["commission_pct"],
        "max_positions": st["max_positions"],
        "pyramiding": st["pyramiding"],
        "direction_mode": st["direction_mode"],
        "source": source,
        "input_overrides": input_overrides,
        "inspection": st["inspection"],
        "horizons": st["horizons"],
        "strategies": batch_res["strategies"],
        "validation_results": batch_res["validation_results"],
        "generated_at": batch_res["generated_at"],
    }


def execute_single_strategy_10y(
    source: str,
    symbol_scope: str = "ALL",
    initial_capital: float = 100000.0,
    commission_pct: Optional[float] = None,
    max_positions: int = 10,
    direction_mode: str = "long_only",
    input_overrides: Optional[Dict[str, Any]] = None,
    filename: str = "Strategy.pine",
    progress_cb: Optional[Any] = None,
) -> Dict[str, Any]:
    """Runs a mathematically clean, continuous full 10-Year (2520 trading days) backtest for a single strategy."""
    batch_res = execute_batch_strategy_backtests(
        scripts=[{"filename": filename, "source": source, "input_overrides": input_overrides}],
        symbol_scope=symbol_scope,
        initial_capital=initial_capital,
        commission_pct=commission_pct,
        max_positions=max_positions,
        direction_mode=direction_mode,
        horizons_to_run=("10Y",),
        progress_cb=progress_cb,
    )
    return batch_res["strategies"][0]["horizons"]["10Y"]


def start_batch_backtest_job(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Starts an interactive single or batch multi-file backtest strictly on user click."""
    global _JOB_THREAD
    scripts = payload.get("scripts")
    if not isinstance(scripts, list) or not scripts:
        src = str(payload.get("source") or "")
        scripts = [{"filename": "Pasted Script.pine", "source": src, "input_overrides": payload.get("input_overrides")}]
        is_batch = False
    else:
        is_batch = True

    symbol_scope = str(payload.get("symbol_scope") or "ALL")
    initial_capital = float(payload.get("initial_capital") or 100000.0)
    comm_raw = payload.get("commission_pct")
    commission_pct = float(comm_raw) if (comm_raw is not None and str(comm_raw).strip() != "") else None
    max_positions = int(payload.get("max_positions") or 10)
    direction_mode = str(payload.get("direction_mode") or "long_only")

    val_report = validate_batch_scripts(scripts)
    if val_report["valid_count"] == 0:
        first_err = val_report["results"][0] if val_report["results"] else {}
        err_msg = first_err.get("message", "Invalid script(s).") if not is_batch else val_report["message"]
        err_out = {
            "status": "ERROR",
            "valid": False,
            "message": err_msg,
            "line": first_err.get("line"),
            "snippet": first_err.get("snippet", ""),
            "validation_report": val_report,
        }
        with _JOB_LOCK:
            _JOB_STATE.update({
                "status": "ERROR",
                "progress": 0,
                "stage": "VALIDATION_ERROR",
                "message": err_msg,
                "error": err_out,
                "result": None,
            })
        return err_out

    with _JOB_LOCK:
        if _JOB_THREAD is not None and _JOB_THREAD.is_alive():
            return {"status": "ERROR", "valid": True, "message": "A backtest run is already in progress."}
        _JOB_STATE.update({
            "status": "RUNNING",
            "progress": 5,
            "stage": "STARTING",
            "message": f"Validated {val_report['valid_count']} file(s) ({val_report['invalid_count']} skipped). Starting 1Y / 3Y / 5Y backtest...",
            "error": None,
            "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "finished_at": None,
            "elapsed_sec": 0.0,
            "result": None,
        })

        def _prog(pct: int, stage: str, msg: str) -> None:
            with _JOB_LOCK:
                _JOB_STATE["progress"] = pct
                _JOB_STATE["stage"] = stage
                _JOB_STATE["message"] = msg

        def _worker() -> None:
            try:
                if is_batch:
                    res = execute_batch_strategy_backtests(
                        scripts=scripts,
                        symbol_scope=symbol_scope,
                        initial_capital=initial_capital,
                        commission_pct=commission_pct,
                        max_positions=max_positions,
                        direction_mode=direction_mode,
                        progress_cb=_prog,
                    )
                else:
                    s0 = scripts[0]
                    res = execute_strategy_backtest(
                        source=str(s0.get("source") or ""),
                        symbol_scope=symbol_scope,
                        initial_capital=initial_capital,
                        commission_pct=commission_pct,
                        max_positions=max_positions,
                        direction_mode=direction_mode,
                        input_overrides=s0.get("input_overrides"),
                        progress_cb=_prog,
                    )
                with _JOB_LOCK:
                    _JOB_STATE.update({
                        "status": "COMPLETED",
                        "progress": 100,
                        "stage": "COMPLETED",
                        "message": f"Completed 1Y / 3Y / 5Y across {res['symbols_tested']} stocks ({len(res.get('strategies', [1]))} strategy tab(s)) in {res['elapsed_sec']}s.",
                        "elapsed_sec": res["elapsed_sec"],
                        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "result": res,
                    })
            except Exception as exc:
                with _JOB_LOCK:
                    _JOB_STATE.update({
                        "status": "ERROR",
                        "progress": 0,
                        "stage": "RUNTIME_ERROR",
                        "message": str(exc),
                        "error": {"message": str(exc)},
                        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    })

        _JOB_THREAD = threading.Thread(target=_worker, daemon=True, name="VectorTrade-PineTesterWorker")
        _JOB_THREAD.start()

    first_valid_insp = next((r["inspection"] for r in val_report["results"] if r["valid"]), None)
    return {
        "status": "STARTED",
        "valid": True,
        "inspection": first_valid_insp,
        "validation_report": val_report,
    }


def start_backtest_job(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Starts an interactive Strategy Tester run strictly on explicit user action."""
    return start_batch_backtest_job(payload)


def start_10y_backtest_job(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Runs a full continuous 10-Year (2520 trading days) backtest strictly for ONE chosen strategy
    on explicit user click, merging the 10Y result back into the active strategy & saved record.
    """
    global _JOB_THREAD
    strategy_index = payload.get("strategy_index")
    saved_id = str(payload.get("saved_id") or "").strip()

    target_strat: Optional[Dict[str, Any]] = None
    with _JOB_LOCK:
        if _JOB_THREAD is not None and _JOB_THREAD.is_alive():
            return {"status": "ERROR", "message": "A backtest run is already in progress."}
        prev_result = copy.deepcopy(_JOB_STATE.get("result"))
        if prev_result and isinstance(prev_result.get("strategies"), list) and strategy_index is not None:
            try:
                idx = int(strategy_index)
                if 0 <= idx < len(prev_result["strategies"]):
                    target_strat = copy.deepcopy(prev_result["strategies"][idx])
            except Exception:
                idx = None
        else:
            idx = None

    if target_strat is None and saved_id:
        loaded = get_saved_strategy(saved_id)
        if loaded:
            target_strat = loaded

    source = str(payload.get("source") or (target_strat or {}).get("source") or "")
    if not source.strip():
        return {"status": "ERROR", "message": "Strategy source code not found for 10-Year analysis."}

    filename = str(payload.get("filename") or (target_strat or {}).get("filename") or "Strategy.pine")
    symbol_scope = str(payload.get("symbol_scope") or (target_strat or {}).get("symbol_scope") or "ALL")
    initial_capital = float(payload.get("initial_capital") or (target_strat or {}).get("initial_capital") or 100000.0)
    comm_val = payload.get("commission_pct")
    if comm_val is None or str(comm_val).strip() == "":
        comm_val = (target_strat or {}).get("commission_pct")
    commission_pct = float(comm_val) if comm_val is not None and str(comm_val).strip() != "" else None
    max_positions = int(payload.get("max_positions") or (target_strat or {}).get("max_positions") or 10)
    direction_mode = str(payload.get("direction_mode") or (target_strat or {}).get("direction_mode") or "long_only")
    input_overrides = payload.get("input_overrides") if isinstance(payload.get("input_overrides"), dict) else (target_strat or {}).get("input_overrides")

    val = validate_script_payload(source, input_overrides=input_overrides)
    if not val.get("valid"):
        return {"status": "ERROR", "message": val.get("message", "Validation failed for 10Y analysis.")}

    with _JOB_LOCK:
        _JOB_STATE.update({
            "status": "RUNNING",
            "progress": 5,
            "stage": "STARTING_10Y",
            "message": f"Starting full 10-Year (2520d) analysis for {filename}...",
            "error": None,
            "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "finished_at": None,
            "elapsed_sec": 0.0,
        })

        def _prog10(pct: int, stage: str, msg: str) -> None:
            with _JOB_LOCK:
                _JOB_STATE["progress"] = pct
                _JOB_STATE["stage"] = f"10Y_{stage}"
                _JOB_STATE["message"] = f"[10Y] {msg}"

        def _worker10() -> None:
            t0 = time.time()
            try:
                h10 = execute_single_strategy_10y(
                    source=source,
                    symbol_scope=symbol_scope,
                    initial_capital=initial_capital,
                    commission_pct=commission_pct,
                    max_positions=max_positions,
                    direction_mode=direction_mode,
                    input_overrides=input_overrides,
                    filename=filename,
                    progress_cb=_prog10,
                )
                elapsed = round(time.time() - t0, 2)

                updated_res = copy.deepcopy(prev_result) if isinstance(prev_result, dict) else None
                if updated_res and isinstance(updated_res.get("strategies"), list) and idx is not None and 0 <= idx < len(updated_res["strategies"]):
                    updated_res["strategies"][idx].setdefault("horizons", {})["10Y"] = h10
                    if updated_res.get("mode") == "SINGLE" and isinstance(updated_res.get("horizons"), dict):
                        updated_res["horizons"]["10Y"] = h10
                    updated_res["elapsed_sec"] = elapsed
                    updated_strat = updated_res["strategies"][idx]
                else:
                    base_st = copy.deepcopy(target_strat) if target_strat else {
                        "tab_id": "strat_0",
                        "tab_name": filename,
                        "filename": filename,
                        "strategy_title": val["inspection"]["title"],
                        "symbol_scope": symbol_scope,
                        "symbols_tested": len(list_available_symbols()) if symbol_scope.upper() == "ALL" else 1,
                        "initial_capital": round(initial_capital, 2),
                        "commission_pct": commission_pct if commission_pct is not None else val["inspection"]["strategy_config"].get("commission_value", 0.1),
                        "max_positions": max_positions,
                        "pyramiding": val["inspection"]["strategy_config"].get("pyramiding", 1),
                        "direction_mode": direction_mode,
                        "source": source,
                        "input_overrides": input_overrides,
                        "inspection": val["inspection"],
                        "horizons": {},
                    }
                    base_st.setdefault("horizons", {})["10Y"] = h10
                    updated_strat = base_st
                    updated_res = {
                        "status": "SUCCESS",
                        "mode": "SINGLE",
                        "elapsed_sec": elapsed,
                        "symbol_scope": base_st["symbol_scope"],
                        "symbols_tested": base_st["symbols_tested"],
                        "initial_capital": base_st["initial_capital"],
                        "max_positions": base_st["max_positions"],
                        "direction_mode": base_st["direction_mode"],
                        "inspection": base_st["inspection"],
                        "horizons": base_st["horizons"],
                        "strategies": [base_st],
                        "validation_results": [],
                        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }

                if saved_id:
                    save_strategies_to_library([{**updated_strat, "saved_id": saved_id}])

                with _JOB_LOCK:
                    _JOB_STATE.update({
                        "status": "COMPLETED",
                        "progress": 100,
                        "stage": "COMPLETED",
                        "message": f"Completed 10-Year (2520d) analysis for {filename} in {elapsed}s.",
                        "elapsed_sec": elapsed,
                        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "result": updated_res,
                    })
            except Exception as exc:
                with _JOB_LOCK:
                    _JOB_STATE.update({
                        "status": "ERROR",
                        "progress": 0,
                        "stage": "RUNTIME_ERROR",
                        "message": str(exc),
                        "error": {"message": str(exc)},
                        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "result": prev_result,
                    })

        _JOB_THREAD = threading.Thread(target=_worker10, daemon=True, name="VectorTrade-Pine10YWorker")
        _JOB_THREAD.start()

    return {"status": "STARTED", "valid": True, "message": f"10-Year analysis started for {filename}."}


_SAVED_LOCK = threading.Lock()


def _sanitize_saved_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw or "strategy")).strip("_")
    return (cleaned[:64] or "strategy")


def save_strategies_to_library(strategies: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Saves one or more analyzed strategies (both their .pine script file and calculated
    results JSON) into the app-managed `offline/saved_strategies/` library folder cleanly.
    """
    if not strategies:
        return []
    saved_entries: List[Dict[str, Any]] = []
    with _SAVED_LOCK:
        SAVED_STRATEGIES_DIR.mkdir(parents=True, exist_ok=True)
        for st in strategies:
            if not isinstance(st, dict) or not st.get("horizons"):
                continue
            fname = str(st.get("filename") or f"{st.get('strategy_title') or 'strategy'}.pine")
            stem = Path(fname).stem or "strategy"
            scope = str(st.get("symbol_scope") or "ALL").upper()
            raw_id = st.get("saved_id") or f"{stem}_{scope}"
            saved_id = _sanitize_saved_id(raw_id)

            folder = (SAVED_STRATEGIES_DIR / saved_id).resolve()
            if SAVED_STRATEGIES_DIR.resolve() not in folder.parents:
                continue
            folder.mkdir(parents=True, exist_ok=True)

            pine_filename = f"{_sanitize_saved_id(stem)}.pine"
            pine_path = folder / pine_filename
            src_txt = str(st.get("source") or "")
            if src_txt.strip():
                pine_path.write_text(src_txt, encoding="utf-8")
            elif pine_path.exists():
                src_txt = pine_path.read_text(encoding="utf-8")

            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            record = copy.deepcopy(st)
            record["schema_version"] = RESULT_SCHEMA_VERSION
            record["saved_id"] = saved_id
            record["saved_at"] = now_str
            record["pine_filename"] = pine_filename
            try:
                rel_p = str(pine_path.relative_to(BASE_DIR)).replace("\\", "/")
            except ValueError:
                rel_p = str(pine_path).replace("\\", "/")
            record["pine_relpath"] = rel_p
            if src_txt:
                record["source"] = src_txt

            json_path = folder / "strategy_result.json"
            json_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
            saved_entries.append({
                "saved_id": saved_id,
                "saved_at": now_str,
                "filename": fname,
                "pine_filename": pine_filename,
                "pine_relpath": record["pine_relpath"],
                "strategy_title": record.get("strategy_title") or stem,
            })
    return saved_entries


def _strategy_needs_update(rec: Dict[str, Any]) -> bool:
    """
    Returns True whenever a saved strategy JSON predates the current RESULT_SCHEMA_VERSION
    or lacks newly introduced engine fields (e.g. All-Triggers unconstrained simulation).
    """
    if int(rec.get("schema_version") or 1) < RESULT_SCHEMA_VERSION:
        return True
    hz = rec.get("horizons") or {}
    if not isinstance(hz, dict) or not hz:
        return True
    for hk, hd in hz.items():
        if not isinstance(hd, dict):
            return True
        if "all_triggers" not in hd or "profit_trades" not in hd or "avg_hold_profit_days" not in hd:
            return True
    return False


def list_saved_strategies() -> List[Dict[str, Any]]:
    """Lists all strategies saved inside the app-managed `offline/saved_strategies/` folder."""
    with _SAVED_LOCK:
        if not SAVED_STRATEGIES_DIR.exists():
            return []
        items: List[Dict[str, Any]] = []
        for sub in sorted(SAVED_STRATEGIES_DIR.iterdir()):
            if not sub.is_dir():
                continue
            jf = sub / "strategy_result.json"
            if not jf.exists():
                continue
            try:
                rec = json.loads(jf.read_text(encoding="utf-8"))
                hz = rec.get("horizons") or {}
                needs_upd = _strategy_needs_update(rec)
                h_summary = {}
                for hk in ALL_HORIZON_ORDER:
                    if hk in hz and isinstance(hz[hk], dict):
                        hd = hz[hk]
                        at = hd.get("all_triggers") or {}
                        h_summary[hk] = {
                            "net_return_pct": hd.get("net_return_pct", 0.0),
                            "win_rate_pct": hd.get("win_rate_pct", 0.0),
                            "max_drawdown_pct": hd.get("max_drawdown_pct", 0.0),
                            "total_trades": hd.get("total_trades", 0),
                            "profit_trades": hd.get("profit_trades", hd.get("winning_trades", 0)),
                            "sl_trades": hd.get("sl_trades", hd.get("losing_trades", 0)),
                            "neutral_trades": hd.get("neutral_trades", 0),
                            "avg_holding_days": hd.get("avg_holding_days", 0.0),
                            "avg_hold_profit_days": hd.get("avg_hold_profit_days", 0.0),
                            "all_triggers_net_pct": at.get("net_return_pct"),
                            "all_triggers_trades": at.get("total_trades"),
                        }
                items.append({
                    "saved_id": rec.get("saved_id") or sub.name,
                    "saved_at": rec.get("saved_at", ""),
                    "filename": rec.get("filename", f"{sub.name}.pine"),
                    "pine_filename": rec.get("pine_filename", f"{sub.name}.pine"),
                    "pine_relpath": rec.get("pine_relpath", ""),
                    "strategy_title": rec.get("strategy_title") or sub.name,
                    "symbol_scope": rec.get("symbol_scope", "ALL"),
                    "symbols_tested": rec.get("symbols_tested", 0),
                    "has_10y": bool("10Y" in hz and hz["10Y"]),
                    "schema_version": int(rec.get("schema_version") or 1),
                    "current_schema_version": RESULT_SCHEMA_VERSION,
                    "needs_update": needs_upd,
                    "horizons_summary": h_summary,
                })
            except Exception:
                continue
        items.sort(key=lambda x: x.get("saved_at", ""), reverse=True)
        return items


def get_saved_strategy(saved_id: str) -> Optional[Dict[str, Any]]:
    """Loads one complete saved strategy (metrics + Pine source) by ID."""
    safe_id = _sanitize_saved_id(saved_id)
    folder = (SAVED_STRATEGIES_DIR / safe_id).resolve()
    if SAVED_STRATEGIES_DIR.resolve() not in folder.parents or not folder.is_dir():
        return None
    jf = folder / "strategy_result.json"
    if not jf.exists():
        return None
    with _SAVED_LOCK:
        try:
            rec = json.loads(jf.read_text(encoding="utf-8"))
            if not rec.get("source"):
                pf = folder / str(rec.get("pine_filename") or f"{safe_id}.pine")
                if pf.exists():
                    rec["source"] = pf.read_text(encoding="utf-8")
            rec["saved_id"] = safe_id
            rec["schema_version"] = int(rec.get("schema_version") or 1)
            rec["needs_update"] = _strategy_needs_update(rec)
            return rec
        except Exception:
            return None


def update_saved_strategy_sync(saved_id: str, progress_cb: Optional[Any] = None) -> Dict[str, Any]:
    """
    Re-computes an existing saved strategy against the latest RESULT_SCHEMA_VERSION engine
    (preserving its saved scope, capital, settings, and whether 10Y was analyzed) and writes
    the refreshed `.pine` + `strategy_result.json` back into `offline/saved_strategies/`.
    """
    rec = get_saved_strategy(saved_id)
    if not rec:
        raise PineValidationError(f"Saved strategy '{saved_id}' not found.")
    source = str(rec.get("source") or "")
    if not source.strip():
        raise PineValidationError(f"Saved strategy '{saved_id}' has no Pine source file.")

    had_10y = bool((rec.get("horizons") or {}).get("10Y"))
    horizons_to_run = ALL_HORIZON_ORDER if had_10y else DEFAULT_HORIZONS
    filename = str(rec.get("filename") or rec.get("pine_filename") or f"{saved_id}.pine")
    symbol_scope = str(rec.get("symbol_scope") or "ALL")
    initial_capital = float(rec.get("initial_capital") or 100000.0)
    commission_pct = rec.get("commission_pct")
    max_positions = int(rec.get("max_positions") or 10)
    direction_mode = str(rec.get("direction_mode") or "long_only")
    input_overrides = rec.get("input_overrides") if isinstance(rec.get("input_overrides"), dict) else None

    batch_res = execute_batch_strategy_backtests(
        scripts=[{"filename": filename, "source": source, "input_overrides": input_overrides}],
        symbol_scope=symbol_scope,
        initial_capital=initial_capital,
        commission_pct=float(commission_pct) if commission_pct is not None else None,
        max_positions=max_positions,
        direction_mode=direction_mode,
        horizons_to_run=horizons_to_run,
        progress_cb=progress_cb,
    )
    updated_st = batch_res["strategies"][0]
    updated_st["saved_id"] = rec["saved_id"]
    save_strategies_to_library([updated_st])
    refreshed = get_saved_strategy(rec["saved_id"])
    return refreshed or updated_st


def start_update_saved_strategy_job(saved_id: str) -> Dict[str, Any]:
    """Starts an interactive background recalculation job for an outdated saved strategy."""
    global _JOB_THREAD
    rec = get_saved_strategy(saved_id)
    if not rec:
        return {"status": "ERROR", "message": "Saved strategy not found."}

    with _JOB_LOCK:
        if _JOB_THREAD is not None and _JOB_THREAD.is_alive():
            return {"status": "ERROR", "message": "A backtest run is already in progress."}
        prev_result = copy.deepcopy(_JOB_STATE.get("result"))
        _JOB_STATE.update({
            "status": "RUNNING",
            "progress": 5,
            "stage": "UPDATING_SAVED",
            "message": f"Updating saved strategy {rec.get('filename', saved_id)} to v{RESULT_SCHEMA_VERSION}...",
            "error": None,
            "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "finished_at": None,
            "elapsed_sec": 0.0,
        })

        def _prog_upd(pct: int, stage: str, msg: str) -> None:
            with _JOB_LOCK:
                _JOB_STATE["progress"] = pct
                _JOB_STATE["stage"] = f"UPDATE_{stage}"
                _JOB_STATE["message"] = f"[Update] {msg}"

        def _worker_upd() -> None:
            t0 = time.time()
            try:
                refreshed = update_saved_strategy_sync(saved_id, progress_cb=_prog_upd)
                elapsed = round(time.time() - t0, 2)
                result_out = {
                    "status": "SUCCESS",
                    "mode": "SAVED_UPDATED",
                    "updated_saved_id": refreshed["saved_id"],
                    "elapsed_sec": elapsed,
                    "symbol_scope": refreshed["symbol_scope"],
                    "symbols_tested": refreshed["symbols_tested"],
                    "initial_capital": refreshed["initial_capital"],
                    "max_positions": refreshed["max_positions"],
                    "direction_mode": refreshed["direction_mode"],
                    "inspection": refreshed["inspection"],
                    "horizons": refreshed["horizons"],
                    "strategies": [refreshed],
                    "validation_results": [],
                    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
                with _JOB_LOCK:
                    _JOB_STATE.update({
                        "status": "COMPLETED",
                        "progress": 100,
                        "stage": "COMPLETED",
                        "message": f"Updated {refreshed.get('filename', saved_id)} in {elapsed}s — Ready to Open.",
                        "elapsed_sec": elapsed,
                        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "result": result_out,
                    })
            except Exception as exc:
                with _JOB_LOCK:
                    _JOB_STATE.update({
                        "status": "ERROR",
                        "progress": 0,
                        "stage": "RUNTIME_ERROR",
                        "message": str(exc),
                        "error": {"message": str(exc)},
                        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "result": prev_result,
                    })

        _JOB_THREAD = threading.Thread(target=_worker_upd, daemon=True, name="VectorTrade-SavedUpdateWorker")
        _JOB_THREAD.start()

    return {"status": "STARTED", "saved_id": saved_id, "message": f"Update started for {rec.get('filename', saved_id)}."}


def delete_saved_strategy(saved_id: str) -> bool:
    """Deletes a saved strategy directory cleanly from `offline/saved_strategies/`."""
    safe_id = _sanitize_saved_id(saved_id)
    folder = (SAVED_STRATEGIES_DIR / safe_id).resolve()
    if SAVED_STRATEGIES_DIR.resolve() not in folder.parents or not folder.exists():
        return False
    with _SAVED_LOCK:
        shutil.rmtree(folder, ignore_errors=True)
        return True


def build_saved_strategies_excel(saved_ids: Optional[List[str]] = None) -> Tuple[Optional[Tuple[bytes, str]], Optional[str]]:
    """
    Exports an Excel workbook containing ONLY the saved strategies (selected IDs or all saved).
    Returns ((bytes, filename), None) on success or (None, error_message) if empty/outdated.
    """
    if saved_ids:
        loaded = [get_saved_strategy(sid) for sid in saved_ids]
        strats = [s for s in loaded if s is not None]
    else:
        summaries = list_saved_strategies()
        strats = [s for s in (get_saved_strategy(it["saved_id"]) for it in summaries) if s is not None]
    if not strats:
        return None, "No saved strategies found to export."
    outdated = [s.get("filename", s.get("saved_id")) for s in strats if s.get("needs_update")]
    if outdated:
        return None, f"Please click Update on outdated saved strategy(s) before exporting: {', '.join(str(x) for x in outdated)}"
    payload = {
        "symbol_scope": strats[0].get("symbol_scope", "ALL") if len({s.get("symbol_scope") for s in strats}) == 1 else "MIXED",
        "symbols_tested": strats[0].get("symbols_tested", 0),
        "initial_capital": strats[0].get("initial_capital", 100000.0),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "strategies": strats,
    }
    return build_excel_workbook_bytes(payload, filename_prefix="VectorTrade_Saved"), None


def get_job_status() -> Dict[str, Any]:
    with _JOB_LOCK:
        running = _JOB_THREAD is not None and _JOB_THREAD.is_alive()
        st = dict(_JOB_STATE)
        if st.get("status") == "RUNNING" and not running:
            st["status"] = "IDLE"
        return st


def _make_unique_sheet_name(raw_name: str, used: set[str]) -> str:
    """Produces a valid Excel worksheet name (<=31 chars, no []:*?/\\, unique)."""
    stem = Path(str(raw_name or "Strategy")).stem or "Strategy"
    cleaned = "".join("_" if ch in '[]:*?/\\' else ch for ch in stem).strip(" '") or "Strategy"
    base = cleaned[:31]
    if base not in used:
        used.add(base)
        return base
    idx = 2
    while True:
        suf = f"_{idx}"
        cand = f"{cleaned[:31 - len(suf)]}{suf}"
        if cand not in used:
            used.add(cand)
            return cand
        idx += 1


def build_excel_workbook_bytes(result: Dict[str, Any], filename_prefix: str = "VectorTrade") -> Optional[Tuple[bytes, str]]:
    """
    Exports analyzed Strategy Tester results into a center-aligned, formatted .xlsx workbook:
    - If multiple strategies are exported, starts with an 'All Strategies' overview sheet.
    - Creates 1 dedicated worksheet per strategy with merged center-aligned titles, bold section
      headers, clean table borders, trade breakdown (Total/Profit/SL/Neutral), holding time
      (All vs Profit trades), 1Y/3Y/5Y (+ 10Y if analyzed), green profit & red loss/drawdown styling.
    Returns (xlsx_bytes, download_filename) or None if no analyzed strategies exist.
    """
    if not isinstance(result, dict):
        return None
    strategies = result.get("strategies") or []
    if not strategies and result.get("horizons"):
        strategies = [{
            "filename": "Pasted Script.pine",
            "strategy_title": (result.get("inspection") or {}).get("title", "Strategy Results"),
            "symbol_scope": result.get("symbol_scope", "ALL"),
            "symbols_tested": result.get("symbols_tested", 0),
            "initial_capital": result.get("initial_capital", 100000.0),
            "commission_pct": result.get("commission_pct", 0.1),
            "pyramiding": result.get("pyramiding", 1),
            "direction_mode": result.get("direction_mode", "long_only"),
            "inspection": result.get("inspection") or {},
            "horizons": result.get("horizons") or {},
        }]
    if not strategies:
        return None

    from io import BytesIO
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    default_ws = wb.active
    used_names: set[str] = set()

    # Restrained slate + semantic green/red palette
    banner_fill = PatternFill("solid", fgColor="1E293B")
    meta_fill = PatternFill("solid", fgColor="F1F5F9")
    section_fill = PatternFill("solid", fgColor="334155")
    thead_fill = PatternFill("solid", fgColor="E2E8F0")
    zebra_fill = PatternFill("solid", fgColor="F8FAFC")
    white_fill = PatternFill("solid", fgColor="FFFFFF")
    profit_fill = PatternFill("solid", fgColor="DCFCE7")
    loss_fill = PatternFill("solid", fgColor="FEE2E2")

    banner_font = Font(name="Calibri", size=13, bold=True, color="FFFFFF")
    meta_font = Font(name="Calibri", size=10, italic=True, color="475569")
    section_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    thead_font = Font(name="Calibri", size=10, bold=True, color="0F172A")
    body_font = Font(name="Calibri", size=10, color="0F172A")
    bold_font = Font(name="Calibri", size=10, bold=True, color="0F172A")
    profit_font = Font(name="Calibri", size=10, bold=True, color="166534")
    loss_font = Font(name="Calibri", size=10, bold=True, color="991B1B")

    thin_side = Side(style="thin", color="CBD5E1")
    med_bottom = Side(style="medium", color="94A3B8")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
    thead_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=med_bottom)

    align_center = Alignment(horizontal="center", vertical="center")

    fmt_pct = '+0.00%;-0.00%;0.00%'
    fmt_wr = '0.00%'
    fmt_dd = '-0.00%;-0.00%;0.00%'
    fmt_rs = '"₹"#,##0.00;"-₹"#,##0.00;"₹0.00"'
    fmt_num = '#,##0.00'
    fmt_int = '#,##0'
    fmt_days = '0.0" d"'

    def _style_banner(ws, max_col: int, title_txt: str, meta_txt: str) -> None:
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max_col)
        c1 = ws.cell(row=1, column=1, value=title_txt)
        c1.fill = banner_fill
        c1.font = banner_font
        c1.alignment = align_center
        ws.row_dimensions[1].height = 28

        ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=max_col)
        c2 = ws.cell(row=2, column=1, value=meta_txt)
        c2.fill = meta_fill
        c2.font = meta_font
        c2.alignment = align_center
        ws.row_dimensions[2].height = 20

    def _style_section(ws, row_idx: int, max_col: int, label: str) -> None:
        ws.merge_cells(start_row=row_idx, start_column=1, end_row=row_idx, end_column=max_col)
        for c in range(1, max_col + 1):
            cell = ws.cell(row=row_idx, column=c)
            cell.fill = section_fill
            cell.border = cell_border
        head = ws.cell(row=row_idx, column=1, value=label)
        head.font = section_font
        head.alignment = align_center
        ws.row_dimensions[row_idx].height = 22

    def _apply_pnl_style(cell, val: float) -> None:
        if val > 0:
            cell.fill = profit_fill
            cell.font = profit_font
        elif val < 0:
            cell.fill = loss_fill
            cell.font = loss_font

    def _apply_drawdown_style(cell) -> None:
        cell.fill = loss_fill
        cell.font = loss_font

    def _autofit(ws, min_w: int = 13, max_w: int = 34) -> None:
        for col_idx in range(1, ws.max_column + 1):
            best = min_w
            for row_idx in range(3, ws.max_row + 1):
                c = ws.cell(row=row_idx, column=col_idx)
                if c.row in (1, 2) or any(
                    c.row == rng.min_row and rng.min_col <= col_idx <= rng.max_col and rng.max_col > rng.min_col
                    for rng in ws.merged_cells.ranges
                ):
                    continue
                v = c.value
                if v is not None:
                    best = max(best, len(str(v)) + 5)
            ws.column_dimensions[get_column_letter(col_idx)].width = min(max_w, best)

    any_has_10y = any(bool((s.get("horizons") or {}).get("10Y")) for s in strategies)

    # Optional multi-strategy overview worksheet when 2+ strategies are exported
    if len(strategies) > 1:
        sum_name = _make_unique_sheet_name("All Strategies", used_names)
        ws_sum = wb.create_sheet(title=sum_name)
        headers = [
            "Strategy File", "Strategy Name", "Signal Mode",
            "1Y Net %", "1Y Win %", "1Y Max DD %",
            "3Y Net %", "3Y Win %", "3Y Max DD %",
            "5Y Net %", "5Y Win %", "5Y Max DD %",
            "5Y Trades", "5Y Profit", "5Y SL/Loss", "5Y Neutral",
            "Avg Hold (All)", "Avg Hold (Profit)", "5Y Final Equity (₹)",
            "5Y All-Trig Net %", "5Y All-Trig Trades", "5Y All-Trig WR %",
        ]
        if any_has_10y:
            headers.extend(["10Y Net %", "10Y Win %", "10Y Max DD %"])
        max_c = len(headers)

        _style_banner(
            ws_sum,
            max_c,
            f"VectorTrade Strategy Comparison ({len(strategies)} Strategies)",
            f"Scope: {result.get('symbol_scope', 'ALL')} ({result.get('symbols_tested', 0)} NSE Stocks)  |  Initial Capital: ₹{result.get('initial_capital', 100000):,.0f}  |  Generated: {result.get('generated_at', '')}",
        )
        _style_section(
            ws_sum,
            4,
            max_c,
            "MULTI-STRATEGY PERFORMANCE COMPARISON (1Y / 3Y / 5Y" + (" / 10Y)" if any_has_10y else ")"),
        )

        ws_sum.row_dimensions[5].height = 24
        for col_i, htxt in enumerate(headers, start=1):
            c = ws_sum.cell(row=5, column=col_i, value=htxt)
            c.fill = thead_fill
            c.font = thead_font
            c.border = thead_border
            c.alignment = align_center

        for s_idx, st in enumerate(strategies):
            r_idx = 6 + s_idx
            ws_sum.row_dimensions[r_idx].height = 20
            row_fill = white_fill if s_idx % 2 == 0 else zebra_fill
            hz = st.get("horizons") or {}
            h1, h3, h5, h10 = hz.get("1Y") or {}, hz.get("3Y") or {}, hz.get("5Y") or {}, hz.get("10Y") or {}
            ref_h = h5 or h10 or h3 or h1
            init_cap = float(st.get("initial_capital", 100000.0) or 100000.0)
            p_cnt = int(ref_h.get("profit_trades", ref_h.get("winning_trades", 0)) or 0)
            sl_cnt = int(ref_h.get("sl_trades", ref_h.get("losing_trades", 0)) or 0)
            neu_cnt = int(ref_h.get("neutral_trades", 0) or 0)
            at_ref = ref_h.get("all_triggers") or {}
            vals: List[Any] = [
                st.get("filename", f"Strategy_{s_idx + 1}"),
                st.get("strategy_title") or (st.get("inspection") or {}).get("title", ""),
                (st.get("inspection") or {}).get("signal_mode", ""),
                float(h1.get("net_return_pct", 0.0) or 0.0) / 100.0,
                float(h1.get("win_rate_pct", 0.0) or 0.0) / 100.0,
                -abs(float(h1.get("max_drawdown_pct", 0.0) or 0.0)) / 100.0,
                float(h3.get("net_return_pct", 0.0) or 0.0) / 100.0,
                float(h3.get("win_rate_pct", 0.0) or 0.0) / 100.0,
                -abs(float(h3.get("max_drawdown_pct", 0.0) or 0.0)) / 100.0,
                float(h5.get("net_return_pct", 0.0) or 0.0) / 100.0,
                float(h5.get("win_rate_pct", 0.0) or 0.0) / 100.0,
                -abs(float(h5.get("max_drawdown_pct", 0.0) or 0.0)) / 100.0,
                int(ref_h.get("total_trades", 0) or 0),
                p_cnt,
                sl_cnt,
                neu_cnt,
                float(ref_h.get("avg_holding_days", 0.0) or 0.0),
                float(ref_h.get("avg_hold_profit_days", 0.0) or 0.0),
                float(h5.get("final_equity", init_cap) or init_cap),
                float(at_ref.get("net_return_pct", 0.0) or 0.0) / 100.0,
                int(at_ref.get("total_trades", 0) or 0),
                float(at_ref.get("win_rate_pct", 0.0) or 0.0) / 100.0,
            ]
            if any_has_10y:
                if h10:
                    vals.extend([
                        float(h10.get("net_return_pct", 0.0) or 0.0) / 100.0,
                        float(h10.get("win_rate_pct", 0.0) or 0.0) / 100.0,
                        -abs(float(h10.get("max_drawdown_pct", 0.0) or 0.0)) / 100.0,
                    ])
                else:
                    vals.extend(["--", "--", "--"])

            for col_i, v in enumerate(vals, start=1):
                c = ws_sum.cell(row=r_idx, column=col_i, value=v)
                c.fill = row_fill
                c.font = bold_font if col_i == 1 else body_font
                c.border = cell_border
                c.alignment = align_center
                if v == "--":
                    continue
                if col_i in (4, 7, 10, 20, 23):
                    c.number_format = fmt_pct
                    _apply_pnl_style(c, float(v))
                elif col_i in (5, 8, 11, 22, 24):
                    c.number_format = fmt_wr
                elif col_i in (6, 9, 12, 25):
                    c.number_format = fmt_dd
                    _apply_drawdown_style(c)
                elif col_i in (13, 14, 15, 16, 21):
                    c.number_format = fmt_int
                    if col_i == 14 and int(v) > 0:
                        c.fill = profit_fill
                        c.font = profit_font
                    elif col_i == 15 and int(v) > 0:
                        c.fill = loss_fill
                        c.font = loss_font
                elif col_i in (17, 18):
                    c.number_format = fmt_days
                elif col_i == 19:
                    c.number_format = fmt_rs
                    _apply_pnl_style(c, float(v) - init_cap)

        ws_sum.freeze_panes = "A6"
        _autofit(ws_sum)

    # 1 Dedicated Worksheet per Strategy
    for s_idx, st in enumerate(strategies):
        fname = st.get("filename") or f"Strategy_{s_idx + 1}"
        insp = st.get("inspection") or {}
        st_title = st.get("strategy_title") or insp.get("title") or fname
        sheet_name = _make_unique_sheet_name(fname, used_names)
        ws = wb.create_sheet(title=sheet_name)

        hz = st.get("horizons") or {}
        horizons_present = [hk for hk in ALL_HORIZON_ORDER if hk in hz and isinstance(hz[hk], dict)]
        if not horizons_present:
            horizons_present = ["1Y", "3Y", "5Y"]

        max_col = 12
        init_cap = float(st.get("initial_capital", 100000.0) or 100000.0)
        _style_banner(
            ws,
            max_col,
            f"Strategy Report: {fname}  —  {st_title}",
            f"Scope: {st.get('symbol_scope', 'ALL')} ({st.get('symbols_tested', 0)} Stocks)  |  Signal Mode: {insp.get('signal_mode', '')}  |  Pine v{insp.get('pine_version', 5)}  |  Capital: ₹{init_cap:,.0f}  |  Comm: {st.get('commission_pct', 0.1)}%/leg  |  Pyramiding: {st.get('pyramiding', 1)}",
        )

        # Section 1: Multi-Horizon Performance Summary
        h_banner = " / ".join(horizons_present)
        _style_section(ws, 4, max_col, f"1. MULTI-HORIZON BACKTEST PERFORMANCE SUMMARY ({h_banner})")
        h_cols = [
            "Horizon", "Date Window", "Trading Days",
            "Net Return %", "Gross Return %", "Nifty 50 B&H %", "Alpha vs Nifty %",
            "Win Rate %", "Profit Factor", "Max Drawdown %",
            "Closed Trades", "Final Equity (₹)",
        ]
        ws.row_dimensions[5].height = 24
        for col_i, htxt in enumerate(h_cols, start=1):
            c = ws.cell(row=5, column=col_i, value=htxt)
            c.fill = thead_fill
            c.font = thead_font
            c.border = thead_border
            c.alignment = align_center

        for h_idx, h_key in enumerate(horizons_present):
            hd = hz.get(h_key) or {}
            r_idx = 6 + h_idx
            ws.row_dimensions[r_idx].height = 20
            row_fill = white_fill if h_idx % 2 == 0 else zebra_fill
            net_r = float(hd.get("net_return_pct", 0.0) or 0.0) / 100.0
            gross_r = float(hd.get("gross_return_pct", 0.0) or 0.0) / 100.0
            bench_r = float(hd.get("benchmark_return_pct", 0.0) or 0.0) / 100.0
            alpha_r = float(hd.get("alpha_vs_nifty_pct", 0.0) or 0.0) / 100.0
            wr = float(hd.get("win_rate_pct", 0.0) or 0.0) / 100.0
            pf = float(hd.get("profit_factor", 0.0) or 0.0)
            dd = -abs(float(hd.get("max_drawdown_pct", 0.0) or 0.0)) / 100.0
            fin_eq = float(hd.get("final_equity", init_cap) or init_cap)
            row_vals = [
                h_key,
                f"{hd.get('start_date', '')} -> {hd.get('end_date', '')}",
                int(hd.get("trading_days", 0) or 0),
                net_r, gross_r, bench_r, alpha_r,
                wr, pf, dd,
                int(hd.get("total_trades", 0) or 0),
                fin_eq,
            ]
            for col_i, v in enumerate(row_vals, start=1):
                c = ws.cell(row=r_idx, column=col_i, value=v)
                c.fill = row_fill
                c.font = bold_font if col_i == 1 else body_font
                c.border = cell_border
                c.alignment = align_center
                if col_i in (3, 11):
                    c.number_format = fmt_int
                elif col_i in (4, 5, 7):
                    c.number_format = fmt_pct
                    _apply_pnl_style(c, float(v))
                elif col_i == 6:
                    c.number_format = fmt_pct
                elif col_i == 8:
                    c.number_format = fmt_wr
                elif col_i == 9:
                    c.number_format = fmt_num
                elif col_i == 10:
                    c.number_format = fmt_dd
                    _apply_drawdown_style(c)
                elif col_i == 12:
                    c.number_format = fmt_rs
                    _apply_pnl_style(c, fin_eq - init_cap)

        # Section 2: Detailed Trade Breakdown, Holding Time & Costs
        sec2_row = 6 + len(horizons_present) + 1
        _style_section(ws, sec2_row, 13, "2. TRADE BREAKDOWN (PROFIT / SL / NEUTRAL), HOLDING TIME & COSTS")
        m_cols = [
            "Horizon", "Total Trades", "Profit Trades", "SL / Loss Trades", "Neutral Trades",
            "Avg Hold (All)", "Avg Hold (Profit)", "Avg Return / Trade %",
            "Initial Capital (₹)", "Net Profit (₹)", "Commission Paid (₹)",
            "Open Positions", "Signals Detected",
        ]
        sec2_hdr = sec2_row + 1
        ws.row_dimensions[sec2_hdr].height = 24
        for col_i, htxt in enumerate(m_cols, start=1):
            c = ws.cell(row=sec2_hdr, column=col_i, value=htxt)
            c.fill = thead_fill
            c.font = thead_font
            c.border = thead_border
            c.alignment = align_center

        for h_idx, h_key in enumerate(horizons_present):
            hd = hz.get(h_key) or {}
            r_idx = sec2_hdr + 1 + h_idx
            ws.row_dimensions[r_idx].height = 20
            row_fill = white_fill if h_idx % 2 == 0 else zebra_fill
            net_rs = float(hd.get("net_profit_rs", 0.0) or 0.0)
            avg_pct = float(hd.get("avg_return_per_trade_pct", 0.0) or 0.0) / 100.0
            p_trades = int(hd.get("profit_trades", hd.get("winning_trades", 0)) or 0)
            sl_trades = int(hd.get("sl_trades", hd.get("losing_trades", 0)) or 0)
            neu_trades = int(hd.get("neutral_trades", 0) or 0)
            m_vals = [
                h_key,
                int(hd.get("total_trades", 0) or 0),
                p_trades,
                sl_trades,
                neu_trades,
                float(hd.get("avg_holding_days", 0.0) or 0.0),
                float(hd.get("avg_hold_profit_days", 0.0) or 0.0),
                avg_pct,
                float(hd.get("initial_capital", init_cap) or init_cap),
                net_rs,
                float(hd.get("commission_paid_rs", 0.0) or 0.0),
                int(hd.get("open_positions_count", 0) or 0),
                int(hd.get("total_signals_detected", 0) or 0),
            ]
            for col_i, v in enumerate(m_vals, start=1):
                c = ws.cell(row=r_idx, column=col_i, value=v)
                c.fill = row_fill
                c.font = bold_font if col_i == 1 else body_font
                c.border = cell_border
                c.alignment = align_center
                if col_i in (2, 3, 4, 5, 12, 13):
                    c.number_format = fmt_int
                    if col_i == 3 and int(v) > 0:
                        c.fill = profit_fill
                        c.font = profit_font
                    elif col_i == 4 and int(v) > 0:
                        c.fill = loss_fill
                        c.font = loss_font
                elif col_i in (6, 7):
                    c.number_format = fmt_days
                elif col_i == 8:
                    c.number_format = fmt_pct
                    _apply_pnl_style(c, avg_pct)
                elif col_i in (9, 10, 11):
                    c.number_format = fmt_rs
                    if col_i == 10:
                        _apply_pnl_style(c, net_rs)

        # Section 3: All Triggers Tested — Unconstrained (Every Entry Signal Taken, No Slot or Cash Cap)
        sec3_row = sec2_hdr + len(horizons_present) + 2
        has_any_at = any(bool((hz.get(hk) or {}).get("all_triggers")) for hk in horizons_present)
        next_row = sec3_row
        if has_any_at:
            _style_section(ws, sec3_row, 14, "3. ALL TRIGGERS TESTED — UNCONSTRAINED (EVERY TRIGGER TAKEN, NO MAX-POS / CASH CAP)")
            at_cols = [
                "Horizon", "Total Triggers", "Profit Trades", "SL / Loss Trades", "Neutral Trades",
                "Win Rate %", "Profit Factor", "Net Return %", "Alpha vs Nifty %", "Max Drawdown %",
                "Avg Hold (All)", "Avg Hold (Profit)", "Peak Concurrent", "Net Profit (₹)",
            ]
            sec3_hdr = sec3_row + 1
            ws.row_dimensions[sec3_hdr].height = 24
            for col_i, htxt in enumerate(at_cols, start=1):
                c = ws.cell(row=sec3_hdr, column=col_i, value=htxt)
                c.fill = thead_fill
                c.font = thead_font
                c.border = thead_border
                c.alignment = align_center

            for h_idx, h_key in enumerate(horizons_present):
                hd = hz.get(h_key) or {}
                at = hd.get("all_triggers") or {}
                r_idx = sec3_hdr + 1 + h_idx
                ws.row_dimensions[r_idx].height = 20
                row_fill = white_fill if h_idx % 2 == 0 else zebra_fill
                at_net_r = float(at.get("net_return_pct", 0.0) or 0.0) / 100.0
                at_alpha = float(at.get("alpha_vs_nifty_pct", 0.0) or 0.0) / 100.0
                at_wr = float(at.get("win_rate_pct", 0.0) or 0.0) / 100.0
                at_dd = -abs(float(at.get("max_drawdown_pct", 0.0) or 0.0)) / 100.0
                at_net_rs = float(at.get("net_profit_rs", 0.0) or 0.0)
                at_vals = [
                    h_key,
                    int(at.get("total_trades", 0) or 0),
                    int(at.get("profit_trades", 0) or 0),
                    int(at.get("sl_trades", 0) or 0),
                    int(at.get("neutral_trades", 0) or 0),
                    at_wr,
                    float(at.get("profit_factor", 0.0) or 0.0),
                    at_net_r,
                    at_alpha,
                    at_dd,
                    float(at.get("avg_holding_days", 0.0) or 0.0),
                    float(at.get("avg_hold_profit_days", 0.0) or 0.0),
                    int(at.get("peak_concurrent_positions", 0) or 0),
                    at_net_rs,
                ]
                for col_i, v in enumerate(at_vals, start=1):
                    c = ws.cell(row=r_idx, column=col_i, value=v)
                    c.fill = row_fill
                    c.font = bold_font if col_i == 1 else body_font
                    c.border = cell_border
                    c.alignment = align_center
                    if col_i in (2, 3, 4, 5, 13):
                        c.number_format = fmt_int
                        if col_i == 3 and int(v) > 0:
                            c.fill = profit_fill
                            c.font = profit_font
                        elif col_i == 4 and int(v) > 0:
                            c.fill = loss_fill
                            c.font = loss_font
                    elif col_i == 6:
                        c.number_format = fmt_wr
                    elif col_i == 7:
                        c.number_format = fmt_num
                    elif col_i in (8, 9):
                        c.number_format = fmt_pct
                        _apply_pnl_style(c, float(v))
                    elif col_i == 10:
                        c.number_format = fmt_dd
                        _apply_drawdown_style(c)
                    elif col_i in (11, 12):
                        c.number_format = fmt_days
                    elif col_i == 14:
                        c.number_format = fmt_rs
                        _apply_pnl_style(c, at_net_rs)
            next_row = sec3_hdr + len(horizons_present) + 2

        # Section 4: Per-Stock Performance Breakdown (longest horizon available)
        longest_key = "10Y" if hz.get("10Y") else ("5Y" if hz.get("5Y") else ("3Y" if hz.get("3Y") else "1Y"))
        longest_hd = hz.get(longest_key) or {}
        stock_rows = longest_hd.get("stock_breakdown") or []
        if stock_rows:
            _style_section(ws, next_row, 7, f"4. PER-STOCK PERFORMANCE BREAKDOWN ({longest_key} HORIZON, RANKED BY NET P&L)")
            s_cols = ["Rank", "Symbol", "Sector", "Trades", "Win Rate %", "Avg Return %", "Net P&L (₹)"]
            hdr_r = next_row + 1
            ws.row_dimensions[hdr_r].height = 24
            for col_i, htxt in enumerate(s_cols, start=1):
                c = ws.cell(row=hdr_r, column=col_i, value=htxt)
                c.fill = thead_fill
                c.font = thead_font
                c.border = thead_border
                c.alignment = align_center

            for idx_sr, sr in enumerate(stock_rows[:60], start=1):
                rr = hdr_r + idx_sr
                ws.row_dimensions[rr].height = 19
                row_fill = white_fill if idx_sr % 2 == 1 else zebra_fill
                avg_r = float(sr.get("avg_pct", 0.0) or 0.0) / 100.0
                npnl = float(sr.get("net_pnl", 0.0) or 0.0)
                s_vals = [
                    idx_sr,
                    sr.get("symbol", ""),
                    sr.get("sector", ""),
                    int(sr.get("trades", 0) or 0),
                    float(sr.get("win_rate_pct", 0.0) or 0.0) / 100.0,
                    avg_r,
                    npnl,
                ]
                for col_i, v in enumerate(s_vals, start=1):
                    c = ws.cell(row=rr, column=col_i, value=v)
                    c.fill = row_fill
                    c.font = bold_font if col_i == 2 else body_font
                    c.border = cell_border
                    c.alignment = align_center
                    if col_i in (1, 4):
                        c.number_format = fmt_int
                    elif col_i == 5:
                        c.number_format = fmt_wr
                    elif col_i == 6:
                        c.number_format = fmt_pct
                        _apply_pnl_style(c, avg_r)
                    elif col_i == 7:
                        c.number_format = fmt_rs
                        _apply_pnl_style(c, npnl)
            next_row = hdr_r + min(len(stock_rows), 60) + 2

        # Section 5: Equity Curve Snapshot (Portfolio + All Triggers + Nifty 50)
        eq_rows = longest_hd.get("equity_curve") or []
        at_eq_map = {p.get("date"): float(p.get("strategy_equity", init_cap) or init_cap) for p in ((longest_hd.get("all_triggers") or {}).get("equity_curve") or [])}
        if eq_rows:
            _style_section(ws, next_row, 5, f"5. EQUITY CURVE SNAPSHOT ({longest_key} PORTFOLIO vs ALL-TRIGGERS vs NIFTY 50)")
            eq_cols = ["Date", "Portfolio Equity (₹)", "All-Triggers Equity (₹)", "Nifty 50 Benchmark (₹)", "Portfolio Cum Return %"]
            hdr_r = next_row + 1
            ws.row_dimensions[hdr_r].height = 22
            for col_i, htxt in enumerate(eq_cols, start=1):
                c = ws.cell(row=hdr_r, column=col_i, value=htxt)
                c.fill = thead_fill
                c.font = thead_font
                c.border = thead_border
                c.alignment = align_center
            for idx_eq, pt in enumerate(eq_rows, start=1):
                rr = hdr_r + idx_eq
                ws.row_dimensions[rr].height = 18
                row_fill = white_fill if idx_eq % 2 == 1 else zebra_fill
                dt_k = pt.get("date", "")
                seq = float(pt.get("strategy_equity", init_cap) or init_cap)
                aeq = at_eq_map.get(dt_k, seq)
                beq = float(pt.get("benchmark_equity", init_cap) or init_cap)
                cum_r = ((seq - init_cap) / init_cap) if init_cap > 0 else 0.0
                for col_i, v in enumerate([dt_k, seq, aeq, beq, cum_r], start=1):
                    c = ws.cell(row=rr, column=col_i, value=v)
                    c.fill = row_fill
                    c.font = body_font
                    c.border = cell_border
                    c.alignment = align_center
                    if col_i in (2, 3, 4):
                        c.number_format = fmt_rs
                    elif col_i == 5:
                        c.number_format = fmt_pct
                        _apply_pnl_style(c, cum_r)

        ws.freeze_panes = "A6"
        _autofit(ws)

    # Remove initial placeholder sheet cleanly
    if default_ws in wb.worksheets and len(wb.worksheets) > 1:
        wb.remove(default_ws)

    buf = BytesIO()
    wb.save(buf)
    buf.seek(0)
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    if len(strategies) == 1:
        stem = Path(strategies[0].get("filename", "strategy")).stem
        dl_name = f"{filename_prefix}_{stem}_{ts_tag}.xlsx"
    else:
        dl_name = f"{filename_prefix}_Batch_{len(strategies)}_Strategies_{ts_tag}.xlsx"
    return buf.getvalue(), dl_name
