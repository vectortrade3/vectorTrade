"""
VectorTrade - TASC 2026.03 "One Percent A Week" (1%/W) Weekly Snapback Strategy Engine
Module: core/strategies/weekly_snapback.py

Implements Dion Kurczek's TradingView Pine Script v6 "TASC 2026.03 One Percent A Week"
faithfully for daily OHLCV NSE 200 equities, strictly without lookahead bias:

Rules (matching Pine Script source verbatim):
1. Weekly Reference (Monday): Record `wOpen` = Monday's regular Open (or first trading day of the ISO week).
2. Entry Rule: Place limit buy at `down1 = wOpen * 0.99` (-1% dip from weekly open).
   Triggers if `Low <= down1`; fill price = `min(Open, down1)` (captures gap-down opens).
   Maximum 1 trade per stock per week.
3. Profit Target Rule (Next-Day Activation):
   Do NOT exit for +1% profit on the exact same daily candle that fills the entry.
   Starting the trading day AFTER fill, activate take-profit limit `pt = fill_price * 1.01`.
4. Risk Management & Breakeven Rule:
   Monitor `-0.5%` drawdown trigger `bet = fill_price * 0.995`.
   Once `Low < bet` occurs (on fill day or subsequent day), immediately lower exit target
   `pt` from `fill_price * 1.01` to `fill_price` (Breakeven exit).
   Hard stop loss is disabled by default (`hard_sl_pct=None`), matching the original script,
   with an optional configurable `hard_sl_pct` (e.g. -3.0) for risk comparison.
5. Hard Time Exit (Friday Close):
   If position remains open at the end of Friday (or final trading day of a completed week),
   close immediately at `Close`.
6. Daily OHLCV Conservative Ambiguity Rule:
   If on a post-entry day both `Low < bet` and `High >= pt` happen on the same daily bar,
   assume `Low < bet` occurred first (downgrade target to breakeven) so +1% profit is never
   credited optimistically. Furthermore, on that downgrade bar itself, breakeven exit is only
   credited if `Close >= fill_price` (otherwise carried to next day where resting BE limit sits).
7. Position Sizing & Costs:
   Allocates 10% of portfolio equity per trade (max 10 concurrent slots, unleveraged), reporting
   both Gross Return (0.00% cost) and Net Return after 0.30% Indian CNC round-trip transaction costs.

All prepared datasets, setups, backtest JSON summaries, and trade logs are isolated inside
`data/weekly_snapback/` without modifying raw CSV files in `stocks_past_data/raw/`.
"""

from __future__ import annotations

import glob
import json
import logging
import math
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("VectorTrade.WeeklySnapback")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = BASE_DIR / "stocks_past_data" / "raw"
STRATEGY_DATA_DIR = BASE_DIR / "data" / "weekly_snapback"

PREPARED_CSV_PATH = STRATEGY_DATA_DIR / "prepared_weekly_bars.csv"
LIVE_SETUPS_PATH = STRATEGY_DATA_DIR / "live_setups.json"
SUMMARY_PATH = STRATEGY_DATA_DIR / "summary.json"

HORIZON_TRADING_DAYS: Dict[str, int] = {
    "1y": 252,
    "3y": 756,
    "5y": 1260,
}

HORIZON_LABELS: Dict[str, str] = {
    "1y": "1 Year (252 Trading Days)",
    "3y": "3 Years (756 Trading Days)",
    "5y": "5 Years (1,260 Trading Days)",
}


@dataclass(frozen=True)
class WeeklySnapbackConfig:
    """Configuration for the One Percent A Week (1%/W) strategy backtester."""

    dip_pct: float = 0.01
    target_pct: float = 0.01
    breakeven_dd_pct: float = 0.005
    position_alloc_pct: float = 10.0
    cost_pct: float = 0.30
    hard_sl_pct: Optional[float] = None
    initial_capital: float = 100.0


def _ensure_strategy_dir(output_dir: Optional[Path] = None) -> Path:
    target = output_dir or STRATEGY_DATA_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.warning(f"Could not parse JSON {path}: {exc}")
        return default


def prepare_stock_weekly_frame(
    df_stock: pd.DataFrame,
    symbol: str,
    cfg: WeeklySnapbackConfig = WeeklySnapbackConfig(),
    latest_global_week_id: Optional[str] = None,
    latest_global_weekday: Optional[int] = None,
) -> pd.DataFrame:
    """
    Annotates a single stock's daily OHLCV dataframe with weekly reference levels (`w_open`,
    `down1`, `week_id`, `is_week_first_bar`, `is_week_last_bar`, and backward-only 20D turnover).
    Does NOT mutate input dataframe or raw disk files.
    """
    if df_stock is None or df_stock.empty:
        return pd.DataFrame()

    df = df_stock.copy()
    date_col = "Date" if "Date" in df.columns else "date"
    df["_dt"] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=["_dt", "Open", "High", "Low", "Close"]).copy()
    df = df.drop_duplicates(subset=["_dt"], keep="last").sort_values("_dt").reset_index(drop=True)
    if df.empty:
        return pd.DataFrame()

    for col in ("Open", "High", "Low", "Close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Volume"] = pd.to_numeric(df.get("Volume", 0), errors="coerce").fillna(0.0)
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).reset_index(drop=True)

    iso = df["_dt"].dt.isocalendar()
    df["date"] = df["_dt"].dt.strftime("%Y-%m-%d")
    df["symbol"] = symbol.upper().strip()
    df["weekday"] = df["_dt"].dt.weekday.astype(int)  # 0=Mon .. 4=Fri
    df["week_id"] = [f"{int(y)}-W{int(w):02d}" for y, w in zip(iso["year"], iso["week"])]

    # Backward-only liquidity proxy (t-1 shifted 20D average rupee turnover) for deterministic slot ordering
    turnover = df["Close"] * df["Volume"]
    df["prev_20d_turnover"] = turnover.rolling(window=20, min_periods=1).mean().shift(1).fillna(0.0)

    # First bar of each ISO week sets w_open (Monday Open, or Tuesday/first trading bar on holiday weeks)
    first_opens = df.groupby("week_id", sort=False)["Open"].transform("first")
    df["w_open"] = first_opens.astype(float)
    df["down1"] = np.round(df["w_open"] * (1.0 - float(cfg.dip_pct)), 4)

    df["is_week_first_bar"] = df["week_id"] != df["week_id"].shift(1)
    next_week = df["week_id"].shift(-1)
    df["is_week_last_bar"] = df["week_id"] != next_week

    # If the final week in the dataset ended mid-week (Mon-Thu), do not force a fake Friday EOD exit on it
    if latest_global_week_id and latest_global_weekday is not None and latest_global_weekday < 4:
        mask_incomplete_live_week = (df["week_id"] == latest_global_week_id) & (df["weekday"] < 4)
        df.loc[mask_incomplete_live_week, "is_week_last_bar"] = False

    keep_cols = [
        "date", "symbol", "Open", "High", "Low", "Close", "Volume",
        "weekday", "week_id", "w_open", "down1",
        "is_week_first_bar", "is_week_last_bar", "prev_20d_turnover",
    ]
    return df[keep_cols].copy()


def prepare_weekly_snapback_dataset(
    raw_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    cfg: WeeklySnapbackConfig = WeeklySnapbackConfig(),
    save_to_disk: bool = True,
) -> pd.DataFrame:
    """
    Reads raw CSVs from `stocks_past_data/raw/` (read-only), prepares weekly reference bars
    across the universe, and saves the transformed dataset to `data/weekly_snapback/prepared_weekly_bars.csv`.
    """
    src_dir = raw_dir or RAW_DATA_DIR
    out_dir = _ensure_strategy_dir(output_dir)
    raw_files = sorted(glob.glob(str(src_dir / "*_data.csv")))
    if not raw_files:
        raise FileNotFoundError(f"No raw stock CSV files found in {src_dir}")

    # First pass to determine global latest date/week so incomplete final weeks aren't marked as Friday EOD
    raw_frames: Dict[str, pd.DataFrame] = {}
    global_max_dt: Optional[pd.Timestamp] = None
    for fpath in raw_files:
        sym = Path(fpath).name.replace("_data.csv", "").upper()
        try:
            df = pd.read_csv(fpath, usecols=lambda c: c in {"Date", "date", "Open", "High", "Low", "Close", "Volume"})
            if df.empty:
                continue
            dcol = "Date" if "Date" in df.columns else "date"
            max_dt = pd.to_datetime(df[dcol], errors="coerce").max()
            if pd.notna(max_dt) and (global_max_dt is None or max_dt > global_max_dt):
                global_max_dt = max_dt
            raw_frames[sym] = df
        except Exception as exc:
            logger.warning(f"[WeeklySnapback] Skipping unreadable {fpath}: {exc}")

    if not raw_frames or global_max_dt is None:
        raise RuntimeError("No valid OHLCV bars found across raw files.")

    iso_max = global_max_dt.isocalendar()
    latest_global_week_id = f"{int(iso_max.year)}-W{int(iso_max.week):02d}"
    latest_global_weekday = int(global_max_dt.weekday())

    prepared_list: List[pd.DataFrame] = []
    for sym, df in sorted(raw_frames.items()):
        p_df = prepare_stock_weekly_frame(
            df,
            symbol=sym,
            cfg=cfg,
            latest_global_week_id=latest_global_week_id,
            latest_global_weekday=latest_global_weekday,
        )
        if not p_df.empty:
            prepared_list.append(p_df)

    if not prepared_list:
        raise RuntimeError("Prepared Weekly Snapback dataset is empty.")

    combined = pd.concat(prepared_list, ignore_index=True)
    combined = combined.sort_values(["date", "symbol"]).reset_index(drop=True)

    if save_to_disk:
        prep_path = out_dir / PREPARED_CSV_PATH.name
        combined.to_csv(prep_path, index=False)

    return combined


def _compute_profit_factor(returns_list: List[float]) -> float:
    gains = sum(r for r in returns_list if r > 0.0)
    losses = sum(abs(r) for r in returns_list if r < 0.0)
    if losses <= 1e-12:
        return round(gains, 2) if gains > 0.0 else 0.0
    return round(gains / losses, 2)


def run_weekly_snapback_backtest(
    prepared_df: pd.DataFrame,
    lookback_days: Optional[int] = None,
    cfg: WeeklySnapbackConfig = WeeklySnapbackConfig(),
    horizon_key: str = "1y",
) -> Dict[str, Any]:
    """
    Executes the chronological multi-stock portfolio simulation of the 1%/W Weekly Snapback
    strategy on `prepared_df` over the trailing `lookback_days` unique trading dates.

    Returns summary metrics (Gross & Net after 0.30% CNC cost), equity curve, and complete trade log.
    """
    if prepared_df is None or prepared_df.empty:
        return {"status": "ERROR", "message": "Prepared dataframe is empty."}

    all_dates = sorted(prepared_df["date"].astype(str).unique())
    if lookback_days is not None and lookback_days > 0 and len(all_dates) > lookback_days:
        window_dates = all_dates[-int(lookback_days):]
        sub_df = prepared_df[prepared_df["date"].isin(window_dates)].copy()
        # Re-anchor week boundaries at window start so we never read wOpen from before the window,
        # only start new trades in weeks whose first trading bar occurs inside the window!
        week_counts = sub_df.groupby(["symbol", "week_id"])["is_week_first_bar"].transform("max")
        sub_df = sub_df[week_counts.astype(bool)].copy()
    else:
        sub_df = prepared_df.copy()

    sub_df = sub_df.sort_values(["date", "symbol"]).reset_index(drop=True)
    sim_dates = sorted(sub_df["date"].astype(str).unique())
    if not sim_dates:
        return {"status": "ERROR", "message": "No trading dates in requested horizon."}

    alloc_frac = max(0.01, min(1.0, float(cfg.position_alloc_pct) / 100.0))
    cost_pct = float(cfg.cost_pct)
    dip_mult = 1.0 - float(cfg.dip_pct)
    tgt_mult = 1.0 + float(cfg.target_pct)
    be_mult = 1.0 - float(cfg.breakeven_dd_pct)
    hard_sl_mult = (1.0 + float(cfg.hard_sl_pct) / 100.0) if cfg.hard_sl_pct is not None else None

    net_cash = float(cfg.initial_capital)
    gross_cash = float(cfg.initial_capital)
    net_peak = net_cash
    gross_peak = gross_cash
    net_max_dd = 0.0
    gross_max_dd = 0.0

    # Active positions keyed by symbol (Max 1 open position per stock; max 1 entry per stock per week)
    open_positions: Dict[str, Dict[str, Any]] = {}
    traded_weeks: set[Tuple[str, str]] = set()
    closed_trades: List[Dict[str, Any]] = []
    equity_curve: List[Dict[str, Any]] = []

    rows_by_date: Dict[str, pd.DataFrame] = {
        str(dt): grp.sort_values(["prev_20d_turnover", "symbol"], ascending=[False, True])
        for dt, grp in sub_df.groupby("date", sort=True)
    }

    def _close_position(
        pos: Dict[str, Any],
        exit_date: str,
        exit_price: float,
        exit_reason: str,
        bar_idx: int,
    ) -> None:
        nonlocal pending_net_cash, pending_gross_cash
        fill_px = pos["fill_price"]
        gross_ret_pct = ((exit_price - fill_px) / fill_px) * 100.0
        net_ret_pct = gross_ret_pct - cost_pct

        net_proceeds = pos["net_invested"] * (1.0 + net_ret_pct / 100.0)
        gross_proceeds = pos["gross_invested"] * (1.0 + gross_ret_pct / 100.0)
        pending_net_cash += net_proceeds
        pending_gross_cash += gross_proceeds

        closed_trades.append({
            "symbol": pos["symbol"],
            "week_id": pos["week_id"],
            "entry_date": pos["entry_date"],
            "exit_date": exit_date,
            "hold_days": int(max(1, bar_idx - pos["entry_bar_idx"] + 1)),
            "w_open": round(pos["w_open"], 2),
            "buy_limit": round(pos["buy_limit"], 2),
            "entry_price": round(fill_px, 2),
            "target_price": round(pos["orig_target_price"], 2),
            "be_trigger_price": round(pos["bet_price"], 2),
            "be_triggered": bool(pos["be_active"]),
            "be_trigger_date": pos["be_trigger_date"] or "",
            "exit_price": round(exit_price, 2),
            "exit_reason": exit_reason,
            "alloc_pct": round(float(cfg.position_alloc_pct), 2),
            "gross_pnl_pct": round(gross_ret_pct, 2),
            "cost_pct": round(cost_pct, 2),
            "net_pnl_pct": round(net_ret_pct, 2),
            "net_pnl_equity": round(net_proceeds - pos["net_invested"], 4),
            "gross_pnl_equity": round(gross_proceeds - pos["gross_invested"], 4),
        })

    for d_idx, dt in enumerate(sim_dates):
        day_df = rows_by_date[dt]
        day_records = day_df.to_dict("records")
        bar_by_sym = {str(r["symbol"]): r for r in day_records}
        pending_net_cash = 0.0
        pending_gross_cash = 0.0

        # 1. Manage already-open positions carried from previous trading day(s) of the current week
        for sym in list(open_positions.keys()):
            pos = open_positions[sym]
            bar = bar_by_sym.get(sym)
            if bar is None:
                continue

            o_px = float(bar["Open"])
            h_px = float(bar["High"])
            l_px = float(bar["Low"])
            c_px = float(bar["Close"])
            pos["last_close"] = c_px

            # If somehow data skips Friday and enters next week cleanly, close at current Open
            if str(bar["week_id"]) != pos["week_id"]:
                _close_position(pos, dt, o_px, "FRIDAY_CLOSE", d_idx)
                del open_positions[sym]
                continue

            fill_px = pos["fill_price"]
            bet_px = pos["bet_price"]
            pt_1pct_px = pos["orig_target_price"]

            # Optional configurable Hard Stop Loss check first
            if hard_sl_mult is not None:
                sl_px = fill_px * hard_sl_mult
                if l_px <= sl_px:
                    exit_px = min(o_px, sl_px) if o_px < sl_px else sl_px
                    _close_position(pos, dt, exit_px, "HARD_SL", d_idx)
                    del open_positions[sym]
                    continue

            # Daily OHLCV Conservative Ambiguity Handling (Rule #6):
            if not pos["be_active"]:
                if l_px < bet_px:
                    # Assume drawdown happened FIRST -> immediately lower target to breakeven
                    pos["be_active"] = True
                    pos["be_trigger_date"] = dt
                    pos["active_pt_price"] = fill_px
                    # Only credit same-bar BE exit if Close >= fill_price (guaranteed AFTER intraday Low)
                    if c_px >= fill_px:
                        _close_position(pos, dt, fill_px, "BREAKEVEN", d_idx)
                        del open_positions[sym]
                        continue
                elif h_px >= pt_1pct_px:
                    exit_px = max(o_px, pt_1pct_px)
                    _close_position(pos, dt, exit_px, "PROFIT_1PCT", d_idx)
                    del open_positions[sym]
                    continue
            else:
                # Breakeven target was already resting before today's open
                if h_px >= fill_px:
                    exit_px = max(o_px, fill_px)
                    _close_position(pos, dt, exit_px, "BREAKEVEN", d_idx)
                    del open_positions[sym]
                    continue

            # Rule 5: Hard Time Exit at Friday EOD (or final trading day of the week)
            if bool(bar["is_week_last_bar"]):
                _close_position(pos, dt, c_px, "FRIDAY_CLOSE", d_idx)
                del open_positions[sym]

        # 2. Compute current portfolio equity (settled + pending EOD exit proceeds + open MTM)
        mark_net = sum(p["net_invested"] * (p["last_close"] / p["fill_price"]) for p in open_positions.values())
        mark_gross = sum(p["gross_invested"] * (p["last_close"] / p["fill_price"]) for p in open_positions.values())
        cur_net_eq = net_cash + pending_net_cash + mark_net
        cur_gross_eq = gross_cash + pending_gross_cash + mark_gross

        # 3. Evaluate new -1% limit buy triggers for stocks not yet traded in this ISO week
        for bar in day_records:
            sym = str(bar["symbol"])
            wk = str(bar["week_id"])
            if sym in open_positions or (sym, wk) in traded_weeks:
                continue

            w_open = float(bar["w_open"])
            down1 = float(bar["down1"]) if "down1" in bar else round(w_open * dip_mult, 4)
            o_px = float(bar["Open"])
            l_px = float(bar["Low"])
            c_px = float(bar["Close"])

            if l_px > down1:
                continue

            # Ensure 10% settled cash availability (prevents intraday or same-day Friday cash recycling)
            net_alloc = cur_net_eq * alloc_frac
            gross_alloc = cur_gross_eq * alloc_frac
            if net_cash < net_alloc * 0.90 or net_cash <= 0.5:
                continue

            traded_weeks.add((sym, wk))
            fill_px = min(o_px, down1)
            bet_px = fill_px * be_mult
            orig_pt = fill_px * tgt_mult

            net_invest = min(net_cash, net_alloc)
            gross_invest = min(gross_cash, gross_alloc)
            net_cash -= net_invest
            gross_cash -= gross_invest

            # Rule 3: NEVER exit for +1% profit on entry bar!
            # Rule 4: Monitor -0.5% drawdown (`Low < bet`) on entry bar as well.
            be_active_on_entry = bool(l_px < bet_px)
            active_pt = fill_px if be_active_on_entry else orig_pt

            pos_obj = {
                "symbol": sym,
                "week_id": wk,
                "entry_date": dt,
                "entry_bar_idx": d_idx,
                "w_open": w_open,
                "buy_limit": down1,
                "fill_price": fill_px,
                "orig_target_price": orig_pt,
                "active_pt_price": active_pt,
                "bet_price": bet_px,
                "be_active": be_active_on_entry,
                "be_trigger_date": dt if be_active_on_entry else None,
                "last_close": c_px,
                "net_invested": net_invest,
                "gross_invested": gross_invest,
            }

            # Optional hard SL check on fill bar itself
            if hard_sl_mult is not None:
                sl_px = fill_px * hard_sl_mult
                if l_px <= sl_px:
                    exit_px = min(o_px, sl_px) if o_px < sl_px else sl_px
                    _close_position(pos_obj, dt, exit_px, "HARD_SL", d_idx)
                    continue

            # Rule 5: If fill happened on Friday (week's last bar), hard time exit at Close
            if bool(bar["is_week_last_bar"]):
                _close_position(pos_obj, dt, c_px, "FRIDAY_CLOSE", d_idx)
            else:
                open_positions[sym] = pos_obj

        # 4. EOD Settlement & Daily Mark-to-Market Equity / Drawdown snapshot
        net_cash += pending_net_cash
        gross_cash += pending_gross_cash
        eod_net = net_cash + sum(p["net_invested"] * (p["last_close"] / p["fill_price"]) for p in open_positions.values())
        eod_gross = gross_cash + sum(p["gross_invested"] * (p["last_close"] / p["fill_price"]) for p in open_positions.values())
        if eod_net > net_peak:
            net_peak = eod_net
        if eod_gross > gross_peak:
            gross_peak = eod_gross
        dd_net = ((net_peak - eod_net) / net_peak) * 100.0 if net_peak > 0 else 0.0
        dd_gross = ((gross_peak - eod_gross) / gross_peak) * 100.0 if gross_peak > 0 else 0.0
        net_max_dd = max(net_max_dd, dd_net)
        gross_max_dd = max(gross_max_dd, dd_gross)

        equity_curve.append({
            "date": dt,
            "net_equity_pct": round(eod_net - float(cfg.initial_capital), 2),
            "gross_equity_pct": round(eod_gross - float(cfg.initial_capital), 2),
            "net_drawdown_pct": round(-dd_net, 2),
            "open_positions": len(open_positions),
        })

    # Compute summary metrics from closed trades & EOD equity curve
    total_trades = len(closed_trades)
    net_pnls = [float(t["net_pnl_pct"]) for t in closed_trades]
    gross_pnls = [float(t["gross_pnl_pct"]) for t in closed_trades]
    net_eq_pnls = [float(t["net_pnl_equity"]) for t in closed_trades]
    gross_eq_pnls = [float(t["gross_pnl_equity"]) for t in closed_trades]

    net_wins = sum(1 for x in net_pnls if x > 0.0)
    gross_wins = sum(1 for x in gross_pnls if x > 0.0)

    profit_1pct_cnt = sum(1 for t in closed_trades if t["exit_reason"] == "PROFIT_1PCT")
    be_cnt = sum(1 for t in closed_trades if t["exit_reason"] == "BREAKEVEN")
    fri_cnt = sum(1 for t in closed_trades if t["exit_reason"] == "FRIDAY_CLOSE")
    hsl_cnt = sum(1 for t in closed_trades if t["exit_reason"] == "HARD_SL")

    final_net_eq = equity_curve[-1]["net_equity_pct"] if equity_curve else 0.0
    final_gross_eq = equity_curve[-1]["gross_equity_pct"] if equity_curve else 0.0

    summary = {
        "horizon": horizon_key,
        "horizon_label": HORIZON_LABELS.get(horizon_key, horizon_key),
        "lookback_trading_days": int(len(sim_dates)),
        "start_date": sim_dates[0],
        "end_date": sim_dates[-1],
        "stocks_count": int(sub_df["symbol"].nunique()),
        "total_trades": total_trades,
        "net_wins": net_wins,
        "net_losses": total_trades - net_wins,
        "win_rate_pct": round((net_wins / total_trades) * 100.0, 2) if total_trades else 0.0,
        "gross_win_rate_pct": round((gross_wins / total_trades) * 100.0, 2) if total_trades else 0.0,
        "profit_1pct_count": profit_1pct_cnt,
        "profit_1pct_pct": round((profit_1pct_cnt / total_trades) * 100.0, 2) if total_trades else 0.0,
        "breakeven_exit_count": be_cnt,
        "breakeven_exit_pct": round((be_cnt / total_trades) * 100.0, 2) if total_trades else 0.0,
        "friday_exit_count": fri_cnt,
        "friday_exit_pct": round((fri_cnt / total_trades) * 100.0, 2) if total_trades else 0.0,
        "hard_sl_exit_count": hsl_cnt,
        "hard_sl_exit_pct": round((hsl_cnt / total_trades) * 100.0, 2) if total_trades else 0.0,
        "profit_factor": _compute_profit_factor(net_eq_pnls),
        "gross_profit_factor": _compute_profit_factor(gross_eq_pnls),
        "max_drawdown_pct": round(net_max_dd, 2),
        "gross_max_drawdown_pct": round(gross_max_dd, 2),
        "gross_return_pct": round(final_gross_eq, 2),
        "net_return_pct": round(final_net_eq, 2),
        "avg_return_per_trade_pct": round(float(np.mean(net_pnls)), 3) if net_pnls else 0.0,
        "avg_gross_return_per_trade_pct": round(float(np.mean(gross_pnls)), 3) if gross_pnls else 0.0,
        "avg_hold_days": round(float(np.mean([t["hold_days"] for t in closed_trades])), 2) if closed_trades else 0.0,
        "open_live_positions": len(open_positions),
        "cost_pct_applied": round(cost_pct, 2),
        "position_alloc_pct": round(float(cfg.position_alloc_pct), 2),
        "hard_sl_pct": cfg.hard_sl_pct,
    }

    return {
        "status": "SUCCESS",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": asdict(cfg),
        "summary": summary,
        "equity_curve": equity_curve,
        "trades": closed_trades,
    }


def extract_current_week_setups(
    prepared_df: pd.DataFrame,
    cfg: WeeklySnapbackConfig = WeeklySnapbackConfig(),
) -> Dict[str, Any]:
    """
    Extracts current / latest ISO week setups across all NSE 200 stocks showing Monday Reference
    `wOpen`, Limit Buy (`down1`), Next-Day Target (`+1%`), Breakeven Trigger (`-0.5%`), and status.
    """
    if prepared_df is None or prepared_df.empty:
        return {"status": "ERROR", "setups": [], "week_id": ""}

    latest_date = str(prepared_df["date"].max())
    latest_row = prepared_df[prepared_df["date"] == latest_date].iloc[0]
    current_week_id = str(latest_row["week_id"])

    wk_df = prepared_df[prepared_df["week_id"] == current_week_id].sort_values(["symbol", "date"]).copy()
    week_start_date = str(wk_df["date"].min())

    setups: List[Dict[str, Any]] = []
    for sym, grp in wk_df.groupby("symbol", sort=True):
        grp = grp.sort_values("date").reset_index(drop=True)
        w_open = float(grp.iloc[0]["w_open"])
        down1 = float(grp.iloc[0]["down1"])
        last_close = float(grp.iloc[-1]["Close"])
        week_low = float(grp["Low"].min())
        week_high = float(grp["High"].max())

        # Trace this stock's exact state within the current week
        filled = False
        fill_date = ""
        fill_px = down1
        be_triggered = False
        exited = False
        exit_reason = ""
        exit_price = None

        for idx_r, row in grp.iterrows():
            r_date = str(row["date"])
            o_px = float(row["Open"])
            h_px = float(row["High"])
            l_px = float(row["Low"])
            c_px = float(row["Close"])

            if not filled:
                if l_px <= down1:
                    filled = True
                    fill_date = r_date
                    fill_px = min(o_px, down1)
                    if l_px < fill_px * (1.0 - cfg.breakeven_dd_pct):
                        be_triggered = True
                    if bool(row["is_week_last_bar"]):
                        exited = True
                        exit_reason = "FRIDAY_CLOSE"
                        exit_price = c_px
            elif not exited:
                bet_px = fill_px * (1.0 - cfg.breakeven_dd_pct)
                pt_px = fill_px * (1.0 + cfg.target_pct)
                if not be_triggered:
                    if l_px < bet_px:
                        be_triggered = True
                        if c_px >= fill_px:
                            exited = True
                            exit_reason = "BREAKEVEN"
                            exit_price = fill_px
                    elif h_px >= pt_px:
                        exited = True
                        exit_reason = "PROFIT_1PCT"
                        exit_price = max(o_px, pt_px)
                else:
                    if h_px >= fill_px:
                        exited = True
                        exit_reason = "BREAKEVEN"
                        exit_price = max(o_px, fill_px)
                if not exited and bool(row["is_week_last_bar"]):
                    exited = True
                    exit_reason = "FRIDAY_CLOSE"
                    exit_price = c_px

        ref_entry = fill_px if filled else down1
        target_px = round(ref_entry if be_triggered else ref_entry * (1.0 + cfg.target_pct), 2)
        be_px = round(ref_entry * (1.0 - cfg.breakeven_dd_pct), 2)

        if exited:
            status = f"CLOSED ({exit_reason})"
        elif filled and be_triggered:
            status = "OPEN (BREAKEVEN_ARMED)"
        elif filled:
            status = "OPEN (TARGET_1PCT)"
        else:
            status = "ARMED_WAITING_DIP"

        dist_to_limit_pct = ((last_close - down1) / down1) * 100.0 if down1 > 0 else 0.0
        setups.append({
            "symbol": str(sym),
            "week_id": current_week_id,
            "week_start": week_start_date,
            "latest_date": latest_date,
            "w_open": round(w_open, 2),
            "buy_limit": round(down1, 2),
            "last_close": round(last_close, 2),
            "dist_to_buy_pct": round(dist_to_limit_pct, 2),
            "target_price": target_px,
            "be_trigger_price": be_px,
            "filled": filled,
            "fill_date": fill_date,
            "fill_price": round(fill_px, 2) if filled else None,
            "be_triggered": be_triggered,
            "exit_reason": exit_reason,
            "exit_price": round(exit_price, 2) if exit_price is not None else None,
            "status": status,
        })

    # Put ARMED_WAITING_DIP closest to trigger & OPEN positions at the top
    priority = {"OPEN (TARGET_1PCT)": 0, "OPEN (BREAKEVEN_ARMED)": 1, "ARMED_WAITING_DIP": 2}
    setups.sort(key=lambda x: (priority.get(x["status"], 3), abs(x["dist_to_buy_pct"])))

    return {
        "status": "SUCCESS",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "week_id": current_week_id,
        "week_start_date": week_start_date,
        "latest_date": latest_date,
        "stocks_count": len(setups),
        "armed_count": sum(1 for s in setups if s["status"] == "ARMED_WAITING_DIP"),
        "open_count": sum(1 for s in setups if s["status"].startswith("OPEN")),
        "closed_count": sum(1 for s in setups if s["status"].startswith("CLOSED")),
        "setups": setups,
    }


def run_all_weekly_snapback_backtests(
    raw_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    cfg: WeeklySnapbackConfig = WeeklySnapbackConfig(),
) -> Dict[str, Any]:
    """
    Prepares isolated weekly data into `data/weekly_snapback/`, executes 1Y / 3Y / 5Y
    backtests + optional `-3.0%` hard-SL sensitivity check, extracts live week setups,
    and persists all outputs into `data/weekly_snapback/`.
    """
    out_dir = _ensure_strategy_dir(output_dir)
    prepared_df = prepare_weekly_snapback_dataset(
        raw_dir=raw_dir,
        output_dir=out_dir,
        cfg=cfg,
        save_to_disk=True,
    )

    live_payload = extract_current_week_setups(prepared_df, cfg=cfg)
    _write_json(out_dir / LIVE_SETUPS_PATH.name, live_payload)

    horizons_summary: Dict[str, Any] = {}
    hard_sl_cfg = WeeklySnapbackConfig(
        dip_pct=cfg.dip_pct,
        target_pct=cfg.target_pct,
        breakeven_dd_pct=cfg.breakeven_dd_pct,
        position_alloc_pct=cfg.position_alloc_pct,
        cost_pct=cfg.cost_pct,
        hard_sl_pct=-3.0,
        initial_capital=cfg.initial_capital,
    )

    for h_key, days in HORIZON_TRADING_DAYS.items():
        res = run_weekly_snapback_backtest(
            prepared_df, lookback_days=days, cfg=cfg, horizon_key=h_key
        )
        # Optional -3.0% Hard SL comparison for risk benchmarking
        res_hsl = run_weekly_snapback_backtest(
            prepared_df, lookback_days=days, cfg=hard_sl_cfg, horizon_key=h_key
        )
        res["hard_sl_3pct_comparison"] = res_hsl.get("summary", {})

        _write_json(out_dir / f"backtest_{h_key}.json", res)
        trades_df = pd.DataFrame(res.get("trades", []))
        trades_df.to_csv(out_dir / f"trades_{h_key}.csv", index=False)
        horizons_summary[h_key] = {
            **res.get("summary", {}),
            "hard_sl_3pct_comparison": res_hsl.get("summary", {}),
        }

    summary_payload = {
        "status": "SUCCESS",
        "strategy_id": "weekly_snapback",
        "strategy_name": "One Percent A Week (1%/W)",
        "source_article": "TASC 2026.03 One Percent A Week",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_dir": str(out_dir),
        "raw_source_dir": str(raw_dir or RAW_DATA_DIR),
        "stocks_count": int(prepared_df["symbol"].nunique()),
        "date_range": {
            "min": str(prepared_df["date"].min()),
            "max": str(prepared_df["date"].max()),
        },
        "config": asdict(cfg),
        "horizons": horizons_summary,
        "live_week_summary": {
            "week_id": live_payload.get("week_id", ""),
            "week_start_date": live_payload.get("week_start_date", ""),
            "latest_date": live_payload.get("latest_date", ""),
            "armed_count": live_payload.get("armed_count", 0),
            "open_count": live_payload.get("open_count", 0),
            "closed_count": live_payload.get("closed_count", 0),
        },
    }
    _write_json(out_dir / SUMMARY_PATH.name, summary_payload)
    return summary_payload


def get_weekly_snapback_summary(output_dir: Optional[Path] = None) -> Dict[str, Any]:
    out_dir = output_dir or STRATEGY_DATA_DIR
    return _read_json(out_dir / SUMMARY_PATH.name, default={}) or {}


def get_weekly_snapback_backtest(
    horizon: str = "1y", output_dir: Optional[Path] = None
) -> Dict[str, Any]:
    out_dir = output_dir or STRATEGY_DATA_DIR
    h = str(horizon or "1y").strip().lower()
    if h not in HORIZON_TRADING_DAYS:
        h = "1y"
    return _read_json(out_dir / f"backtest_{h}.json", default={}) or {}


def get_weekly_snapback_live_setups(output_dir: Optional[Path] = None) -> Dict[str, Any]:
    out_dir = output_dir or STRATEGY_DATA_DIR
    return _read_json(out_dir / LIVE_SETUPS_PATH.name, default={}) or {}
