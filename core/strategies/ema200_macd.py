"""
VectorTrade - Trend Filter + MACD Cross Strategy ("EMA200 MACD")
Module: core/strategies/ema200_macd.py

Faithful Python implementation of `strategies/ema200_macd/200-period_EMA.txt`
(TradingView Pine Script v6: "Trend Filter + MACD Cross Template"):

Rules (strictly causal, zero lookahead bias):
1. Indicators on bar `t` close:
   - `trendEma` = 200-period EMA of `Close` (`trendLen = 200`)
   - `macdLine, sigLine, histLine` = MACD(12, 26, 9) of `Close`
   - `atrVal` = 14-period Wilder's ATR (`atrLen = 14`)
2. Entry Rule (Long-Only, `pyramiding = 0`):
   - Trigger on bar `t` close when `Close > trendEma` AND `macdLine` crosses above
     `sigLine` (`macdLine[t] > sigLine[t]` and `macdLine[t-1] <= sigLine[t-1]`)
     (and `macdLine < 0` only if `needBelow = True`, default `False`), while flat.
   - Next-Bar Open Execution (`process_orders_on_close = false`): signal at bar `t` close
     executes at bar `t + 1` Open, with `stopLevel = close[t] - stopMult * atrVal[t]`
     (`stopMult = 2.5`).
3. Exit Rules (checked in strict priority order on every bar while in a position):
   - Priority 1 (Hard ATR Stop-Loss `ATR_STOP`): if intraday `Low <= stopLevel`,
     exit immediately at `min(Open, stopLevel)` (captures gap-downs below stop).
   - Priority 2 (MACD Cross Under `MACD_CROSS_DOWN`): if `macdLine` crosses below
     `sigLine` at bar `k` close (`macdLine[k] < sigLine[k]` and `macdLine[k-1] >= sigLine[k-1]`),
     close position at bar `k + 1` Open (or `ATR_STOP` if `Open[k+1] <= stopLevel`).
   - Priority 3 (Optional Time Exit `TIME_EXIT`): if `useTime = True` (default `False`)
     and `barsIn >= maxBars` (`30`), close at next-bar Open.
4. Portfolio & Indian Market Costs:
   - Position sizing: `10%` of equity per trade (max `10` concurrent positions across NSE 200).
   - Deducts `0.30%` round-trip transaction cost (Indian NSE CNC STT, stamp duty, brokerage, slippage).

All config, source script, and generated outputs live cleanly under `strategies/ema200_macd/`.
"""

from __future__ import annotations

import glob
import json
import logging
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("VectorTrade.Ema200Macd")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = BASE_DIR / "stocks_past_data" / "raw"
STRATEGY_DIR = BASE_DIR / "strategies" / "ema200_macd"
CONFIG_PATH = STRATEGY_DIR / "config.json"
SOURCE_TXT_PATH = STRATEGY_DIR / "200-period_EMA.txt"
STRATEGY_DATA_DIR = STRATEGY_DIR / "data"

SUMMARY_PATH = STRATEGY_DATA_DIR / "summary.json"
LIVE_SETUPS_PATH = STRATEGY_DATA_DIR / "live_setups.json"

HORIZON_TRADING_DAYS: Dict[str, int] = {
    "1y": 252,
    "3y": 756,
    "5y": 1260,
}

HORIZON_LABELS: Dict[str, str] = {
    "1y": "Result 1 Year",
    "3y": "Result 3 Years",
    "5y": "Result 5 Years",
}


@dataclass(frozen=True)
class Ema200MacdConfig:
    """Configuration matching `strategies/ema200_macd/config.json`."""

    trendLen: int = 200
    fastLen: int = 12
    slowLen: int = 26
    sigLen: int = 9
    needBelow: bool = False
    atrLen: int = 14
    stopMult: float = 2.5
    useTime: bool = False
    maxBars: int = 30
    position_alloc_pct: float = 10.0
    max_concurrent_positions: int = 10
    cost_pct: float = 0.30
    initial_capital: float = 100.0
    reference_portfolio_inr: float = 100000.0


def load_config(config_path: Optional[Path] = None) -> Ema200MacdConfig:
    """Loads EMA200 MACD parameters from `strategies/ema200_macd/config.json`."""
    path = config_path or CONFIG_PATH
    if not path.exists():
        return Ema200MacdConfig()
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f) or {}
        p = raw.get("parameters", {})
        pf = raw.get("portfolio", {})
        return Ema200MacdConfig(
            trendLen=int(p.get("trendLen", 200)),
            fastLen=int(p.get("fastLen", 12)),
            slowLen=int(p.get("slowLen", 26)),
            sigLen=int(p.get("sigLen", 9)),
            needBelow=bool(p.get("needBelow", False)),
            atrLen=int(p.get("atrLen", 14)),
            stopMult=float(p.get("stopMult", 2.5)),
            useTime=bool(p.get("useTime", False)),
            maxBars=int(p.get("maxBars", 30)),
            position_alloc_pct=float(pf.get("position_alloc_pct", 10.0)),
            max_concurrent_positions=int(pf.get("max_concurrent_positions", 10)),
            cost_pct=float(pf.get("cost_pct", 0.30)),
            initial_capital=float(pf.get("initial_capital", 100.0)),
            reference_portfolio_inr=float(pf.get("reference_portfolio_inr", 100000.0)),
        )
    except Exception as exc:
        logger.warning(f"[EMA200_MACD] Failed to read config {path}: {exc}")
        return Ema200MacdConfig()


def _ensure_data_dir(output_dir: Optional[Path] = None) -> Path:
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
        logger.warning(f"[EMA200_MACD] Could not parse JSON {path}: {exc}")
        return default


def compute_ema200_macd_indicators(
    df_stock: pd.DataFrame,
    symbol: str,
    cfg: Ema200MacdConfig = Ema200MacdConfig(),
) -> pd.DataFrame:
    """
    Computes strictly causal point-in-time indicators for a single stock up to bar `t`:
      - Corporate-action adjusted OHLC (`Adj Close / Close` scaling if present)
      - `trendEma` = EMA(close, trendLen=200)
      - `macdLine`, `sigLine`, `histLine` = MACD(12, 26, 9)
      - `atrVal` = Wilder RMA ATR(14)
      - `entrySignal_cond` (without flat/position constraint, handled in chronological loop)
      - `crossDown`
      - `warmup_ok`: True once bar index >= max(trendLen - 1, slowLen + sigLen) and all values finite
    """
    if df_stock is None or df_stock.empty:
        return pd.DataFrame()

    df = df_stock.copy()
    date_col = "Date" if "Date" in df.columns else "date"
    if date_col not in df.columns:
        return pd.DataFrame()

    df["_dt"] = pd.to_datetime(df[date_col], errors="coerce")
    for col in ("Open", "High", "Low", "Close"):
        if col not in df.columns:
            return pd.DataFrame()
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "Adj Close" in df.columns:
        df["Adj Close"] = pd.to_numeric(df["Adj Close"], errors="coerce").fillna(df["Close"])
    else:
        df["Adj Close"] = df["Close"]

    df["Volume"] = pd.to_numeric(df.get("Volume", 0.0), errors="coerce").fillna(0.0)
    df = (
        df.dropna(subset=["_dt", "Open", "High", "Low", "Close", "Adj Close"])
        .drop_duplicates(subset=["_dt"], keep="last")
        .sort_values("_dt")
        .reset_index(drop=True)
    )
    df = df[
        (df["Open"] > 0.0)
        & (df["High"] > 0.0)
        & (df["Low"] > 0.0)
        & (df["Close"] > 0.0)
        & (df["Adj Close"] > 0.0)
    ].reset_index(drop=True)
    if df.empty:
        return pd.DataFrame()

    # Apply split/dividend ratio cleanly while preserving exact intraday H/L/O proportions
    adj_ratio = (df["Adj Close"] / df["Close"]).values.astype(float)
    raw_close = df["Close"].values.astype(float)
    open_p = df["Open"].values.astype(float) * adj_ratio
    high_p = df["High"].values.astype(float) * adj_ratio
    low_p = df["Low"].values.astype(float) * adj_ratio
    close_p = df["Adj Close"].values.astype(float)

    c_ser = pd.Series(close_p)
    h_ser = pd.Series(high_p)
    l_ser = pd.Series(low_p)

    # 1. Trend EMA (200)
    trend_ema = c_ser.ewm(span=cfg.trendLen, adjust=False, min_periods=cfg.trendLen).mean()

    # 2. MACD (12, 26, 9)
    fast_ema = c_ser.ewm(span=cfg.fastLen, adjust=False, min_periods=cfg.fastLen).mean()
    slow_ema = c_ser.ewm(span=cfg.slowLen, adjust=False, min_periods=cfg.slowLen).mean()
    macd_line = fast_ema - slow_ema
    sig_line = macd_line.ewm(span=cfg.sigLen, adjust=False, min_periods=cfg.sigLen).mean()
    hist_line = macd_line - sig_line

    # 3. Wilder ATR (14)
    prev_c = c_ser.shift(1)
    tr1 = h_ser - l_ser
    tr2 = (h_ser - prev_c).abs()
    tr3 = (l_ser - prev_c).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_val = true_range.ewm(alpha=1.0 / float(cfg.atrLen), adjust=False, min_periods=cfg.atrLen).mean()

    # 4. Crossovers (strictly at bar t using t and t-1)
    prev_macd = macd_line.shift(1)
    prev_sig = sig_line.shift(1)
    cross_up = (macd_line > sig_line) & (prev_macd <= prev_sig)
    cross_down = (macd_line < sig_line) & (prev_macd >= prev_sig)

    in_trend = c_ser > trend_ema
    below_zero = pd.Series(True, index=df.index) if not cfg.needBelow else (macd_line < 0.0)

    min_warmup_idx = max(cfg.trendLen - 1, cfg.slowLen + cfg.sigLen - 1, cfg.atrLen)
    bar_idx = np.arange(len(df))
    warmup_ok = (
        (bar_idx >= min_warmup_idx)
        & trend_ema.notna().values
        & macd_line.notna().values
        & sig_line.notna().values
        & atr_val.notna().values
        & (atr_val.values > 0.0)
    )

    stop_candidate = close_p - float(cfg.stopMult) * atr_val.values

    # Backward-only 20D rupee turnover for deterministic slot tie-breaking (strictly shifted by 1 bar)
    turnover = raw_close * df["Volume"].values.astype(float)
    prev_20d_turnover = pd.Series(turnover).rolling(window=20, min_periods=1).mean().shift(1).fillna(0.0).values

    return pd.DataFrame({
        "date": df["_dt"].dt.strftime("%Y-%m-%d").values,
        "symbol": symbol.upper().strip(),
        "bar_idx": bar_idx,
        "Open": open_p,
        "High": high_p,
        "Low": low_p,
        "Close": close_p,
        "Volume": df["Volume"].values.astype(float),
        "trendEma": trend_ema.values.astype(float),
        "macdLine": macd_line.values.astype(float),
        "sigLine": sig_line.values.astype(float),
        "histLine": hist_line.values.astype(float),
        "atrVal": atr_val.values.astype(float),
        "stopCandidate": stop_candidate.astype(float),
        "inTrend": in_trend.values.astype(bool),
        "crossUp": cross_up.fillna(False).values.astype(bool),
        "crossDown": cross_down.fillna(False).values.astype(bool),
        "belowZero": below_zero.fillna(False).values.astype(bool),
        "warmup_ok": warmup_ok.astype(bool),
        "prev_20d_turnover": prev_20d_turnover.astype(float),
    })


def load_nse200_indicator_frames(
    raw_dir: Optional[Path] = None,
    cfg: Optional[Ema200MacdConfig] = None,
) -> Dict[str, pd.DataFrame]:
    """Loads all NSE 200 raw CSVs and computes causal indicators cleanly in memory."""
    cfg = cfg or load_config()
    src_dir = raw_dir or RAW_DATA_DIR
    raw_files = sorted(glob.glob(str(src_dir / "*_data.csv")))
    if not raw_files:
        raise FileNotFoundError(f"No raw CSV files found in {src_dir}")

    frames: Dict[str, pd.DataFrame] = {}
    for fpath in raw_files:
        sym = Path(fpath).name.replace("_data.csv", "").upper().strip()
        try:
            df = pd.read_csv(
                fpath,
                usecols=lambda c: c in {"Date", "date", "Open", "High", "Low", "Close", "Adj Close", "Volume"},
            )
            ind = compute_ema200_macd_indicators(df, sym, cfg)
            if not ind.empty:
                frames[sym] = ind
        except Exception as exc:
            logger.warning(f"[EMA200_MACD] Skipping {fpath}: {exc}")

    if not frames:
        raise RuntimeError("No valid NSE 200 stock frames loaded.")
    return frames


def run_ema200_macd_backtest(
    stock_frames: Dict[str, pd.DataFrame],
    lookback_days: Optional[int] = 252,
    cfg: Optional[Ema200MacdConfig] = None,
    horizon_key: str = "1y",
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Runs a strictly zero-lookahead daily-bar portfolio simulation across NSE 200.

    - Signals evaluate at bar `t` Close (`entrySignal`) and fill strictly at bar `t + 1` Open.
    - Stop Level = `close[t] - stopMult * atrVal[t]` fixed upon signal bar `t`.
    - Priority 1 exit: intraday `Low <= stopLevel` -> fill at `min(Open, stopLevel)` (`ATR_STOP`).
    - Priority 2 exit: `crossDown` at bar `k` Close -> fill at bar `k + 1` Open (`MACD_CROSS_DOWN`).
    - Max concurrent positions = `cfg.max_concurrent_positions` (`10`), `10%` equity per trade,
      `0.30%` round-trip NSE CNC cost.
    """
    cfg = cfg or load_config()
    if not stock_frames:
        return {"summary": {}, "trades": [], "equity_curve": [], "leaderboard": [], "open_positions": []}

    all_dates = sorted({d for df in stock_frames.values() for d in df["date"].tolist()})
    if not all_dates:
        return {"summary": {}, "trades": [], "equity_curve": [], "leaderboard": [], "open_positions": []}

    if lookback_days is not None and lookback_days > 0 and len(all_dates) > lookback_days:
        window_dates = all_dates[-lookback_days:]
    else:
        window_dates = all_dates

    start_date = window_dates[0]
    end_date = window_dates[-1]

    # Measure minimum warmup bars available prior to `start_date` for full-dataset stocks
    warmup_counts = [
        int((df["date"] < start_date).sum())
        for df in stock_frames.values()
        if int((df["date"] >= start_date).sum()) > 0
    ]
    min_warmup_prior = min(warmup_counts) if warmup_counts else 0
    median_warmup_prior = int(np.median(warmup_counts)) if warmup_counts else 0

    # Index rows per date cleanly into fast lookup maps
    date_bar_lookup: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for sym, df in stock_frames.items():
        sub = df[(df["date"] >= start_date) & (df["date"] <= end_date)]
        if sub.empty:
            continue
        for row in sub.to_dict("records"):
            d_str = row["date"]
            if d_str not in date_bar_lookup:
                date_bar_lookup[d_str] = {}
            date_bar_lookup[d_str][sym] = row

    slot_weight = float(cfg.position_alloc_pct) / 100.0
    cost_frac = float(cfg.cost_pct) / 100.0
    init_cap = float(cfg.initial_capital)

    realized_net_eq = init_cap
    realized_gross_eq = init_cap
    peak_net_pct = 0.0
    peak_gross_pct = 0.0
    max_dd_pct = 0.0
    gross_max_dd_pct = 0.0

    open_positions: Dict[str, Dict[str, Any]] = {}
    pending_entries: Dict[str, Dict[str, Any]] = {}
    closed_trades: List[Dict[str, Any]] = []
    equity_curve: List[Dict[str, Any]] = []
    last_known_close: Dict[str, float] = {}
    skipped_slot_full = 0

    def _record_exit(sym: str, pos: Dict[str, Any], exit_date: str, exit_price: float, exit_z_reason: str, exit_bars: int) -> None:
        nonlocal realized_net_eq, realized_gross_eq
        entry_px = float(pos["entry_price"])
        gross_ret = (float(exit_price) / entry_px) - 1.0
        net_ret = gross_ret - cost_frac

        realized_gross_eq += float(pos["allocated_gross_capital"]) * gross_ret
        realized_net_eq += float(pos["allocated_net_capital"]) * net_ret

        closed_trades.append({
            "symbol": sym,
            "signal_date": pos["signal_date"],
            "entry_date": pos["entry_date"],
            "exit_date": exit_date,
            "entry_price": round(entry_px, 2),
            "stop_level": round(float(pos["stop_level"]), 2),
            "exit_price": round(float(exit_price), 2),
            "hold_days": int(exit_bars),
            "exit_reason": exit_z_reason,
            "gross_pnl_pct": round(gross_ret * 100.0, 2),
            "net_pnl_pct": round(net_ret * 100.0, 2),
            "portfolio_contrib_pct": round(float(pos["weight_at_entry"]) * net_ret * 100.0, 3),
            "atr_signal": round(float(pos["atr_signal"]), 2),
            "ema200_signal": round(float(pos["ema200_signal"]), 2),
        })

    for d_str in window_dates:
        day_bars = date_bar_lookup.get(d_str, {})
        for sym, row in day_bars.items():
            last_known_close[sym] = float(row["Close"])

        # Step 1: Execute pending MACD_CROSS_DOWN / TIME_EXIT orders queued at t-1 Close -> Open[t]
        for sym in list(open_positions.keys()):
            pos = open_positions[sym]
            bar = day_bars.get(sym)
            if bar is None:
                continue
            pend_exit = pos.get("pending_exit_reason")
            if pend_exit:
                open_px = float(bar["Open"])
                stop_lvl = float(pos["stop_level"])
                pos["bars_held"] += 1
                if open_px <= stop_lvl:
                    _record_exit(sym, pos, d_str, open_px, "ATR_STOP", pos["bars_held"])
                else:
                    _record_exit(sym, pos, d_str, open_px, pend_exit, pos["bars_held"])
                del open_positions[sym]

        # Step 2: Check intraday Hard ATR Stop-Loss on existing active positions
        for sym in list(open_positions.keys()):
            pos = open_positions[sym]
            bar = day_bars.get(sym)
            if bar is None:
                continue
            pos["bars_held"] += 1
            stop_lvl = float(pos["stop_level"])
            if float(bar["Low"]) <= stop_lvl:
                fill_px = min(float(bar["Open"]), stop_lvl)
                _record_exit(sym, pos, d_str, fill_px, "ATR_STOP", pos["bars_held"])
                del open_positions[sym]

        # Step 3: Execute pending long entries queued at t-1 Close -> Open[t]
        if pending_entries:
            candidates = []
            for sym, sig in pending_entries.items():
                if sym in open_positions:
                    continue
                bar = day_bars.get(sym)
                if bar is None:
                    continue
                candidates.append((float(sig["prev_20d_turnover"]), sym, sig, bar))
            # Deterministic causal sort: highest trailing 20D rupee turnover first
            candidates.sort(key=lambda item: (-item[0], item[1]))
            pending_entries.clear()

            for _, sym, sig, bar in candidates:
                if len(open_positions) >= int(cfg.max_concurrent_positions):
                    skipped_slot_full += 1
                    continue
                entry_open = float(bar["Open"])
                stop_lvl = float(sig["stop_level"])
                alloc_net_cap = realized_net_eq * slot_weight
                alloc_gross_cap = realized_gross_eq * slot_weight
                pos = {
                    "symbol": sym,
                    "signal_date": sig["signal_date"],
                    "entry_date": d_str,
                    "entry_price": entry_open,
                    "stop_level": stop_lvl,
                    "atr_signal": float(sig["atr_signal"]),
                    "ema200_signal": float(sig["ema200_signal"]),
                    "allocated_net_capital": alloc_net_cap,
                    "allocated_gross_capital": alloc_gross_cap,
                    "weight_at_entry": slot_weight,
                    "bars_held": 1,
                    "pending_exit_reason": None,
                }
                # Check if stop level triggers intraday on entry bar itself (gap/wick below stop)
                if float(bar["Low"]) <= stop_lvl:
                    fill_px = min(entry_open, stop_lvl)
                    _record_exit(sym, pos, d_str, fill_px, "ATR_STOP", 1)
                else:
                    open_positions[sym] = pos

        # Step 4: Mark-to-market daily portfolio equity curve at bar Close[t]
        unreal_net = 0.0
        unreal_gross = 0.0
        for sym, pos in open_positions.items():
            cur_c = float(day_bars[sym]["Close"]) if sym in day_bars else float(last_known_close.get(sym, pos["entry_price"]))
            u_gross = (cur_c / float(pos["entry_price"])) - 1.0
            u_net = u_gross - cost_frac
            unreal_gross += float(pos["allocated_gross_capital"]) * u_gross
            unreal_net += float(pos["allocated_net_capital"]) * u_net

        cur_net_eq = realized_net_eq + unreal_net
        cur_gross_eq = realized_gross_eq + unreal_gross
        net_pct = ((cur_net_eq / init_cap) - 1.0) * 100.0
        gross_pct = ((cur_gross_eq / init_cap) - 1.0) * 100.0

        peak_net_pct = max(peak_net_pct, net_pct)
        peak_gross_pct = max(peak_gross_pct, gross_pct)
        dd_net = ((1.0 + net_pct / 100.0) / (1.0 + peak_net_pct / 100.0) - 1.0) * 100.0
        dd_gross = ((1.0 + gross_pct / 100.0) / (1.0 + peak_gross_pct / 100.0) - 1.0) * 100.0
        max_dd_pct = min(max_dd_pct, dd_net)
        gross_max_dd_pct = min(gross_max_dd_pct, dd_gross)

        equity_curve.append({
            "time": d_str,
            "equity_pct": round(net_pct, 2),
            "gross_equity_pct": round(gross_pct, 2),
            "drawdown_pct": round(dd_net, 2),
            "open_positions": len(open_positions),
        })

        # Step 5: Evaluate bar Close signals for next-bar Open execution (never on end_date for new queue execution unless no more bars)
        for sym, pos in open_positions.items():
            bar = day_bars.get(sym)
            if bar is None:
                continue
            if bool(bar["crossDown"]):
                pos["pending_exit_reason"] = "MACD_CROSS_DOWN"
            elif bool(cfg.useTime) and int(pos["bars_held"]) >= int(cfg.maxBars):
                pos["pending_exit_reason"] = "TIME_EXIT"

        for sym, bar in day_bars.items():
            if sym in open_positions:
                continue
            if (
                bool(bar["warmup_ok"])
                and bool(bar["inTrend"])
                and bool(bar["crossUp"])
                and bool(bar["belowZero"])
            ):
                pending_entries[sym] = {
                    "signal_date": d_str,
                    "stop_level": float(bar["stopCandidate"]),
                    "atr_signal": float(bar["atrVal"]),
                    "ema200_signal": float(bar["trendEma"]),
                    "prev_20d_turnover": float(bar["prev_20d_turnover"]),
                }

    # Aggregate statistics from closed trades + MTM equity curve
    total_trades = len(closed_trades)
    net_rets = [float(t["net_pnl_pct"]) for t in closed_trades]
    gross_rets = [float(t["gross_pnl_pct"]) for t in closed_trades]

    net_wins = sum(1 for r in net_rets if r > 0.0)
    net_losses = total_trades - net_wins
    gross_wins = sum(1 for r in gross_rets if r > 0.0)

    win_rate_pct = (net_wins / total_trades * 100.0) if total_trades else 0.0
    gross_win_rate_pct = (gross_wins / total_trades * 100.0) if total_trades else 0.0

    pos_net_sum = sum(r for r in net_rets if r > 0.0)
    neg_net_sum = abs(sum(r for r in net_rets if r <= 0.0))
    profit_factor = (pos_net_sum / neg_net_sum) if neg_net_sum > 1e-9 else (99.0 if pos_net_sum > 0 else 0.0)

    pos_gross_sum = sum(r for r in gross_rets if r > 0.0)
    neg_gross_sum = abs(sum(r for r in gross_rets if r <= 0.0))
    gross_profit_factor = (pos_gross_sum / neg_gross_sum) if neg_gross_sum > 1e-9 else (99.0 if pos_gross_sum > 0 else 0.0)

    final_net_ret = equity_curve[-1]["equity_pct"] if equity_curve else 0.0
    final_gross_ret = equity_curve[-1]["gross_equity_pct"] if equity_curve else 0.0
    avg_hold = float(np.mean([t["hold_days"] for t in closed_trades])) if closed_trades else 0.0
    avg_net_trade = float(np.mean(net_rets)) if closed_trades else 0.0

    # Exit reason breakdown (ATR_STOP vs MACD_CROSS_DOWN + TIME_EXIT if enabled)
    reason_counts: Dict[str, int] = {}
    for t in closed_trades:
        r = str(t["exit_reason"])
        reason_counts[r] = reason_counts.get(r, 0) + 1
    exit_breakdown: Dict[str, Dict[str, Any]] = {}
    base_reasons = ["ATR_STOP", "MACD_CROSS_DOWN"]
    if cfg.useTime or "TIME_EXIT" in reason_counts:
        base_reasons.append("TIME_EXIT")
    for rk in base_reasons:
        cnt = reason_counts.get(rk, 0)
        exit_breakdown[rk] = {
            "count": cnt,
            "pct": round((cnt / total_trades * 100.0) if total_trades else 0.0, 2),
        }

    # Per-stock leaderboard (sorted by cumulative net return)
    by_sym: Dict[str, List[Dict[str, Any]]] = {}
    for t in closed_trades:
        by_sym.setdefault(t["symbol"], []).append(t)
    leaderboard: List[Dict[str, Any]] = []
    for sym, tlist in by_sym.items():
        n_t = len(tlist)
        w_t = sum(1 for x in tlist if x["net_pnl_pct"] > 0.0)
        cum_net = sum(x["net_pnl_pct"] for x in tlist)
        pos_s = sum(x["net_pnl_pct"] for x in tlist if x["net_pnl_pct"] > 0.0)
        neg_s = abs(sum(x["net_pnl_pct"] for x in tlist if x["net_pnl_pct"] <= 0.0))
        pf_s = (pos_s / neg_s) if neg_s > 1e-9 else (99.0 if pos_s > 0 else 0.0)
        leaderboard.append({
            "symbol": sym,
            "trades": n_t,
            "wins": w_t,
            "win_rate_pct": round(w_t / n_t * 100.0, 2),
            "profit_factor": round(min(99.0, pf_s), 2),
            "avg_net_pnl_pct": round(cum_net / n_t, 2),
            "cum_net_pnl_pct": round(cum_net, 2),
            "avg_hold_days": round(float(np.mean([x["hold_days"] for x in tlist])), 1),
        })
    leaderboard.sort(key=lambda r: (-r["cum_net_pnl_pct"], -r["win_rate_pct"], r["symbol"]))

    # Serialize currently open positions at end_date
    active_open_list = []
    for sym, pos in sorted(open_positions.items()):
        cur_c = float(last_known_close.get(sym, pos["entry_price"]))
        unr_net_pct = ((cur_c / float(pos["entry_price"])) - 1.0 - cost_frac) * 100.0
        active_open_list.append({
            "symbol": sym,
            "signal_date": pos["signal_date"],
            "entry_date": pos["entry_date"],
            "entry_price": round(float(pos["entry_price"]), 2),
            "current_price": round(cur_c, 2),
            "stop_level": round(float(pos["stop_level"]), 2),
            "bars_held": int(pos["bars_held"]),
            "unrealized_net_pct": round(unr_net_pct, 2),
        })

    # Annualized CAGR and Sharpe from daily equity returns
    ann_ret_pct = 0.0
    sharpe = 0.0
    if len(equity_curve) > 1:
        n_days = len(equity_curve)
        final_mult = max(0.01, 1.0 + final_net_ret / 100.0)
        ann_ret_pct = (final_mult ** (252.0 / n_days) - 1.0) * 100.0
        eq_vals = np.array([1.0 + p["equity_pct"] / 100.0 for p in equity_curve], dtype=float)
        d_rets = np.diff(eq_vals) / eq_vals[:-1]
        sd = float(np.std(d_rets, ddof=1)) if len(d_rets) > 1 else 0.0
        if sd > 1e-12:
            sharpe = float(np.mean(d_rets) / sd * np.sqrt(252.0))

    summary = {
        "strategy_id": "ema200_macd",
        "strategy_name": "EMA200 MACD",
        "horizon": horizon_key,
        "horizon_label": HORIZON_LABELS.get(horizon_key, horizon_key),
        "start_date": start_date,
        "end_date": end_date,
        "trading_days": len(window_dates),
        "stocks_count": len(stock_frames),
        "min_warmup_bars_before_window": int(min_warmup_prior),
        "median_warmup_bars_before_window": int(median_warmup_prior),
        "warmup_verified": bool(min_warmup_prior >= cfg.trendLen),
        "cost_pct_applied": float(cfg.cost_pct),
        "position_alloc_pct": float(cfg.position_alloc_pct),
        "max_concurrent_positions": int(cfg.max_concurrent_positions),
        "net_return_pct": round(final_net_ret, 2),
        "gross_return_pct": round(final_gross_ret, 2),
        "cagr_pct": round(ann_ret_pct, 2),
        "sharpe_ratio": round(sharpe, 2),
        "win_rate_pct": round(win_rate_pct, 2),
        "gross_win_rate_pct": round(gross_win_rate_pct, 2),
        "profit_factor": round(min(99.0, profit_factor), 2),
        "gross_profit_factor": round(min(99.0, gross_profit_factor), 2),
        "max_drawdown_pct": round(abs(max_dd_pct), 2),
        "gross_max_drawdown_pct": round(abs(gross_max_dd_pct), 2),
        "total_trades": total_trades,
        "net_wins": net_wins,
        "net_losses": net_losses,
        "avg_hold_days": round(avg_hold, 2),
        "avg_net_trade_pct": round(avg_net_trade, 3),
        "open_positions_count": len(active_open_list),
        "skipped_slot_full": int(skipped_slot_full),
        "exit_breakdown": exit_breakdown,
    }

    payload = {
        "status": "SUCCESS",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": asdict(cfg),
        "summary": summary,
        "equity_curve": equity_curve,
        "leaderboard": leaderboard[:40],
        "trades": list(reversed(closed_trades)),
        "open_positions": active_open_list,
    }
    if save_path is not None:
        _write_json(save_path, payload)
    return payload


def generate_live_setups(
    stock_frames: Dict[str, pd.DataFrame],
    cfg: Optional[Ema200MacdConfig] = None,
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Scans the latest trading bar `T` across NSE 200 for EMA200 MACD signals:
      - `triggered_setups`: Long entries firing on `T` Close (to execute on `T + 1` Open)
      - `armed_watchlist`: Stocks above EMA200 with rising MACD histogram below zero cross
    """
    cfg = cfg or load_config()
    latest_dates = [str(df["date"].iloc[-1]) for df in stock_frames.values() if not df.empty]
    latest_date = max(latest_dates) if latest_dates else ""

    alloc_inr = float(cfg.reference_portfolio_inr) * (float(cfg.position_alloc_pct) / 100.0)
    triggered: List[Dict[str, Any]] = []
    armed: List[Dict[str, Any]] = []

    for sym, df in sorted(stock_frames.items()):
        if len(df) < 3:
            continue
        row = df.iloc[-1]
        prev = df.iloc[-2]
        if str(row["date"]) != latest_date:
            continue
        if not bool(row["warmup_ok"]):
            continue

        close_px = float(row["Close"])
        ema200 = float(row["trendEma"])
        macd_v = float(row["macdLine"])
        sig_v = float(row["sigLine"])
        hist_v = float(row["histLine"])
        prev_hist = float(prev["histLine"])
        atr_v = float(row["atrVal"])
        stop_lvl = max(0.01, close_px - float(cfg.stopMult) * atr_v)
        qty = max(1, int(math.floor(alloc_inr / close_px))) if close_px > 0 else 0
        risk_pct = ((close_px - stop_lvl) / close_px * 100.0) if close_px > 0 else 0.0
        above_ema_pct = ((close_px / ema200) - 1.0) * 100.0 if ema200 > 0 else 0.0

        if bool(row["inTrend"]) and bool(row["crossUp"]) and bool(row["belowZero"]):
            triggered.append({
                "symbol": sym,
                "signal_date": latest_date,
                "close_price": round(close_px, 2),
                "entry_trigger": f"Next Open (~₹{close_px:,.2f})",
                "stop_level": round(stop_lvl, 2),
                "qty": qty,
                "alloc_pct": float(cfg.position_alloc_pct),
                "risk_pct": round(risk_pct, 2),
                "atr_14": round(atr_v, 2),
                "ema_200": round(ema200, 2),
                "above_ema_pct": round(above_ema_pct, 2),
                "macd_line": round(macd_v, 3),
                "signal_line": round(sig_v, 3),
                "status": "TRIGGERED_BUY_NEXT_OPEN",
            })
        elif bool(row["inTrend"]) and (macd_v <= sig_v) and (hist_v > prev_hist):
            gap_pct = abs(sig_v - macd_v) / close_px * 100.0 if close_px > 0 else 99.0
            armed.append({
                "symbol": sym,
                "signal_date": latest_date,
                "close_price": round(close_px, 2),
                "entry_trigger": f"On MACD Cross (>₹{close_px:,.2f})",
                "stop_level": round(stop_lvl, 2),
                "qty": qty,
                "risk_pct": round(risk_pct, 2),
                "atr_14": round(atr_v, 2),
                "ema_200": round(ema200, 2),
                "above_ema_pct": round(above_ema_pct, 2),
                "macd_line": round(macd_v, 3),
                "signal_line": round(sig_v, 3),
                "cross_gap_pct": round(gap_pct, 4),
                "status": "ARMED_APPROACHING_CROSS",
            })

    triggered.sort(key=lambda r: (-r["above_ema_pct"], r["symbol"]))
    armed.sort(key=lambda r: (r["cross_gap_pct"], r["symbol"]))

    payload = {
        "status": "SUCCESS",
        "strategy_id": "ema200_macd",
        "latest_date": latest_date,
        "evaluated_stocks": len(stock_frames),
        "reference_portfolio_inr": float(cfg.reference_portfolio_inr),
        "alloc_per_trade_inr": round(alloc_inr, 2),
        "triggered_count": len(triggered),
        "triggered_setups": triggered,
        "armed_count": len(armed),
        "armed_watchlist": armed[:25],
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if save_path is not None:
        _write_json(save_path, payload)
    return payload


def run_all_ema200_macd_backtests(
    raw_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Runs 1Y, 3Y, and 5Y NSE 200 backtests + latest live signals and stores all artifacts inside `strategies/ema200_macd/data/`."""
    out_dir = _ensure_data_dir(output_dir)
    cfg = load_config()
    frames = load_nse200_indicator_frames(raw_dir=raw_dir, cfg=cfg)

    horizons_summary: Dict[str, Any] = {}
    results_by_h: Dict[str, Any] = {}
    for h_key, days in HORIZON_TRADING_DAYS.items():
        bt = run_ema200_macd_backtest(
            frames,
            lookback_days=days,
            cfg=cfg,
            horizon_key=h_key,
            save_path=out_dir / f"backtest_{h_key}.json",
        )
        results_by_h[h_key] = bt
        horizons_summary[h_key] = bt["summary"]

    live = generate_live_setups(frames, cfg=cfg, save_path=out_dir / "live_setups.json")
    live["open_positions"] = results_by_h.get("1y", {}).get("open_positions", [])
    _write_json(out_dir / "live_setups.json", live)

    summary_payload = {
        "status": "SUCCESS",
        "strategy_id": "ema200_macd",
        "strategy_name": "EMA200 MACD",
        "pine_title": "Trend Filter + MACD Cross Template",
        "strategy_folder": "strategies/ema200_macd/",
        "source_script": "strategies/ema200_macd/200-period_EMA.txt",
        "config_file": "strategies/ema200_macd/config.json",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": asdict(cfg),
        "horizons": horizons_summary,
    }
    _write_json(out_dir / "summary.json", summary_payload)
    return summary_payload


def get_ema200_macd_summary() -> Dict[str, Any]:
    return _read_json(SUMMARY_PATH, default={}) or {}


def get_ema200_macd_live_setups() -> Dict[str, Any]:
    return _read_json(LIVE_SETUPS_PATH, default={}) or {}


def get_ema200_macd_backtest(horizon: str = "1y") -> Dict[str, Any]:
    h = str(horizon or "1y").strip().lower()
    if h not in HORIZON_TRADING_DAYS:
        h = "1y"
    return _read_json(STRATEGY_DATA_DIR / f"backtest_{h}.json", default={}) or {}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out = run_all_ema200_macd_backtests()
    for hk, s in out["horizons"].items():
        print(
            f"EMA200 MACD | {hk.upper()}: Net {s['net_return_pct']:+.2f}% "
            f"(Gross {s['gross_return_pct']:+.2f}% | {s['total_trades']} tr | "
            f"WR {s['win_rate_pct']:.2f}% | PF {s['profit_factor']:.2f} | "
            f"MaxDD -{s['max_drawdown_pct']:.2f}% | AvgHold {s['avg_hold_days']:.1f}d | "
            f"WarmupMin {s['min_warmup_bars_before_window']}d)"
        )
    live = get_ema200_macd_live_setups()
    print(
        f"Live Date: {live.get('latest_date')} | Triggered Buy Next Open: {live.get('triggered_count')} | "
        f"Armed Watchlist: {live.get('armed_count')} | Open Positions: {len(live.get('open_positions', []))}"
    )
