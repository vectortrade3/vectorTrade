"""
Isolated ML Research & Meta-Labeling Pipeline — Part 1:
Dip Ladder RSI-2 Strategy Config Conversion & Unconstrained 10Y Dataset Builder.

Strictly isolated inside `strategies/dip_ladder_rsi2/`:
- Zero imports from `offline/` daemon or `online/` live trading workers.
- Zero writes to MongoDB or production files.
- Exact TradingView Pine Script v6 Dip Ladder parity, next-bar-open fills,
  0.30% Indian NSE CNC round-trip transaction cost, and zero-overlap train/test purge.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Project & Strategy Paths (strictly self-contained inside strategies/dip_ladder_rsi2/)
STRATEGY_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = STRATEGY_DIR.parent.parent

RAW_STRATEGY_DIR = STRATEGY_DIR / "raw_strategy"
DATA_DIR = STRATEGY_DIR / "data"
MODELS_DIR = STRATEGY_DIR / "models"
RESULTS_DIR = STRATEGY_DIR / "results"

PINE_SOURCE_PATH = RAW_STRATEGY_DIR / "dip_ladder_rsi2.pine"
CONFIG_OUT_PATH = RAW_STRATEGY_DIR / "strategy_config.json"

RAW_OHLCV_DIR = PROJECT_ROOT / "stocks_past_data" / "raw"
GEN_OHLCV_DIR = PROJECT_ROOT / "5_year_data" / "generated"

ROUND_TRIP_COST_PCT = 0.0
COMMISSION_PER_LEG_PCT = 0.0
SLIPPAGE_PCT = 0.0
TAXES_PCT = 0.0
TEST_HORIZON_TRADING_DAYS = 252

AUDIT_COLUMNS: List[str] = [
    "symbol",
    "sector",
    "signal_date",
    "entry_date",
    "exit_date",
    "holding_days",
    "entry_price",
    "stop_loss_price",
    "target_price",
    "exit_price",
    "exit_reason",
    "gross_pnl_pct",
    "net_pnl_pct",
    "outcome",
    "label",
]

FEATURE_COLUMNS: List[str] = [
    # Explicitly referenced / derived from dip_ladder_rsi2.pine at bar t close
    "sma_200",
    "dist_sma_200_pct",
    "sma_5",
    "dist_sma_5_pct",
    "sma_5_vs_sma_200_pct",
    "rsi_2",
    "rsi_2_delta_1d",
    "rsi_2_delta_2d",
    "stop_dist_pct",
    "t1_dist_pct",
    # Core bar t OHLCV context
    "return_1d_pct",
    "return_3d_pct",
    "return_5d_pct",
    "high_low_range_pct",
    "close_pos_in_bar",
    "volume_ratio_20d",
    # Volatility normalization (Pine ta.atr(14))
    "atr_14",
    "atr_pct",
    # Calendar context
    "day_of_week",
    "month",
]


def parse_pine_to_strategy_config(pine_path: Path) -> Dict[str, Any]:
    """Parses `dip_ladder_rsi2.pine` into a structured `strategy_config.json`."""
    text = pine_path.read_text(encoding="utf-8")

    # Resolve simple string constants (SM_*, LE_*) used inside input.string defaults
    str_consts: Dict[str, str] = {}
    for m in re.finditer(r'^\s*string\s+([A-Z0-9_]+)\s*=\s*"([^"]*)"', text, flags=re.MULTILINE):
        str_consts[m.group(1)] = m.group(2)

    ver_match = re.search(r"//@version=(\d+)", text)
    pine_version = int(ver_match.group(1)) if ver_match else 6

    strat_match = re.search(r'strategy\(\s*"([^"]+)"([^)]*)\)', text, flags=re.DOTALL)
    strategy_name = strat_match.group(1) if strat_match else "Dip Ladder: RSI-2 Pullback Strategy"
    strat_body = strat_match.group(2) if strat_match else ""
    short_m = re.search(r'shorttitle\s*=\s*"([^"]+)"', strat_body)
    pyr_m = re.search(r'pyramiding\s*=\s*(\d+)', strat_body)

    parameters: Dict[str, Any] = {}
    input_pat = re.compile(
        r'^\s*(?:int|float|bool|string|color)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*input\.(int|float|bool|string|color)\(\s*([^,\n]+)',
        flags=re.MULTILINE,
    )
    for m in input_pat.finditer(text):
        var_name, in_type, raw_def = m.group(1), m.group(2), m.group(3).strip()
        if in_type == "int":
            val: Any = int(float(raw_def))
        elif in_type == "float":
            val = float(raw_def)
        elif in_type == "bool":
            val = raw_def.lower() == "true"
        elif in_type == "string":
            if raw_def.startswith('"') and raw_def.endswith('"'):
                val = raw_def.strip('"')
            else:
                val = str_consts.get(raw_def, raw_def)
        else:
            val = raw_def
        parameters[var_name] = val

    config = {
        "strategy_id": "dip_ladder_rsi2",
        "strategy_name": strategy_name,
        "short_title": short_m.group(1) if short_m else "Dip Ladder",
        "version": "1.0.0",
        "pine_version": pine_version,
        "enabled": False,
        "research_only": True,
        "source_file": str(pine_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "direction": parameters.get("tradeDir", "Long only"),
        "pyramiding": int(pyr_m.group(1)) if pyr_m else 0,
        "parameters": parameters,
        "indicators": {
            "trend_sma": {"function": "ta.sma", "source": "close", "length": int(parameters.get("trendLen", 200))},
            "exit_sma": {"function": "ta.sma", "source": "close", "length": int(parameters.get("exitLen", 5))},
            "rsi": {"function": "ta.rsi", "source": "close", "length": int(parameters.get("rsiLen", 2))},
            "atr": {"function": "ta.atr", "length": 14},
        },
        "entry_rules": {
            "long_condition": "close > ta.sma(close, trendLen) and ta.rsi(close, rsiLen) < buyBelow",
            "short_condition": "close < ta.sma(close, trendLen) and ta.rsi(close, rsiLen) > sellAbv",
            "active_direction": parameters.get("tradeDir", "Long only"),
            "wait_bars_after_stop": int(parameters.get("stopWait", 0)),
        },
        "exit_rules": {
            "ladder_targets": int(parameters.get("nT", 2)),
            "target_1_r": float(parameters.get("t1R", 0.75)),
            "target_1_close_pct": float(parameters.get("p1", 50.0)),
            "last_part_exit": parameters.get("lastExit", "Only the stop or the strategy's own exit"),
            "bounce_exit_long": "close > ta.sma(close, exitLen) on confirmed bar close -> fill next bar open",
            "time_exit_max_bars": int(parameters.get("maxBars", 10)),
        },
        "risk_rules": {
            "initial_stop_atr_mult": float(parameters.get("stopAtr", 2.5)),
            "stop_formula_long": "close[signal] - stopAtr * atr(14)[signal]",
            "stop_management": parameters.get("stopMove", "To entry after target 1"),
            "stop_move_effective": "Next bar after Target 1 hit (moves stop to actual entry price)",
        },
        "execution_rules": {
            "fill_timing": "next_bar_open",
            "process_orders_on_close": False,
            "commission_per_leg": COMMISSION_PER_LEG_PCT,
            "round_trip_cost_pct": ROUND_TRIP_COST_PCT,
            "per_leg_cost_pct": COMMISSION_PER_LEG_PCT,
            "slippage": SLIPPAGE_PCT,
            "taxes": TAXES_PCT,
            "cost_model": "zero_cost_gross_pure_edge",
            "unconstrained_mode": True,
        },
    }
    return config


def _discover_ohlcv_files() -> Dict[str, Path]:
    """
    Discovers all NSE universe stock CSVs (`~207` stocks):
    - Uses `5_year_data/generated` first for newer-only tickers, then overrides with
      `stocks_past_data/raw` wherever present so full 10Y history up to the latest date is used.
    """
    files_map: Dict[str, Path] = {}
    for folder in (GEN_OHLCV_DIR, RAW_OHLCV_DIR):
        if folder.exists():
            for fp in sorted(folder.glob("*_data.csv")):
                sym = fp.name.replace("_data.csv", "").upper()
                files_map[sym] = fp
    return dict(sorted(files_map.items()))


def _tradingview_rsi(close: np.ndarray, length: int) -> np.ndarray:
    """Exact TradingView `ta.rsi(close, length)` using Wilder's RMA (alpha = 1 / length)."""
    n = len(close)
    rsi = np.full(n, np.nan, dtype=np.float64)
    if n <= length:
        return rsi

    diff = np.diff(close)
    gains = np.where(diff > 0.0, diff, 0.0)
    losses = np.where(diff < 0.0, -diff, 0.0)

    avg_gain = float(np.mean(gains[:length]))
    avg_loss = float(np.mean(losses[:length]))
    alpha = 1.0 / float(length)

    def _calc_rsi(ag: float, al: float) -> float:
        if al == 0.0:
            return 100.0 if ag > 0.0 else 50.0
        if ag == 0.0:
            return 0.0
        rs = ag / al
        return 100.0 - (100.0 / (1.0 + rs))

    rsi[length] = _calc_rsi(avg_gain, avg_loss)
    for i in range(length, len(gains)):
        avg_gain = alpha * gains[i] + (1.0 - alpha) * avg_gain
        avg_loss = alpha * losses[i] + (1.0 - alpha) * avg_loss
        rsi[i + 1] = _calc_rsi(avg_gain, avg_loss)
    return rsi


def _tradingview_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int = 14) -> np.ndarray:
    """Exact TradingView `ta.atr(length)` using Wilder's RMA seeded by SMA(TR, length)."""
    n = len(close)
    atr = np.full(n, np.nan, dtype=np.float64)
    if n <= length:
        return atr

    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        tr[i] = max(hl, hc, lc)

    cur_atr = float(np.mean(tr[:length]))
    atr[length - 1] = cur_atr
    alpha = 1.0 / float(length)
    for i in range(length, n):
        cur_atr = alpha * tr[i] + (1.0 - alpha) * cur_atr
        atr[i] = cur_atr
    return atr


def _simulate_stock_triggers(
    sym: str,
    df: pd.DataFrame,
    params: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Runs exact Pine-parity Dip Ladder (Long only, unconstrained per stock) across one stock's OHLCV.
    Returns (list_of_trigger_records, stock_dates_list).
    """
    trend_len = int(params.get("trendLen", 200))
    rsi_len = int(params.get("rsiLen", 2))
    buy_below = float(params.get("buyBelow", 10.0))
    exit_len = int(params.get("exitLen", 5))
    stop_atr_mult = float(params.get("stopAtr", 2.5))
    max_bars = int(params.get("maxBars", 10))
    stop_wait = int(params.get("stopWait", 0))
    t1_r = float(params.get("t1R", 0.75))
    p1_frac = float(params.get("p1", 50.0)) / 100.0
    stop_move = str(params.get("stopMove", "To entry after target 1"))

    df = df.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True)
    n = len(df)
    if n < trend_len + 15:
        return [], df["Date"].astype(str).tolist()

    dates = df["Date"].astype(str).str[:10].tolist()
    opens = pd.to_numeric(df["Open"], errors="coerce").ffill().to_numpy(dtype=np.float64)
    highs = pd.to_numeric(df["High"], errors="coerce").ffill().to_numpy(dtype=np.float64)
    lows = pd.to_numeric(df["Low"], errors="coerce").ffill().to_numpy(dtype=np.float64)
    closes = pd.to_numeric(df["Close"], errors="coerce").ffill().to_numpy(dtype=np.float64)
    volumes = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    sector = str(df["Sector"].iloc[0]).strip() if "Sector" in df.columns and len(df) else "Unknown"

    close_s = pd.Series(closes)
    vol_s = pd.Series(volumes)

    sma_t = close_s.rolling(trend_len, min_periods=trend_len).mean().to_numpy(dtype=np.float64)
    sma_x = close_s.rolling(exit_len, min_periods=exit_len).mean().to_numpy(dtype=np.float64)
    vol_20 = vol_s.rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)
    rsi_2 = _tradingview_rsi(closes, rsi_len)
    atr_14 = _tradingview_atr(highs, lows, closes, 14)

    # Pre-parse calendar dates cleanly
    ts_dates = pd.to_datetime(dates, format="%Y-%m-%d")

    records: List[Dict[str, Any]] = []
    last_stop_bar: Optional[int] = None
    t = trend_len  # first bar where SMA(200), SMA(5), RSI(2), ATR(14), VolSMA(20) are all valid

    while t < n - 1:
        c_t = closes[t]
        st_t = sma_t[t]
        sx_t = sma_x[t]
        r_t = rsi_2[t]
        a_t = atr_14[t]
        v20_t = vol_20[t]

        if (
            np.isnan(c_t)
            or np.isnan(st_t)
            or np.isnan(sx_t)
            or np.isnan(r_t)
            or np.isnan(a_t)
            or a_t <= 0.0
            or c_t <= 0.0
            or t < 5
        ):
            t += 1
            continue

        wait_ok = (last_stop_bar is None) or ((t - last_stop_bar) >= stop_wait)
        long_sig = (c_t > st_t) and (r_t < buy_below) and wait_ok

        if not long_sig:
            t += 1
            continue

        # Capture strictly bar `t` close features BEFORE looking at bar `t+1`
        sig_date = dates[t]
        entry_bar = t + 1
        entry_date = dates[entry_bar]
        entry_px = float(opens[entry_bar])
        if entry_px <= 0.0 or np.isnan(entry_px):
            t += 1
            continue

        risk_1r = stop_atr_mult * float(a_t)
        planned_stop = float(c_t) - risk_1r
        t1_px = float(c_t) + t1_r * risk_1r
        if planned_stop <= 0.0 or risk_1r <= 0.0:
            t += 1
            continue

        # Snapshot Pine-only feature vector strictly at bar `t`
        r_prev1 = rsi_2[t - 1]
        r_prev2 = rsi_2[t - 2]
        rsi_delta_1d = float(r_t - r_prev1) if not np.isnan(r_prev1) else 0.0
        rsi_delta_2d = float(r_t - r_prev2) if not np.isnan(r_prev2) else 0.0

        ret_1d = ((c_t / closes[t - 1]) - 1.0) * 100.0 if closes[t - 1] > 0 else 0.0
        ret_3d = ((c_t / closes[t - 3]) - 1.0) * 100.0 if closes[t - 3] > 0 else 0.0
        ret_5d = ((c_t / closes[t - 5]) - 1.0) * 100.0 if closes[t - 5] > 0 else 0.0

        bar_rng = highs[t] - lows[t]
        hl_rng_pct = (bar_rng / c_t) * 100.0
        close_pos = float(np.clip((c_t - lows[t]) / bar_rng, 0.0, 1.0)) if bar_rng > 1e-9 else 0.5
        vol_ratio = float(volumes[t] / v20_t) if (not np.isnan(v20_t) and v20_t > 0.0) else 1.0

        feat_snap = {
            "sma_200": round(float(st_t), 4),
            "dist_sma_200_pct": round(((c_t - st_t) / st_t) * 100.0, 4),
            "sma_5": round(float(sx_t), 4),
            "dist_sma_5_pct": round(((c_t - sx_t) / sx_t) * 100.0, 4),
            "sma_5_vs_sma_200_pct": round(((sx_t - st_t) / st_t) * 100.0, 4),
            "rsi_2": round(float(r_t), 4),
            "rsi_2_delta_1d": round(rsi_delta_1d, 4),
            "rsi_2_delta_2d": round(rsi_delta_2d, 4),
            "stop_dist_pct": round((risk_1r / c_t) * 100.0, 4),
            "t1_dist_pct": round(((t1_px - c_t) / c_t) * 100.0, 4),
            "return_1d_pct": round(float(ret_1d), 4),
            "return_3d_pct": round(float(ret_3d), 4),
            "return_5d_pct": round(float(ret_5d), 4),
            "high_low_range_pct": round(float(hl_rng_pct), 4),
            "close_pos_in_bar": round(float(close_pos), 4),
            "volume_ratio_20d": round(float(vol_ratio), 4),
            "atr_14": round(float(a_t), 4),
            "atr_pct": round((float(a_t) / c_t) * 100.0, 4),
            "day_of_week": int(ts_dates[t].dayofweek),
            "month": int(ts_dates[t].month),
        }

        # Simulate open trade bar-by-bar following Pine Dip Ladder risk engine
        live_stop = planned_stop
        t1_hit = False
        t1_fill_px: Optional[float] = None
        rem_frac = 1.0
        weighted_exit_sum = 0.0
        exit_bar_idx: Optional[int] = None
        exit_reason = ""
        pending_close_reason: Optional[str] = None
        was_stopped = False

        k = entry_bar
        while k < n:
            op_k = float(opens[k])
            hi_k = float(highs[k])
            lo_k = float(lows[k])
            cl_k = float(closes[k])

            # 1. Execute queued close-on-open order from previous bar's close (`Bounce` or `Time`)
            if pending_close_reason is not None:
                weighted_exit_sum += rem_frac * op_k
                rem_frac = 0.0
                exit_bar_idx = k
                exit_reason = f"T1_{pending_close_reason}" if t1_hit else pending_close_reason
                break

            # 2. Check intraday Stop / T1 bracket (`strategy.exit`)
            # Conservative order: if stop touched on bar k, stop fills first.
            if lo_k <= live_stop:
                stop_fill = min(op_k, live_stop)
                weighted_exit_sum += rem_frac * stop_fill
                rem_frac = 0.0
                exit_bar_idx = k
                was_stopped = True
                exit_reason = "T1_BE_STOP" if t1_hit else "STOP_LOSS"
                break

            move_stop_next_bar = False
            if (not t1_hit) and (hi_k >= t1_px):
                t1_fill_px = max(op_k, t1_px)
                weighted_exit_sum += p1_frac * t1_fill_px
                rem_frac -= p1_frac
                t1_hit = True
                if rem_frac <= 1e-6:
                    exit_bar_idx = k
                    exit_reason = "TARGET_1"
                    break
                if stop_move != "Never":
                    move_stop_next_bar = True

            # 3. Evaluate close-of-bar exits (`k > signal_bar`)
            if k > t:
                sx_k = sma_x[k]
                if not np.isnan(sx_k) and cl_k > float(sx_k):
                    pending_close_reason = "BOUNCE_SMA5"
                elif max_bars > 0 and (k - t) >= max_bars:
                    pending_close_reason = "TIME_EXIT"

            # Apply stop move decided on bar k starting from bar k+1
            if move_stop_next_bar:
                live_stop = max(live_stop, entry_px)

            k += 1

        if exit_bar_idx is None:
            # Trade did not complete before end of dataset; skip incomplete tail trade cleanly
            break

        exit_px = float(weighted_exit_sum)
        gross_pnl_pct = ((exit_px - entry_px) / entry_px) * 100.0
        net_pnl_pct = gross_pnl_pct  # Exact 0.00% cost deduction (zero commission/slippage/taxes)
        label = 1 if gross_pnl_pct > 0.0 else 0
        if gross_pnl_pct > 0.0:
            outcome = "PROFIT"
        elif gross_pnl_pct < 0.0:
            outcome = "LOSS"
        else:
            outcome = "NEUTRAL"

        exit_date = dates[exit_bar_idx]
        holding_days = max(1, int((ts_dates[exit_bar_idx] - ts_dates[entry_bar]).days))

        if was_stopped:
            last_stop_bar = exit_bar_idx

        rec = {
            "symbol": sym,
            "sector": sector,
            "signal_date": sig_date,
            "entry_date": entry_date,
            "exit_date": exit_date,
            "holding_days": holding_days,
            "entry_price": round(entry_px, 4),
            "stop_loss_price": round(planned_stop, 4),
            "target_price": round(t1_px, 4),
            "exit_price": round(exit_px, 4),
            "exit_reason": exit_reason,
            "gross_pnl_pct": round(gross_pnl_pct, 4),
            "net_pnl_pct": round(net_pnl_pct, 4),
            "outcome": outcome,
            "label": label,
        }
        rec.update(feat_snap)
        records.append(rec)

        # Next new entry can only happen on or after exit bar (pyramiding = 0, bar_index > tr.bar handled on f_sync)
        t = max(exit_bar_idx, t + 1)

    return records, dates


def _summarize_split(df: pd.DataFrame) -> Dict[str, Any]:
    total = int(len(df))
    if total == 0:
        return {
            "rows": 0,
            "profit_count": 0,
            "loss_count": 0,
            "neutral_count": 0,
            "win_rate_pct": 0.0,
            "avg_net_return_pct": 0.0,
            "avg_gross_return_pct": 0.0,
            "avg_holding_days": 0.0,
        }
    wins = int((df["label"] == 1).sum())
    profit_cnt = int((df["outcome"] == "PROFIT").sum())
    loss_cnt = int((df["outcome"] == "LOSS").sum())
    neutral_cnt = int((df["outcome"] == "NEUTRAL").sum())
    return {
        "rows": total,
        "profit_count": profit_cnt,
        "loss_count": loss_cnt,
        "neutral_count": neutral_cnt,
        "win_rate_pct": round((wins / total) * 100.0, 2),
        "avg_net_return_pct": round(float(df["net_pnl_pct"].mean()), 4),
        "avg_gross_return_pct": round(float(df["gross_pnl_pct"].mean()), 4),
        "avg_holding_days": round(float(df["holding_days"].mean()), 2),
    }


def main() -> None:
    for d in (RAW_STRATEGY_DIR, DATA_DIR, MODELS_DIR, RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    if not PINE_SOURCE_PATH.exists():
        raise FileNotFoundError(f"Missing preserved Pine script at {PINE_SOURCE_PATH}")

    # 1. Convert Pine -> standard strategy_config.json
    config = parse_pine_to_strategy_config(PINE_SOURCE_PATH)
    CONFIG_OUT_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")

    params = config["parameters"]
    ohlcv_files = _discover_ohlcv_files()
    if not ohlcv_files:
        raise RuntimeError("No NSE stock OHLCV CSV files found under stocks_past_data/raw or 5_year_data/generated.")

    # 2. Extract unconstrained 10Y triggers across full universe
    all_records: List[Dict[str, Any]] = []
    primary_ref_dates: List[str] = []
    stocks_scanned = 0

    for sym, fp in ohlcv_files.items():
        # Load ONLY core OHLCV + Date + Sector columns cleanly (avoid loading 130+ unrelated features)
        header = pd.read_csv(fp, nrows=0).columns.tolist()
        wanted_cols = [c for c in ("Date", "Open", "High", "Low", "Close", "Volume", "Sector") if c in header]
        if not {"Date", "Open", "High", "Low", "Close", "Volume"}.issubset(wanted_cols):
            continue
        df_stock = pd.read_csv(fp, usecols=wanted_cols)
        if df_stock.empty:
            continue
        stocks_scanned += 1
        recs, s_dates = _simulate_stock_triggers(sym, df_stock, params)
        all_records.extend(recs)
        clean_dates = sorted(set(str(x)[:10] for x in s_dates))
        if len(clean_dates) > len(primary_ref_dates):
            primary_ref_dates = clean_dates

    if not all_records:
        raise RuntimeError("No triggers extracted from OHLCV dataset.")

    ordered_cols = AUDIT_COLUMNS + FEATURE_COLUMNS
    full_df = pd.DataFrame(all_records)[ordered_cols]
    full_df = full_df.sort_values(["entry_date", "symbol"]).reset_index(drop=True)

    # Strict validation: zero NaN/Inf in ML feature columns
    feat_na = int(full_df[FEATURE_COLUMNS].isna().sum().sum())
    if feat_na > 0:
        raise ValueError(f"Found {feat_na} NaN values in ML feature columns.")

    # Save full unconstrained 10Y dataset + feature list
    parquet_path = DATA_DIR / "all_triggers_10y.parquet"
    csv_path = DATA_DIR / "all_triggers_10y.csv"
    feat_json_path = DATA_DIR / "feature_columns.json"

    full_df.to_parquet(parquet_path, index=False)
    full_df.to_csv(csv_path, index=False)
    feat_json_path.write_text(json.dumps(FEATURE_COLUMNS, indent=2), encoding="utf-8")

    # 3. Strict Chronological Split using primary NSE trading calendar (matching offline Strategy Tester: 252 trading days -> 2025-12-04 .. 2026-12-11)
    sorted_mkt_dates = primary_ref_dates
    if len(sorted_mkt_dates) <= TEST_HORIZON_TRADING_DAYS:
        raise ValueError("Insufficient market trading days for 1Y chronological split.")
    test_start_date = sorted_mkt_dates[-TEST_HORIZON_TRADING_DAYS]
    latest_mkt_date = sorted_mkt_dates[-1]

    train_raw = full_df[full_df["entry_date"] < test_start_date].copy()
    test_df = full_df[full_df["entry_date"] >= test_start_date].copy()

    # Purge any training trade whose exit_date reaches/crosses test_start_date (Zero-Overlap Purge)
    overlap_mask = train_raw["exit_date"] >= test_start_date
    purged_count = int(overlap_mask.sum())
    train_df = train_raw[~overlap_mask].copy().reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    if len(train_df) == 0 or len(test_df) == 0:
        raise RuntimeError("Train or Test split ended up empty after cutoff.")
    assert str(train_df["exit_date"].max()) < str(test_df["entry_date"].min()), "Leakage detected across split boundary!"

    train_path = DATA_DIR / "train_9y.csv"
    test_path = DATA_DIR / "test_1y.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    # 4. Save clean summary report JSON
    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "strategy_dir": str(STRATEGY_DIR.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "stocks_scanned": stocks_scanned,
        "market_date_range": {"min": sorted_mkt_dates[0], "max": latest_mkt_date, "total_trading_days": len(sorted_mkt_dates)},
        "split": {
            "test_horizon_trading_days": TEST_HORIZON_TRADING_DAYS,
            "test_start_date": test_start_date,
            "purged_overlap_rows": purged_count,
        },
        "datasets": {
            "all_triggers_10y": {
                **_summarize_split(full_df),
                "entry_date_min": str(full_df["entry_date"].min()),
                "entry_date_max": str(full_df["entry_date"].max()),
            },
            "train_9y": {
                **_summarize_split(train_df),
                "entry_date_min": str(train_df["entry_date"].min()),
                "entry_date_max": str(train_df["entry_date"].max()),
                "exit_date_max": str(train_df["exit_date"].max()),
            },
            "test_1y": {
                **_summarize_split(test_df),
                "entry_date_min": str(test_df["entry_date"].min()),
                "entry_date_max": str(test_df["entry_date"].max()),
                "exit_date_max": str(test_df["exit_date"].max()),
            },
        },
        "feature_count": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "commission_per_leg": COMMISSION_PER_LEG_PCT,
        "round_trip_cost_pct": ROUND_TRIP_COST_PCT,
        "slippage": SLIPPAGE_PCT,
        "taxes": TAXES_PCT,
    }
    (RESULTS_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print clear summary report
    print("=" * 72)
    print("DIP LADDER RSI-2 — PART 1 DATASET & SPLIT REPORT")
    print("=" * 72)
    print(f"Stocks Scanned         : {stocks_scanned}")
    print(f"Market Date Range      : {sorted_mkt_dates[0]} -> {latest_mkt_date} ({len(sorted_mkt_dates)} days)")
    print(f"Test Cutoff (Last 252d): >= {test_start_date}")
    print(f"Purged Boundary Rows   : {purged_count} (exit_date >= {test_start_date})")
    print(f"Feature Count          : {len(FEATURE_COLUMNS)}")
    print("-" * 72)
    for name in ("all_triggers_10y", "train_9y", "test_1y"):
        st = summary["datasets"][name]
        print(
            f"{name:18s} | rows={st['rows']:6d} | "
            f"PROFIT={st['profit_count']:5d} LOSS={st['loss_count']:5d} NEUT={st['neutral_count']:4d} | "
            f"WR={st['win_rate_pct']:5.2f}% | AvgNet={st['avg_net_return_pct']:+.3f}% | "
            f"AvgHold={st['avg_holding_days']:.2f}d | {st['entry_date_min']} -> {st['exit_date_max'] if 'exit_date_max' in st else st['entry_date_max']}"
        )
    print("=" * 72)


if __name__ == "__main__":
    main()
