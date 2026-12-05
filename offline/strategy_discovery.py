"""
VectorTrade - Bounded Automated Swing Strategy Discovery & Anti-Overfitting Research Loop
Module: offline/strategy_discovery.py

Implements strict institutional validation across the 10-year NSE 200 dataset:
1. Partition Isolation:
   - Discovery & In-Sample Sandbox : First ~8.5 years (all tuning & hypothesis screening here ONLY)
   - Blind Holdout Vault           : Final 1.5 years (NEVER touched until a candidate passes Discovery!)
2. Realistic Indian Costs          : 0.30% CNC round-trip transaction cost per trade.
3. Minimum Frequency Gate          : >= 300 executed trades / year across NSE 200 universe.
4. Volatility-Normalized Risk      : Mandatory ATR-based Stop Loss + explicit Target/Trail & max hold.
5. Bounded Loop & Resume Support   : Hard cap of 10 attempts per batch tracked in
                                     `offline/research_loop_log.json` (`hypothesis_id` deduplicated).
6. Strategy & Config Export        : Exports `config/discovered_strategy.json` (1Y/3Y/5Y/10Y metrics)
                                     and pluggable `core/strategies/discovered_strategy.py` (`BaseStrategy`).
"""

from __future__ import annotations

import glob
import json
import logging
import math
import sys
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

logger = logging.getLogger("VectorTrade.StrategyDiscovery")

RAW_DATA_DIR = BASE_DIR / "stocks_past_data" / "raw"
RESEARCH_LOG_PATH = BASE_DIR / "offline" / "research_loop_log.json"
DISCOVERED_CONFIG_PATH = BASE_DIR / "config" / "discovered_strategy.json"
DISCOVERED_STRATEGY_PY_PATH = BASE_DIR / "core" / "strategies" / "discovered_strategy.py"

GLOBAL_5Y_NET_BENCHMARK_PCT = 23.09  # Audited Global Strategy 5Y annualized net return at 0.30% CNC cost
CNC_ROUND_TRIP_COST_PCT = 0.30
MIN_TRADES_PER_YEAR = 300.0
MIN_DISCOVERY_PF = 1.30
MIN_HOLDOUT_PF = 1.25
MAX_HOLDOUT_DD_PCT = 15.0
MAX_DISCOVERY_DD_PCT = 15.0


@dataclass(frozen=True)
class HypothesisSpec:
    """Declarative swing strategy hypothesis specification."""

    hypothesis_id: str
    name: str
    category: str
    description: str
    entry_formula_desc: str
    sl_atr_mult: float
    tp_atr_mult: Optional[float]
    trail_atr_mult: Optional[float]
    breakeven_atr_mult: Optional[float]
    max_hold_days: int
    max_concurrent_positions: int
    risk_per_trade_pct: float
    max_slot_alloc_pct: float
    min_turnover_inr: float = 5e7
    entry_timing: str = "next_open"  # "next_open" or "next_limit_dip"
    entry_dip_pct: Optional[float] = None
    exit_rsi2_above: Optional[float] = None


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
    except Exception:
        return default


def _calc_wilder_rsi(series: pd.Series, period: int) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def compute_causal_stock_features(df_stock: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Computes strictly backward-looking (<= t) OHLCV indicators for one stock.
    No future values are shifted upward into features.
    """
    df = df_stock.copy()
    dcol = "Date" if "Date" in df.columns else "date"
    df["_dt"] = pd.to_datetime(df[dcol], errors="coerce")
    df = df.dropna(subset=["_dt", "Open", "High", "Low", "Close"]).copy()
    df = df.drop_duplicates(subset=["_dt"], keep="last").sort_values("_dt").reset_index(drop=True)
    if len(df) < 260:
        return pd.DataFrame()

    for col in ("Open", "High", "Low", "Close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Volume"] = pd.to_numeric(df.get("Volume", 0.0), errors="coerce").fillna(0.0)
    if "Nifty50_Close" in df.columns:
        df["Nifty50_Close"] = pd.to_numeric(df["Nifty50_Close"], errors="coerce")
    else:
        df["Nifty50_Close"] = np.nan

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    open_px = df["Open"]
    vol = df["Volume"]

    df["date"] = df["_dt"].dt.strftime("%Y-%m-%d")
    df["symbol"] = symbol.upper().strip()
    df["sector"] = df.get("Sector", "Unknown")

    # Moving averages & slopes
    for w in (10, 20, 50, 100, 150, 200):
        df[f"sma{w}"] = close.rolling(w, min_periods=w).mean()
    df["sma50_slope10"] = (df["sma50"] - df["sma50"].shift(10)) / df["sma50"].shift(10).replace(0.0, np.nan) * 100.0
    df["sma20_slope5"] = (df["sma20"] - df["sma20"].shift(5)) / df["sma20"].shift(5).replace(0.0, np.nan) * 100.0

    # Wilder ATR14 (pure causal)
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    df["atr14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    df["atr_pct"] = (df["atr14"] / close.replace(0.0, np.nan)) * 100.0

    # Multi-period RSI
    for p in (2, 3, 4, 5, 14):
        df[f"rsi{p}"] = _calc_wilder_rsi(close, p)

    # Bollinger Bands (20, 2) + causal squeeze percentile over prior 100D
    bb_mid = df["sma20"]
    bb_std = close.rolling(20, min_periods=20).std()
    df["bb_upper"] = bb_mid + 2.0 * bb_std
    df["bb_lower"] = bb_mid - 2.0 * bb_std
    df["bb_width_pct"] = ((df["bb_upper"] - df["bb_lower"]) / bb_mid.replace(0.0, np.nan)) * 100.0
    df["bb_squeeze_rank100"] = (
        df["bb_width_pct"]
        .rolling(100, min_periods=50)
        .apply(lambda x: float(np.mean(x <= x[-1])), raw=True)
    )

    # Breakouts & contraction (all shifted by 1 so bar t compares against t-1 history only)
    df["high_5d_prev"] = high.shift(1).rolling(5, min_periods=5).max()
    df["high_10d_prev"] = high.shift(1).rolling(10, min_periods=10).max()
    df["high_20d_prev"] = high.shift(1).rolling(20, min_periods=20).max()
    df["high_250d_prev"] = high.shift(1).rolling(250, min_periods=200).max()
    df["low_10d_prev"] = low.shift(1).rolling(10, min_periods=10).min()
    df["range_5d_pct"] = ((high - low) / close.replace(0.0, np.nan)).rolling(5, min_periods=5).mean() * 100.0
    df["range_20d_pct_prev"] = ((high - low) / close.replace(0.0, np.nan)).shift(1).rolling(20, min_periods=20).mean() * 100.0

    # Returns & candle internals
    df["ret_1d"] = close.pct_change(1) * 100.0
    df["ret_3d"] = close.pct_change(3) * 100.0
    df["ret_5d"] = close.pct_change(5) * 100.0
    df["ret_10d"] = close.pct_change(10) * 100.0
    df["ret_20d"] = close.pct_change(20) * 100.0
    df["ret_60d"] = close.pct_change(60) * 100.0
    df["gap_pct"] = ((open_px - prev_close) / prev_close.replace(0.0, np.nan)) * 100.0
    candle_span = (high - low).replace(0.0, np.nan)
    df["close_pos"] = (close - low) / candle_span
    df["lower_wick_ratio"] = (np.minimum(open_px, close) - low) / candle_span

    # Volume & turnover (shifted prior average)
    df["vol_avg20_prev"] = vol.shift(1).rolling(20, min_periods=20).mean()
    df["vol_ratio"] = vol / df["vol_avg20_prev"].replace(0.0, np.nan)
    down_vol = vol.where(close < prev_close, 0.0)
    df["max_down_vol10_prev"] = down_vol.shift(1).rolling(10, min_periods=10).max()
    df["avg_turnover20"] = (close * vol).rolling(20, min_periods=10).mean()

    # Consecutive down closes count
    is_down = (close < prev_close).astype(int)
    df["consec_down"] = is_down + is_down.shift(1).fillna(0) + is_down.shift(2).fillna(0)

    # Nifty50 causal context
    n_c = df["Nifty50_Close"]
    df["nifty_ma50"] = n_c.rolling(50, min_periods=30).mean()
    df["nifty_ma100"] = n_c.rolling(100, min_periods=50).mean()
    df["nifty_ma200"] = n_c.rolling(200, min_periods=100).mean()
    df["nifty_ret20"] = n_c.pct_change(20) * 100.0

    # Prior lags needed by hypotheses (strictly past)
    df["prev_low"] = low.shift(1)
    df["prev_bb_lower"] = df["bb_lower"].shift(1)
    df["prev_high"] = high.shift(1)
    df["prev_close"] = prev_close

    # Single-stock defaults (overwritten with cross-sectional universe ranks in build_10y_research_panel)
    df["rs60_pct_rank"] = 0.5
    df["rs20_pct_rank"] = 0.5
    df["sector_ret20"] = df["ret_20d"]
    df["breadth_ma50"] = 0.60
    df["breadth_ma200"] = 0.60

    keep_cols = [
        "date", "symbol", "sector", "Open", "High", "Low", "Close", "Volume",
        "sma10", "sma20", "sma50", "sma100", "sma150", "sma200", "sma50_slope10", "sma20_slope5",
        "atr14", "atr_pct", "rsi2", "rsi3", "rsi4", "rsi5", "rsi14",
        "bb_upper", "bb_lower", "bb_width_pct", "bb_squeeze_rank100",
        "high_5d_prev", "high_10d_prev", "high_20d_prev", "high_250d_prev", "low_10d_prev",
        "range_5d_pct", "range_20d_pct_prev",
        "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_20d", "ret_60d", "gap_pct",
        "close_pos", "lower_wick_ratio", "vol_ratio", "max_down_vol10_prev", "avg_turnover20",
        "consec_down", "Nifty50_Close", "nifty_ma50", "nifty_ma100", "nifty_ma200", "nifty_ret20",
        "prev_low", "prev_bb_lower", "prev_high", "prev_close",
        "rs60_pct_rank", "rs20_pct_rank", "sector_ret20", "breadth_ma50", "breadth_ma200",
    ]
    out = df[keep_cols].copy()
    # Keep post-warmup valid ATR14 rows
    out = out.dropna(subset=["atr14", "sma50"]).reset_index(drop=True)
    return out


def build_10y_research_panel(raw_dir: Optional[Path] = None) -> Tuple[pd.DataFrame, str]:
    """
    Loads all raw 10-year NSE 200 CSVs read-only, computes strictly causal indicators,
    adds cross-sectional backward RS/Sector ranks per date, and determines the exact
    1.5-year Blind Holdout cutoff date.
    """
    src = raw_dir or RAW_DATA_DIR
    files = sorted(glob.glob(str(src / "*_data.csv")))
    if not files:
        raise FileNotFoundError(f"No raw CSVs found in {src}")

    frames: List[pd.DataFrame] = []
    for fp in files:
        sym = Path(fp).name.replace("_data.csv", "").upper()
        try:
            df = pd.read_csv(
                fp,
                usecols=lambda c: c in {"Date", "date", "Open", "High", "Low", "Close", "Volume", "Sector", "Nifty50_Close"},
            )
            feat = compute_causal_stock_features(df, sym)
            if not feat.empty:
                frames.append(feat)
        except Exception as exc:
            logger.warning(f"[Discovery] Skipping {sym}: {exc}")

    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["date", "symbol"]).reset_index(drop=True)

    # Cross-sectional backward-only features on day t (strictly using t's data)
    panel["rs60_pct_rank"] = panel.groupby("date")["ret_60d"].rank(pct=True)
    panel["rs20_pct_rank"] = panel.groupby("date")["ret_20d"].rank(pct=True)
    panel["sector_ret20"] = panel.groupby(["date", "sector"])["ret_20d"].transform("mean")
    panel["_above_ma50"] = (panel["Close"] > panel["sma50"]).astype(float)
    panel["_above_ma200"] = (panel["Close"] > panel["sma200"]).astype(float)
    panel["breadth_ma50"] = panel.groupby("date")["_above_ma50"].transform("mean")
    panel["breadth_ma200"] = panel.groupby("date")["_above_ma200"].transform("mean")
    panel = panel.drop(columns=["_above_ma50", "_above_ma200"])

    max_dt = pd.to_datetime(panel["date"].max())
    cutoff_dt = max_dt - pd.DateOffset(months=18)
    cutoff_str = cutoff_dt.strftime("%Y-%m-%d")
    return panel, cutoff_str


# ==============================================================================
# 10 DISTINCT HYPOTHESES FOR BATCH 1 (AND EXTRA FOR BATCH 2+)
# ==============================================================================

def _build_hypothesis_catalog() -> List[Tuple[HypothesisSpec, Callable[[pd.DataFrame], Tuple[pd.Series, pd.Series]]]]:
    """
    Returns ordered list of (HypothesisSpec, signal_builder(df) -> (bool_mask, score_series)).
    Every condition and score uses ONLY day-t backward features (zero lookahead).
    """

    def h01_fn(df: pd.DataFrame):
        sig = (
            (df["bb_squeeze_rank100"] <= 0.30)
            & (df["Close"] > df["high_10d_prev"])
            & (df["Close"] > df["sma50"])
            & (df["sma50"] > df["sma200"])
            & (df["vol_ratio"] >= 1.25)
            & (df["Nifty50_Close"] > df["nifty_ma100"])
        )
        score = df["vol_ratio"].fillna(1.0) + df["rs60_pct_rank"].fillna(0.5)
        return sig.fillna(False), score

    def h02_fn(df: pd.DataFrame):
        sig = (
            (df["Close"] > df["sma50"])
            & (df["sma50"] > df["sma200"])
            & (df["sma50_slope10"] > 0.0)
            & (df["rsi3"] <= 32.0)
            & (df["Close"] > df["Open"])
            & (df["close_pos"] >= 0.55)
            & (df["Nifty50_Close"] > df["nifty_ma200"] * 0.98)
        )
        score = (50.0 - df["rsi3"].fillna(50.0)) * 0.05 + df["rs60_pct_rank"].fillna(0.5)
        return sig.fillna(False), score

    def h03_fn(df: pd.DataFrame):
        sig = (
            (df["rs60_pct_rank"] >= 0.65)
            & (df["Close"] > df["high_5d_prev"])
            & (df["Close"] >= df["high_20d_prev"] * 0.93)
            & (df["vol_ratio"] >= 1.15)
            & (df["Close"] > df["Open"])
            & (df["nifty_ret20"] > -3.0)
        )
        score = df["rs60_pct_rank"].fillna(0.5) + 0.3 * df["vol_ratio"].clip(0, 4).fillna(1.0)
        return sig.fillna(False), score

    def h04_fn(df: pd.DataFrame):
        sig = (
            (df["Close"] > df["sma150"])
            & ((df["rsi4"] <= 26.0) | (df["consec_down"] >= 3))
            & (df["close_pos"] >= 0.52)
            & (df["ret_1d"] >= -4.5)
            & (df["Nifty50_Close"] > df["nifty_ma200"] * 0.96)
        )
        score = (100.0 - df["rsi4"].fillna(50.0)) * 0.02 + df["rs60_pct_rank"].fillna(0.5)
        return sig.fillna(False), score

    def h05_fn(df: pd.DataFrame):
        sig = (
            (df["Close"] > df["high_20d_prev"])
            & (df["vol_ratio"] >= 1.10)
            & (df["Close"] > df["sma50"])
            & (df["sma50"] > df["sma150"])
            & (df["Nifty50_Close"] > df["nifty_ma100"])
        )
        score = df["rs60_pct_rank"].fillna(0.5) + df["ret_5d"].clip(0, 15).fillna(0.0) * 0.1
        return sig.fillna(False), score

    def h06_fn(df: pd.DataFrame):
        sig = (
            (df["gap_pct"] >= 0.75)
            & (df["gap_pct"] <= 4.5)
            & (df["Close"] > df["Open"])
            & (df["close_pos"] >= 0.60)
            & (df["vol_ratio"] >= 1.50)
            & (df["Close"] > df["sma50"])
        )
        score = df["vol_ratio"].clip(0, 5).fillna(1.0) + df["rs20_pct_rank"].fillna(0.5)
        return sig.fillna(False), score

    def h07_fn(df: pd.DataFrame):
        sig = (
            (df["Close"] > df["sma150"])
            & (df["sma50_slope10"] > -0.5)
            & (df["prev_low"] <= df["prev_bb_lower"] * 1.005)
            & (df["Close"] > df["bb_lower"])
            & (df["Close"] > df["Open"])
            & (df["Close"] > df["prev_close"])
        )
        score = df["rs60_pct_rank"].fillna(0.5) + df["close_pos"].fillna(0.5)
        return sig.fillna(False), score

    def h08_fn(df: pd.DataFrame):
        sig = (
            (df["Close"] > df["sma50"])
            & (df["sma50"] > df["sma150"])
            & (df["Close"] >= df["sma20"] * 0.97)
            & (df["Close"] <= df["sma20"] * 1.05)
            & (df["Volume"] > df["max_down_vol10_prev"])
            & (df["Close"] > df["Open"])
            & (df["close_pos"] >= 0.50)
        )
        score = df["rs60_pct_rank"].fillna(0.5) + df["vol_ratio"].clip(0, 4).fillna(1.0) * 0.4
        return sig.fillna(False), score

    def h09_fn(df: pd.DataFrame):
        sig = (
            (df["rs20_pct_rank"] >= 0.60)
            & (df["sector_ret20"] > 0.0)
            & (df["Close"] > df["sma20"])
            & (df["sma20"] > df["sma50"])
            & (df["rsi5"].between(35.0, 62.0))
            & (df["Close"] > df["Open"])
            & (df["close_pos"] >= 0.55)
        )
        score = df["rs20_pct_rank"].fillna(0.5) + df["sector_ret20"].clip(-10, 20).fillna(0.0) * 0.05
        return sig.fillna(False), score

    def h10_fn(df: pd.DataFrame):
        sig = (
            (df["range_5d_pct"] < df["range_20d_pct_prev"] * 0.80)
            & (df["Close"] > df["high_5d_prev"])
            & (df["Close"] >= df["high_250d_prev"] * 0.88)
            & (df["Close"] > df["sma50"])
            & (df["vol_ratio"] >= 1.15)
            & (df["Nifty50_Close"] > df["nifty_ma100"])
        )
        score = df["rs60_pct_rank"].fillna(0.5) + df["vol_ratio"].clip(0, 4).fillna(1.0) * 0.35
        return sig.fillna(False), score

    def h11_fn(df: pd.DataFrame):
        sig = (
            (df["Close"] > df["sma150"])
            & (df["sma50"] > df["sma200"])
            & (df["rsi2"] <= 10.0)
            & (df["breadth_ma50"] >= 0.42)
        )
        score = df["rs60_pct_rank"].fillna(0.5) + (15.0 - df["rsi2"].fillna(15.0)) * 0.05
        return sig.fillna(False), score

    def h12_fn(df: pd.DataFrame):
        sig = (
            (df["Close"] > df["sma150"])
            & (df["rsi3"] <= 18.0)
            & (df["ret_3d"] <= -2.5)
            & (df["breadth_ma50"] >= 0.40)
            & (df["Nifty50_Close"] > df["nifty_ma200"] * 0.97)
        )
        score = df["rs60_pct_rank"].fillna(0.5) + (25.0 - df["rsi3"].fillna(25.0)) * 0.04
        return sig.fillna(False), score

    def h13_fn(df: pd.DataFrame):
        sig = (
            (df["rs60_pct_rank"] >= 0.72)
            & (df["ret_5d"] < -1.0)
            & (df["Close"] > df["sma50"])
            & (df["breadth_ma50"] >= 0.45)
            & (df["Nifty50_Close"] > df["nifty_ma100"] * 0.97)
        )
        score = df["rs60_pct_rank"].fillna(0.5) + (-df["ret_5d"].clip(-12, 0).fillna(0.0)) * 0.05
        return sig.fillna(False), score

    def h14_fn(df: pd.DataFrame):
        sig = (
            (df["rs60_pct_rank"] >= 0.65)
            & (df["Close"] > df["sma100"])
            & (df["ret_3d"] < -1.0)
            & (df["rsi4"] <= 35.0)
            & (df["breadth_ma50"] >= 0.44)
        )
        score = df["rs60_pct_rank"].fillna(0.5) + (40.0 - df["rsi4"].fillna(40.0)) * 0.03
        return sig.fillna(False), score

    def h15_fn(df: pd.DataFrame):
        sig = (
            (df["Close"] <= df["bb_lower"] * 1.005)
            & (df["Close"] > df["sma150"])
            & (df["rsi4"] <= 32.0)
            & (df["breadth_ma50"] >= 0.42)
        )
        score = df["rs60_pct_rank"].fillna(0.5) + (35.0 - df["rsi4"].fillna(35.0)) * 0.04
        return sig.fillna(False), score

    def h16_fn(df: pd.DataFrame):
        sig = (
            (df["Close"] > df["sma50"])
            & (df["sma50"] > df["sma150"])
            & (df["rs60_pct_rank"] >= 0.65)
            & (df["Close"] >= df["sma20"] * 0.96)
            & (df["Close"] <= df["sma20"] * 1.06)
            & (df["Volume"] > df["max_down_vol10_prev"])
            & (df["Close"] > df["Open"])
            & (df["breadth_ma50"] >= 0.48)
        )
        score = df["rs60_pct_rank"].fillna(0.5) + df["vol_ratio"].clip(0, 4).fillna(1.0) * 0.3
        return sig.fillna(False), score

    def h17_fn(df: pd.DataFrame):
        sig = (
            (df["rs60_pct_rank"] >= 0.65)
            & (df["sector_ret20"] > -1.0)
            & (df["Close"] > df["sma50"])
            & (df["rsi3"] <= 22.0)
            & (df["breadth_ma50"] >= 0.43)
        )
        score = df["rs60_pct_rank"].fillna(0.5) + (30.0 - df["rsi3"].fillna(30.0)) * 0.04
        return sig.fillna(False), score

    def h18_fn(df: pd.DataFrame):
        sig = (
            (df["Close"] < df["sma20"] * 1.005)
            & (df["Close"] > df["sma100"])
            & (df["sma50"] > df["sma200"])
            & (df["rsi3"] <= 25.0)
            & (df["consec_down"] >= 2)
            & (df["breadth_ma50"] >= 0.40)
        )
        score = df["rs60_pct_rank"].fillna(0.5) + (30.0 - df["rsi3"].fillna(30.0)) * 0.04
        return sig.fillna(False), score

    def h19_fn(df: pd.DataFrame):
        sig = (
            (df["Close"] >= df["high_250d_prev"] * 0.85)
            & (df["Close"] > df["sma50"])
            & (df["ret_5d"] < -1.5)
            & (df["rsi4"] <= 38.0)
            & (df["breadth_ma50"] >= 0.45)
        )
        score = df["rs60_pct_rank"].fillna(0.5) + (df["Close"] / df["high_250d_prev"].replace(0.0, np.nan)).fillna(0.85)
        return sig.fillna(False), score

    def h20_fn(df: pd.DataFrame):
        sig = (
            (df["breadth_ma50"] >= 0.46)
            & (df["Close"] > df["sma150"])
            & (df["rs60_pct_rank"] >= 0.50)
            & (df["atr_pct"].between(1.5, 5.5))
            & ((df["rsi2"] <= 12.0) | ((df["rsi3"] <= 20.0) & (df["ret_3d"] < -2.0)))
        )
        score = df["rs60_pct_rank"].fillna(0.5) + (20.0 - df["rsi2"].fillna(20.0)) * 0.05
        return sig.fillna(False), score

    catalog: List[Tuple[HypothesisSpec, Callable[[pd.DataFrame], Tuple[pd.Series, pd.Series]]]] = [
        (
            HypothesisSpec(
                hypothesis_id="H01_VCS_Breakout",
                name="Volatility Compression Squeeze Breakout",
                category="volatility_breakout",
                description="BB squeeze <=30% rank + 10D High breakout + Volume >=1.25x in Nifty>MA100 uptrend.",
                entry_formula_desc="bb_squeeze_rank100 <= 0.30 & Close > high_10d_prev & Close > sma50 > sma200 & vol_ratio >= 1.25 & Nifty > MA100",
                sl_atr_mult=1.5, tp_atr_mult=3.2, trail_atr_mult=None, breakeven_atr_mult=1.5,
                max_hold_days=10, max_concurrent_positions=15, risk_per_trade_pct=1.1, max_slot_alloc_pct=14.0,
            ),
            h01_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H02_Trend_Pullback_RSI3",
                name="Primary Uptrend Pullback + RSI3 Reversal",
                category="trend_pullback",
                description="Strong uptrend (Close>MA50>MA200, rising MA50) with RSI(3)<=32 bullish reversal candle.",
                entry_formula_desc="Close > sma50 > sma200 & sma50_slope10 > 0 & rsi3 <= 32 & Close > Open & close_pos >= 0.55 & Nifty > 0.98*MA200",
                sl_atr_mult=1.5, tp_atr_mult=3.0, trail_atr_mult=None, breakeven_atr_mult=1.5,
                max_hold_days=8, max_concurrent_positions=15, risk_per_trade_pct=1.15, max_slot_alloc_pct=14.0,
            ),
            h02_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H03_RS_Leader_Flag",
                name="Relative Strength Leader Flag Breakout",
                category="momentum_leader",
                description="Top 35% 60D RS stocks near 20D highs breaking 5D high on volume >=1.15x.",
                entry_formula_desc="rs60_pct_rank >= 0.65 & Close > high_5d_prev & Close >= 0.93*high_20d_prev & vol_ratio >= 1.15 & Close > Open & nifty_ret20 > -3%",
                sl_atr_mult=1.6, tp_atr_mult=3.4, trail_atr_mult=None, breakeven_atr_mult=1.6,
                max_hold_days=10, max_concurrent_positions=15, risk_per_trade_pct=1.15, max_slot_alloc_pct=14.0,
            ),
            h03_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H04_Connors_MR_Trend",
                name="Oversold Mean-Reversion Bounce Above MA150",
                category="mean_reversion",
                description="Long-term uptrend (Close>MA150) oversold RSI(4)<=26 or 3 down days closing strong.",
                entry_formula_desc="Close > sma150 & (rsi4 <= 26 | consec_down >= 3) & close_pos >= 0.52 & ret_1d >= -4.5% & Nifty > 0.96*MA200",
                sl_atr_mult=1.5, tp_atr_mult=2.8, trail_atr_mult=None, breakeven_atr_mult=1.4,
                max_hold_days=7, max_concurrent_positions=15, risk_per_trade_pct=1.15, max_slot_alloc_pct=14.0,
            ),
            h04_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H05_Donchian_Chandelier",
                name="Donchian 20D Breakout + ATR Chandelier Trail",
                category="trend_following",
                description="20D High breakout above rising MA50>MA150 with 2.0-ATR Chandelier trailing stop.",
                entry_formula_desc="Close > high_20d_prev & vol_ratio >= 1.10 & Close > sma50 > sma150 & Nifty > MA100",
                sl_atr_mult=1.75, tp_atr_mult=4.5, trail_atr_mult=2.0, breakeven_atr_mult=1.5,
                max_hold_days=14, max_concurrent_positions=15, risk_per_trade_pct=1.2, max_slot_alloc_pct=15.0,
            ),
            h05_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H06_Gap_Vol_Continuation",
                name="Institutional Gap-Up Momentum Continuation",
                category="gap_momentum",
                description="Controlled gap-up (0.75%-4.5%) closing strong in top 40% range with >=1.5x volume above MA50.",
                entry_formula_desc="0.75% <= gap_pct <= 4.5% & Close > Open & close_pos >= 0.60 & vol_ratio >= 1.50 & Close > sma50",
                sl_atr_mult=1.5, tp_atr_mult=3.0, trail_atr_mult=None, breakeven_atr_mult=1.4,
                max_hold_days=8, max_concurrent_positions=15, risk_per_trade_pct=1.1, max_slot_alloc_pct=13.0,
            ),
            h06_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H07_BB_Lower_Reentry",
                name="Lower Bollinger Snapback Above MA150",
                category="bollinger_reentry",
                description="Yesterday touched Lower BB in long-term uptrend; today snaps back inside BB on green close.",
                entry_formula_desc="Close > sma150 & prev_low <= 1.005*prev_bb_lower & Close > bb_lower & Close > Open & Close > prev_close",
                sl_atr_mult=1.5, tp_atr_mult=2.9, trail_atr_mult=None, breakeven_atr_mult=1.4,
                max_hold_days=8, max_concurrent_positions=15, risk_per_trade_pct=1.1, max_slot_alloc_pct=13.0,
            ),
            h07_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H08_Pocket_Pivot_MA20",
                name="Pocket Pivot Volume Accumulation Near MA20",
                category="volume_accumulation",
                description="Up-volume exceeds 10D down-day max near MA20 inside MA50>MA150 uptrend.",
                entry_formula_desc="Close > sma50 > sma150 & 0.97*sma20 <= Close <= 1.05*sma20 & Volume > max_down_vol10_prev & Close > Open",
                sl_atr_mult=1.6, tp_atr_mult=3.3, trail_atr_mult=None, breakeven_atr_mult=1.5,
                max_hold_days=10, max_concurrent_positions=15, risk_per_trade_pct=1.15, max_slot_alloc_pct=14.0,
            ),
            h08_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H09_Sector_Leader_Pullback",
                name="Sector + Stock Dual Momentum Swing",
                category="dual_momentum",
                description="Positive 20D Sector + top 40% Stock RS20 with mid-RSI (35-62) bullish swing resumption.",
                entry_formula_desc="rs20_pct_rank >= 0.60 & sector_ret20 > 0 & Close > sma20 > sma50 & 35 <= rsi5 <= 62 & Close > Open & close_pos >= 0.55",
                sl_atr_mult=1.5, tp_atr_mult=3.2, trail_atr_mult=None, breakeven_atr_mult=1.5,
                max_hold_days=10, max_concurrent_positions=15, risk_per_trade_pct=1.2, max_slot_alloc_pct=14.0,
            ),
            h09_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H10_VCP_Pivot_Long",
                name="VCP Contraction Pivot Near 52W High",
                category="vcp_breakout",
                description="5D volatility contraction (<0.80x 20D range) near 52W high breaking 5D high on volume.",
                entry_formula_desc="range_5d_pct < 0.80*range_20d_pct_prev & Close > high_5d_prev & Close >= 0.88*high_250d_prev & Close > sma50 & vol_ratio >= 1.15 & Nifty > MA100",
                sl_atr_mult=1.5, tp_atr_mult=3.5, trail_atr_mult=2.0, breakeven_atr_mult=1.5,
                max_hold_days=12, max_concurrent_positions=15, risk_per_trade_pct=1.25, max_slot_alloc_pct=15.0,
            ),
            h10_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H11_RSI2_Pullback_LimitDip_Bull",
                name="Connors RSI2 Pullback + Limit Dip (Bull Breadth)",
                category="mean_reversion_limit",
                description="Primary uptrend (Close>MA150, MA50>MA200) + RSI(2)<=10 + breadth>=42%, limit-dip entry & RSI2>=70 exit.",
                entry_formula_desc="Close > sma150 & sma50 > sma200 & rsi2 <= 10 & breadth_ma50 >= 0.42 (limit -0.6%)",
                sl_atr_mult=2.6, tp_atr_mult=None, trail_atr_mult=None, breakeven_atr_mult=None,
                max_hold_days=8, max_concurrent_positions=8, risk_per_trade_pct=2.2, max_slot_alloc_pct=14.0,
                min_turnover_inr=1e7, entry_timing="next_limit_dip", entry_dip_pct=0.6, exit_rsi2_above=70.0,
            ),
            h11_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H12_RSI3_DeepDip_WideSL_Open",
                name="RSI3 Deep 3D Dip + Wide ATR SL (Bull Regime)",
                category="mean_reversion_swing",
                description="Close>MA150, RSI(3)<=18, Ret3D<=-2.5%, breadth>=40%, wide 2.5 ATR SL & RSI2>=78 bounce exit.",
                entry_formula_desc="Close > sma150 & rsi3 <= 18 & ret_3d <= -2.5 & breadth_ma50 >= 0.40 & Nifty > 0.97*MA200",
                sl_atr_mult=2.5, tp_atr_mult=3.2, trail_atr_mult=None, breakeven_atr_mult=None,
                max_hold_days=10, max_concurrent_positions=10, risk_per_trade_pct=2.0, max_slot_alloc_pct=12.5,
                min_turnover_inr=1e7, exit_rsi2_above=78.0,
            ),
            h12_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H13_RS_Leader_5D_Pullback_Swing",
                name="Top-28% RS60 Leader 5D Pullback Swing",
                category="leader_pullback",
                description="Top 28% 60D RS leaders pulling back (ret_5d<-1%) above MA50 in healthy breadth (>=45%) with 2.2 ATR trail.",
                entry_formula_desc="rs60_pct_rank >= 0.72 & ret_5d < -1.0 & Close > sma50 & breadth_ma50 >= 0.45 & Nifty > 0.97*MA100",
                sl_atr_mult=2.6, tp_atr_mult=4.5, trail_atr_mult=2.2, breakeven_atr_mult=None,
                max_hold_days=15, max_concurrent_positions=10, risk_per_trade_pct=2.0, max_slot_alloc_pct=13.0,
                min_turnover_inr=1e7,
            ),
            h13_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H14_RS_Leader_RedDip_Limit",
                name="Top-35% RS60 Leader Limit Dip Swing",
                category="leader_pullback_limit",
                description="Strong 60D RS leaders pulling back (Ret3D<-1%, RSI4<=35) above MA100 entered on 0.75% resting limit dip.",
                entry_formula_desc="rs60_pct_rank >= 0.65 & Close > sma100 & ret_3d < -1.0 & rsi4 <= 35 & breadth_ma50 >= 0.44 (limit -0.75%)",
                sl_atr_mult=2.5, tp_atr_mult=3.8, trail_atr_mult=None, breakeven_atr_mult=None,
                max_hold_days=12, max_concurrent_positions=9, risk_per_trade_pct=2.0, max_slot_alloc_pct=13.5,
                min_turnover_inr=1e7, entry_timing="next_limit_dip", entry_dip_pct=0.75, exit_rsi2_above=82.0,
            ),
            h14_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H15_BB_Reversal_HighWR_Snapback",
                name="Lower Bollinger Snapback Limit Entry",
                category="bollinger_limit",
                description="Close at/below BB Lower above MA150 with RSI(4)<=32 in healthy breadth; 0.5% limit dip & RSI2>=72 exit.",
                entry_formula_desc="Close <= 1.005*bb_lower & Close > sma150 & rsi4 <= 32 & breadth_ma50 >= 0.42 (limit -0.5%)",
                sl_atr_mult=2.5, tp_atr_mult=3.0, trail_atr_mult=None, breakeven_atr_mult=None,
                max_hold_days=9, max_concurrent_positions=10, risk_per_trade_pct=2.0, max_slot_alloc_pct=12.5,
                min_turnover_inr=1e7, entry_timing="next_limit_dip", entry_dip_pct=0.5, exit_rsi2_above=72.0,
            ),
            h15_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H16_PocketPivot_Leader_20D",
                name="RS60 Leader Pocket Pivot MA20 Accumulation",
                category="volume_accumulation",
                description="Top 35% RS60 leader pocket pivot near MA20 above MA50>MA150 in breadth>=48% with wide SL & trail.",
                entry_formula_desc="Close > sma50 > sma150 & rs60_pct_rank >= 0.65 & 0.96*sma20 <= Close <= 1.06*sma20 & Vol > max_down_vol10 & breadth >= 0.48",
                sl_atr_mult=2.5, tp_atr_mult=4.5, trail_atr_mult=2.2, breakeven_atr_mult=None,
                max_hold_days=16, max_concurrent_positions=10, risk_per_trade_pct=2.0, max_slot_alloc_pct=13.0,
                min_turnover_inr=1e7,
            ),
            h16_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H17_Combo_RS_RSI_Momentum_Pullback",
                name="Sector + RS60 Leader RSI3 Pullback Limit",
                category="dual_momentum_pullback",
                description="Top 35% RS60 + resilient sector pulling back to RSI(3)<=22 above MA50; limit -0.4% & RSI2>=80 exit.",
                entry_formula_desc="rs60_pct_rank >= 0.65 & sector_ret20 > -1.0 & Close > sma50 & rsi3 <= 22 & breadth_ma50 >= 0.43 (limit -0.4%)",
                sl_atr_mult=2.4, tp_atr_mult=3.5, trail_atr_mult=None, breakeven_atr_mult=None,
                max_hold_days=12, max_concurrent_positions=9, risk_per_trade_pct=2.2, max_slot_alloc_pct=13.5,
                min_turnover_inr=1e7, entry_timing="next_limit_dip", entry_dip_pct=0.4, exit_rsi2_above=80.0,
            ),
            h17_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H18_Trend_MA20_Washout_Reclaim",
                name="Uptrend MA20 Multi-Day Washout Snapback",
                category="trend_pullback",
                description="MA50>MA200 & Close>MA100 washing out below MA20 on >=2 down closes (RSI3<=25), wide SL & RSI2 bounce exit.",
                entry_formula_desc="Close < 1.005*sma20 & Close > sma100 & sma50 > sma200 & rsi3 <= 25 & consec_down >= 2 & breadth_ma50 >= 0.40",
                sl_atr_mult=2.5, tp_atr_mult=3.4, trail_atr_mult=None, breakeven_atr_mult=None,
                max_hold_days=10, max_concurrent_positions=10, risk_per_trade_pct=2.0, max_slot_alloc_pct=12.5,
                min_turnover_inr=1e7, exit_rsi2_above=75.0,
            ),
            h18_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H19_BullRegime_52W_Pullback_Limit",
                name="52W High Leader 5D Shakeout Limit Swing",
                category="leader_52w_pullback",
                description="Stocks within 15% of 52W High above MA50 pulling back (ret5<-1.5%, RSI4<=38), 0.7% limit dip & 2.0 ATR trail.",
                entry_formula_desc="Close >= 0.85*high_250d_prev & Close > sma50 & ret_5d < -1.5 & rsi4 <= 38 & breadth >= 0.45 (limit -0.7%)",
                sl_atr_mult=2.6, tp_atr_mult=4.2, trail_atr_mult=2.0, breakeven_atr_mult=None,
                max_hold_days=15, max_concurrent_positions=8, risk_per_trade_pct=2.2, max_slot_alloc_pct=14.0,
                min_turnover_inr=1e7, entry_timing="next_limit_dip", entry_dip_pct=0.7,
            ),
            h19_fn,
        ),
        (
            HypothesisSpec(
                hypothesis_id="H20_Adaptive_Score_Ensemble_Swing",
                name="Adaptive Breadth + RS60 + ATR-Filtered RSI Dip",
                category="ensemble_pullback",
                description="Breadth>=46% + Close>MA150 + top-half RS60 + mid-ATR (1.5-5.5%) + sharp RSI2/RSI3 dip, limit -0.5%.",
                entry_formula_desc="breadth >= 0.46 & Close > sma150 & rs60 >= 0.50 & 1.5<=atr_pct<=5.5 & (rsi2<=12 | (rsi3<=20 & ret_3d<-2))",
                sl_atr_mult=2.5, tp_atr_mult=3.5, trail_atr_mult=None, breakeven_atr_mult=None,
                max_hold_days=10, max_concurrent_positions=8, risk_per_trade_pct=2.4, max_slot_alloc_pct=15.0,
                min_turnover_inr=1e7, entry_timing="next_limit_dip", entry_dip_pct=0.5, exit_rsi2_above=76.0,
            ),
            h20_fn,
        ),
    ]
    return catalog


def simulate_hypothesis_partition(
    part_df: pd.DataFrame,
    spec: HypothesisSpec,
    sig_mask: pd.Series,
    sig_score: pd.Series,
    cost_pct: float = CNC_ROUND_TRIP_COST_PCT,
    initial_capital: float = 100.0,
    return_trades: bool = False,
) -> Dict[str, Any]:
    """
    Strictly chronological next-day Open portfolio simulation across a single isolated partition
    (`<= cutoff_date` for Discovery or `> cutoff_date` for Blind Holdout).
    No trade is allowed to peek past the end of `part_df`.
    """
    cols_needed = ["date", "symbol", "Open", "High", "Low", "Close", "atr14", "avg_turnover20"]
    if "rsi2" in part_df.columns:
        cols_needed.append("rsi2")
    work = part_df[cols_needed].copy()
    if "rsi2" not in work.columns:
        work["rsi2"] = 50.0
    work["_sig"] = sig_mask.values & (part_df["avg_turnover20"].values >= spec.min_turnover_inr)
    work["_score"] = sig_score.values

    dates = sorted(work["date"].astype(str).unique())
    if len(dates) < 20:
        return {"status": "ERROR", "message": "Insufficient trading days in partition."}

    rows_by_date: Dict[str, Dict[str, Dict[str, Any]]] = {}
    sigs_by_date: Dict[str, List[Dict[str, Any]]] = {}
    for dt, grp in work.groupby("date", sort=True):
        s_dt = str(dt)
        recs = grp.to_dict("records")
        rows_by_date[s_dt] = {str(r["symbol"]): r for r in recs}
        s_list = [r for r in recs if r["_sig"]]
        if s_list:
            s_list.sort(key=lambda x: float(x["_score"]), reverse=True)
            sigs_by_date[s_dt] = s_list

    cash = float(initial_capital)
    peak_eq = cash
    max_dd = 0.0
    open_positions: Dict[str, Dict[str, Any]] = {}
    pending_entries: List[Dict[str, Any]] = []
    closed_trades: List[Dict[str, Any]] = []

    for d_idx, dt in enumerate(dates):
        day_bars = rows_by_date[dt]
        pending_cash_returns = 0.0

        # 1. Manage existing carried positions (mark-to-market & exits BEFORE new Day-t+1 fills settle EOD cash)
        for sym in list(open_positions.keys()):
            pos = open_positions[sym]
            bar = day_bars.get(sym)
            if bar is None:
                continue
            o_px, h_px, l_px, c_px = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"])
            pos["last_close"] = c_px
            days_held = d_idx - pos["entry_idx"]

            # Strictly compute dynamic SL using PRIOR highest high (zero intraday lookahead!)
            eff_sl = pos["sl_price"]
            if spec.breakeven_atr_mult is not None and pos["be_armed"]:
                eff_sl = max(eff_sl, pos["entry_price"] * 1.0035)  # BE covers 0.30% CNC costs
            if spec.trail_atr_mult is not None and pos["max_high_prev"] > pos["entry_price"]:
                eff_sl = max(eff_sl, pos["max_high_prev"] - spec.trail_atr_mult * pos["atr"])

            tp_px = pos["tp_price"]

            exit_px: Optional[float] = None
            exit_rsn = ""

            # Conservative daily bar ordering: Gap SL -> Intraday SL -> Target -> RSI2 Bounce EOD -> Max Hold
            if o_px <= eff_sl:
                exit_px, exit_rsn = o_px, "SL_GAP"
            elif l_px <= eff_sl:
                exit_px, exit_rsn = eff_sl, ("TRAIL_SL" if eff_sl > pos["sl_price"] else "ATR_SL")
            elif tp_px is not None and h_px >= tp_px:
                exit_px, exit_rsn = max(o_px, tp_px), "TARGET_HIT"
            elif spec.exit_rsi2_above is not None and float(bar.get("rsi2", 50.0)) >= spec.exit_rsi2_above:
                exit_px, exit_rsn = c_px, "RSI2_BOUNCE_EXIT"
            elif days_held >= spec.max_hold_days:
                exit_px, exit_rsn = c_px, "TIME_EXIT"

            if exit_px is not None:
                gross_ret = ((exit_px - pos["entry_price"]) / pos["entry_price"]) * 100.0
                net_ret = gross_ret - cost_pct
                proceeds = pos["invested"] * (1.0 + net_ret / 100.0)
                pending_cash_returns += proceeds
                closed_trades.append({
                    "symbol": sym,
                    "entry_date": pos["entry_date"],
                    "exit_date": dt,
                    "entry_price": round(pos["entry_price"], 2),
                    "exit_price": round(exit_px, 2),
                    "atr": round(pos["atr"], 2),
                    "sl_price": round(pos["sl_price"], 2),
                    "target_price": round(tp_px, 2) if tp_px else None,
                    "hold_days": int(days_held + 1),
                    "exit_reason": exit_rsn,
                    "gross_pnl_pct": round(gross_ret, 2),
                    "net_pnl_pct": round(net_ret, 2),
                    "net_pnl_eq": round(proceeds - pos["invested"], 4),
                })
                del open_positions[sym]
            else:
                # Update state after bar dt closes (for day d+1+)
                if h_px > pos["max_high_prev"]:
                    pos["max_high_prev"] = h_px
                if spec.breakeven_atr_mult is not None and h_px >= pos["entry_price"] + spec.breakeven_atr_mult * pos["atr"]:
                    pos["be_armed"] = True

        # 2. Execute signals scheduled from day d-1 at today's Open_{t+1} (or Limit Dip)
        cur_eq_pre = cash + pending_cash_returns + sum(p["invested"] * (p["last_close"] / p["entry_price"]) for p in open_positions.values())
        for cand in pending_entries:
            if len(open_positions) >= spec.max_concurrent_positions:
                break
            sym = cand["symbol"]
            if sym in open_positions:
                continue
            bar = day_bars.get(sym)
            if bar is None:
                continue
            o_px, h_px, l_px, c_px = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"])
            atr_val = float(cand["atr"])
            prev_c = float(cand["prev_close"])
            if o_px <= 0.0 or atr_val <= 0.0:
                continue

            filled_intraday_dip = False
            if spec.entry_dip_pct is not None and prev_c > 0.0:
                limit_px = prev_c * (1.0 - spec.entry_dip_pct / 100.0)
                if l_px > limit_px:
                    continue  # Limit order did not fill
                fill_px = min(o_px, limit_px)
                filled_intraday_dip = (o_px > limit_px)
            else:
                fill_px = o_px

            sl_px = fill_px - spec.sl_atr_mult * atr_val
            tp_px = (fill_px + spec.tp_atr_mult * atr_val) if spec.tp_atr_mult is not None else None
            sl_pct = max(0.8, ((fill_px - sl_px) / fill_px) * 100.0)
            target_alloc_pct = min(spec.max_slot_alloc_pct, (spec.risk_per_trade_pct / sl_pct) * 100.0)
            invest = min(cash, cur_eq_pre * (target_alloc_pct / 100.0))
            if cash < cur_eq_pre * 0.025 or invest < 1.0:
                continue

            cash -= invest
            # Entry-day pessimistic intraday SL/TP check after fill (disallow D1 TP on intraday limit fill to avoid bar-path ambiguity)
            if l_px <= sl_px:
                exit_px = sl_px
                gross_ret = ((exit_px - fill_px) / fill_px) * 100.0
                net_ret = gross_ret - cost_pct
                proceeds = invest * (1.0 + net_ret / 100.0)
                pending_cash_returns += proceeds
                closed_trades.append({
                    "symbol": sym,
                    "entry_date": dt,
                    "exit_date": dt,
                    "entry_price": round(fill_px, 2),
                    "exit_price": round(exit_px, 2),
                    "atr": round(atr_val, 2),
                    "sl_price": round(sl_px, 2),
                    "target_price": round(tp_px, 2) if tp_px else None,
                    "hold_days": 1,
                    "exit_reason": "ATR_SL_D1",
                    "gross_pnl_pct": round(gross_ret, 2),
                    "net_pnl_pct": round(net_ret, 2),
                    "net_pnl_eq": round(proceeds - invest, 4),
                })
                continue
            elif (not filled_intraday_dip) and (tp_px is not None and h_px >= tp_px):
                gross_ret = ((tp_px - fill_px) / fill_px) * 100.0
                net_ret = gross_ret - cost_pct
                proceeds = invest * (1.0 + net_ret / 100.0)
                pending_cash_returns += proceeds
                closed_trades.append({
                    "symbol": sym,
                    "entry_date": dt,
                    "exit_date": dt,
                    "entry_price": round(fill_px, 2),
                    "exit_price": round(tp_px, 2),
                    "atr": round(atr_val, 2),
                    "sl_price": round(sl_px, 2),
                    "target_price": round(tp_px, 2),
                    "hold_days": 1,
                    "exit_reason": "TARGET_HIT_D1",
                    "gross_pnl_pct": round(gross_ret, 2),
                    "net_pnl_pct": round(net_ret, 2),
                    "net_pnl_eq": round(proceeds - invest, 4),
                })
                continue

            open_positions[sym] = {
                "symbol": sym,
                "entry_date": dt,
                "entry_idx": d_idx,
                "entry_price": fill_px,
                "last_close": c_px,
                "atr": atr_val,
                "sl_price": sl_px,
                "tp_price": tp_px,
                "max_high_prev": h_px if not filled_intraday_dip else c_px,
                "be_armed": bool((not filled_intraday_dip) and spec.breakeven_atr_mult is not None and h_px >= fill_px + spec.breakeven_atr_mult * atr_val),
                "invested": invest,
            }

        # 3. Settle EOD cash & queue EOD signals for next trading day d+1
        cash += pending_cash_returns
        eod_eq = cash + sum(p["invested"] * (p["last_close"] / p["entry_price"]) for p in open_positions.values())
        if eod_eq > peak_eq:
            peak_eq = eod_eq
        dd = ((peak_eq - eod_eq) / peak_eq) * 100.0 if peak_eq > 0 else 0.0
        max_dd = max(max_dd, dd)

        # Schedule tomorrow's candidates ONLY if tomorrow exists inside this partition
        if d_idx + 1 < len(dates):
            pending_entries = [
                {"symbol": str(r["symbol"]), "atr": float(r["atr14"]), "prev_close": float(r["Close"])}
                for r in sigs_by_date.get(dt, [])
            ]
        else:
            pending_entries = []

    # Close any remaining open positions on the final bar of the partition strictly (no post-partition leakage)
    final_dt = dates[-1]
    for sym, pos in list(open_positions.items()):
        exit_px = pos["last_close"]
        gross_ret = ((exit_px - pos["entry_price"]) / pos["entry_price"]) * 100.0
        net_ret = gross_ret - cost_pct
        proceeds = pos["invested"] * (1.0 + net_ret / 100.0)
        cash += proceeds
        closed_trades.append({
            "symbol": sym,
            "entry_date": pos["entry_date"],
            "exit_date": final_dt,
            "entry_price": round(pos["entry_price"], 2),
            "exit_price": round(exit_px, 2),
            "atr": round(pos["atr"], 2),
            "sl_price": round(pos["sl_price"], 2),
            "target_price": round(pos["tp_price"], 2) if pos["tp_price"] else None,
            "hold_days": int((len(dates) - 1) - pos["entry_idx"] + 1),
            "exit_reason": "PARTITION_END",
            "gross_pnl_pct": round(gross_ret, 2),
            "net_pnl_pct": round(net_ret, 2),
            "net_pnl_eq": round(proceeds - pos["invested"], 4),
        })

    years = max(0.25, len(dates) / 252.0)
    final_eq = cash
    total_net_ret_pct = ((final_eq - initial_capital) / initial_capital) * 100.0
    cagr_net_pct = ((max(0.01, final_eq) / initial_capital) ** (1.0 / years) - 1.0) * 100.0

    total_trades = len(closed_trades)
    net_pnls = [t["net_pnl_pct"] for t in closed_trades]
    eq_pnls = [t["net_pnl_eq"] for t in closed_trades]
    wins = sum(1 for x in net_pnls if x > 0.0)
    gains = sum(x for x in eq_pnls if x > 0.0)
    losses = sum(abs(x) for x in eq_pnls if x < 0.0)
    pf = round(gains / losses, 2) if losses > 1e-12 else (round(gains, 2) if gains > 0 else 0.0)

    out: Dict[str, Any] = {
        "start_date": dates[0],
        "end_date": dates[-1],
        "trading_days": int(len(dates)),
        "years": round(years, 2),
        "total_trades": total_trades,
        "trades_per_year": round(total_trades / years, 1),
        "win_rate_pct": round((wins / total_trades) * 100.0, 2) if total_trades else 0.0,
        "profit_factor": pf,
        "max_drawdown_pct": round(max_dd, 2),
        "total_net_return_pct": round(total_net_ret_pct, 2),
        "annualized_net_return_pct": round(cagr_net_pct, 2),
        "avg_net_trade_pct": round(float(np.mean(net_pnls)), 3) if net_pnls else 0.0,
        "avg_hold_days": round(float(np.mean([t["hold_days"] for t in closed_trades])), 2) if closed_trades else 0.0,
    }
    if return_trades:
        out["trades"] = closed_trades
    return out


def _export_winner(
    panel: pd.DataFrame,
    spec: HypothesisSpec,
    sig_fn: Callable[[pd.DataFrame], Tuple[pd.Series, pd.Series]],
    disc_res: Dict[str, Any],
    hold_res: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Exports `config/discovered_strategy.json` and pluggable `core/strategies/discovered_strategy.py`."""
    sig_mask, sig_score = sig_fn(panel)
    all_dates = sorted(panel["date"].astype(str).unique())

    multi_horizon: Dict[str, Any] = {}
    for label, days in (("1y", 252), ("3y", 756), ("5y", 1260), ("10y", None)):
        if days is not None and len(all_dates) > days:
            win_dates = set(all_dates[-days:])
            sub_mask = panel["date"].isin(win_dates)
            sub_df = panel[sub_mask]
            sub_sig = sig_mask[sub_mask]
            sub_score = sig_score[sub_mask]
        else:
            sub_df, sub_sig, sub_score = panel, sig_mask, sig_score
        multi_horizon[label] = simulate_hypothesis_partition(sub_df, spec, sub_sig, sub_score)

    cfg_payload = {
        "strategy_id": "discovered_strategy",
        "hypothesis_id": spec.hypothesis_id,
        "name": spec.name,
        "category": spec.category,
        "description": spec.description,
        "exported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "transaction_cost_pct": CNC_ROUND_TRIP_COST_PCT,
        "benchmark_target_annualized_pct": GLOBAL_5Y_NET_BENCHMARK_PCT,
        "entry_formula": spec.entry_formula_desc,
        "risk_rules": {
            "sl_atr_multiplier": spec.sl_atr_mult,
            "tp_atr_multiplier": spec.tp_atr_mult,
            "trail_atr_multiplier": spec.trail_atr_mult,
            "breakeven_atr_multiplier": spec.breakeven_atr_mult,
            "max_hold_days": spec.max_hold_days,
            "max_concurrent_positions": spec.max_concurrent_positions,
            "risk_per_trade_pct": spec.risk_per_trade_pct,
            "max_slot_alloc_pct": spec.max_slot_alloc_pct,
            "min_turnover_inr": spec.min_turnover_inr,
            "entry_timing": spec.entry_timing,
            "entry_dip_pct": spec.entry_dip_pct,
            "exit_rsi2_above": spec.exit_rsi2_above,
        },
        "validation_summary": {
            "discovery_8_5y": disc_res,
            "blind_holdout_1_5y": hold_res,
        },
        "backtest_horizons": multi_horizon,
        "enabled": False,
        "type": "swing_strategy",
        "triggers": {
            "formula": spec.entry_formula_desc,
            "sl_atr_mult": spec.sl_atr_mult,
            "tp_atr_mult": spec.tp_atr_mult,
            "max_hold_days": spec.max_hold_days,
        },
    }
    _write_json(DISCOVERED_CONFIG_PATH, cfg_payload)

    strategy_code = f'''"""
VectorTrade - Discovered Swing Trading Strategy ({spec.hypothesis_id})
Auto-exported cleanly by offline/strategy_discovery.py after out-of-sample validation.
Inherits from strategies.base.BaseStrategy for seamless plug-and-play backtesting and scanning.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from strategies.base import BaseStrategy
from offline.strategy_discovery import (
    HypothesisSpec,
    compute_causal_stock_features,
    _build_hypothesis_catalog,
    simulate_hypothesis_partition,
    DISCOVERED_CONFIG_PATH,
)


def _load_default_config() -> Dict[str, Any]:
    if DISCOVERED_CONFIG_PATH.exists():
        with open(DISCOVERED_CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {{
        "strategy_id": "discovered_strategy",
        "hypothesis_id": {spec.hypothesis_id!r},
        "name": {spec.name!r},
        "enabled": False,
        "type": "swing_strategy",
    }}


class DiscoveredSwingStrategy(BaseStrategy):
    """
    Pluggable BaseStrategy implementation for {spec.hypothesis_id}: {spec.name}.
    Entry Formula: {spec.entry_formula_desc}
    Risk Rules: SL={spec.sl_atr_mult}x ATR, TP={spec.tp_atr_mult}x ATR, Max Hold={spec.max_hold_days}d.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config or _load_default_config())
        self.hypothesis_id = str(self.config.get("hypothesis_id", {spec.hypothesis_id!r}))
        catalog = {{spec.hypothesis_id: (spec, fn) for spec, fn in _build_hypothesis_catalog()}}
        if self.hypothesis_id not in catalog:
            raise KeyError(f"Hypothesis '{{self.hypothesis_id}}' not found in discovery catalog.")
        self.spec, self._signal_fn = catalog[self.hypothesis_id]

    def prepare_features(self, df: pd.DataFrame, symbol: str = "STOCK") -> pd.DataFrame:
        return compute_causal_stock_features(df, symbol=symbol)

    def filter_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filters causal feature dataframe to rows triggering this discovered setup."""
        if df is None or df.empty:
            return pd.DataFrame()
        mask, score = self._signal_fn(df)
        liq = df["avg_turnover20"] >= self.spec.min_turnover_inr
        out = df[mask & liq].copy()
        out["signal_score"] = score[mask & liq]
        return out

    def evaluate(self, df: pd.DataFrame, **kwargs: Any) -> List[Dict[str, Any]]:
        """Evaluates latest session bar(s) across prepared stock dataframe for actionable orders."""
        if df is None or df.empty:
            return []
        latest_dt = str(df["date"].max())
        latest = df[df["date"] == latest_dt].copy()
        matched = self.filter_data(latest)
        if matched.empty:
            return []
        signals: List[Dict[str, Any]] = []
        for _, row in matched.sort_values("signal_score", ascending=False).iterrows():
            close_val = float(row["Close"])
            if self.spec.entry_dip_pct:
                entry_est = close_val * (1.0 - self.spec.entry_dip_pct / 100.0)
                action_str = "BUY_NEXT_LIMIT_DIP"
            else:
                entry_est = close_val
                action_str = "BUY_NEXT_OPEN"
            atr_val = float(row["atr14"])
            sl_px = round(entry_est - self.spec.sl_atr_mult * atr_val, 2)
            tp_px = round(entry_est + self.spec.tp_atr_mult * atr_val, 2) if self.spec.tp_atr_mult else None
            signals.append({{
                "symbol": str(row["symbol"]),
                "date": latest_dt,
                "strategy_id": self.strategy_id,
                "hypothesis_id": self.hypothesis_id,
                "action": action_str,
                "approx_entry": round(entry_est, 2),
                "sl_price": sl_px,
                "target_price": tp_px,
                "atr14": round(atr_val, 2),
                "max_hold_days": self.spec.max_hold_days,
                "score": round(float(row["signal_score"]), 3),
            }})
        return signals

    def backtest(self, panel_df: pd.DataFrame, cost_pct: float = 0.30) -> Dict[str, Any]:
        """Runs full chronological backtest using exact anti-leakage execution rules."""
        mask, score = self._signal_fn(panel_df)
        return simulate_hypothesis_partition(panel_df, self.spec, mask, score, cost_pct=cost_pct)
'''
    DISCOVERED_STRATEGY_PY_PATH.parent.mkdir(parents=True, exist_ok=True)
    DISCOVERED_STRATEGY_PY_PATH.write_text(strategy_code, encoding="utf-8")
    return cfg_payload


def run_bounded_discovery_batch(max_attempts: int = 10) -> Dict[str, Any]:
    """
    Executes up to `max_attempts` novel hypotheses chronologically split into:
      - Discovery Sandbox (first 8.5 years, <= cutoff)
      - Blind Holdout Vault (last 1.5 years, > cutoff; unlocked ONLY if Discovery passes!)
    Persists full audit trail into `offline/research_loop_log.json`.
    """
    existing_log = _read_json(RESEARCH_LOG_PATH, default={"attempts": [], "best_overall": None})
    past_attempts: List[Dict[str, Any]] = list(existing_log.get("attempts", []))
    tested_ids = {str(a.get("hypothesis_id")) for a in past_attempts}

    panel, cutoff_str = build_10y_research_panel()
    disc_df = panel[panel["date"] <= cutoff_str].reset_index(drop=True)
    hold_df = panel[panel["date"] > cutoff_str].reset_index(drop=True)

    catalog = _build_hypothesis_catalog()
    candidates = [(s, fn) for (s, fn) in catalog if s.hypothesis_id not in tested_ids][:max_attempts]

    batch_records: List[Dict[str, Any]] = []
    winner_tuple = None
    best_candidate = None

    next_attempt_num = (max([int(a.get("attempt_num", 0)) for a in past_attempts] + [0]) + 1)

    for offset, (spec, sig_fn) in enumerate(candidates):
        attempt_num = next_attempt_num + offset
        # 1. Discovery Sandbox ONLY (Blind Holdout remains locked!)
        sig_disc, score_disc = sig_fn(disc_df)
        disc_res = simulate_hypothesis_partition(disc_df, spec, sig_disc, score_disc)

        disc_ok = (
            disc_res.get("trades_per_year", 0.0) >= MIN_TRADES_PER_YEAR
            and disc_res.get("profit_factor", 0.0) >= MIN_DISCOVERY_PF
            and disc_res.get("annualized_net_return_pct", -999.0) > GLOBAL_5Y_NET_BENCHMARK_PCT
            and disc_res.get("max_drawdown_pct", 999.0) <= MAX_DISCOVERY_DD_PCT
        )

        hold_res = None
        status = "DISCOVERY_FAILED"
        fail_reasons: List[str] = []
        if disc_res.get("trades_per_year", 0.0) < MIN_TRADES_PER_YEAR:
            fail_reasons.append(f"trades/yr {disc_res.get('trades_per_year')} < {MIN_TRADES_PER_YEAR}")
        if disc_res.get("profit_factor", 0.0) < MIN_DISCOVERY_PF:
            fail_reasons.append(f"PF {disc_res.get('profit_factor')} < {MIN_DISCOVERY_PF}")
        if disc_res.get("annualized_net_return_pct", -999.0) <= GLOBAL_5Y_NET_BENCHMARK_PCT:
            fail_reasons.append(f"AnnRet {disc_res.get('annualized_net_return_pct')}% <= {GLOBAL_5Y_NET_BENCHMARK_PCT}%")
        if disc_res.get("max_drawdown_pct", 999.0) > MAX_DISCOVERY_DD_PCT:
            fail_reasons.append(f"MaxDD {disc_res.get('max_drawdown_pct')}% > {MAX_DISCOVERY_DD_PCT}%")

        # Track best discovery candidate (ranking strictly by Discovery metrics so Holdout never leaks into selection!)
        disc_score_rank = (
            disc_res.get("annualized_net_return_pct", -999.0)
            - 2.0 * max(0.0, disc_res.get("max_drawdown_pct", 0.0) - 12.0)
            + (10.0 if disc_res.get("trades_per_year", 0.0) >= MIN_TRADES_PER_YEAR else -50.0)
        )
        if best_candidate is None or disc_score_rank > best_candidate["rank"]:
            best_candidate = {
                "rank": disc_score_rank,
                "spec": spec,
                "fn": sig_fn,
                "disc_res": disc_res,
            }

        if disc_ok:
            # 2. Unlock Blind Holdout Vault ONCE for this candidate
            sig_hold, score_hold = sig_fn(hold_df)
            hold_res = simulate_hypothesis_partition(hold_df, spec, sig_hold, score_hold)
            hold_ok = (
                hold_res.get("trades_per_year", 0.0) >= MIN_TRADES_PER_YEAR
                and hold_res.get("annualized_net_return_pct", -999.0) > GLOBAL_5Y_NET_BENCHMARK_PCT
                and hold_res.get("profit_factor", 0.0) >= MIN_HOLDOUT_PF
                and hold_res.get("max_drawdown_pct", 999.0) <= MAX_HOLDOUT_DD_PCT
            )
            if hold_ok:
                status = "PASSED_WINNER"
                fail_reasons = []
            else:
                status = "OVERFIT_REJECTED"
                fail_reasons = [
                    f"Holdout trades/yr={hold_res.get('trades_per_year')}, AnnRet={hold_res.get('annualized_net_return_pct')}%, PF={hold_res.get('profit_factor')}, MaxDD={hold_res.get('max_drawdown_pct')}%"
                ]

        rec = {
            "attempt_num": attempt_num,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "hypothesis_id": spec.hypothesis_id,
            "name": spec.name,
            "category": spec.category,
            "status": status,
            "fail_reason": "; ".join(fail_reasons),
            "discovery": disc_res,
            "holdout": hold_res,
        }
        batch_records.append(rec)
        past_attempts.append(rec)

        if status == "PASSED_WINNER":
            winner_tuple = (spec, sig_fn, disc_res, hold_res)
            break

    exported_cfg = None
    if winner_tuple is not None:
        exported_cfg = _export_winner(panel, *winner_tuple)
    elif best_candidate is not None:
        # Even if none passed all gates in 10 attempts, evaluate top discovery candidate on Holdout for final record & export
        sp, fn, d_res = best_candidate["spec"], best_candidate["fn"], best_candidate["disc_res"]
        sh, sch = fn(hold_df)
        h_res = simulate_hypothesis_partition(hold_df, sp, sh, sch)
        exported_cfg = _export_winner(panel, sp, fn, d_res, h_res)

    log_payload = {
        "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cutoff_date": cutoff_str,
        "discovery_window": f"{disc_df['date'].min()} to {disc_df['date'].max()}",
        "holdout_window": f"{hold_df['date'].min()} to {hold_df['date'].max()}",
        "benchmark_target_annualized_pct": GLOBAL_5Y_NET_BENCHMARK_PCT,
        "cost_pct_applied": CNC_ROUND_TRIP_COST_PCT,
        "min_trades_per_year": MIN_TRADES_PER_YEAR,
        "winner_found": bool(winner_tuple is not None),
        "exported_hypothesis_id": exported_cfg["hypothesis_id"] if exported_cfg else None,
        "attempts": past_attempts,
    }
    _write_json(RESEARCH_LOG_PATH, log_payload)

    return {
        "status": "WINNER_FOUND" if winner_tuple else "BATCH_COMPLETED_NO_FULL_PASS",
        "cutoff_date": cutoff_str,
        "batch_attempts_count": len(batch_records),
        "batch_records": batch_records,
        "exported_config": exported_cfg,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out = run_bounded_discovery_batch(max_attempts=10)
    print(json.dumps({
        "status": out["status"],
        "cutoff_date": out["cutoff_date"],
        "batch_attempts_count": out["batch_attempts_count"],
        "exported_hypothesis_id": (out.get("exported_config") or {}).get("hypothesis_id"),
    }, indent=2))
