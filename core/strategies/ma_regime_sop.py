"""
VectorTrade - Multi-Moving-Average Regime State Machine ("MA Regime SOP")
Module: core/strategies/ma_regime_sop.py

Faithful NSE 200 adaptation of `strategies/ma_regime_sop/QQQ_SOP.txt` ("QQQ SOP Backtest"):

1. Indicators (Strict point-in-time rolling SMAs with 300-bar warmup):
   - `dma20`, `dma50`, `dma100`, `dma200`, `dma300` = SMA of adjusted `Close`
   - `currHigh = max(dma100, dma300)`, `hiDMA = max(dma20, dma50)`, `loDMA = min(dma20, dma50)`

2. Bull Regime (`Close > dma200`) - Staged Scaling State Machine:
   - Resets all Bear state variables when `Close > dma200`.
   - Stage 1A (`s1A` -> `BULL_S1A`): From flat (`bullStage == 0`), if `dma200 > dma100` and `dma200 > dma300`,
     allocate `50%` weight (`bullStage = 2`), then scale remaining `50%` (`1.00`) on next bar (`bullStage = 3`).
   - Stage 1B1 -> 1B2 (`s1B1`, `s1B2` -> `BULL_S1B`): From flat (`bullStage == 0`), otherwise allocate `25%`
     (`bullStage = 1`, `higherBullDMA = currHigh`). When `Close > currHigh`, add `25%` (`bullStage = 2`),
     then scale final `50%` on next bar (`bullStage = 3`, total `100%`).
   - Partial Trend Exit (`s3Exit`): In `bullStage == 3`, if `Close < higherBullDMA`, trim `wTQQQ_High` back to `0`.
   - Full Bull Exit: When `Close <= dma200`, reset Bull state (`0` Bull weight).

3. Bear Regime (`Close <= dma200`) - NSE Cash Long-Only vs F&O Short-Enabled Adaptation:
   - Bear Phase 1 (`bearPhase == 1`, entered when `dma50 > dma200`): trades bounce long `p1Long` (`dma200 > dma50 and Close > dma20` -> `BEAR_BOUNCE` at `100%`), else Cash.
   - Bear Phase 2 (`bearPhase == 2`, entered when `dma50 <= dma200`): scales `wSQQQ` short `0.50` / `1.00`, then in `p2_chan_mode`:
     - `Close > hiDMA`: Channel Long `p2ChLong` (`BEAR_CHAN_LONG` at `100%`)
     - `Close < loDMA`: Short (`BEAR_SHORT` at `100%` `wSQQQ`)
     - `loDMA <= Close <= hiDMA`: Cash (`0%`)
   - Primary NSE Cash Long-Only Mode: executes all Bull stages + `BEAR_BOUNCE` + `BEAR_CHAN_LONG`; holds `0%` Cash on short signals (`wSQQQ`).
   - Secondary F&O Short-Enabled Mode: enables `wSQQQ` short leg ONLY on active `is_fno == True` NSE F&O stocks for direct side-by-side comparison.

4. Zero-Lookahead Execution & Realistic Indian Costs:
   - State updates evaluate on bar `t` Close; weight changes execute strictly at bar `t + 1` Open.
   - Strips US `3x` leverage & `annualDrag` -> unleveraged `1.0x` spot equity exposure.
   - `10%` of portfolio capital per stock slot (max `10` concurrent stocks), deducting `0.30%` round-trip CNC cost.

All config, Pine Script source, and generated JSONs live inside `strategies/ma_regime_sop/`.
"""

from __future__ import annotations

import glob
import json
import logging
import math
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("VectorTrade.MaRegimeSop")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = BASE_DIR / "stocks_past_data" / "raw"
STRATEGY_DIR = BASE_DIR / "strategies" / "ma_regime_sop"
CONFIG_PATH = STRATEGY_DIR / "config.json"
SOURCE_TXT_PATH = STRATEGY_DIR / "QQQ_SOP.txt"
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
class MaRegimeSopConfig:
    """Configuration for MA Regime SOP (`strategies/ma_regime_sop/config.json`)."""

    sma_fast: int = 20
    sma_mid: int = 50
    sma_slow: int = 100
    sma_bull: int = 200
    sma_macro: int = 300
    warmup_bars: int = 300
    position_alloc_pct: float = 10.0
    max_concurrent_positions: int = 10
    cost_pct: float = 0.30
    initial_capital: float = 100.0
    reference_portfolio_inr: float = 100000.0


def load_config(config_path: Optional[Path] = None) -> MaRegimeSopConfig:
    path = config_path or CONFIG_PATH
    if not path.exists():
        return MaRegimeSopConfig()
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f) or {}
        p = raw.get("parameters", {})
        pf = raw.get("portfolio", {})
        return MaRegimeSopConfig(
            sma_fast=int(p.get("sma_fast", 20)),
            sma_mid=int(p.get("sma_mid", 50)),
            sma_slow=int(p.get("sma_slow", 100)),
            sma_bull=int(p.get("sma_bull", 200)),
            sma_macro=int(p.get("sma_macro", 300)),
            warmup_bars=int(p.get("warmup_bars", 300)),
            position_alloc_pct=float(pf.get("position_alloc_pct", 10.0)),
            max_concurrent_positions=int(pf.get("max_concurrent_positions", 10)),
            cost_pct=float(pf.get("cost_pct", 0.30)),
            initial_capital=float(pf.get("initial_capital", 100.0)),
            reference_portfolio_inr=float(pf.get("reference_portfolio_inr", 100000.0)),
        )
    except Exception as exc:
        logger.warning(f"[MaRegimeSOP] Could not parse config {path}: {exc}")
        return MaRegimeSopConfig()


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
        logger.warning(f"[MaRegimeSOP] Could not read JSON {path}: {exc}")
        return default


def _get_fno_set() -> Set[str]:
    try:
        from offline.pair_scanner import load_nse_fno_symbols
        return set(load_nse_fno_symbols(refresh=False))
    except Exception as exc:
        logger.debug(f"[MaRegimeSOP] F&O universe unavailable, defaulting empty: {exc}")
        return set()


def compute_ma_regime_indicators(
    df_stock: pd.DataFrame,
    symbol: str,
    cfg: MaRegimeSopConfig = MaRegimeSopConfig(),
    is_fno: bool = False,
) -> pd.DataFrame:
    """
    Computes strictly causal 5-SMA indicators (`dma20`, `dma50`, `dma100`, `dma200`, `dma300`),
    channel envelopes (`currHigh`, `hiDMA`, `loDMA`), corporate-action adjusted OHLC,
    backward-only 20D turnover, and `ready` flag (`bar_idx >= 299` & `dma300` finite).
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

    adj_ratio = (df["Adj Close"] / df["Close"]).values.astype(float)
    raw_close = df["Close"].values.astype(float)
    open_p = df["Open"].values.astype(float) * adj_ratio
    high_p = df["High"].values.astype(float) * adj_ratio
    low_p = df["Low"].values.astype(float) * adj_ratio
    close_p = df["Adj Close"].values.astype(float)
    c_ser = pd.Series(close_p)

    dma20 = c_ser.rolling(cfg.sma_fast, min_periods=cfg.sma_fast).mean()
    dma50 = c_ser.rolling(cfg.sma_mid, min_periods=cfg.sma_mid).mean()
    dma100 = c_ser.rolling(cfg.sma_slow, min_periods=cfg.sma_slow).mean()
    dma200 = c_ser.rolling(cfg.sma_bull, min_periods=cfg.sma_bull).mean()
    dma300 = c_ser.rolling(cfg.sma_macro, min_periods=cfg.sma_macro).mean()

    curr_high = np.maximum(dma100.values, dma300.values)
    hi_dma = np.maximum(dma20.values, dma50.values)
    lo_dma = np.minimum(dma20.values, dma50.values)

    bar_idx = np.arange(len(df))
    ready = (bar_idx >= (cfg.warmup_bars - 1)) & dma300.notna().values

    turnover = raw_close * df["Volume"].values.astype(float)
    prev_20d_turnover = pd.Series(turnover).rolling(window=20, min_periods=1).mean().shift(1).fillna(0.0).values

    return pd.DataFrame({
        "date": df["_dt"].dt.strftime("%Y-%m-%d").values,
        "symbol": symbol.upper().strip(),
        "is_fno": bool(is_fno),
        "bar_idx": bar_idx,
        "Open": open_p,
        "High": high_p,
        "Low": low_p,
        "Close": close_p,
        "Volume": df["Volume"].values.astype(float),
        "dma20": dma20.values.astype(float),
        "dma50": dma50.values.astype(float),
        "dma100": dma100.values.astype(float),
        "dma200": dma200.values.astype(float),
        "dma300": dma300.values.astype(float),
        "currHigh": curr_high.astype(float),
        "hiDMA": hi_dma.astype(float),
        "loDMA": lo_dma.astype(float),
        "ready": ready.astype(bool),
        "prev_20d_turnover": prev_20d_turnover.astype(float),
    })


def evaluate_ma_regime_state_series(
    ind_df: pd.DataFrame,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Runs the exact `QQQ_SOP.txt` finite-state machine causally bar-by-bar from `start_date`..`end_date`,
    returning per-bar target weights (`target_w_cash`, `target_w_fno`), stage/regime codes
    (`regime_stage`: `BULL_S1A` | `BULL_S1B` | `BEAR_BOUNCE` | `BEAR_CHAN_LONG` | `BEAR_SHORT` | `CASH`),
    and internal stage counters for diagnostics & testing.

    Note: State updates at bar `t` Close dictate the target allocation executed at bar `t + 1` Open.
    """
    if ind_df is None or ind_df.empty:
        return pd.DataFrame()

    w_df = ind_df
    if start_date is not None:
        w_df = w_df[w_df["date"] >= start_date]
    if end_date is not None:
        w_df = w_df[w_df["date"] <= end_date]
    w_df = w_df.reset_index(drop=True)
    if w_df.empty:
        return pd.DataFrame()

    n = len(w_df)
    is_fno = bool(w_df["is_fno"].iloc[0])

    # Internal Pine State Variables (lines 18-32 of QQQ_SOP.txt)
    wTQQQ = 0.0
    wQQQ = 0.0
    wSQQQ = 0.0
    bullStage = 0
    higherBullDMA: Optional[float] = None
    wTQQQ_200 = 0.0
    wTQQQ_High = 0.0
    stage2Done = False

    bearPhase = 0
    p2_200_done = False
    p2_50_done = False
    p2_chan_mode = False
    active_bull_tag = "CASH"

    out_w_cash = np.zeros(n, dtype=float)
    out_w_fno = np.zeros(n, dtype=float)
    out_stage_cash: List[str] = []
    out_stage_fno: List[str] = []
    out_bull_stage = np.zeros(n, dtype=int)
    out_bear_phase = np.zeros(n, dtype=int)

    dates = w_df["date"].values
    closes = w_df["Close"].values
    opens = w_df["Open"].values
    d20 = w_df["dma20"].values
    d50 = w_df["dma50"].values
    d100 = w_df["dma100"].values
    d200 = w_df["dma200"].values
    d300 = w_df["dma300"].values
    curr_highs = w_df["currHigh"].values
    hi_dmas = w_df["hiDMA"].values
    lo_dmas = w_df["loDMA"].values
    readies = w_df["ready"].values
    turns = w_df["prev_20d_turnover"].values

    for i in range(n):
        rdy = bool(readies[i])
        if not rdy:
            out_stage_cash.append("WARMUP")
            out_stage_fno.append("WARMUP")
            continue

        c = float(closes[i])
        dma20 = float(d20[i])
        dma50 = float(d50[i])
        dma100 = float(d100[i])
        dma200 = float(d200[i])
        dma300 = float(d300[i])
        currHigh = float(curr_highs[i])
        hiDMA = float(hi_dmas[i])
        loDMA = float(lo_dmas[i])

        # Step 1: Stage-2 follow-through scaling (lines 41-53)
        isStage2Bar = (bullStage == 2) and (not stage2Done)
        if isStage2Bar:
            wTQQQ += 0.50
            if higherBullDMA is None:
                wTQQQ_200 += 0.50
            else:
                wTQQQ_High += 0.50
            bullStage = 3
            stage2Done = True

        # Step 2: Bull vs Bear regime switch (lines 55-74)
        isBull = c > dma200
        isBear = c <= dma200

        if isBull:
            bearPhase = 0
            p2_200_done = False
            p2_50_done = False
            p2_chan_mode = False
            wQQQ = 0.0
            wSQQQ = 0.0

        if isBear:
            bullStage = 0
            wTQQQ = 0.0
            wTQQQ_200 = 0.0
            wTQQQ_High = 0.0
            higherBullDMA = None
            stage2Done = False
            active_bull_tag = "CASH"

        # Step 3: Bull Stages s1A, s1B1, s1B2, s3Exit (lines 75-100)
        if isBull and bullStage == 0 and (dma200 > dma100) and (dma200 > dma300):
            # Stage 1A (s1A)
            wTQQQ = 0.50
            wTQQQ_200 = 0.50
            wTQQQ_High = 0.0
            higherBullDMA = None
            bullStage = 2
            stage2Done = False
            active_bull_tag = "BULL_S1A"
        elif isBull and bullStage == 0:
            # Stage 1B1 (s1B1)
            wTQQQ = 0.25
            wTQQQ_200 = 0.25
            wTQQQ_High = 0.0
            higherBullDMA = currHigh
            bullStage = 1
            active_bull_tag = "BULL_S1B"

        if isBull and bullStage == 1 and c > currHigh:
            # Stage 1B2 (s1B2)
            wTQQQ += 0.25
            wTQQQ_High += 0.25
            higherBullDMA = currHigh
            bullStage = 2
            stage2Done = False

        if isBull and bullStage == 3 and (higherBullDMA is not None) and (wTQQQ_High > 0.0) and (c < higherBullDMA):
            # Partial Trend Exit (s3Exit)
            wTQQQ -= wTQQQ_High
            wTQQQ_High = 0.0

        # Step 4: Bear Regime Phase 1 & Phase 2 (lines 101-134)
        p1Enter = isBear and bearPhase == 0 and (dma50 > dma200)
        p2Enter = isBear and bearPhase == 0 and (dma50 <= dma200)
        p2EnterBoth = p2Enter and (c < dma50)

        if p1Enter:
            bearPhase = 1
        elif p2Enter:
            bearPhase = 2
            p2_200_done = True
            if p2EnterBoth:
                wSQQQ = 1.00
                p2_50_done = True
                p2_chan_mode = True
            else:
                wSQQQ = 0.50

        bear_long_tag = "CASH"
        if isBear and bearPhase == 1:
            if (dma200 > dma50) and (c > dma20):
                wQQQ = 1.00
                wSQQQ = 0.0
                bear_long_tag = "BEAR_BOUNCE"
            else:
                wQQQ = 0.0
                wSQQQ = 0.0

        if isBear and bearPhase == 2 and (not p2_chan_mode):
            if (not p2_200_done) and (c < dma200):
                p2_200_done = True
                wSQQQ += 0.50
            if (not p2_50_done) and (c < dma50):
                p2_50_done = True
                wSQQQ += 0.50
            if wSQQQ >= 1.00:
                wSQQQ = 1.00
                p2_chan_mode = True

        if isBear and bearPhase == 2 and p2_chan_mode:
            if c > hiDMA:
                wQQQ = 1.00
                wSQQQ = 0.0
                bear_long_tag = "BEAR_CHAN_LONG"
            elif c < loDMA:
                wQQQ = 0.0
                wSQQQ = 1.00
            else:
                wQQQ = 0.0
                wSQQQ = 0.0

        long_w = float(np.clip(wTQQQ + wQQQ, 0.0, 1.0))
        short_w = float(np.clip(wSQQQ, 0.0, 1.0)) if is_fno else 0.0

        # Long and short legs are mutually exclusive in QQQ_SOP.txt
        net_cash = long_w
        net_fno = long_w if long_w > 0.0 else (-short_w if short_w > 0.0 else 0.0)

        if net_cash > 0.0:
            stg_cash = active_bull_tag if wTQQQ > 0.0 else bear_long_tag
        else:
            stg_cash = "CASH"

        if net_fno > 0.0:
            stg_fno = stg_cash
        elif net_fno < 0.0:
            stg_fno = "BEAR_SHORT"
        else:
            stg_fno = "CASH"

        out_w_cash[i] = round(net_cash, 4)
        out_w_fno[i] = round(net_fno, 4)
        out_stage_cash.append(stg_cash)
        out_stage_fno.append(stg_fno)
        out_bull_stage[i] = bullStage
        out_bear_phase[i] = bearPhase

    return pd.DataFrame({
        "date": dates,
        "symbol": w_df["symbol"].values,
        "is_fno": is_fno,
        "Open": opens,
        "Close": closes,
        "dma20": d20,
        "dma50": d50,
        "dma100": d100,
        "dma200": d200,
        "dma300": d300,
        "ready": readies,
        "prev_20d_turnover": turns,
        "target_w_cash": out_w_cash,
        "target_w_fno": out_w_fno,
        "regime_cash": out_stage_cash,
        "regime_fno": out_stage_fno,
        "bull_stage": out_bull_stage,
        "bear_phase": out_bear_phase,
    })


def load_nse200_ma_frames(
    raw_dir: Optional[Path] = None,
    cfg: Optional[MaRegimeSopConfig] = None,
) -> Dict[str, pd.DataFrame]:
    cfg = cfg or load_config()
    src_dir = raw_dir or RAW_DATA_DIR
    raw_files = sorted(glob.glob(str(src_dir / "*_data.csv")))
    if not raw_files:
        raise FileNotFoundError(f"No raw CSV files found in {src_dir}")

    fno_set = _get_fno_set()
    frames: Dict[str, pd.DataFrame] = {}
    for fpath in raw_files:
        sym = Path(fpath).name.replace("_data.csv", "").upper().strip()
        try:
            df = pd.read_csv(
                fpath,
                usecols=lambda c: c in {"Date", "date", "Open", "High", "Low", "Close", "Adj Close", "Volume"},
            )
            ind = compute_ma_regime_indicators(df, sym, cfg, is_fno=(sym in fno_set if fno_set else True))
            if not ind.empty:
                frames[sym] = ind
        except Exception as exc:
            logger.warning(f"[MaRegimeSOP] Skipping {fpath}: {exc}")

    if not frames:
        raise RuntimeError("No valid NSE 200 stock frames loaded.")
    return frames


def _simulate_mode_portfolio(
    state_frames: Dict[str, pd.DataFrame],
    window_dates: List[str],
    cfg: MaRegimeSopConfig,
    mode: str = "cash",
) -> Dict[str, Any]:
    """
    Executes portfolio simulation across `window_dates` strictly at bar `t + 1` Open
    using prior bar `t` Close state machine weights (`target_w_cash` or `target_w_fno`).

    FIFO tranche accounting tracks exact `0.30%` round-trip cost on every entry/exit tranche,
    max `10` concurrent stocks (`10%` equity per stock slot), deterministic causal ranking by
    trailing 20D rupee turnover.
    """
    w_col = "target_w_cash" if mode == "cash" else "target_w_fno"
    r_col = "regime_cash" if mode == "cash" else "regime_fno"

    date_bar_lookup: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for sym, df in state_frames.items():
        if df.empty:
            continue
        for row in df.to_dict("records"):
            d_str = row["date"]
            date_bar_lookup.setdefault(d_str, {})[sym] = row

    slot_weight = float(cfg.position_alloc_pct) / 100.0
    cost_frac = float(cfg.cost_pct) / 100.0
    init_cap = float(cfg.initial_capital)

    realized_net_eq = init_cap
    realized_gross_eq = init_cap
    peak_net_pct = 0.0
    max_dd_pct = 0.0
    gross_max_dd_pct = 0.0
    peak_gross_pct = 0.0

    # Per stock active FIFO tranches: deque of {weight, side (+1/-1), entry_price, entry_date, regime_stage, alloc_net, alloc_gross}
    active_tranches: Dict[str, Deque[Dict[str, Any]]] = {}
    pending_orders: Dict[str, Dict[str, Any]] = {}
    closed_trades: List[Dict[str, Any]] = []
    equity_curve: List[Dict[str, Any]] = []
    last_known_close: Dict[str, float] = {}
    skipped_slot_full = 0

    def _current_signed_weight(sym: str) -> float:
        q = active_tranches.get(sym)
        if not q:
            return 0.0
        return sum(t["side"] * t["weight"] for t in q)

    def _close_tranche_fraction(sym: str, frac_to_close: float, exit_date: str, exit_px: float, day_idx: int) -> None:
        nonlocal realized_net_eq, realized_gross_eq
        q = active_tranches.get(sym)
        if not q or frac_to_close <= 1e-9:
            return
        rem = frac_to_close
        while rem > 1e-9 and q:
            tr = q[0]
            take = min(rem, tr["weight"])
            prop = take / tr["weight"]
            alloc_n = tr["alloc_net"] * prop
            alloc_g = tr["alloc_gross"] * prop
            if prop >= 0.9999:
                q.popleft()
            else:
                tr["weight"] -= take
                tr["alloc_net"] -= alloc_n
                tr["alloc_gross"] -= alloc_g

            raw_ret = ((exit_px / tr["entry_price"]) - 1.0) * tr["side"]
            net_ret = raw_ret - cost_frac
            realized_gross_eq += alloc_g * raw_ret
            realized_net_eq += alloc_n * net_ret
            hold_days = max(1, day_idx - int(tr["entry_day_idx"]))

            closed_trades.append({
                "symbol": sym,
                "side": "SHORT" if tr["side"] < 0 else "LONG",
                "regime_stage": tr["regime_stage"],
                "tranche_weight_pct": round(take * 100.0, 1),
                "entry_date": tr["entry_date"],
                "exit_date": exit_date,
                "hold_days": hold_days,
                "entry_price": round(float(tr["entry_price"]), 2),
                "exit_price": round(float(exit_px), 2),
                "gross_pnl_pct": round(raw_ret * 100.0, 2),
                "net_pnl_pct": round(net_ret * 100.0, 2),
                "portfolio_contrib_pct": round(slot_weight * take * net_ret * 100.0, 3),
            })
            rem -= take
        if not q:
            active_tranches.pop(sym, None)

    for day_idx, d_str in enumerate(window_dates):
        day_bars = date_bar_lookup.get(d_str, {})
        for sym, row in day_bars.items():
            last_known_close[sym] = float(row["Close"])

        # Step 1: Process reductions / flips / exits at Open[d] first to release slots accurately
        existing_updates: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
        new_entries: List[Tuple[float, str, Dict[str, Any], Dict[str, Any]]] = []

        for sym, ord_info in pending_orders.items():
            bar = day_bars.get(sym)
            if bar is None:
                continue
            cur_w = _current_signed_weight(sym)
            tgt_w = float(ord_info["target_w"])
            if abs(cur_w) > 1e-9:
                existing_updates.append((sym, ord_info, bar))
            elif abs(tgt_w) > 1e-9:
                new_entries.append((float(ord_info["prev_20d_turnover"]), sym, ord_info, bar))
        pending_orders.clear()

        for sym, ord_info, bar in existing_updates:
            cur_w = _current_signed_weight(sym)
            tgt_w = float(ord_info["target_w"])
            open_px = float(bar["Open"])
            # Flipping sign or reducing weight closes existing tranches FIFO
            if (cur_w * tgt_w) <= 0.0:
                _close_tranche_fraction(sym, abs(cur_w), d_str, open_px, day_idx)
                cur_w = 0.0
                if abs(tgt_w) > 1e-9:
                    # Flipped direction on an existing slot or re-enter immediately within remaining slot budget
                    new_entries.append((float(ord_info["prev_20d_turnover"]), sym, ord_info, bar))
                    continue
            elif abs(tgt_w) < abs(cur_w) - 1e-9:
                _close_tranche_fraction(sym, abs(cur_w) - abs(tgt_w), d_str, open_px, day_idx)
            elif abs(tgt_w) > abs(cur_w) + 1e-9:
                add_w = abs(tgt_w) - abs(cur_w)
                side = 1 if tgt_w > 0 else -1
                active_tranches.setdefault(sym, deque()).append({
                    "weight": add_w,
                    "side": side,
                    "entry_price": open_px,
                    "entry_date": d_str,
                    "entry_day_idx": day_idx,
                    "regime_stage": ord_info["regime_stage"],
                    "alloc_net": realized_net_eq * slot_weight * add_w,
                    "alloc_gross": realized_gross_eq * slot_weight * add_w,
                })

        # Step 2: Execute new flat-stock entries ranked causally by backward 20D turnover
        new_entries.sort(key=lambda x: (-x[0], x[1]))
        for _, sym, ord_info, bar in new_entries:
            if sym in active_tranches:
                continue
            if len(active_tranches) >= int(cfg.max_concurrent_positions):
                skipped_slot_full += 1
                continue
            tgt_w = float(ord_info["target_w"])
            if abs(tgt_w) <= 1e-9:
                continue
            open_px = float(bar["Open"])
            side = 1 if tgt_w > 0 else -1
            w_abs = abs(tgt_w)
            active_tranches[sym] = deque([{
                "weight": w_abs,
                "side": side,
                "entry_price": open_px,
                "entry_date": d_str,
                "entry_day_idx": day_idx,
                "regime_stage": ord_info["regime_stage"],
                "alloc_net": realized_net_eq * slot_weight * w_abs,
                "alloc_gross": realized_gross_eq * slot_weight * w_abs,
            }])

        # Step 3: Mark-to-market daily portfolio equity at Close[d]
        unreal_net = 0.0
        unreal_gross = 0.0
        for sym, q in active_tranches.items():
            cur_c = float(day_bars[sym]["Close"]) if sym in day_bars else float(last_known_close.get(sym, q[0]["entry_price"]))
            for tr in q:
                raw_u = ((cur_c / float(tr["entry_price"])) - 1.0) * tr["side"]
                unreal_gross += float(tr["alloc_gross"]) * raw_u
                unreal_net += float(tr["alloc_net"]) * (raw_u - cost_frac)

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
            "open_stocks": len(active_tranches),
        })

        # Step 4: Evaluate bar Close target weights -> queue orders for t + 1 Open
        for sym, bar in day_bars.items():
            if not bool(bar["ready"]):
                continue
            tgt_w = float(bar[w_col])
            cur_w = _current_signed_weight(sym)
            if abs(tgt_w - cur_w) > 1e-4:
                pending_orders[sym] = {
                    "target_w": tgt_w,
                    "regime_stage": str(bar[r_col]),
                    "prev_20d_turnover": float(bar["prev_20d_turnover"]),
                }

    # Aggregate statistics
    total_trades = len(closed_trades)
    net_rets = [float(t["net_pnl_pct"]) for t in closed_trades]
    gross_rets = [float(t["gross_pnl_pct"]) for t in closed_trades]

    net_wins = sum(1 for r in net_rets if r > 0.0)
    net_losses = total_trades - net_wins
    win_rate_pct = (net_wins / total_trades * 100.0) if total_trades else 0.0

    pos_n = sum(r for r in net_rets if r > 0.0)
    neg_n = abs(sum(r for r in net_rets if r <= 0.0))
    pf_net = (pos_n / neg_n) if neg_n > 1e-9 else (99.0 if pos_n > 0 else 0.0)

    pos_g = sum(r for r in gross_rets if r > 0.0)
    neg_g = abs(sum(r for r in gross_rets if r <= 0.0))
    pf_gross = (pos_g / neg_g) if neg_g > 1e-9 else (99.0 if pos_g > 0 else 0.0)

    final_net_ret = equity_curve[-1]["equity_pct"] if equity_curve else 0.0
    final_gross_ret = equity_curve[-1]["gross_equity_pct"] if equity_curve else 0.0
    avg_hold = float(np.mean([t["hold_days"] for t in closed_trades])) if closed_trades else 0.0
    avg_net_trade = float(np.mean(net_rets)) if closed_trades else 0.0
    short_trades_count = sum(1 for t in closed_trades if t["side"] == "SHORT")

    stage_keys = ["BULL_S1A", "BULL_S1B", "BEAR_BOUNCE", "BEAR_CHAN_LONG"]
    if mode == "fno":
        stage_keys.append("BEAR_SHORT")
    stage_breakdown: Dict[str, Dict[str, Any]] = {}
    for sk in stage_keys:
        sub = [t for t in closed_trades if t["regime_stage"] == sk]
        cnt = len(sub)
        wins = sum(1 for x in sub if x["net_pnl_pct"] > 0.0)
        avg_r = float(np.mean([x["net_pnl_pct"] for x in sub])) if sub else 0.0
        stage_breakdown[sk] = {
            "count": cnt,
            "pct": round((cnt / total_trades * 100.0) if total_trades else 0.0, 2),
            "win_rate_pct": round((wins / cnt * 100.0) if cnt else 0.0, 1),
            "avg_net_pnl_pct": round(avg_r, 2),
        }

    ann_ret_pct = 0.0
    sharpe = 0.0
    if len(equity_curve) > 1:
        n_d = len(equity_curve)
        final_mult = max(0.01, 1.0 + final_net_ret / 100.0)
        ann_ret_pct = (final_mult ** (252.0 / n_d) - 1.0) * 100.0
        eq_v = np.array([1.0 + p["equity_pct"] / 100.0 for p in equity_curve], dtype=float)
        d_r = np.diff(eq_v) / eq_v[:-1]
        sd = float(np.std(d_r, ddof=1)) if len(d_r) > 1 else 0.0
        if sd > 1e-12:
            sharpe = float(np.mean(d_r) / sd * np.sqrt(252.0))

    return {
        "metrics": {
            "mode": mode,
            "net_return_pct": round(final_net_ret, 2),
            "gross_return_pct": round(final_gross_ret, 2),
            "cagr_pct": round(ann_ret_pct, 2),
            "sharpe_ratio": round(sharpe, 2),
            "win_rate_pct": round(win_rate_pct, 2),
            "profit_factor": round(min(99.0, pf_net), 2),
            "gross_profit_factor": round(min(99.0, pf_gross), 2),
            "max_drawdown_pct": round(abs(max_dd_pct), 2),
            "gross_max_drawdown_pct": round(abs(gross_max_dd_pct), 2),
            "total_trades": total_trades,
            "net_wins": net_wins,
            "net_losses": net_losses,
            "short_trades_count": short_trades_count,
            "avg_hold_days": round(avg_hold, 2),
            "avg_net_trade_pct": round(avg_net_trade, 3),
            "skipped_slot_full": int(skipped_slot_full),
            "open_stocks_count": len(active_tranches),
            "stage_breakdown": stage_breakdown,
        },
        "equity_curve": equity_curve,
        "trades": list(reversed(closed_trades)),
    }


def run_ma_regime_sop_backtest(
    stock_frames: Dict[str, pd.DataFrame],
    lookback_days: Optional[int] = 252,
    cfg: Optional[MaRegimeSopConfig] = None,
    horizon_key: str = "1y",
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Runs isolated multi-horizon backtest (primary NSE Cash Long-Only + secondary F&O Short-Enabled comparison).
    """
    cfg = cfg or load_config()
    all_dates = sorted({d for df in stock_frames.values() for d in df["date"].tolist()})
    if not all_dates:
        return {"summary": {}, "trades": [], "equity_curve": [], "fno_comparison": {}}

    if lookback_days is not None and lookback_days > 0 and len(all_dates) > lookback_days:
        window_dates = all_dates[-lookback_days:]
    else:
        window_dates = all_dates

    start_date = window_dates[0]
    end_date = window_dates[-1]

    warmup_counts = [
        int((df["date"] < start_date).sum())
        for df in stock_frames.values()
        if int((df["date"] >= start_date).sum()) > 0
    ]
    min_warmup_prior = min(warmup_counts) if warmup_counts else 0
    median_warmup_prior = int(np.median(warmup_counts)) if warmup_counts else 0

    state_frames: Dict[str, pd.DataFrame] = {}
    for sym, ind_df in stock_frames.items():
        st_df = evaluate_ma_regime_state_series(ind_df, start_date=start_date, end_date=end_date)
        if not st_df.empty:
            state_frames[sym] = st_df

    cash_res = _simulate_mode_portfolio(state_frames, window_dates, cfg, mode="cash")
    fno_res = _simulate_mode_portfolio(state_frames, window_dates, cfg, mode="fno")

    # Per-stock leaderboard (Cash Long-Only primary)
    by_sym: Dict[str, List[Dict[str, Any]]] = {}
    for t in cash_res["trades"]:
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
            "win_rate_pct": round(w_t / n_t * 100.0, 2),
            "profit_factor": round(min(99.0, pf_s), 2),
            "avg_net_pnl_pct": round(cum_net / n_t, 2),
            "cum_net_pnl_pct": round(cum_net, 2),
            "avg_hold_days": round(float(np.mean([x["hold_days"] for x in tlist])), 1),
        })
    leaderboard.sort(key=lambda r: (-r["cum_net_pnl_pct"], -r["win_rate_pct"], r["symbol"]))

    # Build combined equity curve points (Cash Net, Cash Gross, Cash DD, F&O Net)
    fno_curve_map = {pt["time"]: pt["equity_pct"] for pt in fno_res["equity_curve"]}
    combined_curve = [
        {**pt, "fno_equity_pct": fno_curve_map.get(pt["time"], 0.0)}
        for pt in cash_res["equity_curve"]
    ]

    cm = cash_res["metrics"]
    fm = fno_res["metrics"]
    summary = {
        "strategy_id": "ma_regime_sop",
        "strategy_name": "MA Regime SOP",
        "horizon": horizon_key,
        "horizon_label": HORIZON_LABELS.get(horizon_key, horizon_key),
        "start_date": start_date,
        "end_date": end_date,
        "trading_days": len(window_dates),
        "stocks_count": len(state_frames),
        "min_warmup_bars_before_window": int(min_warmup_prior),
        "median_warmup_bars_before_window": int(median_warmup_prior),
        "warmup_verified": bool(min_warmup_prior >= cfg.warmup_bars),
        "cost_pct_applied": float(cfg.cost_pct),
        "position_alloc_pct": float(cfg.position_alloc_pct),
        "max_concurrent_positions": int(cfg.max_concurrent_positions),
        **cm,
        "fno_comparison": fm,
    }

    payload = {
        "status": "SUCCESS",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": asdict(cfg),
        "summary": summary,
        "equity_curve": combined_curve,
        "leaderboard": leaderboard[:40],
        "trades": cash_res["trades"],
    }
    if save_path is not None:
        _write_json(save_path, payload)
    return payload


def generate_live_regime_setups(
    stock_frames: Dict[str, pd.DataFrame],
    cfg: Optional[MaRegimeSopConfig] = None,
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Scans latest bar `T` across NSE 200 to compute current NIFTY 200 multi-SMA regime distribution
    and active/target-weight setups (`Current Stage`, `Target Weight %`, `Entry Price`).
    """
    cfg = cfg or load_config()
    latest_dates = [str(df["date"].iloc[-1]) for df in stock_frames.values() if not df.empty]
    latest_date = max(latest_dates) if latest_dates else ""

    regime_counts: Dict[str, int] = {
        "BULL_S1A": 0,
        "BULL_S1B": 0,
        "BEAR_BOUNCE": 0,
        "BEAR_CHAN_LONG": 0,
        "CASH": 0,
    }
    active_setups: List[Dict[str, Any]] = []
    new_transitions: List[Dict[str, Any]] = []
    evaluated = 0

    for sym, ind_df in sorted(stock_frames.items()):
        if ind_df.empty or str(ind_df["date"].iloc[-1]) != latest_date:
            continue
        st = evaluate_ma_regime_state_series(ind_df)
        if len(st) < 2 or not bool(st["ready"].iloc[-1]):
            continue
        evaluated += 1
        row = st.iloc[-1]
        prev = st.iloc[-2]
        stg = str(row["regime_cash"])
        regime_counts[stg] = regime_counts.get(stg, 0) + 1
        w_cash = float(row["target_w_cash"])
        w_prev = float(prev["target_w_cash"])
        w_fno = float(row["target_w_fno"])
        close_px = float(row["Close"])
        entry_dict = {
            "symbol": sym,
            "is_fno": bool(row["is_fno"]),
            "signal_date": latest_date,
            "current_stage": stg,
            "target_weight_pct": round(w_cash * 100.0, 0),
            "prev_weight_pct": round(w_prev * 100.0, 0),
            "fno_weight_pct": round(w_fno * 100.0, 0),
            "entry_price": round(close_px, 2),
            "dma200": round(float(row["dma200"]), 2),
            "dma300": round(float(row["dma300"]), 2),
            "bull_stage": int(row["bull_stage"]),
            "bear_phase": int(row["bear_phase"]),
            "above_dma200_pct": round(((close_px / float(row["dma200"])) - 1.0) * 100.0, 2) if float(row["dma200"]) > 0 else 0.0,
            "is_new_scale": abs(w_cash - w_prev) > 1e-4,
        }
        if w_cash > 0.0:
            active_setups.append(entry_dict)
            if abs(w_cash - w_prev) > 1e-4:
                new_transitions.append(entry_dict)

    active_setups.sort(key=lambda r: (-int(r["is_new_scale"]), -r["target_weight_pct"], -r["above_dma200_pct"], r["symbol"]))

    payload = {
        "status": "SUCCESS",
        "strategy_id": "ma_regime_sop",
        "latest_date": latest_date,
        "evaluated_stocks": evaluated,
        "regime_distribution": regime_counts,
        "new_transitions_count": len(new_transitions),
        "active_setups_count": len(active_setups),
        "active_setups": active_setups[:60],
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if save_path is not None:
        _write_json(save_path, payload)
    return payload


def run_all_ma_regime_sop_backtests(
    raw_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    out_dir = _ensure_data_dir(output_dir)
    cfg = load_config()
    frames = load_nse200_ma_frames(raw_dir=raw_dir, cfg=cfg)

    horizons_summary: Dict[str, Any] = {}
    for h_key, days in HORIZON_TRADING_DAYS.items():
        bt = run_ma_regime_sop_backtest(
            frames,
            lookback_days=days,
            cfg=cfg,
            horizon_key=h_key,
            save_path=out_dir / f"backtest_{h_key}.json",
        )
        horizons_summary[h_key] = bt["summary"]

    generate_live_regime_setups(frames, cfg=cfg, save_path=out_dir / "live_setups.json")

    summary_payload = {
        "status": "SUCCESS",
        "strategy_id": "ma_regime_sop",
        "strategy_name": "MA Regime SOP",
        "pine_title": "QQQ SOP Backtest (NSE 200 Adaptation)",
        "strategy_folder": "strategies/ma_regime_sop/",
        "source_script": "strategies/ma_regime_sop/QQQ_SOP.txt",
        "config_file": "strategies/ma_regime_sop/config.json",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": asdict(cfg),
        "horizons": horizons_summary,
    }
    _write_json(out_dir / "summary.json", summary_payload)
    return summary_payload


def get_ma_regime_sop_summary() -> Dict[str, Any]:
    return _read_json(SUMMARY_PATH, default={}) or {}


def get_ma_regime_sop_live_setups() -> Dict[str, Any]:
    return _read_json(LIVE_SETUPS_PATH, default={}) or {}


def get_ma_regime_sop_backtest(horizon: str = "1y") -> Dict[str, Any]:
    h = str(horizon or "1y").strip().lower()
    if h not in HORIZON_TRADING_DAYS:
        h = "1y"
    return _read_json(STRATEGY_DATA_DIR / f"backtest_{h}.json", default={}) or {}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out = run_all_ma_regime_sop_backtests()
    for hk, s in out["horizons"].items():
        fn = s.get("fno_comparison", {})
        print(
            f"MA Regime SOP | {hk.upper()} CASH: Net {s['net_return_pct']:+.2f}% "
            f"(Gross {s['gross_return_pct']:+.2f}% | {s['total_trades']} tr | "
            f"WR {s['win_rate_pct']:.2f}% | PF {s['profit_factor']:.2f} | "
            f"MaxDD -{s['max_drawdown_pct']:.2f}% | WarmupMin {s['min_warmup_bars_before_window']}d) "
            f"|| F&O SHORT: Net {fn.get('net_return_pct', 0):+.2f}% (WR {fn.get('win_rate_pct', 0):.1f}%, PF {fn.get('profit_factor', 0):.2f}, DD -{fn.get('max_drawdown_pct', 0):.2f}%)"
        )
    lv = get_ma_regime_sop_live_setups()
    print(f"Latest Date: {lv.get('latest_date')} | Distribution: {lv.get('regime_distribution')} | New Scales: {lv.get('new_transitions_count')}")
