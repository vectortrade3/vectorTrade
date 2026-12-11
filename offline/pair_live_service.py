"""
VectorTrade - Live Pair Trading (S1 Classic Mean-Reversion) Scanner
Runs exact S1 rules from `core/strategies/pair_backtest_suite.py` & `pair_strategy_config.json`
against the latest updated `stocks_past_data/raw/*_data.csv` files, saves computed spread data,
and emits qualified 2-leg pairs (BUY/SELL per leg with Entry, SL, Target, Risk/Share)
plus next working day `execution_date`.
"""

from __future__ import annotations

import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.schedule_utils import get_next_working_date
from core.strategies.pair_backtest_suite import (
    MIN_TURNOVER_20D_INR,
    compute_rolling_pair_signals,
    load_strategy_config,
)
from offline import json_manager
from offline.pair_scanner import load_validated_pairs_with_meta

RAW_DATA_DIR = BASE_DIR / "stocks_past_data" / "raw"
PAIRS_DATA_DIR = BASE_DIR / "5_year_data" / "strategies" / "pairs"
PAIRS_STATE_DIR = BASE_DIR / "data_store" / "strategies" / "pairs"
PAIRS_LIVE_FILE = PAIRS_STATE_DIR / "live_predictions.json"
PAIRS_STATE_FILE = PAIRS_STATE_DIR / "state.json"
PAIRS_LIVE_FEATURES_CSV = PAIRS_DATA_DIR / "live_pair_features.csv"

for _d in (PAIRS_DATA_DIR, PAIRS_STATE_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _compute_leg_levels(close_px: float, side: str, tp_log_move: float, sl_log_move: float) -> Dict[str, float]:
    """Computes Entry, SL, Target, and Risk/Share for a single leg cleanly."""
    entry = round(float(close_px), 2)
    if side == "BUY":
        target = round(entry * math.exp(tp_log_move), 2)
        sl = round(entry * math.exp(-sl_log_move), 2)
        risk = round(max(0.01, entry - sl), 2)
    else:
        target = round(entry * math.exp(-tp_log_move), 2)
        sl = round(entry * math.exp(sl_log_move), 2)
        risk = round(max(0.01, sl - entry), 2)
    return {
        "entry_price": entry,
        "sl_price": sl,
        "target_price": target,
        "risk_per_share": risk,
    }


def get_pair_s1_live_signals() -> Dict[str, Any]:
    return json_manager.read_json_file(PAIRS_LIVE_FILE, default_val={}) or {}


def run_pair_s1_live_scan(
    raw_dir: Optional[Path] = None,
    progress_cb: Optional[Callable[[str, int, int, str], None]] = None,
    validated_pairs: Optional[List[Dict[str, Any]]] = None,
    save_features_csv: bool = True,
) -> Dict[str, Any]:
    """
    Evaluates all validated pairs using exact Pair Strategy S1 parameters on latest raw CSVs:
      - Rolling 90-bar point-in-time OLS (beta_t, alpha_t, mu_t, sd_t, Z_t, HL_t)
      - Entry filter: |Z| >= z_score_entry_threshold (2.0), spread_vol_pct <= 7.0, turn20 >= Rs 1 Cr
      - Direction: z > 0 -> SHORT_Y_LONG_X (Leg1=SELL, Leg2=BUY); z < 0 -> LONG_Y_SHORT_X (Leg1=BUY, Leg2=SELL)
    Saves latest pair spread features to `live_pair_features.csv` and signals to `live_predictions.json`.
    """
    src_dir = raw_dir or RAW_DATA_DIR
    pairs_list = validated_pairs if validated_pairs is not None else (load_validated_pairs_with_meta().get("pairs") or [])
    if not pairs_list:
        return {
            "status": "ERROR",
            "message": "No validated pairs available in config/validated_pairs.json.",
            "pair_signals": [],
            "pair_signals_count": 0,
        }

    cfg = load_strategy_config("s1")
    trig = cfg.get("divergence_triggers", {})
    lookback_days = int(trig.get("lookback_days", 90))
    min_valid_bars = int(trig.get("min_valid_bars", 30))
    z_entry_min = float(trig.get("z_score_entry_threshold", 2.0))
    z_exit_target = float(trig.get("z_score_exit_target", 0.0))
    z_sl_barrier = float(trig.get("z_score_stop_loss_barrier", 3.5))
    max_svol = float(cfg.get("spread_volatility_tiers", {}).get("max_allowed_spread_vol_pct", 7.0))
    exec_date_str = get_next_working_date().strftime("%Y-%m-%d")

    raw_cache: Dict[str, pd.DataFrame] = {}
    feature_rows: List[Dict[str, Any]] = []
    qualified_pairs: List[Dict[str, Any]] = []
    all_dates: List[str] = []

    total_pairs = len(pairs_list)
    for idx, p in enumerate(pairs_list, 1):
        sym_y = str(p.get("stock_y", "")).strip().upper()
        sym_x = str(p.get("stock_x", "")).strip().upper()
        pid = str(p.get("pair_id") or f"{sym_y}_{sym_x}").strip().upper()
        sector = str(p.get("sector") or "Sector").strip()

        if callable(progress_cb):
            try:
                progress_cb("COMPUTING_PAIR", idx, total_pairs, pid)
            except Exception:
                pass

        for sym in (sym_y, sym_x):
            if sym and sym not in raw_cache:
                fp = src_dir / f"{sym}_data.csv"
                if fp.exists():
                    try:
                        raw_cache[sym] = pd.read_csv(
                            fp,
                            usecols=lambda c: c in {"Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"},
                        )
                    except Exception:
                        raw_cache[sym] = pd.DataFrame()
                else:
                    raw_cache[sym] = pd.DataFrame()

        df_y = raw_cache.get(sym_y, pd.DataFrame())
        df_x = raw_cache.get(sym_x, pd.DataFrame())
        if df_y.empty or df_x.empty:
            continue

        sig_df = compute_rolling_pair_signals(
            df_y.tail(220),
            df_x.tail(220),
            lookback_days=lookback_days,
            min_valid_bars=min_valid_bars,
            default_hl=float(p.get("half_life_days", 12.0)),
        )
        if sig_df.empty:
            continue

        valid_df = sig_df.dropna(subset=["zscore", "beta", "spread_vol_pct", "close_y", "close_x"])
        if valid_df.empty:
            continue

        last = valid_df.iloc[-1]
        dt_str = str(last["date"])
        all_dates.append(dt_str)

        z_val = float(last["zscore"])
        abs_z = abs(z_val)
        beta_t = float(last["beta"])
        svol = float(last["spread_vol_pct"])
        hl_t = float(last["half_life_t"]) if pd.notna(last.get("half_life_t")) else float(p.get("half_life_days", 12.0))
        cy = float(last["close_y"])
        cx = float(last["close_x"])
        turn_y = float(last["turn20_y"]) if pd.notna(last.get("turn20_y")) else 0.0
        turn_x = float(last["turn20_x"]) if pd.notna(last.get("turn20_x")) else 0.0

        qualified = bool(
            abs_z >= z_entry_min
            and svol <= max_svol
            and turn_y >= MIN_TURNOVER_20D_INR
            and turn_x >= MIN_TURNOVER_20D_INR
        )

        feature_rows.append({
            "date": dt_str,
            "pair_id": pid,
            "stock_y": sym_y,
            "stock_x": sym_x,
            "sector": sector,
            "close_y": round(cy, 2),
            "close_x": round(cx, 2),
            "beta": round(beta_t, 4),
            "spread": round(float(last["spread"]), 6),
            "zscore": round(z_val, 4),
            "abs_zscore": round(abs_z, 4),
            "spread_vol_pct": round(svol, 3),
            "half_life_t": round(hl_t, 2),
            "turn20_y": round(turn_y, 0),
            "turn20_x": round(turn_x, 0),
            "s1_qualified": qualified,
        })

        if not qualified:
            continue

        if z_val > 0.0:
            direction = "SHORT_Y_LONG_X"
            side_y, side_x = "SELL", "BUY"
        else:
            direction = "LONG_Y_SHORT_X"
            side_y, side_x = "BUY", "SELL"

        sd_t = max(0.0025, svol / 100.0)
        tp_z_dist = max(0.50, abs(z_val - z_exit_target))
        sl_z_dist = max(0.50, z_sl_barrier - abs_z)
        leg_tp_log = (tp_z_dist * sd_t) / (1.0 + max(0.15, beta_t))
        leg_sl_log = (sl_z_dist * sd_t) / (1.0 + max(0.15, beta_t))

        lvl_y = _compute_leg_levels(cy, side_y, leg_tp_log, leg_sl_log)
        lvl_x = _compute_leg_levels(cx, side_x, leg_tp_log, leg_sl_log)

        qualified_pairs.append({
            "pair_id": pid,
            "pair_label": f"{sym_y} / {sym_x}",
            "sector": sector,
            "strategy": "Pair Trading",
            "strategy_version": "s1",
            "signal_date": dt_str,
            "execution_date": exec_date_str,
            "direction": direction,
            "zscore": round(z_val, 3),
            "abs_zscore": round(abs_z, 3),
            "beta": round(beta_t, 4),
            "half_life_days": round(hl_t, 2),
            "spread_vol_pct": round(svol, 2),
            "leg1": {
                "symbol": sym_y,
                "side": side_y,
                "action": side_y,
                **lvl_y,
            },
            "leg2": {
                "symbol": sym_x,
                "side": side_x,
                "action": side_x,
                **lvl_x,
            },
        })

    if callable(progress_cb):
        try:
            progress_cb("SAVING_PAIR", total_pairs, total_pairs, "ALL")
        except Exception:
            pass

    if save_features_csv and feature_rows:
        pd.DataFrame(feature_rows).to_csv(PAIRS_LIVE_FEATURES_CSV, index=False)

    qualified_pairs.sort(key=lambda r: r["abs_zscore"], reverse=True)
    latest_date = max(all_dates) if all_dates else "--"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    payload = {
        "status": "SUCCESS",
        "strategy_id": "pairs",
        "strategy_name": "Pair Trading (S1)",
        "source": "PAIR_S1_LIVE_SCAN",
        "signal_date": latest_date,
        "execution_date": exec_date_str,
        "generated_at": now_str,
        "evaluated_pairs": len(feature_rows),
        "pair_signals_count": len(qualified_pairs),
        "saved_features_path": str(PAIRS_LIVE_FEATURES_CSV),
        "pair_signals": qualified_pairs,
        "up_signals": qualified_pairs,  # compatibility alias for registry counters
    }
    json_manager.write_json_file(PAIRS_LIVE_FILE, payload)
    json_manager.write_json_file(PAIRS_STATE_FILE, {
        "status": "COMPLETED",
        "last_scan_date": latest_date,
        "execution_date": exec_date_str,
        "evaluated_pairs": len(feature_rows),
        "qualified_pairs": len(qualified_pairs),
        "updated_at": now_str,
    })
    return payload
