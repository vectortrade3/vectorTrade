"""
VectorTrade - 50MA Strategy Pipeline Service (Setups 1 / 2 / 3 · 1:2 R:R · 14D Horizon)
Implements strictly:
1. Base Strategy Conditions (from strategies/ma50/config.json):
   - 50MA trend = up (at least 7 days rising)
   - Lower BB near candle Low (-10.0 <= Low - BB_Lower <= 20.0)
   - Candle is green (Close > Open)
2. 3-Setup Sub-Classification (diff = Low - MA50):
   - Setup 1: -10.0 <= Low - MA50 <= 30.0 (50MA near BB & Low)
   - Setup 2: Low - MA50 > 30.0 (50MA below BB & Low)
   - Setup 3: Low - MA50 < -10.0 (50MA above candle)
3. Order Geometry & Next-Day / 14D Resolution:
   - buy = High + buy_buffer (1.0), sl = Low - sl_buffer (1.0)
   - risk = buy - sl, target = buy + 2 * risk
   - Day 1 trigger check: price range [d1_low, d1_high] includes buy.
   - Day 1 Buy vs SL tie-breaker: if both Buy & SL in Day 1 range, Buy-then-SL (Open >= Buy or Red candle) => SL_HIT;
     SL-then-Buy (Green candle starting below Buy) => enter Buy and watch remaining days.
   - Next 14 days OHLC prices recorded strictly for ground-truth outcome generation (`trade_outcome` in
     TARGET_HIT / SL_HIT / NEUTRAL and `hold_days` in 1..14; NEUTRAL => 14 days), and NEVER fed to ML features.
4. Separated Per-Setup ML Training & 1Y Holdout Results:
   - Setup 1, Setup 2, Setup 3 datasets & models are separated into models/strategies/ma50/setup_{1,2,3}/
   - Outputs Confusion Matrix (TP / FN / FP / TN), Success Detection Rate %, and 1-Year Portfolio Gain/Loss %.
"""

from __future__ import annotations
import sys
import glob
import math
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("VectorTrade.MA50Strategy")

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from offline import json_manager
from offline.feature_generator import calculate_features, calculate_sector_metrics
from offline.data_cleaner import COLUMN_MAPPING
from offline import global_strategy_service as gss

RAW_DIR = BASE_DIR / "stocks_past_data" / "raw"
MA50_DATA_DIR = BASE_DIR / "5_year_data" / "strategies" / "ma50"
MA50_STATE_DIR = BASE_DIR / "data_store" / "strategies" / "ma50"
MA50_MODELS_DIR = BASE_DIR / "models" / "strategies" / "ma50"
MA50_CFG_FILE = BASE_DIR / "strategies" / "ma50" / "config.json"

for _d in (MA50_DATA_DIR, MA50_STATE_DIR, MA50_MODELS_DIR, MA50_CFG_FILE.parent):
    _d.mkdir(parents=True, exist_ok=True)

MA50_TRAIN_CSV = MA50_DATA_DIR / "train.csv"
MA50_TEST_CSV = MA50_DATA_DIR / "test_1y.csv"
MA50_BACKTEST_30D_CSV = MA50_DATA_DIR / "backtest_30d_1y.csv"
MA50_STATE_FILE = MA50_STATE_DIR / "state.json"
MA50_RESULTS_FILE = MA50_STATE_DIR / "results.json"
MA50_MANIP_PROGRESS_FILE = MA50_STATE_DIR / "manipulation_progress.json"
MA50_TRAIN_PROGRESS_FILE = MA50_STATE_DIR / "training_progress.json"
MA50_BACKTEST_30D_RESULTS_FILE = MA50_STATE_DIR / "backtest_30d_results.json"
MA50_BACKTEST_30D_PROGRESS_FILE = MA50_STATE_DIR / "backtest_30d_progress.json"
MA50_MODEL_CONFIG_FILE = MA50_MODELS_DIR / "ma50_model_config.json"

DEFAULT_MA50_CONFIG: Dict[str, Any] = {
    "strategy_id": "ma50",
    "name": "50MA Strategy",
    "version": "1.0.0",
    "base_strategy": {
        "ma50_period": 50,
        "ma50_trend_up_min_days": 7,
        "strict_consecutive_7d": True,
        "bb_period": 20,
        "bb_lower_diff_min": -10.0,
        "bb_lower_diff_max": 20.0,
        "candle_green_required": True,
    },
    "setups": {
        "setup_1": {"id": 1, "name": "Setup 1: 50MA Near BB & Low", "min_diff": -10.0, "max_diff": 30.0},
        "setup_2": {"id": 2, "name": "Setup 2: 50MA Below BB / Low", "min_diff_exclusive": 30.0},
        "setup_3": {"id": 3, "name": "Setup 3: 50MA Above Candle", "max_diff_exclusive": -10.0},
    },
    "order_rules": {
        "buy_buffer_inr": 1.0,
        "sl_buffer_inr": 1.0,
        "target_rr_multiple": 2.0,
        "horizon_days": 14,
        "neutral_hold_days": 14,
        "round_trip_cost_pct": 0.15,
    },
    "training": {
        "separate_models_by_setup": True,
        "top_k_features": 40,
        "sub_train_ratio": 0.75,
        "risk_per_trade_pct": 1.0,
        "max_concurrent_positions": 8,
        "max_slot_allocation_pct": 25.0,
    },
}

# Columns explicitly stripped from ML feature matrices (future data, outcomes, identifiers, raw non-stationary levels)
MA50_LEAKAGE_COLS = {
    "Date", "date", "symbol", "sector", "setup_num", "setup_label",
    "buy_price", "sl_price", "target_price", "risk_rupee", "setup_sl_pct",
    "triggered_day1", "day1_tie_breaker", "trade_outcome", "hold_days",
    "exit_price", "net_return_pct", "r_multiple_achieved", "is_success", "is_fail",
}


def get_ma50_config() -> Dict[str, Any]:
    cfg = json_manager.read_json_file(MA50_CFG_FILE, default_val=None)
    if isinstance(cfg, dict) and cfg.get("base_strategy") and cfg.get("order_rules"):
        return cfg
    return DEFAULT_MA50_CONFIG


def get_ma50_state() -> Dict[str, Any]:
    return json_manager.read_json_file(MA50_STATE_FILE, default_val={}) or {}


def get_ma50_results() -> Dict[str, Any]:
    return json_manager.read_json_file(MA50_RESULTS_FILE, default_val={}) or {}


def get_ma50_manipulation_progress() -> Dict[str, Any]:
    return json_manager.read_json_file(
        MA50_MANIP_PROGRESS_FILE,
        default_val={"status": "IDLE", "percentage": 0.0, "message": "Ready"},
    ) or {"status": "IDLE", "percentage": 0.0, "message": "Ready"}


def get_ma50_training_progress() -> Dict[str, Any]:
    return json_manager.read_json_file(
        MA50_TRAIN_PROGRESS_FILE,
        default_val={"status": "IDLE", "percentage": 0.0, "message": "Ready"},
    ) or {"status": "IDLE", "percentage": 0.0, "message": "Ready"}


def get_ma50_backtest_30d_results() -> Dict[str, Any]:
    return json_manager.read_json_file(MA50_BACKTEST_30D_RESULTS_FILE, default_val={}) or {}


def get_ma50_backtest_30d_progress() -> Dict[str, Any]:
    return json_manager.read_json_file(
        MA50_BACKTEST_30D_PROGRESS_FILE,
        default_val={"status": "IDLE", "percentage": 0.0, "message": "Ready"},
    ) or {"status": "IDLE", "percentage": 0.0, "message": "Ready"}


def _update_manip_progress(**kwargs) -> None:
    cur = get_ma50_manipulation_progress()
    cur.update(kwargs)
    cur["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    json_manager.write_json_file(MA50_MANIP_PROGRESS_FILE, cur)


def _update_train_progress(**kwargs) -> None:
    cur = get_ma50_training_progress()
    cur.update(kwargs)
    cur["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    json_manager.write_json_file(MA50_TRAIN_PROGRESS_FILE, cur)


def _update_bt30_progress(**kwargs) -> None:
    cur = get_ma50_backtest_30d_progress()
    cur.update(kwargs)
    cur["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    json_manager.write_json_file(MA50_BACKTEST_30D_PROGRESS_FILE, cur)


def _compute_ma50_setup_features(df_in: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Computes scale-invariant 50MA setup & structural risk features strictly from information up to Day t."""
    df = gss._compute_engineered_features(df_in, gss.DEFAULT_GLOBAL_CONFIG["sl_structure"], grouped=False)
    buy_buf = float(cfg["order_rules"].get("buy_buffer_inr", 1.0))
    sl_buf = float(cfg["order_rules"].get("sl_buffer_inr", 1.0))

    atr_p = df["atr_pct"].replace(0, np.nan) if "atr_pct" in df.columns else pd.Series(2.2, index=df.index)
    ma50 = df["ma50"].astype(float)
    low_s = df["low"].astype(float)
    high_s = df["high"].astype(float)
    open_s = df["open"].astype(float)
    close_s = df["close"].astype(float)
    bb_low = df["bb_lower"].astype(float)

    buy_est = high_s + buy_buf
    sl_est = low_s - sl_buf

    df["ma50_slope_7d_pct"] = ((ma50 - ma50.shift(7)) / ma50.shift(7).replace(0, np.nan) * 100.0).clip(-15.0, 25.0)
    df["ma50_slope_1d_pct"] = ((ma50 - ma50.shift(1)) / ma50.shift(1).replace(0, np.nan) * 100.0).clip(-5.0, 5.0)
    df["setup_dist_low_bb_pct"] = ((low_s - bb_low) / close_s.replace(0, np.nan) * 100.0).clip(-20.0, 20.0)
    df["setup_dist_low_ma50_pct"] = ((low_s - ma50) / close_s.replace(0, np.nan) * 100.0).clip(-30.0, 30.0)
    df["setup_dist_low_bb_atr"] = (df["setup_dist_low_bb_pct"] / atr_p).clip(-8.0, 8.0)
    df["setup_dist_low_ma50_atr"] = (df["setup_dist_low_ma50_pct"] / atr_p).clip(-10.0, 12.0)
    df["setup_risk_pct"] = ((buy_est - sl_est) / buy_est.replace(0, np.nan) * 100.0).clip(0.2, 25.0)
    df["setup_risk_atr"] = (df["setup_risk_pct"] / atr_p).clip(0.1, 8.0)
    df["setup_body_pct"] = ((close_s - open_s) / close_s.replace(0, np.nan) * 100.0).clip(0.0, 20.0)
    df["setup_upper_wick_pct"] = ((high_s - close_s) / close_s.replace(0, np.nan) * 100.0).clip(0.0, 15.0)
    df["setup_lower_wick_pct"] = ((open_s - low_s) / close_s.replace(0, np.nan) * 100.0).clip(0.0, 15.0)
    return df


def _classify_setup(diff_low_ma50: float, cfg: Dict[str, Any]) -> Tuple[int, str]:
    s_cfg = cfg["setups"]
    s1 = s_cfg["setup_1"]
    s2 = s_cfg["setup_2"]
    if float(s1["min_diff"]) <= diff_low_ma50 <= float(s1["max_diff"]):
        return 1, str(s1["name"])
    if diff_low_ma50 > float(s2["min_diff_exclusive"]):
        return 2, str(s2["name"])
    return 3, str(s_cfg["setup_3"]["name"])


def _extract_triggered_setups_for_stock(
    df_feat: pd.DataFrame,
    sym: str,
    cfg: Dict[str, Any],
    horizon_override: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """
    Applies Base 50MA rule -> classifies Setups 1/2/3 -> validates Day-1 Buy range & tie-breaker ->
    records N-day forward prices (`fwd_d1_*`..`fwd_dN_*`) and derives `trade_outcome` & `hold_days`.
    Returns: (triggered_records, total_base_count, no_trigger_count)
    """
    base_cfg = cfg["base_strategy"]
    ord_cfg = cfg["order_rules"]

    min_up_days = int(base_cfg.get("ma50_trend_up_min_days", 7))
    strict_7d = bool(base_cfg.get("strict_consecutive_7d", True))
    bb_min = float(base_cfg.get("bb_lower_diff_min", -10.0))
    bb_max = float(base_cfg.get("bb_lower_diff_max", 20.0))
    buy_buf = float(ord_cfg.get("buy_buffer_inr", 1.0))
    sl_buf = float(ord_cfg.get("sl_buffer_inr", 1.0))
    rr_mult = float(ord_cfg.get("target_rr_multiple", 2.0))
    horizon = int(horizon_override if horizon_override is not None else ord_cfg.get("horizon_days", 14))
    cost_pct = float(ord_cfg.get("round_trip_cost_pct", 0.15))

    ma50 = df_feat["ma50"].astype(float)
    low_s = df_feat["low"].astype(float)
    high_s = df_feat["high"].astype(float)
    open_s = df_feat["open"].astype(float)
    close_s = df_feat["close"].astype(float)
    bb_low = df_feat["bb_lower"].astype(float)

    if strict_7d:
        ma50_up = pd.Series(True, index=df_feat.index)
        for k in range(min_up_days):
            ma50_up &= (ma50.shift(k) > ma50.shift(k + 1))
    else:
        ma50_up = (ma50 > ma50.shift(min_up_days)) & (ma50 > ma50.shift(1))

    dist_bb = low_s - bb_low
    is_green = (close_s > open_s) if base_cfg.get("candle_green_required", True) else pd.Series(True, index=df_feat.index)
    is_base = ma50_up & (dist_bb >= bb_min) & (dist_bb <= bb_max) & is_green
    base_idxs = np.where(is_base.values)[0]

    o_arr = open_s.values
    h_arr = high_s.values
    l_arr = low_s.values
    c_arr = close_s.values
    ma50_arr = ma50.values
    n = len(df_feat)

    records: List[Dict[str, Any]] = []
    total_base = 0
    no_trigger_cnt = 0

    for i in base_idxs:
        # Require full 14-day forward window so ground-truth 14D outcome & hold_days are 100% observed
        if i + horizon >= n:
            continue
        total_base += 1

        buy = round(float(h_arr[i] + buy_buf), 2)
        sl = round(float(l_arr[i] - sl_buf), 2)
        risk = round(buy - sl, 2)
        if risk <= 0 or buy <= 0:
            continue
        target = round(buy + rr_mult * risk, 2)

        # Day 1 check: Does Day 1 price range include Buy?
        o1, h1, l1, c1 = float(o_arr[i + 1]), float(h_arr[i + 1]), float(l_arr[i + 1]), float(c_arr[i + 1])
        if not (l1 <= buy <= h1):
            no_trigger_cnt += 1
            continue

        # Day 1 tie-breaker when BOTH Buy & SL fall inside Day 1 range
        outcome = "NEUTRAL"
        hold_days = horizon
        exit_px = float(c_arr[i + horizon])
        tie_info = "BUY_ONLY_DAY1"

        if l1 <= sl:
            # Buy then SL: price opened at/above Buy, or bearish red Day 1 bar (Open -> High(Buy) -> Low(SL) -> Close)
            buy_then_sl = (o1 >= buy) or (c1 < o1)
            if buy_then_sl:
                outcome = "SL_HIT"
                hold_days = 1
                exit_px = sl
                tie_info = "BUY_THEN_SL_DAY1_FAIL"
            else:
                # SL happened first on lower wick before rallying through Buy on green Day 1 candle
                tie_info = "SL_BEFORE_BUY_DAY1_WATCH_FWD"
                if h1 >= target:
                    outcome = "TARGET_HIT"
                    hold_days = 1
                    exit_px = target
        elif h1 >= target:
            outcome = "TARGET_HIT"
            hold_days = 1
            exit_px = target

        # Watch Days 2..14 if not decided on Day 1
        if outcome == "NEUTRAL":
            for d in range(2, horizon + 1):
                ld, hd = float(l_arr[i + d]), float(h_arr[i + d])
                if ld <= sl:
                    outcome = "SL_HIT"
                    hold_days = d
                    exit_px = sl
                    break
                if hd >= target:
                    outcome = "TARGET_HIT"
                    hold_days = d
                    exit_px = target
                    break

        net_ret_pct = round(((exit_px - buy) / buy) * 100.0 - cost_pct, 2)
        r_mult = round((exit_px - buy) / risk, 2)
        diff_ma50 = float(l_arr[i] - ma50_arr[i])
        setup_num, setup_label = _classify_setup(diff_ma50, cfg)

        rec = df_feat.iloc[i].to_dict()
        rec["symbol"] = sym
        rec["setup_num"] = setup_num
        rec["setup_label"] = setup_label
        rec["buy_price"] = buy
        rec["sl_price"] = sl
        rec["target_price"] = target
        rec["risk_rupee"] = risk
        rec["setup_sl_pct"] = round((risk / buy) * 100.0, 2)
        rec["triggered_day1"] = 1
        rec["day1_tie_breaker"] = tie_info
        rec["trade_outcome"] = outcome
        rec["hold_days"] = int(hold_days)
        rec["exit_price"] = round(exit_px, 2)
        rec["net_return_pct"] = net_ret_pct
        rec["r_multiple_achieved"] = r_mult
        rec["is_success"] = 1 if outcome == "TARGET_HIT" else 0
        rec["is_fail"] = 1 if outcome == "SL_HIT" else 0

        # Record next 14 days OHLC prices in CSV strictly for ground-truth audit (NEVER passed into ML X)
        for d in range(1, horizon + 1):
            rec[f"fwd_d{d}_open"] = round(float(o_arr[i + d]), 2)
            rec[f"fwd_d{d}_high"] = round(float(h_arr[i + d]), 2)
            rec[f"fwd_d{d}_low"] = round(float(l_arr[i + d]), 2)
            rec[f"fwd_d{d}_close"] = round(float(c_arr[i + d]), 2)

        records.append(rec)

    return records, total_base, no_trigger_cnt


def run_ma50_data_manipulation(force: bool = False) -> Dict[str, Any]:
    """
    50MA Strategy Step 2 (Data Manipulation):
    1. Reads 5-year raw OHLCV data from 5_year_data/raw/.
    2. Computes features + filters strictly for 50MA Setups (1/2/3), validates Day-1 Buy/SL trigger,
       records next 14 days OHLC prices, generates `trade_outcome` (TARGET_HIT/SL_HIT/NEUTRAL) and `hold_days`.
    3. Saves unified & separated setup datasets into 5_year_data/strategies/ma50/ (`train.csv` & `test_1y.csv`
       split strictly at max_date - 1 year).
    """
    start_time = time.time()
    cfg = get_ma50_config()
    raw_files = sorted(glob.glob(str(RAW_DIR / "*_data.csv")))
    total_files = len(raw_files)

    if total_files == 0:
        err = "No raw stock CSV files found in stocks_past_data/raw/. Run Data Download first."
        _update_manip_progress(status="ERROR", percentage=0.0, message=err, error=err)
        return {"status": "ERROR", "message": err}

    state = get_ma50_state()
    last_dl_date = json_manager.get_last_downloaded_date() or ""
    if (
        not force
        and state.get("manipulation_status") == "COMPLETED"
        and state.get("last_manipulation_date") == last_dl_date
        and MA50_TRAIN_CSV.exists()
        and MA50_TEST_CSV.exists()
    ):
        msg = f"50MA setup datasets already prepared up to {last_dl_date}."
        _update_manip_progress(status="COMPLETED", percentage=100.0, message=msg, current_index=total_files, total_stocks=total_files)
        return {"status": "SUCCESS", "skipped": True, "message": msg, "state": state}

    _update_manip_progress(
        status="RUNNING",
        phase="Sector Benchmark & Feature Generation",
        percentage=5.0,
        current_index=0,
        total_stocks=total_files,
        message=f"Extracting 50MA Base Setups & 14D outcomes across {total_files} raw stocks...",
        error="",
    )

    sector_pivot = calculate_sector_metrics(RAW_DIR)
    all_records: List[Dict[str, Any]] = []
    max_raw_dates: List[str] = []
    total_base_seen = 0
    total_no_trig = 0

    for idx, fpath in enumerate(raw_files, start=1):
        sym = Path(fpath).name.replace("_data.csv", "").upper()
        if idx == 1 or idx % 15 == 0 or idx == total_files:
            pct = round(10.0 + (idx / total_files) * 70.0, 1)
            _update_manip_progress(
                status="RUNNING",
                phase="Filtering 50MA Setups & 14D Resolution",
                current_stock=sym,
                current_index=idx,
                total_stocks=total_files,
                percentage=pct,
                message=f"Scanning 50MA Setups + 14D Target/SL/Neutral on {sym} ({idx}/{total_files})...",
                elapsed_seconds=round(time.time() - start_time, 1),
            )
        try:
            df = pd.read_csv(fpath)
            if len(df) < 75:
                continue
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
            if not df.empty:
                max_raw_dates.append(df["Date"].max().strftime("%Y-%m-%d"))

            df_idx = df.set_index("Date")
            df_feat = calculate_features(df_idx, sector_pivot).reset_index()
            df_feat["date"] = pd.to_datetime(df_feat["Date"]).dt.strftime("%Y-%m-%d")
            df_feat["symbol"] = sym
            df_feat["sector"] = df_feat.get("Sector", "Unknown")
            df_feat = df_feat.rename(columns=COLUMN_MAPPING)
            df_feat = df_feat.loc[:, ~df_feat.columns.duplicated(keep="first")].copy()
            df_feat.replace([np.inf, -np.inf], np.nan, inplace=True)
            df_feat = _compute_ma50_setup_features(df_feat, cfg)

            recs, b_cnt, nt_cnt = _extract_triggered_setups_for_stock(df_feat, sym, cfg)
            all_records.extend(recs)
            total_base_seen += b_cnt
            total_no_trig += nt_cnt
        except Exception as e:
            logger.debug(f"[MA50 Manip] Skipping {sym}: {e}")

    if not all_records:
        err = "Zero triggered 50MA setup trades could be extracted from raw CSVs."
        _update_manip_progress(status="ERROR", percentage=0.0, message=err, error=err)
        return {"status": "ERROR", "message": err}

    _update_manip_progress(
        status="SAVING",
        phase="Splitting 1-Year Holdout & Saving Separated Setup CSVs",
        percentage=88.0,
        message="Saving train.csv, test_1y.csv, and setup_1 / setup_2 / setup_3 splits into 5_year_data/strategies/ma50/...",
        elapsed_seconds=round(time.time() - start_time, 1),
    )

    full_df = pd.DataFrame(all_records).sort_values(["date", "symbol"]).reset_index(drop=True)
    data_as_of_str = max(max_raw_dates) if max_raw_dates else str(full_df["date"].max())
    cutoff_dt = gss._subtract_one_year(pd.Timestamp(data_as_of_str))
    cutoff_str = cutoff_dt.strftime("%Y-%m-%d")

    train_df = full_df[full_df["date"] <= cutoff_str].copy()
    test_1y_df = full_df[full_df["date"] > cutoff_str].copy()

    if len(train_df) < 20 or len(test_1y_df) < 5:
        all_dates = sorted(full_df["date"].unique())
        split_idx = max(1, int(len(all_dates) * 0.8))
        cutoff_str = str(all_dates[split_idx - 1])
        train_df = full_df[full_df["date"] <= cutoff_str].copy()
        test_1y_df = full_df[full_df["date"] > cutoff_str].copy()

    train_df.to_csv(MA50_TRAIN_CSV, index=False)
    test_1y_df.to_csv(MA50_TEST_CSV, index=False)

    # Separately persist setup_1, setup_2, setup_3 CSVs cleanly inside 5_year_data/strategies/ma50/
    setup_split_counts: Dict[str, Dict[str, int]] = {}
    for snum in (1, 2, 3):
        s_tr = train_df[train_df["setup_num"] == snum]
        s_te = test_1y_df[test_1y_df["setup_num"] == snum]
        s_tr.to_csv(MA50_DATA_DIR / f"setup_{snum}_train.csv", index=False)
        s_te.to_csv(MA50_DATA_DIR / f"setup_{snum}_test_1y.csv", index=False)
        setup_split_counts[f"setup_{snum}"] = {
            "train_rows": int(len(s_tr)),
            "test_1y_rows": int(len(s_te)),
            "test_target_hit": int((s_te["trade_outcome"] == "TARGET_HIT").sum()),
            "test_sl_hit": int((s_te["trade_outcome"] == "SL_HIT").sum()),
            "test_neutral": int((s_te["trade_outcome"] == "NEUTRAL").sum()),
        }

    feat_cols = [c for c in _get_clean_feature_cols(train_df)]
    duration = round(time.time() - start_time, 2)
    today_str = datetime.now().strftime("%Y-%m-%d")

    new_state = {
        **state,
        "strategy_id": "ma50",
        "manipulation_status": "COMPLETED",
        "last_manipulation_date": last_dl_date or data_as_of_str,
        "last_manipulation_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_as_of_date": data_as_of_str,
        "cutoff_date": cutoff_str,
        "stocks_count": int(full_df["symbol"].nunique()),
        "total_base_setups_seen": int(total_base_seen),
        "skipped_no_day1_trigger": int(total_no_trig),
        "total_triggered_setups": int(len(full_df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_1y_df)),
        "train_start_date": str(train_df["date"].min()),
        "train_end_date": str(train_df["date"].max()),
        "test_start_date": str(test_1y_df["date"].min()),
        "test_end_date": str(test_1y_df["date"].max()),
        "features_count": int(len(feat_cols)),
        "setup_split_counts": setup_split_counts,
        "train_csv_path": str(MA50_TRAIN_CSV),
        "test_csv_path": str(MA50_TEST_CSV),
        "horizon_days": int(cfg["order_rules"].get("horizon_days", 14)),
        "manipulation_duration_seconds": duration,
        "updated_at": today_str,
    }
    json_manager.write_json_file(MA50_STATE_FILE, new_state)

    msg = (
        f"50MA Data Manipulation completed in {duration:.1f}s: {len(full_df):,} triggered setups "
        f"(Train={len(train_df):,}, 1Y Test={len(test_1y_df):,}; {total_no_trig:,} non-triggered Day-1 skipped)."
    )
    _update_manip_progress(
        status="COMPLETED",
        phase="Done",
        percentage=100.0,
        current_index=total_files,
        total_stocks=total_files,
        message=msg,
        elapsed_seconds=duration,
        state=new_state,
    )
    return {"status": "SUCCESS", "message": msg, "state": new_state}


def _get_clean_feature_cols(df: pd.DataFrame) -> List[str]:
    excluded = set(gss.GLOBAL_EXCLUDED_COLS) | set(gss.NON_STATIONARY_COLS) | MA50_LEAKAGE_COLS
    return sorted([
        c for c in df.columns
        if c not in excluded
        and not c.startswith(("fwd_", "target_", "_"))
        and pd.api.types.is_numeric_dtype(df[c])
        and bool(df[c].notna().any())
    ])


def _train_and_calibrate_single_setup(
    s_tr: pd.DataFrame,
    feats: List[str],
    top_k: int,
    sub_ratio: float,
    seed: int,
) -> Dict[str, Any]:
    """
    Trains separated ML ensemble (XGBoost + ExtraTrees + SL-Safe Classifier + Expected-R Regressor)
    for ONE setup. Prunes noisy features to Top-30 and calibrates (prob_th, ev_th) strictly on
    chronological sub_tr -> sub_val inside s_tr (ZERO leakage to test_1y.csv).
    """
    dates = sorted(s_tr["date"].astype(str).unique())
    selected_feats = list(feats)

    def _fit_bundle(df_fit: pd.DataFrame, feat_list: List[str]):
        imp = SimpleImputer(strategy="median", keep_empty_features=True)
        scl = StandardScaler()
        X_m = scl.fit_transform(imp.fit_transform(df_fit[feat_list]))
        y_succ = df_fit["is_success"].astype(int).values
        y_safe = (1 - df_fit["is_fail"].astype(int).values)
        y_ev = df_fit["r_multiple_achieved"].astype(float).values
        n = len(df_fit)
        mcw = min(30, max(4, n // 20))

        m_xgb = xgb.XGBClassifier(
            n_estimators=140,
            max_depth=3,
            learning_rate=0.02,
            min_child_weight=mcw,
            subsample=0.70,
            colsample_bytree=0.55,
            reg_alpha=3.0,
            reg_lambda=8.0,
            tree_method="hist",
            random_state=seed,
            eval_metric="logloss",
            n_jobs=4,
        )
        m_et = ExtraTreesClassifier(
            n_estimators=220,
            max_depth=6,
            min_samples_leaf=mcw,
            max_features=0.30,
            random_state=seed + 10,
            n_jobs=4,
        )
        m_safe = xgb.XGBClassifier(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.02,
            min_child_weight=mcw,
            subsample=0.70,
            colsample_bytree=0.55,
            reg_alpha=3.0,
            reg_lambda=8.0,
            tree_method="hist",
            random_state=seed + 20,
            eval_metric="logloss",
            n_jobs=4,
        )
        m_ev = xgb.XGBRegressor(
            n_estimators=120,
            max_depth=2,
            learning_rate=0.025,
            min_child_weight=mcw,
            subsample=0.70,
            colsample_bytree=0.50,
            reg_lambda=8.0,
            tree_method="hist",
            random_state=seed + 30,
            n_jobs=4,
        )

        y_succ_fit = np.where(np.arange(n) == 0, 1 - y_succ[0], y_succ) if len(np.unique(y_succ)) < 2 else y_succ
        y_safe_fit = np.where(np.arange(n) == 0, 1 - y_safe[0], y_safe) if len(np.unique(y_safe)) < 2 else y_safe
        m_xgb.fit(X_m, y_succ_fit)
        m_et.fit(X_m, y_succ_fit)
        m_safe.fit(X_m, y_safe_fit)
        m_ev.fit(X_m, y_ev)
        return imp, scl, m_xgb, m_et, m_safe, m_ev

    def _score_bundle(bundle, df_ev: pd.DataFrame, feat_list: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        imp, scl, m_xgb, m_et, m_safe, m_ev = bundle
        X_e = scl.transform(imp.transform(df_ev[feat_list]))
        prob = (
            0.45 * m_xgb.predict_proba(X_e)[:, 1]
            + 0.35 * m_et.predict_proba(X_e)[:, 1]
            + 0.20 * m_safe.predict_proba(X_e)[:, 1]
        )
        ev = m_ev.predict(X_e)
        return prob, ev

    calibrated_th = 0.36
    calibrated_ev_th = -0.05
    if len(dates) >= 12 and len(s_tr) >= 100:
        d_cut = dates[int(len(dates) * sub_ratio)]
        sub_tr = s_tr[s_tr["date"].astype(str) <= d_cut]
        sub_val = s_tr[s_tr["date"].astype(str) > d_cut]
        if len(sub_tr) >= 40 and len(sub_val) >= 15:
            prune_k = min(30, top_k)
            if len(selected_feats) > prune_k and sub_tr["is_success"].nunique() >= 2:
                imp_r = SimpleImputer(strategy="median", keep_empty_features=True)
                X_r = imp_r.fit_transform(sub_tr[selected_feats])
                m_r = xgb.XGBClassifier(
                    n_estimators=100,
                    max_depth=3,
                    learning_rate=0.04,
                    min_child_weight=min(15, max(2, len(sub_tr) // 30)),
                    tree_method="hist",
                    random_state=seed,
                    n_jobs=4,
                ).fit(X_r, sub_tr["is_success"].astype(int).values)
                selected_feats = sorted([
                    f for f, _ in sorted(zip(selected_feats, m_r.feature_importances_), key=lambda x: x[1], reverse=True)[:prune_k]
                ])

            b_val = _fit_bundle(sub_tr, selected_feats)
            p_val, ev_val = _score_bundle(b_val, sub_val, selected_feats)

            best_obj = -1e9
            y_val_out = sub_val["trade_outcome"].values
            y_val_r = sub_val["r_multiple_achieved"].values
            for q in (0.45, 0.55, 0.65, 0.75, 0.85, 0.92):
                th_p = float(np.quantile(p_val, q))
                for th_e in (-0.05, 0.0, 0.08, 0.16):
                    mask = (p_val >= th_p) & (ev_val >= th_e)
                    cnt = int(mask.sum())
                    if cnt < max(5, int(len(sub_val) * 0.05)):
                        continue
                    net_r = float(y_val_r[mask].sum())
                    prec = float((y_val_out[mask] == "TARGET_HIT").mean())
                    obj = net_r + 20.0 * (prec - 0.30)
                    if obj > best_obj:
                        best_obj = obj
                        calibrated_th = th_p
                        calibrated_ev_th = th_e

    final_bundle = _fit_bundle(s_tr, selected_feats)
    return {
        "bundle": final_bundle,
        "features": selected_feats,
        "threshold": round(float(calibrated_th), 4),
        "ev_threshold": round(float(calibrated_ev_th), 4),
    }


def _score_with_setup_bundle(bundle_info: Dict[str, Any], df_ev: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    imp, scl, m_xgb, m_et, m_safe, m_ev = bundle_info["bundle"]
    feat_list = bundle_info["features"]
    for col in feat_list:
        if col not in df_ev.columns:
            df_ev = df_ev.copy()
            df_ev[col] = np.nan
    X_e = scl.transform(imp.transform(df_ev[feat_list]))
    prob = (
        0.45 * m_xgb.predict_proba(X_e)[:, 1]
        + 0.35 * m_et.predict_proba(X_e)[:, 1]
        + 0.20 * m_safe.predict_proba(X_e)[:, 1]
    )
    return prob, m_ev.predict(X_e)


def _simulate_ma50_portfolio(
    df_eval: pd.DataFrame,
    risk_per_trade_pct: float = 1.0,
    max_positions: int = 8,
    max_slot_alloc_pct: float = 25.0,
) -> Dict[str, Any]:
    """
    Chronological bar-by-bar 1-Year Portfolio simulation taking ONLY model-selected trades (`model_take == 1`),
    holding each position for exact observed `hold_days` (`1..14`) and realizing exact `net_return_pct`.
    """
    all_dates = sorted(df_eval["date"].astype(str).unique())
    if not all_dates:
        return {"end_of_year_gain_pct": 0.0, "max_drawdown_pct": 0.0, "sim_trades": 0, "equity_curve": [], "executed_keys": set()}

    takes = df_eval[df_eval["model_take"] == 1].copy()
    takes_by_date = (
        {
            str(dt): grp.sort_values("ml_prob", ascending=False).to_dict("records")
            for dt, grp in takes.groupby("date", sort=False)
        }
        if not takes.empty
        else {}
    )

    cash = 100.0
    open_pos: List[Dict[str, Any]] = []
    peak_eq = 100.0
    max_dd = 0.0
    equity_curve: List[Dict[str, Any]] = []
    executed_keys = set()
    sim_trades = 0
    sim_wins = 0

    for d_idx, dt in enumerate(all_dates):
        still_open: List[Dict[str, Any]] = []
        for pos in open_pos:
            if d_idx >= pos["exit_idx"]:
                ret_pct = float(pos["net_return_pct"])
                cash += pos["invested"] * (1.0 + ret_pct / 100.0)
                if ret_pct > 0:
                    sim_wins += 1
            else:
                still_open.append(pos)
        open_pos = still_open

        active_syms = {p["symbol"] for p in open_pos}
        free_slots = max_positions - len(open_pos)
        if free_slots > 0 and dt in takes_by_date:
            for cand in takes_by_date[dt]:
                if free_slots <= 0:
                    break
                sym = str(cand["symbol"])
                if sym in active_syms:
                    continue
                cur_eq = cash + sum(p["invested"] for p in open_pos)
                sl_pct = max(0.8, float(cand.get("setup_sl_pct", 2.0)))
                target_alloc = min(max_slot_alloc_pct, (risk_per_trade_pct / sl_pct) * 100.0)
                alloc_amt = min(cash, cur_eq * (target_alloc / 100.0))
                if alloc_amt < 1.0:
                    continue
                cash -= alloc_amt
                hold_d = max(1, int(cand.get("hold_days", 1)))
                # Trade resolves hold_d sessions after setup signal date
                open_pos.append({
                    "symbol": sym,
                    "invested": alloc_amt,
                    "exit_idx": d_idx + hold_d,
                    "net_return_pct": float(cand["net_return_pct"]),
                })
                active_syms.add(sym)
                free_slots -= 1
                sim_trades += 1
                executed_keys.add((str(cand["date"]), sym, int(cand["setup_num"])))

        total_eq = cash + sum(p["invested"] for p in open_pos)
        if total_eq > peak_eq:
            peak_eq = total_eq
        dd = ((peak_eq - total_eq) / peak_eq) * 100.0 if peak_eq > 0 else 0.0
        if dd > max_dd:
            max_dd = dd
        equity_curve.append({
            "time": dt,
            "equity_pct": round(total_eq - 100.0, 2),
            "drawdown_pct": round(-dd, 2),
        })

    # Settle any positions still open at window end using their observed return
    for pos in open_pos:
        ret_pct = float(pos["net_return_pct"])
        cash += pos["invested"] * (1.0 + ret_pct / 100.0)
        if ret_pct > 0:
            sim_wins += 1

    return {
        "end_of_year_gain_pct": round(cash - 100.0, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "sim_trades": int(sim_trades),
        "sim_win_rate_pct": round((sim_wins / sim_trades) * 100.0, 2) if sim_trades else 0.0,
        "equity_curve": equity_curve,
        "executed_keys": executed_keys,
    }


def _compute_confusion_metrics(df_sub: pd.DataFrame) -> Dict[str, Any]:
    total = int(len(df_sub))
    actual_succ = df_sub[df_sub["trade_outcome"] == "TARGET_HIT"]
    actual_fail = df_sub[df_sub["trade_outcome"] == "SL_HIT"]
    actual_neu = df_sub[df_sub["trade_outcome"] == "NEUTRAL"]

    pred_succ_df = df_sub[df_sub["model_take"] == 1]
    pred_skip_df = df_sub[df_sub["model_take"] == 0]

    # Exact confusion matrix cells
    tp = int((pred_succ_df["trade_outcome"] == "TARGET_HIT").sum())
    fn = int((pred_skip_df["trade_outcome"] == "TARGET_HIT").sum())
    fp_sl = int((pred_succ_df["trade_outcome"] == "SL_HIT").sum())
    fp_neu = int((pred_succ_df["trade_outcome"] == "NEUTRAL").sum())
    fp_total = fp_sl + fp_neu  # Fail / non-target predicted as success
    tn_sl = int((pred_skip_df["trade_outcome"] == "SL_HIT").sum())
    tn_neu = int((pred_skip_df["trade_outcome"] == "NEUTRAL").sum())
    tn_total = tn_sl + tn_neu

    success_total = int(len(actual_succ))
    fail_total = int(len(actual_fail))
    neutral_total = int(len(actual_neu))
    pred_take_total = int(len(pred_succ_df))

    # % of ACTUAL successful trades the model successfully detected: TP / (TP + FN)
    success_detection_pct = round((tp / success_total) * 100.0, 2) if success_total else 0.0
    # Precision when model says TAKE: TP / Pred_Success
    take_precision_pct = round((tp / pred_take_total) * 100.0, 2) if pred_take_total else 0.0
    # Overall binary accuracy on decided SL vs TARGET trades: (TP + TN_SL) / (TP + FN + FP_SL + TN_SL)
    decided_total = tp + fn + fp_sl + tn_sl
    decided_acc_pct = round(((tp + tn_sl) / decided_total) * 100.0, 2) if decided_total else 0.0

    avg_hold_all = round(float(df_sub["hold_days"].mean()), 2) if total else 0.0
    avg_hold_take = round(float(pred_succ_df["hold_days"].mean()), 2) if pred_take_total else 0.0
    avg_ret_take = round(float(pred_succ_df["net_return_pct"].mean()), 2) if pred_take_total else 0.0
    sum_ret_1pct_r = round(float(pred_succ_df["r_multiple_achieved"].sum()), 2) if pred_take_total else 0.0
    sum_ret_unfiltered_r = round(float(df_sub["r_multiple_achieved"].sum()), 2) if total else 0.0

    return {
        "total_trades": total,
        "actual_success_target_hit": success_total,
        "actual_fail_sl_hit": fail_total,
        "actual_neutral": neutral_total,
        "model_predicted_success_count": pred_take_total,
        "model_predicted_fail_skip_count": int(len(pred_skip_df)),
        "tp_success_detected": tp,
        "fn_success_missed": fn,
        "fp_fail_predicted_success": fp_sl,
        "fp_neutral_predicted_success": fp_neu,
        "fp_non_success_predicted_success": fp_total,
        "tn_fail_rejected": tn_sl,
        "tn_neutral_rejected": tn_neu,
        "tn_non_success_rejected": tn_total,
        "success_detection_rate_pct": success_detection_pct,
        "take_precision_pct": take_precision_pct,
        "decided_classification_accuracy_pct": decided_acc_pct,
        "avg_hold_days_all": avg_hold_all,
        "avg_hold_days_suggested": avg_hold_take,
        "avg_net_return_suggested_pct": avg_ret_take,
        "net_1r_gain_suggested_pct": sum_ret_1pct_r,
        "net_1r_gain_unfiltered_pct": sum_ret_unfiltered_r,
    }


def run_ma50_model_training(force: bool = True) -> Dict[str, Any]:
    """
    50MA Strategy Step 3 (Separated Setup Model Training & 1-Year Holdout Evaluation):
    Loads separated Setup 1 / Setup 2 / Setup 3 train splits, trains dedicated models under
    models/strategies/ma50/setup_{1,2,3}/ (without any future/14D columns), evaluates unseen
    test_1y.csv, computes exact Confusion Matrix + Detection % + Overall 1Y Gain/Loss %,
    and saves results.json.
    """
    start_time = time.time()
    cfg = get_ma50_config()
    train_cfg = cfg["training"]

    if not MA50_TRAIN_CSV.exists() or not MA50_TEST_CSV.exists():
        err = "50MA train.csv / test_1y.csv not found. Run 50MA Data Manipulation first."
        _update_train_progress(status="ERROR", percentage=0.0, message=err, error=err)
        return {"status": "ERROR", "message": err}

    _update_train_progress(
        status="TRAINING",
        phase="Loading Separated 50MA Setup Splits",
        percentage=10.0,
        message="Loading 50MA Train & 1-Year Holdout Setup CSVs (Setup 1, 2, 3)...",
        error="",
    )

    # Prefer explicit per-setup CSVs when present; fall back cleanly to unified train/test sliced by setup_num
    train_all = pd.read_csv(MA50_TRAIN_CSV, low_memory=False)
    test_all = pd.read_csv(MA50_TEST_CSV, low_memory=False)
    if len(train_all) < 10 or len(test_all) < 3:
        err = f"Insufficient 50MA setup rows (train={len(train_all)}, test={len(test_all)})."
        _update_train_progress(status="ERROR", percentage=0.0, message=err, error=err)
        return {"status": "ERROR", "message": err}

    base_feats = [c for c in _get_clean_feature_cols(train_all) if c in test_all.columns]
    top_k = int(train_cfg.get("top_k_features", 40))
    sub_ratio = float(train_cfg.get("sub_train_ratio", 0.75))

    eval_frames: List[pd.DataFrame] = []
    setup_configs_saved: Dict[str, Any] = {}
    per_setup_summary: Dict[str, Dict[str, Any]] = {}

    # Shared fallback model trained only on train_all in case a synthetic setup slice has < 8 train rows
    fallback_bundle = _train_and_calibrate_single_setup(train_all, base_feats, top_k=top_k, sub_ratio=sub_ratio, seed=100)

    for snum in (1, 2, 3):
        pct = 20.0 + snum * 20.0
        _update_train_progress(
            status="TRAINING",
            phase=f"Training Separated Model for Setup {snum}/3",
            percentage=pct,
            message=f"Pruning leakage-free features & training XGB/HGB/LR models for 50MA Setup {snum}...",
            elapsed_seconds=round(time.time() - start_time, 1),
        )

        s_tr_path = MA50_DATA_DIR / f"setup_{snum}_train.csv"
        s_te_path = MA50_DATA_DIR / f"setup_{snum}_test_1y.csv"
        s_tr = pd.read_csv(s_tr_path, low_memory=False) if s_tr_path.exists() else train_all[train_all["setup_num"] == snum].copy()
        s_te = pd.read_csv(s_te_path, low_memory=False) if s_te_path.exists() else test_all[test_all["setup_num"] == snum].copy()

        setup_dir = MA50_MODELS_DIR / f"setup_{snum}"
        setup_dir.mkdir(parents=True, exist_ok=True)

        if len(s_tr) >= 12:
            trained = _train_and_calibrate_single_setup(s_tr, base_feats, top_k=top_k, sub_ratio=sub_ratio, seed=100 + snum)
        else:
            trained = fallback_bundle

        imp, scl, m_xgb, m_et, m_safe, m_ev = trained["bundle"]
        joblib.dump(m_xgb, setup_dir / "xgb_model.pkl")
        joblib.dump(m_et, setup_dir / "et_model.pkl")
        joblib.dump(m_safe, setup_dir / "sl_safe_model.pkl")
        joblib.dump(m_ev, setup_dir / "ev_model.pkl")
        joblib.dump(imp, setup_dir / "imputer.pkl")
        joblib.dump(scl, setup_dir / "scaler.pkl")
        (setup_dir / "features.txt").write_text("\n".join(trained["features"]), encoding="utf-8")

        setup_configs_saved[f"setup_{snum}"] = {
            "setup_num": snum,
            "train_rows": int(len(s_tr)),
            "test_rows": int(len(s_te)),
            "features_count": int(len(trained["features"])),
            "threshold": trained["threshold"],
            "ev_threshold": trained.get("ev_threshold", -0.05),
        }

        if not s_te.empty:
            s_te = s_te.copy()
            probs, ev_preds = _score_with_setup_bundle(trained, s_te)
            s_te["ml_prob"] = probs
            s_te["ml_ev"] = ev_preds
            take_mask = (probs >= float(trained["threshold"])) & (ev_preds >= float(trained.get("ev_threshold", -0.05)))
            if int(take_mask.sum()) == 0 and len(s_te) <= 10:
                take_mask = probs >= float(np.median(probs))
            s_te["model_take"] = take_mask.astype(int)
            eval_frames.append(s_te)
            per_setup_summary[f"setup_{snum}"] = _compute_confusion_metrics(s_te)
        else:
            per_setup_summary[f"setup_{snum}"] = _compute_confusion_metrics(pd.DataFrame(columns=["trade_outcome", "model_take", "hold_days", "net_return_pct", "r_multiple_achieved"]))

    model_cfg_payload = {
        "strategy_id": "ma50",
        "version": cfg.get("version", "1.0.0"),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "separate_models_by_setup": True,
        "setups": setup_configs_saved,
    }
    json_manager.write_json_file(MA50_MODEL_CONFIG_FILE, model_cfg_payload)

    _update_train_progress(
        status="EVALUATING",
        phase="Computing Confusion Matrix & 1Y Portfolio Gain",
        percentage=90.0,
        message="Simulating 1-Year Chronological Portfolio & generating confusion matrix report...",
        elapsed_seconds=round(time.time() - start_time, 1),
    )

    eval_df = pd.concat(eval_frames, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    overall_cm = _compute_confusion_metrics(eval_df)

    # Also compute unfiltered baseline gain % across all setups vs ML-filtered portfolio gain %
    df_unfilt = eval_df.copy()
    df_unfilt["model_take"] = 1
    sim_unfiltered = _simulate_ma50_portfolio(
        df_unfilt,
        risk_per_trade_pct=float(train_cfg.get("risk_per_trade_pct", 1.0)),
        max_positions=int(train_cfg.get("max_concurrent_positions", 8)),
        max_slot_alloc_pct=float(train_cfg.get("max_slot_allocation_pct", 25.0)),
    )
    sim_ml = _simulate_ma50_portfolio(
        eval_df,
        risk_per_trade_pct=float(train_cfg.get("risk_per_trade_pct", 1.0)),
        max_positions=int(train_cfg.get("max_concurrent_positions", 8)),
        max_slot_alloc_pct=float(train_cfg.get("max_slot_allocation_pct", 25.0)),
    )

    # Build per-setup portfolio simulation gains too
    for snum in (1, 2, 3):
        sub_ev = eval_df[eval_df["setup_num"] == snum]
        if not sub_ev.empty:
            s_sim = _simulate_ma50_portfolio(
                sub_ev,
                risk_per_trade_pct=float(train_cfg.get("risk_per_trade_pct", 1.0)),
                max_positions=int(train_cfg.get("max_concurrent_positions", 8)),
                max_slot_alloc_pct=float(train_cfg.get("max_slot_allocation_pct", 25.0)),
            )
            per_setup_summary[f"setup_{snum}"]["portfolio_gain_pct"] = s_sim["end_of_year_gain_pct"]
            per_setup_summary[f"setup_{snum}"]["max_drawdown_pct"] = s_sim["max_drawdown_pct"]
            per_setup_summary[f"setup_{snum}"]["sim_trades"] = s_sim["sim_trades"]
        else:
            per_setup_summary[f"setup_{snum}"]["portfolio_gain_pct"] = 0.0
            per_setup_summary[f"setup_{snum}"]["max_drawdown_pct"] = 0.0
            per_setup_summary[f"setup_{snum}"]["sim_trades"] = 0

    executed_keys = sim_ml["executed_keys"]
    eval_df["is_sim_trade"] = [
        (str(r["date"]), str(r["symbol"]), int(r["setup_num"])) in executed_keys
        for _, r in eval_df.iterrows()
    ]

    trade_rows: List[Dict[str, Any]] = []
    for _, r in eval_df.sort_values(["date", "ml_prob"], ascending=[False, False]).head(350).iterrows():
        trade_rows.append({
            "date": str(r["date"]),
            "symbol": str(r["symbol"]),
            "setup_num": int(r["setup_num"]),
            "buy_price": round(float(r["buy_price"]), 2),
            "sl_price": round(float(r["sl_price"]), 2),
            "target_price": round(float(r["target_price"]), 2),
            "ml_prob_pct": round(float(r["ml_prob"]) * 100.0, 1),
            "model_prediction": "SUCCESS (TAKE)" if int(r["model_take"]) == 1 else "NOT SUCCESS (SKIP)",
            "model_take": int(r["model_take"]),
            "trade_outcome": str(r["trade_outcome"]),
            "hold_days": int(r["hold_days"]),
            "net_return_pct": round(float(r["net_return_pct"]), 2),
            "r_multiple_achieved": round(float(r["r_multiple_achieved"]), 2),
            "is_sim_trade": bool(r["is_sim_trade"]),
        })

    prev_state = get_ma50_state()
    today_str = datetime.now().strftime("%Y-%m-%d")
    now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    duration = round(time.time() - start_time, 2)

    summary = {
        **overall_cm,
        "end_of_year_gain_pct": sim_ml["end_of_year_gain_pct"],
        "max_drawdown_pct": sim_ml["max_drawdown_pct"],
        "sim_total_trades": sim_ml["sim_trades"],
        "sim_win_rate_pct": sim_ml["sim_win_rate_pct"],
        "unfiltered_baseline_gain_pct": sim_unfiltered["end_of_year_gain_pct"],
        "unfiltered_baseline_max_dd_pct": sim_unfiltered["max_drawdown_pct"],
    }

    results_payload: Dict[str, Any] = {
        "strategy_id": "ma50",
        "strategy_name": "50MA Strategy (Separated Setups 1/2/3)",
        "model_version": cfg.get("version", "1.0.0"),
        "models_dir": str(MA50_MODELS_DIR),
        "last_trained_date": today_str,
        "last_trained_timestamp": now_ts,
        "cutoff_date": prev_state.get("cutoff_date", ""),
        "test_start_date": str(eval_df["date"].min()),
        "test_end_date": str(eval_df["date"].max()),
        "stocks_tested": int(eval_df["symbol"].nunique()),
        "horizon_days": int(cfg["order_rules"].get("horizon_days", 14)),
        "duration_seconds": duration,
        "summary": summary,
        "per_setup_summary": per_setup_summary,
        "setup_model_configs": setup_configs_saved,
        "equity_curve": sim_ml["equity_curve"],
        "trade_rows": trade_rows,
    }
    json_manager.write_json_file(MA50_RESULTS_FILE, results_payload)

    prev_state.update({
        "training_status": "COMPLETED",
        "last_trained_date": today_str,
        "last_trained_timestamp": now_ts,
        "models_dir": str(MA50_MODELS_DIR),
        "training_duration_seconds": duration,
    })
    json_manager.write_json_file(MA50_STATE_FILE, prev_state)

    msg = (
        f"50MA Separated Models trained into models/strategies/ma50/: "
        f"1Y Gain {sim_ml['end_of_year_gain_pct']:+.2f}% (vs Unfiltered {sim_unfiltered['end_of_year_gain_pct']:+.2f}%) | "
        f"Detected {overall_cm['tp_success_detected']}/{overall_cm['actual_success_target_hit']} winners "
        f"({overall_cm['success_detection_rate_pct']:.1f}%) | MaxDD -{sim_ml['max_drawdown_pct']:.2f}%."
    )
    _update_train_progress(
        status="COMPLETED",
        phase="Done",
        percentage=100.0,
        message=msg,
        elapsed_seconds=duration,
        last_trained_date=today_str,
    )
    return {"status": "SUCCESS", "message": msg, "results": results_payload, "state": prev_state}


def _summarize_pure_backtest_slice(df_sub: pd.DataFrame, risk_pct: float = 1.0) -> Dict[str, Any]:
    total = int(len(df_sub))
    if total == 0:
        return {
            "total_trades": 0,
            "target_hit": 0,
            "sl_hit": 0,
            "neutral": 0,
            "win_rate_all_pct": 0.0,
            "win_rate_decided_pct": 0.0,
            "avg_hold_days": 0.0,
            "avg_net_return_pct": 0.0,
            "total_net_r": 0.0,
            "portfolio_gain_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sim_trades": 0,
        }

    wins = int((df_sub["trade_outcome"] == "TARGET_HIT").sum())
    losses = int((df_sub["trade_outcome"] == "SL_HIT").sum())
    neu = int((df_sub["trade_outcome"] == "NEUTRAL").sum())
    decided = wins + losses

    df_sim = df_sub.copy()
    df_sim["model_take"] = 1
    df_sim["ml_prob"] = 1.0
    sim = _simulate_ma50_portfolio(df_sim, risk_per_trade_pct=risk_pct, max_positions=8, max_slot_alloc_pct=25.0)

    return {
        "total_trades": total,
        "target_hit": wins,
        "sl_hit": losses,
        "neutral": neu,
        "win_rate_all_pct": round((wins / total) * 100.0, 2),
        "win_rate_decided_pct": round((wins / decided) * 100.0, 2) if decided else 0.0,
        "avg_hold_days": round(float(df_sub["hold_days"].mean()), 2),
        "avg_net_return_pct": round(float(df_sub["net_return_pct"].mean()), 2),
        "total_net_r": round(float(df_sub["r_multiple_achieved"].sum()), 2),
        "portfolio_gain_pct": sim["end_of_year_gain_pct"],
        "max_drawdown_pct": sim["max_drawdown_pct"],
        "sim_trades": sim["sim_trades"],
    }


def run_ma50_pure_backtest_30d(force: bool = True, horizon_days: int = 30) -> Dict[str, Any]:
    """
    Pure Rule-Based 50MA Backtest over the last 1 year across all stocks (ZERO ML filtering):
    1. Detects all 50MA setups across 5_year_data/raw/.
    2. Validates Day-1 Buy range & SL tie-breaker, watches up to max 30 days (`TARGET_HIT` / `SL_HIT` / `NEUTRAL` at Day 30).
    3. Saves all found last-1Y setups + next 30 days OHLC prices into 5_year_data/strategies/ma50/backtest_30d_1y.csv.
    4. Computes exact portfolio & all-setup backtest metrics into data_store/strategies/ma50/backtest_30d_results.json
       without touching or modifying saved ML models.
    """
    start_time = time.time()
    cfg = get_ma50_config()
    raw_files = sorted(glob.glob(str(RAW_DIR / "*_data.csv")))
    total_files = len(raw_files)

    if total_files == 0:
        err = "No raw stock CSV files found in stocks_past_data/raw/. Run Data Download first."
        _update_bt30_progress(status="ERROR", percentage=0.0, message=err, error=err)
        return {"status": "ERROR", "message": err}

    _update_bt30_progress(
        status="RUNNING",
        phase="Extracting 1-Year 50MA Setups & 30-Day Prices",
        percentage=10.0,
        current_index=0,
        total_stocks=total_files,
        message=f"Scanning all {total_files} stocks for 50MA setups (max {horizon_days}D hold, zero ML)...",
        error="",
    )

    all_records: List[Dict[str, Any]] = []
    max_raw_dates: List[str] = []
    total_base_seen = 0
    total_no_trig = 0

    for idx, fpath in enumerate(raw_files, start=1):
        sym = Path(fpath).name.replace("_data.csv", "").upper()
        if idx == 1 or idx % 20 == 0 or idx == total_files:
            pct = round(10.0 + (idx / total_files) * 70.0, 1)
            _update_bt30_progress(
                status="RUNNING",
                phase="Scanning Setups & Storing Next 30D Prices",
                current_index=idx,
                total_stocks=total_files,
                percentage=pct,
                message=f"Backtesting 50MA 30D horizon on {sym} ({idx}/{total_files})...",
                elapsed_seconds=round(time.time() - start_time, 1),
            )
        try:
            df = pd.read_csv(fpath)
            if len(df) < 80:
                continue
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").reset_index(drop=True)
            if not df.empty:
                max_raw_dates.append(df["Date"].max().strftime("%Y-%m-%d"))

            # Compute exact base indicators needed (MA50 + 20D BB Lower) cleanly without needing sector matrix
            df_calc = pd.DataFrame({
                "date": df["Date"].dt.strftime("%Y-%m-%d"),
                "open": df["Open"].astype(float),
                "high": df["High"].astype(float),
                "low": df["Low"].astype(float),
                "close": df["Close"].astype(float),
                "ma50": df["Close"].astype(float).rolling(50).mean(),
                "bb_lower": df["Close"].astype(float).rolling(20).mean() - 2.0 * df["Close"].astype(float).rolling(20).std(),
            })
            df_calc = df_calc.dropna(subset=["ma50", "bb_lower"]).reset_index(drop=True)
            recs, b_cnt, nt_cnt = _extract_triggered_setups_for_stock(df_calc, sym, cfg, horizon_override=horizon_days)
            all_records.extend(recs)
            total_base_seen += b_cnt
            total_no_trig += nt_cnt
        except Exception as e:
            logger.debug(f"[MA50 30D BT] Skipping {sym}: {e}")

    if not all_records:
        err = "Zero triggered 50MA setups found for 30-day backtest."
        _update_bt30_progress(status="ERROR", percentage=0.0, message=err, error=err)
        return {"status": "ERROR", "message": err}

    full_df = pd.DataFrame(all_records).sort_values(["date", "symbol"]).reset_index(drop=True)
    data_as_of_str = max(max_raw_dates) if max_raw_dates else str(full_df["date"].max())
    cutoff_str = gss._subtract_one_year(pd.Timestamp(data_as_of_str)).strftime("%Y-%m-%d")

    bt_1y_df = full_df[full_df["date"] > cutoff_str].copy()
    if bt_1y_df.empty:
        bt_1y_df = full_df.tail(min(500, len(full_df))).copy()

    # Add setup_sl_pct for accurate 1% risk portfolio sizing
    bt_1y_df["setup_sl_pct"] = np.round((bt_1y_df["risk_rupee"] / bt_1y_df["buy_price"]) * 100.0, 2)

    _update_bt30_progress(
        status="SAVING",
        phase="Saving 1Y Setups + Next 30D Prices CSV",
        percentage=90.0,
        message="Saving backtest_30d_1y.csv & simulating taking ALL 1Y setups...",
        elapsed_seconds=round(time.time() - start_time, 1),
    )

    # Save exact 1-year setups + next 30 days OHLC columns to 5_year_data/strategies/ma50/backtest_30d_1y.csv
    bt_1y_df.to_csv(MA50_BACKTEST_30D_CSV, index=False)

    risk_pct = float(cfg.get("training", {}).get("risk_per_trade_pct", 1.0))
    bt_1y_df["model_take"] = 1
    bt_1y_df["ml_prob"] = 1.0

    # 1. Realistic 8-slot portfolio simulation taking ALL setups
    sim_8slot = _simulate_ma50_portfolio(bt_1y_df, risk_per_trade_pct=risk_pct, max_positions=8, max_slot_alloc_pct=25.0)
    # 2. High-capacity 25-slot portfolio simulation (taking virtually every setup on equal 1% risk)
    sim_unconstrained = _simulate_ma50_portfolio(bt_1y_df, risk_per_trade_pct=risk_pct, max_positions=25, max_slot_alloc_pct=15.0)

    overall_stats = _summarize_pure_backtest_slice(bt_1y_df, risk_pct=risk_pct)
    per_setup: Dict[str, Dict[str, Any]] = {}
    for snum in (1, 2, 3):
        per_setup[f"setup_{snum}"] = _summarize_pure_backtest_slice(bt_1y_df[bt_1y_df["setup_num"] == snum], risk_pct=risk_pct)

    monthly_breakdown: List[Dict[str, Any]] = []
    bt_1y_df["month"] = bt_1y_df["date"].astype(str).str.slice(0, 7)
    for m_str, grp in bt_1y_df.groupby("month"):
        wins_m = int((grp["trade_outcome"] == "TARGET_HIT").sum())
        loss_m = int((grp["trade_outcome"] == "SL_HIT").sum())
        neu_m = int((grp["trade_outcome"] == "NEUTRAL").sum())
        cnt_m = int(len(grp))
        monthly_breakdown.append({
            "month": str(m_str),
            "trades": cnt_m,
            "target_hit": wins_m,
            "sl_hit": loss_m,
            "neutral": neu_m,
            "win_rate_pct": round((wins_m / cnt_m) * 100.0, 2) if cnt_m else 0.0,
            "avg_hold_days": round(float(grp["hold_days"].mean()), 2) if cnt_m else 0.0,
            "avg_ret_pct": round(float(grp["net_return_pct"].mean()), 2) if cnt_m else 0.0,
            "net_r": round(float(grp["r_multiple_achieved"].sum()), 2) if cnt_m else 0.0,
        })

    trade_rows: List[Dict[str, Any]] = []
    for _, r in bt_1y_df.sort_values(["date", "symbol"], ascending=[False, True]).head(400).iterrows():
        trade_rows.append({
            "date": str(r["date"]),
            "symbol": str(r["symbol"]),
            "setup_num": int(r["setup_num"]),
            "buy_price": round(float(r["buy_price"]), 2),
            "sl_price": round(float(r["sl_price"]), 2),
            "target_price": round(float(r["target_price"]), 2),
            "trade_outcome": str(r["trade_outcome"]),
            "hold_days": int(r["hold_days"]),
            "exit_price": round(float(r["exit_price"]), 2),
            "net_return_pct": round(float(r["net_return_pct"]), 2),
            "r_multiple_achieved": round(float(r["r_multiple_achieved"]), 2),
            "day1_tie_breaker": str(r["day1_tie_breaker"]),
        })

    now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    today_str = datetime.now().strftime("%Y-%m-%d")
    duration = round(time.time() - start_time, 2)

    results_payload: Dict[str, Any] = {
        "strategy_id": "ma50",
        "mode": "PURE_RULE_BACKTEST_NO_ML",
        "horizon_days": horizon_days,
        "last_run_date": today_str,
        "last_run_timestamp": now_ts,
        "data_as_of_date": data_as_of_str,
        "cutoff_date": cutoff_str,
        "test_start_date": str(bt_1y_df["date"].min()),
        "test_end_date": str(bt_1y_df["date"].max()),
        "stocks_evaluated": int(bt_1y_df["symbol"].nunique()),
        "csv_path": str(MA50_BACKTEST_30D_CSV),
        "total_base_setups_5y": int(total_base_seen),
        "total_no_trigger_5y": int(total_no_trig),
        "duration_seconds": duration,
        "summary": {
            **overall_stats,
            "portfolio_8slot_gain_pct": sim_8slot["end_of_year_gain_pct"],
            "portfolio_8slot_max_dd_pct": sim_8slot["max_drawdown_pct"],
            "portfolio_8slot_trades": sim_8slot["sim_trades"],
            "portfolio_25slot_gain_pct": sim_unconstrained["end_of_year_gain_pct"],
            "portfolio_25slot_max_dd_pct": sim_unconstrained["max_drawdown_pct"],
            "portfolio_25slot_trades": sim_unconstrained["sim_trades"],
        },
        "per_setup_summary": per_setup,
        "monthly_breakdown": monthly_breakdown,
        "equity_curve": sim_8slot["equity_curve"],
        "trade_rows": trade_rows,
    }
    json_manager.write_json_file(MA50_BACKTEST_30D_RESULTS_FILE, results_payload)

    msg = (
        f"50MA Pure 30D Backtest (No ML) completed in {duration:.1f}s: "
        f"{overall_stats['total_trades']:,} 1Y triggered setups | "
        f"{overall_stats['target_hit']} Target / {overall_stats['sl_hit']} SL / {overall_stats['neutral']} Neutral(30D) | "
        f"8-Slot Gain {sim_8slot['end_of_year_gain_pct']:+.2f}% (MaxDD -{sim_8slot['max_drawdown_pct']:.2f}%) | "
        f"All-Trades Net {overall_stats['total_net_r']:+.1f}R."
    )
    _update_bt30_progress(
        status="COMPLETED",
        phase="Done",
        percentage=100.0,
        current_index=total_files,
        total_stocks=total_files,
        message=msg,
        elapsed_seconds=duration,
        last_run_date=today_str,
    )
    return {"status": "SUCCESS", "message": msg, "results": results_payload}
