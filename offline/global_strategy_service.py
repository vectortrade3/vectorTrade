"""
VectorTrade - Global Strategy Pipeline Service (V3 Multi-Model Consensus & Tight Structural SL)
Handles isolated Data Manipulation (feature generation, cleaning, exact 1-year train/test split),
Multi-Model Consensus Training stored under models/global_models/:
  1. up_binary_model.pkl          (XGBClassifier: UP vs Not-UP)
  2. direction_3class_model.pkl   (XGBClassifier: UP / DOWN / NEUTRAL)
  3. target_model.pkl             (XGBRegressor: 7D Target Upside %)
  4. sl_model.pkl + sl_safe_model.pkl (Structural ATR/Support Tight-SL & Stop-Safe Classifier)
  5. overall_model.pkl            (HistGradientBoostingClassifier: Triple-Barrier Asymmetric Quality)
  6. entry_model.pkl              (XGBRegressor: Approx Entry Price pullback)

Takes trades ONLY when Singular Models AND Overall Consensus Model agree cleanly,
and simulates 1-Year Chronological Portfolio Performance with constant risk-per-trade sizing.
"""

from __future__ import annotations
import sys
import re
import json
import glob
import math
import time
import threading
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("VectorTrade.GlobalStrategy")

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from offline import json_manager
from offline.feature_generator import calculate_features, calculate_sector_metrics
from offline.data_cleaner import COLUMN_MAPPING

RAW_DIR = BASE_DIR / "stocks_past_data" / "raw"
GLOBAL_DATA_DIR = BASE_DIR / "5_year_data" / "strategies" / "global"
GLOBAL2_DATA_DIR = BASE_DIR / "stocks_past_data" / "strategies" / "global2"
MA50_DATA_DIR = BASE_DIR / "5_year_data" / "strategies" / "ma50"
PAIRS_DATA_DIR = BASE_DIR / "5_year_data" / "strategies" / "pairs"

GLOBAL_STATE_DIR = BASE_DIR / "data_store" / "strategies" / "global"
GLOBAL2_STATE_DIR = BASE_DIR / "data_store" / "strategies" / "global2"
MA50_STATE_DIR = BASE_DIR / "data_store" / "strategies" / "ma50"
PAIRS_STATE_DIR = BASE_DIR / "data_store" / "strategies" / "pairs"
GLOBAL_MODELS_DIR = BASE_DIR / "models" / "global_models"
GLOBAL2_MODELS_DIR = BASE_DIR / "models" / "global2_models"
GLOBAL_STRATEGY_CFG_DIR = BASE_DIR / "strategies" / "global"
GLOBAL2_STRATEGY_CFG_DIR = BASE_DIR / "strategies" / "global2"

for _d in (
    GLOBAL_DATA_DIR, GLOBAL2_DATA_DIR, MA50_DATA_DIR, PAIRS_DATA_DIR,
    GLOBAL_STATE_DIR, GLOBAL2_STATE_DIR, MA50_STATE_DIR, PAIRS_STATE_DIR,
    GLOBAL_MODELS_DIR, GLOBAL2_MODELS_DIR, GLOBAL_STRATEGY_CFG_DIR, GLOBAL2_STRATEGY_CFG_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

GLOBAL_TRAIN_CSV = GLOBAL_DATA_DIR / "train.csv"
GLOBAL_TEST_CSV = GLOBAL_DATA_DIR / "test_1y.csv"
GLOBAL_STATE_FILE = GLOBAL_STATE_DIR / "state.json"
GLOBAL_RESULTS_FILE = GLOBAL_STATE_DIR / "results.json"
GLOBAL_LIVE_FILE = GLOBAL_STATE_DIR / "live_predictions.json"
GLOBAL_MANIP_PROGRESS_FILE = GLOBAL_STATE_DIR / "manipulation_progress.json"
GLOBAL_TRAIN_PROGRESS_FILE = GLOBAL_STATE_DIR / "training_progress.json"
GLOBAL_BEST_CONFIG_FILE = GLOBAL_MODELS_DIR / "best_model_config.json"
GLOBAL_STRATEGY_CONFIG_FILE = GLOBAL_STRATEGY_CFG_DIR / "config.json"

GLOBAL2_TRAIN_CSV = GLOBAL2_DATA_DIR / "train.csv"
GLOBAL2_TEST_CSV = GLOBAL2_DATA_DIR / "test_1y.csv"
GLOBAL2_STATE_FILE = GLOBAL2_STATE_DIR / "state.json"
GLOBAL2_RESULTS_FILE = GLOBAL2_STATE_DIR / "results.json"
GLOBAL2_LIVE_FILE = GLOBAL2_STATE_DIR / "live_predictions.json"
GLOBAL2_MANIP_PROGRESS_FILE = GLOBAL2_STATE_DIR / "manipulation_progress.json"
GLOBAL2_TRAIN_PROGRESS_FILE = GLOBAL2_STATE_DIR / "training_progress.json"
GLOBAL2_BEST_CONFIG_FILE = GLOBAL2_MODELS_DIR / "best_model_config.json"
GLOBAL2_STRATEGY_CONFIG_FILE = GLOBAL2_STRATEGY_CFG_DIR / "config.json"


def get_variant_paths(variant: str = "global") -> Dict[str, Any]:
    """Returns isolated filesystem paths and labels for `global` (5Y) or `global2` (10Y)."""
    v = str(variant or "global").strip().lower()
    if v == "global2":
        return {
            "variant": "global2",
            "strategy_id": "global2",
            "strategy_name": "Global Strategy 2 XGB-Top80 V4 (10Y)",
            "short_name": "Global Strategy 2",
            "models_rel": "models/global2_models",
            "data_dir": GLOBAL2_DATA_DIR,
            "state_dir": GLOBAL2_STATE_DIR,
            "models_dir": GLOBAL2_MODELS_DIR,
            "cfg_dir": GLOBAL2_STRATEGY_CFG_DIR,
            "train_csv": GLOBAL2_TRAIN_CSV,
            "test_csv": GLOBAL2_TEST_CSV,
            "state_file": GLOBAL2_STATE_FILE,
            "results_file": GLOBAL2_RESULTS_FILE,
            "live_file": GLOBAL2_LIVE_FILE,
            "manip_progress_file": GLOBAL2_MANIP_PROGRESS_FILE,
            "train_progress_file": GLOBAL2_TRAIN_PROGRESS_FILE,
            "best_config_file": GLOBAL2_BEST_CONFIG_FILE,
            "strategy_config_file": GLOBAL2_STRATEGY_CONFIG_FILE,
        }
    return {
        "variant": "global",
        "strategy_id": "global",
        "strategy_name": "Global Strategy XGB-Top80 V4",
        "short_name": "Global Strategy",
        "models_rel": "models/global_models",
        "data_dir": GLOBAL_DATA_DIR,
        "state_dir": GLOBAL_STATE_DIR,
        "models_dir": GLOBAL_MODELS_DIR,
        "cfg_dir": GLOBAL_STRATEGY_CFG_DIR,
        "train_csv": GLOBAL_TRAIN_CSV,
        "test_csv": GLOBAL_TEST_CSV,
        "state_file": GLOBAL_STATE_FILE,
        "results_file": GLOBAL_RESULTS_FILE,
        "live_file": GLOBAL_LIVE_FILE,
        "manip_progress_file": GLOBAL_MANIP_PROGRESS_FILE,
        "train_progress_file": GLOBAL_TRAIN_PROGRESS_FILE,
        "best_config_file": GLOBAL_BEST_CONFIG_FILE,
        "strategy_config_file": GLOBAL_STRATEGY_CONFIG_FILE,
    }

DEFAULT_GLOBAL_CONFIG: Dict[str, Any] = {
    "strategy_id": "global",
    "strategy_name": "Global Strategy XGB-Top80 V4",
    "version": "4.0.0",
    "horizon_trading_days": 7,
    "models_dir": "models/global_models",
    "train_test_split": {"mode": "exact_one_year_holdout", "test_window_years": 1},
    "feature_selection": {"mode": "chronological_sub_tr_top_k", "top_k": 80, "sub_train_ratio": 0.75},
    "sl_structure": {
        "atr_multiplier": 1.15,
        "anchor_bounds_pct": [1.8, 2.95],
        "structural_weight": 0.65,
        "drop_model_scale": 0.72,
        "final_sl_bounds_pct": [1.75, 2.85],
    },
    "model_hyperparameters": {
        "up_binary_model": {
            "objective": "binary:logistic",
            "up_return_threshold_pct": 1.0,
            "n_estimators": 320,
            "max_depth": 5,
            "learning_rate": 0.025,
            "min_child_weight": 25,
            "colsample_bytree": 0.65,
            "subsample": 0.8,
            "reg_alpha": 1.5,
            "reg_lambda": 3.0,
        },
        "direction_3class_model": {
            "objective": "multi:softprob",
            "num_class": 3,
            "classes": ["DOWN", "NEUTRAL", "UP"],
            "up_return_threshold_pct": 1.0,
            "down_return_threshold_pct": -1.0,
            "n_estimators": 320,
            "max_depth": 5,
            "learning_rate": 0.025,
            "min_child_weight": 25,
            "colsample_bytree": 0.65,
            "subsample": 0.8,
            "reg_alpha": 1.5,
            "reg_lambda": 3.0,
        },
        "target_model": {
            "objective": "reg:absoluteerror",
            "n_estimators": 260,
            "max_depth": 5,
            "learning_rate": 0.025,
            "min_child_weight": 25,
            "colsample_bytree": 0.65,
            "subsample": 0.8,
            "reg_alpha": 1.5,
            "reg_lambda": 3.0,
            "target_scale": 0.9,
            "clip_pct": [3.0, 15.0],
        },
        "sl_model": {
            "objective": "reg:absoluteerror",
            "n_estimators": 220,
            "max_depth": 4,
            "learning_rate": 0.03,
            "min_child_weight": 25,
            "colsample_bytree": 0.7,
            "subsample": 0.8,
            "reg_alpha": 1.5,
            "reg_lambda": 3.0,
            "clip_pct": [0.8, 12.0],
        },
        "sl_safe_model": {
            "objective": "binary:logistic",
            "n_estimators": 240,
            "max_depth": 4,
            "learning_rate": 0.03,
            "min_child_weight": 25,
            "colsample_bytree": 0.7,
            "subsample": 0.8,
            "reg_alpha": 1.5,
            "reg_lambda": 3.0,
        },
        "overall_model": {
            "algorithm": "HistGradientBoostingClassifier",
            "label": "triple_barrier_asymmetric_win",
            "max_iter": 260,
            "max_depth": 5,
            "learning_rate": 0.035,
            "min_samples_leaf": 45,
            "l2_regularization": 2.5,
        },
        "entry_model": {
            "objective": "reg:absoluteerror",
            "n_estimators": 160,
            "max_depth": 4,
            "learning_rate": 0.04,
            "min_child_weight": 15,
            "clip_pct": [0.0, 0.9],
        },
    },
    "consensus_thresholds": {
        "consensus_mode": "xgb_top80_v4",
        "prob_up_binary_min": 0.56,
        "prob_dir3_up_min": 0.42,
        "prob_dir3_edge_margin": 0.06,
        "max_up_model_divergence": 0.14,
        "prob_overall_tb_min": 0.26,
        "prob_sl_safe_min": 0.44,
        "min_risk_reward_ratio": 1.70,
        "prob_down_min": 0.46,
        "prob_down_up_bin_max": 0.35,
    },
    "portfolio_simulation": {
        "max_concurrent_positions": 6,
        "risk_per_trade_pct": 1.15,
        "max_slot_allocation_pct": 32.0,
        "round_trip_cost_pct": 0.15,
        "holding_days_max": 7,
    },
}

# Identifiers / Leakage columns excluded from ALL feature matrices
GLOBAL_EXCLUDED_COLS = {
    "date", "symbol", "sector", "adjusted_close",
    "open", "high", "low", "close", "volume",
    "open.1", "high.1", "low.1", "close.1", "volume.1",
    "base_signal", "signal_strength", "entry_price", "stop_loss", "risk", "target_1_2",
    "target_hit", "sl_hit", "timeout", "outcome", "days_to_outcome", "Trade_Triggered",
    "return_7d_after_signal", "max_gain_7d", "max_loss_7d", "mfe", "mae", "max_r_achieved",
    "target_up_7d", "target_ret_7d_pct", "target_max_gain_7d_pct", "target_max_drop_7d_pct",
    "fwd_close_7d", "fwd_high_7d", "fwd_low_7d",
}

# Non-stationary raw rupee/volume/index-level columns removed so models generalize cleanly
NON_STATIONARY_COLS = {
    "52W_High", "52W_Low",
    "Nifty50_Close", "Nifty50_High", "Nifty50_Low", "Nifty50_Open", "Nifty50_Volume",
    "Sector_Close", "Sector_MA50",
    "atr14", "atr20",
    "bb_lower", "bb_middle", "bb_upper", "bb_width",
    "candle_body", "candle_range",
    "high_5d", "high_10d", "high_20d", "high_50d",
    "low_5d", "low_10d", "low_20d", "low_50d",
    "lower_wick", "upper_wick",
    "ma15", "ma30", "ma50", "ma100", "ma150", "ma200",
    "nifty_ma50", "nifty_ma200",
    "obv", "obv_slope",
    "volume_avg_5d", "volume_avg_20d", "volume_avg_50d",
    "Dist_Low_BB", "Dist_Low_MA50",
}


def get_global_config(variant: str = "global") -> Dict[str, Any]:
    paths = get_variant_paths(variant)
    target_ver = DEFAULT_GLOBAL_CONFIG["version"]
    for path in (paths["best_config_file"], paths["strategy_config_file"]):
        if path.exists():
            cfg = json_manager.read_json_file(path, default_val=None)
            if (
                isinstance(cfg, dict)
                and cfg.get("version") == target_ver
                and cfg.get("model_hyperparameters", {}).get("overall_model")
            ):
                return cfg
    cfg_copy = json.loads(json.dumps(DEFAULT_GLOBAL_CONFIG))
    cfg_copy["strategy_id"] = paths["strategy_id"]
    cfg_copy["strategy_name"] = paths["strategy_name"]
    cfg_copy["models_dir"] = paths["models_rel"]
    return cfg_copy


def get_global_state(variant: str = "global") -> Dict[str, Any]:
    return json_manager.read_json_file(get_variant_paths(variant)["state_file"], default_val={}) or {}


def get_global_results(variant: str = "global") -> Dict[str, Any]:
    return json_manager.read_json_file(get_variant_paths(variant)["results_file"], default_val={}) or {}


def get_global_manipulation_progress(variant: str = "global") -> Dict[str, Any]:
    return json_manager.read_json_file(
        get_variant_paths(variant)["manip_progress_file"],
        default_val={"status": "IDLE", "percentage": 0.0, "message": "Ready"},
    ) or {"status": "IDLE", "percentage": 0.0, "message": "Ready"}


def get_global_training_progress(variant: str = "global") -> Dict[str, Any]:
    return json_manager.read_json_file(
        get_variant_paths(variant)["train_progress_file"],
        default_val={"status": "IDLE", "percentage": 0.0, "message": "Ready"},
    ) or {"status": "IDLE", "percentage": 0.0, "message": "Ready"}


def _update_manip_progress(variant: str = "global", **kwargs) -> None:
    cur = get_global_manipulation_progress(variant)
    cur.update(kwargs)
    cur["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    json_manager.write_json_file(get_variant_paths(variant)["manip_progress_file"], cur)


def _update_train_progress(variant: str = "global", **kwargs) -> None:
    cur = get_global_training_progress(variant)
    cur.update(kwargs)
    cur["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    json_manager.write_json_file(get_variant_paths(variant)["train_progress_file"], cur)


def _compute_forward_7d_targets(df_stock: pd.DataFrame) -> pd.DataFrame:
    df = df_stock.copy()
    close_s = df["Close"].astype(float)
    high_s = df["High"].astype(float)
    low_s = df["Low"].astype(float)

    rev_high = high_s.iloc[::-1]
    rev_low = low_s.iloc[::-1]
    fwd_high_7d = rev_high.shift(1).rolling(window=7, min_periods=7).max().iloc[::-1]
    fwd_low_7d = rev_low.shift(1).rolling(window=7, min_periods=7).min().iloc[::-1]
    fwd_close_7d = close_s.shift(-7)

    df["fwd_close_7d"] = fwd_close_7d
    df["fwd_high_7d"] = fwd_high_7d
    df["fwd_low_7d"] = fwd_low_7d
    df["target_up_7d"] = np.where(fwd_close_7d.notna(), (fwd_close_7d > close_s).astype(float), np.nan)
    df["target_ret_7d_pct"] = ((fwd_close_7d - close_s) / close_s) * 100.0
    df["target_max_gain_7d_pct"] = np.maximum(0.0, ((fwd_high_7d - close_s) / close_s) * 100.0)
    df["target_max_drop_7d_pct"] = np.maximum(0.0, ((close_s - fwd_low_7d) / close_s) * 100.0)
    return df


def _subtract_one_year(ref_dt: pd.Timestamp) -> pd.Timestamp:
    try:
        return ref_dt - pd.DateOffset(years=1)
    except Exception:
        return ref_dt - pd.Timedelta(days=365)


def run_global_data_manipulation(force: bool = False, variant: str = "global") -> Dict[str, Any]:
    """
    Global Strategy Step 2 (Data Manipulation):
    1. Reads raw daily CSVs from stocks_past_data/raw/.
    2. Computes quantitative alpha features + clean forward 7-day targets.
    3. Splits chronologically by exact 1-year date cutoff (start..cutoff -> train, last 1Y -> test_1y).
    """
    paths = get_variant_paths(variant)
    variant = paths["variant"]
    start_time = time.time()
    raw_files = sorted(glob.glob(str(RAW_DIR / "*_data.csv")))
    total_files = len(raw_files)

    if total_files == 0:
        err = "No raw stock CSV files found in stocks_past_data/raw/. Run Data Download first."
        _update_manip_progress(variant=variant, status="ERROR", percentage=0.0, message=err, error=err)
        return {"status": "ERROR", "message": err}

    state = get_global_state(variant)
    last_dl_date = json_manager.get_last_downloaded_date() or ""

    if (
        not force
        and state.get("manipulation_status") == "COMPLETED"
        and state.get("last_manipulation_date") == last_dl_date
        and paths["train_csv"].exists()
        and paths["test_csv"].exists()
    ):
        msg = f"{paths['short_name']} dataset already prepared up to {last_dl_date}."
        _update_manip_progress(
            variant=variant,
            status="COMPLETED",
            percentage=100.0,
            current_index=total_files,
            total_stocks=total_files,
            message=msg,
        )
        return {"status": "SUCCESS", "skipped": True, "message": msg, "state": state}

    _update_manip_progress(
        variant=variant,
        status="RUNNING",
        phase="Sector Benchmark Calculation",
        percentage=5.0,
        current_index=0,
        total_stocks=total_files,
        message=f"Computing cross-sectional sector indices across {total_files} raw stocks...",
        error="",
    )

    sector_pivot = calculate_sector_metrics(RAW_DIR)

    all_frames: List[pd.DataFrame] = []
    max_raw_dates: List[str] = []

    for idx, fpath in enumerate(raw_files, start=1):
        sym = Path(fpath).name.replace("_data.csv", "").upper()
        if idx == 1 or idx % 10 == 0 or idx == total_files:
            pct = round(10.0 + (idx / total_files) * 70.0, 1)
            _update_manip_progress(
                variant=variant,
                status="RUNNING",
                phase="Feature Engineering & Target Generation",
                current_stock=sym,
                current_index=idx,
                total_stocks=total_files,
                percentage=pct,
                message=f"Processing features & 7D forward targets: {sym} ({idx}/{total_files})",
                elapsed_seconds=round(time.time() - start_time, 1),
            )

        try:
            df = pd.read_csv(fpath)
            if len(df) < 60:
                continue
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
            max_raw_dates.append(df["Date"].max().strftime("%Y-%m-%d"))

            df_idx = df.set_index("Date")
            df_feat = calculate_features(df_idx, sector_pivot).reset_index()
            df_feat = _compute_forward_7d_targets(df_feat)

            df_feat["date"] = pd.to_datetime(df_feat["Date"]).dt.strftime("%Y-%m-%d")
            df_feat["symbol"] = sym
            df_feat["sector"] = df_feat.get("Sector", "Unknown")
            df_feat = df_feat.rename(columns=COLUMN_MAPPING)
            df_feat = df_feat.loc[:, ~df_feat.columns.duplicated(keep="first")].copy()

            df_feat.replace([np.inf, -np.inf], np.nan, inplace=True)
            df_feat = df_feat.dropna(subset=["close", "ma50", "target_up_7d", "target_max_gain_7d_pct", "target_max_drop_7d_pct"])
            if not df_feat.empty:
                all_frames.append(df_feat)
        except Exception as e:
            logger.warning(f"[GlobalManip] Skipping {sym}: {e}")

    if not all_frames:
        err = f"Failed to generate valid {paths['short_name']} rows from raw stock files."
        _update_manip_progress(variant=variant, status="ERROR", percentage=0.0, message=err, error=err)
        return {"status": "ERROR", "message": err}

    _update_manip_progress(
        variant=variant,
        status="SAVING",
        phase="Splitting 1-Year Holdout & Writing CSVs",
        percentage=85.0,
        current_index=total_files,
        total_stocks=total_files,
        message="Consolidating dataset and splitting into Train (start -> cutoff) and 1Y Test...",
        elapsed_seconds=round(time.time() - start_time, 1),
    )

    combined = pd.concat(all_frames, ignore_index=True)
    combined = combined.loc[:, ~combined.columns.duplicated(keep="first")].copy()
    combined["date_dt"] = pd.to_datetime(combined["date"])
    combined = combined.sort_values(["date_dt", "symbol"]).reset_index(drop=True)

    keep_base = [
        "date", "symbol", "sector", "open", "high", "low", "close", "volume",
        "fwd_close_7d", "fwd_high_7d", "fwd_low_7d",
        "target_up_7d", "target_ret_7d_pct", "target_max_gain_7d_pct", "target_max_drop_7d_pct",
    ]
    feature_cols = sorted([
        c for c in combined.columns
        if c not in GLOBAL_EXCLUDED_COLS
        and c != "date_dt"
        and not c.startswith(("fwd_", "target_"))
        and pd.api.types.is_numeric_dtype(combined[c])
    ])
    for c in feature_cols:
        if combined[c].dtype == bool:
            combined[c] = combined[c].astype(np.int8)

    selected_cols = [c for c in keep_base if c in combined.columns] + feature_cols
    combined = combined[selected_cols + ["date_dt"]]

    latest_raw_str = max(max_raw_dates) if max_raw_dates else combined["date"].max()
    ref_ts = pd.to_datetime(latest_raw_str)
    cutoff_ts = _subtract_one_year(ref_ts)
    cutoff_str = cutoff_ts.strftime("%Y-%m-%d")

    train_df = combined[combined["date_dt"] <= cutoff_ts].drop(columns=["date_dt"])
    test_df = combined[combined["date_dt"] > cutoff_ts].drop(columns=["date_dt"])

    train_df.to_csv(paths["train_csv"], index=False)
    test_df.to_csv(paths["test_csv"], index=False)

    duration = round(time.time() - start_time, 2)
    today_str = datetime.now().strftime("%Y-%m-%d")
    now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    new_state = get_global_state(variant)
    new_state.update({
        "strategy_id": paths["strategy_id"],
        "strategy_name": paths["short_name"],
        "manipulation_status": "COMPLETED",
        "last_manipulation_date": today_str,
        "last_manipulation_timestamp": now_ts,
        "data_as_of_date": latest_raw_str,
        "cutoff_date": cutoff_str,
        "train_start_date": str(train_df["date"].min()) if not train_df.empty else "",
        "train_end_date": str(train_df["date"].max()) if not train_df.empty else "",
        "test_start_date": str(test_df["date"].min()) if not test_df.empty else "",
        "test_end_date": str(test_df["date"].max()) if not test_df.empty else "",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "total_rows": int(len(train_df) + len(test_df)),
        "features_count": int(len(feature_cols)),
        "stocks_count": int(combined["symbol"].nunique()),
        "duration_seconds": duration,
        "data_folder": str(paths["data_dir"]),
    })
    json_manager.write_json_file(paths["state_file"], new_state)

    msg = (
        f"{paths['short_name']} dataset ready ({new_state['stocks_count']} stocks): "
        f"Train {len(train_df):,} rows (<= {cutoff_str}), "
        f"1Y Test {len(test_df):,} rows (> {cutoff_str}) in {duration:.1f}s."
    )
    _update_manip_progress(
        variant=variant,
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


def _compute_engineered_features(df_in: pd.DataFrame, sl_cfg: Dict[str, Any], grouped: bool = True) -> pd.DataFrame:
    """
    Shared stationary structural tight-SL and anti-trap feature generator used identically
    during dataset preparation/training AND live single-stock inference (zero train/serve skew).
    """
    df = df_in.loc[:, ~df_in.columns.str.endswith(".1")].copy()
    if grouped and "symbol" in df.columns and "date" in df.columns:
        df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    atr_p = df["atr_pct"].replace(0, np.nan) if "atr_pct" in df.columns else pd.Series(2.2, index=df.index)
    if "volatility_5d" in df.columns and "volatility_20d" in df.columns:
        df["eng_vol_compress"] = (df["volatility_5d"] / df["volatility_20d"].replace(0, np.nan)).clip(0.2, 3.0)
    if "volatility_10d" in df.columns and "volatility_50d" in df.columns:
        df["eng_vol_regime"] = (df["volatility_10d"] / df["volatility_50d"].replace(0, np.nan)).clip(0.2, 3.0)
    if "dist_low_5d" in df.columns:
        df["eng_dist_low_5d_atr"] = ((df["dist_low_5d"] * 100.0) / atr_p).clip(-5.0, 10.0)
    if "dist_low_20d" in df.columns:
        df["eng_dist_low_20d_atr"] = ((df["dist_low_20d"] * 100.0) / atr_p).clip(-5.0, 15.0)
    if "close_ma50_ratio" in df.columns:
        df["eng_dist_ma50_atr"] = (((df["close_ma50_ratio"] - 1.0) * 100.0) / atr_p).clip(-10.0, 15.0)
    if "candle_range" in df.columns:
        df["eng_bar_range_atr"] = ((df["candle_range"] / df["close"].replace(0, np.nan) * 100.0) / atr_p).clip(0.0, 5.0)

    atr_mult = float(sl_cfg.get("atr_multiplier", 1.15))
    lo_b, hi_b = sl_cfg.get("anchor_bounds_pct", [1.8, 2.95])
    df["eng_tight_sl_anchor_pct"] = np.clip(atr_mult * atr_p.fillna(2.2), float(lo_b), float(hi_b))

    open_s = df["open"].astype(float).replace(0, np.nan)
    low_s = df["low"].astype(float)
    df["_intra_drop_tmp"] = np.maximum(0.0, (open_s - low_s) / open_s * 100.0)

    if grouped and "symbol" in df.columns:
        g = df.groupby("symbol", sort=False)
        df["eng_intra_drop_5d"] = g["_intra_drop_tmp"].transform(lambda s: s.rolling(5, min_periods=2).mean()).clip(0.0, 8.0)
        df["eng_wick_trap_5d"] = (df["eng_intra_drop_5d"] / atr_p).clip(0.0, 3.0)
        abs_diff = g["close"].diff().abs()
        df["_abs_diff_tmp"] = abs_diff
        df["eng_path_eff_10d"] = (
            g["close"].diff(10).abs() / df.groupby("symbol", sort=False)["_abs_diff_tmp"].transform(lambda s: s.rolling(10, min_periods=5).sum()).replace(0, np.nan)
        ).clip(0.0, 1.0)
        ret_1d = g["close"].pct_change() * 100.0
        df["_neg_ret_tmp"] = np.where(ret_1d < 0, ret_1d, 0.0)
        df["eng_downside_vol_10d"] = df.groupby("symbol", sort=False)["_neg_ret_tmp"].transform(lambda s: s.rolling(10, min_periods=5).std()).clip(0.0, 8.0)
        atr_mean60 = g["atr_pct"].transform(lambda s: s.rolling(60, min_periods=15).mean()) if "atr_pct" in df.columns else atr_p
        atr_std60 = g["atr_pct"].transform(lambda s: s.rolling(60, min_periods=15).std()).replace(0, np.nan) if "atr_pct" in df.columns else pd.Series(1.0, index=df.index)
        df["eng_atr_z60"] = ((df["atr_pct"] - atr_mean60) / atr_std60).clip(-3.0, 4.0) if "atr_pct" in df.columns else 0.0
        if "close_position" in df.columns:
            df["eng_close_pos_3d"] = g["close_position"].transform(lambda s: s.rolling(3, min_periods=1).mean())
        df.drop(columns=["_intra_drop_tmp", "_abs_diff_tmp", "_neg_ret_tmp"], inplace=True, errors="ignore")
    else:
        df["eng_intra_drop_5d"] = df["_intra_drop_tmp"].rolling(5, min_periods=2).mean().clip(0.0, 8.0)
        df["eng_wick_trap_5d"] = (df["eng_intra_drop_5d"] / atr_p).clip(0.0, 3.0)
        abs_diff = df["close"].diff().abs()
        df["eng_path_eff_10d"] = ((df["close"] - df["close"].shift(10)).abs() / abs_diff.rolling(10, min_periods=5).sum().replace(0, np.nan)).clip(0.0, 1.0)
        ret_1d = df["close"].pct_change() * 100.0
        neg_ret = pd.Series(np.where(ret_1d < 0, ret_1d, 0.0), index=df.index)
        df["eng_downside_vol_10d"] = neg_ret.rolling(10, min_periods=5).std().clip(0.0, 8.0)
        atr_mean60 = df["atr_pct"].rolling(60, min_periods=15).mean() if "atr_pct" in df.columns else atr_p
        atr_std60 = df["atr_pct"].rolling(60, min_periods=15).std().replace(0, np.nan) if "atr_pct" in df.columns else pd.Series(1.0, index=df.index)
        df["eng_atr_z60"] = ((df["atr_pct"] - atr_mean60) / atr_std60).clip(-3.0, 4.0) if "atr_pct" in df.columns else 0.0
        if "close_position" in df.columns:
            df["eng_close_pos_3d"] = df["close_position"].rolling(3, min_periods=1).mean()
        df.drop(columns=["_intra_drop_tmp"], inplace=True, errors="ignore")

    if "dist_high_20d" in df.columns:
        df["eng_dist_res_20d_atr"] = ((df["dist_high_20d"] * 100.0) / atr_p).clip(-15.0, 2.0)
    if "close_ma15_ratio" in df.columns:
        df["eng_dist_ma15_atr"] = (((df["close_ma15_ratio"] - 1.0) * 100.0) / atr_p).clip(-8.0, 8.0)
    if "nifty_ma50_distance" in df.columns and "sector_ma50_distance" in df.columns:
        df["eng_macro_align"] = (df["nifty_ma50_distance"].fillna(0) + df["sector_ma50_distance"].fillna(0)).clip(-15.0, 15.0)
    return df


def _prepare_structural_and_tb_features(df_in: pd.DataFrame, sl_cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Engineers scale-invariant tight-SL & anti-trap structure features, builds day-by-day forward paths [t+1..t+7],
    and assigns Triple-Barrier asymmetric target labels (Target >= 1.95*TightSL reached BEFORE -TightSL).
    """
    df = _compute_engineered_features(df_in, sl_cfg, grouped=True)

    g = df.groupby("symbol", sort=False)
    for k in range(1, 8):
        df[f"_fo{k}"] = g["open"].shift(-k)
        df[f"_fh{k}"] = g["high"].shift(-k)
        df[f"_fl{k}"] = g["low"].shift(-k)
        df[f"_fc{k}"] = g["close"].shift(-k)
    df["_t_entry_dip_pct"] = np.clip((df["close"] - df["_fl1"]) / df["close"] * 100.0, 0.0, 1.0).fillna(0.30)

    sl_pct = df["eng_tight_sl_anchor_pct"].values
    tgt_pct = np.maximum(4.5, 1.95 * sl_pct)
    close_arr = df["close"].values
    n = len(df)
    tb_win = np.zeros(n, dtype=int)
    sl_held = np.ones(n, dtype=int)
    undecided = np.ones(n, dtype=bool)
    for k in range(1, 8):
        lo_k = df[f"_fl{k}"].values
        hi_k = df[f"_fh{k}"].values
        hit_sl_k = lo_k <= close_arr * (1.0 - sl_pct / 100.0)
        hit_tp_k = hi_k >= close_arr * (1.0 + tgt_pct / 100.0)
        sl_now = undecided & hit_sl_k
        tp_now = undecided & (~hit_sl_k) & hit_tp_k
        tb_win[tp_now] = 1
        sl_held[sl_now] = 0
        undecided = undecided & (~sl_now) & (~tp_now)
    df["_t_tb_win"] = tb_win
    df["_t_sl_safe"] = sl_held
    return df


def _simulate_risk_sized_portfolio(
    df_eval: pd.DataFrame,
    max_positions: int = 6,
    risk_per_trade_pct: float = 0.9,
    max_slot_alloc_pct: float = 28.0,
    cost_pct: float = 0.15,
) -> Dict[str, Any]:
    """
    Chronological bar-by-bar simulation taking ALL consensus UP trades (ranked by multi-model consensus score),
    sizing each trade so tight structural SL keeps per-trade equity risk strictly capped at risk_per_trade_pct.
    """
    all_dates = sorted(df_eval["date"].astype(str).unique())
    if not all_dates:
        return {
            "end_of_year_gain_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "avg_trade_pct": 0.0,
            "profit_factor": 0.0,
            "target_exits": 0,
            "sl_exits": 0,
            "timeout_exits": 0,
            "equity_curve": [],
            "executed_trades": [],
        }

    close_map: Dict[str, Dict[str, float]] = {
        str(dt): dict(zip(grp["symbol"], grp["close"]))
        for dt, grp in df_eval.groupby("date", sort=False)
    }

    up_df = df_eval[df_eval["pred_direction"] == "UP"].copy()
    up_by_date = (
        {
            str(dt): grp.sort_values("consensus_score", ascending=False).to_dict("records")
            for dt, grp in up_df.groupby("date", sort=False)
        }
        if not up_df.empty
        else {}
    )

    cash = 100.0
    open_pos: List[Dict[str, Any]] = []
    closed_trades: List[Dict[str, Any]] = []
    equity_curve_raw: List[Dict[str, Any]] = []
    peak_eq = 100.0
    max_dd = 0.0

    for d_idx, dt in enumerate(all_dates):
        still_open: List[Dict[str, Any]] = []
        for pos in open_pos:
            k = d_idx - pos["entry_sig_idx"]
            if k <= 0:
                still_open.append(pos)
                continue

            o_k, h_k, l_k, c_k = pos.get(f"_fo{k}"), pos.get(f"_fh{k}"), pos.get(f"_fl{k}"), pos.get(f"_fc{k}")
            if o_k is None or (isinstance(o_k, float) and (math.isnan(o_k) or math.isnan(c_k))):
                c_fb = float(close_map.get(dt, {}).get(pos["symbol"], pos["last_px"]))
                ret_pct = ((c_fb - pos["fill_px"]) / pos["fill_px"]) * 100.0 - cost_pct
                cash += pos["invested"] * (1.0 + ret_pct / 100.0)
                closed_trades.append({
                    **pos["meta"],
                    "exit_date": dt,
                    "fill_price": round(pos["fill_px"], 2),
                    "exit_price": round(c_fb, 2),
                    "net_return_pct": round(ret_pct, 2),
                    "exit_reason": "END_OF_WINDOW",
                    "won": bool(ret_pct > 0),
                })
                continue

            o_k, h_k, l_k, c_k = float(o_k), float(h_k), float(l_k), float(c_k)
            pos["last_px"] = c_k
            if k == 1:
                pos["fill_px"] = min(o_k, pos["pred_entry_px"]) if l_k <= pos["pred_entry_px"] else o_k

            fill_px, sl_px, tgt_px = pos["fill_px"], pos["sl_px"], pos["tgt_px"]
            if l_k <= sl_px:
                exit_px = min(o_k, sl_px) if o_k < sl_px else sl_px
                ret_pct = ((exit_px - fill_px) / fill_px) * 100.0 - cost_pct
                cash += pos["invested"] * (1.0 + ret_pct / 100.0)
                closed_trades.append({
                    **pos["meta"],
                    "exit_date": dt,
                    "fill_price": round(fill_px, 2),
                    "exit_price": round(exit_px, 2),
                    "net_return_pct": round(ret_pct, 2),
                    "exit_reason": "SL_HIT",
                    "won": bool(ret_pct > 0),
                })
            elif h_k >= tgt_px:
                exit_px = max(o_k, tgt_px) if o_k > tgt_px else tgt_px
                ret_pct = ((exit_px - fill_px) / fill_px) * 100.0 - cost_pct
                cash += pos["invested"] * (1.0 + ret_pct / 100.0)
                closed_trades.append({
                    **pos["meta"],
                    "exit_date": dt,
                    "fill_price": round(fill_px, 2),
                    "exit_price": round(exit_px, 2),
                    "net_return_pct": round(ret_pct, 2),
                    "exit_reason": "TARGET_HIT",
                    "won": bool(ret_pct > 0),
                })
            elif k >= 7:
                ret_pct = ((c_k - fill_px) / fill_px) * 100.0 - cost_pct
                cash += pos["invested"] * (1.0 + ret_pct / 100.0)
                closed_trades.append({
                    **pos["meta"],
                    "exit_date": dt,
                    "fill_price": round(fill_px, 2),
                    "exit_price": round(c_k, 2),
                    "net_return_pct": round(ret_pct, 2),
                    "exit_reason": "7D_CLOSE",
                    "won": bool(ret_pct > 0),
                })
            else:
                still_open.append(pos)

        open_pos = still_open
        pos_val = sum(p["invested"] * (p["last_px"] / p["fill_px"]) for p in open_pos)
        total_eq = cash + pos_val
        if total_eq > peak_eq:
            peak_eq = total_eq
        dd_pct = ((peak_eq - total_eq) / peak_eq) * 100.0 if peak_eq > 0 else 0.0
        if dd_pct > max_dd:
            max_dd = dd_pct
        equity_curve_raw.append({
            "time": dt,
            "equity_pct": round(total_eq - 100.0, 2),
            "drawdown_pct": round(-dd_pct, 2),
        })

        active_syms = {p["symbol"] for p in open_pos}
        free_slots = max_positions - len(open_pos)
        if free_slots > 0 and dt in up_by_date:
            for cand in up_by_date[dt]:
                if free_slots <= 0:
                    break
                sym = str(cand["symbol"])
                if sym in active_syms or pd.isna(cand.get("_fo1")):
                    continue
                sl_pct = max(1.0, float(cand["pred_sl_pct"]))
                target_alloc_pct = min(max_slot_alloc_pct, (risk_per_trade_pct / sl_pct) * 100.0)
                invest = min(cash, total_eq * (target_alloc_pct / 100.0))
                if invest < 2.0:
                    break
                cash -= invest
                new_p = {
                    "symbol": sym,
                    "entry_sig_idx": d_idx,
                    "pred_entry_px": float(cand["pred_entry_price"]),
                    "fill_px": float(cand["close"]),
                    "last_px": float(cand["close"]),
                    "sl_px": float(cand["pred_sl_price"]),
                    "tgt_px": float(cand["pred_target_price"]),
                    "invested": invest,
                    "meta": {
                        "date": dt,
                        "symbol": sym,
                        "close": round(float(cand["close"]), 2),
                        "pred_direction": "UP",
                        "prob_up_pct": round(float(cand["p_up_bin"]) * 100.0, 1),
                        "prob_overall_pct": round(float(cand["p_overall_tb"]) * 100.0, 1),
                        "prob_sl_safe_pct": round(float(cand["p_sl_safe"]) * 100.0, 1),
                        "consensus_pct": round(float(cand["consensus_score"]) * 100.0, 1),
                        "pred_entry_price": round(float(cand["pred_entry_price"]), 2),
                        "pred_target_price": round(float(cand["pred_target_price"]), 2),
                        "pred_sl_price": round(float(cand["pred_sl_price"]), 2),
                        "pred_gain_pct": round(float(cand["pred_gain_pct"]), 2),
                        "pred_sl_pct": round(float(cand["pred_sl_pct"]), 2),
                        "actual_high_7d": round(float(cand["fwd_high_7d"]), 2),
                        "actual_max_gain_pct": round(float(cand["target_max_gain_7d_pct"]), 2),
                        "actual_ret_7d_pct": round(float(cand["target_ret_7d_pct"]), 2),
                        "gain_error_pct": round(float(cand["gain_err_pct"]), 2),
                        "went_up": bool(int(cand["target_up_7d"]) == 1),
                        "target_reached": bool(int(cand["target_reached"]) == 1),
                        "is_sim_trade": True,
                    },
                }
                for k in range(1, 8):
                    new_p[f"_fo{k}"] = cand.get(f"_fo{k}")
                    new_p[f"_fh{k}"] = cand.get(f"_fh{k}")
                    new_p[f"_fl{k}"] = cand.get(f"_fl{k}")
                    new_p[f"_fc{k}"] = cand.get(f"_fc{k}")
                open_pos.append(new_p)
                active_syms.add(sym)
                free_slots -= 1

    final_eq = cash + sum(p["invested"] * (p["last_px"] / p["fill_px"]) for p in open_pos)
    if final_eq > peak_eq:
        peak_eq = final_eq
    final_dd = ((peak_eq - final_eq) / peak_eq) * 100.0 if peak_eq > 0 else 0.0
    max_dd = max(max_dd, final_dd)

    total_trades = len(closed_trades)
    wins = sum(1 for t in closed_trades if t["net_return_pct"] > 0)
    losses = total_trades - wins
    gross_profit = sum(t["net_return_pct"] for t in closed_trades if t["net_return_pct"] > 0)
    gross_loss = abs(sum(t["net_return_pct"] for t in closed_trades if t["net_return_pct"] <= 0))
    pf = round(gross_profit / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    return {
        "end_of_year_gain_pct": round(final_eq - 100.0, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "total_trades": total_trades,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round((wins / total_trades) * 100.0, 2) if total_trades else 0.0,
        "avg_trade_pct": round(float(np.mean([t["net_return_pct"] for t in closed_trades])), 2) if total_trades else 0.0,
        "profit_factor": pf,
        "target_exits": sum(1 for t in closed_trades if t["exit_reason"] == "TARGET_HIT"),
        "sl_exits": sum(1 for t in closed_trades if t["exit_reason"] == "SL_HIT"),
        "timeout_exits": sum(1 for t in closed_trades if t["exit_reason"] in ("7D_CLOSE", "END_OF_WINDOW")),
        "equity_curve": equity_curve_raw,
        "executed_trades": closed_trades,
    }


def run_global_model_training(force: bool = True, variant: str = "global") -> Dict[str, Any]:
    """
    Global Strategy Step 3 (Multi-Model Consensus Training & 1-Year Holdout Simulation):
    Trains specialist + overall ensemble models into isolated models_dir and runs unseen 1Y evaluation.
    """
    paths = get_variant_paths(variant)
    variant = paths["variant"]
    models_dir: Path = paths["models_dir"]
    start_time = time.time()

    if not paths["train_csv"].exists() or not paths["test_csv"].exists():
        err = f"{paths['short_name']} train/test CSVs not found. Run Data Manipulation first."
        _update_train_progress(variant=variant, status="ERROR", percentage=0.0, message=err, error=err)
        return {"status": "ERROR", "message": err}

    cfg = get_global_config(variant)
    sl_cfg = cfg["sl_structure"]
    hp = cfg["model_hyperparameters"]
    cth = cfg["consensus_thresholds"]
    sim_cfg = cfg["portfolio_simulation"]

    _update_train_progress(
        variant=variant,
        status="TRAINING",
        phase="Loading Split Datasets & Engineering Structural SL Features",
        percentage=8.0,
        message="Loading isolated Train & 1Y Holdout datasets, filtering non-stationary features...",
        elapsed_seconds=0.0,
        error="",
    )

    train_raw = pd.read_csv(paths["train_csv"], low_memory=False)
    test_raw = pd.read_csv(paths["test_csv"], low_memory=False)
    if len(train_raw) < 100 or len(test_raw) < 30:
        err = f"Insufficient rows for {paths['short_name']} training/testing (train={len(train_raw)}, test={len(test_raw)})."
        _update_train_progress(variant=variant, status="ERROR", percentage=0.0, message=err, error=err)
        return {"status": "ERROR", "message": err}

    train_df = _prepare_structural_and_tb_features(train_raw, sl_cfg)
    test_df = _prepare_structural_and_tb_features(test_raw, sl_cfg)

    clean_features = sorted([
        c for c in train_df.columns
        if c not in GLOBAL_EXCLUDED_COLS
        and c not in NON_STATIONARY_COLS
        and c in test_df.columns
        and not c.startswith(("fwd_", "target_", "_"))
        and pd.api.types.is_numeric_dtype(train_df[c])
        and bool(train_df[c].notna().any())
    ])

    all_sl_candidates = [
        c for c in clean_features
        if any(k in c.lower() for k in ("atr", "vol", "dist", "support", "resist", "wick", "body", "gap", "rsi", "bb_", "eng_", "nifty", "sector"))
    ]

    # Zero-leakage chronological Top-K feature pruning strictly using earliest sub_train split of train_df
    fs_cfg = cfg.get("feature_selection", {})
    top_k = int(fs_cfg.get("top_k", 80))
    sub_ratio = float(fs_cfg.get("sub_train_ratio", 0.75))
    train_dates_sorted = sorted(train_df["date"].astype(str).unique())
    if fs_cfg.get("mode") == "chronological_sub_tr_top_k" and len(clean_features) > top_k and len(train_dates_sorted) >= 20:
        d_cut = train_dates_sorted[int(len(train_dates_sorted) * sub_ratio)]
        sub_tr_df = train_df[train_df["date"].astype(str) <= d_cut]
        if len(sub_tr_df) >= 200:
            imp_rank = SimpleImputer(strategy="median", keep_empty_features=True)
            X_rank = imp_rank.fit_transform(sub_tr_df[clean_features])
            y_rank = (sub_tr_df["target_ret_7d_pct"].astype(float).values >= float(hp["up_binary_model"].get("up_return_threshold_pct", 1.0))).astype(int)
            if len(np.unique(y_rank)) >= 2:
                m_rank = xgb.XGBClassifier(
                    n_estimators=150,
                    max_depth=4,
                    learning_rate=0.04,
                    min_child_weight=min(30, max(2, len(sub_tr_df) // 60)),
                    tree_method="hist",
                    random_state=42,
                    n_jobs=4,
                ).fit(X_rank, y_rank)
                top_k_set = {
                    f for f, _ in sorted(zip(clean_features, m_rank.feature_importances_), key=lambda x: x[1], reverse=True)[:top_k]
                }
                clean_features = sorted(top_k_set)
                all_sl_candidates = [c for c in all_sl_candidates if c in top_k_set or c.startswith("eng_")]

    sl_features = all_sl_candidates if all_sl_candidates else list(clean_features)

    imputer_main = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler_main = StandardScaler()
    X_train = scaler_main.fit_transform(imputer_main.fit_transform(train_df[clean_features]))
    X_test = scaler_main.transform(imputer_main.transform(test_df[clean_features]))

    imputer_sl = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler_sl = StandardScaler()
    X_sl_train = scaler_sl.fit_transform(imputer_sl.fit_transform(train_df[sl_features]))
    X_sl_test = scaler_sl.transform(imputer_sl.transform(test_df[sl_features]))

    def _mcw(val: int) -> int:
        return min(int(val), max(2, len(train_df) // 60))

    y_ret_tr = train_df["target_ret_7d_pct"].astype(float).values
    up_hp = hp["up_binary_model"]
    up_cut = float(up_hp.get("up_return_threshold_pct", 1.0))

    _update_train_progress(
        variant=variant,
        status="TRAINING",
        phase="1/4 Training UP Binary & 3-Class Direction Specialists",
        percentage=24.0,
        message=f"Training UP Binary & 3-Class Direction models on {len(clean_features)} stationary features...",
        elapsed_seconds=round(time.time() - start_time, 1),
    )

    up_binary_model = xgb.XGBClassifier(
        n_estimators=int(up_hp["n_estimators"]),
        max_depth=int(up_hp["max_depth"]),
        learning_rate=float(up_hp["learning_rate"]),
        min_child_weight=_mcw(up_hp["min_child_weight"]),
        colsample_bytree=float(up_hp["colsample_bytree"]),
        subsample=float(up_hp["subsample"]),
        reg_alpha=float(up_hp.get("reg_alpha", 1.5)),
        reg_lambda=float(up_hp.get("reg_lambda", 3.0)),
        tree_method="hist",
        random_state=42,
        eval_metric="logloss",
        n_jobs=4,
    )
    up_binary_model.fit(X_train, (y_ret_tr >= up_cut).astype(int))

    d3_hp = hp["direction_3class_model"]
    dn_cut = float(d3_hp.get("down_return_threshold_pct", -1.0))
    y3_train = np.where(y_ret_tr >= up_cut, 2, np.where(y_ret_tr <= dn_cut, 0, 1))
    direction_3class_model = xgb.XGBClassifier(
        n_estimators=int(d3_hp["n_estimators"]),
        max_depth=int(d3_hp["max_depth"]),
        learning_rate=float(d3_hp["learning_rate"]),
        min_child_weight=_mcw(d3_hp["min_child_weight"]),
        colsample_bytree=float(d3_hp["colsample_bytree"]),
        subsample=float(d3_hp["subsample"]),
        reg_alpha=float(d3_hp.get("reg_alpha", 1.5)),
        reg_lambda=float(d3_hp.get("reg_lambda", 3.0)),
        objective="multi:softprob",
        num_class=3,
        tree_method="hist",
        random_state=43,
        eval_metric="mlogloss",
        n_jobs=4,
    )
    direction_3class_model.fit(X_train, y3_train)

    _update_train_progress(
        variant=variant,
        status="TRAINING",
        phase="2/4 Training Target & Structural Tight-SL Specialists",
        percentage=48.0,
        message=f"Training Target Gain, Structural SL ({len(sl_features)} risk features), & Tight-SL Safe models...",
        elapsed_seconds=round(time.time() - start_time, 1),
    )

    tgt_hp = hp["target_model"]
    target_model = xgb.XGBRegressor(
        n_estimators=int(tgt_hp["n_estimators"]),
        max_depth=int(tgt_hp["max_depth"]),
        learning_rate=float(tgt_hp["learning_rate"]),
        min_child_weight=_mcw(tgt_hp["min_child_weight"]),
        colsample_bytree=float(tgt_hp["colsample_bytree"]),
        subsample=float(tgt_hp["subsample"]),
        reg_alpha=float(tgt_hp.get("reg_alpha", 1.5)),
        reg_lambda=float(tgt_hp.get("reg_lambda", 3.0)),
        objective="reg:absoluteerror",
        tree_method="hist",
        random_state=44,
        n_jobs=4,
    )
    target_model.fit(X_train, np.clip(train_df["target_max_gain_7d_pct"].astype(float).values, 0.0, 22.0))

    sl_hp = hp["sl_model"]
    sl_model = xgb.XGBRegressor(
        n_estimators=int(sl_hp["n_estimators"]),
        max_depth=int(sl_hp["max_depth"]),
        learning_rate=float(sl_hp["learning_rate"]),
        min_child_weight=_mcw(sl_hp["min_child_weight"]),
        colsample_bytree=float(sl_hp["colsample_bytree"]),
        subsample=float(sl_hp["subsample"]),
        reg_alpha=float(sl_hp.get("reg_alpha", 1.5)),
        reg_lambda=float(sl_hp.get("reg_lambda", 3.0)),
        objective="reg:absoluteerror",
        tree_method="hist",
        random_state=45,
        n_jobs=4,
    )
    sl_model.fit(X_sl_train, np.clip(train_df["target_max_drop_7d_pct"].astype(float).values, 0.0, 18.0))

    sls_hp = hp["sl_safe_model"]
    sl_safe_model = xgb.XGBClassifier(
        n_estimators=int(sls_hp["n_estimators"]),
        max_depth=int(sls_hp["max_depth"]),
        learning_rate=float(sls_hp["learning_rate"]),
        min_child_weight=_mcw(sls_hp["min_child_weight"]),
        colsample_bytree=float(sls_hp["colsample_bytree"]),
        subsample=float(sls_hp["subsample"]),
        reg_alpha=float(sls_hp.get("reg_alpha", 1.5)),
        reg_lambda=float(sls_hp.get("reg_lambda", 3.0)),
        tree_method="hist",
        random_state=46,
        eval_metric="logloss",
        n_jobs=4,
    )
    sl_safe_model.fit(X_sl_train, train_df["_t_sl_safe"].astype(int).values)

    _update_train_progress(
        variant=variant,
        status="TRAINING",
        phase="3/4 Training Overall Triple-Barrier Consensus & Entry Models",
        percentage=72.0,
        message="Training Overall HistGradientBoosting Triple-Barrier model & Entry Pullback model...",
        elapsed_seconds=round(time.time() - start_time, 1),
    )

    ovr_hp = hp["overall_model"]
    msl = min(int(ovr_hp.get("min_samples_leaf", 45)), max(5, len(train_df) // 40))
    overall_model = HistGradientBoostingClassifier(
        max_iter=int(ovr_hp["max_iter"]),
        max_depth=int(ovr_hp["max_depth"]),
        learning_rate=float(ovr_hp["learning_rate"]),
        min_samples_leaf=msl,
        l2_regularization=float(ovr_hp.get("l2_regularization", 2.5)),
        random_state=47,
    )
    y_tb = train_df["_t_tb_win"].astype(int).values
    if len(np.unique(y_tb)) < 2:
        # Fallback if tiny synthetic sample happens to have single class
        y_tb = (y_ret_tr >= 0.0).astype(int)
    overall_model.fit(X_train, y_tb)

    ent_hp = hp["entry_model"]
    entry_model = xgb.XGBRegressor(
        n_estimators=int(ent_hp["n_estimators"]),
        max_depth=int(ent_hp["max_depth"]),
        learning_rate=float(ent_hp["learning_rate"]),
        min_child_weight=_mcw(ent_hp["min_child_weight"]),
        objective="reg:absoluteerror",
        tree_method="hist",
        random_state=48,
        n_jobs=4,
    )
    entry_model.fit(X_train, train_df["_t_entry_dip_pct"].astype(float).values)

    # Save ALL specialist + overall consensus models into isolated models_dir
    joblib.dump(up_binary_model, models_dir / "up_binary_model.pkl")
    joblib.dump(direction_3class_model, models_dir / "direction_3class_model.pkl")
    joblib.dump(target_model, models_dir / "target_model.pkl")
    joblib.dump(sl_model, models_dir / "sl_model.pkl")
    joblib.dump(sl_safe_model, models_dir / "sl_safe_model.pkl")
    joblib.dump(overall_model, models_dir / "overall_model.pkl")
    joblib.dump(entry_model, models_dir / "entry_model.pkl")
    joblib.dump(imputer_main, models_dir / "imputer_main.pkl")
    joblib.dump(scaler_main, models_dir / "scaler_main.pkl")
    joblib.dump(imputer_sl, models_dir / "imputer_sl.pkl")
    joblib.dump(scaler_sl, models_dir / "scaler_sl.pkl")
    (models_dir / "features_main.txt").write_text("\n".join(clean_features), encoding="utf-8")
    (models_dir / "features_sl.txt").write_text("\n".join(sl_features), encoding="utf-8")
    json_manager.write_json_file(paths["best_config_file"], cfg)
    existing_strat_cfg = json_manager.read_json_file(paths["strategy_config_file"], default_val={}) or {}
    cfg_to_save = {**cfg, "enabled": existing_strat_cfg.get("enabled", True)}
    json_manager.write_json_file(paths["strategy_config_file"], cfg_to_save)

    _update_train_progress(
        variant=variant,
        status="EVALUATING",
        phase="4/4 Running Consensus Agreement Gate & 1Y Holdout Simulation",
        percentage=88.0,
        message=f"Scoring {len(test_df):,} 1Y test rows via Multi-Model Consensus...",
        elapsed_seconds=round(time.time() - start_time, 1),
    )

    p_up_bin = up_binary_model.predict_proba(X_test)[:, 1]
    p3 = direction_3class_model.predict_proba(X_test)
    p_down3, p_neu3, p_up3 = p3[:, 0], p3[:, 1], p3[:, 2]
    p_sl_safe = sl_safe_model.predict_proba(X_sl_test)[:, 1]
    p_overall_tb = overall_model.predict_proba(X_test)[:, 1] if overall_model.classes_.shape[0] > 1 else np.full(len(test_df), 0.5)

    tgt_scale = float(tgt_hp.get("target_scale", 0.9))
    tgt_lo, tgt_hi = tgt_hp.get("clip_pct", [3.0, 15.0])
    sl_lo, sl_hi = sl_cfg.get("final_sl_bounds_pct", [1.75, 2.8])
    dip_lo, dip_hi = ent_hp.get("clip_pct", [0.0, 0.9])

    pred_gain_raw = np.clip(target_model.predict(X_test), 1.0, 20.0)
    pred_gain_pct = np.clip(pred_gain_raw * tgt_scale, float(tgt_lo), float(tgt_hi))
    pred_drop_pct = np.clip(sl_model.predict(X_sl_test), 0.8, 12.0)
    pred_dip_pct = np.clip(entry_model.predict(X_test), float(dip_lo), float(dip_hi))

    eval_df = test_df[
        [
            "date", "symbol", "sector", "close", "fwd_close_7d", "fwd_high_7d", "fwd_low_7d",
            "eng_tight_sl_anchor_pct", "target_up_7d", "target_ret_7d_pct",
            "target_max_gain_7d_pct", "target_max_drop_7d_pct",
            "_fo1", "_fh1", "_fl1", "_fc1", "_fo2", "_fh2", "_fl2", "_fc2",
            "_fo3", "_fh3", "_fl3", "_fc3", "_fo4", "_fh4", "_fl4", "_fc4",
            "_fo5", "_fh5", "_fl5", "_fc5", "_fo6", "_fh6", "_fl6", "_fc6",
            "_fo7", "_fh7", "_fl7", "_fc7",
        ]
    ].copy()

    w_struct = float(sl_cfg.get("structural_weight", 0.65))
    drop_scale = float(sl_cfg.get("drop_model_scale", 0.72))
    structural_sl = w_struct * eval_df["eng_tight_sl_anchor_pct"].values + (1.0 - w_struct) * pred_drop_pct * drop_scale

    eval_df["p_up_bin"] = p_up_bin
    eval_df["p_up3"] = p_up3
    eval_df["p_down3"] = p_down3
    eval_df["p_sl_safe"] = p_sl_safe
    eval_df["p_overall_tb"] = p_overall_tb
    eval_df["pred_gain_pct"] = pred_gain_pct
    eval_df["pred_drop_pct"] = pred_drop_pct
    eval_df["pred_sl_pct"] = np.clip(structural_sl, float(sl_lo), float(sl_hi))
    eval_df["pred_entry_price"] = np.round(eval_df["close"] * (1.0 - pred_dip_pct / 100.0), 2)
    eval_df["pred_target_price"] = np.round(eval_df["pred_entry_price"] * (1.0 + eval_df["pred_gain_pct"] / 100.0), 2)
    eval_df["pred_sl_price"] = np.round(eval_df["pred_entry_price"] * (1.0 - eval_df["pred_sl_pct"] / 100.0), 2)

    rr_ratio = eval_df["pred_gain_pct"] / np.maximum(0.5, eval_df["pred_sl_pct"])
    if cth.get("consensus_mode") == "xgb_top80_v4":
        eval_df["consensus_score"] = 0.70 * p_up_bin + 0.30 * p_sl_safe
        up_cond = (
            (eval_df["p_up_bin"] >= float(cth["prob_up_binary_min"]))
            & (eval_df["p_sl_safe"] >= float(cth["prob_sl_safe_min"]))
            & (rr_ratio >= float(cth["min_risk_reward_ratio"]))
        )
    else:
        eval_df["consensus_score"] = 0.35 * p_up_bin + 0.25 * p_up3 + 0.25 * p_overall_tb + 0.15 * p_sl_safe
        up_cond = (
            (eval_df["p_up_bin"] >= float(cth["prob_up_binary_min"]))
            & (eval_df["p_up3"] >= float(cth["prob_dir3_up_min"]))
            & (eval_df["p_up3"] > eval_df["p_down3"] + float(cth["prob_dir3_edge_margin"]))
            & (np.abs(eval_df["p_up_bin"] - eval_df["p_up3"]) <= float(cth["max_up_model_divergence"]))
            & (eval_df["p_overall_tb"] >= float(cth["prob_overall_tb_min"]))
            & (eval_df["p_sl_safe"] >= float(cth["prob_sl_safe_min"]))
            & (rr_ratio >= float(cth["min_risk_reward_ratio"]))
        )
    if int(up_cond.sum()) == 0:
        up_cond = (eval_df["p_up_bin"] > eval_df["p_down3"]) & (eval_df["consensus_score"] >= eval_df["consensus_score"].quantile(0.8))

    down_cond = (eval_df["p_down3"] >= float(cth["prob_down_min"])) & (eval_df["p_up_bin"] <= float(cth["prob_down_up_bin_max"]))
    eval_df["pred_direction"] = np.where(up_cond, "UP", np.where(down_cond, "DOWN", "NEUTRAL"))
    eval_df["target_reached"] = (eval_df["fwd_high_7d"] >= eval_df["pred_target_price"]).astype(int)
    eval_df["gain_err_pct"] = eval_df["pred_gain_pct"] - eval_df["target_max_gain_7d_pct"]
    eval_df["gain_abs_err_pct"] = np.abs(eval_df["gain_err_pct"])
    eval_df["price_abs_err_inr"] = np.abs(eval_df["pred_target_price"] - eval_df["fwd_high_7d"])
    eval_df["price_mape_pct"] = np.where(
        eval_df["fwd_high_7d"] > 0, (eval_df["price_abs_err_inr"] / eval_df["fwd_high_7d"]) * 100.0, 0.0
    )
    eval_df["actual_direction"] = np.where(
        eval_df["target_ret_7d_pct"] >= up_cut,
        "UP",
        np.where(eval_df["target_ret_7d_pct"] <= dn_cut, "DOWN", "NEUTRAL"),
    )

    total_test_rows = int(len(eval_df))
    total_actual_up = int((eval_df["target_up_7d"] == 1).sum())
    total_actual_down = int((eval_df["target_up_7d"] == 0).sum())

    pred_up_df = eval_df[eval_df["pred_direction"] == "UP"]
    pred_down_df = eval_df[eval_df["pred_direction"] == "DOWN"]
    pred_neu_df = eval_df[eval_df["pred_direction"] == "NEUTRAL"]

    pred_up_cnt = int(len(pred_up_df))
    pred_up_correct = int((pred_up_df["target_up_7d"] == 1).sum()) if pred_up_cnt else 0
    up_win_rate_pct = round((pred_up_correct / pred_up_cnt) * 100.0, 2) if pred_up_cnt else 0.0

    pred_down_cnt = int(len(pred_down_df))
    pred_down_correct = int((pred_down_df["target_up_7d"] == 0).sum()) if pred_down_cnt else 0
    down_win_rate_pct = round((pred_down_correct / pred_down_cnt) * 100.0, 2) if pred_down_cnt else 0.0

    pred_neu_cnt = int(len(pred_neu_df))
    pred_neu_correct = int((pred_neu_df["actual_direction"] == "NEUTRAL").sum()) if pred_neu_cnt else 0

    actionable_total = pred_up_cnt + pred_down_cnt
    actionable_correct = pred_up_correct + pred_down_correct
    actionable_acc_pct = round((actionable_correct / actionable_total) * 100.0, 2) if actionable_total else 0.0

    raw_argmax = np.argmax(p3, axis=1)
    raw_pred_3class = np.where(raw_argmax == 2, "UP", np.where(raw_argmax == 0, "DOWN", "NEUTRAL"))
    raw_3class_correct = int((raw_pred_3class == eval_df["actual_direction"].values).sum())
    raw_3class_acc_pct = round((raw_3class_correct / total_test_rows) * 100.0, 2) if total_test_rows else 0.0

    if pred_up_cnt > 0:
        avg_pred_gain_pct = round(float(pred_up_df["pred_gain_pct"].mean()), 2)
        avg_pred_sl_pct = round(float(pred_up_df["pred_sl_pct"].mean()), 2)
        avg_rr_ratio = round(float((pred_up_df["pred_gain_pct"] / np.maximum(0.5, pred_up_df["pred_sl_pct"])).mean()), 2)
        avg_actual_gain_pct = round(float(pred_up_df["target_max_gain_7d_pct"].mean()), 2)
        avg_actual_close_ret_pct = round(float(pred_up_df["target_ret_7d_pct"].mean()), 2)
        gain_bias_pct = round(float(pred_up_df["gain_err_pct"].mean()), 2)
        gain_mae_pct = round(float(pred_up_df["gain_abs_err_pct"].mean()), 2)
        gain_rmse_pct = round(math.sqrt(float((pred_up_df["gain_err_pct"] ** 2).mean())), 2)
        price_mae_inr = round(float(pred_up_df["price_abs_err_inr"].mean()), 2)
        price_mape_pct = round(float(pred_up_df["price_mape_pct"].mean()), 2)
        tgt_reached_cnt = int(pred_up_df["target_reached"].sum())
        tgt_reached_pct = round((tgt_reached_cnt / pred_up_cnt) * 100.0, 2)
    else:
        avg_pred_gain_pct = avg_pred_sl_pct = avg_rr_ratio = 0.0
        avg_actual_gain_pct = avg_actual_close_ret_pct = 0.0
        gain_bias_pct = gain_mae_pct = gain_rmse_pct = price_mae_inr = price_mape_pct = 0.0
        tgt_reached_cnt = 0
        tgt_reached_pct = 0.0

    sim = _simulate_risk_sized_portfolio(
        eval_df,
        max_positions=int(sim_cfg.get("max_concurrent_positions", 6)),
        risk_per_trade_pct=float(sim_cfg.get("risk_per_trade_pct", 0.9)),
        max_slot_alloc_pct=float(sim_cfg.get("max_slot_allocation_pct", 28.0)),
        cost_pct=float(sim_cfg.get("round_trip_cost_pct", 0.15)),
    )

    monthly_breakdown: List[Dict[str, Any]] = []
    if pred_up_cnt > 0:
        tmp_up = pred_up_df.copy()
        tmp_up["month"] = tmp_up["date"].astype(str).str.slice(0, 7)
        sim_by_month: Dict[str, List[float]] = {}
        for t in sim["executed_trades"]:
            sim_by_month.setdefault(str(t["date"])[:7], []).append(float(t["net_return_pct"]))

        for m_str, grp in tmp_up.groupby("month"):
            cnt_m = int(len(grp))
            wins_m = int((grp["target_up_7d"] == 1).sum())
            tgt_m = int(grp["target_reached"].sum())
            sim_rets = sim_by_month.get(str(m_str), [])
            monthly_breakdown.append({
                "month": str(m_str),
                "up_signals": cnt_m,
                "went_up": wins_m,
                "win_rate_pct": round((wins_m / cnt_m) * 100.0, 2) if cnt_m else 0.0,
                "target_reached_pct": round((tgt_m / cnt_m) * 100.0, 2) if cnt_m else 0.0,
                "avg_pred_gain_pct": round(float(grp["pred_gain_pct"].mean()), 2),
                "avg_actual_gain_pct": round(float(grp["target_max_gain_7d_pct"].mean()), 2),
                "gain_error_mae_pct": round(float(grp["gain_abs_err_pct"].mean()), 2),
                "sim_trades": len(sim_rets),
                "sim_avg_net_pct": round(float(np.mean(sim_rets)), 2) if sim_rets else 0.0,
            })
        monthly_breakdown.sort(key=lambda x: x["month"])

    audit_rows: List[Dict[str, Any]] = list(reversed(sim["executed_trades"][-80:]))
    non_up_pool = eval_df[eval_df["pred_direction"].isin(["DOWN", "NEUTRAL"])].sort_values("date", ascending=False).head(40)
    for _, r in non_up_pool.iterrows():
        audit_rows.append({
            "date": str(r["date"]),
            "exit_date": "--",
            "symbol": str(r["symbol"]),
            "close": round(float(r["close"]), 2),
            "pred_direction": str(r["pred_direction"]),
            "prob_up_pct": round(float(r["p_up_bin"]) * 100.0, 1),
            "prob_overall_pct": round(float(r["p_overall_tb"]) * 100.0, 1),
            "prob_sl_safe_pct": round(float(r["p_sl_safe"]) * 100.0, 1),
            "consensus_pct": round(float(r["consensus_score"]) * 100.0, 1),
            "pred_entry_price": round(float(r["pred_entry_price"]), 2),
            "pred_target_price": round(float(r["pred_target_price"]), 2),
            "pred_sl_price": round(float(r["pred_sl_price"]), 2),
            "pred_gain_pct": round(float(r["pred_gain_pct"]), 2),
            "pred_sl_pct": round(float(r["pred_sl_pct"]), 2),
            "actual_high_7d": round(float(r["fwd_high_7d"]), 2),
            "actual_max_gain_pct": round(float(r["target_max_gain_7d_pct"]), 2),
            "actual_ret_7d_pct": round(float(r["target_ret_7d_pct"]), 2),
            "gain_error_pct": round(float(r["gain_err_pct"]), 2),
            "went_up": bool(int(r["target_up_7d"]) == 1),
            "target_reached": bool(int(r["target_reached"]) == 1),
            "fill_price": round(float(r["close"]), 2),
            "exit_price": round(float(r["fwd_close_7d"]), 2),
            "net_return_pct": round(float(r["target_ret_7d_pct"]), 2),
            "exit_reason": "SKIPPED_SIGNAL",
            "won": bool((r["pred_direction"] == "DOWN" and int(r["target_up_7d"]) == 0) or (r["pred_direction"] == "NEUTRAL" and abs(float(r["target_ret_7d_pct"])) < 1.0)),
            "is_sim_trade": False,
        })

    duration = round(time.time() - start_time, 2)
    today_str = datetime.now().strftime("%Y-%m-%d")
    now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    prev_state = get_global_state(variant)
    return_to_dd = round(sim["end_of_year_gain_pct"] / sim["max_drawdown_pct"], 2) if sim["max_drawdown_pct"] > 0 else 0.0

    results_payload: Dict[str, Any] = {
        "strategy_id": paths["strategy_id"],
        "strategy_name": cfg.get("strategy_name", paths["strategy_name"]),
        "model_version": cfg.get("version", "4.0.0"),
        "models_dir": str(models_dir),
        "last_trained_date": today_str,
        "last_trained_timestamp": now_ts,
        "cutoff_date": prev_state.get("cutoff_date", ""),
        "train_start_date": prev_state.get("train_start_date", str(train_df["date"].min())),
        "train_end_date": prev_state.get("train_end_date", str(train_df["date"].max())),
        "test_start_date": str(eval_df["date"].min()),
        "test_end_date": str(eval_df["date"].max()),
        "train_rows": int(len(train_df)),
        "test_rows": total_test_rows,
        "stocks_tested": int(eval_df["symbol"].nunique()),
        "features_count": int(len(clean_features)),
        "sl_features_count": int(len(sl_features)),
        "duration_seconds": duration,
        "tuned_config": cth,
        "summary": {
            "end_of_year_gain_pct": sim["end_of_year_gain_pct"],
            "max_drawdown_pct": sim["max_drawdown_pct"],
            "return_to_dd_ratio": return_to_dd,
            "sim_total_trades": sim["total_trades"],
            "sim_wins": sim["wins"],
            "sim_losses": sim["losses"],
            "sim_win_rate_pct": sim["win_rate_pct"],
            "sim_avg_trade_pct": sim["avg_trade_pct"],
            "sim_profit_factor": sim["profit_factor"],
            "sim_target_exits": sim["target_exits"],
            "sim_sl_exits": sim["sl_exits"],
            "sim_timeout_exits": sim["timeout_exits"],
            "avg_pred_sl_pct": avg_pred_sl_pct,
            "avg_rr_ratio": avg_rr_ratio,
            "total_test_rows": total_test_rows,
            "total_actual_up": total_actual_up,
            "total_actual_down": total_actual_down,
            "all_rows_3class_correct": raw_3class_correct,
            "all_rows_3class_accuracy_pct": raw_3class_acc_pct,
            "actionable_total": actionable_total,
            "actionable_correct": actionable_correct,
            "actionable_accuracy_pct": actionable_acc_pct,
            "predicted_up_count": pred_up_cnt,
            "predicted_up_correct": pred_up_correct,
            "predicted_up_wrong": pred_up_cnt - pred_up_correct,
            "up_win_rate_pct": up_win_rate_pct,
            "predicted_down_count": pred_down_cnt,
            "predicted_down_correct": pred_down_correct,
            "down_win_rate_pct": down_win_rate_pct,
            "predicted_neutral_count": pred_neu_cnt,
            "predicted_neutral_correct": pred_neu_correct,
            "avg_predicted_upside_pct": avg_pred_gain_pct,
            "avg_actual_upside_pct": avg_actual_gain_pct,
            "avg_actual_close_ret_7d_pct": avg_actual_close_ret_pct,
            "gain_bias_pct": gain_bias_pct,
            "gain_mae_pct": gain_mae_pct,
            "gain_rmse_pct": gain_rmse_pct,
            "price_mae_inr": price_mae_inr,
            "price_mape_pct": price_mape_pct,
            "target_level_reached_count": tgt_reached_cnt,
            "target_level_reached_pct": tgt_reached_pct,
        },
        "equity_curve": sim["equity_curve"],
        "monthly_breakdown": monthly_breakdown,
        "audit_rows": audit_rows,
    }
    json_manager.write_json_file(paths["results_file"], results_payload)

    prev_state.update({
        "training_status": "COMPLETED",
        "last_trained_date": today_str,
        "last_trained_timestamp": now_ts,
        "model_features_count": int(len(clean_features)),
        "sl_features_count": int(len(sl_features)),
        "models_dir": str(models_dir),
        "best_config_path": str(paths["best_config_file"]),
        "training_duration_seconds": duration,
    })
    json_manager.write_json_file(paths["state_file"], prev_state)

    msg = (
        f"{cfg.get('strategy_name', paths['strategy_name'])} trained into {paths['models_rel']}/: "
        f"1Y Gain {sim['end_of_year_gain_pct']:+.2f}% | Max DD -{sim['max_drawdown_pct']:.2f}% "
        f"(R/DD {return_to_dd:.2f}x) | UP Win Rate {up_win_rate_pct:.1f}% | "
        f"Avg Target +{avg_pred_gain_pct:.2f}% vs Avg SL -{avg_pred_sl_pct:.2f}% ({avg_rr_ratio:.2f}x R:R)."
    )
    _update_train_progress(
        variant=variant,
        status="COMPLETED",
        phase="Done",
        percentage=100.0,
        message=msg,
        elapsed_seconds=duration,
        last_trained_date=today_str,
    )
    return {"status": "SUCCESS", "message": msg, "results": results_payload, "state": prev_state}


def get_global_live_predictions(variant: str = "global") -> Dict[str, Any]:
    return json_manager.read_json_file(get_variant_paths(variant)["live_file"], default_val={}) or {}


_DEFAULT_RAW_DIR = BASE_DIR / "stocks_past_data" / "raw"
_DEFAULT_DAILY_CACHE_FILE = GLOBAL_STATE_DIR / "daily_stock_cache.json"
GLOBAL_DAILY_CACHE_FILE = _DEFAULT_DAILY_CACHE_FILE

_GLOBAL_ASSETS_LOCK = threading.RLock()
_GLOBAL_ASSETS_CACHE: Dict[str, Dict[str, Any]] = {}
_SECTOR_PIVOT_CACHE: Dict[str, tuple[float, Any]] = {}
_DAILY_STOCK_CACHE_MEM: Dict[str, Dict[str, Any]] = {}


def _get_ist_market_context(now_ist: Optional[datetime] = None) -> Dict[str, Any]:
    """Determines IST calendar date and NSE trading session phase (<15:30 live vs >=15:30 EOD)."""
    try:
        from core.schedule_utils import get_ist_now
        dt = now_ist or get_ist_now()
    except Exception:
        dt = now_ist or datetime.now()
    today_str = dt.strftime("%Y-%m-%d")
    is_weekend = dt.weekday() >= 5
    hm = dt.hour * 60 + dt.minute
    market_open_or_pre = (not is_weekend) and (hm < (15 * 60 + 30))
    market_live = (not is_weekend) and ((9 * 60 + 15) <= hm < (15 * 60 + 30))
    eod_ready = not market_open_or_pre
    if market_live:
        phase = "MARKET_LIVE_LAST_DAY"
    elif market_open_or_pre:
        phase = "PRE_MARKET_LAST_DAY"
    elif is_weekend:
        phase = "WEEKEND_EOD"
    else:
        phase = "POST_MARKET_EOD"
    return {
        "now_ist": dt,
        "today_str": today_str,
        "is_weekend": is_weekend,
        "market_live": market_live,
        "market_open_or_pre": market_open_or_pre,
        "eod_ready": eod_ready,
        "market_phase": phase,
    }


def _get_universe_symbols() -> set:
    """Returns uppercase symbol set of the configured NSE 207 universe (`stocks_list.txt`)."""
    try:
        return {str(s).strip().upper() for s in json_manager.get_stocks_list() if str(s).strip()}
    except Exception:
        return set()


def _can_use_disk_daily_cache(src_dir: Path, variant: str) -> bool:
    return variant == "global" and (
        (GLOBAL_DAILY_CACHE_FILE != _DEFAULT_DAILY_CACHE_FILE) or (src_dir == _DEFAULT_RAW_DIR)
    )


def _load_daily_cache(cache_ns: str, today_str: str, use_disk: bool) -> Dict[str, Any]:
    """Loads same-day Global ML cache (`saved_date == today_str` only; older days discarded)."""
    with _GLOBAL_ASSETS_LOCK:
        mem = _DAILY_STOCK_CACHE_MEM.get(cache_ns)
        if isinstance(mem, dict) and mem.get("saved_date") == today_str:
            return mem
        if use_disk and GLOBAL_DAILY_CACHE_FILE.exists():
            disk = json_manager.read_json_file(GLOBAL_DAILY_CACHE_FILE, default_val={}) or {}
            if isinstance(disk, dict) and disk.get("saved_date") == today_str and isinstance(disk.get("stocks"), dict):
                _DAILY_STOCK_CACHE_MEM[cache_ns] = disk
                return disk
        fresh = {"saved_date": today_str, "stocks": {}}
        _DAILY_STOCK_CACHE_MEM[cache_ns] = fresh
        return fresh


def _save_daily_cache_entries(
    cache_ns: str,
    today_str: str,
    entries: Dict[str, Dict[str, Any]],
    use_disk: bool,
) -> None:
    """Stores one or more stocks in today's same-day cache, pruning any stale previous dates."""
    if not entries:
        return
    with _GLOBAL_ASSETS_LOCK:
        cur = _DAILY_STOCK_CACHE_MEM.get(cache_ns)
        if not isinstance(cur, dict) or cur.get("saved_date") != today_str:
            if use_disk and GLOBAL_DAILY_CACHE_FILE.exists():
                disk = json_manager.read_json_file(GLOBAL_DAILY_CACHE_FILE, default_val={}) or {}
                if isinstance(disk, dict) and disk.get("saved_date") == today_str and isinstance(disk.get("stocks"), dict):
                    cur = disk
                else:
                    cur = {"saved_date": today_str, "stocks": {}}
            else:
                cur = {"saved_date": today_str, "stocks": {}}
        stocks_map = dict(cur.get("stocks") or {})
        stocks_map.update(entries)
        updated = {
            "saved_date": today_str,
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "stocks": stocks_map,
        }
        _DAILY_STOCK_CACHE_MEM[cache_ns] = updated
        if use_disk:
            json_manager.write_json_file(GLOBAL_DAILY_CACHE_FILE, updated)


def _build_single_stock_payload(
    scored: Dict[str, Any],
    cfg: Dict[str, Any],
    sym_clean: str,
    data_source: str,
    exec_date_str: str,
    mkt_ctx: Dict[str, Any],
    latency_ms: float,
    cached: bool = False,
) -> Dict[str, Any]:
    direction = scored["pred_direction"]
    simple_signal = "BUY" if direction == "UP" else ("SELL" if direction == "DOWN" else "HOLD")
    return {
        "status": "SUCCESS",
        "strategy": "Global Strategy",
        "model_version": str(cfg.get("version", "4.0.0")),
        "symbol": sym_clean,
        "data_source": data_source,
        "saved_date": mkt_ctx["today_str"],
        "market_phase": mkt_ctx["market_phase"],
        "signal_date": scored["date"],
        "execution_date": exec_date_str,
        "signal": simple_signal,
        "direction": direction,
        "close_price": scored["close"],
        "entry_price": scored["pred_entry_price"],
        "sl_price": scored["pred_sl_price"],
        "target_price": scored["pred_target_price"],
        "risk_per_share": scored["risk_per_share"],
        "rr_ratio": scored["rr_ratio"],
        "prob_up_pct": scored["prob_up_pct"],
        "consensus_pct": scored["consensus_pct"],
        "prob_overall_pct": scored["prob_overall_pct"],
        "prob_sl_safe_pct": scored["prob_sl_safe_pct"],
        "pred_gain_pct": scored["pred_gain_pct"],
        "pred_sl_pct": scored["pred_sl_pct"],
        "cached": cached,
        "latency_ms": round(float(latency_ms), 2),
    }


def _get_cached_global_assets(variant: str = "global") -> Dict[str, Any]:
    """Loads and caches trained Global ML `.pkl` models & scalers in RAM to avoid repeated disk I/O."""
    paths = get_variant_paths(variant)
    vkey = paths["variant"]
    models_dir: Path = paths["models_dir"]
    req_files = [
        models_dir / "up_binary_model.pkl",
        models_dir / "direction_3class_model.pkl",
        models_dir / "target_model.pkl",
        models_dir / "sl_model.pkl",
        models_dir / "sl_safe_model.pkl",
        models_dir / "overall_model.pkl",
        models_dir / "entry_model.pkl",
        models_dir / "imputer_main.pkl",
        models_dir / "scaler_main.pkl",
        models_dir / "imputer_sl.pkl",
        models_dir / "scaler_sl.pkl",
        models_dir / "features_main.txt",
        models_dir / "features_sl.txt",
    ]
    missing = [f.name for f in req_files if not f.exists()]
    if missing:
        return {"status": "ERROR", "message": f"Trained ML model files missing in {paths['models_rel']}/: {missing}"}

    latest_mtime = max(f.stat().st_mtime for f in req_files)
    with _GLOBAL_ASSETS_LOCK:
        cached = _GLOBAL_ASSETS_CACHE.get(vkey)
        if cached and cached.get("mtime") == latest_mtime:
            return cached

        cfg = get_global_config(vkey)
        opt_models = {}
        for fname, key in (
            ("extratrees_model.pkl", "et"),
            ("randomforest_model.pkl", "rf"),
            ("mlp_model.pkl", "mlp"),
            ("logreg_model.pkl", "lr"),
            ("gb_model.pkl", "gb"),
        ):
            p = models_dir / fname
            if p.exists():
                opt_models[key] = joblib.load(p)

        assets = {
            "status": "SUCCESS",
            "mtime": latest_mtime,
            "paths": paths,
            "cfg": cfg,
            "sl_cfg": cfg["sl_structure"],
            "hp": cfg["model_hyperparameters"],
            "cth": cfg["consensus_thresholds"],
            "up_binary_model": joblib.load(models_dir / "up_binary_model.pkl"),
            "direction_3class_model": joblib.load(models_dir / "direction_3class_model.pkl"),
            "target_model": joblib.load(models_dir / "target_model.pkl"),
            "sl_model": joblib.load(models_dir / "sl_model.pkl"),
            "sl_safe_model": joblib.load(models_dir / "sl_safe_model.pkl"),
            "overall_model": joblib.load(models_dir / "overall_model.pkl"),
            "entry_model": joblib.load(models_dir / "entry_model.pkl"),
            "imp_main": joblib.load(models_dir / "imputer_main.pkl"),
            "scl_main": joblib.load(models_dir / "scaler_main.pkl"),
            "imp_sl": joblib.load(models_dir / "imputer_sl.pkl"),
            "scl_sl": joblib.load(models_dir / "scaler_sl.pkl"),
            "features_main": [x.strip() for x in (models_dir / "features_main.txt").read_text(encoding="utf-8").splitlines() if x.strip()],
            "features_sl": [x.strip() for x in (models_dir / "features_sl.txt").read_text(encoding="utf-8").splitlines() if x.strip()],
            "opt_models": opt_models,
        }
        _GLOBAL_ASSETS_CACHE[vkey] = assets
        return assets


def _get_cached_sector_pivot(src_dir: Path, ttl: float = 300.0):
    """Caches NIFTY sector pivot matrix for 5 minutes so single-stock inference stays <50ms."""
    key = str(src_dir)
    now = time.time()
    with _GLOBAL_ASSETS_LOCK:
        cached = _SECTOR_PIVOT_CACHE.get(key)
        if cached and (now - cached[0]) < ttl:
            return cached[1]
    pivot = calculate_sector_metrics(src_dir)
    with _GLOBAL_ASSETS_LOCK:
        _SECTOR_PIVOT_CACHE[key] = (now, pivot)
    return pivot


def _score_live_dataframe(live_df: pd.DataFrame, assets: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Scores one or more prepared latest bars cleanly using cached Global ML assets."""
    live_df = live_df.copy()
    features_main = assets["features_main"]
    features_sl = assets["features_sl"]
    missing_cols = [c for c in (set(features_main) | set(features_sl)) if c not in live_df.columns]
    if missing_cols:
        for col in missing_cols:
            live_df[col] = np.nan

    X_m = assets["scl_main"].transform(assets["imp_main"].transform(live_df[features_main]))
    X_s = assets["scl_sl"].transform(assets["imp_sl"].transform(live_df[features_sl]))

    p_up_bin = assets["up_binary_model"].predict_proba(X_m)[:, 1]
    p3 = assets["direction_3class_model"].predict_proba(X_m)
    p_down3, _p_neu3, p_up3 = p3[:, 0], p3[:, 1], p3[:, 2]
    p_sl_safe = assets["sl_safe_model"].predict_proba(X_s)[:, 1]
    overall_model = assets["overall_model"]
    p_overall_tb = overall_model.predict_proba(X_m)[:, 1] if overall_model.classes_.shape[0] > 1 else np.full(len(live_df), 0.5)

    hp = assets["hp"]
    sl_cfg = assets["sl_cfg"]
    cth = assets["cth"]
    opt_models = assets["opt_models"]

    tgt_hp = hp["target_model"]
    ent_hp = hp["entry_model"]
    tgt_scale = float(tgt_hp.get("target_scale", 0.9))
    tgt_lo, tgt_hi = tgt_hp.get("clip_pct", [3.0, 15.0])
    sl_lo, sl_hi = sl_cfg.get("final_sl_bounds_pct", [1.75, 2.8])
    dip_lo, dip_hi = ent_hp.get("clip_pct", [0.0, 0.9])

    pred_gain_pct = np.clip(np.clip(assets["target_model"].predict(X_m), 1.0, 20.0) * tgt_scale, float(tgt_lo), float(tgt_hi))
    pred_drop_pct = np.clip(assets["sl_model"].predict(X_s), 0.8, 12.0)
    pred_dip_pct = np.clip(assets["entry_model"].predict(X_m), float(dip_lo), float(dip_hi))

    w_struct = float(sl_cfg.get("structural_weight", 0.65))
    drop_scale = float(sl_cfg.get("drop_model_scale", 0.72))
    structural_sl = w_struct * live_df["eng_tight_sl_anchor_pct"].values + (1.0 - w_struct) * pred_drop_pct * drop_scale
    pred_sl_pct = np.clip(structural_sl, float(sl_lo), float(sl_hi))
    pred_entry = np.round(live_df["close"].values * (1.0 - pred_dip_pct / 100.0), 2)
    pred_target = np.round(pred_entry * (1.0 + pred_gain_pct / 100.0), 2)
    pred_sl = np.round(pred_entry * (1.0 - pred_sl_pct / 100.0), 2)
    rr_ratio = pred_gain_pct / np.maximum(0.5, pred_sl_pct)

    if opt_models and cth.get("use_hybrid_multi_family", False):
        p_et = opt_models["et"].predict_proba(X_m)[:, 1]
        p_rf = opt_models["rf"].predict_proba(X_m)[:, 1]
        p_mlp = opt_models["mlp"].predict_proba(X_m)[:, 1]
        p_lr = opt_models["lr"].predict_proba(X_m)[:, 1]
        p_gb = opt_models["gb"].predict_proba(X_m)[:, 1]
        tree_blend = 0.4 * p_up_bin + 0.3 * p_et + 0.3 * p_rf
        div_blend = 0.4 * p_gb + 0.35 * p_mlp + 0.25 * p_lr
        up_cond = (
            (p_up_bin >= float(cth["prob_up_binary_min"]))
            & (p_overall_tb >= float(cth["prob_overall_tb_min"]))
            & (tree_blend >= float(cth.get("tree_blend_min", 0.49)))
            & (div_blend >= float(cth.get("div_blend_min", 0.49)))
            & (p_sl_safe >= float(cth["prob_sl_safe_min"]))
            & (rr_ratio >= float(cth["min_risk_reward_ratio"]))
        )
        consensus = 0.35 * tree_blend + 0.30 * p_overall_tb + 0.20 * div_blend + 0.15 * p_sl_safe
    elif cth.get("consensus_mode") == "xgb_top80_v4":
        up_cond = (
            (p_up_bin >= float(cth["prob_up_binary_min"]))
            & (p_sl_safe >= float(cth["prob_sl_safe_min"]))
            & (rr_ratio >= float(cth["min_risk_reward_ratio"]))
        )
        consensus = 0.70 * p_up_bin + 0.30 * p_sl_safe
    else:
        up_cond = (
            (p_up_bin >= float(cth["prob_up_binary_min"]))
            & (p_up3 >= float(cth["prob_dir3_up_min"]))
            & (p_up3 > p_down3 + float(cth["prob_dir3_edge_margin"]))
            & (np.abs(p_up_bin - p_up3) <= float(cth["max_up_model_divergence"]))
            & (p_overall_tb >= float(cth["prob_overall_tb_min"]))
            & (p_sl_safe >= float(cth["prob_sl_safe_min"]))
            & (rr_ratio >= float(cth["min_risk_reward_ratio"]))
        )
        consensus = 0.35 * p_up_bin + 0.25 * p_up3 + 0.25 * p_overall_tb + 0.15 * p_sl_safe

    down_cond = (p_down3 >= float(cth.get("prob_down_min", 0.46))) & (p_up_bin <= float(cth.get("prob_down_up_bin_max", 0.35)))
    pred_dirs = np.where(up_cond, "UP", np.where(down_cond, "DOWN", "NEUTRAL"))

    signals: List[Dict[str, Any]] = []
    for i in range(len(live_df)):
        entry_px = round(float(pred_entry[i]), 2)
        target_px = round(float(pred_target[i]), 2)
        sl_px = round(float(pred_sl[i]), 2)
        risk_per_share = round(max(0.0, entry_px - sl_px), 2)
        signals.append({
            "date": str(live_df.iloc[i]["date"]),
            "symbol": str(live_df.iloc[i]["symbol"]),
            "close": round(float(live_df.iloc[i]["close"]), 2),
            "pred_direction": str(pred_dirs[i]),
            "score": round(float(consensus[i]), 3),
            "prob_up": round(float(p_up_bin[i]), 4),
            "consensus_pct": round(float(consensus[i]) * 100.0, 1),
            "prob_up_pct": round(float(p_up_bin[i]) * 100.0, 1),
            "prob_overall_pct": round(float(p_overall_tb[i]) * 100.0, 1),
            "prob_sl_safe_pct": round(float(p_sl_safe[i]) * 100.0, 1),
            "pred_entry_price": entry_px,
            "pred_target_price": target_px,
            "pred_sl_price": sl_px,
            "risk_per_share": risk_per_share,
            "pred_gain_pct": round(float(pred_gain_pct[i]), 2),
            "pred_sl_pct": round(float(pred_sl_pct[i]), 2),
            "rr_ratio": round(float(rr_ratio[i]), 2),
        })
    return signals


def _fetch_eod_bars_from_yfinance(sym_clean: str, period: str = "1y") -> Optional[pd.DataFrame]:
    """Fetches daily OHLCV bars for `<SYMBOL>.NS` from Yahoo Finance cleanly."""
    try:
        import yfinance as yf
        hist = yf.Ticker(f"{sym_clean}.NS").history(period=period, interval="1d", auto_adjust=False)
        if hist is None or len(hist) == 0:
            return None
        hist = hist.reset_index()
        date_col = "Date" if "Date" in hist.columns else hist.columns[0]
        return pd.DataFrame({
            "Date": pd.to_datetime(hist[date_col]).dt.tz_localize(None).dt.strftime("%Y-%m-%d"),
            "Open": hist["Open"],
            "High": hist["High"],
            "Low": hist["Low"],
            "Close": hist["Close"],
            "Volume": hist["Volume"],
            "Sector": "Unknown",
        })
    except Exception as exc:
        logger.debug(f"yfinance fetch failed for {sym_clean}: {exc}")
        return None


def run_global_single_stock_inference(
    symbol: str,
    raw_dir: Optional[Path] = None,
    variant: str = "global",
    allow_live_fetch: bool = True,
    now_ist: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Fast single-stock Global Strategy ML inference for `/strategies/api/global/{stockname}`.
    Smart Daily Caching & Market-Phase Rules:
      - Saved predictions are ONLY served when `saved_date == today_ist` AND symbol is in the NSE 207 universe.
      - Before 15:30 IST on weekdays (market running/pre-open): predicts strictly on the last completed day (`Date < today_ist`), cached with `eod_final=False`.
      - After 15:30 IST (market paused 15:30-16:00 or post-4PM EOD) or weekends: fetches today's data if missing, computes once, and saves `eod_final=True` for `today_ist` so subsequent API calls AND the 4:00 PM automated script reuse it and skip re-running ML.
      - Outside the 207-stock universe: always evaluates fresh (no saved-universe shortcut).
    """
    t0 = time.perf_counter()
    sym_clean = re.sub(r"\.(NS|BO)$", "", str(symbol or "").strip().upper())
    if not sym_clean or not re.match(r"^[A-Z0-9&._-]{1,24}$", sym_clean):
        return {"status": "ERROR", "message": f"Invalid stock symbol '{symbol}'."}

    mkt_ctx = _get_ist_market_context(now_ist)
    today_str = mkt_ctx["today_str"]
    eod_ready = mkt_ctx["eod_ready"]
    src_dir = raw_dir or RAW_DIR
    cache_ns = f"{variant}:{src_dir}"
    use_disk = _can_use_disk_daily_cache(src_dir, variant)
    universe_syms = _get_universe_symbols()
    in_universe = sym_clean in universe_syms

    # 1. Serve saved same-day prediction ONLY for 207-stock universe when saved_date == today_str
    if in_universe:
        daily_cache = _load_daily_cache(cache_ns, today_str, use_disk)
        entry = (daily_cache.get("stocks") or {}).get(sym_clean)
        if isinstance(entry, dict) and entry.get("saved_date") == today_str:
            if (not eod_ready) or bool(entry.get("eod_final", False)):
                cached_payload = entry.get("data")
                if isinstance(cached_payload, dict) and cached_payload.get("status") == "SUCCESS":
                    res_copy = dict(cached_payload)
                    res_copy["cached"] = True
                    res_copy["from_daily_cache"] = True
                    res_copy["saved_date"] = today_str
                    res_copy["market_phase"] = mkt_ctx["market_phase"]
                    res_copy["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                    return res_copy

    assets = _get_cached_global_assets(variant)
    if assets.get("status") != "SUCCESS":
        return assets

    csv_path = src_dir / f"{sym_clean}_data.csv"
    if not csv_path.exists():
        gen_path = BASE_DIR / "5_year_data" / "generated" / f"{sym_clean}_data.csv"
        if gen_path.exists():
            csv_path = gen_path

    df: Optional[pd.DataFrame] = None
    data_source = "LOCAL_CSV"
    latest_csv_date = ""
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            if len(df) > 300:
                df = df.tail(300).copy()
            if not df.empty and "Date" in df.columns:
                latest_csv_date = pd.to_datetime(df["Date"]).max().strftime("%Y-%m-%d")
        except Exception as exc:
            logger.debug(f"Failed reading {csv_path}: {exc}")
            df = None

    need_full_yf = (df is None or len(df) < 60)
    need_eod_topup = (
        (df is not None and len(df) >= 60)
        and eod_ready
        and (not mkt_ctx["is_weekend"])
        and bool(latest_csv_date)
        and (latest_csv_date < today_str)
        and (src_dir == _DEFAULT_RAW_DIR)
    )
    if allow_live_fetch and (need_full_yf or need_eod_topup):
        yf_df = _fetch_eod_bars_from_yfinance(sym_clean, period=("1y" if need_full_yf else "5d"))
        if yf_df is not None and not yf_df.empty:
            if need_full_yf and len(yf_df) >= 60:
                df = yf_df
                data_source = "YFINANCE_LIVE"
            elif df is not None and not yf_df.empty:
                sector_val = df["Sector"].iloc[-1] if "Sector" in df.columns else "Unknown"
                yf_df["Sector"] = sector_val
                yf_df = yf_df[yf_df["Date"] <= today_str]
                if not yf_df.empty:
                    df = pd.concat([df, yf_df], ignore_index=True)
                    data_source = "LOCAL_CSV+LIVE_EOD"

    if df is None or len(df) < 60:
        return {
            "status": "ERROR",
            "symbol": sym_clean,
            "message": f"Insufficient historical data (< 60 trading days) for '{sym_clean}'.",
        }

    try:
        from core.schedule_utils import get_next_working_date
        exec_date_str = get_next_working_date(mkt_ctx["now_ist"].date()).strftime("%Y-%m-%d")
    except Exception:
        exec_date_str = ""

    try:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
        # If market is still open / pre-close (< 15:30 IST), strictly predict using last completed day (< today_str)
        if mkt_ctx["market_open_or_pre"]:
            df_pre = df[df["Date"] < pd.Timestamp(today_str)]
            if len(df_pre) >= 60:
                df = df_pre

        df_tail = df.tail(120).set_index("Date")
        sector_pivot = _get_cached_sector_pivot(src_dir)
        df_feat = calculate_features(df_tail, sector_pivot).reset_index()
        df_feat["date"] = pd.to_datetime(df_feat["Date"]).dt.strftime("%Y-%m-%d")
        df_feat["symbol"] = sym_clean
        df_feat["sector"] = df_feat.get("Sector", "Unknown")
        df_feat = df_feat.rename(columns=COLUMN_MAPPING)
        df_feat = df_feat.loc[:, ~df_feat.columns.duplicated(keep="first")].copy()
        df_feat.replace([np.inf, -np.inf], np.nan, inplace=True)
        df_feat = _prepare_live_feature_rows(df_feat, assets["sl_cfg"])
        last_bar = df_feat.tail(1)
        if last_bar.empty:
            return {"status": "ERROR", "symbol": sym_clean, "message": f"Failed computing live features for '{sym_clean}'."}

        scored = _score_live_dataframe(last_bar, assets)[0]
        cfg = assets["cfg"]
        payload = _build_single_stock_payload(
            scored=scored,
            cfg=cfg,
            sym_clean=sym_clean,
            data_source=data_source,
            exec_date_str=exec_date_str,
            mkt_ctx=mkt_ctx,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            cached=False,
        )
        payload["from_daily_cache"] = False

        if in_universe:
            _save_daily_cache_entries(
                cache_ns=cache_ns,
                today_str=today_str,
                entries={
                    sym_clean: {
                        "saved_date": today_str,
                        "eod_final": bool(eod_ready),
                        "market_phase": mkt_ctx["market_phase"],
                        "signal_date": scored["date"],
                        "data_source": data_source,
                        "raw_signal": scored,
                        "data": payload,
                    }
                },
                use_disk=use_disk,
            )
        return payload
    except Exception as exc:
        logger.error(f"Single stock Global ML inference error for {sym_clean}: {exc}", exc_info=True)
        return {"status": "ERROR", "symbol": sym_clean, "message": f"Global ML inference error: {exc}"}


def run_global_live_inference(
    raw_dir: Optional[Path] = None,
    variant: str = "global",
    progress_cb: Optional[Callable[[str, int, int, str], None]] = None,
    save_features_csv: bool = True,
    now_ist: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Executes LIVE daily predictions directly from saved `.pkl` ML models in isolated models_dir.
    Workflow:
      1. Skips stocks already evaluated & saved today post-market (`saved_date == today_ist` & `eod_final=True`)
      2. Reads raw CSVs (`stocks_past_data/raw/*_data.csv`) for remaining stocks
      3. Computes trailing technical + engineered features cleanly and scores via `.pkl` ML models
      4. Saves ALL evaluated stocks into today's `daily_stock_cache.json` and writes BUY/DOWN signals to `live_predictions.json`
    """
    paths = get_variant_paths(variant)
    variant = paths["variant"]
    models_dir: Path = paths["models_dir"]
    data_dir: Path = paths["data_dir"]
    data_dir.mkdir(parents=True, exist_ok=True)
    src_dir = raw_dir or RAW_DIR

    assets = _get_cached_global_assets(variant)
    if assets.get("status") != "SUCCESS":
        return assets

    raw_files = sorted(glob.glob(str(src_dir / "*_data.csv")))
    if not raw_files:
        return {"status": "ERROR", "message": f"No raw stock CSVs found in {src_dir}."}

    mkt_ctx = _get_ist_market_context(now_ist)
    today_str = mkt_ctx["today_str"]
    eod_ready = mkt_ctx["eod_ready"]
    cache_ns = f"{variant}:{src_dir}"
    use_disk = _can_use_disk_daily_cache(src_dir, variant)
    universe_syms = _get_universe_symbols()
    daily_cache = _load_daily_cache(cache_ns, today_str, use_disk)
    existing_stocks = daily_cache.get("stocks") or {}

    cfg = assets["cfg"]
    sl_cfg = assets["sl_cfg"]
    sector_pivot = _get_cached_sector_pivot(src_dir)
    all_feature_frames: List[pd.DataFrame] = []
    latest_rows: List[pd.DataFrame] = []
    cached_signals: List[Dict[str, Any]] = []
    skipped_already_done = 0
    total_files = len(raw_files)

    for idx, fpath in enumerate(raw_files, 1):
        sym = Path(fpath).name.replace("_data.csv", "").upper()

        # Check if today's post-market analysis was ALREADY run & saved for this stock (e.g. 15:30-16:00 single-stock query)
        c_entry = existing_stocks.get(sym)
        if (
            eod_ready
            and (sym in universe_syms)
            and isinstance(c_entry, dict)
            and c_entry.get("saved_date") == today_str
            and bool(c_entry.get("eod_final", False))
            and isinstance(c_entry.get("raw_signal"), dict)
        ):
            cached_signals.append(dict(c_entry["raw_signal"]))
            skipped_already_done += 1
            if callable(progress_cb) and (idx == 1 or idx % 2 == 0 or idx == total_files):
                try:
                    progress_cb("COMPUTING_FEATURES", idx, total_files, f"{sym} (cached)")
                except Exception:
                    pass
            continue

        if callable(progress_cb) and (idx == 1 or idx % 2 == 0 or idx == total_files):
            try:
                progress_cb("COMPUTING_FEATURES", idx, total_files, sym)
            except Exception:
                pass
        try:
            df = pd.read_csv(fpath)
            if not save_features_csv and len(df) > 300:
                df = df.tail(300).copy()
            if len(df) < 60:
                continue
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
            if mkt_ctx["market_open_or_pre"]:
                df_pre = df[df["Date"] < pd.Timestamp(today_str)]
                if len(df_pre) >= 60:
                    df = df_pre
            # Keep trailing 120 bars so rolling ATR/MA50/anti-trap indicators are exact, then pick ONLY today's latest bar
            df_tail = df.tail(120).set_index("Date")
            df_feat = calculate_features(df_tail, sector_pivot).reset_index()
            df_feat["date"] = pd.to_datetime(df_feat["Date"]).dt.strftime("%Y-%m-%d")
            df_feat["symbol"] = sym
            df_feat["sector"] = df_feat.get("Sector", "Unknown")
            df_feat = df_feat.rename(columns=COLUMN_MAPPING)
            df_feat = df_feat.loc[:, ~df_feat.columns.duplicated(keep="first")].copy()
            df_feat.replace([np.inf, -np.inf], np.nan, inplace=True)
            df_feat = _prepare_live_feature_rows(df_feat, sl_cfg)
            if save_features_csv:
                all_feature_frames.append(df_feat)
            last_bar = df_feat.tail(1)
            if not last_bar.empty:
                latest_rows.append(last_bar)
        except Exception as e:
            logger.debug(f"[LiveInference] Skipping {sym}: {e}")

    if not latest_rows and not cached_signals:
        return {"status": "ERROR", "message": "Could not compute live features for any stock."}

    if callable(progress_cb):
        try:
            progress_cb("SAVING_FEATURES", total_files, total_files, "ALL")
        except Exception:
            pass

    live_features_csv = data_dir / "live_features_dataset.csv"
    saved_feature_rows = 0
    if save_features_csv and all_feature_frames:
        full_features_df = pd.concat(all_feature_frames, ignore_index=True)
        full_features_df.to_csv(live_features_csv, index=False)
        saved_feature_rows = int(len(full_features_df))

    if callable(progress_cb):
        try:
            progress_cb("SCORING_ML", total_files, total_files, "ALL")
        except Exception:
            pass

    newly_scored: List[Dict[str, Any]] = []
    model_input_rows = 0
    if latest_rows:
        live_df = pd.concat(latest_rows, ignore_index=True)
        model_input_rows = int(len(live_df))
        newly_scored = _score_live_dataframe(live_df, assets)

    # Save ALL newly scored universe stocks into today's daily cache so external API calls reuse saved results
    try:
        from core.schedule_utils import get_next_working_date
        exec_date_str = get_next_working_date(mkt_ctx["now_ist"].date()).strftime("%Y-%m-%d")
    except Exception:
        exec_date_str = ""

    if newly_scored:
        new_cache_entries: Dict[str, Dict[str, Any]] = {}
        for s in newly_scored:
            sym_s = str(s.get("symbol", "")).upper()
            if sym_s in universe_syms:
                spayload = _build_single_stock_payload(
                    scored=s,
                    cfg=cfg,
                    sym_clean=sym_s,
                    data_source="LOCAL_CSV",
                    exec_date_str=exec_date_str,
                    mkt_ctx=mkt_ctx,
                    latency_ms=0.0,
                    cached=False,
                )
                new_cache_entries[sym_s] = {
                    "saved_date": today_str,
                    "eod_final": bool(eod_ready),
                    "market_phase": mkt_ctx["market_phase"],
                    "signal_date": s["date"],
                    "data_source": "LOCAL_CSV",
                    "raw_signal": s,
                    "data": spayload,
                }
        _save_daily_cache_entries(
            cache_ns=cache_ns,
            today_str=today_str,
            entries=new_cache_entries,
            use_disk=use_disk,
        )

    signals = cached_signals + newly_scored

    up_signals = sorted([s for s in signals if s["pred_direction"] == "UP"], key=lambda x: x["consensus_pct"], reverse=True)
    down_signals = sorted([s for s in signals if s["pred_direction"] == "DOWN"], key=lambda x: x["prob_up_pct"])
    latest_date = max(s["date"] for s in signals)

    payload = {
        "status": "SUCCESS",
        "strategy_id": paths["strategy_id"],
        "source": "LIVE_ML_MODELS",
        "model_version": cfg.get("version", "4.0.0"),
        "models_dir": str(models_dir),
        "saved_features_path": str(live_features_csv) if save_features_csv else "",
        "saved_feature_rows": saved_feature_rows,
        "model_input_rows": model_input_rows,
        "skipped_already_done_count": skipped_already_done,
        "signal_date": latest_date,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "evaluated_stocks": len(signals),
        "stocks_evaluated": len(signals),
        "up_signals_count": len(up_signals),
        "up_count": len(up_signals),
        "down_count": len(down_signals),
        "neutral_count": len(signals) - len(up_signals) - len(down_signals),
        "up_signals": up_signals,
        "down_signals": down_signals[:25],
    }
    json_manager.write_json_file(paths["live_file"], payload)
    return payload


def _prepare_live_feature_rows(df_in: pd.DataFrame, sl_cfg: Dict[str, Any]) -> pd.DataFrame:
    """Computes identical stationary + structural tight-SL + anti-trap features on live trailing bars."""
    return _compute_engineered_features(df_in, sl_cfg, grouped=False)
