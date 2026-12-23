"""
VectorTrade - Live RSI Strategy Inference Service (Dip Ladder RSI-2 + ML Ensemble)
===================================================================================
Evaluates all NSE 200 equities at bar `t` close using exact Dip Ladder RSI-2 Pine rules
(Close > SMA(200) and RSI(2) < 10.0), extracts the exact 20 Pine features, and scores
each trigger with the frozen 50/50 LightGBM + XGBoost Meta-Labeling Ensemble.

Emits:
  - `up_signals` / `take_signals`: ML-selected BUY setups (`ml_prob >= optimal_threshold`)
  - `rejected_signals` / `skip_signals`: Triggered setups rejected by ML (`ml_prob < optimal_threshold`)
  - `all_candidates`: Every triggered setup (Selected + Not Selected) for full MongoDB audit logging
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.schedule_utils import get_next_working_date
from offline import json_manager

RAW_DATA_DIR = BASE_DIR / "stocks_past_data" / "raw"
GEN_DATA_DIR = BASE_DIR / "5_year_data" / "generated"

RSI_STRATEGY_DIR = BASE_DIR / "strategies" / "dip_ladder_rsi2"
RSI_RAW_CONFIG_PATH = RSI_STRATEGY_DIR / "raw_strategy" / "strategy_config.json"
RSI_MODELS_DIR = RSI_STRATEGY_DIR / "models"
RSI_FEATURE_COLS_PATH = RSI_STRATEGY_DIR / "data" / "feature_columns.json"

RSI_DATA_OUT_DIR = BASE_DIR / "5_year_data" / "strategies" / "rsi_strategy"
RSI_STATE_DIR = BASE_DIR / "data_store" / "strategies" / "rsi_strategy"
RSI_LIVE_FILE = RSI_STATE_DIR / "live_predictions.json"
RSI_STATE_FILE = RSI_STATE_DIR / "state.json"
RSI_LIVE_FEATURES_CSV = RSI_DATA_OUT_DIR / "live_rsi_features.csv"

for _d in (RSI_DATA_OUT_DIR, RSI_STATE_DIR):
    _d.mkdir(parents=True, exist_ok=True)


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


def _discover_ohlcv_files(raw_dir: Optional[Path] = None) -> Dict[str, Path]:
    """Discovers OHLCV CSVs with `stocks_past_data/raw` overriding `5_year_data/generated`."""
    files_map: Dict[str, Path] = {}
    if raw_dir is not None:
        if raw_dir.exists():
            for fp in sorted(raw_dir.glob("*_data.csv")):
                files_map[fp.name.replace("_data.csv", "").upper()] = fp
        return dict(sorted(files_map.items()))

    for folder in (GEN_DATA_DIR, RAW_DATA_DIR):
        if folder.exists():
            for fp in sorted(folder.glob("*_data.csv")):
                files_map[fp.name.replace("_data.csv", "").upper()] = fp
    return dict(sorted(files_map.items()))


def _load_rsi_assets() -> Dict[str, Any]:
    """Loads strategy parameters, frozen LightGBM + XGBoost models, imputer, and metadata."""
    req = [
        RSI_MODELS_DIR / "lgbm_model.joblib",
        RSI_MODELS_DIR / "xgb_model.joblib",
        RSI_MODELS_DIR / "imputer.joblib",
        RSI_MODELS_DIR / "model_metadata.json",
        RSI_FEATURE_COLS_PATH,
    ]
    missing = [str(p.relative_to(BASE_DIR)) for p in req if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing RSI Strategy ML artifacts: {missing}")

    meta = json.loads((RSI_MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    feature_cols = json.loads(RSI_FEATURE_COLS_PATH.read_text(encoding="utf-8"))
    raw_cfg = {}
    if RSI_RAW_CONFIG_PATH.exists():
        raw_cfg = json.loads(RSI_RAW_CONFIG_PATH.read_text(encoding="utf-8"))

    return {
        "lgbm": joblib.load(RSI_MODELS_DIR / "lgbm_model.joblib"),
        "xgb": joblib.load(RSI_MODELS_DIR / "xgb_model.joblib"),
        "imputer": joblib.load(RSI_MODELS_DIR / "imputer.joblib"),
        "meta": meta,
        "feature_cols": list(meta.get("feature_columns") or feature_cols),
        "raw_cfg": raw_cfg,
    }


def get_rsi_live_predictions() -> Dict[str, Any]:
    """Returns latest cached live RSI Strategy inference payload."""
    return json_manager.read_json_file(RSI_LIVE_FILE, default_val={}) or {}


def run_rsi_live_inference(
    raw_dir: Optional[Path] = None,
    progress_cb: Optional[Callable[[str, int, int, str], None]] = None,
    save_features_csv: bool = True,
) -> Dict[str, Any]:
    """
    Runs end-of-day live RSI Strategy inference across all up-to-date NSE 200 stocks.
    Evaluates bar `t` close strictly using Pine Dip Ladder RSI-2 rules and scores every
    trigger with the frozen 50/50 LightGBM + XGBoost ensemble.
    """
    try:
        assets = _load_rsi_assets()
    except Exception as exc:
        return {"status": "ERROR", "message": str(exc), "up_signals": [], "up_signals_count": 0}

    files_map = _discover_ohlcv_files(raw_dir=raw_dir)
    if not files_map:
        return {"status": "ERROR", "message": "No stock CSV files found for RSI Strategy.", "up_signals": [], "up_signals_count": 0}

    raw_cfg = assets.get("raw_cfg") or {}
    params = raw_cfg.get("parameters") or {}
    trend_len = int(params.get("trendLen", 200))
    rsi_len = int(params.get("rsiLen", 2))
    buy_below = float(params.get("buyBelow", 10.0))
    exit_len = int(params.get("exitLen", 5))
    stop_atr_mult = float(params.get("stopAtr", 2.5))
    t1_r = float(params.get("t1R", 0.75))

    meta = assets["meta"]
    feature_cols: List[str] = assets["feature_cols"]
    blend_weights = meta.get("blend_weights") or {"lgbm": 0.5, "xgb": 0.5}
    w_lgbm = float(blend_weights.get("lgbm", 0.5))
    w_xgb = float(blend_weights.get("xgb", 0.5))
    optimal_threshold = float(meta.get("optimal_threshold", 0.67))
    exec_date_str = get_next_working_date().strftime("%Y-%m-%d")

    symbols_sorted = sorted(files_map.keys())
    total_files = len(symbols_sorted)

    snap_records: List[Dict[str, Any]] = []
    max_observed_date = ""

    for idx, sym in enumerate(symbols_sorted, 1):
        fpath = files_map[sym]
        if callable(progress_cb) and (idx == 1 or idx % 2 == 0 or idx == total_files):
            try:
                progress_cb("COMPUTING_RSI", idx, total_files, sym)
            except Exception:
                pass
        try:
            df = pd.read_csv(fpath)
            if len(df) < trend_len + 15:
                continue
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date"]).drop_duplicates(subset=["Date"], keep="last").sort_values("Date").reset_index(drop=True)
            if len(df) < trend_len + 15:
                continue
            # Keep sufficient history for Wilder EMA convergence (tail 400 bars)
            if len(df) > 400:
                df = df.tail(400).reset_index(drop=True)

            dates = df["Date"].dt.strftime("%Y-%m-%d").tolist()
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

            t = len(df) - 1
            if t < trend_len:
                continue

            c_t = float(closes[t])
            st_t = float(sma_t[t])
            sx_t = float(sma_x[t])
            r_t = float(rsi_2[t])
            a_t = float(atr_14[t])
            v20_t = float(vol_20[t])
            dt_t = dates[t]
            if dt_t > max_observed_date:
                max_observed_date = dt_t

            if any(np.isnan(v) for v in (c_t, st_t, sx_t, r_t, a_t)) or c_t <= 0.0 or a_t <= 0.0:
                continue

            risk_1r = stop_atr_mult * a_t
            planned_stop = c_t - risk_1r
            t1_px = c_t + t1_r * risk_1r
            if planned_stop <= 0.0 or risk_1r <= 0.0:
                continue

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
            ts_dt = pd.Timestamp(dt_t)

            triggered = bool((c_t > st_t) and (r_t < buy_below))
            snap_records.append({
                "symbol": sym,
                "sector": sector,
                "signal_date": dt_t,
                "execution_date": exec_date_str,
                "close": round(c_t, 2),
                "open": round(float(opens[t]), 2),
                "triggered": triggered,
                "entry_price": round(c_t, 2),
                "sl_price": round(planned_stop, 2),
                "target_price": round(t1_px, 2),
                "target_1_2": round(c_t + 2.0 * risk_1r, 2),
                "risk_per_share": round(max(0.01, c_t - planned_stop), 2),
                "sma_200": round(st_t, 4),
                "dist_sma_200_pct": round(((c_t - st_t) / st_t) * 100.0, 4),
                "sma_5": round(sx_t, 4),
                "dist_sma_5_pct": round(((c_t - sx_t) / sx_t) * 100.0, 4),
                "sma_5_vs_sma_200_pct": round(((sx_t - st_t) / st_t) * 100.0, 4),
                "rsi_2": round(r_t, 4),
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
                "atr_14": round(a_t, 4),
                "atr_pct": round((a_t / c_t) * 100.0, 4),
                "day_of_week": int(ts_dt.dayofweek),
                "month": int(ts_dt.month),
            })
        except Exception:
            continue

    if not snap_records:
        return {"status": "ERROR", "message": "No valid OHLCV rows evaluated for RSI Strategy.", "up_signals": [], "up_signals_count": 0}

    # Filter out any un-updated/stale symbols behind the latest market date
    fresh_records = [r for r in snap_records if r["signal_date"] == max_observed_date]
    if not fresh_records:
        fresh_records = snap_records

    df_snap = pd.DataFrame(fresh_records)
    X_raw = df_snap[feature_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)
    X_imp = assets["imputer"].transform(X_raw)
    lgbm_probs = assets["lgbm"].predict_proba(X_imp)[:, 1]
    xgb_probs = assets["xgb"].predict_proba(X_imp)[:, 1]
    ml_probs = w_lgbm * lgbm_probs + w_xgb * xgb_probs

    df_snap["lgbm_prob"] = np.round(lgbm_probs, 4)
    df_snap["xgb_prob"] = np.round(xgb_probs, 4)
    df_snap["ml_prob"] = np.round(ml_probs, 4)
    df_snap["ml_prob_pct"] = np.round(ml_probs * 100.0, 1)
    df_snap["optimal_threshold"] = optimal_threshold

    if callable(progress_cb):
        try:
            progress_cb("SAVING_RSI", total_files, total_files, "ALL")
        except Exception:
            pass

    if save_features_csv:
        try:
            df_snap.to_csv(RSI_LIVE_FEATURES_CSV, index=False)
        except Exception:
            pass

    take_signals: List[Dict[str, Any]] = []
    rejected_signals: List[Dict[str, Any]] = []
    all_candidates: List[Dict[str, Any]] = []

    triggered_df = df_snap[df_snap["triggered"]].sort_values("ml_prob", ascending=False)
    for _, row in triggered_df.iterrows():
        prob = float(row["ml_prob"])
        take = prob >= optimal_threshold
        entry_px = float(row["entry_price"])
        sl_px = float(row["sl_price"])
        tgt_px = float(row["target_price"])
        risk_sh = float(row["risk_per_share"])
        rr_ratio = round((tgt_px - entry_px) / max(0.01, risk_sh), 2)
        profit_pct = round(((tgt_px - entry_px) / entry_px) * 100.0, 2)
        loss_pct = round(((entry_px - sl_px) / entry_px) * 100.0, 2)

        sig_obj = {
            "date": str(row["signal_date"]),
            "signal_date": str(row["signal_date"]),
            "execution_date": exec_date_str,
            "symbol": str(row["symbol"]),
            "sector": str(row["sector"]),
            "strategy": "RSI Strategy",
            "strategy_id": "rsi_strategy",
            "action": "BUY",
            "close": float(row["close"]),
            "entry_price": entry_px,
            "sl_price": sl_px,
            "target_price": tgt_px,
            "target_1_2": float(row["target_1_2"]),
            "risk_per_share": risk_sh,
            "profit_pct": profit_pct,
            "loss_pct": loss_pct,
            "rr_ratio": rr_ratio,
            "predicted_r": round(prob * rr_ratio, 2),
            "rsi_2": round(float(row["rsi_2"]), 2),
            "sma_200": round(float(row["sma_200"]), 2),
            "atr_14": round(float(row["atr_14"]), 2),
            "ml_prob": round(prob, 4),
            "ml_prob_pct": round(prob * 100.0, 1),
            "lgbm_prob": round(float(row["lgbm_prob"]), 4),
            "xgb_prob": round(float(row["xgb_prob"]), 4),
            "optimal_threshold": optimal_threshold,
            "ml_decision": "TAKE" if take else "SKIP",
            "selected": take,
            "selection_reason": (
                f"Selected by RSI ML Ensemble (prob {prob:.4f} >= {optimal_threshold:.2f})"
                if take
                else f"Not Selected by ML Gate (prob {prob:.4f} < {optimal_threshold:.2f})"
            ),
        }
        all_candidates.append(sig_obj)
        if take:
            take_signals.append(sig_obj)
        else:
            rejected_signals.append(sig_obj)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    payload = {
        "status": "SUCCESS",
        "strategy_id": "rsi_strategy",
        "strategy_name": "RSI Strategy",
        "source": "RSI_LGBM_XGB_ENSEMBLE",
        "signal_date": max_observed_date or "--",
        "execution_date": exec_date_str,
        "generated_at": now_str,
        "optimal_threshold": optimal_threshold,
        "evaluated_stocks": int(len(df_snap)),
        "triggered_count": int(len(all_candidates)),
        "up_signals_count": int(len(take_signals)),
        "take_count": int(len(take_signals)),
        "rejected_count": int(len(rejected_signals)),
        "saved_features_path": str(RSI_LIVE_FEATURES_CSV) if save_features_csv else "",
        "up_signals": take_signals,
        "take_signals": take_signals,
        "rejected_signals": rejected_signals,
        "all_candidates": all_candidates,
    }
    json_manager.write_json_file(RSI_LIVE_FILE, payload)
    json_manager.write_json_file(RSI_STATE_FILE, {
        "status": "COMPLETED",
        "last_scan_date": max_observed_date,
        "execution_date": exec_date_str,
        "evaluated_stocks": int(len(df_snap)),
        "triggered_count": int(len(all_candidates)),
        "take_count": int(len(take_signals)),
        "rejected_count": int(len(rejected_signals)),
        "updated_at": now_str,
    })
    return payload
