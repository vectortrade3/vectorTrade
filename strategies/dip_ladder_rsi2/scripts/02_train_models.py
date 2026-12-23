"""
Isolated ML Research & Meta-Labeling Pipeline — Part 2:
Leak-Free LightGBM + XGBoost Meta-Labeling Ensemble Trainer.

Strictly isolated inside `strategies/dip_ladder_rsi2/`:
- Reads ONLY `data/train_9y.csv` and `data/feature_columns.json`.
- NEVER accesses `data/test_1y.csv` or live production files.
- Uses purged 5-fold TimeSeriesSplit (dropping train-fold rows whose `exit_date >= val_min_entry_date`)
  with per-fold median imputation fit strictly inside each train fold.
- Optimizes ensemble cutoff threshold exclusively on Out-Of-Fold (OOF) validation predictions,
  then refits final models on full `train_9y` using median CV best iterations.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

STRATEGY_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = STRATEGY_DIR / "data"
MODELS_DIR = STRATEGY_DIR / "models"

TRAIN_CSV_PATH = DATA_DIR / "train_9y.csv"
FEATURE_COLS_PATH = DATA_DIR / "feature_columns.json"

N_SPLITS = 5
RANDOM_STATE = 42
MIN_KEPT_PCT = 25.0
COMMISSION_PER_LEG_PCT = 0.0
ROUND_TRIP_COST_PCT = 0.0
SLIPPAGE_PCT = 0.0
TAXES_PCT = 0.0

AUDIT_DROP_COLUMNS = {
    "symbol",
    "sector",
    "entry_date",
    "signal_date",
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
}


def _eval_binary_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    preds = (probs >= 0.5).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "log_loss": round(float(log_loss(y_true, probs, labels=[0, 1])), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
    }


def _compute_trade_metrics(df_sub: pd.DataFrame) -> Dict[str, Any]:
    n = int(len(df_sub))
    if n == 0:
        return {
            "trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "avg_net_return_pct": 0.0,
            "total_net_return_pct": 0.0,
        }
    wins_cnt = int((df_sub["label"] == 1).sum())
    pnl = df_sub["net_pnl_pct"].to_numpy(dtype=np.float64)
    gross_win = float(pnl[pnl > 0.0].sum())
    gross_loss = float(np.abs(pnl[pnl < 0.0].sum()))
    pf = round(gross_win / gross_loss, 4) if gross_loss > 0 else (99.99 if gross_win > 0 else 0.0)
    return {
        "trades": n,
        "win_rate_pct": round((wins_cnt / n) * 100.0, 2),
        "profit_factor": pf,
        "avg_net_return_pct": round(float(pnl.mean()), 4),
        "total_net_return_pct": round(float(pnl.sum()), 2),
    }


def _aggregate_cv(fold_rows: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = ["roc_auc", "log_loss", "accuracy", "precision", "recall"]
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = np.array([r[k] for r in fold_rows], dtype=np.float64)
        out[k] = {
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std(ddof=0)), 4),
        }
    return out


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not TRAIN_CSV_PATH.exists() or not FEATURE_COLS_PATH.exists():
        raise FileNotFoundError("Missing Part 1 training dataset or feature_columns.json.")

    feature_cols: List[str] = json.loads(FEATURE_COLS_PATH.read_text(encoding="utf-8"))
    if any(c in AUDIT_DROP_COLUMNS for c in feature_cols):
        raise ValueError("Leakage check failed: audit/target column found in feature_columns.json.")

    train_df = pd.read_csv(TRAIN_CSV_PATH)
    train_df = train_df.sort_values(["entry_date", "symbol"]).reset_index(drop=True)

    # Strictly select ONLY feature_cols for ML matrix (all identifier/audit columns excluded)
    X_raw_df = train_df[feature_cols].replace([np.inf, -np.inf], np.nan).astype(np.float64)
    y = train_df["label"].astype(int).to_numpy()
    exit_dates = train_df["exit_date"].astype(str).to_numpy()
    entry_dates = train_df["entry_date"].astype(str).to_numpy()

    tscv = TimeSeriesSplit(n_splits=N_SPLITS)

    lgbm_fold_metrics: List[Dict[str, float]] = []
    xgb_fold_metrics: List[Dict[str, float]] = []
    ens_fold_metrics: List[Dict[str, float]] = []
    fold_details: List[Dict[str, Any]] = []
    lgbm_best_iters: List[int] = []
    xgb_best_iters: List[int] = []
    oof_frames: List[pd.DataFrame] = []

    for fold_num, (tr_idx, val_idx) in enumerate(tscv.split(X_raw_df), start=1):
        val_min_entry = str(entry_dates[val_idx].min())
        # Purge gap: remove any training row whose trade closes on/after the validation fold's first entry date
        keep_mask = exit_dates[tr_idx] < val_min_entry
        purged_tr_idx = tr_idx[keep_mask]
        purged_rows = int(len(tr_idx) - len(purged_tr_idx))
        if len(purged_tr_idx) < 50:
            raise RuntimeError(f"Fold {fold_num} has insufficient rows after purge gap ({len(purged_tr_idx)}).")

        # Fit median imputer STRICTLY inside this CV training fold
        fold_imputer = SimpleImputer(strategy="median")
        X_tr = fold_imputer.fit_transform(X_raw_df.iloc[purged_tr_idx].to_numpy(dtype=np.float64))
        X_val = fold_imputer.transform(X_raw_df.iloc[val_idx].to_numpy(dtype=np.float64))
        y_tr = y[purged_tr_idx]
        y_val = y[val_idx]

        # Model A: LightGBM Classifier (regularized shallow trees + early stopping on val fold)
        lgbm_clf = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=4,
            num_leaves=15,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
        lgbm_clf.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        best_it_l = int(getattr(lgbm_clf, "best_iteration_", None) or 400)
        lgbm_best_iters.append(max(20, best_it_l))

        # Model B: XGBoost Classifier (regularized shallow trees + early stopping on val fold)
        xgb_clf = xgb.XGBClassifier(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=4,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            eval_metric="logloss",
            early_stopping_rounds=40,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        xgb_clf.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        best_it_x = int(getattr(xgb_clf, "best_iteration", None) or 399) + 1
        xgb_best_iters.append(max(20, best_it_x))

        p_lgbm = lgbm_clf.predict_proba(X_val)[:, 1]
        p_xgb = xgb_clf.predict_proba(X_val)[:, 1]
        p_ens = 0.50 * p_lgbm + 0.50 * p_xgb

        m_lgbm = _eval_binary_metrics(y_val, p_lgbm)
        m_xgb = _eval_binary_metrics(y_val, p_xgb)
        m_ens = _eval_binary_metrics(y_val, p_ens)

        lgbm_fold_metrics.append(m_lgbm)
        xgb_fold_metrics.append(m_xgb)
        ens_fold_metrics.append(m_ens)

        fold_details.append({
            "fold": fold_num,
            "train_rows_purged": int(len(purged_tr_idx)),
            "purged_overlap_rows": purged_rows,
            "val_rows": int(len(val_idx)),
            "val_date_min": val_min_entry,
            "val_date_max": str(entry_dates[val_idx].max()),
            "lgbm_best_iter": max(20, best_it_l),
            "xgb_best_iter": max(20, best_it_x),
            "lgbm": m_lgbm,
            "xgb": m_xgb,
            "ensemble": m_ens,
        })

        oof_frames.append(pd.DataFrame({
            "orig_idx": val_idx,
            "label": y_val,
            "net_pnl_pct": train_df.iloc[val_idx]["net_pnl_pct"].to_numpy(dtype=np.float64),
            "lgbm_prob": p_lgbm,
            "xgb_prob": p_xgb,
            "ens_prob": p_ens,
        }))

    oof_df = pd.concat(oof_frames, ignore_index=True)
    oof_total = len(oof_df)
    oof_baseline = _compute_trade_metrics(oof_df)
    train_full_baseline = _compute_trade_metrics(train_df)

    # OOF Threshold Sweep (0.45 to 0.75, step 0.01)
    sweep_rows: List[Dict[str, Any]] = []
    for thr in np.round(np.arange(0.45, 0.7501, 0.01), 2):
        sub = oof_df[oof_df["ens_prob"] >= thr]
        tm = _compute_trade_metrics(sub)
        kept_pct = round((tm["trades"] / oof_total) * 100.0, 2) if oof_total > 0 else 0.0
        sweep_rows.append({
            "threshold": float(thr),
            "trades_kept": tm["trades"],
            "trades_kept_pct": kept_pct,
            "win_rate_pct": tm["win_rate_pct"],
            "profit_factor": tm["profit_factor"],
            "avg_net_return_pct": tm["avg_net_return_pct"],
            "total_net_return_pct": tm["total_net_return_pct"],
        })

    eligible = [r for r in sweep_rows if r["trades_kept_pct"] >= MIN_KEPT_PCT]
    if not eligible:
        eligible = [r for r in sweep_rows if r["trades_kept"] > 0]
    best_thr_row = max(
        eligible,
        key=lambda r: (r["profit_factor"], r["avg_net_return_pct"], r["trades_kept"]),
    )
    optimal_threshold = float(best_thr_row["threshold"])

    # Final Full-Train Refit using median CV best iterations (zero test access)
    median_lgbm_iter = int(np.median(lgbm_best_iters))
    median_xgb_iter = int(np.median(xgb_best_iters))

    final_imputer = SimpleImputer(strategy="median")
    X_full_imp = final_imputer.fit_transform(X_raw_df.to_numpy(dtype=np.float64))

    final_lgbm = lgb.LGBMClassifier(
        n_estimators=median_lgbm_iter,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    final_lgbm.fit(X_full_imp, y)

    final_xgb = xgb.XGBClassifier(
        n_estimators=median_xgb_iter,
        learning_rate=0.03,
        max_depth=4,
        min_child_weight=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    final_xgb.fit(X_full_imp, y)

    # Combined normalized gain feature importance
    lgbm_gains = np.array(final_lgbm.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
    lgbm_norm = lgbm_gains / lgbm_gains.sum() if lgbm_gains.sum() > 0 else np.zeros_like(lgbm_gains)

    xgb_score_map = final_xgb.get_booster().get_score(importance_type="gain")
    xgb_gains = np.array([float(xgb_score_map.get(f"f{i}", 0.0)) for i in range(len(feature_cols))], dtype=np.float64)
    xgb_norm = xgb_gains / xgb_gains.sum() if xgb_gains.sum() > 0 else np.zeros_like(xgb_gains)

    comb_imp = 0.50 * lgbm_norm + 0.50 * xgb_norm
    feat_imp_list = sorted(
        [
            {
                "feature": feature_cols[i],
                "combined_gain_importance": round(float(comb_imp[i]), 6),
                "lgbm_gain_share": round(float(lgbm_norm[i]), 6),
                "xgb_gain_share": round(float(xgb_norm[i]), 6),
            }
            for i in range(len(feature_cols))
        ],
        key=lambda x: x["combined_gain_importance"],
        reverse=True,
    )

    # Save trained models, imputer, and metadata
    joblib.dump(final_lgbm, MODELS_DIR / "lgbm_model.joblib")
    joblib.dump(final_xgb, MODELS_DIR / "xgb_model.joblib")
    joblib.dump(final_imputer, MODELS_DIR / "imputer.joblib")

    cv_summary = {
        "n_splits": N_SPLITS,
        "purge_rule": "train_row.exit_date < val_fold.min_entry_date",
        "lgbm_median_best_iter": median_lgbm_iter,
        "xgb_median_best_iter": median_xgb_iter,
        "lgbm": _aggregate_cv(lgbm_fold_metrics),
        "xgb": _aggregate_cv(xgb_fold_metrics),
        "ensemble_50_50": _aggregate_cv(ens_fold_metrics),
        "folds": fold_details,
    }

    metadata = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "blend_weights": {"lgbm": 0.5, "xgb": 0.5},
        "commission_per_leg": COMMISSION_PER_LEG_PCT,
        "round_trip_cost_pct": ROUND_TRIP_COST_PCT,
        "slippage": SLIPPAGE_PCT,
        "taxes": TAXES_PCT,
        "cost_per_trade_pct": ROUND_TRIP_COST_PCT,
        "optimal_threshold": optimal_threshold,
        "optimal_threshold_selection_rule": f"max(profit_factor) on OOF subject to trades_kept_pct >= {MIN_KEPT_PCT}%",
        "optimal_threshold_oof_metrics": best_thr_row,
        "oof_unfiltered_baseline": oof_baseline,
        "train_full_unfiltered_baseline": train_full_baseline,
        "feature_columns": feature_cols,
        "cv_summary": cv_summary,
        "oof_threshold_sweep": sweep_rows,
        "feature_importance": feat_imp_list,
        "train_date_range": {
            "entry_min": str(entry_dates.min()),
            "entry_max": str(entry_dates.max()),
            "exit_max": str(exit_dates.max()),
        },
        "train_rows": int(len(train_df)),
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Concise Verification Output
    print("=" * 78)
    print("DIP LADDER RSI-2 — PART 2 PURGED CV & META-LABELING TRAINING REPORT")
    print("=" * 78)
    print(f"Train Rows : {len(train_df)} ({entry_dates.min()} -> {entry_dates.max()}, max exit {exit_dates.max()})")
    print(f"Features   : {len(feature_cols)} (strictly from feature_columns.json; test_1y.csv untouched)")
    print(f"Refit Trees: LightGBM={median_lgbm_iter} (median CV), XGBoost={median_xgb_iter} (median CV)")
    print("-" * 78)
    for m_name, key in [("LightGBM", "lgbm"), ("XGBoost", "xgb"), ("50/50 Ensemble", "ensemble_50_50")]:
        c = cv_summary[key]
        print(
            f"{m_name:15s} | AUC={c['roc_auc']['mean']:.4f}±{c['roc_auc']['std']:.4f} | "
            f"LogLoss={c['log_loss']['mean']:.4f}±{c['log_loss']['std']:.4f} | "
            f"Prec={c['precision']['mean']:.4f} | Rec={c['recall']['mean']:.4f}"
        )
    print("-" * 78)
    print(
        f"Train 9Y Full Baseline  : {train_full_baseline['trades']} trades | "
        f"WR={train_full_baseline['win_rate_pct']:.2f}% | PF={train_full_baseline['profit_factor']:.2f} | "
        f"AvgNet={train_full_baseline['avg_net_return_pct']:+.4f}%"
    )
    print(
        f"OOF Unfiltered Baseline : {oof_baseline['trades']} trades (100.0%) | "
        f"WR={oof_baseline['win_rate_pct']:.2f}% | PF={oof_baseline['profit_factor']:.2f} | "
        f"AvgNet={oof_baseline['avg_net_return_pct']:+.4f}%"
    )
    print(
        f"OOF Optimal Threshold   : {optimal_threshold:.2f} | {best_thr_row['trades_kept']} trades ({best_thr_row['trades_kept_pct']:.2f}%) | "
        f"WR={best_thr_row['win_rate_pct']:.2f}% | PF={best_thr_row['profit_factor']:.2f} | "
        f"AvgNet={best_thr_row['avg_net_return_pct']:+.4f}%"
    )
    print("-" * 78)
    print("Top 10 Features (Combined Gain Importance):")
    for idx, fi in enumerate(feat_imp_list[:10], start=1):
        print(f"  {idx:2d}. {fi['feature']:24s} -> {fi['combined_gain_importance']:.4f} (LGBM={fi['lgbm_gain_share']:.4f}, XGB={fi['xgb_gain_share']:.4f})")
    print("=" * 78)


if __name__ == "__main__":
    main()
