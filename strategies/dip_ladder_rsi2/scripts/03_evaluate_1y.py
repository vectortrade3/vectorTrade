"""
Isolated ML Research & Meta-Labeling Pipeline — Part 3:
Strict Out-Of-Sample Evaluation on Unseen 1-Year Test Set (`test_1y.csv`).

Strictly isolated inside `strategies/dip_ladder_rsi2/`:
- Zero retraining, zero hyperparameter tuning, and zero threshold changes on test data.
- Loads frozen `lgbm_model.joblib`, `xgb_model.joblib`, `imputer.joblib`, and `model_metadata.json`.
- Zero writes to `offline/`, `online/`, or live MongoDB collections.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

STRATEGY_DIR = Path(__file__).resolve().parent.parent
RAW_STRATEGY_DIR = STRATEGY_DIR / "raw_strategy"
DATA_DIR = STRATEGY_DIR / "data"
MODELS_DIR = STRATEGY_DIR / "models"
RESULTS_DIR = STRATEGY_DIR / "results"

TEST_CSV_PATH = DATA_DIR / "test_1y.csv"
CONFIG_PATH = RAW_STRATEGY_DIR / "strategy_config.json"

INITIAL_CAPITAL_INR = 100000.0
UNIT_ALLOC_PCT = 10.0  # Fixed ₹10,000 per trigger (10% of ₹100,000 starting capital)
COMMISSION_PER_LEG_PCT = 0.0
ROUND_TRIP_COST_PCT = 0.0
SLIPPAGE_PCT = 0.0
TAXES_PCT = 0.0


def _compute_path_summary(
    df_sub: pd.DataFrame,
    daily_equity_series: List[float],
    daily_dd_series: List[float],
    initial_capital: float,
    total_universe_triggers: Optional[int] = None,
) -> Dict[str, Any]:
    n = int(len(df_sub))
    if n == 0:
        out = {
            "total_trades": 0,
            "profit_trades": 0,
            "loss_trades": 0,
            "neutral_trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "avg_return_per_trade_pct": 0.0,
            "total_net_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "avg_holding_days": 0.0,
            "final_equity_inr": round(initial_capital, 2),
        }
        if total_universe_triggers is not None:
            out["trades_skipped"] = int(total_universe_triggers)
        return out

    pnl = df_sub["net_pnl_pct"].to_numpy(dtype=np.float64)
    wins = int((df_sub["label"] == 1).sum())
    profit_cnt = int((df_sub["outcome"] == "PROFIT").sum())
    loss_cnt = int((df_sub["outcome"] == "LOSS").sum())
    neutral_cnt = int((df_sub["outcome"] == "NEUTRAL").sum())

    gross_wins = float(pnl[pnl > 0.0].sum())
    gross_losses = float(np.abs(pnl[pnl < 0.0].sum()))
    pf = round(gross_wins / gross_losses, 4) if gross_losses > 0 else (99.99 if gross_wins > 0 else 0.0)

    final_eq = float(daily_equity_series[-1]) if daily_equity_series else initial_capital
    tot_ret_pct = round(((final_eq - initial_capital) / initial_capital) * 100.0, 2)
    max_dd = round(abs(min(daily_dd_series)) if daily_dd_series else 0.0, 2)

    out = {
        "total_trades": n,
        "profit_trades": profit_cnt,
        "loss_trades": loss_cnt,
        "neutral_trades": neutral_cnt,
        "win_rate_pct": round((wins / n) * 100.0, 2),
        "profit_factor": pf,
        "avg_return_per_trade_pct": round(float(pnl.mean()), 4),
        "total_net_return_pct": tot_ret_pct,
        "max_drawdown_pct": max_dd,
        "avg_holding_days": round(float(df_sub["holding_days"].mean()), 2),
        "final_equity_inr": round(final_eq, 2),
    }
    if total_universe_triggers is not None:
        out["trades_skipped"] = int(total_universe_triggers - n)
    return out


def _serialize_trades(df_sub: pd.DataFrame) -> List[Dict[str, Any]]:
    cols = [
        "symbol",
        "sector",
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
        "ml_prob",
        "ml_decision",
        "ml_correct",
    ]
    records = df_sub[cols].to_dict(orient="records")
    for r in records:
        r["holding_days"] = int(r["holding_days"])
        r["entry_price"] = round(float(r["entry_price"]), 2)
        r["stop_loss_price"] = round(float(r["stop_loss_price"]), 2)
        r["target_price"] = round(float(r["target_price"]), 2)
        r["exit_price"] = round(float(r["exit_price"]), 2)
        r["gross_pnl_pct"] = round(float(r["gross_pnl_pct"]), 4)
        r["net_pnl_pct"] = round(float(r["net_pnl_pct"]), 4)
        r["ml_prob"] = round(float(r["ml_prob"]), 4)
        r["ml_correct"] = bool(r["ml_correct"])
    return records


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load strictly frozen Part 2 model artifacts & metadata
    lgbm_model = joblib.load(MODELS_DIR / "lgbm_model.joblib")
    xgb_model = joblib.load(MODELS_DIR / "xgb_model.joblib")
    imputer = joblib.load(MODELS_DIR / "imputer.joblib")
    model_meta: Dict[str, Any] = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    strat_cfg: Dict[str, Any] = json.loads(CONFIG_PATH.read_text(encoding="utf-8")) if CONFIG_PATH.exists() else {}
    ds_sum_path = RESULTS_DIR / "dataset_summary.json"
    ds_sum: Dict[str, Any] = json.loads(ds_sum_path.read_text(encoding="utf-8")) if ds_sum_path.exists() else {}
    split_start = (ds_sum.get("split") or {}).get("test_start_date")

    feature_cols: List[str] = model_meta["feature_columns"]
    weights = model_meta["blend_weights"]
    w_lgbm = float(weights["lgbm"])
    w_xgb = float(weights["xgb"])
    optimal_threshold = float(model_meta["optimal_threshold"])

    # 2. Load unseen test_1y.csv sorted ascending by entry_date
    test_df = pd.read_csv(TEST_CSV_PATH)
    test_df = test_df.sort_values(["entry_date", "symbol"]).reset_index(drop=True)

    # 3. Transform ONLY saved feature_columns with saved imputer
    X_test_raw = test_df[feature_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)
    X_test_imp = imputer.transform(X_test_raw)

    # 4. Score every test row using frozen weights and threshold
    lgbm_prob = lgbm_model.predict_proba(X_test_imp)[:, 1]
    xgb_prob = xgb_model.predict_proba(X_test_imp)[:, 1]
    ml_prob = w_lgbm * lgbm_prob + w_xgb * xgb_prob

    y_true = test_df["label"].astype(int).to_numpy()
    y_pred = (ml_prob >= optimal_threshold).astype(int)
    ml_decision = np.where(y_pred == 1, "TAKE", "SKIP")
    ml_correct = ((y_pred == 1) & (y_true == 1)) | ((y_pred == 0) & (y_true == 0))

    scored_df = test_df.copy()
    scored_df["lgbm_prob"] = np.round(lgbm_prob, 6)
    scored_df["xgb_prob"] = np.round(xgb_prob, 6)
    scored_df["ml_prob"] = np.round(ml_prob, 6)
    scored_df["ml_decision"] = ml_decision
    scored_df["ml_correct"] = ml_correct

    scored_csv_path = RESULTS_DIR / "test_1y_scored.csv"
    scored_df.to_csv(scored_csv_path, index=False)

    # 5. Chronological daily equity curves (Starting Capital = ₹100,000, Fixed ₹10,000/trade)
    unit_capital_inr = INITIAL_CAPITAL_INR * (UNIT_ALLOC_PCT / 100.0)
    scored_df["pnl_inr"] = unit_capital_inr * (scored_df["net_pnl_pct"].astype(float) / 100.0)

    taken_df = scored_df[scored_df["ml_decision"] == "TAKE"].copy().reset_index(drop=True)

    all_dates = sorted(
        set(scored_df["entry_date"].astype(str)).union(set(scored_df["exit_date"].astype(str)))
    )
    wo_by_exit = scored_df.groupby("exit_date")["pnl_inr"].sum().to_dict()
    wi_by_exit = taken_df.groupby("exit_date")["pnl_inr"].sum().to_dict() if len(taken_df) else {}

    eq_wo = INITIAL_CAPITAL_INR
    eq_wi = INITIAL_CAPITAL_INR
    peak_wo = INITIAL_CAPITAL_INR
    peak_wi = INITIAL_CAPITAL_INR

    equity_curve: List[Dict[str, Any]] = []
    eq_wo_series: List[float] = []
    eq_wi_series: List[float] = []
    dd_wo_series: List[float] = []
    dd_wi_series: List[float] = []

    for dt_s in all_dates:
        eq_wo += float(wo_by_exit.get(dt_s, 0.0))
        eq_wi += float(wi_by_exit.get(dt_s, 0.0))
        if eq_wo > peak_wo:
            peak_wo = eq_wo
        if eq_wi > peak_wi:
            peak_wi = eq_wi
        dd_wo = -((peak_wo - eq_wo) / peak_wo) * 100.0 if peak_wo > 0 else 0.0
        dd_wi = -((peak_wi - eq_wi) / peak_wi) * 100.0 if peak_wi > 0 else 0.0

        eq_wo_series.append(eq_wo)
        eq_wi_series.append(eq_wi)
        dd_wo_series.append(dd_wo)
        dd_wi_series.append(dd_wi)

        equity_curve.append({
            "date": dt_s,
            "equity_without_ml": round(eq_wo, 2),
            "equity_with_ml": round(eq_wi, 2),
            "drawdown_without_ml_pct": round(dd_wo, 4),
            "drawdown_with_ml_pct": round(dd_wi, 4),
        })

    # 6. Compute Summaries, Deltas & ML Diagnostics
    summary_wo = _compute_path_summary(
        scored_df, eq_wo_series, dd_wo_series, INITIAL_CAPITAL_INR
    )
    summary_wi = _compute_path_summary(
        taken_df, eq_wi_series, dd_wi_series, INITIAL_CAPITAL_INR, total_universe_triggers=len(scored_df)
    )

    deltas = {
        "win_rate_delta_pct": round(summary_wi["win_rate_pct"] - summary_wo["win_rate_pct"], 2),
        "profit_factor_delta": round(summary_wi["profit_factor"] - summary_wo["profit_factor"], 4),
        "net_return_delta_pct": round(summary_wi["total_net_return_pct"] - summary_wo["total_net_return_pct"], 2),
        "max_dd_delta_pct": round(summary_wi["max_drawdown_pct"] - summary_wo["max_drawdown_pct"], 2),
        "avg_return_per_trade_delta_pct": round(
            summary_wi["avg_return_per_trade_pct"] - summary_wo["avg_return_per_trade_pct"], 4
        ),
    }

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    ml_diagnostics = {
        "roc_auc": round(float(roc_auc_score(y_true, ml_prob)), 4),
        "lgbm_roc_auc": round(float(roc_auc_score(y_true, lgbm_prob)), 4),
        "xgb_roc_auc": round(float(roc_auc_score(y_true, xgb_prob)), 4),
        "accuracy_pct": round(float(accuracy_score(y_true, y_pred)) * 100.0, 2),
        "precision_pct": round(float(precision_score(y_true, y_pred, zero_division=0)) * 100.0, 2),
        "recall_pct": round(float(recall_score(y_true, y_pred, zero_division=0)) * 100.0, 2),
        "confusion_matrix": {
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
        },
        "top_10_features": model_meta.get("feature_importance", [])[:10],
    }

    comparison_payload = {
        "metadata": {
            "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "strategy_id": "dip_ladder_rsi2",
            "strategy_name": strat_cfg.get("strategy_name", "Dip Ladder: RSI-2 Pullback Strategy [AlgoNexta]"),
            "test_date_range": {
                "window_start": str(split_start or scored_df["entry_date"].min()),
                "entry_min": str(scored_df["entry_date"].min()),
                "entry_max": str(scored_df["entry_date"].max()),
                "exit_max": str(scored_df["exit_date"].max()),
            },
            "optimal_threshold": optimal_threshold,
            "blend_weights": weights,
            "commission_per_leg": COMMISSION_PER_LEG_PCT,
            "round_trip_cost_pct": ROUND_TRIP_COST_PCT,
            "slippage": SLIPPAGE_PCT,
            "taxes": TAXES_PCT,
            "cost_per_trade_pct": ROUND_TRIP_COST_PCT,
            "cost_label": "0.00% (Gross Strategy Only)",
            "initial_capital_inr": INITIAL_CAPITAL_INR,
            "unit_trade_allocation_pct": UNIT_ALLOC_PCT,
            "unit_trade_allocation_inr": unit_capital_inr,
        },
        "summary_without_ml": summary_wo,
        "summary_with_ml": summary_wi,
        "deltas": deltas,
        "ml_diagnostics": ml_diagnostics,
        "equity_curve": equity_curve,
        "trades_without_ml": _serialize_trades(scored_df),
        "trades_with_ml": _serialize_trades(taken_df),
    }

    comp_json_path = RESULTS_DIR / "comparison_1y.json"
    comp_json_path.write_text(json.dumps(comparison_payload, indent=2), encoding="utf-8")

    # Print Side-by-Side Verification Summary Report
    print("=" * 82)
    print("DIP LADDER RSI-2 — PART 3 UNSEEN 1-YEAR EVALUATION (WITHOUT ML vs WITH ML)")
    print("=" * 82)
    print(f"Test Window       : {scored_df['entry_date'].min()} -> {scored_df['exit_date'].max()} (Last Entry: {scored_df['entry_date'].max()})")
    print(f"Frozen Threshold  : ml_prob >= {optimal_threshold:.2f} (50% LGBM + 50% XGB) | Cost: 0.00% (Gross Strategy Only)")
    print(f"Equity Simulation : ₹{INITIAL_CAPITAL_INR:,.0f} starting capital | ₹{unit_capital_inr:,.0f}/trade fixed unit sizing")
    print("-" * 82)
    print(f"{'Metric':<30s} | {'Without ML':>16s} | {'With ML':>16s} | {'Delta':>12s}")
    print("-" * 82)
    pln_wo = f"{summary_wo['profit_trades']}/{summary_wo['loss_trades']}/{summary_wo['neutral_trades']}"
    pln_wi = f"{summary_wi['profit_trades']}/{summary_wi['loss_trades']}/{summary_wi['neutral_trades']}"
    eq_delta = summary_wi["final_equity_inr"] - summary_wo["final_equity_inr"]
    print(f"{'Total Trades Taken':<30s} | {summary_wo['total_trades']:>16d} | {summary_wi['total_trades']:>16d} | {summary_wi['total_trades'] - summary_wo['total_trades']:>+12d}")
    print(f"{'Trades Skipped by ML':<30s} | {'0':>16s} | {summary_wi['trades_skipped']:>16d} | {'--':>12s}")
    print(f"{'Profit / Loss / Neutral':<30s} | {pln_wo:>16s} | {pln_wi:>16s} | {'--':>12s}")
    print(f"{'Win Rate %':<30s} | {summary_wo['win_rate_pct']:>15.2f}% | {summary_wi['win_rate_pct']:>15.2f}% | {deltas['win_rate_delta_pct']:>+11.2f}%")
    print(f"{'Profit Factor':<30s} | {summary_wo['profit_factor']:>16.4f} | {summary_wi['profit_factor']:>16.4f} | {deltas['profit_factor_delta']:>+12.4f}")
    print(f"{'Avg Net Return / Trade %':<30s} | {summary_wo['avg_return_per_trade_pct']:>+15.4f}% | {summary_wi['avg_return_per_trade_pct']:>+15.4f}% | {deltas['avg_return_per_trade_delta_pct']:>+11.4f}%")
    print(f"{'Total Net Return %':<30s} | {summary_wo['total_net_return_pct']:>+15.2f}% | {summary_wi['total_net_return_pct']:>+15.2f}% | {deltas['net_return_delta_pct']:>+11.2f}%")
    print(f"{'Final Equity (₹)':<30s} | {summary_wo['final_equity_inr']:>16,.2f} | {summary_wi['final_equity_inr']:>16,.2f} | {eq_delta:>+12,.2f}")
    print(f"{'Max Drawdown %':<30s} | {summary_wo['max_drawdown_pct']:>15.2f}% | {summary_wi['max_drawdown_pct']:>15.2f}% | {deltas['max_dd_delta_pct']:>+11.2f}%")
    print("-" * 82)
    print(
        f"ML Diagnostics    : ROC-AUC={ml_diagnostics['roc_auc']:.4f} "
        f"(LGBM={ml_diagnostics['lgbm_roc_auc']:.4f}, XGB={ml_diagnostics['xgb_roc_auc']:.4f}) | "
        f"Acc={ml_diagnostics['accuracy_pct']:.2f}% | Prec={ml_diagnostics['precision_pct']:.2f}% | Rec={ml_diagnostics['recall_pct']:.2f}%"
    )
    print(f"Confusion Matrix  : TP={tp} | FP={fp} | TN={tn} | FN={fn}")
    print("=" * 82)


if __name__ == "__main__":
    main()
