"""
VectorTrade - Discovered Swing Trading Strategy (H19_BullRegime_52W_Pullback_Limit)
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
    return {
        "strategy_id": "discovered_strategy",
        "hypothesis_id": 'H19_BullRegime_52W_Pullback_Limit',
        "name": '52W High Leader 5D Shakeout Limit Swing',
        "enabled": False,
        "type": "swing_strategy",
    }


class DiscoveredSwingStrategy(BaseStrategy):
    """
    Pluggable BaseStrategy implementation for H19_BullRegime_52W_Pullback_Limit: 52W High Leader 5D Shakeout Limit Swing.
    Entry Formula: Close >= 0.85*high_250d_prev & Close > sma50 & ret_5d < -1.5 & rsi4 <= 38 & breadth >= 0.45 (limit -0.7%)
    Risk Rules: SL=2.6x ATR, TP=4.2x ATR, Max Hold=15d.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config or _load_default_config())
        self.hypothesis_id = str(self.config.get("hypothesis_id", 'H19_BullRegime_52W_Pullback_Limit'))
        catalog = {spec.hypothesis_id: (spec, fn) for spec, fn in _build_hypothesis_catalog()}
        if self.hypothesis_id not in catalog:
            raise KeyError(f"Hypothesis '{self.hypothesis_id}' not found in discovery catalog.")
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
            signals.append({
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
            })
        return signals

    def backtest(self, panel_df: pd.DataFrame, cost_pct: float = 0.30) -> Dict[str, Any]:
        """Runs full chronological backtest using exact anti-leakage execution rules."""
        mask, score = self._signal_fn(panel_df)
        return simulate_hypothesis_partition(panel_df, self.spec, mask, score, cost_pct=cost_pct)
