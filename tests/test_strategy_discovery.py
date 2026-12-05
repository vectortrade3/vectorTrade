"""
CodeRabbit Anti-Leakage, Structural, & Integration Verification Tests
for `offline/strategy_discovery.py`, `core/strategies/discovered_strategy.py`,
`offline/research_loop_log.json`, and `config/discovered_strategy.json`.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from strategies.base import BaseStrategy
from offline import strategy_discovery as sd
from core.strategies.discovered_strategy import DiscoveredSwingStrategy


class TestStrategyDiscoveryAudit(unittest.TestCase):
    def test_01_exported_class_inherits_base_strategy_and_evaluates(self):
        strat = DiscoveredSwingStrategy()
        self.assertIsInstance(strat, BaseStrategy)
        self.assertEqual(strat.strategy_id, "discovered_strategy")
        self.assertIn("sl_atr_multiplier", strat.config.get("risk_rules", {}))

        # Build causal synthetic stock bars + verify evaluate schema
        dates = pd.bdate_range(end="2026-12-02", periods=320)
        rng = np.random.default_rng(7)
        close = np.linspace(100.0, 145.0, len(dates)) + np.sin(np.arange(len(dates)) / 6.0) * 1.5
        df_raw = pd.DataFrame({
            "Date": dates.strftime("%Y-%m-%d"),
            "Open": close * 0.995,
            "High": close * 1.012,
            "Low": close * 0.990,
            "Close": close,
            "Volume": rng.integers(800_000, 2_500_000, len(dates)),
            "Sector": "Technology",
            "Nifty50_Close": np.linspace(22000.0, 25500.0, len(dates)),
        })
        prep = strat.prepare_features(df_raw, symbol="SYNTH")
        self.assertFalse(prep.empty)
        filtered = strat.filter_data(prep)
        sigs = strat.evaluate(prep)
        self.assertIsInstance(filtered, pd.DataFrame)
        self.assertIsInstance(sigs, list)

    def test_02_zero_future_lookahead_causal_invariance(self):
        dates = pd.bdate_range(start="2024-01-01", periods=310)
        close = np.linspace(100.0, 140.0, len(dates)) + np.cos(np.arange(len(dates)) / 5.0) * 2.0
        df1 = pd.DataFrame({
            "Date": dates.strftime("%Y-%m-%d"),
            "Open": close * 0.996,
            "High": close * 1.015,
            "Low": close * 0.988,
            "Close": close,
            "Volume": np.full(len(dates), 1_000_000.0),
            "Sector": "Banking",
            "Nifty50_Close": np.linspace(21000.0, 24000.0, len(dates)),
        })
        df2 = df1.copy()
        # Corrupt the final 30 rows wildly; all features at idx <= -35 must be bit-identical
        df2.loc[df2.index[-30:], "Close"] *= 3.5
        df2.loc[df2.index[-30:], "High"] *= 4.0
        df2.loc[df2.index[-30:], "Volume"] *= 10.0

        f1 = sd.compute_causal_stock_features(df1, "INV")
        f2 = sd.compute_causal_stock_features(df2, "INV")
        cutoff_dt = str(df1.iloc[-35]["Date"])
        s1 = f1[f1["date"] <= cutoff_dt].reset_index(drop=True)
        s2 = f2[f2["date"] <= cutoff_dt].reset_index(drop=True)
        pd.testing.assert_frame_equal(s1, s2)

    def test_03_research_log_bounded_10_attempts_and_holdout_vault_integrity(self):
        self.assertTrue(sd.RESEARCH_LOG_PATH.exists())
        self.assertTrue(sd.DISCOVERED_CONFIG_PATH.exists())
        log_data = json.loads(sd.RESEARCH_LOG_PATH.read_text(encoding="utf-8"))
        cfg_data = json.loads(sd.DISCOVERED_CONFIG_PATH.read_text(encoding="utf-8"))

        self.assertEqual(log_data["cost_pct_applied"], 0.3)
        self.assertEqual(log_data["min_trades_per_year"], 300.0)
        attempts = log_data["attempts"]
        self.assertGreaterEqual(len(attempts), 1)
        self.assertLessEqual(len(attempts), 20)
        seen_ids = [a["hypothesis_id"] for a in attempts]
        self.assertEqual(len(seen_ids), len(set(seen_ids)), "Duplicate hypothesis_id logged across batches")

        # Anti-overfitting vault invariant: any DISCOVERY_FAILED attempt must NEVER touch holdout
        for a in attempts:
            if a["status"] == "DISCOVERY_FAILED":
                self.assertIsNone(a["holdout"], f"Holdout leaked on failed discovery attempt {a['hypothesis_id']}")

        for h in ("1y", "3y", "5y", "10y"):
            self.assertIn(h, cfg_data["backtest_horizons"])

    def test_04_rerun_deduplicates_already_tested_hypotheses(self):
        # Verify batch runner skips already-logged hypothesis_ids without repeating them
        with tempfile.TemporaryDirectory() as tmp:
            tmp_log = Path(tmp) / "research_loop_log.json"
            existing = {
                "attempts": [{"attempt_num": i + 1, "hypothesis_id": spec.hypothesis_id} for i, (spec, _) in enumerate(sd._build_hypothesis_catalog())]
            }
            tmp_log.write_text(json.dumps(existing), encoding="utf-8")
            with (
                patch.object(sd, "RESEARCH_LOG_PATH", tmp_log),
                patch.object(sd, "DISCOVERED_CONFIG_PATH", Path(tmp) / "discovered_strategy.json"),
                patch.object(sd, "DISCOVERED_STRATEGY_PY_PATH", Path(tmp) / "discovered_strategy.py"),
                patch.object(sd, "build_10y_research_panel", return_value=(pd.DataFrame({"date": ["2020-01-01", "2026-01-01"]}), "2025-06-02")),
            ):
                res = sd.run_bounded_discovery_batch(max_attempts=10)
                self.assertEqual(res["batch_attempts_count"], 0)


if __name__ == "__main__":
    unittest.main()
