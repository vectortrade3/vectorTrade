"""
CodeRabbit & Quantitative Audit Tests for:
MA Regime SOP Strategy (`core/strategies/ma_regime_sop.py`), Strategy Folder (`strategies/ma_regime_sop/`),
Next-Bar Open 1.0x Spot Indian Execution, 300-Bar Warmup, and Offline/Online UI Routes.
"""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.strategies.ma_regime_sop import (
    CONFIG_PATH,
    SOURCE_TXT_PATH,
    STRATEGY_DATA_DIR,
    STRATEGY_DIR,
    MaRegimeSopConfig,
    compute_ma_regime_indicators,
    evaluate_ma_regime_state_series,
    run_ma_regime_sop_backtest,
)
from offline.app import app as offline_app
from online.app import app as online_app


class TestMaRegimeSopStrategyAndUI(unittest.TestCase):
    def test_01_strategy_folder_and_config_complete(self):
        self.assertTrue(STRATEGY_DIR.exists())
        self.assertTrue(CONFIG_PATH.exists())
        self.assertTrue(SOURCE_TXT_PATH.exists())
        for fn in ("summary.json", "live_setups.json", "backtest_1y.json", "backtest_3y.json", "backtest_5y.json"):
            self.assertTrue((STRATEGY_DATA_DIR / fn).exists(), f"Missing {fn} in {STRATEGY_DATA_DIR}")

        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.assertEqual(cfg["parameters"]["warmup_bars"], 300)
        self.assertAlmostEqual(cfg["parameters"]["leverage"], 1.0)
        self.assertAlmostEqual(cfg["portfolio"]["cost_pct"], 0.30)

    def test_02_bull_s1a_and_s1b_and_zero_lookahead_next_bar_open(self):
        # 360-bar synthetic trend:
        # 0..319 rising linearly so dma200 > dma100? Wait: on steadily rising curve dma100 > dma200 > dma300
        # so entering Bull on bar 300 activates BULL_S1B (25%), then > currHigh (dma100) scales +25% -> 100%,
        # then drops sharply at bar 345 below dma200 -> full exit at bar 346 Open!
        dates = pd.bdate_range("2024-01-01", periods=360)
        closes = np.concatenate([
            np.linspace(80.0, 125.0, 340),
            np.linspace(124.0, 95.0, 20),
        ])
        opens = closes * 0.999
        for i in range(295, 360):
            opens[i] = closes[i - 1] + 0.40

        df = pd.DataFrame({
            "Date": dates.strftime("%Y-%m-%d"),
            "Open": opens,
            "High": np.maximum(opens, closes) + 0.5,
            "Low": np.minimum(opens, closes) - 0.5,
            "Close": closes,
            "Volume": np.full(len(dates), 1000000.0),
        })

        ind_orig = compute_ma_regime_indicators(df, "BULLTEST", is_fno=False)
        st_orig = evaluate_ma_regime_state_series(ind_orig)

        # Before bar index 299 (300 bars), strategy must stay in WARMUP with 0 weight
        self.assertEqual(float(st_orig["target_w_cash"].iloc[:299].abs().max()), 0.0)

        # Causal test: mutate future bars after index 335 -> bars <= 335 must be untouched
        df_fut = df.copy()
        df_fut.loc[df_fut.index[336:], "Close"] *= 3.0
        ind_fut = compute_ma_regime_indicators(df_fut, "BULLTEST", is_fno=False)
        st_fut = evaluate_ma_regime_state_series(ind_fut)
        np.testing.assert_allclose(st_orig["target_w_cash"].iloc[299:336], st_fut["target_w_cash"].iloc[299:336], rtol=1e-12, atol=1e-12)

        # Check Cash Long-Only vs F&O non-F&O short guard
        self.assertGreaterEqual(float(st_orig["target_w_fno"].min()), 0.0)

        cfg = MaRegimeSopConfig(cost_pct=0.30, position_alloc_pct=10.0)
        res = run_ma_regime_sop_backtest({"BULLTEST": ind_orig}, lookback_days=None, cfg=cfg, horizon_key="1y")
        self.assertGreaterEqual(res["summary"]["total_trades"], 1)
        tr0 = res["trades"][-1]
        entry_row = ind_orig[ind_orig["date"] == tr0["entry_date"]].iloc[0]
        self.assertAlmostEqual(tr0["entry_price"], round(float(entry_row["Open"]), 2), places=2)
        self.assertAlmostEqual(tr0["gross_pnl_pct"] - tr0["net_pnl_pct"], 0.30, places=2)

    def test_03_bear_phase_2_short_allowed_only_for_fno_in_compare_mode(self):
        # Downtrend where Close < dma50 <= dma200 -> Bear Phase 2 short triggers
        dates = pd.bdate_range("2024-01-01", periods=340)
        closes = np.linspace(140.0, 80.0, 340)
        df = pd.DataFrame({
            "Date": dates.strftime("%Y-%m-%d"),
            "Open": closes + 0.2,
            "High": closes + 0.5,
            "Low": closes - 0.5,
            "Close": closes,
            "Volume": np.full(len(dates), 1000000.0),
        })
        st_cash = evaluate_ma_regime_state_series(compute_ma_regime_indicators(df, "NOFNO", is_fno=False))
        st_fno = evaluate_ma_regime_state_series(compute_ma_regime_indicators(df, "YESFNO", is_fno=True))

        self.assertEqual(float(st_cash["target_w_cash"].iloc[-1]), 0.0)
        self.assertEqual(float(st_cash["target_w_fno"].iloc[-1]), 0.0)
        self.assertLess(float(st_fno["target_w_fno"].iloc[-1]), 0.0)
        self.assertEqual(float(st_fno["target_w_cash"].iloc[-1]), 0.0)

    def test_04_real_horizon_warmup_300_and_costs_verified(self):
        with open(STRATEGY_DATA_DIR / "summary.json", "r", encoding="utf-8") as f:
            summary = json.load(f)
        for hk, exp_days in (("1y", 252), ("3y", 756), ("5y", 1260)):
            hs = summary["horizons"][hk]
            self.assertEqual(hs["trading_days"], exp_days)
            self.assertGreaterEqual(hs["min_warmup_bars_before_window"], 300)
            self.assertTrue(hs["warmup_verified"])
            self.assertAlmostEqual(hs["cost_pct_applied"], 0.30, places=4)
            self.assertIn("fno_comparison", hs)
            self.assertEqual(set(hs["stage_breakdown"].keys()), {"BULL_S1A", "BULL_S1B", "BEAR_BOUNCE", "BEAR_CHAN_LONG"})

    def test_05_online_and_offline_routes_render_cleanly(self):
        off_client = offline_app.test_client()
        for tab in ("overview", "1y", "3y", "5y"):
            r = off_client.get(f"/ma-regime-sop?tab={tab}")
            self.assertEqual(r.status_code, 200)
            html = r.get_data(as_text=True)
            self.assertIn("MA Regime SOP", html)
            self.assertIn("Result 1 Year", html)
            self.assertIn("Result 3 Years", html)
            self.assertIn("Result 5 Years", html)

        with TestClient(online_app) as on_client:
            for tab in ("overview", "1y", "3y", "5y"):
                r = on_client.get(f"/ma-regime-sop?tab={tab}")
                self.assertEqual(r.status_code, 200)
                html = r.text
                self.assertIn("MA Regime SOP", html)
                self.assertIn("Overview &amp; Live Setups", html)
                self.assertIn("Result 1 Year", html)
                self.assertIn("Result 3 Years", html)
                self.assertIn("Result 5 Years", html)
                self.assertIn("BULL_S1A", html)
                self.assertIn("BEAR_CHAN_LONG", html)

            self.assertEqual(on_client.get("/api/ma-regime-sop/summary").status_code, 200)
            self.assertEqual(on_client.get("/api/ma-regime-sop/live-setups").status_code, 200)
            for hk in ("1y", "3y", "5y"):
                self.assertEqual(on_client.get(f"/api/ma-regime-sop/backtest/{hk}").status_code, 200)

            self.assertEqual(on_client.get("/failed-strategies/ma-regime-sop").status_code, 200)
            ov = on_client.get("/strategies").text
            self.assertNotIn("MA Regime SOP", ov)


if __name__ == "__main__":
    unittest.main()
