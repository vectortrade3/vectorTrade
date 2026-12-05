"""
CodeRabbit & Quantitative Audit Verification Tests for:
TASC 2026.03 "One Percent A Week" (1%/W) Strategy (`core/strategies/weekly_snapback.py`)
and VectorTrade Online UI/API (`online/app.py` & `online/templates/weekly_snapback.html`).
"""

import sys
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from core.strategies.weekly_snapback import (
    WeeklySnapbackConfig,
    prepare_stock_weekly_frame,
    run_weekly_snapback_backtest,
    STRATEGY_DATA_DIR,
)
from online.app import app as online_app


class TestWeeklySnapbackStrategyAndUI(unittest.TestCase):
    def test_01_no_same_bar_profit_and_next_day_activation(self):
        # Monday 2026-01-05 opens at 100.0 -> down1 = 99.0.
        # Monday dips to Low=98.8 (fills at 99.0) AND rallies to High=102.0 (>= 99*1.01=99.99).
        # Rule 3 forbids same-bar +1% exit on entry candle; must wait until Tuesday 2026-01-06!
        df = pd.DataFrame([
            {"Date": "2026-01-05", "Open": 100.0, "High": 102.0, "Low": 98.8, "Close": 99.5, "Volume": 100000},
            {"Date": "2026-01-06", "Open": 99.6, "High": 100.5, "Low": 99.4, "Close": 100.2, "Volume": 100000},
            {"Date": "2026-01-09", "Open": 100.2, "High": 101.0, "Low": 99.9, "Close": 100.8, "Volume": 100000},
        ])
        prep = prepare_stock_weekly_frame(df, "TEST1")
        cfg = WeeklySnapbackConfig(cost_pct=0.30, position_alloc_pct=10.0)
        res = run_weekly_snapback_backtest(prep, lookback_days=None, cfg=cfg, horizon_key="1y")

        self.assertEqual(res["summary"]["total_trades"], 1)
        tr = res["trades"][0]
        self.assertEqual(tr["entry_date"], "2026-01-05")
        self.assertEqual(tr["exit_date"], "2026-01-06")
        self.assertEqual(tr["exit_reason"], "PROFIT_1PCT")
        self.assertAlmostEqual(tr["entry_price"], 99.0, places=2)
        self.assertAlmostEqual(tr["exit_price"], 99.99, places=2)
        self.assertAlmostEqual(tr["gross_pnl_pct"], 1.00, places=2)
        self.assertAlmostEqual(tr["net_pnl_pct"], 0.70, places=2)

    def test_02_conservative_ambiguity_downgrades_to_breakeven_before_profit(self):
        # Monday 2026-01-05: wOpen=100, fills at 99.0, Low=98.8 (>= bet=98.505, no BE on Mon).
        # Tuesday 2026-01-06: BOTH Low=98.0 (< bet=98.505) AND High=101.0 (>= pt=99.99) occur!
        # Rule 6: assume Low < bet happened first -> downgrade target to fill=99.0, NOT +1% profit!
        # Since Close=98.4 (< 99.0), stays open until Wednesday where High=99.2 exits BREAKEVEN at 99.0!
        df = pd.DataFrame([
            {"Date": "2026-01-05", "Open": 100.0, "High": 99.4, "Low": 98.8, "Close": 99.1, "Volume": 100000},
            {"Date": "2026-01-06", "Open": 99.2, "High": 101.0, "Low": 98.0, "Close": 98.4, "Volume": 100000},
            {"Date": "2026-01-07", "Open": 98.5, "High": 99.2, "Low": 98.3, "Close": 99.1, "Volume": 100000},
            {"Date": "2026-01-09", "Open": 99.1, "High": 99.5, "Low": 98.8, "Close": 99.2, "Volume": 100000},
        ])
        prep = prepare_stock_weekly_frame(df, "AMBIG")
        res = run_weekly_snapback_backtest(prep, lookback_days=None, cfg=WeeklySnapbackConfig(cost_pct=0.30))

        self.assertEqual(res["summary"]["total_trades"], 1)
        tr = res["trades"][0]
        self.assertEqual(tr["exit_reason"], "BREAKEVEN")
        self.assertEqual(tr["exit_date"], "2026-01-07")
        self.assertTrue(tr["be_triggered"])
        self.assertEqual(tr["be_trigger_date"], "2026-01-06")
        self.assertAlmostEqual(tr["exit_price"], 99.0, places=2)
        self.assertAlmostEqual(tr["gross_pnl_pct"], 0.0, places=2)
        self.assertAlmostEqual(tr["net_pnl_pct"], -0.30, places=2)

    def test_03_gap_down_fill_holiday_monday_and_friday_close_and_max_1_per_week(self):
        # Monday 2026-01-12 is a holiday -> week starts Tuesday 2026-01-13 with Open=100.0 (down1=99.0).
        # Wednesday gaps down Open=97.0 -> fills at min(97.0, 99.0) = 97.0!
        # Stays below 97.0 -> Friday Close=96.0 exits FRIDAY_CLOSE.
        # Thursday also dips below down1 again -> MUST NOT take a 2nd trade in the same week!
        df = pd.DataFrame([
            {"Date": "2026-01-13", "Open": 100.0, "High": 100.5, "Low": 99.5, "Close": 100.2, "Volume": 100000},
            {"Date": "2026-01-14", "Open": 97.0, "High": 97.2, "Low": 96.4, "Close": 96.5, "Volume": 100000},
            {"Date": "2026-01-15", "Open": 96.4, "High": 96.8, "Low": 95.8, "Close": 96.2, "Volume": 100000},
            {"Date": "2026-01-16", "Open": 96.2, "High": 96.5, "Low": 95.7, "Close": 96.0, "Volume": 100000},
        ])
        prep = prepare_stock_weekly_frame(df, "GAPHOL")
        res = run_weekly_snapback_backtest(prep, lookback_days=None, cfg=WeeklySnapbackConfig(cost_pct=0.30))

        self.assertEqual(res["summary"]["total_trades"], 1)
        tr = res["trades"][0]
        self.assertAlmostEqual(tr["entry_price"], 97.0, places=2)
        self.assertEqual(tr["exit_reason"], "FRIDAY_CLOSE")
        self.assertAlmostEqual(tr["exit_price"], 96.0, places=2)

    def test_04_hard_sl_optional_parameter(self):
        df = pd.DataFrame([
            {"Date": "2026-01-05", "Open": 100.0, "High": 100.2, "Low": 99.0, "Close": 99.1, "Volume": 100000},
            {"Date": "2026-01-06", "Open": 98.8, "High": 99.0, "Low": 94.0, "Close": 94.5, "Volume": 100000},
            {"Date": "2026-01-09", "Open": 94.5, "High": 95.0, "Low": 94.0, "Close": 94.2, "Volume": 100000},
        ])
        prep = prepare_stock_weekly_frame(df, "HSL")
        res_hsl = run_weekly_snapback_backtest(prep, lookback_days=None, cfg=WeeklySnapbackConfig(hard_sl_pct=-3.0))
        self.assertEqual(res_hsl["trades"][0]["exit_reason"], "HARD_SL")
        self.assertAlmostEqual(res_hsl["trades"][0]["exit_price"], 99.0 * 0.97, places=2)

    def test_05_isolated_strategy_data_folder_populated(self):
        for fname in (
            "summary.json",
            "live_setups.json",
            "backtest_1y.json",
            "backtest_3y.json",
            "backtest_5y.json",
            "trades_1y.csv",
            "trades_3y.csv",
            "trades_5y.csv",
            "prepared_weekly_bars.csv",
        ):
            self.assertTrue((STRATEGY_DATA_DIR / fname).exists(), f"Missing isolated data file: {fname}")

    def test_06_online_ui_subnavbar_and_apis(self):
        with TestClient(online_app) as client:
            for tab, heading in (
                ("overview", "Overview &amp; Live Setups"),
                ("1y", "1 Year Results"),
                ("3y", "3 Years Results"),
                ("5y", "5 Years Results"),
            ):
                resp = client.get(f"/weekly-snapback?tab={tab}")
                self.assertEqual(resp.status_code, 200)
                html = resp.text
                self.assertIn("One Percent A Week (1%/W)", html)
                self.assertIn(heading, html)
                self.assertIn("data/weekly_snapback/", html)

            s_resp = client.get("/api/weekly-snapback/summary")
            self.assertEqual(s_resp.status_code, 200)
            s_data = s_resp.json()["data"]
            self.assertEqual(s_data["strategy_id"], "weekly_snapback")
            self.assertIn("1y", s_data["horizons"])
            self.assertIn("3y", s_data["horizons"])
            self.assertIn("5y", s_data["horizons"])

            for h in ("1y", "3y", "5y"):
                b_resp = client.get(f"/api/weekly-snapback/backtest/{h}")
                self.assertEqual(b_resp.status_code, 200)
                bt = b_resp.json()["data"]
                self.assertGreater(bt["summary"]["total_trades"], 0)
                self.assertGreater(len(bt["trades"]), 0)

            l_resp = client.get("/api/weekly-snapback/live-setups")
            self.assertEqual(l_resp.status_code, 200)
            self.assertGreater(len(l_resp.json()["data"]["setups"]), 0)


if __name__ == "__main__":
    unittest.main()
