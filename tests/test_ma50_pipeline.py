import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from offline import app as offline_app_module
from offline import ma50_strategy_service as m50


class TestMA50StrategyPipelineAndUI(unittest.TestCase):
    def setUp(self):
        offline_app_module.app.config["TESTING"] = True
        self.client = offline_app_module.app.test_client()

    def test_01_setup_classification_bracket_day1_tiebreaker_and_14d_hold(self):
        cfg = m50.DEFAULT_MA50_CONFIG

        # Construct synthetic df_feat where bar 20 matches Base 50MA strictly (7D up MA50, Low-BB_Lower=5, Close>Open)
        n = 45
        dates = pd.bdate_range("2025-11-01", periods=n).strftime("%Y-%m-%d").tolist()
        df = pd.DataFrame({
            "date": dates,
            "open": [100.0] * n,
            "high": [104.0] * n,
            "low": [98.0] * n,
            "close": [102.0] * n,
            "ma50": np.linspace(90.0, 99.0, n),
            "bb_lower": [95.0] * n,  # low - bb_lower = 3.0 in [-10, 20]
            "atr_pct": [2.0] * n,
        })
        # Case A (bar 10): Setup 1 (Low=98, MA50~92 -> diff~6), Buy=105, SL=97, Target=121
        # Next day (bar 11): Red candle hitting BOTH Buy(105) and SL(97) -> Buy-then-SL => SL_HIT, hold=1
        df.loc[11, ["open", "high", "low", "close"]] = [106.0, 107.0, 96.0, 96.5]

        # Ensure non-target bars fail green check so only test bars trigger cleanly
        df["open"] = 103.0
        df["close"] = 101.0  # red default

        # Bar 10: green Base Setup -> Day 1 (bar 11) Red Buy-then-SL => SL_HIT hold_days=1
        df.loc[10, ["open", "high", "low", "close"]] = [100.0, 104.0, 98.0, 102.0]
        df.loc[11, ["open", "high", "low", "close"]] = [106.0, 107.0, 96.0, 96.5]

        # Bar 20: green Base Setup -> Day 1 (bar 21) Green SL-before-Buy (open=96 <= sl=97, high=106 >= buy=105),
        # then hits Target(121) on Day 5 (bar 25)!
        df.loc[20, ["open", "high", "low", "close"]] = [100.0, 104.0, 98.0, 102.0]
        df.loc[21, ["open", "high", "low", "close"]] = [96.0, 106.0, 96.0, 105.5]
        df.loc[25, "high"] = 122.0

        # Bar 29? Keep neutral over 14 days so bar 29 settles at NEUTRAL hold_days=14!
        # Wait: make bar 29 not interfere with bar 20..25; put neutral test in separate dataframe
        recs, b_cnt, nt_cnt = m50._extract_triggered_setups_for_stock(df, "TESTSYM", cfg)
        by_date = {r["date"]: r for r in recs}

        r10 = by_date[dates[10]]
        self.assertEqual(r10["setup_num"], 1)
        self.assertEqual(r10["buy_price"], 105.0)
        self.assertEqual(r10["sl_price"], 97.0)
        self.assertEqual(r10["target_price"], 121.0)
        self.assertEqual(r10["trade_outcome"], "SL_HIT")
        self.assertEqual(r10["hold_days"], 1)
        self.assertEqual(r10["day1_tie_breaker"], "BUY_THEN_SL_DAY1_FAIL")

        r20 = by_date[dates[20]]
        self.assertEqual(r20["trade_outcome"], "TARGET_HIT")
        self.assertEqual(r20["hold_days"], 5)
        self.assertEqual(r20["day1_tie_breaker"], "SL_BEFORE_BUY_DAY1_WATCH_FWD")

        # Verify next 14 days columns exist and are cleanly excluded from ML features
        for d in range(1, 15):
            self.assertIn(f"fwd_d{d}_close", r20)
        clean_feats = m50._get_clean_feature_cols(pd.DataFrame(recs))
        self.assertFalse(any(c.startswith("fwd_") for c in clean_feats))
        for leak in ("trade_outcome", "hold_days", "buy_price", "sl_price", "target_price", "net_return_pct"):
            self.assertNotIn(leak, clean_feats)

        # Verify Setup 2 (>30), Setup 3 (<-10), and NEUTRAL hold_days=14 resolution
        df2 = pd.DataFrame({
            "date": dates[:30],
            "open": [103.0] * 30,
            "high": [104.0] * 30,
            "low": [98.0] * 30,
            "close": [101.0] * 30,
            "ma50": np.linspace(55.0, 62.0, 30),  # Low(98) - MA50(~58) = +40 > 30 => Setup 2
            "bb_lower": [95.0] * 30,
            "atr_pct": [2.0] * 30,
        })
        df2.loc[10, ["open", "high", "low", "close"]] = [100.0, 104.0, 98.0, 102.0]
        df2.loc[11, ["open", "high", "low", "close"]] = [102.0, 106.0, 101.0, 105.0]  # triggers Buy=105 without hitting SL(97) or Target(121)
        recs2, _, _ = m50._extract_triggered_setups_for_stock(df2, "TEST2", cfg)
        self.assertEqual(len(recs2), 1)
        self.assertEqual(recs2[0]["setup_num"], 2)
        self.assertEqual(recs2[0]["trade_outcome"], "NEUTRAL")
        self.assertEqual(recs2[0]["hold_days"], 14)

        df2["ma50"] = np.linspace(112.0, 118.0, 30)  # Low(98) - MA50(~114) = -16 < -10 => Setup 3
        recs3, _, _ = m50._extract_triggered_setups_for_stock(df2, "TEST3", cfg)
        self.assertEqual(len(recs3), 1)
        self.assertEqual(recs3[0]["setup_num"], 3)

    def test_02_ui_routes_and_api_endpoints_serve_real_ma50_pages(self):
        for url in ("/ma50", "/ma50?tab=manipulation", "/ma50?tab=training", "/ma50?tab=results"):
            resp = self.client.get(url)
            self.assertEqual(resp.status_code, 200)
        for api_url in ("/api/ma50/state", "/api/ma50/results"):
            resp = self.client.get(api_url)
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()
            self.assertEqual(data["status"], "SUCCESS")

        # Verify persisted real training results contain Confusion Matrix & Separated Setup metrics
        res = self.client.get("/api/ma50/results").get_json()["results"]
        s = res["summary"]
        for key in (
            "total_trades",
            "tp_success_detected",
            "fn_success_missed",
            "fp_fail_predicted_success",
            "tn_fail_rejected",
            "success_detection_rate_pct",
            "end_of_year_gain_pct",
        ):
            self.assertIn(key, s)
        self.assertEqual(set(res["per_setup_summary"].keys()), {"setup_1", "setup_2", "setup_3"})

    def test_03_result_only_backtest_30d_routes_csv_and_api(self):
        for url in ("/ma50?tab=result_only_backtest", "/ma50/result_only_backtest", "/result_only_backtest"):
            resp = self.client.get(url)
            self.assertEqual(resp.status_code, 200, f"Failed {url}")
            html = resp.get_data(as_text=True)
            self.assertIn("result_only_backtest", html)
            self.assertIn("30 Trading Days", html)

        bt_resp = self.client.get("/api/ma50/backtest-30d/results")
        self.assertEqual(bt_resp.status_code, 200)
        bt = bt_resp.get_json()["results"]
        self.assertEqual(bt["mode"], "PURE_RULE_BACKTEST_NO_ML")
        self.assertEqual(bt["horizon_days"], 30)
        self.assertGreater(bt["summary"]["total_trades"], 100)

        # Verify 30D CSV stores setups + next 30 days prices + NEUTRAL at hold_days=30
        self.assertTrue(m50.MA50_BACKTEST_30D_CSV.exists())
        df30 = pd.read_csv(m50.MA50_BACKTEST_30D_CSV, nrows=50)
        self.assertIn("fwd_d30_close", df30.columns)
        self.assertIn("trade_outcome", df30.columns)
        self.assertIn("hold_days", df30.columns)
        self.assertLessEqual(int(df30["hold_days"].max()), 30)


if __name__ == "__main__":
    unittest.main()
