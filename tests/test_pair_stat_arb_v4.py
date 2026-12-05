"""
CodeRabbit Anti-Leakage, Financial Math, India VIX Overlay, 0.45% Cost, & UI Verification Tests
for `core/strategies/pair_stat_arb_v4.py`, `pair_strategy_v4_config.json`,
and Online/Offline `/pairs` + `/api/pairs/v4/*` endpoints.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from core.strategies import pair_stat_arb_v4 as v4
from offline.app import app as offline_flask_app
from online.app import app as online_fastapi_app


class TestPairStatArbV4(unittest.TestCase):
    def test_01_rolling_90d_zero_lookahead_invariance(self):
        rng = np.random.default_rng(99)
        dates = pd.bdate_range(start="2024-01-01", periods=220)
        n = len(dates)
        log_x = 5.5 + np.cumsum(rng.normal(0.0, 0.014, n))
        sp = np.zeros(n)
        for t in range(1, n):
            sp[t] = 0.85 * sp[t - 1] + rng.normal(0.0, 0.008)
        log_y = 0.8 + 1.05 * log_x + sp

        df_x1 = pd.DataFrame({
            "Date": dates.strftime("%Y-%m-%d"),
            "Open": np.exp(log_x) * 0.997,
            "High": np.exp(log_x) * 1.01,
            "Low": np.exp(log_x) * 0.99,
            "Close": np.exp(log_x),
            "Adj Close": np.exp(log_x),
            "Volume": np.full(n, 1_500_000.0),
        })
        df_y1 = pd.DataFrame({
            "Date": dates.strftime("%Y-%m-%d"),
            "Open": np.exp(log_y) * 0.997,
            "High": np.exp(log_y) * 1.01,
            "Low": np.exp(log_y) * 0.99,
            "Close": np.exp(log_y),
            "Adj Close": np.exp(log_y),
            "Volume": np.full(n, 1_500_000.0),
        })

        # Wildly corrupt the final 25 trading bars
        df_x2 = df_x1.copy()
        df_y2 = df_y1.copy()
        df_x2.loc[df_x2.index[-25:], ["Open", "Close", "Adj Close"]] *= 0.30
        df_y2.loc[df_y2.index[-25:], ["Open", "Close", "Adj Close"]] *= 4.20

        s1 = v4.compute_rolling_pair_signals(df_y1, df_x1, lookback_days=90, min_valid_bars=30)
        s2 = v4.compute_rolling_pair_signals(df_y2, df_x2, lookback_days=90, min_valid_bars=30)
        cutoff_dt = str(dates[-26].strftime("%Y-%m-%d"))
        p1 = s1[s1["date"] <= cutoff_dt].reset_index(drop=True)
        p2 = s2[s2["date"] <= cutoff_dt].reset_index(drop=True)
        pd.testing.assert_frame_equal(p1, p2)

    def test_02_cost_math_next_day_open_and_vix_freeze(self):
        rng = np.random.default_rng(7)
        dates = pd.bdate_range(end="2026-12-02", periods=320)
        n = len(dates)
        log_x = 6.0 + np.cumsum(rng.normal(0.0, 0.01, n))
        sp = np.zeros(n)
        for t in range(1, n):
            sp[t] = 0.82 * sp[t - 1] + rng.normal(0.0, 0.015)
        # Inject strong calm divergences with flattening slope inside final 200 days
        log_y = 0.4 + 1.0 * log_x + sp

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            raw_dir = tpath / "raw"
            raw_dir.mkdir(parents=True)
            for sym, lpx in (("SYMY", log_y), ("SYMX", log_x)):
                c = np.exp(lpx)
                o = c * rng.uniform(0.996, 1.004, n)  # Distinct Open != Close
                pd.DataFrame({
                    "Date": dates.strftime("%Y-%m-%d"),
                    "Open": o,
                    "High": np.maximum(o, c) * 1.01,
                    "Low": np.minimum(o, c) * 0.99,
                    "Close": c,
                    "Adj Close": c,
                    "Volume": np.full(n, 2_000_000.0),
                }).to_csv(raw_dir / f"{sym}_data.csv", index=False)

            pairs_file = tpath / "pairs.json"
            pairs_file.write_text(json.dumps([{
                "pair_id": "SYMY_SYMX",
                "stock_y": "SYMY",
                "stock_x": "SYMX",
                "sector": "Financial Services",
                "is_fno": True,
                "half_life_days": 8.0,
            }]), encoding="utf-8")

            # Normal VIX (~15) allows entries & verifies exact 0.45% round-trip cost on non-SL trades
            vix_norm = tpath / "vix_norm.csv"
            pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Close": np.full(n, 15.0)}).to_csv(vix_norm, index=False)
            res_norm = v4.run_pair_stat_arb_v4_backtest(
                horizon="1y",
                raw_dir=raw_dir,
                pairs_path=pairs_file,
                vix_csv=vix_norm,
                earnings_cache=tpath / "empty_earn.json",
                save_artifacts=False,
            )
            self.assertEqual(res_norm["summary"]["cost_pct_applied"], 0.45)
            for tr in res_norm["trades"]:
                self.assertAlmostEqual(tr["gross_pnl_pct"] - tr["net_pnl_pct"], 0.45, places=1)

            # High Panic VIX (27.0 >= 25.0) MUST freeze ALL new entries (0 trades!)
            vix_high = tpath / "vix_high.csv"
            pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Close": np.full(n, 27.0)}).to_csv(vix_high, index=False)
            res_high = v4.run_pair_stat_arb_v4_backtest(
                horizon="1y",
                raw_dir=raw_dir,
                pairs_path=pairs_file,
                vix_csv=vix_high,
                earnings_cache=tpath / "empty_earn.json",
                save_artifacts=False,
            )
            self.assertEqual(res_high["summary"]["total_trades"], 0)
            self.assertGreater(res_high["summary"]["indian_adaptations"]["vix_frozen_days"], 200)

    def test_03_online_and_offline_subnavbar_and_v4_apis(self):
        # 1. Online FastAPI (/pairs + /api/pairs/v4/*)
        with TestClient(online_fastapi_app) as oclient:
            html_res = oclient.get("/pairs")
            self.assertEqual(html_res.status_code, 200)
            txt = html_res.text
            for label in ("Pairs", "Result 1 Year", "Result 3 Years", "Result 5 Years"):
                self.assertIn(label, txt)
            for h in ("1y", "3y", "5y"):
                api_res = oclient.get(f"/api/pairs/v4/backtest/{h}")
                self.assertEqual(api_res.status_code, 200)
                payload = api_res.json()
                self.assertEqual(payload["status"], "SUCCESS")
                self.assertEqual(payload["data"]["summary"]["cost_pct_applied"], 0.45)
                self.assertIn("exit_breakdown", payload["data"]["summary"])
                self.assertGreater(len(payload["data"]["equity_curve"]), 100)

        # 2. Offline Flask (/pairs + /api/pairs/v4/*)
        oclient_flask = offline_flask_app.test_client()
        f_html = oclient_flask.get("/pairs").get_data(as_text=True)
        for label in ("Pairs", "Result 1 Year", "Result 3 Years", "Result 5 Years"):
            self.assertIn(label, f_html)
        sum_resp = oclient_flask.get("/api/pairs/v4/summary")
        self.assertEqual(sum_resp.status_code, 200)
        self.assertIn("1y", sum_resp.get_json()["data"]["horizons"])


if __name__ == "__main__":
    unittest.main()
