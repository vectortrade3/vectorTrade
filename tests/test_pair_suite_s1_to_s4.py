import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.strategies.pair_backtest_suite import (
    FNO_ROUND_TRIP_COST_PCT,
    STRATEGY_METADATA,
    compute_rolling_pair_signals,
    get_pair_strategy_backtest,
    get_pair_suite_bundle,
)


class TestPairSuiteS1ToS4(unittest.TestCase):
    def test_causal_signal_invariance_under_future_mutation(self):
        rng = np.random.default_rng(7)
        dates = pd.bdate_range("2022-01-03", periods=160)
        x = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, size=len(dates))))
        y = 1.2 * x * np.exp(rng.normal(0.0, 0.01, size=len(dates)))

        df_x = pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Open": x, "Close": x, "Adj Close": x, "Volume": 2e6})
        df_y = pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Open": y, "Close": y, "Adj Close": y, "Volume": 2e6})
        sig_orig = compute_rolling_pair_signals(df_y, df_x, lookback_days=90)

        df_y_fut = df_y.copy()
        df_y_fut.loc[df_y_fut.index[-20:], "Close"] *= 3.0
        df_y_fut.loc[df_y_fut.index[-20:], "Adj Close"] *= 3.0
        sig_fut = compute_rolling_pair_signals(df_y_fut, df_x, lookback_days=90)

        cut = len(sig_orig) - 21
        np.testing.assert_allclose(sig_orig["zscore"].iloc[90:cut], sig_fut["zscore"].iloc[90:cut], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sig_orig["beta"].iloc[90:cut], sig_fut["beta"].iloc[90:cut], rtol=1e-12, atol=1e-12)

    def test_suite_bundle_has_all_strategies_horizons_and_distinct_mechanics(self):
        bundle = get_pair_suite_bundle()
        for sk in ("s1", "s2", "s3", "s4"):
            self.assertIn(sk, bundle)
            self.assertEqual(bundle[sk]["meta"]["key"], sk)
            for h in ("1y", "3y", "5y"):
                bt = bundle[sk]["horizons"][h]
                s = bt["summary"]
                self.assertEqual(s["strategy_key"], sk)
                self.assertEqual(s["horizon"], h)
                self.assertAlmostEqual(float(s["cost_pct_applied"]), FNO_ROUND_TRIP_COST_PCT, places=6)
                self.assertGreater(s["total_trades"], 20)
                if bt["trades"]:
                    t0 = bt["trades"][0]
                    self.assertLess(t0["entry_date"], t0["exit_date"])
                    self.assertAlmostEqual(float(t0["gross_pnl_pct"]) - float(t0["net_pnl_pct"]), FNO_ROUND_TRIP_COST_PCT, places=3)

        # Verify distinct signature exit reasons for each version across 5y
        eb_s1 = bundle["s1"]["horizons"]["5y"]["summary"]["exit_breakdown"]
        eb_s2 = bundle["s2"]["horizons"]["5y"]["summary"]["exit_breakdown"]
        eb_s3 = bundle["s3"]["horizons"]["5y"]["summary"]["exit_breakdown"]
        eb_s4 = bundle["s4"]["horizons"]["5y"]["summary"]["exit_breakdown"]
        self.assertIn("TARGET_Z0.00", eb_s1)
        self.assertTrue(any(k.startswith("TP1+") for k in eb_s2))
        self.assertIn("OVERSHOOT_RUNNER_Z-0.20", eb_s3)
        self.assertIn("RATCHET_STOP_Z1.50", eb_s3)
        self.assertIn("TARGET_Z0.40", eb_s4)

    def test_offline_flask_routes_and_templates(self):
        from offline.app import app as flask_app

        client = flask_app.test_client()

        # Normal /pairs page uses S1 backtest cleanly WITHOUT mentioning S1, S2, S3, S4 labels
        resp_pairs = client.get("/pairs")
        self.assertEqual(resp_pairs.status_code, 200)
        p_html = resp_pairs.get_data(as_text=True)
        for lbl in ("<span>Pairs</span>", "<span>Result 1 Year</span>", "<span>Result 3 Years</span>", "<span>Result 5 Years</span>"):
            self.assertIn(lbl, p_html)
        self.assertIn("TARGET_Z0.00", p_html)
        for forbidden in ("S1 · Classic v1", "S2 · Staged TP v2", "S3 · Alpha Max v3", "S4 · Risk-Engineered v4", "Classic v1"):
            self.assertNotIn(forbidden, p_html)

        # Failed Strategies Pair Trading archive hosts S2, S3, S4
        for route in ("/failed-strategies/pairs", "/failed-strategies/pairs/s2", "/failed-strategies/pairs/s3", "/failed-strategies/pairs/s4", "/pairs/s2", "/pairs/s3", "/pairs/s4"):
            resp = client.get(route)
            self.assertEqual(resp.status_code, 200, f"Offline route failed: {route}")
            html = resp.get_data(as_text=True)
            self.assertIn("S2 · Staged TP v2", html)
            self.assertIn("S3 · Alpha Max v3", html)
            self.assertIn("S4 · Risk-Engineered v4", html)
            self.assertIn("Result 1 Year", html)
            self.assertIn("Result 3 Years", html)
            self.assertIn("Result 5 Years", html)

        self.assertEqual(client.get("/pairs/s9").status_code, 404)

        sum_resp = client.get("/api/pairs/suite/summary")
        self.assertEqual(sum_resp.status_code, 200)
        sum_json = sum_resp.get_json()
        self.assertEqual(sum_json["status"], "SUCCESS")
        self.assertEqual(set(sum_json["data"]["strategies"].keys()), set(STRATEGY_METADATA.keys()))

        for sk in ("s1", "s2", "s3", "s4"):
            for h in ("1y", "3y", "5y"):
                r = client.get(f"/api/pairs/{sk}/backtest/{h}")
                self.assertEqual(r.status_code, 200)
                j = r.get_json()
                self.assertEqual(j["strategy"], sk)
                self.assertEqual(j["horizon"], h)
                self.assertEqual(j["data"]["summary"]["strategy_key"], sk)

    def test_online_fastapi_routes_and_templates(self):
        from fastapi.testclient import TestClient
        from online.app import app as fastapi_app

        with TestClient(fastapi_app) as client:
            resp_pairs = client.get("/pairs")
            self.assertEqual(resp_pairs.status_code, 200)
            p_html = resp_pairs.text
            for lbl in ("<span>Pairs</span>", "<span>Result 1 Year</span>", "<span>Result 3 Years</span>", "<span>Result 5 Years</span>"):
                self.assertIn(lbl, p_html)
            self.assertIn("TARGET_Z0.00", p_html)
            for forbidden in ("S1 · Classic v1", "S2 · Staged TP v2", "S3 · Alpha Max v3", "S4 · Risk-Engineered v4", "Classic v1"):
                self.assertNotIn(forbidden, p_html)

            for route in ("/failed-strategies/pairs", "/failed-strategies/pairs/s2", "/failed-strategies/pairs/s3", "/failed-strategies/pairs/s4", "/pairs/s2", "/pairs/s3", "/pairs/s4"):
                resp = client.get(route)
                self.assertEqual(resp.status_code, 200, f"Online route failed: {route}")
                html = resp.text
                self.assertIn("S2 · Staged TP v2", html)
                self.assertIn("S3 · Alpha Max v3", html)
                self.assertIn("S4 · Risk-Engineered v4", html)
                self.assertIn("Result 1 Year", html)
                self.assertIn("Result 3 Years", html)
                self.assertIn("Result 5 Years", html)

            self.assertEqual(client.get("/pairs/s9").status_code, 404)

            sum_resp = client.get("/api/pairs/suite/summary")
            self.assertEqual(sum_resp.status_code, 200)
            self.assertEqual(set(sum_resp.json()["data"]["strategies"].keys()), {"s1", "s2", "s3", "s4"})

            for sk in ("s1", "s2", "s3", "s4"):
                r = client.get(f"/api/pairs/{sk}/backtest/1y")
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["data"]["summary"]["strategy_key"], sk)


if __name__ == "__main__":
    unittest.main()
