"""
CodeRabbit Anti-Leakage, Statistical Constraint, & UI Integration Tests
for `offline/pair_scanner.py`, `config/validated_pairs.json`,
and Offline/Online `/pairs` + `/api/pairs/validated` routes.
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

from offline import pair_scanner as ps
from offline.app import app as offline_flask_app
from online.app import app as online_fastapi_app


EXACT_SCHEMA_KEYS = {
    "pair_id",
    "stock_y",
    "stock_x",
    "sector",
    "is_fno",
    "hedge_ratio_beta",
    "intercept_alpha",
    "coint_pvalue",
    "adf_pvalue",
    "half_life_days",
    "hurst_exponent",
    "correlation",
    "recommended_z_window",
}


class TestPairScannerAndUI(unittest.TestCase):
    def test_01_validated_pairs_json_schema_and_strict_math_gates(self):
        self.assertTrue(ps.VALIDATED_PAIRS_PATH.exists(), "config/validated_pairs.json missing")
        data = json.loads(ps.VALIDATED_PAIRS_PATH.read_text(encoding="utf-8"))
        self.assertIsInstance(data, list)
        self.assertGreaterEqual(len(data), 15)
        self.assertLessEqual(len(data), 25)

        stock_freq = {}
        for item in data:
            self.assertEqual(set(item.keys()), EXACT_SCHEMA_KEYS)
            self.assertTrue(item["is_fno"])
            self.assertGreaterEqual(item["correlation"], ps.MIN_RETURN_CORR)
            self.assertGreaterEqual(item["hedge_ratio_beta"], ps.MIN_BETA)
            self.assertLessEqual(item["hedge_ratio_beta"], ps.MAX_BETA)
            self.assertLess(item["coint_pvalue"], ps.MAX_COINT_PVALUE)
            self.assertLess(item["adf_pvalue"], ps.MAX_ADF_PVALUE)
            self.assertGreaterEqual(item["half_life_days"], ps.MIN_HALF_LIFE)
            self.assertLessEqual(item["half_life_days"], ps.MAX_HALF_LIFE)
            self.assertLess(item["hurst_exponent"], ps.MAX_HURST)
            self.assertEqual(item["recommended_z_window"], 20)
            stock_freq[item["stock_y"]] = stock_freq.get(item["stock_y"], 0) + 1
            stock_freq[item["stock_x"]] = stock_freq.get(item["stock_x"], 0) + 1

        self.assertTrue(all(cnt <= 3 for cnt in stock_freq.values()))

    def test_02_zero_holdout_lookahead_invariance(self):
        rng = np.random.default_rng(123)
        dates = pd.bdate_range(end="2026-12-02", periods=920)
        n = len(dates)
        # Generate strongly cointegrated F&O synthetic pair inside formation window
        eps_x = rng.normal(0.0, 0.015, n)
        log_x = 6.0 + np.cumsum(eps_x)
        # Mean-reverting OU spread with ~7d half life and zero drift
        spread = np.zeros(n)
        for t in range(1, n):
            spread[t] = 0.90 * spread[t - 1] + rng.normal(0.0, 0.006)
        log_y = 0.5 + 1.15 * log_x + spread

        def _make_dir(root: Path, corrupt_holdout: bool) -> None:
            px = np.exp(log_x).copy()
            py = np.exp(log_y).copy()
            if corrupt_holdout:
                # Wildly diverge in locked out-of-sample 252-day tail
                px[-252:] *= 0.25
                py[-252:] *= 4.50
            for sym, arr in (("INFY", px), ("TCS", py)):
                df = pd.DataFrame({
                    "Date": dates.strftime("%Y-%m-%d"),
                    "Open": arr * 0.998,
                    "High": arr * 1.01,
                    "Low": arr * 0.99,
                    "Close": arr,
                    "Adj Close": arr,
                    "Volume": np.full(n, 1_000_000.0),
                    "Sector": "Information Technology",
                })
                df.to_csv(root / f"{sym}_data.csv", index=False)

        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            d1, d2 = Path(t1), Path(t2)
            _make_dir(d1, corrupt_holdout=False)
            _make_dir(d2, corrupt_holdout=True)
            r1 = ps.scan_and_validate_pairs(raw_dir=d1, fno_only=True, output_path=d1 / "vp.json", meta_output_path=d1 / "m.json")
            r2 = ps.scan_and_validate_pairs(raw_dir=d2, fno_only=True, output_path=d2 / "vp.json", meta_output_path=d2 / "m.json")
            self.assertEqual(r1["pairs"], r2["pairs"])
            self.assertEqual(r1["meta"]["window"]["formation_start"], r2["meta"]["window"]["formation_start"])
            self.assertEqual(r1["meta"]["window"]["formation_end"], r2["meta"]["window"]["formation_end"])
            self.assertLess(r1["meta"]["window"]["formation_end"], r1["meta"]["window"]["holdout_start"])

    def test_03_offline_and_online_pairs_ui_and_chart_api(self):
        bundle = ps.load_validated_pairs_with_meta()
        first_pid = bundle["pairs"][0]["pair_id"]
        win = bundle["window"]

        # 1. Offline Flask App (30307 workspace)
        client = offline_flask_app.test_client()
        resp_html = client.get("/pairs")
        self.assertEqual(resp_html.status_code, 200)
        html = resp_html.get_data(as_text=True)
        self.assertIn("pairs_list", html)
        self.assertIn("Result 1 Year", html)
        self.assertIn("Result 3 Years", html)
        self.assertIn("Result 5 Years", html)
        self.assertIn("pair-chart-modal.js", html)
        self.assertIn(first_pid, html)

        resp_api = client.get("/api/pairs/validated")
        self.assertEqual(resp_api.status_code, 200)
        self.assertGreaterEqual(resp_api.get_json()["total_pairs"], 1)

        resp_chart = client.get(f"/api/pairs/validated/{first_pid}/chart")
        self.assertEqual(resp_chart.status_code, 200)
        cp = resp_chart.get_json()
        self.assertEqual(cp["status"], "SUCCESS")
        self.assertGreaterEqual(cp["pair"]["zero_crossings_per_year"], 12.0)
        self.assertEqual(len(cp["series"]["dates"]), cp["window"]["total_points"])
        self.assertLess(cp["window"]["formation_end"], win["holdout_start"])
        self.assertEqual(len(cp["series"]["norm_y"]), len(cp["series"]["norm_x"]))
        self.assertEqual(len(cp["series"]["zscore"]), len(cp["series"]["dates"]))

        # 2. Online FastAPI App (/pairs + chart API)
        with TestClient(online_fastapi_app) as oclient:
            ro_html = oclient.get("/pairs")
            self.assertEqual(ro_html.status_code, 200)
            self.assertIn("pair-chart-modal.js", ro_html.text)
            ro_chart = oclient.get(f"/api/pairs/validated/{first_pid}/chart")
            self.assertEqual(ro_chart.status_code, 200)
            self.assertEqual(ro_chart.json()["status"], "SUCCESS")


if __name__ == "__main__":
    unittest.main()
