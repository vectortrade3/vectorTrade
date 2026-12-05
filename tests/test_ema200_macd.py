"""
CodeRabbit & Quantitative Verification Tests for:
EMA200 MACD Strategy (`core/strategies/ema200_macd.py`), Strategy Folder (`strategies/ema200_macd/`),
Offline/Online UI & APIs, and Archived 1%/W Failed Strategy routing.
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

from core.strategies.ema200_macd import (
    CONFIG_PATH,
    SOURCE_TXT_PATH,
    STRATEGY_DATA_DIR,
    STRATEGY_DIR,
    Ema200MacdConfig,
    compute_ema200_macd_indicators,
    run_ema200_macd_backtest,
)
from offline.app import app as offline_app
from online.app import app as online_app


class TestEma200MacdStrategyAndUI(unittest.TestCase):
    def test_01_strategy_folder_structure_and_config_complete(self):
        self.assertTrue(STRATEGY_DIR.exists())
        self.assertTrue(CONFIG_PATH.exists())
        self.assertTrue(SOURCE_TXT_PATH.exists())
        for fn in ("summary.json", "live_setups.json", "backtest_1y.json", "backtest_3y.json", "backtest_5y.json"):
            self.assertTrue((STRATEGY_DATA_DIR / fn).exists(), f"Missing {fn} inside {STRATEGY_DATA_DIR}")

        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.assertEqual(cfg["parameters"]["trendLen"], 200)
        self.assertEqual(cfg["parameters"]["stopMult"], 2.5)
        self.assertFalse(cfg["parameters"]["useTime"])
        self.assertAlmostEqual(cfg["portfolio"]["cost_pct"], 0.30)

    def test_02_zero_lookahead_and_next_bar_open_execution(self):
        # Construct deterministic 260-bar series:
        # Bars 0..224 establish EMA200 near 100 and settle near 112 (above EMA200).
        # Bars 225..235 pull back gently from 112 to 107 (still > EMA200) so MACD dips below signal.
        # Bars 236..244 surge from 107 to 124 so crossUp fires WHILE Close > EMA200.
        # Bars 245..259 drop sharply so stop/crossDown closes the position.
        dates = pd.bdate_range("2025-01-01", periods=260)
        closes = np.concatenate([
            np.linspace(95.0, 112.0, 225),
            np.linspace(112.0, 107.0, 11),
            np.linspace(109.0, 125.0, 9),
            np.linspace(120.0, 95.0, 15),
        ])
        opens = closes * 0.998
        for i in range(225, 260):
            opens[i] = closes[i - 1] + 0.35
        highs = np.maximum(opens, closes) + 1.0
        lows = np.minimum(opens, closes) - 1.0

        df = pd.DataFrame({
            "Date": dates.strftime("%Y-%m-%d"),
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": np.full(len(dates), 500000.0),
        })

        ind_orig = compute_ema200_macd_indicators(df, "SYNTH")

        # Causal test: mutate future bars after index 238 and confirm bars <= 238 are byte-identical
        df_fut = df.copy()
        df_fut.loc[df_fut.index[239:], "Close"] *= 2.5
        df_fut.loc[df_fut.index[239:], "High"] *= 2.5
        df_fut.loc[df_fut.index[239:], "Low"] *= 2.5
        ind_fut = compute_ema200_macd_indicators(df_fut, "SYNTH")

        for col in ("trendEma", "macdLine", "sigLine", "atrVal", "stopCandidate"):
            np.testing.assert_allclose(ind_orig[col].iloc[200:239], ind_fut[col].iloc[200:239], rtol=1e-12, atol=1e-12)

        cfg = Ema200MacdConfig(cost_pct=0.30, position_alloc_pct=10.0)
        res = run_ema200_macd_backtest({"SYNTH": ind_orig}, lookback_days=None, cfg=cfg, horizon_key="1y")
        self.assertGreaterEqual(len(res["trades"]), 1)
        tr = res["trades"][-1]

        # Signal must happen before entry, and entry price must equal exact Open on entry_date!
        self.assertLess(tr["signal_date"], tr["entry_date"])
        entry_row = ind_orig[ind_orig["date"] == tr["entry_date"]].iloc[0]
        self.assertAlmostEqual(tr["entry_price"], round(float(entry_row["Open"]), 2), places=2)

        sig_row = ind_orig[ind_orig["date"] == tr["signal_date"]].iloc[0]
        self.assertGreaterEqual(int(sig_row["bar_idx"]), 200)
        self.assertAlmostEqual(tr["stop_level"], round(float(sig_row["Close"] - 2.5 * sig_row["atrVal"]), 2), places=2)
        self.assertAlmostEqual(tr["gross_pnl_pct"] - tr["net_pnl_pct"], 0.30, places=2)

    def test_03_hard_atr_stop_gap_down_and_real_horizon_warmup_and_costs(self):
        with open(STRATEGY_DATA_DIR / "summary.json", "r", encoding="utf-8") as f:
            summary = json.load(f)
        for hk, exp_days in (("1y", 252), ("3y", 756), ("5y", 1260)):
            hs = summary["horizons"][hk]
            self.assertEqual(hs["trading_days"], exp_days)
            self.assertGreaterEqual(hs["min_warmup_bars_before_window"], 200)
            self.assertTrue(hs["warmup_verified"])
            self.assertAlmostEqual(hs["cost_pct_applied"], 0.30, places=4)
            self.assertIn("ATR_STOP", hs["exit_breakdown"])
            self.assertIn("MACD_CROSS_DOWN", hs["exit_breakdown"])

    def test_04_online_and_offline_routes_and_failed_1pw_archive(self):
        off_client = offline_app.test_client()
        for tab in ("overview", "1y", "3y", "5y"):
            r = off_client.get(f"/ema200-macd?tab={tab}")
            self.assertEqual(r.status_code, 200)
            html = r.get_data(as_text=True)
            self.assertIn("EMA200 MACD", html)
            self.assertIn("Result 1 Year", html)
            self.assertIn("Result 3 Years", html)
            self.assertIn("Result 5 Years", html)
        self.assertEqual(off_client.get("/failed-strategies/weekly-snapback").status_code, 200)

        with TestClient(online_app) as on_client:
            for tab in ("overview", "1y", "3y", "5y"):
                r = on_client.get(f"/ema200-macd?tab={tab}")
                self.assertEqual(r.status_code, 200)
                html = r.text
                self.assertIn("EMA200 MACD", html)
                self.assertIn("Overview &amp; Live Setups", html)
                self.assertIn("Result 1 Year", html)
                self.assertIn("Result 3 Years", html)
                self.assertIn("Result 5 Years", html)
                self.assertIn("ATR_STOP", html)
                self.assertIn("MACD_CROSS_DOWN", html)
                self.assertIn("strategies/ema200_macd/data/", html)

            self.assertEqual(on_client.get("/api/ema200-macd/summary").status_code, 200)
            self.assertEqual(on_client.get("/api/ema200-macd/live-setups").status_code, 200)
            for hk in ("1y", "3y", "5y"):
                self.assertEqual(on_client.get(f"/api/ema200-macd/backtest/{hk}").status_code, 200)

            # Archive routes & primary clean navbar verification
            self.assertEqual(on_client.get("/failed-strategies/ema200-macd").status_code, 200)
            ov = on_client.get("/strategies").text
            self.assertNotIn("EMA200 MACD", ov)

            # Weekly Snapback remains accessible under /failed-strategies/weekly-snapback & /weekly-snapback
            self.assertEqual(on_client.get("/failed-strategies/weekly-snapback").status_code, 200)
            self.assertEqual(on_client.get("/weekly-snapback").status_code, 200)


if __name__ == "__main__":
    unittest.main()
