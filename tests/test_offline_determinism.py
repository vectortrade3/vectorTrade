"""
Phase 1 Strict Verification Suite: Offline Determinism & Trade Geometry
Tests: tests/test_offline_determinism.py

Verifies:
1. validate_trade_geometry rejects NaN, zero/negative prices, inverted SL/Target, and R:R < 1.5.
2. _deduplicate_trades merges same-day multi-strategy signals cleanly into one confluence record.
3. calculate_features sorts unsorted dates and drops duplicate date rows deterministically.
4. scan_all_constituents produces 100% identical output across repeated runs with 0 invalid geometries.
"""

import unittest
import numpy as np
import pandas as pd

from offline.daily_analyzer import (
    validate_trade_geometry,
    _deduplicate_trades,
    load_prediction_models,
    scan_all_constituents,
)
from offline.feature_generator import calculate_features


class TestOfflineDeterminismPhase1(unittest.TestCase):

    def test_01_validate_trade_geometry_long_and_short(self):
        """Strict geometry validation for LONG and SHORT setups."""
        valid_long = {"action": "BUY", "entry_price": 100.0, "sl_price": 95.0, "target_price": 110.0}
        self.assertTrue(validate_trade_geometry(valid_long))

        valid_short = {"action": "SHORT", "entry_price": 100.0, "sl_price": 105.0, "target_price": 90.0}
        self.assertTrue(validate_trade_geometry(valid_short))

        # Invalid cases
        inverted_long = {"action": "BUY", "entry_price": 100.0, "sl_price": 102.0, "target_price": 110.0}
        self.assertFalse(validate_trade_geometry(inverted_long))

        low_rr = {"action": "BUY", "entry_price": 100.0, "sl_price": 95.0, "target_price": 104.0}
        self.assertFalse(validate_trade_geometry(low_rr))

        nan_price = {"action": "BUY", "entry_price": float("nan"), "sl_price": 95.0, "target_price": 110.0}
        self.assertFalse(validate_trade_geometry(nan_price))

        zero_sl = {"action": "BUY", "entry_price": 100.0, "sl_price": 0.0, "target_price": 110.0}
        self.assertFalse(validate_trade_geometry(zero_sl))

    def test_02_deduplicate_trades_merges_confluence(self):
        """Same (symbol, date) triggers merge cleanly into one confluence record."""
        trades = [
            {
                "symbol": "SBIN",
                "date": "2026-11-28",
                "strategy": "50 MA Setup",
                "action": "BUY",
                "entry_price": 800.0,
                "sl_price": 780.0,
                "target_price": 840.0,
                "predicted_r": 1.1,
            },
            {
                "symbol": "SBIN",
                "date": "2026-11-28",
                "strategy": "Global Regime",
                "action": "BUY",
                "entry_price": 800.0,
                "sl_price": 780.0,
                "target_price": 840.0,
                "predicted_r": 1.4,
            },
            # Invalid trade must be dropped
            {
                "symbol": "BAD",
                "date": "2026-11-28",
                "strategy": "50 MA Setup",
                "action": "BUY",
                "entry_price": 100.0,
                "sl_price": 105.0,
                "target_price": 110.0,
            },
        ]
        res = _deduplicate_trades(trades)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["symbol"], "SBIN")
        self.assertTrue(res[0]["is_multi_strategy"])
        self.assertEqual(res[0]["action"], "STRONG BUY")
        self.assertIn("50 MA Setup", res[0]["strategy"])
        self.assertIn("Global Regime", res[0]["strategy"])
        self.assertEqual(res[0]["predicted_r"], 1.4)

    def test_03_feature_generator_sorts_and_deduplicates_dates(self):
        """calculate_features sorts chronologically and removes duplicate dates."""
        dates = pd.date_range("2026-01-01", periods=60, freq="D").strftime("%Y-%m-%d").tolist()
        # Reverse and duplicate a row
        unsorted_dates = list(reversed(dates)) + [dates[10]]
        n = len(unsorted_dates)
        df = pd.DataFrame({
            "Date": unsorted_dates,
            "Open": np.linspace(100, 120, n),
            "High": np.linspace(102, 122, n),
            "Low": np.linspace(98, 118, n),
            "Close": np.linspace(101, 121, n),
            "Volume": np.full(n, 100000.0),
        })
        out = calculate_features(df)
        self.assertEqual(len(out), 60)
        self.assertTrue(out["Date"].is_monotonic_increasing)

    def test_04_scan_all_constituents_deterministic_and_valid(self):
        """Running scan_all_constituents twice yields identical results and 100% valid geometry."""
        models = load_prediction_models()
        run1 = scan_all_constituents(models, recent_sessions_count=3)
        run2 = scan_all_constituents(models, recent_sessions_count=3)

        self.assertEqual(len(run1), len(run2))
        keys1 = [(t["symbol"], t["date"], t["strategy"], t["entry_price"]) for t in run1]
        keys2 = [(t["symbol"], t["date"], t["strategy"], t["entry_price"]) for t in run2]
        self.assertEqual(keys1, keys2)

        # Zero duplicate (symbol, date) and zero invalid geometry
        seen = set()
        for t in run1:
            self.assertTrue(validate_trade_geometry(t), f"Invalid geometry for {t.get('symbol')}")
            k = (t["symbol"], t["date"])
            self.assertNotIn(k, seen, f"Duplicate trade found: {k}")
            seen.add(k)


if __name__ == "__main__":
    unittest.main()
