"""
Phase 4 Strict Verification Suite: Startup Reconciliation & Dual-Source SL/TP Monitor
Tests: tests/test_online_reconciliation_sl_tp.py

Verifies:
1. reconcile_startup_state handles ENTRY_SUBMITTED->RUNNING, EXIT_SUBMITTED->COMPLETED, and orphan holdings.
2. Clean 0-holding startup reconciliation succeeds cleanly.
3. _get_fresh_ltp falls back to yfinance backup when primary LTP is missing or stale (>60s).
4. Missing/failed price feed (ltp=0) safely skips SL/TP evaluation without falling back to entry_px.
5. Free-tier bracket guard records SYNTHETIC_FREE_TIER without spamming place_bracket_orders.
"""

import time
import unittest
from unittest.mock import MagicMock, patch

from online.services.live_sync_worker import LiveSyncWorker
from tests.test_online_idempotency import FakeStagedCollection


class TestOnlineReconciliationPhase4(unittest.TestCase):

    def test_01_startup_reconciliation_all_three_scenarios(self):
        """Reconciles ENTRY_SUBMITTED->RUNNING, EXIT_SUBMITTED->COMPLETED, and orphan holdings."""
        fake_col = FakeStagedCollection([
            {"_id": "rec_entry", "symbol": "SBIN", "status": "ENTRY_SUBMITTED", "price": 800.0},
            {"_id": "rec_exit", "symbol": "INFY", "status": "EXIT_SUBMITTED", "price": 1500.0},
        ])
        worker = LiveSyncWorker(interval_seconds=12)

        with patch("online.services.live_sync_worker.db_manager") as mock_db, \
             patch("online.services.live_sync_worker.megabull_service") as mock_mb:
            mock_db.staged_orders = fake_col
            mock_mb.get_holdings.return_value = [
                {"symbol": "SBIN", "qty": 10, "avg_price": 802.0},
                {"symbol": "RELIANCE", "qty": 5, "avg_price": 2500.0},  # Orphan
            ]

            res = worker.reconcile_startup_state()

        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["promoted_running"], 1)
        self.assertEqual(res["promoted_completed"], 1)
        self.assertEqual(res["orphans_tracked"], 1)
        self.assertEqual(fake_col.docs["rec_entry"]["status"], "RUNNING")
        self.assertEqual(fake_col.docs["rec_entry"]["fill_price"], 802.0)
        self.assertEqual(fake_col.docs["rec_exit"]["status"], "COMPLETED")

        # Verify orphan RELIANCE got protective SL/TP
        orphan_doc = fake_col.find_one({"symbol": "RELIANCE", "status": "RUNNING"})
        self.assertIsNotNone(orphan_doc)
        self.assertEqual(orphan_doc["sl_price"], 2450.0)
        self.assertEqual(orphan_doc["target_price"], 2600.0)

    def test_02_clean_zero_holding_reconciliation(self):
        """Fresh clean start with 0 MegaBull holdings reconciles with 0 errors."""
        fake_col = FakeStagedCollection([])
        worker = LiveSyncWorker(interval_seconds=12)

        with patch("online.services.live_sync_worker.db_manager") as mock_db, \
             patch("online.services.live_sync_worker.megabull_service") as mock_mb:
            mock_db.staged_orders = fake_col
            mock_mb.get_holdings.return_value = []

            res = worker.reconcile_startup_state()

        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["promoted_running"], 0)
        self.assertEqual(res["promoted_completed"], 0)
        self.assertEqual(res["orphans_tracked"], 0)
        self.assertTrue(worker._startup_reconciled)

    def test_03_dual_source_ltp_triggers_sl_via_backup_when_primary_stale(self):
        """If primary LTP is missing and cache is stale (>60s), backup yfinance triggers SL exit."""
        fake_col = FakeStagedCollection([{
            "_id": "TCS_run",
            "symbol": "TCS",
            "status": "RUNNING",
            "action": "BUY",
            "price": 3500.0,
            "target_price": 3700.0,
            "sl_price": 3400.0,
        }])
        worker = LiveSyncWorker(interval_seconds=12)
        # Seed stale cache (> 60s old) with high price
        worker.price_cache["TCS"] = {"ltp": 3550.0}
        worker._price_timestamps["TCS"] = time.time() - 120.0

        with patch("online.services.live_sync_worker.db_manager") as mock_db, \
             patch("online.services.live_sync_worker.megabull_service") as mock_mb, \
             patch.object(worker, "_fetch_yfinance_ltp", return_value=3380.0):
            mock_db.staged_orders = fake_col
            mock_db.orders = None
            mock_mb.is_market_open.return_value = True
            mock_mb.get_liquidation_status.return_value = {"armed": False}
            mock_mb.get_holdings.return_value = [{"symbol": "TCS", "qty": 4, "avg_price": 3500.0, "ltp": 0.0}]
            mock_mb.get_open_orders.return_value = []
            mock_mb.get_account_details.return_value = {"premium_type": "FREE"}
            mock_mb.place_order.return_value = {"status": "SUCCESS", "message": "Sold via backup"}

            worker.sync_orders_lifecycle()

            mock_mb.place_order.assert_called_once()
            self.assertEqual(fake_col.docs["TCS_run"]["status"], "EXIT_SUBMITTED")

    def test_04_missing_price_skips_sl_tp_safely_no_entry_px_fallback(self):
        """When both primary and backup prices fail (0.0), SL/TP check safely skips."""
        worker = LiveSyncWorker(interval_seconds=12)
        with patch.object(worker, "_fetch_yfinance_ltp", return_value=0.0):
            ltp = worker._get_fresh_ltp("WIPRO", {"symbol": "WIPRO", "avg_price": 500.0, "ltp": 0.0})
        self.assertEqual(ltp, 0.0)

    def test_05_free_tier_bracket_guard_skips_remote_bracket_spam(self):
        """Free-tier account marks SYNTHETIC_FREE_TIER without calling place_bracket_orders."""
        fake_col = FakeStagedCollection([{
            "_id": "SBIN_run",
            "symbol": "SBIN",
            "status": "RUNNING",
            "action": "BUY",
            "price": 800.0,
            "target_price": 840.0,
            "sl_price": 780.0,
        }])
        worker = LiveSyncWorker(interval_seconds=12)

        with patch("online.services.live_sync_worker.db_manager") as mock_db, \
             patch("online.services.live_sync_worker.megabull_service") as mock_mb:
            mock_db.staged_orders = fake_col
            mock_db.orders = None
            mock_mb.is_market_open.return_value = True
            mock_mb.get_liquidation_status.return_value = {"armed": False}
            mock_mb.get_holdings.return_value = [{"symbol": "SBIN", "qty": 10, "avg_price": 800.0, "ltp": 810.0}]
            mock_mb.get_open_orders.return_value = []
            mock_mb.get_account_details.return_value = {"premium_type": "FREE"}

            worker.sync_orders_lifecycle()

            mock_mb.place_bracket_orders.assert_not_called()
            self.assertEqual(fake_col.docs["SBIN_run"]["bracket_mode"], "SYNTHETIC_FREE_TIER")


if __name__ == "__main__":
    unittest.main()
