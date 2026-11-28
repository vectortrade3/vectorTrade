"""
Phase 3 Strict Verification Suite: Option 3 Idempotent State-Locked Execution & 100K Cap
Tests: tests/test_online_idempotency.py

Verifies:
1. Atomic MongoDB entry lock prevents duplicate entry orders across repeated ticks.
2. Active holding guard prevents buying a symbol already held in MegaBull.
3. Persistent EXIT_SUBMITTED lock prevents double-selling even after worker restart.
4. Non-reentrant _tick_lock skips overlapping tick() calls.
5. RiskCalculator defaults to Rs. 100,000 clean capital limit even if MegaBull has higher virtual cash.
"""

import unittest
from unittest.mock import MagicMock, patch

from online.services.live_sync_worker import LiveSyncWorker
from online.services.risk_calculator import RiskCalculator


class FakeStagedCollection:
    """In-memory atomic MongoDB staged_orders mock supporting find_one_and_update."""

    def __init__(self, docs):
        self.docs = {d["_id"]: dict(d) for d in docs}

    def count_documents(self, query):
        return len(self.find(query))

    def _matches(self, doc, query):
        for k, v in query.items():
            if isinstance(v, dict) and "$in" in v:
                if doc.get(k) not in v["$in"]:
                    return False
            else:
                if doc.get(k) != v:
                    return False
        return True

    def find(self, query=None):
        query = query or {}
        return [dict(d) for d in self.docs.values() if self._matches(d, query)]

    def find_one(self, query):
        for d in self.docs.values():
            if self._matches(d, query):
                return dict(d)
        return None

    def find_one_and_update(self, query, update):
        for _id, d in self.docs.items():
            if self._matches(d, query):
                if "$set" in update:
                    d.update(update["$set"])
                return dict(d)
        return None

    def update_one(self, query, update, upsert=False):
        for _id, d in self.docs.items():
            if self._matches(d, query):
                if "$set" in update:
                    d.update(update["$set"])
                return
        if upsert:
            new_doc = dict(query)
            if "$set" in update:
                new_doc.update(update["$set"])
            new_doc.setdefault("_id", f"auto_{len(self.docs)}")
            self.docs[new_doc["_id"]] = new_doc


class TestOnlineIdempotencyPhase3(unittest.TestCase):

    def test_01_atomic_entry_lock_prevents_duplicate_orders(self):
        """Repeated sync_orders_lifecycle calls fire place_order strictly once per staged order."""
        fake_col = FakeStagedCollection([{
            "_id": "SBIN_20261128",
            "symbol": "SBIN",
            "quantity": 10,
            "action": "BUY",
            "price": 800.0,
            "target_price": 840.0,
            "sl_price": 780.0,
            "status": "STAGED_OFFMARKET",
        }])
        worker = LiveSyncWorker(interval_seconds=12)

        with patch("online.services.live_sync_worker.db_manager") as mock_db, \
             patch("online.services.live_sync_worker.megabull_service") as mock_mb:
            mock_db.staged_orders = fake_col
            mock_db.orders = None
            mock_db.live_quotes = None
            mock_mb.is_market_open.return_value = True
            mock_mb.get_liquidation_status.return_value = {"armed": False}
            mock_mb.get_holdings.side_effect = [
                [],
                [{"symbol": "SBIN", "qty": 10, "avg_price": 800.0, "ltp": 805.0}],
            ]
            mock_mb.get_open_orders.return_value = []
            mock_mb.get_instrument_token.return_value = "3045"
            mock_mb.place_order.return_value = {"status": "SUCCESS", "case": "FILLED", "order_id": "ORD1"}

            worker.sync_orders_lifecycle()
            worker.sync_orders_lifecycle()

            self.assertEqual(mock_mb.place_order.call_count, 1)
            self.assertEqual(fake_col.docs["SBIN_20261128"]["status"], "RUNNING")

    def test_02_active_holding_guard_skips_duplicate_buy(self):
        """If symbol is already held in MegaBull, staged AMO order promotes to RUNNING without buying."""
        fake_col = FakeStagedCollection([{
            "_id": "INFY_20261128",
            "symbol": "INFY",
            "quantity": 5,
            "action": "BUY",
            "price": 1500.0,
            "status": "AMO",
        }])
        worker = LiveSyncWorker(interval_seconds=12)

        with patch("online.services.live_sync_worker.db_manager") as mock_db, \
             patch("online.services.live_sync_worker.megabull_service") as mock_mb:
            mock_db.staged_orders = fake_col
            mock_db.orders = None
            mock_mb.is_market_open.return_value = True
            mock_mb.get_liquidation_status.return_value = {"armed": False}
            mock_mb.get_holdings.return_value = [{"symbol": "INFY", "qty": 5, "avg_price": 1500.0, "ltp": 1510.0}]
            mock_mb.get_open_orders.return_value = []
            mock_mb.get_instrument_token.return_value = "1594"

            worker.sync_orders_lifecycle()

            mock_mb.place_order.assert_not_called()
            self.assertEqual(fake_col.docs["INFY_20261128"]["status"], "RUNNING")

    def test_03_persistent_exit_lock_survives_restart_no_double_sell(self):
        """SL hit locks EXIT_SUBMITTED in MongoDB; a restarted worker will not sell a second time."""
        fake_col = FakeStagedCollection([{
            "_id": "TCS_20261128",
            "symbol": "TCS",
            "quantity": 4,
            "action": "BUY",
            "price": 3500.0,
            "target_price": 3700.0,
            "sl_price": 3400.0,
            "status": "RUNNING",
        }])
        worker1 = LiveSyncWorker(interval_seconds=12)
        worker2 = LiveSyncWorker(interval_seconds=12)  # Simulates fresh restart (empty _exiting_symbols)

        holding = [{"symbol": "TCS", "qty": 4, "avg_price": 3500.0, "ltp": 3390.0}]

        with patch("online.services.live_sync_worker.db_manager") as mock_db, \
             patch("online.services.live_sync_worker.megabull_service") as mock_mb:
            mock_db.staged_orders = fake_col
            mock_db.orders = None
            mock_mb.is_market_open.return_value = True
            mock_mb.get_liquidation_status.return_value = {"armed": False}
            mock_mb.get_holdings.return_value = holding
            mock_mb.get_open_orders.return_value = []
            mock_mb.place_order.return_value = {"status": "SUCCESS", "message": "Sold"}

            worker1.sync_orders_lifecycle()
            worker2.sync_orders_lifecycle()

            self.assertEqual(mock_mb.place_order.call_count, 1)
            self.assertEqual(fake_col.docs["TCS_20261128"]["status"], "EXIT_SUBMITTED")

    def test_04_tick_lock_prevents_overlapping_ticks(self):
        """If _tick_lock is already held, tick() immediately returns SKIPPED_OVERLAP."""
        worker = LiveSyncWorker(interval_seconds=12)
        worker._tick_lock.acquire()
        try:
            res = worker.tick()
            self.assertEqual(res["status"], "SKIPPED_OVERLAP")
        finally:
            worker._tick_lock.release()

    def test_05_risk_calculator_enforces_100k_clean_start_default(self):
        """Default effective capital is capped at Rs. 100,000 even if MegaBull reports Rs. 500,000."""
        rc = RiskCalculator()
        with patch("online.services.risk_calculator.db_manager") as mock_db, \
             patch.object(rc, "_fetch_broker_total_capital", return_value=500000.0), \
             patch("online.services.megabull_service.megabull_service.get_account_details", return_value={
                 "virtual_money": 500000.0,
                 "virtual_money_left": 500000.0,
                 "virtual_money_blocked": 0.0,
             }):
            mock_db.trading_settings = None
            settings = rc.get_trading_settings(force_refresh=True)
            self.assertEqual(settings["effective_capital"], 100000.0)
            self.assertEqual(settings["custom_capital_limit"], 100000.0)


if __name__ == "__main__":
    unittest.main()
