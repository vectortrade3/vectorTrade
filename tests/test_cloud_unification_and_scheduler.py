import unittest
from datetime import datetime
from unittest.mock import patch, PropertyMock
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from online.app import app
from online.config import settings
from online.services.market_scheduler import DailyAnalysisScheduler
from online.services.live_sync_worker import LiveSyncWorker

IST = ZoneInfo("Asia/Kolkata")


class TestCloudUnificationAndScheduler(unittest.TestCase):
    def test_01_online_home_and_strategy_pages_render(self):
        client = TestClient(app)
        client.post("/login", data={"username": settings.auth_username, "password": settings.auth_password}, follow_redirects=False)
        for path in ["/", "/strategies", "/strategies/global", "/strategies/pair-trading", "/api/home/pipeline/progress"]:
            r = client.get(path)
            self.assertEqual(r.status_code, 200, f"{path} returned {r.status_code}")
        r_home = client.get("/")
        self.assertIn("Download, Save &amp; Analyse Market", r_home.text)
        self.assertIn("homePipelineWrap", r_home.text)

    def test_02_daily_4pm_ist_scheduler_triggers_once_per_weekday(self):
        sched = DailyAnalysisScheduler(check_interval_seconds=300)
        with patch("online.services.cloud_pipeline_service.cloud_pipeline_service.start_pipeline") as mock_start, \
             patch("online.services.cloud_pipeline_service.cloud_pipeline_service.is_running", return_value=False), \
             patch.object(sched, "_already_ran_today", side_effect=lambda d: sched._last_triggered_date == d):
            mock_start.return_value = {"status": "STARTED"}
            # 14:30 IST Friday -> no trigger
            self.assertFalse(sched.check_and_trigger(datetime(2026, 12, 11, 14, 30, tzinfo=IST)))
            # 16:05 IST Saturday -> weekend -> no trigger
            self.assertFalse(sched.check_and_trigger(datetime(2026, 12, 12, 16, 5, tzinfo=IST)))
            # 16:05 IST Friday -> triggers once!
            self.assertTrue(sched.check_and_trigger(datetime(2026, 12, 11, 16, 5, tzinfo=IST)))
            # Second check same Friday -> skipped (no duplicate)
            self.assertFalse(sched.check_and_trigger(datetime(2026, 12, 11, 16, 10, tzinfo=IST)))
            mock_start.assert_called_once()

    def test_03_holiday_market_closed_retained_before_1530(self):
        from online.db import db_manager

        class _LocalCol:
            def __init__(self, docs):
                self.docs = [dict(d) for d in docs]
            def find(self, q=None):
                q = q or {}
                out = []
                for d in self.docs:
                    ok = True
                    for k, v in q.items():
                        if isinstance(v, dict) and "$in" in v:
                            if d.get(k) not in v["$in"]: ok = False
                        elif d.get(k) != v: ok = False
                    if ok: out.append(dict(d))
                return out
            def find_one(self, q=None):
                res = self.find(q)
                return res[0] if res else None
            def count_documents(self, q=None):
                return len(self.find(q))
            def update_one(self, q, upd, upsert=False):
                for d in self.docs:
                    if all(d.get(k) == v for k, v in q.items() if not isinstance(v, dict)):
                        if "$set" in upd: d.update(upd["$set"])
                        return type("R", (), {"modified_count": 1})()
                return type("R", (), {"modified_count": 0})()
            def find_one_and_update(self, q, upd, **kwargs):
                for d in self.docs:
                    ok = True
                    for k, v in q.items():
                        if isinstance(v, dict) and "$in" in v:
                            if d.get(k) not in v["$in"]: ok = False
                        elif d.get(k) != v: ok = False
                    if ok:
                        old = dict(d)
                        if "$set" in upd: d.update(upd["$set"])
                        return old
                return None
            def delete_many(self, q=None):
                return type("R", (), {"deleted_count": 0})()

        col_staged = _LocalCol([{
            "_id": "s1",
            "symbol": "INFY",
            "action": "BUY",
            "qty": 5,
            "entry_price": 1500.0,
            "stoploss": 1470.0,
            "target": 1560.0,
            "strategy": "Global Strategy",
            "execution_date": "2026-12-11",
            "status": "STAGED_OFFMARKET",
            "attempt_count": 0,
        }])
        worker = LiveSyncWorker()
        # Simulate 10:15 IST where MegaBull returns Market Closed (e.g. holiday)
        with patch.object(type(db_manager), "staged_orders", new_callable=PropertyMock, return_value=col_staged), \
             patch.object(type(db_manager), "active_trades", new_callable=PropertyMock, return_value=_LocalCol([])), \
             patch("online.services.live_sync_worker.get_ist_now", return_value=datetime(2026, 12, 11, 10, 15, tzinfo=IST)), \
             patch("online.services.live_sync_worker.get_ist_today", return_value=datetime(2026, 12, 11, 10, 15, tzinfo=IST).date()), \
             patch("online.services.live_sync_worker.megabull_service.is_market_open", return_value=True), \
             patch("online.services.live_sync_worker.megabull_service.is_execution_window_open", return_value=True), \
             patch("online.services.live_sync_worker.megabull_service.is_buying_halted_by_liquidation", return_value=(False, "", None)), \
             patch("online.services.live_sync_worker.megabull_service.get_holdings", return_value=[]), \
             patch("online.services.live_sync_worker.megabull_service.get_positions", return_value=[]), \
             patch("online.services.live_sync_worker.megabull_service.get_orders", return_value={"open": [], "completed": []}), \
             patch("online.services.live_sync_worker.megabull_service.get_api_health", return_value={"holdings_ok": True, "positions_ok": True, "orders_ok": True}), \
             patch("online.services.live_sync_worker.megabull_service.place_order", return_value={"status": "STAGED_OFFMARKET", "message": "Market Closed! Holiday."}):
            worker.sync_orders_lifecycle()

        doc = col_staged.find_one({"_id": "s1"})
        self.assertEqual(doc["status"], "STAGED_OFFMARKET")
        self.assertGreater(doc["next_retry_at"], 0)

    def test_04_real_place_order_from_live_sync_does_not_self_block_entry_submitted(self):
        """
        Regression test for the self-blocking bug where LiveSyncWorker set status=ENTRY_SUBMITTED
        and real megabull_service.place_order() then rejected itself in is_symbol_in_portfolio().
        """
        from online.db import db_manager
        from online.services.megabull_service import megabull_service

        class _LocalCol:
            def __init__(self, docs):
                self.docs = [dict(d) for d in docs]
            def find(self, q=None, proj=None):
                q = q or {}
                out = []
                for d in self.docs:
                    ok = True
                    for k, v in q.items():
                        if isinstance(v, dict) and "$in" in v:
                            if d.get(k) not in v["$in"]: ok = False
                        elif isinstance(v, dict) and "$ne" in v:
                            if d.get(k) == v["$ne"]: ok = False
                        elif d.get(k) != v: ok = False
                    if ok: out.append(dict(d))
                return out
            def find_one(self, q=None):
                res = self.find(q)
                return res[0] if res else None
            def count_documents(self, q=None):
                return len(self.find(q))
            def update_one(self, q, upd, upsert=False):
                for d in self.docs:
                    if all(d.get(k) == v for k, v in q.items() if not isinstance(v, dict)):
                        if "$set" in upd: d.update(upd["$set"])
                        return type("R", (), {"modified_count": 1})()
                return type("R", (), {"modified_count": 0})()
            def find_one_and_update(self, q, upd, **kwargs):
                for d in self.docs:
                    ok = True
                    for k, v in q.items():
                        if isinstance(v, dict) and "$in" in v:
                            if d.get(k) not in v["$in"]: ok = False
                        elif d.get(k) != v: ok = False
                    if ok:
                        old = dict(d)
                        if "$set" in upd: d.update(upd["$set"])
                        return old
                return None
            def delete_many(self, q=None):
                return type("R", (), {"deleted_count": 0})()

        col_staged = _LocalCol([{
            "_id": "STAGED_INFY_20261214",
            "symbol": "INFY",
            "action": "BUY",
            "qty": 5,
            "entry_price": 1500.0,
            "stoploss": 1470.0,
            "target": 1560.0,
            "strategy": "Global Strategy",
            "execution_date": "2026-12-14",
            "status": "STAGED_OFFMARKET",
            "attempt_count": 0,
        }])
        worker = LiveSyncWorker()
        fake_http_resp = type("Resp", (), {
            "status_code": 200,
            "text": '{"status":"COMPLETE","orderId":"MB_OK_1"}',
            "json": lambda self: {"status": "COMPLETE", "orderId": "MB_OK_1", "price": 1500.0},
        })()

        with patch.object(type(db_manager), "staged_orders", new_callable=PropertyMock, return_value=col_staged), \
             patch.object(type(db_manager), "active_trades", new_callable=PropertyMock, return_value=_LocalCol([])), \
             patch("online.services.live_sync_worker.get_ist_now", return_value=datetime(2026, 12, 14, 9, 20, tzinfo=IST)), \
             patch("online.services.live_sync_worker.get_ist_today", return_value=datetime(2026, 12, 14, 9, 20, tzinfo=IST).date()), \
             patch.object(megabull_service, "is_market_open", return_value=True), \
             patch.object(megabull_service, "is_execution_window_open", return_value=True), \
             patch.object(megabull_service, "is_trading_paused_for_maintenance", return_value=(False, "")), \
             patch.object(megabull_service, "is_buying_halted_by_liquidation", return_value=(False, "", None)), \
             patch.object(megabull_service, "get_holdings", return_value=[]), \
             patch.object(megabull_service, "get_positions", return_value=[]), \
             patch.object(megabull_service, "get_orders", return_value={"open": [], "completed": []}), \
             patch.object(megabull_service, "get_api_health", return_value={"holdings_ok": True, "positions_ok": True, "orders_ok": True}), \
             patch.object(megabull_service, "get_account_details", return_value={"status": "SUCCESS", "premium_type": "FREE", "virtual_money_left": 100000.0}), \
             patch.object(megabull_service, "get_instrument_token", return_value="1594"), \
             patch.object(megabull_service, "api_key", "test-key"), \
             patch("online.services.risk_calculator.risk_calculator.check_capital_for_trade", return_value={"allowed": True}), \
             patch("online.services.megabull_service.requests.post", return_value=fake_http_resp) as mock_post:
            worker.sync_orders_lifecycle()

        mock_post.assert_called_once()
        doc = col_staged.find_one({"_id": "STAGED_INFY_20261214"})
        self.assertIn(doc["status"], ("PENDING", "RUNNING", "FILLED"))


if __name__ == "__main__":
    unittest.main()
