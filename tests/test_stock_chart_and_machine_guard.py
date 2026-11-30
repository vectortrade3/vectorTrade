"""
Unit & Integration Tests for Stock Chart Service (OHLCV, 50 MA, BB Lower 20, Daily Cache Purge)
and Offline Laptop Machine-Lock Security Guard.
"""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class _InMemoryCollection:
    """Lightweight mock Mongo collection supporting find_one, update_one, delete_many, count_documents."""

    def __init__(self):
        self.docs = {}

    def create_index(self, *args, **kwargs):
        return "idx"

    def find_one(self, query):
        for doc in self.docs.values():
            if all(doc.get(k) == v for k, v in query.items()):
                return dict(doc)
        return None

    def update_one(self, filt, update, upsert=False):
        key = filt.get("_id")
        doc = dict(self.docs.get(key, {}))
        doc["_id"] = key
        if "$set" in update:
            doc.update(update["$set"])
        self.docs[key] = doc

    def delete_many(self, query):
        to_del = []
        if "cache_date" in query and isinstance(query["cache_date"], dict) and "$ne" in query["cache_date"]:
            keep = query["cache_date"]["$ne"]
            for k, v in list(self.docs.items()):
                if v.get("cache_date") != keep:
                    to_del.append(k)
        for k in to_del:
            del self.docs[k]
        res = MagicMock()
        res.deleted_count = len(to_del)
        return res

    def count_documents(self, query):
        if not query:
            return len(self.docs)
        return sum(1 for d in self.docs.values() if all(d.get(k) == v for k, v in query.items()))


class _MockDB:
    def __init__(self):
        self.cols = {}

    def __getitem__(self, name):
        if name not in self.cols:
            self.cols[name] = _InMemoryCollection()
        return self.cols[name]

    def list_collection_names(self):
        return list(self.cols.keys())


class TestMachineGuardAndStockChart(unittest.TestCase):
    def test_01_machine_guard_passes_on_authorized_laptop(self):
        from offline.machine_guard import verify_laptop_environment
        ok, msg, ident = verify_laptop_environment()
        self.assertTrue(ok, f"Expected machine guard to pass on this laptop: {msg}")
        self.assertEqual(ident["os"], "Windows")

    def test_02_machine_guard_blocks_linux_server(self):
        from offline.machine_guard import verify_laptop_environment, enforce_laptop_only, OfflineMachineLockError
        fake_ident = {"os": "Linux", "hostname": "oracle-vm", "machine_guid": "", "smbios_uuid": "", "detected_ids": []}
        with patch("offline.machine_guard.get_machine_identity", return_value=fake_ident):
            ok, msg, _ = verify_laptop_environment()
            self.assertFalse(ok)
            self.assertIn("Windows", msg)
            with self.assertRaises(OfflineMachineLockError):
                enforce_laptop_only(exit_on_fail=False)

    def test_03_machine_guard_blocks_missing_env_or_mismatched_uuid(self):
        from offline.machine_guard import verify_laptop_environment
        with patch.dict(os.environ, {"OFFLINE_ALLOWED_MACHINE_IDS": ""}):
            with patch("offline.machine_guard._load_env_file"):
                ok, msg, _ = verify_laptop_environment()
                self.assertFalse(ok)
                self.assertIn("OFFLINE_ALLOWED_MACHINE_IDS", msg)

        with patch.dict(os.environ, {"OFFLINE_ALLOWED_MACHINE_IDS": "00000000-0000-0000-0000-000000000000"}):
            with patch("offline.machine_guard._load_env_file"):
                ok, msg, _ = verify_laptop_environment()
                self.assertFalse(ok)
                self.assertIn("does not match", msg)

    def test_04_indicators_math_ma50_and_bb_lower_20(self):
        from online.services.stock_chart_service import compute_candles_with_indicators
        bars = [
            {
                "time": f"2026-01-{(i % 28) + 1:02d}",
                "open": 100.0 + i,
                "high": 102.0 + i,
                "low": 99.0 + i,
                "close": 100.0 + i,
                "volume": 1000 + i,
            }
            for i in range(60)
        ]
        res = compute_candles_with_indicators(bars)
        self.assertEqual(len(res), 60)
        self.assertIsNone(res[48]["ma50"])
        self.assertIsNotNone(res[49]["ma50"])
        self.assertIsNone(res[18]["bb_lower_20"])
        self.assertIsNotNone(res[19]["bb_lower_20"])
        # Last 50 closes = 110..159 => mean = 134.5
        self.assertAlmostEqual(res[-1]["ma50"], 134.5, places=2)
        # Last 20 closes = 140..159 => mean = 149.5, sample std (ddof=1) = sqrt(35.0) = 5.91608 => BB Low = 137.67
        self.assertAlmostEqual(res[-1]["bb_middle_20"], 149.5, places=2)
        self.assertAlmostEqual(res[-1]["bb_lower_20"], 137.67, places=2)

    def test_05_daily_cache_and_stale_purge_in_oracle_mode(self):
        from online.db import db_manager
        from online.services.stock_chart_service import StockChartService, _ist_now

        mock_db = _MockDB()
        db_manager.set_mock_db(mock_db)
        try:
            svc = StockChartService()
            today_ist = _ist_now().strftime("%Y-%m-%d")

            # Seed stale previous-day entry in MongoDB cache
            mock_db["stock_chart_cache"].update_one(
                {"_id": "SBIN_2026-01-01"},
                {"$set": {"symbol": "SBIN", "cache_date": "2026-01-01", "candles": [{"time": "2026-01-01"}]}},
                upsert=True,
            )

            sample_bars = [
                {
                    "time": f"2026-06-{(i % 28) + 1:02d}",
                    "open": 800.0 + (i % 10),
                    "high": 810.0 + (i % 10),
                    "low": 795.0 + (i % 10),
                    "close": 805.0 + (i % 10),
                    "volume": 50000,
                }
                for i in range(90)
            ]
            # Make dates strictly monotonic unique strings
            for idx, b in enumerate(sample_bars):
                b["time"] = f"2026-{(idx // 28) + 1:02d}-{(idx % 28) + 1:02d}"

            # Force Oracle mode (local 5Y CSV missing) and mock Yahoo 1Y fetch
            with patch.object(svc, "_load_local_csv_bars", return_value=[]):
                with patch.object(
                    svc,
                    "_fetch_yahoo_daily_bars",
                    return_value={"bars": sample_bars, "meta_price": 812.0, "prev_close": 805.0, "company_name": "State Bank"},
                ):
                    with patch.object(svc, "_get_live_ltp_and_context", return_value={"live_ltp": 812.0, "order_context": None}):
                        res1 = svc.get_stock_chart_data("SBIN", days=60)
                        self.assertEqual(res1["status"], "SUCCESS")
                        self.assertFalse(res1["cache_hit"])
                        self.assertEqual(res1["data_source"], "LIVE_MARKET_DAILY_CACHE")
                        self.assertEqual(res1["total_candles"], 60)

                        # Yesterday's doc must have been purged automatically!
                        self.assertIsNone(mock_db["stock_chart_cache"].find_one({"_id": "SBIN_2026-01-01"}))
                        self.assertIsNotNone(mock_db["stock_chart_cache"].find_one({"_id": f"SBIN_{today_ist}"}))

                        # Second call must hit today's cache without calling Yahoo again
                        res2 = svc.get_stock_chart_data("SBIN", days=60)
                        self.assertTrue(res2["cache_hit"])
        finally:
            db_manager.reset_client()

    def test_06_online_chart_api_and_static_assets(self):
        from fastapi.testclient import TestClient
        from online.app import app
        from online.services.stock_chart_service import stock_chart_service

        mock_chart = {
            "status": "SUCCESS",
            "symbol": "SBIN",
            "company_name": "State Bank of India",
            "cache_date": "2026-11-30",
            "cache_hit": True,
            "cached_at": "2026-11-30 15:00:00 IST",
            "data_source": "LIVE_MARKET_DAILY_CACHE",
            "live_ltp": 1144.0,
            "prev_close": 1123.9,
            "day_change": 20.1,
            "day_change_pct": 1.79,
            "latest_candle": {
                "time": "2026-11-30", "open": 1126.1, "high": 1144.9, "low": 1125.1, "close": 1144.0,
                "volume": 9044257, "ma50": 1009.73, "bb_middle_20": 1076.16, "bb_upper_20": 1212.24, "bb_lower_20": 940.09,
            },
            "candles": [],
            "total_candles": 0,
            "order_context": None,
        }
        client = TestClient(app)
        with patch.object(stock_chart_service, "get_stock_chart_data", return_value=mock_chart):
            r = client.get("/api/stocks/SBIN/chart?days=180")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["symbol"], "SBIN")

        js1 = client.get("/static/js/lightweight-charts.standalone.production.js")
        js2 = client.get("/static/js/stock-chart-modal.js")
        self.assertEqual(js1.status_code, 200)
        self.assertEqual(js2.status_code, 200)
        self.assertIn("openStockChartModal", js2.text)


if __name__ == "__main__":
    unittest.main()
