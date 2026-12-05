import sys
import json
import tempfile
from datetime import datetime
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch
import pytz

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from offline import auto_analysis as aa
from offline import strategy_registry as sr

KOLKATA_TZ = pytz.timezone("Asia/Kolkata")


class TestAuto4PMAnalysis(unittest.TestCase):
    def test_01_vbs_launcher_structure_and_startup_untouched(self):
        vbs_path = BASE_DIR / "auto_analysis_4pm.vbs"
        self.assertTrue(vbs_path.exists())
        text = vbs_path.read_text(encoding="utf-8")
        self.assertIn("Hour(currentDt)", text)
        self.assertIn("currentHour < 16", text)
        self.assertIn("offline\\auto_analysis.py", text)
        self.assertIn("--trigger VBS_4PM_CHECK", text)
        self.assertNotIn("offline\\app.py", text)

    def test_02_switches_only_global_on_ma50_and_pairs_off(self):
        self.assertTrue(sr.is_strategy_active("global"))
        self.assertFalse(sr.is_strategy_active("ma50"))
        self.assertFalse(sr.is_strategy_active("pairs"))

    def test_03_before_4pm_returns_early_without_downloading(self):
        before_4pm = KOLKATA_TZ.localize(datetime(2026, 12, 1, 15, 45, 0))
        with patch.object(aa, "datetime") as mock_dt, patch.object(aa, "enforce_laptop_only"):
            mock_dt.now.return_value = before_4pm
            res = aa.run_auto_4pm_analysis(force=False, trigger="TEST_BEFORE_4PM")
        self.assertEqual(res["status"], "BEFORE_4PM")

    def test_04_after_4pm_runs_download_active_ml_saves_uploads_and_logs(self):
        after_4pm = KOLKATA_TZ.localize(datetime(2026, 12, 1, 16, 5, 0))
        fake_live_batch = {
            "status": "SUCCESS",
            "executed_strategies": [
                {
                    "strategy_id": "global",
                    "name": "Global Strategy",
                    "result": {
                        "status": "SUCCESS",
                        "source": "LIVE_ML_MODELS",
                        "signal_date": "2026-12-01",
                        "evaluated_stocks": 207,
                        "up_signals": [
                            {
                                "date": "2026-12-01",
                                "symbol": "SBIN",
                                "close": 820.0,
                                "pred_entry_price": 818.5,
                                "pred_target_price": 862.0,
                                "pred_sl_price": 797.5,
                                "pred_gain_pct": 5.31,
                                "pred_sl_pct": 2.57,
                                "rr_ratio": 2.07,
                                "prob_up": 0.61,
                                "consensus_pct": 68.5,
                            }
                        ],
                    },
                }
            ],
            "skipped_disabled_or_pending": ["ma50", "pairs"],
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_log = Path(tmp) / "auto_analysis.log"
            mock_syncer = MagicMock()
            mock_syncer.sync_trades.return_value = {
                "status": "SUCCESS",
                "synced_count": 1,
                "armed_count": 1,
                "message": "Synced 1 setup",
            }
            mock_syncer.get_db.return_value = None

            with (
                patch.object(aa, "datetime") as mock_dt,
                patch.object(aa, "AUTO_LOG_FILE", tmp_log),
                patch.object(aa, "enforce_laptop_only"),
                patch.object(aa, "check_internet_connection", return_value=True),
                patch.object(aa.json_manager, "is_daily_analysis_and_sync_done_for_today", return_value={"is_done": False}),
                patch("offline.downloader.run_stock_download_pipeline", return_value={"status": "SUCCESS", "rows_appended": 207, "message": "ok"}) as mock_dl,
                patch.object(aa.strategy_registry, "run_live_ml_inference_for_enabled_strategies", return_value=fake_live_batch),
                patch.object(aa.strategy_registry, "list_workspace_strategies", return_value=[
                    {"strategy_id": "global", "name": "Global Strategy", "status": "active", "enabled": True},
                    {"strategy_id": "ma50", "name": "50MA Strategy", "status": "coming_soon", "enabled": False},
                    {"strategy_id": "pairs", "name": "Pair Trading", "status": "coming_soon", "enabled": False},
                ]),
                patch.object(aa, "MongoSyncer", return_value=mock_syncer),
                patch.object(aa.json_manager, "update_daily_analysis_info") as mock_save_info,
                patch.object(aa.json_manager, "update_daily_analysis_progress"),
                patch.object(aa.json_manager, "log_app_event") as mock_app_log,
                patch.object(aa.json_manager, "log_task_entry") as mock_task_log,
                patch("online.services.risk_calculator.risk_calculator.evaluate_and_allocate_candidate_orders", return_value={"confirmed_orders_count": 1}),
            ):
                mock_dt.now.return_value = after_4pm
                res = aa.run_auto_4pm_analysis(force=False, trigger="TEST_4PM")

        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["enabled_strategies"], ["global"])
        self.assertEqual(res["disabled_strategies"], ["ma50", "pairs"])
        self.assertEqual(res["finalized_count"], 1)
        self.assertTrue(res["mongo_synced"])
        mock_dl.assert_called_once()
        mock_syncer.sync_trades.assert_called_once()
        mock_save_info.assert_called_once()
        mock_app_log.assert_called_once()
        self.assertGreaterEqual(mock_task_log.call_count, 2)


if __name__ == "__main__":
    unittest.main()
