"""
VectorTrade Cloud - Daily 4:00 PM IST Automatic Market Analysis Scheduler.
Runs as a background daemon thread inside `online/app.py`, wakes every 5 minutes,
verifies Indian Standard Time (Asia/Kolkata), and triggers CloudPipelineService once
per weekday at 16:00 IST.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta, timezone
from typing import Optional

from core.schedule_utils import get_ist_now
from online.db import db_manager

logger = logging.getLogger("VectorTrade.DailyScheduler")


class DailyAnalysisScheduler:
    def __init__(self, check_interval_seconds: int = 300):
        self.check_interval_seconds = check_interval_seconds
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_triggered_date: str = ""

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            daemon=True,
            name="VectorTrade-Daily4PMScheduler",
        )
        self._thread.start()
        logger.info(f"[DailyScheduler] Started 4:00 PM IST auto-analysis checker (interval={self.check_interval_seconds}s).")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    def _already_ran_today(self, today_str: str) -> bool:
        if self._last_triggered_date == today_str:
            return True
        try:
            db = db_manager.db
            if db is not None:
                doc = db["system_status"].find_one({"_id": "home_pipeline_progress"})
                if doc and doc.get("last_completed_ist_date") == today_str and doc.get("trigger") == "AUTO_4PM_IST":
                    self._last_triggered_date = today_str
                    return True
        except Exception:
            pass
        return False

    def check_and_trigger(self, now_ist: Optional[datetime] = None) -> bool:
        """
        Checks current IST time; returns True if it triggers the 4:00 PM IST auto-analysis.
        Active window: Weekdays (Mon-Fri) 16:00 <= IST < 16:30.
        """
        dt = now_ist or get_ist_now()
        if dt.weekday() >= 5:
            return False

        today_str = dt.strftime("%Y-%m-%d")
        if (dt.hour == 16 and dt.minute < 30):
            if self._already_ran_today(today_str):
                return False
            from online.services.cloud_pipeline_service import cloud_pipeline_service
            if cloud_pipeline_service.is_running():
                return False

            logger.info(f"[DailyScheduler] {dt.strftime('%Y-%m-%d %H:%M IST')} matched 4:00 PM trigger window -> launching cloud pipeline.")
            res = cloud_pipeline_service.start_pipeline(force=True, trigger="AUTO_4PM_IST")
            if res.get("status") == "STARTED":
                self._last_triggered_date = today_str
                return True
        return False

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.check_and_trigger()
            except Exception as e:
                logger.error(f"[DailyScheduler] Tick error: {e}", exc_info=True)
            self._stop_event.wait(self.check_interval_seconds)


daily_analysis_scheduler = DailyAnalysisScheduler(check_interval_seconds=300)
