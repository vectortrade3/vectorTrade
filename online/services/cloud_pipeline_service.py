"""
VectorTrade Cloud - Unified Market Download, Global ML & Pair S1 Analysis Service.
Shares live progress via in-memory state, local JSON, and MongoDB `system_status`
so any client visiting Home (manually or during the 4:00 PM IST auto-run) sees the live bar.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from core.schedule_utils import get_ist_now, get_ist_today, get_next_working_date
from online.db import db_manager

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROGRESS_FILE = PROJECT_ROOT / "data_store" / "home_pipeline_progress.json"

logger = logging.getLogger("VectorTrade.CloudPipeline")


class CloudPipelineService:
    def __init__(self):
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._progress: Dict[str, Any] = {}
        self._last_persist_ts: float = 0.0
        self._last_persist_step: str = ""

    def _write_progress(self, payload: Dict[str, Any], force_persist: bool = False) -> None:
        now_dt = get_ist_now()
        now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
        now_epoch = datetime.now().timestamp()
        data = {
            "updated_at": now_str,
            "updated_epoch": now_epoch,
            **payload,
        }
        cur_step = f"{data.get('status')}:{data.get('step')}"
        should_persist = force_persist or (cur_step != self._last_persist_step) or ((now_epoch - self._last_persist_ts) >= 1.5)
        with self._lock:
            self._progress = dict(data)
            if should_persist:
                self._last_persist_ts = now_epoch
                self._last_persist_step = cur_step
        if not should_persist:
            return
        try:
            from offline import json_manager
            json_manager.write_json_file(PROGRESS_FILE, data)
        except Exception as e:
            logger.debug(f"Could not write progress JSON: {e}")
        try:
            db = db_manager.db
            if db is not None:
                db["system_status"].update_one(
                    {"_id": "home_pipeline_progress"},
                    {"$set": data},
                    upsert=True,
                )
        except Exception as e:
            logger.debug(f"Could not mirror progress to MongoDB: {e}")

    def get_progress(self) -> Dict[str, Any]:
        with self._lock:
            prog = dict(self._progress) if self._progress else {}

        if not prog:
            try:
                db = db_manager.db
                if db is not None:
                    doc = db["system_status"].find_one({"_id": "home_pipeline_progress"})
                    if doc:
                        doc.pop("_id", None)
                        prog = doc
            except Exception:
                pass

        if not prog:
            try:
                from offline import json_manager
                prog = json_manager.read_json_file(PROGRESS_FILE, default_val={}) or {}
            except Exception:
                prog = {}

        # Merge Stage 1 downloader sub-progress if actively downloading
        if prog.get("status") == "RUNNING" and prog.get("step") == "DOWNLOADING":
            try:
                from offline import json_manager
                dl = json_manager.get_download_progress() or {}
                dl_status = str(dl.get("status", "")).upper()
                dl_pct = float(dl.get("percentage") or 0.0)
                if dl_status == "CHECKING":
                    prog["percentage"] = 5.0
                    prog["phase"] = "Step 1/5 · Checking NSE Market Dates"
                elif dl_status == "DOWNLOADING":
                    prog["percentage"] = round(5.0 + min(100.0, max(0.0, dl_pct)) * 0.16, 1)
                    prog["phase"] = "Step 1/5 · Downloading NSE Data"
                    prog["current_stock"] = dl.get("current_stock", "")
                elif dl_status == "APPENDING":
                    prog["percentage"] = round(21.0 + min(100.0, max(0.0, dl_pct)) * 0.14, 1)
                    prog["phase"] = "Step 1/5 · Updating Market Bars"
                    prog["current_stock"] = dl.get("current_stock", "")
                if dl.get("message"):
                    prog["message"] = dl["message"]
            except Exception:
                pass

        # Attach latest 1-day predictions when completed
        global_live: Dict[str, Any] = {}
        pair_live: Dict[str, Any] = {}
        rsi_live: Dict[str, Any] = {}
        if prog.get("status") != "RUNNING":
            try:
                from offline import json_manager
                da = json_manager.read_json_file(PROJECT_ROOT / "data_store" / "daily_analysis.json", default_val={}) or {}
                if not da:
                    db = db_manager.db
                    if db is not None:
                        snap = db["daily_analysis_signals"].find_one({"_id": "LATEST_HOME_SIGNALS"})
                        if snap:
                            snap.pop("_id", None)
                            da = snap
                global_live = {
                    "up_signals": da.get("global_signals") or [
                        t for t in (da.get("finalized_trades") or [])
                        if "global" in str(t.get("strategy", "")).lower()
                    ],
                    "signal_date": da.get("signal_date", prog.get("signal_date", "--")),
                    "execution_date": da.get("execution_date", prog.get("execution_date", "--")),
                }
                pair_live = {
                    "pair_signals": da.get("pair_signals") or [],
                    "signal_date": da.get("signal_date", prog.get("signal_date", "--")),
                    "execution_date": da.get("execution_date", prog.get("execution_date", "--")),
                }
                rsi_live = {
                    "up_signals": da.get("rsi_signals") or [
                        t for t in (da.get("finalized_trades") or [])
                        if "rsi" in str(t.get("strategy", "")).lower()
                    ],
                    "rejected_signals": da.get("rsi_rejected_signals") or [],
                    "signal_date": da.get("signal_date", prog.get("signal_date", "--")),
                    "execution_date": da.get("execution_date", prog.get("execution_date", "--")),
                }
            except Exception:
                pass

        if not prog:
            prog = {
                "status": "IDLE",
                "phase": "Ready",
                "step": "IDLE",
                "percentage": 0.0,
                "message": "Click 'Download, Save & Analyse Market' or wait for 4:00 PM IST auto-run.",
            }
        return {**prog, "global_live": global_live, "pair_live": pair_live, "rsi_live": rsi_live}

    def is_running(self) -> bool:
        with self._lock:
            return bool(self._thread and self._thread.is_alive())

    def start_pipeline(self, force: bool = False, trigger: str = "MANUAL") -> Dict[str, Any]:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return {
                    "status": "BUSY",
                    "message": "Market download & analysis pipeline is already running.",
                }

            exec_date_str = get_next_working_date().strftime("%Y-%m-%d")
            self._progress = {
                "status": "RUNNING",
                "trigger": trigger,
                "phase": "Step 1/5 · Checking & Downloading Market Data",
                "step": "DOWNLOADING",
                "percentage": 3.0,
                "current_stock": "",
                "execution_date": exec_date_str,
                "message": f"Starting unified market download & analysis ({trigger})...",
            }

            self._thread = threading.Thread(
                target=self._run_worker,
                args=(force, trigger),
                daemon=True,
                name="VectorTrade-CloudPipeline",
            )
            self._thread.start()

        self._write_progress(self._progress)
        return {
            "status": "STARTED",
            "trigger": trigger,
            "execution_date": exec_date_str,
            "message": "Started market download, Global ML, Pair S1 analysis & MongoDB sync.",
        }

    def _run_worker(self, force: bool, trigger: str) -> None:
        try:
            from offline.downloader import run_stock_download_pipeline
            from offline import global_strategy_service, pair_live_service, rsi_live_service
            from offline.mongo_syncer import MongoSyncer
            from strategies.manager import StrategyManager

            dl_res = run_stock_download_pipeline(force=force)
            rows_appended = int(dl_res.get("rows_appended", 0) or 0)
            dl_skipped = bool(dl_res.get("skipped", False))
            dl_msg = dl_res.get("message") or "Market bars synchronized."
            exec_date = get_next_working_date().strftime("%Y-%m-%d")
            today_ist_str = get_ist_today().strftime("%Y-%m-%d")

            StrategyManager.initialize(force_reload=True)
            global_on = StrategyManager.is_strategy_enabled("global")
            pairs_on = StrategyManager.is_strategy_enabled("pair_trading") or StrategyManager.is_strategy_enabled("pairs")
            rsi_on = StrategyManager.is_strategy_enabled("rsi_strategy") or StrategyManager.is_strategy_enabled("RSI Strategy")

            ml_res: Dict[str, Any] = {
                "status": "SKIPPED",
                "signal_date": dl_res.get("last_downloaded_date", today_ist_str),
                "evaluated_stocks": 0,
                "up_signals_count": 0,
                "up_signals": [],
            }
            if global_on:
                self._write_progress({
                    "status": "RUNNING",
                    "trigger": trigger,
                    "phase": "Step 2/5 · Global ML Analysis",
                    "step": "COMPUTING",
                    "percentage": 38.0,
                    "current_stock": "",
                    "rows_appended": rows_appended,
                    "execution_date": exec_date,
                    "message": f"{dl_msg} Running Global ML .pkl inference...",
                })

                def _ml_cb(stage: str, idx: int, total: int, sym: str):
                    if stage == "COMPUTING_FEATURES":
                        frac = idx / max(1, total)
                        self._write_progress({
                            "status": "RUNNING",
                            "trigger": trigger,
                            "phase": "Step 2/5 · Global ML Analysis",
                            "step": "COMPUTING",
                            "percentage": round(38.0 + frac * 16.0, 1),
                            "current_stock": sym,
                            "execution_date": exec_date,
                            "message": f"Scoring features for {sym} ({idx}/{total})...",
                        })
                    elif stage == "SCORING_ML":
                        self._write_progress({
                            "status": "RUNNING",
                            "trigger": trigger,
                            "phase": "Step 2/5 · Scoring Latest Bar via .pkl",
                            "step": "SCORING",
                            "percentage": 58.0,
                            "current_stock": "ALL",
                            "execution_date": exec_date,
                            "message": "Scoring latest session via calibrated Global ML .pkl models...",
                        })

                ml_res = global_strategy_service.run_global_live_inference(
                    variant="global",
                    progress_cb=_ml_cb,
                    save_features_csv=False,
                )
                if ml_res.get("status") != "SUCCESS":
                    err_msg = ml_res.get("message") or "Global ML inference failed."
                    self._write_progress({
                        "status": "ERROR",
                        "trigger": trigger,
                        "phase": "Error",
                        "step": "ERROR",
                        "percentage": 0.0,
                        "error": err_msg,
                        "message": err_msg,
                    })
                    return

            pair_res: Dict[str, Any] = {
                "status": "SKIPPED",
                "signal_date": ml_res.get("signal_date", today_ist_str),
                "execution_date": exec_date,
                "evaluated_pairs": 0,
                "pair_signals_count": 0,
                "pair_signals": [],
            }
            if pairs_on:
                self._write_progress({
                    "status": "RUNNING",
                    "trigger": trigger,
                    "phase": "Step 3/5 · Analysing Pair Trading (S1)",
                    "step": "PAIR_ANALYSIS",
                    "percentage": 64.0,
                    "current_stock": "",
                    "execution_date": exec_date,
                    "message": "Scanning all validated pairs with Pair Trading S1 math...",
                })

                def _pair_cb(stage: str, idx: int, total: int, pid: str):
                    if stage == "COMPUTING_PAIR":
                        frac = idx / max(1, total)
                        self._write_progress({
                            "status": "RUNNING",
                            "trigger": trigger,
                            "phase": "Step 3/5 · Analysing Pair Trading (S1)",
                            "step": "PAIR_ANALYSIS",
                            "percentage": round(64.0 + frac * 18.0, 1),
                            "current_stock": pid,
                            "execution_date": exec_date,
                            "message": f"Scanning pair {pid} ({idx}/{total})...",
                        })

                pair_res = pair_live_service.run_pair_s1_live_scan(
                    progress_cb=_pair_cb,
                    save_features_csv=False,
                )

            rsi_res: Dict[str, Any] = {
                "status": "SKIPPED",
                "signal_date": pair_res.get("signal_date", ml_res.get("signal_date", today_ist_str)),
                "execution_date": exec_date,
                "evaluated_stocks": 0,
                "triggered_count": 0,
                "up_signals_count": 0,
                "rejected_count": 0,
                "up_signals": [],
                "rejected_signals": [],
                "all_candidates": [],
            }
            if rsi_on:
                self._write_progress({
                    "status": "RUNNING",
                    "trigger": trigger,
                    "phase": "Step 4/6 · Analysing RSI Strategy (LGBM + XGB)",
                    "step": "RSI_ANALYSIS",
                    "percentage": 83.0,
                    "current_stock": "",
                    "execution_date": exec_date,
                    "message": "Evaluating NSE 200 equities with Dip Ladder RSI-2 & scoring frozen LightGBM+XGBoost ensemble...",
                })

                def _rsi_cb(stage: str, idx: int, total: int, sym: str):
                    if stage == "COMPUTING_RSI":
                        frac = idx / max(1, total)
                        self._write_progress({
                            "status": "RUNNING",
                            "trigger": trigger,
                            "phase": "Step 4/6 · Analysing RSI Strategy (LGBM + XGB)",
                            "step": "RSI_ANALYSIS",
                            "percentage": round(83.0 + frac * 7.0, 1),
                            "current_stock": sym,
                            "execution_date": exec_date,
                            "message": f"Scoring RSI-2 & ATR features for {sym} ({idx}/{total})...",
                        })

                rsi_res = rsi_live_service.run_rsi_live_inference(
                    progress_cb=_rsi_cb,
                    save_features_csv=False,
                )

            self._write_progress({
                "status": "RUNNING",
                "trigger": trigger,
                "phase": "Step 5/6 · Syncing Signals & Audit to MongoDB",
                "step": "MONGO_SYNC",
                "percentage": 92.0,
                "current_stock": exec_date,
                "execution_date": exec_date,
                "message": f"Replacing stale setups and syncing Global + Pair + RSI signals for {exec_date}...",
            })

            mongo_res = MongoSyncer().sync_home_analysis_to_mongo(
                global_payload=ml_res,
                pair_payload=pair_res,
                execution_date=exec_date,
                rsi_payload=rsi_res,
            )

            # Invalidate online caches & immediately auto-stage confirmed orders for next trading session
            try:
                from online.services.orders_service import orders_service
                from online.services.risk_calculator import risk_calculator
                from online.services.megabull_service import megabull_service
                from online.services.live_sync_worker import live_sync_worker
                orders_service.invalidate_cache()
                if hasattr(risk_calculator, "invalidate_cache"):
                    risk_calculator.invalidate_cache()
                megabull_service.get_portfolio_summary(force_refresh=True)
                live_sync_worker._last_closed_sync_win = ""
                risk_calculator.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=True)
            except Exception as stg_err:
                logger.warning(f"Post-sync auto-stage skipped: {stg_err}")

            up_count = int(ml_res.get("up_signals_count", 0) or 0)
            eval_count = int(ml_res.get("evaluated_stocks", 0) or 0)
            pair_count = int(pair_res.get("pair_signals_count", 0) or 0)
            eval_pairs = int(pair_res.get("evaluated_pairs", 0) or 0)
            rsi_count = int(rsi_res.get("up_signals_count", 0) or 0)
            rsi_trig = int(rsi_res.get("triggered_count", 0) or 0)
            rsi_rej = int(rsi_res.get("rejected_count", 0) or 0)
            sig_date = (
                ml_res.get("signal_date")
                if ml_res.get("signal_date") not in (None, "--")
                else (rsi_res.get("signal_date") if rsi_res.get("signal_date") not in (None, "--") else pair_res.get("signal_date", today_ist_str))
            )
            skip_note = "Skipped download (already synced today); " if dl_skipped else f"{rows_appended} bars synced; "
            mongo_note = (
                f"MongoDB synced ({mongo_res.get('synced_count', 0)} legs)"
                if mongo_res.get("status") == "SUCCESS"
                else f"MongoDB: {mongo_res.get('status', 'OFFLINE')}"
            )

            self._write_progress({
                "status": "COMPLETED",
                "trigger": trigger,
                "last_completed_ist_date": today_ist_str,
                "phase": "Step 6/6 · Results Ready",
                "step": "COMPLETED",
                "percentage": 100.0,
                "current_stock": "ALL",
                "rows_appended": rows_appended,
                "download_skipped": dl_skipped,
                "global_enabled": global_on,
                "pairs_enabled": pairs_on,
                "rsi_enabled": rsi_on,
                "signal_date": sig_date,
                "execution_date": exec_date,
                "evaluated_stocks": eval_count,
                "up_signals_count": up_count,
                "evaluated_pairs": eval_pairs,
                "pair_signals_count": pair_count,
                "rsi_triggered_count": rsi_trig,
                "rsi_signals_count": rsi_count,
                "rsi_rejected_count": rsi_rej,
                "mongo_sync_status": mongo_res.get("status"),
                "mongo_synced_count": mongo_res.get("synced_count", 0),
                "message": (
                    f"Done ({skip_note}signal date {sig_date}, order date {exec_date}): "
                    f"{up_count} Global BUY, {pair_count} Pair S1 & {rsi_count} RSI BUY ({rsi_rej} ML-skipped) · {mongo_note}."
                ),
            })
        except Exception as e:
            logger.error(f"Cloud pipeline worker error: {e}", exc_info=True)
            self._write_progress({
                "status": "ERROR",
                "trigger": trigger,
                "phase": "Error",
                "step": "ERROR",
                "percentage": 0.0,
                "error": str(e),
                "message": f"Pipeline failed: {e}",
            })


cloud_pipeline_service = CloudPipelineService()
