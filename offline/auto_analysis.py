"""
VectorTrade - Standalone 4:00 PM Headless Auto-Analysis Runner
Triggered after 4:00 PM IST by `auto_analysis_4pm.vbs` (without starting any web server).

Pipeline:
1. Hardware machine lock check (laptop-only) & 4:00 PM+ IST window / duplicate-run guard.
2. Downloads/syncs latest daily raw OHLCV data into `5_year_data/raw/` (`offline.downloader`).
3. Runs real `.pkl` ML model live inference ONLY for strategies currently switched ON on local server
   (50MA & Pair Trading remain OFF/skipped until enabled).
4. Saves analysis locally (`live_predictions.json`, `daily_analysis.json`, `daily_analysis_progress.json`).
5. Uploads finalized setups + active switches to MongoDB Atlas (`signals_watchlist`, `strategy_settings`,
   pre-market risk allocation staging).
6. Writes full audit logs (`logs/auto_analysis.log`, `data_store/app_logs.json`, `data_store/tasks_log.json`).
"""

from __future__ import annotations
import sys
import json
import time
import logging
import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import pytz

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env", override=False)
except Exception:
    pass

from offline.machine_guard import enforce_laptop_only
from offline import json_manager
from offline import strategy_registry
from offline.scheduler import check_internet_connection
from offline.mongo_syncer import MongoSyncer

KOLKATA_TZ = pytz.timezone("Asia/Kolkata")
AUTO_RUN_HOUR_IST = 16  # 4:00 PM IST
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
AUTO_LOG_FILE = LOG_DIR / "auto_analysis.log"
STOCK_NAMES_FILE = BASE_DIR / "stock_names.json"

logger = logging.getLogger("VectorTrade.Auto4PM")
logger.setLevel(logging.INFO)
if not logger.handlers:
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] [Auto4PM] %(message)s")
    fh = logging.FileHandler(AUTO_LOG_FILE, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)


def _load_stock_metadata() -> Dict[str, Dict[str, Any]]:
    if not STOCK_NAMES_FILE.exists():
        return {}
    try:
        raw = json.loads(STOCK_NAMES_FILE.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k).upper(): v for k, v in raw.items() if isinstance(v, dict)}
    except Exception as e:
        logger.warning(f"Could not load stock_names.json: {e}")
    return {}


def _signals_to_finalized_trades(
    executed_strategies: List[Dict[str, Any]],
    stock_meta: Dict[str, Dict[str, Any]],
    fallback_date: str,
) -> List[Dict[str, Any]]:
    """Converts active `.pkl` strategy UP predictions into normalized MongoSyncer/daily_analysis trade records."""
    finalized: List[Dict[str, Any]] = []
    for entry in executed_strategies:
        sid = entry.get("strategy_id", "global")
        strat_name = entry.get("name", "Global Strategy")
        res = entry.get("result") or {}
        if res.get("status") != "SUCCESS":
            continue

        for sig in res.get("up_signals", []):
            sym = str(sig.get("symbol", "")).strip().upper()
            if not sym:
                continue
            meta = stock_meta.get(sym, {})
            entry_px = round(float(sig.get("pred_entry_price", sig.get("close", 0.0))), 2)
            sl_px = round(float(sig.get("pred_sl_price", 0.0)), 2)
            target_px = round(float(sig.get("pred_target_price", 0.0)), 2)
            rr_val = round(float(sig.get("rr_ratio", 2.0)), 2)
            gain_pct = round(float(sig.get("pred_gain_pct", 0.0)), 2)
            sl_pct = round(float(sig.get("pred_sl_pct", 0.0)), 2)
            prob_up = float(sig.get("prob_up", float(sig.get("prob_up_pct", 0.0)) / 100.0))
            consensus = float(sig.get("consensus_pct", float(sig.get("score", prob_up)) * 100.0))
            sig_date = str(sig.get("date") or res.get("signal_date") or fallback_date)

            finalized.append({
                "symbol": sym,
                "name": meta.get("name", sym),
                "sector": meta.get("sector", "General"),
                "date": sig_date,
                "strategy": strat_name,
                "strategy_id": sid,
                "setup_subclass": f"{strat_name} ML V4",
                "setup_num": 1,
                "action": "BUY",
                "buy_trigger": entry_px,
                "entry_price": entry_px,
                "sl_price": sl_px,
                "target_price": target_px,
                "loss_pct": sl_pct,
                "profit_pct": gain_pct,
                "risk_reward": f"1 : {rr_val:.2f}",
                "risk_reward_num": rr_val,
                "predicted_r": rr_val,
                "ml_confidence": round(min(max(prob_up, 0.0), 1.0), 4),
                "is_multi_strategy": False,
                "confluence_priority": 0,
                "stock_temp_model_score": round(rr_val, 2),
                "stock_temp_model_r": f"+{rr_val:.2f} R",
                "outcome": "ARMED",
                "status": "ARMED",
                "outcome_detail": f"ML P(UP)={prob_up * 100:.1f}% | Consensus={consensus:.1f}%",
                "rationale": (
                    f"{strat_name} .pkl live ML signal on {sig_date}: "
                    f"P(UP)={prob_up * 100:.1f}%, Target +{gain_pct:.2f}%, Tight SL -{sl_pct:.2f}% (1:{rr_val:.2f})."
                ),
                "is_latest": True,
            })

    finalized.sort(key=lambda t: float(t.get("ml_confidence", 0.0)), reverse=True)
    return finalized


def _sync_mongo_and_stage(
    finalized_trades: List[Dict[str, Any]],
    session_date: str,
) -> Dict[str, Any]:
    """Uploads active-strategy setups (or expires stale ARMED signals on 0-signal days) to MongoDB Atlas."""
    syncer = MongoSyncer()
    if finalized_trades:
        sync_res = syncer.sync_trades(finalized_trades, session_date=session_date)
        if sync_res.get("status") == "SUCCESS":
            try:
                from online.services.risk_calculator import risk_calculator
                plan = risk_calculator.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=True)
                sync_res["confirmed_orders_staged"] = int(plan.get("confirmed_orders_count", 0))
            except Exception as alloc_err:
                logger.warning(f"Pre-market order staging skipped/warning: {alloc_err}")
        return sync_res

    # Zero-trade day: verify MongoDB connection and expire old ARMED signals cleanly
    db = syncer.get_db()
    if db is None:
        return {"status": "OFFLINE_FALLBACK", "synced_count": 0, "message": "MongoDB unreachable (0 trades today)."}

    try:
        import pymongo
        signals_col = db["signals_watchlist"]
        exp_res = signals_col.update_many(
            {"status": "ARMED", "valid_for_date": {"$lt": session_date}},
            {"$set": {"status": "EXPIRED", "expired_at": datetime.now(pytz.utc).isoformat()}},
        )
        db["system_audit"].insert_one({
            "event": "OFFLINE_AUTO_ANALYSIS_ZERO_SIGNALS",
            "session_date": session_date,
            "expired_stale_count": int(exp_res.modified_count),
            "timestamp": datetime.now(pytz.utc).isoformat(),
        })
        return {
            "status": "SUCCESS",
            "synced_count": 0,
            "expired_count": int(exp_res.modified_count),
            "message": f"0 UP setups today ({session_date}); MongoDB connected & expired {exp_res.modified_count} stale ARMED signal(s).",
        }
    except Exception as exc:
        logger.warning(f"MongoDB zero-signal cleanup error: {exc}")
        return {"status": "ERROR", "synced_count": 0, "message": str(exc)}


def run_auto_4pm_analysis(
    force: bool = False,
    trigger: str = "AUTO_4PM_VBS",
    skip_download: bool = False,
) -> Dict[str, Any]:
    """
    Executes the complete automated 4:00 PM pipeline without starting any web server:
    download -> live `.pkl` analysis on switched-ON strategies -> save JSON -> upload MongoDB -> update logs.
    """
    start_time = time.time()
    enforce_laptop_only(exit_on_fail=False)

    now_ist = datetime.now(KOLKATA_TZ)
    today_str = now_ist.strftime("%Y-%m-%d")

    logger.info("=" * 65)
    logger.info(f"Auto-Analysis invoked at {now_ist.strftime('%Y-%m-%d %H:%M:%S IST')} | trigger={trigger} | force={force}")

    if not force and now_ist.hour < AUTO_RUN_HOUR_IST:
        msg = f"Current IST time ({now_ist.strftime('%H:%M:%S')}) is before 16:00 (4:00 PM). Nothing to run."
        logger.info(msg)
        return {"status": "BEFORE_4PM", "message": msg, "today_date": today_str}

    done_info = json_manager.is_daily_analysis_and_sync_done_for_today(target_date=today_str)
    if not force and done_info.get("is_done"):
        msg = f"Today's auto-analysis & MongoDB upload ({today_str}) are already COMPLETED. Skipping duplicate run."
        logger.info(msg)
        return {"status": "ALREADY_COMPLETED", "message": msg, "done_info": done_info}

    has_net = check_internet_connection(timeout=3.0)
    if not has_net and not skip_download:
        msg = "No internet connectivity detected; deferring 4:00 PM download + upload until online."
        logger.warning(msg)
        json_manager.log_app_event(event="AUTO_4PM_NO_INTERNET", status="Warning", message=msg)
        return {"status": "NO_INTERNET", "message": msg, "today_date": today_str}

    # Audit enabled vs disabled workspace strategies
    all_strats = strategy_registry.list_workspace_strategies()
    enabled_names = [s["name"] for s in all_strats if s["enabled"] and s["status"] == "active"]
    enabled_ids = [s["strategy_id"] for s in all_strats if s["enabled"] and s["status"] == "active"]
    disabled_ids = [s["strategy_id"] for s in all_strats if not (s["enabled"] and s["status"] == "active")]
    logger.info(f"Strategy switches -> ON (active): {enabled_ids} | OFF/ComingSoon (skipped): {disabled_ids}")

    json_manager.log_task_entry(
        task_name="AUTO_4PM_ANALYSIS",
        status="RUNNING",
        message=f"Starting 4:00 PM pipeline ({trigger}). Active strategies: {enabled_ids or 'None'}.",
    )

    # 1. Download latest EOD market data into stocks_past_data/raw/
    dl_res: Dict[str, Any] = {"status": "SKIPPED", "rows_appended": 0}
    if not skip_download:
        json_manager.update_daily_analysis_progress(
            status="SYNCING",
            heading="Downloading Today's Market Data",
            phase="Stage 1: Raw OHLCV Sync",
            current_stock="ALL_STOCKS",
            current_index=0,
            total_stocks=207,
            percentage=15.0,
            message="Syncing latest EOD OHLCV data into stocks_past_data/raw/...",
        )
        from offline.downloader import run_stock_download_pipeline
        dl_res = run_stock_download_pipeline(force=force)
        logger.info(f"Download result: {dl_res.get('status')} | {dl_res.get('message')}")
    else:
        logger.info("Skipping download (--skip-download set); analyzing local stocks_past_data/raw/ files.")

    # 2. Run LIVE `.pkl` ML inference ONLY on switched-ON strategies
    json_manager.update_daily_analysis_progress(
        status="PREDICTING",
        heading="Running Active ML Models",
        phase="Stage 2: Live .pkl Inference",
        current_stock="ML_MODELS",
        current_index=120,
        total_stocks=207,
        percentage=60.0,
        message=f"Running live .pkl ML inference for switched-ON strategies: {enabled_names or 'None'}...",
    )

    live_batch = strategy_registry.run_live_ml_inference_for_enabled_strategies()
    executed_list = live_batch.get("executed_strategies", [])

    # Determine effective market session date from live ML outputs or download metadata
    session_date = today_str
    evaluated_count = 207
    for item in executed_list:
        r = item.get("result") or {}
        if r.get("signal_date"):
            session_date = str(r["signal_date"])
        if r.get("evaluated_stocks"):
            evaluated_count = int(r["evaluated_stocks"])

    stock_meta = _load_stock_metadata()
    finalized_trades = _signals_to_finalized_trades(executed_list, stock_meta, session_date)

    strategy_counts: Dict[str, int] = {}
    for t in finalized_trades:
        sname = t["strategy"]
        strategy_counts[sname] = strategy_counts.get(sname, 0) + 1

    # 3. Upload finalized setups & switches to MongoDB Atlas
    json_manager.update_daily_analysis_progress(
        status="FINALIZING",
        heading="Uploading to MongoDB Atlas",
        phase="Stage 3: Cloud Sync & Audit",
        current_stock="MONGODB",
        current_index=190,
        total_stocks=207,
        percentage=88.0,
        message=f"Syncing {len(finalized_trades)} active-strategy setup(s) to MongoDB Atlas...",
        finalized_count=len(finalized_trades),
    )

    # Ensure Mongo strategy_settings reflects local ON/OFF switches synchronously
    try:
        switches_map = strategy_registry._read_settings_map()
        syncer_tmp = MongoSyncer()
        db_tmp = syncer_tmp.get_db()
        if db_tmp is not None:
            db_tmp["strategy_settings"].update_one(
                {"_id": "global_switches"},
                {"$set": {"switches": switches_map, "updated_at": datetime.now(KOLKATA_TZ).isoformat()}},
                upsert=True,
            )
    except Exception as sw_err:
        logger.debug(f"Mongo strategy switch sync skipped: {sw_err}")

    mongo_sync_result = _sync_mongo_and_stage(finalized_trades, session_date=session_date)
    mongo_synced = mongo_sync_result.get("status") == "SUCCESS"
    mongo_synced_at = datetime.now(KOLKATA_TZ).isoformat() if mongo_synced else None

    duration = round(time.time() - start_time, 2)
    completion_msg = (
        f"Auto 4:00 PM ML Analysis completed in {duration:.1f}s (Session: {session_date}). "
        f"Active Strategies: {enabled_names or ['None']}. "
        f"Setups Found: {len(finalized_trades)}. MongoDB: {mongo_sync_result.get('status')}."
    )

    # 4. Save analysis locally & update all JSON + text logs
    json_manager.update_daily_analysis_info(
        status="COMPLETED",
        market_session_date=session_date,
        market_status=f"Automated 4:00 PM ML Scan ({session_date})",
        total_stocks_analyzed=evaluated_count,
        finalized_trades=finalized_trades,
        strategies_breakdown=strategy_counts,
        strategies_run=enabled_ids,
        mongo_synced=mongo_synced,
        mongo_synced_at=mongo_synced_at,
        mongo_sync_details=mongo_sync_result,
        execution_trigger=trigger,
        message=completion_msg,
        duration_seconds=duration,
    )

    json_manager.update_daily_analysis_progress(
        status="COMPLETED",
        heading="Auto Analysis Complete",
        phase="Done",
        current_stock="ALL_STOCKS",
        current_index=evaluated_count,
        total_stocks=evaluated_count,
        percentage=100.0,
        message=completion_msg,
        elapsed_seconds=duration,
        finalized_count=len(finalized_trades),
    )

    json_manager.log_app_event(
        event="DAILY_ANALYSIS_COMPLETED",
        status="Success" if mongo_synced else "Warning",
        message=completion_msg,
        extra={
            "trigger": trigger,
            "session_date": session_date,
            "enabled_strategies": enabled_ids,
            "disabled_strategies": disabled_ids,
            "rows_appended": dl_res.get("rows_appended", 0),
            "finalized_count": len(finalized_trades),
            "mongo_status": mongo_sync_result.get("status"),
            "duration_seconds": duration,
        },
    )

    json_manager.log_task_entry(
        task_name="AUTO_4PM_ANALYSIS",
        status="COMPLETED",
        message=completion_msg,
    )

    logger.info(completion_msg)
    logger.info("=" * 65)

    return {
        "status": "SUCCESS",
        "trigger": trigger,
        "today_date": today_str,
        "session_date": session_date,
        "enabled_strategies": enabled_ids,
        "disabled_strategies": disabled_ids,
        "download_result": dl_res,
        "evaluated_stocks": evaluated_count,
        "finalized_count": len(finalized_trades),
        "finalized_trades": finalized_trades,
        "mongo_sync": mongo_sync_result,
        "mongo_synced": mongo_synced,
        "duration_seconds": duration,
        "message": completion_msg,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="VectorTrade Standalone 4:00 PM Auto-Analysis (No Web Server)"
    )
    parser.add_argument("--force", action="store_true", help="Run even before 4:00 PM or if already completed today")
    parser.add_argument("--skip-download", action="store_true", help="Skip yfinance download and analyze local raw CSVs directly")
    parser.add_argument("--trigger", type=str, default="AUTO_4PM_VBS", help="Execution trigger tag for audit logs")
    args = parser.parse_args()

    res = run_auto_4pm_analysis(
        force=args.force,
        trigger=args.trigger,
        skip_download=args.skip_download,
    )
    status = res.get("status", "ERROR")
    return 0 if status in ("SUCCESS", "BEFORE_4PM", "ALREADY_COMPLETED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
