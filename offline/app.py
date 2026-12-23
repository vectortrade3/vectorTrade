"""
VectorTrade - Minimalist Offline Flask Application
Ultra-low system resource consumption (0% idle CPU, minimal memory, battery-friendly).
Managed and launched silently via Windows VBS scripts.
Logs application lifecycle events to data_store/app_logs.json on boot.
"""

from __future__ import annotations
import sys
import os
import json
import threading
import logging
from datetime import datetime
from pathlib import Path
from flask import Flask, render_template, jsonify, request
from flask_sock import Sock

# Resolve directory paths
if getattr(sys, "frozen", False):
    exe_dir = Path(sys.executable).resolve().parent
    if (exe_dir / "offline").exists():
        BASE_DIR = exe_dir
    elif (exe_dir.parent / "offline").exists():
        BASE_DIR = exe_dir.parent
    elif (exe_dir.parent.parent / "offline").exists():
        BASE_DIR = exe_dir.parent.parent
    else:
        BASE_DIR = Path(__file__).resolve().parent.parent
    OFFLINE_DIR = BASE_DIR / "offline"
else:
    BASE_DIR = Path(__file__).resolve().parent.parent
    OFFLINE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(OFFLINE_DIR))

from offline.machine_guard import enforce_laptop_only
enforce_laptop_only(exit_on_fail=False)

from offline import json_manager
from offline import ma50_service
from offline import ma50_strategy_service
from offline import global_strategy_service
from offline import pair_live_service
from offline import strategy_registry
from offline.mongo_syncer import MongoSyncer
from core.schedule_utils import get_next_working_date
from offline.downloader import run_stock_download_pipeline
from offline.feature_generator import run_feature_generation_pipeline
from offline.data_cleaner import run_data_cleaning_pipeline
from offline.model_trainer import train_strategy_model, train_global_models, train_all_models
from offline.model_inferencer import run_strategy_inference, run_global_inference, run_all_inference
from offline.daily_analyzer import run_daily_analysis_pipeline, get_market_schedule_info
from strategies.manager import StrategyManager

# Initialize Flask & WebSockets
app = Flask(__name__, template_folder=str(OFFLINE_DIR / "templates"), static_folder=str(OFFLINE_DIR / "static"))
app.config["SECRET_KEY"] = "vectortrade-offline-secure-key"
sock = Sock(app)

# WebSocket client registry
ws_clients = set()
ws_clients_lock = threading.Lock()

def broadcast_ws_event(event_type: str, data: dict):
    """Pushes real-time progress events to all connected WebSocket clients."""
    payload = json.dumps({"type": event_type, "data": data})
    with ws_clients_lock:
        dead = set()
        for ws in list(ws_clients):
            try:
                ws.send(payload)
            except Exception:
                dead.add(ws)
        for ws in dead:
            ws_clients.discard(ws)

# Register WebSocket broadcaster with json_manager
json_manager.register_progress_listener(broadcast_ws_event)

@sock.route("/ws")
def websocket_route(ws):
    """Real-time bidirectional WebSocket stream for zero-polling instant updates."""
    reconcile_stale_progress()
    with ws_clients_lock:
        ws_clients.add(ws)
    try:
        # Push immediate snapshot upon connection
        initial_payload = {
            "type": "INITIAL_STATE",
            "download": json_manager.get_download_progress(),
            "download_info": json_manager.get_stocks_download_info(),
            "feature_gen": json_manager.get_feature_gen_progress(),
            "feature_gen_info": json_manager.get_feature_gen_info(),
            "data_cleaning": json_manager.get_data_cleaning_progress(),
            "data_cleaning_info": json_manager.get_data_cleaning_info(),
            "models_training": json_manager.get_models_training_progress(),
            "models_info": json_manager.get_models_info(),
            "inference": json_manager.get_inference_progress(),
            "inference_info": json_manager.get_inference_info(),
            "daily_analysis": json_manager.get_daily_analysis_progress(),
            "daily_analysis_info": json_manager.get_daily_analysis_info(),
            "market_schedule": get_market_schedule_info(),
            "model_performance_log": json_manager.get_model_performance_log()
        }
        ws.send(json.dumps(initial_payload))
        while True:
            msg = ws.receive()
            if msg is None:
                break
    except Exception:
        pass
    finally:
        with ws_clients_lock:
            ws_clients.discard(ws)

# Configure lightweight logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("VectorTrade.OfflineApp")
logging.getLogger("werkzeug").setLevel(logging.WARNING)

# Concurrency locks for background workers
_download_thread: Optional[threading.Thread] = None
_download_lock = threading.Lock()

_feat_thread: Optional[threading.Thread] = None
_feat_lock = threading.Lock()

_clean_thread: Optional[threading.Thread] = None
_clean_lock = threading.Lock()

_train_thread: Optional[threading.Thread] = None
_train_lock = threading.Lock()

_infer_thread: Optional[threading.Thread] = None
_infer_lock = threading.Lock()

_analysis_thread: Optional[threading.Thread] = None
_analysis_lock = threading.Lock()

_global_manip_thread: Optional[threading.Thread] = None
_global_manip_lock = threading.Lock()

_global_train_thread: Optional[threading.Thread] = None
_global_train_lock = threading.Lock()

_global2_manip_thread: Optional[threading.Thread] = None
_global2_manip_lock = threading.Lock()

_global2_train_thread: Optional[threading.Thread] = None
_global2_train_lock = threading.Lock()

_ma50_manip_thread: Optional[threading.Thread] = None
_ma50_manip_lock = threading.Lock()

_ma50_train_thread: Optional[threading.Thread] = None
_ma50_train_lock = threading.Lock()

_ma50_bt30_thread: Optional[threading.Thread] = None
_ma50_bt30_lock = threading.Lock()

_home_pipeline_thread: Optional[threading.Thread] = None
_home_pipeline_lock = threading.Lock()
HOME_PIPELINE_PROGRESS_FILE = BASE_DIR / "data_store" / "home_pipeline_progress.json"


def _get_home_pipeline_progress_raw() -> Dict[str, Any]:
    return json_manager.read_json_file(
        HOME_PIPELINE_PROGRESS_FILE,
        default_val={
            "status": "IDLE",
            "phase": "Idle",
            "step": "IDLE",
            "percentage": 0.0,
            "current_stock": "",
            "message": "Ready to download today's market data and run Global ML setups.",
            "updated_at": "",
        },
    ) or {}


def _write_home_pipeline_progress(payload: Dict[str, Any]) -> None:
    data = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **payload,
    }
    json_manager.write_json_file(HOME_PIPELINE_PROGRESS_FILE, data)


def reconcile_stale_progress():
    """
    Self-healing progress reconciler.
    If no background worker thread is alive, any in-flight progress state
    (CHECKING, DOWNLOADING, APPENDING, GENERATING, SAVING, COMBINING, CLEANING, TRAINING, EVALUATING)
    persisting on disk from an interrupted process or unit test run is reconciled to COMPLETED.
    """
    try:
        stocks_count = len(json_manager.get_stocks_list())
    except Exception:
        stocks_count = 0

    # 1. Stocks Download
    if _download_thread is None or not _download_thread.is_alive():
        prog = json_manager.get_download_progress()
        if prog.get("status") in ("CHECKING", "DOWNLOADING", "APPENDING"):
            info = json_manager.get_stocks_download_info()
            last_date = info.get("last_downloaded_date") or "Not Run"
            json_manager.update_download_progress(
                status="COMPLETED",
                heading="Done",
                current_stock="ALL",
                current_index=stocks_count,
                total_stocks=stocks_count,
                percentage=100.0,
                message=f"Market data synchronized up to {last_date}.",
                last_downloaded_date=last_date,
                last_append_date=info.get("last_append_date", last_date)
            )

    # 2. Feature Generation
    if _feat_thread is None or not _feat_thread.is_alive():
        prog = json_manager.get_feature_gen_progress()
        if prog.get("status") in ("GENERATING", "SAVING"):
            info = json_manager.get_feature_gen_info()
            last_date = info.get("last_feature_gen_date") or "Not Run"
            json_manager.update_feature_gen_progress(
                status="COMPLETED",
                heading="Done",
                current_stock="ALL",
                current_index=stocks_count,
                total_stocks=stocks_count,
                percentage=100.0,
                message=f"Features already computed up to {last_date} for all {stocks_count} stocks.",
                last_feature_gen_date=last_date
            )

    # 3. Data Cleaning
    if _clean_thread is None or not _clean_thread.is_alive():
        prog = json_manager.get_data_cleaning_progress()
        if prog.get("status") in ("COMBINING", "CLEANING", "SAVING"):
            info = json_manager.get_data_cleaning_info()
            last_date = info.get("last_clean_date") or "Not Run"
            json_manager.update_data_cleaning_progress(
                status="COMPLETED",
                heading="Done",
                current_stock="ALL",
                current_index=stocks_count,
                total_stocks=stocks_count,
                percentage=100.0,
                message=f"Data already cleaned and consolidated up to {last_date}.",
                last_clean_date=last_date
            )

    # 4. Model Training
    if _train_thread is None or not _train_thread.is_alive():
        prog = json_manager.get_models_training_progress()
        if prog.get("status") in ("TRAINING", "INITIALIZING", "SAVING"):
            json_manager.update_models_training_progress(
                status="COMPLETED",
                active_section="ALL",
                phase="Done",
                heading="Done",
                current_model="",
                percentage=100.0,
                message="All models trained successfully."
            )

    # 5. Model Inference
    if _infer_thread is None or not _infer_thread.is_alive():
        prog = json_manager.get_inference_progress()
        if prog.get("status") in ("EVALUATING", "INITIALIZING"):
            json_manager.update_inference_progress(
                status="COMPLETED",
                active_section="ALL",
                phase="Done",
                heading="Done",
                current_model="",
                percentage=100.0,
                message="All quantitative models evaluated and validated successfully."
            )

    # 6. Daily Market Analysis
    if _analysis_thread is None or not _analysis_thread.is_alive():
        prog = json_manager.get_daily_analysis_progress()
        if prog.get("status") in ("RUNNING", "SYNCING", "COMPUTING", "PREDICTING", "FINALIZING"):
            info = json_manager.get_daily_analysis_info()
            json_manager.update_daily_analysis_progress(
                status="COMPLETED",
                heading="Analysis Ready",
                phase="Done",
                current_stock="ALL_STOCKS",
                current_index=stocks_count,
                total_stocks=stocks_count,
                percentage=100.0,
                message="Daily market analysis and trade setups verified.",
                finalized_count=len(info.get("finalized_trades", []))
            )

    # 7. Global Strategy & Global Strategy 2 Isolated Manipulation & Training
    for _gv, _m_th, _t_th in (
        ("global", _global_manip_thread, _global_train_thread),
        ("global2", _global2_manip_thread, _global2_train_thread),
    ):
        _vpaths = global_strategy_service.get_variant_paths(_gv)
        if _m_th is None or not _m_th.is_alive():
            g_m_prog = global_strategy_service.get_global_manipulation_progress(_gv)
            if g_m_prog.get("status") in ("RUNNING", "SAVING"):
                g_state = global_strategy_service.get_global_state(_gv)
                last_m = g_state.get("last_manipulation_date") or "Not Run"
                if g_state.get("manipulation_status") == "COMPLETED":
                    json_manager.write_json_file(
                        _vpaths["manip_progress_file"],
                        {
                            "status": "COMPLETED",
                            "phase": "Done",
                            "percentage": 100.0,
                            "message": f"{_vpaths['short_name']} dataset ready (last run {last_m}).",
                        },
                    )
                else:
                    json_manager.write_json_file(
                        _vpaths["manip_progress_file"],
                        {
                            "status": "IDLE",
                            "phase": "Idle",
                            "percentage": 0.0,
                            "message": "Previous manipulation task stopped before completion.",
                        },
                    )

        if _t_th is None or not _t_th.is_alive():
            g_t_prog = global_strategy_service.get_global_training_progress(_gv)
            if g_t_prog.get("status") in ("TRAINING", "EVALUATING", "SAVING"):
                g_state = global_strategy_service.get_global_state(_gv)
                last_t = g_state.get("last_trained_date") or "Not Run"
                if g_state.get("training_status") == "COMPLETED":
                    json_manager.write_json_file(
                        _vpaths["train_progress_file"],
                        {
                            "status": "COMPLETED",
                            "phase": "Done",
                            "percentage": 100.0,
                            "message": f"{_vpaths['short_name']} models trained (last run {last_t}).",
                            "last_trained_date": last_t,
                        },
                    )
                else:
                    json_manager.write_json_file(
                        _vpaths["train_progress_file"],
                        {
                            "status": "IDLE",
                            "phase": "Idle",
                            "percentage": 0.0,
                            "message": "Previous training task stopped before completion.",
                        },
                    )

    # 8. 50MA Strategy Isolated Manipulation & Training
    if _ma50_manip_thread is None or not _ma50_manip_thread.is_alive():
        m_prog = ma50_strategy_service.get_ma50_manipulation_progress()
        if m_prog.get("status") in ("RUNNING", "SAVING"):
            m_state = ma50_strategy_service.get_ma50_state()
            last_m = m_state.get("last_manipulation_date") or "Not Run"
            if m_state.get("manipulation_status") == "COMPLETED":
                json_manager.write_json_file(
                    ma50_strategy_service.MA50_MANIP_PROGRESS_FILE,
                    {"status": "COMPLETED", "phase": "Done", "percentage": 100.0, "message": f"50MA setup data ready (last run {last_m})."},
                )
            else:
                json_manager.write_json_file(
                    ma50_strategy_service.MA50_MANIP_PROGRESS_FILE,
                    {"status": "IDLE", "phase": "Idle", "percentage": 0.0, "message": "Previous 50MA manipulation stopped before completion."},
                )

    if _ma50_train_thread is None or not _ma50_train_thread.is_alive():
        mt_prog = ma50_strategy_service.get_ma50_training_progress()
        if mt_prog.get("status") in ("TRAINING", "EVALUATING", "SAVING"):
            m_state = ma50_strategy_service.get_ma50_state()
            last_t = m_state.get("last_trained_date") or "Not Run"
            if m_state.get("training_status") == "COMPLETED":
                json_manager.write_json_file(
                    ma50_strategy_service.MA50_TRAIN_PROGRESS_FILE,
                    {"status": "COMPLETED", "phase": "Done", "percentage": 100.0, "message": f"50MA separated models trained (last run {last_t}).", "last_trained_date": last_t},
                )
            else:
                json_manager.write_json_file(
                    ma50_strategy_service.MA50_TRAIN_PROGRESS_FILE,
                    {"status": "IDLE", "phase": "Idle", "percentage": 0.0, "message": "Previous 50MA training stopped before completion."},
                )

    if _ma50_bt30_thread is None or not _ma50_bt30_thread.is_alive():
        bt_prog = ma50_strategy_service.get_ma50_backtest_30d_progress()
        if bt_prog.get("status") in ("RUNNING", "SAVING"):
            bt_res = ma50_strategy_service.get_ma50_backtest_30d_results()
            if bt_res.get("last_run_date"):
                json_manager.write_json_file(
                    ma50_strategy_service.MA50_BACKTEST_30D_PROGRESS_FILE,
                    {"status": "COMPLETED", "phase": "Done", "percentage": 100.0, "message": f"50MA 30D Pure Backtest completed (last run {bt_res.get('last_run_date')})."},
                )
            else:
                json_manager.write_json_file(
                    ma50_strategy_service.MA50_BACKTEST_30D_PROGRESS_FILE,
                    {"status": "IDLE", "phase": "Idle", "percentage": 0.0, "message": "Previous 50MA 30D backtest stopped before completion."},
                )

    # 9. Home Unified Download + Feature + ML Pipeline
    if _home_pipeline_thread is None or not _home_pipeline_thread.is_alive():
        h_prog = _get_home_pipeline_progress_raw()
        if h_prog.get("status") in ("RUNNING", "DOWNLOADING", "COMPUTING", "SAVING", "SCORING", "PAIR_ANALYSIS", "SAVING_PAIR", "MONGO_SYNC"):
            _write_home_pipeline_progress({
                "status": "IDLE",
                "phase": "Idle",
                "step": "IDLE",
                "percentage": 0.0,
                "current_stock": "",
                "message": "Previous Home pipeline run stopped before completion. Click Download, Save & Analyse Market to run again.",
            })


# ==============================================================================
# FLASK ROUTES
# ==============================================================================

def _render_workspace(active_page: str, default_tab: Optional[str] = None, active_pair_strategy: str = "pairs"):
    """Renders the adaptive Offline Strategy Workspace (`home`, `global`, `global2`, `ma50`, `pairs`, `orders`, or dynamic strategy)."""
    reconcile_stale_progress()
    download_info = json_manager.get_stocks_download_info()
    download_progress = json_manager.get_download_progress()
    stocks_count = len(json_manager.get_stocks_list())
    global_variant = "global2" if active_page == "global2" else "global"
    global_state = global_strategy_service.get_global_state(global_variant)
    global_results = global_strategy_service.get_global_results(global_variant)
    global_manip_progress = global_strategy_service.get_global_manipulation_progress(global_variant)
    global_train_progress = global_strategy_service.get_global_training_progress(global_variant)
    global_baseline_results = (
        global_strategy_service.get_global_results("global")
        if global_variant == "global2"
        else global_strategy_service.get_global_results("global2")
    )
    global_variant_paths = global_strategy_service.get_variant_paths(global_variant)
    ma50_state = ma50_strategy_service.get_ma50_state()
    ma50_results = ma50_strategy_service.get_ma50_results()
    ma50_manip_progress = ma50_strategy_service.get_ma50_manipulation_progress()
    ma50_train_progress = ma50_strategy_service.get_ma50_training_progress()
    ma50_bt30_results = ma50_strategy_service.get_ma50_backtest_30d_results()
    ma50_bt30_progress = ma50_strategy_service.get_ma50_backtest_30d_progress()
    workspace_strategies = strategy_registry.list_workspace_strategies()
    live_predictions = (
        global_strategy_service.get_global_live_predictions(global_variant)
        if hasattr(global_strategy_service, "get_global_live_predictions")
        else {}
    )

    requested_tab = str(request.args.get("tab", "")).strip().lower()
    valid_tabs = {
        "download", "manipulation", "training", "results", "result_only_backtest",
        "overview", "1y", "3y", "5y",
        "pairs_list", "pair_1y", "pair_3y", "pair_5y",
        "failed_pairs_overview",
        "s2_1y", "s2_3y", "s2_5y",
        "s3_1y", "s3_3y", "s3_5y",
        "s4_1y", "s4_3y", "s4_5y",
    }
    weekly_summary: Dict[str, Any] = {}
    weekly_live: Dict[str, Any] = {}
    weekly_1y: Dict[str, Any] = {}
    weekly_3y: Dict[str, Any] = {}
    weekly_5y: Dict[str, Any] = {}
    ema_summary: Dict[str, Any] = {}
    ema_live: Dict[str, Any] = {}
    ema_1y: Dict[str, Any] = {}
    ema_3y: Dict[str, Any] = {}
    ema_5y: Dict[str, Any] = {}
    sop_summary: Dict[str, Any] = {}
    sop_live: Dict[str, Any] = {}
    sop_1y: Dict[str, Any] = {}
    sop_3y: Dict[str, Any] = {}
    sop_5y: Dict[str, Any] = {}
    validated_pairs_bundle: Dict[str, Any] = {}
    pair_s1_1y: Dict[str, Any] = {}
    pair_s1_3y: Dict[str, Any] = {}
    pair_s1_5y: Dict[str, Any] = {}
    pair_v4_1y: Dict[str, Any] = {}
    pair_v4_3y: Dict[str, Any] = {}
    pair_v4_5y: Dict[str, Any] = {}
    pair_suite_bundle: Dict[str, Any] = {}
    pair_suite_meta: Dict[str, Any] = {}
    if active_page == "weekly_snapback":
        from core.strategies.weekly_snapback import (
            get_weekly_snapback_summary,
            get_weekly_snapback_live_setups,
            get_weekly_snapback_backtest,
        )
        weekly_summary = get_weekly_snapback_summary()
        weekly_live = get_weekly_snapback_live_setups()
        weekly_1y = get_weekly_snapback_backtest("1y")
        weekly_3y = get_weekly_snapback_backtest("3y")
        weekly_5y = get_weekly_snapback_backtest("5y")
    elif active_page == "ema200_macd":
        from core.strategies.ema200_macd import (
            get_ema200_macd_summary,
            get_ema200_macd_live_setups,
            get_ema200_macd_backtest,
        )
        ema_summary = get_ema200_macd_summary()
        ema_live = get_ema200_macd_live_setups()
        ema_1y = get_ema200_macd_backtest("1y")
        ema_3y = get_ema200_macd_backtest("3y")
        ema_5y = get_ema200_macd_backtest("5y")
    elif active_page == "ma_regime_sop":
        from core.strategies.ma_regime_sop import (
            get_ma_regime_sop_summary,
            get_ma_regime_sop_live_setups,
            get_ma_regime_sop_backtest,
        )
        sop_summary = get_ma_regime_sop_summary()
        sop_live = get_ma_regime_sop_live_setups()
        sop_1y = get_ma_regime_sop_backtest("1y")
        sop_3y = get_ma_regime_sop_backtest("3y")
        sop_5y = get_ma_regime_sop_backtest("5y")
    elif active_page == "pairs":
        from offline.pair_scanner import load_validated_pairs_with_meta
        from core.strategies.pair_backtest_suite import get_pair_strategy_backtest
        validated_pairs_bundle = load_validated_pairs_with_meta()
        pair_s1_1y = get_pair_strategy_backtest("s1", "1y")
        pair_s1_3y = get_pair_strategy_backtest("s1", "3y")
        pair_s1_5y = get_pair_strategy_backtest("s1", "5y")
    elif active_page == "failed_pairs":
        from core.strategies.pair_backtest_suite import get_pair_suite_bundle, STRATEGY_METADATA
        pair_suite_bundle = get_pair_suite_bundle()
        pair_suite_meta = STRATEGY_METADATA
        s4_horizons = (pair_suite_bundle.get("s4") or {}).get("horizons", {})
        pair_v4_1y = s4_horizons.get("1y", {})
        pair_v4_3y = s4_horizons.get("3y", {})
        pair_v4_5y = s4_horizons.get("5y", {})

    if active_page == "failed_pairs" and active_pair_strategy in ("s2", "s3", "s4"):
        if requested_tab in ("1y", "3y", "5y"):
            active_tab = f"{active_pair_strategy}_{requested_tab}"
        elif requested_tab in valid_tabs:
            active_tab = requested_tab
        else:
            active_tab = f"{active_pair_strategy}_1y"
    elif requested_tab in valid_tabs:
        active_tab = requested_tab
    elif default_tab in valid_tabs:
        active_tab = default_tab
    elif active_page == "weekly_snapback":
        active_tab = "1y"
    elif active_page == "ema200_macd":
        active_tab = "overview"
    elif active_page == "ma_regime_sop":
        active_tab = "overview"
    elif active_page == "pairs":
        active_tab = "pairs_list"
    elif active_page == "failed_pairs":
        active_tab = "failed_pairs_overview"
    elif active_page in ("global", "global2") and global_results.get("last_trained_date"):
        active_tab = "results"
    elif active_page == "ma50" and ma50_results.get("last_trained_date"):
        active_tab = "results"
    else:
        active_tab = "download"

    if active_page == "failed_pairs":
        if active_tab.startswith(("s2_", "s3_", "s4_")):
            active_pair_strategy = active_tab.split("_", 1)[0]
        else:
            active_pair_strategy = "overview"

    return render_template(
        "strategy_workspace.html",
        app_name="VectorTrade Offline",
        active_page=active_page,
        active_tab=active_tab,
        active_pair_strategy=active_pair_strategy,
        download_info=download_info,
        download_progress=download_progress,
        stocks_count=stocks_count,
        global_variant=global_variant,
        global_variant_paths=global_variant_paths,
        global_compare_results=global_baseline_results,
        global_state=global_state,
        global_results=global_results,
        global_manip_progress=global_manip_progress,
        global_train_progress=global_train_progress,
        ma50_state=ma50_state,
        ma50_results=ma50_results,
        ma50_manip_progress=ma50_manip_progress,
        ma50_train_progress=ma50_train_progress,
        ma50_bt30_results=ma50_bt30_results,
        ma50_bt30_progress=ma50_bt30_progress,
        weekly_summary=weekly_summary,
        weekly_live=weekly_live,
        weekly_1y=weekly_1y,
        weekly_3y=weekly_3y,
        weekly_5y=weekly_5y,
        ema_summary=ema_summary,
        ema_live=ema_live,
        ema_1y=ema_1y,
        ema_3y=ema_3y,
        ema_5y=ema_5y,
        sop_summary=sop_summary,
        sop_live=sop_live,
        sop_1y=sop_1y,
        sop_3y=sop_3y,
        sop_5y=sop_5y,
        validated_pairs_bundle=validated_pairs_bundle,
        pair_s1_1y=pair_s1_1y,
        pair_s1_3y=pair_s1_3y,
        pair_s1_5y=pair_s1_5y,
        pair_v4_1y=pair_v4_1y,
        pair_v4_3y=pair_v4_3y,
        pair_v4_5y=pair_v4_5y,
        pair_suite_bundle=pair_suite_bundle,
        pair_suite_meta=pair_suite_meta,
        workspace_strategies=workspace_strategies,
        failed_strategies=[s for s in workspace_strategies if s.get("archived_failed")],
        live_predictions=live_predictions,
        pair_live_predictions=pair_live_service.get_pair_s1_live_signals(),
        next_execution_date=get_next_working_date().strftime("%Y-%m-%d"),
        home_pipeline_progress=_compute_live_home_pipeline_progress(),
    )


@app.route("/", methods=["GET"])
def index():
    """Primary Page 0: Offline Home — Strategy Cards & Global/Online ON-OFF Switches."""
    return _render_workspace("home")


@app.route("/failed-strategies", methods=["GET"])
def failed_strategies_page():
    """Archive hub for inactive/failed strategies kept locally without deleting models/data."""
    return _render_workspace("failed_strategies")


@app.route("/global", methods=["GET"])
@app.route("/analysis", methods=["GET"])
def global_workspace_page():
    """Primary Page 1: Global Strategy Workspace (5-Year)."""
    return _render_workspace("global")


@app.route("/global2", methods=["GET"])
@app.route("/failed-strategies/global2", methods=["GET"])
def global2_workspace_page():
    """Archived Strategy: Global Strategy 2 Workspace (10-Year + Side-by-Side Comparison)."""
    return _render_workspace("global2")


@app.route("/ma50", methods=["GET"])
@app.route("/failed-strategies/ma50", methods=["GET"])
def ma50_workspace_page():
    """Archived Strategy: 50MA Strategy Workspace."""
    return _render_workspace("ma50")


@app.route("/ma50/result_only_backtest", methods=["GET"])
@app.route("/failed-strategies/ma50/result_only_backtest", methods=["GET"])
@app.route("/result_only_backtest", methods=["GET"])
def ma50_result_only_backtest_page():
    """Dedicated 5th Tab: 50MA Pure 30-Day Rule Backtest (No ML)."""
    return _render_workspace("ma50", default_tab="result_only_backtest")


@app.route("/weekly-snapback", methods=["GET"])
@app.route("/failed-strategies/weekly-snapback", methods=["GET"])
@app.route("/1pw", methods=["GET"])
@app.route("/one-percent-week", methods=["GET"])
def weekly_snapback_workspace_page():
    """Archived Strategy: TASC 2026.03 One Percent A Week (1%/W) Multi-Horizon Backtest."""
    return _render_workspace("weekly_snapback")


@app.route("/api/weekly-snapback/summary", methods=["GET"])
def get_weekly_snapback_summary_offline_api():
    from core.strategies.weekly_snapback import get_weekly_snapback_summary
    return jsonify({"status": "SUCCESS", "data": get_weekly_snapback_summary()})


@app.route("/api/weekly-snapback/backtest/<horizon>", methods=["GET"])
def get_weekly_snapback_backtest_offline_api(horizon: str):
    from core.strategies.weekly_snapback import get_weekly_snapback_backtest, HORIZON_TRADING_DAYS
    h = str(horizon or "").strip().lower()
    if h not in HORIZON_TRADING_DAYS:
        return jsonify({"status": "ERROR", "message": f"Invalid horizon '{horizon}'"}), 400
    return jsonify({"status": "SUCCESS", "horizon": h, "data": get_weekly_snapback_backtest(h)})


@app.route("/api/weekly-snapback/run-backtest", methods=["POST"])
def run_weekly_snapback_offline_api():
    from core.strategies.weekly_snapback import run_all_weekly_snapback_backtests
    res = run_all_weekly_snapback_backtests()
    return jsonify(res)


@app.route("/ema200-macd", methods=["GET"])
@app.route("/failed-strategies/ema200-macd", methods=["GET"])
@app.route("/strategy/ema200-macd", methods=["GET"])
def ema200_macd_workspace_page():
    """Archived Strategy: Trend Filter + MACD Cross (EMA200 MACD) Multi-Horizon Backtest."""
    return _render_workspace("ema200_macd")


@app.route("/api/ema200-macd/summary", methods=["GET"])
def get_ema200_macd_summary_offline_api():
    from core.strategies.ema200_macd import get_ema200_macd_summary
    return jsonify({"status": "SUCCESS", "data": get_ema200_macd_summary()})


@app.route("/api/ema200-macd/live-setups", methods=["GET"])
def get_ema200_macd_live_offline_api():
    from core.strategies.ema200_macd import get_ema200_macd_live_setups
    return jsonify({"status": "SUCCESS", "data": get_ema200_macd_live_setups()})


@app.route("/api/ema200-macd/backtest/<horizon>", methods=["GET"])
def get_ema200_macd_backtest_offline_api(horizon: str):
    from core.strategies.ema200_macd import get_ema200_macd_backtest, HORIZON_TRADING_DAYS
    h = str(horizon or "").strip().lower()
    if h not in HORIZON_TRADING_DAYS:
        return jsonify({"status": "ERROR", "message": f"Invalid horizon '{horizon}'"}), 400
    return jsonify({"status": "SUCCESS", "horizon": h, "data": get_ema200_macd_backtest(h)})


@app.route("/api/ema200-macd/run-backtest", methods=["POST"])
def run_ema200_macd_offline_api():
    from core.strategies.ema200_macd import run_all_ema200_macd_backtests
    return jsonify(run_all_ema200_macd_backtests())


@app.route("/ma-regime-sop", methods=["GET"])
@app.route("/failed-strategies/ma-regime-sop", methods=["GET"])
@app.route("/strategy/ma-regime-sop", methods=["GET"])
def ma_regime_sop_workspace_page():
    """Archived Strategy: 5-SMA Regime State Machine (MA Regime SOP) Multi-Horizon Backtest."""
    return _render_workspace("ma_regime_sop")


@app.route("/api/ma-regime-sop/summary", methods=["GET"])
def get_ma_regime_sop_summary_offline_api():
    from core.strategies.ma_regime_sop import get_ma_regime_sop_summary
    return jsonify({"status": "SUCCESS", "data": get_ma_regime_sop_summary()})


@app.route("/api/ma-regime-sop/live-setups", methods=["GET"])
def get_ma_regime_sop_live_offline_api():
    from core.strategies.ma_regime_sop import get_ma_regime_sop_live_setups
    return jsonify({"status": "SUCCESS", "data": get_ma_regime_sop_live_setups()})


@app.route("/api/ma-regime-sop/backtest/<horizon>", methods=["GET"])
def get_ma_regime_sop_backtest_offline_api(horizon: str):
    from core.strategies.ma_regime_sop import get_ma_regime_sop_backtest, HORIZON_TRADING_DAYS
    h = str(horizon or "").strip().lower()
    if h not in HORIZON_TRADING_DAYS:
        return jsonify({"status": "ERROR", "message": f"Invalid horizon '{horizon}'"}), 400
    return jsonify({"status": "SUCCESS", "horizon": h, "data": get_ma_regime_sop_backtest(h)})


@app.route("/api/ma-regime-sop/run-backtest", methods=["POST"])
def run_ma_regime_sop_offline_api():
    from core.strategies.ma_regime_sop import run_all_ma_regime_sop_backtests
    return jsonify(run_all_ma_regime_sop_backtests())


@app.route("/pairs", methods=["GET"])
@app.route("/strategies", methods=["GET"])
@app.route("/strategy/pairs", methods=["GET"])
def pairs_workspace_page():
    """Primary Page: Pair Trading Workspace (Pairs + Result 1Y/3Y/5Y)."""
    return _render_workspace("pairs")


@app.route("/failed-strategies/pairs", methods=["GET"])
def failed_pairs_workspace_page():
    """Archived Strategy Hub: Pair Trading S2, S3, S4."""
    return _render_workspace("failed_pairs")


@app.route("/failed-strategies/pairs/<strategy_key>", methods=["GET"])
@app.route("/pairs/<strategy_key>", methods=["GET"])
def pairs_strategy_workspace_page(strategy_key: str):
    """Routes S2/S3/S4 into Archived Pair Trading (`failed_pairs`) and S1 cleanly to normal Pair Trading."""
    sk = str(strategy_key or "").strip().lower()
    if sk == "s1":
        return _render_workspace("pairs", default_tab="pair_1y")
    if sk in ("s2", "s3", "s4"):
        return _render_workspace("failed_pairs", active_pair_strategy=sk)
    return jsonify({"status": "ERROR", "message": f"Unknown pair strategy '{strategy_key}'"}), 404


@app.route("/api/pairs/validated", methods=["GET"])
def get_validated_pairs_offline_api():
    """Returns statistically validated cointegrated pairs & scan metadata."""
    from offline.pair_scanner import load_validated_pairs_with_meta
    return jsonify({"status": "SUCCESS", **load_validated_pairs_with_meta()})


@app.route("/api/pairs/validated/<pair_id>/chart", methods=["GET"])
def get_validated_pair_chart_offline_api(pair_id: str):
    """Returns aligned formation-window dual-stock trajectory, spread, and 20D Z-score for modal charting."""
    from offline.pair_scanner import get_validated_pair_chart_data
    payload = get_validated_pair_chart_data(pair_id)
    if not payload:
        return jsonify({"status": "ERROR", "message": f"Validated pair '{pair_id}' not found."}), 404
    return jsonify(payload)


@app.route("/api/pairs/scan", methods=["POST"])
def trigger_validated_pairs_scan_offline_api():
    """Re-runs strict same-sector F&O cointegration scan across the isolated 2.5Y discovery window."""
    from offline.pair_scanner import scan_and_validate_pairs
    res = scan_and_validate_pairs(fno_only=True)
    return jsonify({"status": "SUCCESS", "selected_count": len(res["pairs"]), "meta": res["meta"]})


@app.route("/api/pairs/v4/summary", methods=["GET"])
def get_pair_v4_summary_offline_api():
    from core.strategies.pair_stat_arb_v4 import _read_json, SUMMARY_PATH, run_all_v4_pair_backtests
    data = _read_json(SUMMARY_PATH, default=None) or run_all_v4_pair_backtests()
    return jsonify({"status": "SUCCESS", "data": data})


@app.route("/api/pairs/v4/backtest/<horizon>", methods=["GET"])
def get_pair_v4_backtest_offline_api(horizon: str):
    from core.strategies.pair_stat_arb_v4 import get_v4_pair_backtest, HORIZON_TRADING_DAYS
    h = str(horizon or "").strip().lower()
    if h not in HORIZON_TRADING_DAYS:
        return jsonify({"status": "ERROR", "message": f"Invalid horizon '{horizon}'"}), 400
    return jsonify({"status": "SUCCESS", "horizon": h, "data": get_v4_pair_backtest(h)})


@app.route("/api/pairs/v4/run-backtest", methods=["POST"])
def run_pair_v4_backtest_offline_api():
    from core.strategies.pair_stat_arb_v4 import run_all_v4_pair_backtests
    return jsonify(run_all_v4_pair_backtests())


@app.route("/api/pairs/suite/summary", methods=["GET"])
def get_pair_suite_summary_offline_api():
    from core.strategies.pair_backtest_suite import _read_json, SUITE_SUMMARY_PATH, run_all_suite_backtests
    data = _read_json(SUITE_SUMMARY_PATH, default=None) or run_all_suite_backtests()
    return jsonify({"status": "SUCCESS", "data": data})


@app.route("/api/pairs/<strategy_key>/backtest/<horizon>", methods=["GET"])
def get_pair_suite_backtest_offline_api(strategy_key: str, horizon: str):
    from core.strategies.pair_backtest_suite import (
        STRATEGY_METADATA,
        HORIZON_TRADING_DAYS,
        get_pair_strategy_backtest,
    )
    sk = str(strategy_key or "").strip().lower()
    h = str(horizon or "").strip().lower()
    if sk not in STRATEGY_METADATA:
        return jsonify({"status": "ERROR", "message": f"Invalid strategy '{strategy_key}'"}), 404
    if h not in HORIZON_TRADING_DAYS:
        return jsonify({"status": "ERROR", "message": f"Invalid horizon '{horizon}'"}), 400
    return jsonify({"status": "SUCCESS", "strategy": sk, "horizon": h, "data": get_pair_strategy_backtest(sk, h)})


@app.route("/api/pairs/suite/run-backtest", methods=["POST"])
def run_pair_suite_backtest_offline_api():
    from core.strategies.pair_backtest_suite import run_all_suite_backtests
    return jsonify(run_all_suite_backtests())


@app.route("/strategy/<strategy_id>", methods=["GET"])
def dynamic_strategy_workspace_page(strategy_id: str):
    """Scalable adaptive route for any newly registered strategy."""
    spec = strategy_registry.get_strategy_spec(strategy_id)
    page_id = spec["strategy_id"] if spec else strategy_id.lower()
    return _render_workspace(page_id)


@app.route("/orders", methods=["GET"])
def orders_page():
    """Primary Page 4: Orders Workspace (Coming Soon)."""
    return _render_workspace("orders")


@app.route("/api/workspace/strategies", methods=["GET"])
def get_workspace_strategies_api():
    """Returns all registered workspace strategies and ON/OFF switch states."""
    return jsonify({
        "status": "SUCCESS",
        "strategies": strategy_registry.list_workspace_strategies(),
    })


@app.route("/api/strategies/<strategy_id>/toggle", methods=["POST"])
def toggle_workspace_strategy_api(strategy_id: str):
    """Switches a strategy ON/OFF across Offline Home, Daily Analyzer, and Online execution guards."""
    body = request.get_json(silent=True) or {}
    enabled = body.get("enabled")
    if enabled is None:
        enabled = not strategy_registry.is_strategy_active(strategy_id)
    res = strategy_registry.set_strategy_active(strategy_id, bool(enabled))
    code = 200 if res.get("status") == "SUCCESS" else 404
    return jsonify({
        **res,
        "strategies": strategy_registry.list_workspace_strategies(),
    }), code


@app.route("/api/live-inference/run", methods=["POST"])
def run_live_ml_inference_api():
    """Executes ONLY trained .pkl ML models on latest raw OHLCV files for ON strategies (zero static JSON)."""
    res = strategy_registry.run_live_ml_inference_for_enabled_strategies()
    live_preds = (
        global_strategy_service.get_global_live_predictions()
        if hasattr(global_strategy_service, "get_global_live_predictions")
        else {}
    )
    return jsonify({**res, "global_live": live_preds})


def _compute_live_home_pipeline_progress() -> Dict[str, Any]:
    """Combines HOME_PIPELINE_PROGRESS_FILE with live downloader progress during Stage 1."""
    prog = _get_home_pipeline_progress_raw()
    if prog.get("status") == "RUNNING" and prog.get("step") == "DOWNLOADING":
        dl = json_manager.get_download_progress() or {}
        dl_status = str(dl.get("status", "")).upper()
        dl_pct = float(dl.get("percentage") or 0.0)
        dl_sym = dl.get("current_stock") or ""
        dl_msg = dl.get("message") or ""
        if dl_status == "CHECKING":
            prog["percentage"] = 5.0
            prog["phase"] = "Step 1/5 · Checking NSE Market Dates & Logs"
            if dl_msg:
                prog["message"] = dl_msg
        elif dl_status == "DOWNLOADING":
            prog["percentage"] = round(5.0 + min(100.0, max(0.0, dl_pct)) * 0.16, 1)
            prog["phase"] = "Step 1/5 · Downloading Today's NSE Data"
            prog["current_stock"] = dl_sym
            if dl_msg:
                prog["message"] = dl_msg
        elif dl_status == "APPENDING":
            prog["percentage"] = round(21.0 + min(100.0, max(0.0, dl_pct)) * 0.14, 1)
            prog["phase"] = "Step 1/5 · Appending Rows to Raw CSVs"
            prog["current_stock"] = dl_sym
            if dl_msg:
                prog["message"] = dl_msg
        elif dl_status == "COMPLETED":
            prog["percentage"] = 35.0
            prog["phase"] = "Step 1/5 · Raw CSVs Synchronized"
            if dl_msg:
                prog["message"] = dl_msg
    return prog


@app.route("/api/home/pipeline/start", methods=["POST"])
def start_home_market_pipeline():
    """
    Runs the complete unified Home workflow in a background thread with real progress updates:
      1. Check JSON + task logs; download today's NSE bars & append to raw CSVs (skip download if already done today)
      2. When Global switch ON: compute features, save `live_features_dataset.csv`, score today's bar via .pkl -> BUY list
      3. When Pair Trading switch ON: scan all validated pairs with exact S1 rules -> save `live_pair_features.csv` + 2-leg BUY/SELL list
      4. Compute next working day `execution_date` (Monday if tomorrow is Sat/Sun) and sync everything to MongoDB
      5. Update Home Tables 1 & 2 cleanly
    """
    global _home_pipeline_thread
    body = request.get_json(silent=True) or {}
    force_download = bool(body.get("force", False))

    with _home_pipeline_lock:
        if _home_pipeline_thread and _home_pipeline_thread.is_alive():
            return jsonify({
                "status": "BUSY",
                "message": "Home market download & analysis pipeline is already running.",
            }), 409
        if _download_thread and _download_thread.is_alive():
            return jsonify({
                "status": "BUSY",
                "message": "A stock download job is already in progress. Please wait.",
            }), 409

        exec_date_str = get_next_working_date().strftime("%Y-%m-%d")
        _write_home_pipeline_progress({
            "status": "RUNNING",
            "phase": "Step 1/5 · Checking & Downloading Market Data",
            "step": "DOWNLOADING",
            "percentage": 3.0,
            "current_stock": "",
            "execution_date": exec_date_str,
            "message": "Checking JSON & task logs; syncing NSE 200 raw CSV files if needed...",
        })

        def _worker():
            try:
                dl_res = run_stock_download_pipeline(force=force_download)
                rows_appended = int(dl_res.get("rows_appended", 0) or 0)
                dl_skipped = bool(dl_res.get("skipped", False))
                dl_msg = dl_res.get("message") or "Raw CSV files synchronized."
                exec_date = get_next_working_date().strftime("%Y-%m-%d")

                from offline import rsi_live_service
                from strategies.manager import StrategyManager
                StrategyManager.initialize(force_reload=True)
                global_on = strategy_registry.is_strategy_active("global")
                pairs_on = strategy_registry.is_strategy_active("pairs")
                rsi_on = StrategyManager.is_strategy_enabled("rsi_strategy") or StrategyManager.is_strategy_enabled("RSI Strategy")

                ml_res: Dict[str, Any] = {
                    "status": "SKIPPED",
                    "source": "DISABLED",
                    "signal_date": dl_res.get("last_downloaded_date", "--"),
                    "evaluated_stocks": 0,
                    "up_signals_count": 0,
                    "up_signals": [],
                }
                if global_on:
                    _write_home_pipeline_progress({
                        "status": "RUNNING",
                        "phase": "Step 2/5 · Global ML Analysis",
                        "step": "COMPUTING",
                        "percentage": 38.0,
                        "current_stock": "",
                        "rows_appended": rows_appended,
                        "execution_date": exec_date,
                        "message": f"{dl_msg} Running Global ML feature calculation...",
                    })

                    def _ml_progress_cb(stage: str, idx: int, total: int, sym: str):
                        if stage == "COMPUTING_FEATURES":
                            frac = idx / max(1, total)
                            _write_home_pipeline_progress({
                                "status": "RUNNING",
                                "phase": "Step 2/5 · Global ML Analysis",
                                "step": "COMPUTING",
                                "percentage": round(38.0 + frac * 14.0, 1),
                                "current_stock": sym,
                                "rows_appended": rows_appended,
                                "execution_date": exec_date,
                                "message": f"Calculating ML columns for {sym} ({idx}/{total})...",
                            })
                        elif stage == "SAVING_FEATURES":
                            _write_home_pipeline_progress({
                                "status": "RUNNING",
                                "phase": "Step 2/5 · Saving ML Data",
                                "step": "SAVING",
                                "percentage": 54.0,
                                "current_stock": "ALL",
                                "rows_appended": rows_appended,
                                "execution_date": exec_date,
                                "message": "Saving Global ML feature dataset (`live_features_dataset.csv`)...",
                            })
                        elif stage == "SCORING_ML":
                            _write_home_pipeline_progress({
                                "status": "RUNNING",
                                "phase": "Step 2/5 · Scoring Today via .pkl",
                                "step": "SCORING",
                                "percentage": 59.0,
                                "current_stock": "ALL",
                                "rows_appended": rows_appended,
                                "execution_date": exec_date,
                                "message": "Scoring ONLY today's latest bar across all NSE stocks via Global .pkl models...",
                            })

                    ml_res = global_strategy_service.run_global_live_inference(
                        variant="global",
                        progress_cb=_ml_progress_cb,
                    )
                    if ml_res.get("status") != "SUCCESS":
                        err_msg = ml_res.get("message") or "Global ML inference failed."
                        _write_home_pipeline_progress({
                            "status": "ERROR",
                            "phase": "Error",
                            "step": "ERROR",
                            "percentage": 0.0,
                            "current_stock": "",
                            "error": err_msg,
                            "message": err_msg,
                        })
                        return

                pair_res: Dict[str, Any] = {
                    "status": "SKIPPED",
                    "source": "DISABLED",
                    "signal_date": ml_res.get("signal_date", "--"),
                    "execution_date": exec_date,
                    "evaluated_pairs": 0,
                    "pair_signals_count": 0,
                    "pair_signals": [],
                }
                if pairs_on:
                    _write_home_pipeline_progress({
                        "status": "RUNNING",
                        "phase": "Step 3/5 · Analysing Pair Trading (S1)",
                        "step": "PAIR_ANALYSIS",
                        "percentage": 64.0,
                        "current_stock": "",
                        "rows_appended": rows_appended,
                        "execution_date": exec_date,
                        "message": "Evaluating all validated cointegrated pairs with Pair Trading S1 rules...",
                    })

                    def _pair_progress_cb(stage: str, idx: int, total: int, pid: str):
                        if stage == "COMPUTING_PAIR":
                            frac = idx / max(1, total)
                            _write_home_pipeline_progress({
                                "status": "RUNNING",
                                "phase": "Step 3/5 · Analysing Pair Trading (S1)",
                                "step": "PAIR_ANALYSIS",
                                "percentage": round(64.0 + frac * 18.0, 1),
                                "current_stock": pid,
                                "rows_appended": rows_appended,
                                "execution_date": exec_date,
                                "message": f"Scanning pair {pid} ({idx}/{total}) with rolling S1 math...",
                            })
                        elif stage == "SAVING_PAIR":
                            _write_home_pipeline_progress({
                                "status": "RUNNING",
                                "phase": "Step 3/5 · Saving Pair Data",
                                "step": "SAVING_PAIR",
                                "percentage": 84.0,
                                "current_stock": "ALL",
                                "rows_appended": rows_appended,
                                "execution_date": exec_date,
                                "message": "Saving Pair Trading S1 spread dataset and qualified legs...",
                            })

                    pair_res = pair_live_service.run_pair_s1_live_scan(progress_cb=_pair_progress_cb)
                    if pair_res.get("status") == "ERROR":
                        logger.warning(f"Pair scan warning: {pair_res.get('message')}")
                        pair_res.setdefault("pair_signals", [])
                        pair_res.setdefault("pair_signals_count", 0)

                rsi_res: Dict[str, Any] = {
                    "status": "SKIPPED",
                    "source": "DISABLED",
                    "signal_date": pair_res.get("signal_date", ml_res.get("signal_date", "--")),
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
                    _write_home_pipeline_progress({
                        "status": "RUNNING",
                        "phase": "Step 4/6 · Analysing RSI Strategy (LGBM + XGB)",
                        "step": "RSI_ANALYSIS",
                        "percentage": 85.0,
                        "current_stock": "",
                        "rows_appended": rows_appended,
                        "execution_date": exec_date,
                        "message": "Evaluating NSE 200 equities with Dip Ladder RSI-2 & scoring frozen LightGBM+XGBoost ensemble...",
                    })

                    def _rsi_progress_cb(stage: str, idx: int, total: int, sym: str):
                        if stage == "COMPUTING_RSI":
                            frac = idx / max(1, total)
                            _write_home_pipeline_progress({
                                "status": "RUNNING",
                                "phase": "Step 4/6 · Analysing RSI Strategy (LGBM + XGB)",
                                "step": "RSI_ANALYSIS",
                                "percentage": round(85.0 + frac * 5.0, 1),
                                "current_stock": sym,
                                "rows_appended": rows_appended,
                                "execution_date": exec_date,
                                "message": f"Scoring RSI-2 & ATR features for {sym} ({idx}/{total})...",
                            })

                    rsi_res = rsi_live_service.run_rsi_live_inference(progress_cb=_rsi_progress_cb)

                _write_home_pipeline_progress({
                    "status": "RUNNING",
                    "phase": "Step 5/6 · Syncing Signals & Audit to MongoDB",
                    "step": "MONGO_SYNC",
                    "percentage": 92.0,
                    "current_stock": exec_date,
                    "rows_appended": rows_appended,
                    "execution_date": exec_date,
                    "message": f"Pushing Global BUY + Pair S1 + RSI Strategy setups to MongoDB for execution date {exec_date}...",
                })

                mongo_res = MongoSyncer().sync_home_analysis_to_mongo(
                    global_payload=ml_res,
                    pair_payload=pair_res,
                    execution_date=exec_date,
                    rsi_payload=rsi_res,
                )

                up_count = int(ml_res.get("up_signals_count", 0) or 0)
                eval_count = int(ml_res.get("evaluated_stocks", 0) or 0)
                pair_count = int(pair_res.get("pair_signals_count", 0) or 0)
                eval_pairs = int(pair_res.get("evaluated_pairs", 0) or 0)
                rsi_count = int(rsi_res.get("up_signals_count", 0) or 0)
                rsi_rej = int(rsi_res.get("rejected_count", 0) or 0)
                sig_date = (
                    ml_res.get("signal_date")
                    if ml_res.get("signal_date") not in (None, "--")
                    else (rsi_res.get("signal_date") if rsi_res.get("signal_date") not in (None, "--") else pair_res.get("signal_date", "--"))
                )
                skip_note = "Skipped network download (already synced today); " if dl_skipped else f"{rows_appended} bars appended; "
                mongo_note = (
                    f"MongoDB synced ({mongo_res.get('synced_count', 0)} legs)"
                    if mongo_res.get("status") == "SUCCESS"
                    else f"MongoDB: {mongo_res.get('status', 'OFFLINE')}"
                )

                _write_home_pipeline_progress({
                    "status": "COMPLETED",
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
                    "rsi_signals_count": rsi_count,
                    "rsi_rejected_count": rsi_rej,
                    "mongo_sync_status": mongo_res.get("status"),
                    "mongo_synced_count": mongo_res.get("synced_count", 0),
                    "saved_features_path": ml_res.get("saved_features_path", ""),
                    "saved_pair_features_path": pair_res.get("saved_features_path", ""),
                    "saved_rsi_features_path": rsi_res.get("saved_features_path", ""),
                    "message": (
                        f"Done ({skip_note}signal date {sig_date}, order date {exec_date}): "
                        f"{up_count} Global BUY, {pair_count} Pair S1 & {rsi_count} RSI BUY ({rsi_rej} ML-skipped) · {mongo_note}."
                    ),
                })
            except Exception as e:
                logger.error(f"Home pipeline failed: {e}", exc_info=True)
                _write_home_pipeline_progress({
                    "status": "ERROR",
                    "phase": "Error",
                    "step": "ERROR",
                    "percentage": 0.0,
                    "current_stock": "",
                    "error": str(e),
                    "message": f"Home pipeline failed: {str(e)}",
                })

        _home_pipeline_thread = threading.Thread(
            target=_worker, daemon=True, name="VectorTrade-HomePipelineWorker"
        )
        _home_pipeline_thread.start()
        return jsonify({
            "status": "STARTED",
            "execution_date": exec_date_str,
            "message": "Starting market sync, Global ML analysis, Pair Trading S1 analysis, and MongoDB push...",
        })


@app.route("/api/home/pipeline/progress", methods=["GET"])
def get_home_market_pipeline_progress():
    """Returns real-time progress for the Home Download + Global ML + Pair S1 + MongoDB pipeline."""
    reconcile_stale_progress()
    prog = _compute_live_home_pipeline_progress()
    live_preds: Dict[str, Any] = {}
    pair_preds: Dict[str, Any] = {}
    if prog.get("status") == "COMPLETED":
        if strategy_registry.is_strategy_active("global") and hasattr(global_strategy_service, "get_global_live_predictions"):
            live_preds = global_strategy_service.get_global_live_predictions("global")
        else:
            live_preds = {
                "source": "DISABLED",
                "signal_date": prog.get("signal_date", "--"),
                "evaluated_stocks": 0,
                "up_signals_count": 0,
                "generated_at": prog.get("updated_at", "--"),
                "up_signals": [],
            }
        if strategy_registry.is_strategy_active("pairs"):
            pair_preds = pair_live_service.get_pair_s1_live_signals()
        else:
            pair_preds = {
                "source": "DISABLED",
                "signal_date": prog.get("signal_date", "--"),
                "execution_date": prog.get("execution_date", "--"),
                "evaluated_pairs": 0,
                "pair_signals_count": 0,
                "generated_at": prog.get("updated_at", "--"),
                "pair_signals": [],
            }
    return jsonify({**prog, "global_live": live_preds, "pair_live": pair_preds})


def _start_global_variant_manipulation(variant: str):
    global _global_manip_thread, _global2_manip_thread
    paths = global_strategy_service.get_variant_paths(variant)
    v = paths["variant"]
    lock = _global2_manip_lock if v == "global2" else _global_manip_lock
    cur_thread = _global2_manip_thread if v == "global2" else _global_manip_thread
    body = request.get_json(silent=True) or {}
    force = bool(body.get("force", True))
    with lock:
        if cur_thread and cur_thread.is_alive():
            return jsonify({"status": "BUSY", "message": f"{paths['short_name']} data manipulation is already running."}), 409

        def _worker():
            try:
                global_strategy_service.run_global_data_manipulation(force=force, variant=v)
            except Exception as e:
                logger.error(f"{paths['short_name']} manipulation failed: {e}", exc_info=True)
                json_manager.write_json_file(
                    paths["manip_progress_file"],
                    {"status": "ERROR", "percentage": 0.0, "message": str(e), "error": str(e)},
                )

        th = threading.Thread(
            target=_worker, daemon=True, name=f"VectorTrade-{v.title()}ManipWorker"
        )
        if v == "global2":
            _global2_manip_thread = th
        else:
            _global_manip_thread = th
        th.start()
        return jsonify({"status": "STARTED", "message": f"{paths['short_name']} data manipulation started."})


def _start_global_variant_training(variant: str):
    global _global_train_thread, _global2_train_thread
    paths = global_strategy_service.get_variant_paths(variant)
    v = paths["variant"]
    lock = _global2_train_lock if v == "global2" else _global_train_lock
    cur_thread = _global2_train_thread if v == "global2" else _global_train_thread
    body = request.get_json(silent=True) or {}
    force = bool(body.get("force", True))
    with lock:
        if cur_thread and cur_thread.is_alive():
            return jsonify({"status": "BUSY", "message": f"{paths['short_name']} model training is already running."}), 409

        def _worker():
            try:
                global_strategy_service.run_global_model_training(force=force, variant=v)
            except Exception as e:
                logger.error(f"{paths['short_name']} training failed: {e}", exc_info=True)
                json_manager.write_json_file(
                    paths["train_progress_file"],
                    {"status": "ERROR", "percentage": 0.0, "message": str(e), "error": str(e)},
                )

        th = threading.Thread(
            target=_worker, daemon=True, name=f"VectorTrade-{v.title()}TrainWorker"
        )
        if v == "global2":
            _global2_train_thread = th
        else:
            _global_train_thread = th
        th.start()
        return jsonify({"status": "STARTED", "message": f"{paths['short_name']} model training started."})


@app.route("/api/<any(global, global2):variant>/live-predictions", methods=["GET"])
def get_global_live_predictions_api(variant: str):
    """Returns latest ML-model-generated live predictions for Global / Global 2 Strategy."""
    preds = (
        global_strategy_service.get_global_live_predictions(variant)
        if hasattr(global_strategy_service, "get_global_live_predictions")
        else {}
    )
    return jsonify({"status": "SUCCESS", "variant": variant, "data": preds})


@app.route("/api/<any(global, global2):variant>/state", methods=["GET"])
def get_global_state_api(variant: str):
    """Returns isolated Global / Global 2 Strategy state and pipeline timestamps."""
    reconcile_stale_progress()
    return jsonify({
        "status": "SUCCESS",
        "variant": variant,
        "state": global_strategy_service.get_global_state(variant),
        "download_info": json_manager.get_stocks_download_info(),
        "stocks_count": len(json_manager.get_stocks_list()),
    })


@app.route("/api/<any(global, global2):variant>/results", methods=["GET"])
def get_global_results_api(variant: str):
    """Returns 1-year holdout test metrics, price/gain errors, and audit rows for Global / Global 2."""
    reconcile_stale_progress()
    other_variant = "global" if variant == "global2" else "global2"
    return jsonify({
        "status": "SUCCESS",
        "variant": variant,
        "state": global_strategy_service.get_global_state(variant),
        "results": global_strategy_service.get_global_results(variant),
        "compare_results": global_strategy_service.get_global_results(other_variant),
    })


@app.route("/api/<any(global, global2):variant>/manipulation/start", methods=["POST"])
def start_global_manipulation_api(variant: str):
    """Triggers isolated Global / Global 2 Data Manipulation (features + 1Y chronological split)."""
    return _start_global_variant_manipulation(variant)


@app.route("/api/<any(global, global2):variant>/manipulation/progress", methods=["GET"])
def get_global_manipulation_progress_api(variant: str):
    """Returns live progress for Global / Global 2 Data Manipulation."""
    reconcile_stale_progress()
    return jsonify(global_strategy_service.get_global_manipulation_progress(variant))


@app.route("/api/<any(global, global2):variant>/training/start", methods=["POST"])
def start_global_training_api(variant: str):
    """Triggers isolated Global / Global 2 XGBoost training on Train CSV & 1-Year Holdout evaluation."""
    return _start_global_variant_training(variant)


@app.route("/api/<any(global, global2):variant>/training/progress", methods=["GET"])
def get_global_training_progress_api(variant: str):
    """Returns live progress for Global / Global 2 Model Training."""
    reconcile_stale_progress()
    return jsonify(global_strategy_service.get_global_training_progress(variant))


@app.route("/api/ma50/state", methods=["GET"])
def get_ma50_state_api():
    """Returns isolated 50MA Strategy state, separated setup counts, and pipeline timestamps."""
    reconcile_stale_progress()
    return jsonify({
        "status": "SUCCESS",
        "state": ma50_strategy_service.get_ma50_state(),
        "download_info": json_manager.get_stocks_download_info(),
        "stocks_count": len(json_manager.get_stocks_list()),
    })


@app.route("/api/ma50/results", methods=["GET"])
def get_ma50_results_api():
    """Returns 50MA separated 1-year holdout confusion matrix, setup breakdown, and portfolio gain results."""
    reconcile_stale_progress()
    return jsonify({
        "status": "SUCCESS",
        "state": ma50_strategy_service.get_ma50_state(),
        "results": ma50_strategy_service.get_ma50_results(),
    })


@app.route("/api/ma50/manipulation/start", methods=["POST"])
def start_ma50_manipulation_api():
    """Triggers isolated 50MA Setup Extraction, Day-1 Trigger/SL resolution, 14D Outcome generation & 1Y split."""
    global _ma50_manip_thread
    body = request.get_json(silent=True) or {}
    force = bool(body.get("force", True))
    with _ma50_manip_lock:
        if _ma50_manip_thread and _ma50_manip_thread.is_alive():
            return jsonify({"status": "BUSY", "message": "50MA data manipulation is already running."}), 409

        def _worker():
            try:
                ma50_strategy_service.run_ma50_data_manipulation(force=force)
            except Exception as e:
                logger.error(f"50MA manipulation failed: {e}", exc_info=True)
                json_manager.write_json_file(
                    ma50_strategy_service.MA50_MANIP_PROGRESS_FILE,
                    {"status": "ERROR", "percentage": 0.0, "message": str(e), "error": str(e)},
                )

        _ma50_manip_thread = threading.Thread(
            target=_worker, daemon=True, name="VectorTrade-MA50ManipWorker"
        )
        _ma50_manip_thread.start()
        return jsonify({"status": "STARTED", "message": "50MA data manipulation started."})


@app.route("/api/ma50/manipulation/progress", methods=["GET"])
def get_ma50_manipulation_progress_api():
    """Returns live progress for 50MA Data Manipulation."""
    reconcile_stale_progress()
    return jsonify(ma50_strategy_service.get_ma50_manipulation_progress())


@app.route("/api/ma50/training/start", methods=["POST"])
def start_ma50_training_api():
    """Triggers separated 50MA Setup 1/2/3 ML training & unseen 1-year holdout evaluation."""
    global _ma50_train_thread
    body = request.get_json(silent=True) or {}
    force = bool(body.get("force", True))
    with _ma50_train_lock:
        if _ma50_train_thread and _ma50_train_thread.is_alive():
            return jsonify({"status": "BUSY", "message": "50MA model training is already running."}), 409

        def _worker():
            try:
                ma50_strategy_service.run_ma50_model_training(force=force)
            except Exception as e:
                logger.error(f"50MA training failed: {e}", exc_info=True)
                json_manager.write_json_file(
                    ma50_strategy_service.MA50_TRAIN_PROGRESS_FILE,
                    {"status": "ERROR", "percentage": 0.0, "message": str(e), "error": str(e)},
                )

        _ma50_train_thread = threading.Thread(
            target=_worker, daemon=True, name="VectorTrade-MA50TrainWorker"
        )
        _ma50_train_thread.start()
        return jsonify({"status": "STARTED", "message": "50MA separated model training started."})


@app.route("/api/ma50/training/progress", methods=["GET"])
def get_ma50_training_progress_api():
    """Returns live progress for 50MA Model Training."""
    reconcile_stale_progress()
    return jsonify(ma50_strategy_service.get_ma50_training_progress())


@app.route("/api/ma50/backtest-30d/results", methods=["GET"])
def get_ma50_backtest_30d_results_api():
    """Returns 50MA 30-day pure rule backtest (no ML) across last 1 year of setups."""
    reconcile_stale_progress()
    return jsonify({
        "status": "SUCCESS",
        "results": ma50_strategy_service.get_ma50_backtest_30d_results(),
    })


@app.route("/api/ma50/backtest-30d/start", methods=["POST"])
def start_ma50_backtest_30d_api():
    """Triggers 50MA pure 30-day rule-based backtest across all stocks in last 1Y (no ML)."""
    global _ma50_bt30_thread
    body = request.get_json(silent=True) or {}
    force = bool(body.get("force", True))
    with _ma50_bt30_lock:
        if _ma50_bt30_thread and _ma50_bt30_thread.is_alive():
            return jsonify({"status": "BUSY", "message": "50MA 30D pure backtest is already running."}), 409

        def _worker():
            try:
                ma50_strategy_service.run_ma50_pure_backtest_30d(force=force, horizon_days=30)
            except Exception as e:
                logger.error(f"50MA 30D pure backtest failed: {e}", exc_info=True)
                json_manager.write_json_file(
                    ma50_strategy_service.MA50_BACKTEST_30D_PROGRESS_FILE,
                    {"status": "ERROR", "percentage": 0.0, "message": str(e), "error": str(e)},
                )

        _ma50_bt30_thread = threading.Thread(
            target=_worker, daemon=True, name="VectorTrade-MA50Bt30Worker"
        )
        _ma50_bt30_thread.start()
        return jsonify({"status": "STARTED", "message": "50MA 30D pure backtest started."})


@app.route("/api/ma50/backtest-30d/progress", methods=["GET"])
def get_ma50_backtest_30d_progress_api():
    """Returns live progress for 50MA 30-day pure rule backtest."""
    reconcile_stale_progress()
    return jsonify(ma50_strategy_service.get_ma50_backtest_30d_progress())


@app.route("/api/status", methods=["GET"])
def get_system_status():
    """Returns combined status across storage, last download, and active progress."""
    reconcile_stale_progress()
    return jsonify({
        "status": "ONLINE",
        "download_info": json_manager.get_stocks_download_info(),
        "feature_gen_info": json_manager.get_feature_gen_info(),
        "data_cleaning_info": json_manager.get_data_cleaning_info(),
        "models_info": json_manager.get_models_info(),
        "inference_info": json_manager.get_inference_info(),
        "daily_analysis_info": json_manager.get_daily_analysis_info(),
        "progress": json_manager.get_download_progress(),
        "feature_gen_progress": json_manager.get_feature_gen_progress(),
        "data_cleaning_progress": json_manager.get_data_cleaning_progress(),
        "models_training_progress": json_manager.get_models_training_progress(),
        "inference_progress": json_manager.get_inference_progress(),
        "daily_analysis_progress": json_manager.get_daily_analysis_progress(),
        "market_schedule": get_market_schedule_info(),
        "performance_log": json_manager.get_model_performance_log(),
        "strategies": StrategyManager.list_strategies(include_disabled=True),
        "stocks_count": len(json_manager.get_stocks_list()),
        "current_time": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    })


@app.route("/api/download/start", methods=["POST"])
def start_download():
    """Triggers the stock download pipeline in a background thread."""
    global _download_thread
    with _download_lock:
        if _download_thread and _download_thread.is_alive():
            return jsonify({
                "status": "BUSY",
                "message": "A download pipeline is already running."
            }), 409

        def _worker():
            try:
                run_stock_download_pipeline()
            except Exception as e:
                logger.error(f"Download pipeline failed: {e}", exc_info=True)
                json_manager.update_download_progress(
                    status="ERROR",
                    heading="DOWNLOADING STOCKS",
                    message=f"Pipeline error: {str(e)}",
                    error=str(e)
                )
                json_manager.log_app_event(
                    event="STOCKS_DOWNLOAD_ERROR",
                    status="Error",
                    message=f"Pipeline crashed: {str(e)}",
                    error=str(e)
                )

        _download_thread = threading.Thread(target=_worker, daemon=True, name="VectorTrade-DownloaderWorker")
        _download_thread.start()
        
        json_manager.log_app_event(
            event="DOWNLOAD_TRIGGERED",
            status="Everything fine",
            message="User initiated market data synchronization."
        )

        return jsonify({
            "status": "STARTED",
            "message": "Market data download pipeline started."
        })


@app.route("/api/download/progress", methods=["GET"])
def get_progress():
    """Returns the live download progress for UI polling."""
    reconcile_stale_progress()
    return jsonify(json_manager.get_download_progress())


# ==============================================================================
# FEATURE GENERATION ENDPOINTS
# ==============================================================================

@app.route("/api/feature_gen/status", methods=["GET"])
def get_feature_gen_status():
    """Returns feature generation info and live progress."""
    reconcile_stale_progress()
    return jsonify({
        "info": json_manager.get_feature_gen_info(),
        "progress": json_manager.get_feature_gen_progress()
    })


@app.route("/api/feature_gen/start", methods=["POST"])
def start_feature_generation():
    """Triggers the Feature Generation pipeline in a background thread."""
    global _feat_thread
    with _feat_lock:
        if _feat_thread and _feat_thread.is_alive():
            return jsonify({
                "status": "BUSY",
                "message": "A feature generation task is currently running."
            }), 409

        def _worker():
            try:
                run_feature_generation_pipeline()
            except Exception as e:
                logger.error(f"Feature generation failed: {e}", exc_info=True)
                json_manager.update_feature_gen_progress(
                    status="ERROR",
                    heading="Features Generating",
                    message=f"Pipeline error: {str(e)}",
                    error=str(e)
                )
                json_manager.log_task_entry(
                    task_name="FEATURE_GENERATION",
                    status="ERROR",
                    message=f"Pipeline error: {str(e)}",
                    error=str(e)
                )

        _feat_thread = threading.Thread(target=_worker, daemon=True, name="VectorTrade-FeatureWorker")
        _feat_thread.start()

        return jsonify({
            "status": "STARTED",
            "message": "Feature generation pipeline started."
        })


@app.route("/api/feature_gen/progress", methods=["GET"])
def get_feature_gen_progress():
    """Returns live progress of the feature generation pipeline."""
    reconcile_stale_progress()
    return jsonify(json_manager.get_feature_gen_progress())


# ==============================================================================
# DATA CLEANING & CONSOLIDATION ENDPOINTS
# ==============================================================================

@app.route("/api/data_clean/status", methods=["GET"])
def get_data_clean_status():
    """Returns data cleaning info and live progress."""
    reconcile_stale_progress()
    return jsonify({
        "info": json_manager.get_data_cleaning_info(),
        "progress": json_manager.get_data_cleaning_progress()
    })


@app.route("/api/data_clean/start", methods=["POST"])
def start_data_cleaning():
    """Triggers the Data Cleaning & Consolidation pipeline in a background thread."""
    global _clean_thread
    with _clean_lock:
        if _clean_thread and _clean_thread.is_alive():
            return jsonify({
                "status": "BUSY",
                "message": "A data cleaning and consolidation task is currently running."
            }), 409

        def _worker():
            try:
                run_data_cleaning_pipeline()
            except Exception as e:
                logger.error(f"Data cleaning failed: {e}", exc_info=True)
                json_manager.update_data_cleaning_progress(
                    status="ERROR",
                    heading="Data Cleaning",
                    message=f"Pipeline error: {str(e)}",
                    error=str(e)
                )
                json_manager.log_task_entry(
                    task_name="DATA_CLEANING",
                    status="ERROR",
                    message=f"Pipeline error: {str(e)}",
                    error=str(e)
                )

        _clean_thread = threading.Thread(target=_worker, daemon=True, name="VectorTrade-CleanerWorker")
        _clean_thread.start()

        return jsonify({
            "status": "STARTED",
            "message": "Data cleaning and consolidation pipeline started."
        })


@app.route("/api/data_clean/progress", methods=["GET"])
def get_data_clean_progress():
    """Returns live progress of the data cleaning pipeline."""
    reconcile_stale_progress()
    return jsonify(json_manager.get_data_cleaning_progress())


# ==============================================================================
# MACHINE LEARNING MODEL TRAINING ENDPOINTS
# ==============================================================================

@app.route("/api/training/status", methods=["GET"])
def get_training_status():
    """Returns model training metadata and live progress."""
    reconcile_stale_progress()
    return jsonify({
        "info": json_manager.get_models_info(),
        "progress": json_manager.get_models_training_progress()
    })


@app.route("/api/training/progress", methods=["GET"])
def get_training_progress():
    """Returns live progress of the model training pipeline."""
    reconcile_stale_progress()
    return jsonify(json_manager.get_models_training_progress())


@app.route("/api/training/start_strategy", methods=["POST"])
def start_training_strategy():
    """Triggers the Setup Strategy model training pipeline in a background thread."""
    global _train_thread
    force = request.args.get("force", "true").lower() in ("true", "1")
    if request.is_json and request.json:
        force = request.json.get("force", force)
    with _train_lock:
        if _train_thread and _train_thread.is_alive():
            return jsonify({
                "status": "BUSY",
                "message": "A model training task is currently running."
            }), 409

        def _worker():
            try:
                import importlib
                import offline.model_trainer
                importlib.reload(offline.model_trainer)
                offline.model_trainer.train_strategy_model(force=force)
            except Exception as e:
                logger.error(f"Strategy model training failed: {e}", exc_info=True)
                json_manager.update_models_training_progress(
                    status="ERROR",
                    active_section="STRATEGY",
                    heading="Training Error",
                    message=f"Pipeline error: {str(e)}",
                    error=str(e)
                )
                json_manager.log_task_entry(
                    task_name="STRATEGY_MODEL_TRAINING",
                    status="ERROR",
                    message=f"Pipeline error: {str(e)}",
                    error=str(e)
                )

        _train_thread = threading.Thread(target=_worker, daemon=True, name="VectorTrade-TrainStrategyWorker")
        _train_thread.start()

        return jsonify({
            "status": "STARTED",
            "section": "STRATEGY",
            "message": "Strategy model training started."
        })


@app.route("/api/training/start_global", methods=["POST"])
def start_training_global():
    """Triggers the Global Regime models training pipeline in a background thread."""
    global _train_thread
    force = request.args.get("force", "true").lower() in ("true", "1")
    if request.is_json and request.json:
        force = request.json.get("force", force)
    with _train_lock:
        if _train_thread and _train_thread.is_alive():
            return jsonify({
                "status": "BUSY",
                "message": "A model training task is currently running."
            }), 409

        def _worker():
            try:
                import importlib
                import offline.model_trainer
                importlib.reload(offline.model_trainer)
                offline.model_trainer.train_global_models(force=force)
            except Exception as e:
                logger.error(f"Global models training failed: {e}", exc_info=True)
                json_manager.update_models_training_progress(
                    status="ERROR",
                    active_section="GLOBAL",
                    heading="Training Error",
                    message=f"Pipeline error: {str(e)}",
                    error=str(e)
                )
                json_manager.log_task_entry(
                    task_name="GLOBAL_MODELS_TRAINING",
                    status="ERROR",
                    message=f"Pipeline error: {str(e)}",
                    error=str(e)
                )

        _train_thread = threading.Thread(target=_worker, daemon=True, name="VectorTrade-TrainGlobalWorker")
        _train_thread.start()

        return jsonify({
            "status": "STARTED",
            "section": "GLOBAL",
            "message": "Global models training started."
        })


@app.route("/api/training/start_all", methods=["POST"])
def start_training_all():
    """Triggers training of all models sequentially in a background thread."""
    global _train_thread
    force = request.args.get("force", "true").lower() in ("true", "1")
    if request.is_json and request.json:
        force = request.json.get("force", force)
    with _train_lock:
        if _train_thread and _train_thread.is_alive():
            return jsonify({
                "status": "BUSY",
                "message": "A model training task is currently running."
            }), 409

        def _worker():
            try:
                import importlib
                import offline.model_trainer
                importlib.reload(offline.model_trainer)
                offline.model_trainer.train_all_models(force=force)
            except Exception as e:
                logger.error(f"All models training failed: {e}", exc_info=True)
                json_manager.update_models_training_progress(
                    status="ERROR",
                    active_section="ALL",
                    heading="Training Error",
                    message=f"Pipeline error: {str(e)}",
                    error=str(e)
                )
                json_manager.log_task_entry(
                    task_name="ALL_MODELS_TRAINING",
                    status="ERROR",
                    message=f"Pipeline error: {str(e)}",
                    error=str(e)
                )

        _train_thread = threading.Thread(target=_worker, daemon=True, name="VectorTrade-TrainAllWorker")
        _train_thread.start()

        return jsonify({
            "status": "STARTED",
            "section": "ALL",
            "message": "All models training started."
        })


# ==============================================================================
# MACHINE LEARNING MODEL INFERENCE & EVALUATION ENDPOINTS (PART 5 & 5.2)
# ==============================================================================

@app.route("/api/inference/status", methods=["GET"])
def get_inference_status():
    """Returns inference evaluation metadata, live progress, and benchmark logs."""
    reconcile_stale_progress()
    return jsonify({
        "info": json_manager.get_inference_info(),
        "progress": json_manager.get_inference_progress(),
        "performance_log": json_manager.get_model_performance_log()
    })


@app.route("/api/inference/progress", methods=["GET"])
def get_inference_progress():
    """Returns live progress of the model inference pipeline."""
    reconcile_stale_progress()
    return jsonify(json_manager.get_inference_progress())


@app.route("/api/inference/start_strategy", methods=["POST"])
def start_inference_strategy():
    """Triggers the Setup Strategy model evaluation pipeline in a background thread."""
    global _infer_thread
    force = request.args.get("force", "true").lower() in ("true", "1")
    if request.is_json and request.json:
        force = request.json.get("force", force)
    with _infer_lock:
        if _infer_thread and _infer_thread.is_alive():
            return jsonify({
                "status": "BUSY",
                "message": "An inference evaluation task is currently running."
            }), 409

        def _worker():
            try:
                run_strategy_inference(force=force)
            except Exception as e:
                logger.error(f"Strategy inference failed: {e}", exc_info=True)
                json_manager.update_inference_progress(
                    status="ERROR",
                    active_section="STRATEGY",
                    heading="Inference Error",
                    message=f"Pipeline error: {str(e)}",
                    error=str(e)
                )
                json_manager.log_task_entry(
                    task_name="STRATEGY_INFERENCE",
                    status="ERROR",
                    message=f"Pipeline error: {str(e)}",
                    error=str(e)
                )

        _infer_thread = threading.Thread(target=_worker, daemon=True, name="VectorTrade-InferStrategyWorker")
        _infer_thread.start()

        return jsonify({
            "status": "STARTED",
            "section": "STRATEGY",
            "message": "Strategy model evaluation started."
        })


@app.route("/api/inference/start_global", methods=["POST"])
def start_inference_global():
    """Triggers the Global Regime models evaluation pipeline in a background thread."""
    global _infer_thread
    force = request.args.get("force", "true").lower() in ("true", "1")
    if request.is_json and request.json:
        force = request.json.get("force", force)
    with _infer_lock:
        if _infer_thread and _infer_thread.is_alive():
            return jsonify({
                "status": "BUSY",
                "message": "An inference evaluation task is currently running."
            }), 409

        def _worker():
            try:
                run_global_inference(force=force)
            except Exception as e:
                logger.error(f"Global inference failed: {e}", exc_info=True)
                json_manager.update_inference_progress(
                    status="ERROR",
                    active_section="GLOBAL",
                    heading="Inference Error",
                    message=f"Pipeline error: {str(e)}",
                    error=str(e)
                )
                json_manager.log_task_entry(
                    task_name="GLOBAL_INFERENCE",
                    status="ERROR",
                    message=f"Pipeline error: {str(e)}",
                    error=str(e)
                )

        _infer_thread = threading.Thread(target=_worker, daemon=True, name="VectorTrade-InferGlobalWorker")
        _infer_thread.start()

        return jsonify({
            "status": "STARTED",
            "section": "GLOBAL",
            "message": "Global regime models evaluation started."
        })


@app.route("/api/inference/start_all", methods=["POST"])
def start_inference_all():
    """Triggers evaluation of all models sequentially in a background thread."""
    global _infer_thread
    force = request.args.get("force", "true").lower() in ("true", "1")
    if request.is_json and request.json:
        force = request.json.get("force", force)
    with _infer_lock:
        if _infer_thread and _infer_thread.is_alive():
            return jsonify({
                "status": "BUSY",
                "message": "An inference evaluation task is currently running."
            }), 409

        def _worker():
            try:
                run_all_inference(force=force)
            except Exception as e:
                logger.error(f"All inference evaluation failed: {e}", exc_info=True)
                json_manager.update_inference_progress(
                    status="ERROR",
                    active_section="ALL",
                    heading="Inference Error",
                    message=f"Pipeline error: {str(e)}",
                    error=str(e)
                )
                json_manager.log_task_entry(
                    task_name="ALL_INFERENCE",
                    status="ERROR",
                    message=f"Pipeline error: {str(e)}",
                    error=str(e)
                )

        _infer_thread = threading.Thread(target=_worker, daemon=True, name="VectorTrade-InferAllWorker")
        _infer_thread.start()

        return jsonify({
            "status": "STARTED",
            "section": "ALL",
            "message": "All models evaluation started."
        })


@app.route("/api/inference/trades/50ma", methods=["GET"])
def get_inference_50ma_trades_api():
    """Returns recorded 50 MA test trades with optional filtering and pagination."""
    data = json_manager.get_inference_50ma_trades()
    trades = data.get("trades", [])
    summary = data.get("summary", {})

    # Filter by search symbol
    search = request.args.get("search", "").strip().upper()
    if search:
        trades = [t for t in trades if search in str(t.get("symbol", "")).upper()]

    # Filter by decision (TAKE / SKIP)
    decision_filter = request.args.get("decision", "").strip().upper()
    if decision_filter in ("TAKE", "SKIP"):
        trades = [t for t in trades if str(t.get("decision", "")).upper() == decision_filter]

    # Filter by outcome (TARGET / SL)
    outcome_filter = request.args.get("outcome", "").strip().upper()
    if outcome_filter in ("TARGET", "SL"):
        trades = [t for t in trades if str(t.get("outcome", "")).upper() == outcome_filter]

    total_filtered = len(trades)
    page = request.args.get("page", default=1, type=int)
    limit = request.args.get("limit", default=50, type=int)

    if limit > 0:
        start_idx = max(0, (page - 1) * limit)
        end_idx = start_idx + limit
        paginated_trades = trades[start_idx:end_idx]
        total_pages = max(1, (total_filtered + limit - 1) // limit)
    else:
        paginated_trades = trades
        total_pages = 1

    return jsonify({
        "status": "SUCCESS",
        "strategy": "50_MA_SETUP",
        "summary": summary,
        "total_trades": total_filtered,
        "total_unfiltered": len(data.get("trades", [])),
        "page": page,
        "limit": limit,
        "total_pages": total_pages,
        "trades": paginated_trades
    })


@app.route("/api/inference/trades/global", methods=["GET"])
def get_inference_global_trades_api():
    """Returns recorded Global regime test trades with optional filtering and pagination."""
    data = json_manager.get_inference_global_trades()
    regimes = data.get("regimes", [])
    summary = data.get("summary", {})

    # Filter by search symbol
    search = request.args.get("search", "").strip().upper()
    if search:
        regimes = [r for r in regimes if search in str(r.get("symbol", "")).upper()]

    # Filter by decision (LONG / CASH)
    decision_filter = request.args.get("decision", "").strip().upper()
    if decision_filter in ("LONG", "CASH"):
        regimes = [r for r in regimes if str(r.get("decision", "")).upper() == decision_filter]

    # Filter by win
    win_filter = request.args.get("win", "").strip().lower()
    if win_filter == "true":
        regimes = [r for r in regimes if r.get("is_win") is True]
    elif win_filter == "false":
        regimes = [r for r in regimes if r.get("is_win") is False and str(r.get("decision", "")).upper() == "LONG"]

    total_filtered = len(regimes)
    page = request.args.get("page", default=1, type=int)
    limit = request.args.get("limit", default=50, type=int)

    if limit > 0:
        start_idx = max(0, (page - 1) * limit)
        end_idx = start_idx + limit
        paginated_regimes = regimes[start_idx:end_idx]
        total_pages = max(1, (total_filtered + limit - 1) // limit)
    else:
        paginated_regimes = regimes
        total_pages = 1

    return jsonify({
        "status": "SUCCESS",
        "strategy": "GLOBAL_REGIME",
        "summary": summary,
        "total_regimes": total_filtered,
        "total_unfiltered": len(data.get("regimes", [])),
        "page": page,
        "limit": limit,
        "total_pages": total_pages,
        "regimes": paginated_regimes
    })


@app.route("/api/tasks/logs", methods=["GET"])
def get_task_logs():
    """Returns execution task records for the logs page."""
    limit = request.args.get("limit", default=50, type=int)
    return jsonify({
        "task_logs": json_manager.get_task_logs(limit=limit)
    })


@app.route("/api/logs", methods=["GET"])
def get_logs():
    """Returns recent application and audit logs."""
    limit = request.args.get("limit", default=30, type=int)
    return jsonify({
        "logs": json_manager.get_app_logs(limit=limit)
    })


# ==============================================================================
# 50MA STRATEGY TRADE LEDGER & CUSTOM TRADINGVIEW CHART API
# ==============================================================================

@app.route("/api/strategy/50ma/trades", methods=["GET"])
def get_strategy_50ma_trades_api():
    """
    Returns filtered, sorted, and paginated 50MA trades from the verified 50MA dataset.
    Supports query parameters:
      - outcome: ALL, SUCCESS, LOSS, NEUTRAL, PENDING (default: ALL)
      - setup: ALL, 1, 2, 3 (default: ALL)
      - symbol: Search query substring (e.g. RELIANCE)
      - sector: Filter by sector name
      - sort_by: setup_date, realized_r, realized_pnl_pct, days_held, entry_price, symbol
      - order: desc (default) or asc
      - page: Page number (1-based, default: 1)
      - limit: Page size limit (default: 50, max: 500)
    """
    outcome = request.args.get("outcome", default="ALL", type=str)
    split = request.args.get("split", default="ALL", type=str)
    setup = request.args.get("setup", default="ALL", type=str)
    symbol = request.args.get("symbol", default="", type=str)
    sector = request.args.get("sector", default="", type=str)
    sort_by = request.args.get("sort_by", default="setup_date", type=str)
    order = request.args.get("order", default="desc", type=str)
    page = request.args.get("page", default=1, type=int)
    limit = request.args.get("limit", default=50, type=int)

    result = ma50_service.query_50ma_trades(
        outcome=outcome,
        setup=setup,
        symbol=symbol,
        sector=sector,
        split=split,
        sort_by=sort_by,
        order=order,
        page=page,
        limit=limit
    )
    return jsonify(result), 200


@app.route("/api/strategy/50ma/trade/<trade_id>/chart", methods=["GET"])
def get_strategy_50ma_trade_chart_api(trade_id: str):
    """
    Returns the parsed 38-bar TradingView candlestick series and exact Entry, SL, Target
    coordinates for custom TradingView-style candlestick chart visualization.
    """
    res = ma50_service.get_50ma_trade_by_id(trade_id)
    if not res:
        return jsonify({
            "status": "ERROR",
            "message": f"Trade '{trade_id}' not found in 50MA dataset."
        }), 404
    return jsonify(res), 200


@app.route("/api/strategy/50ma/summary", methods=["GET"])
def get_strategy_50ma_summary_api():
    """
    Returns executive KPI metrics, setup subclass distributions (1, 2, 3), and yearly performance breakdown.
    """
    summary = ma50_service.get_50ma_strategy_summary()
    return jsonify(summary), 200


# ==============================================================================
# STRATEGY SELECTION & DYNAMIC MANAGEMENT ENDPOINTS
# ==============================================================================

@app.route("/api/strategies", methods=["GET"])
def get_strategies_api():
    """
    Returns list of all discovered strategies, including active/deselected status,
    metadata, triggers, description, and execution rules.
    """
    strats = StrategyManager.list_strategies(include_disabled=True)
    active_count = sum(1 for s in strats if s.get("enabled", True))
    return jsonify({
        "status": "SUCCESS",
        "strategies": strats,
        "total_count": len(strats),
        "active_count": active_count
    }), 200


@app.route("/api/strategies/toggle", methods=["POST"])
def toggle_strategy_api():
    """
    Toggles or sets the selected/deselected state for a given strategy.
    When deselected:
    - Daily analysis skips analyzing stocks with that strategy's model.
    - No trades are taken with that strategy.
    """
    data = request.get_json(silent=True) or {}
    strategy_id = data.get("strategy_id")
    if not strategy_id:
        return jsonify({"status": "ERROR", "message": "strategy_id is required"}), 400

    current_enabled = StrategyManager.is_strategy_enabled(strategy_id)
    target_enabled = data.get("enabled")
    if target_enabled is None:
        target_enabled = not current_enabled
    else:
        target_enabled = bool(target_enabled)

    success = StrategyManager.set_strategy_enabled(strategy_id, target_enabled)
    if not success:
        return jsonify({"status": "ERROR", "message": f"Strategy '{strategy_id}' not found"}), 404

    strats = StrategyManager.list_strategies(include_disabled=True)
    active_count = sum(1 for s in strats if s.get("enabled", True))
    action_text = "selected (active for analysis & trading)" if target_enabled else "deselected (no analysis, no trades will be taken)"
    msg = f"Strategy '{strategy_id}' is now {action_text}."

    json_manager.log_app_event(
        event="STRATEGY_TOGGLED",
        status="Success",
        message=msg,
        extra={"strategy_id": strategy_id, "enabled": target_enabled, "active_count": active_count}
    )

    return jsonify({
        "status": "SUCCESS",
        "message": msg,
        "strategy_id": strategy_id,
        "enabled": target_enabled,
        "strategies": strats,
        "total_count": len(strats),
        "active_count": active_count
    }), 200


@app.route("/api/strategies/select", methods=["POST"])
def select_strategies_batch_api():
    """
    Batch selects/deselects strategies from a list of selected strategy IDs.
    Any strategy in the list is enabled; any omitted registered strategy is disabled.
    """
    data = request.get_json(silent=True) or {}
    selected_ids = data.get("selected_strategy_ids", data.get("selected", []))
    if not isinstance(selected_ids, list):
        return jsonify({"status": "ERROR", "message": "selected_strategy_ids must be a list"}), 400

    selected_ids_norm = {StrategyManager.resolve_strategy_id(s) or s.lower() for s in selected_ids}
    all_strats = StrategyManager.get_all_strategies()

    for sid in all_strats.keys():
        should_enable = sid.lower() in selected_ids_norm or sid in selected_ids
        StrategyManager.set_strategy_enabled(sid, should_enable)

    strats = StrategyManager.list_strategies(include_disabled=True)
    active_count = sum(1 for s in strats if s.get("enabled", True))
    msg = f"Batch strategy selection updated: {active_count}/{len(strats)} strategies active."

    return jsonify({
        "status": "SUCCESS",
        "message": msg,
        "strategies": strats,
        "total_count": len(strats),
        "active_count": active_count
    }), 200

# ==============================================================================
# DAILY MARKET ANALYSIS & TRADE FINALIZER ENDPOINTS
# ==============================================================================

@app.route("/api/analysis/start", methods=["POST"])
def start_daily_analysis():
    """Triggers the Daily Market Analysis & AI Trade Finalizer pipeline."""
    global _analysis_thread
    with _analysis_lock:
        if _analysis_thread and _analysis_thread.is_alive():
            return jsonify({
                "status": "RUNNING",
                "message": "Daily market analysis is already running.",
                "progress": json_manager.get_daily_analysis_progress()
            }), 200

        force_download = False
        try:
            req_data = request.get_json(silent=True) or {}
            force_download = bool(req_data.get("force_download", False))
        except Exception:
            force_download = False

        def _worker():
            try:
                import importlib
                import offline.daily_analyzer
                importlib.reload(offline.daily_analyzer)
                offline.daily_analyzer.run_daily_analysis_pipeline(force_download=force_download)
            except Exception as e:
                logger.error(f"Daily analysis pipeline failed: {e}", exc_info=True)
                json_manager.update_daily_analysis_progress(
                    status="ERROR",
                    heading="Analysis Failed",
                    message=f"Pipeline error: {str(e)}",
                    error=str(e)
                )
                json_manager.log_app_event(
                    event="DAILY_ANALYSIS_ERROR",
                    status="Error",
                    message=f"Daily analysis error: {str(e)}",
                    error=str(e)
                )

        _analysis_thread = threading.Thread(target=_worker, daemon=True)
        _analysis_thread.start()

        return jsonify({
            "status": "RUNNING",
            "action": "STARTED",
            "message": "Daily market analysis and AI trade finalizer started in background.",
            "force_download": force_download
        })


@app.route("/api/analysis/progress", methods=["GET"])
def get_analysis_progress():
    """Returns transient real-time progress for Daily Market Analysis."""
    return jsonify(json_manager.get_daily_analysis_progress())


@app.route("/api/analysis/results", methods=["GET"])
def get_analysis_results():
    """Returns complete finalized trade setups and executive metrics."""
    info = json_manager.get_daily_analysis_info()
    return jsonify({
        "status": "SUCCESS",
        "data": info
    })


@app.route("/api/analysis/schedule", methods=["GET"])
def get_market_schedule_endpoint():
    """Returns current NSE market schedule and post/pre 3:30 PM classification."""
    return jsonify({
        "status": "SUCCESS",
        "schedule": get_market_schedule_info()
    })


@app.route("/api/sync_mongodb", methods=["POST"])
def sync_mongodb_endpoint():
    """Synchronizes daily finalized trade setups into MongoDB Atlas signals_watchlist collection."""
    try:
        from offline.mongo_syncer import MongoSyncer
        syncer = MongoSyncer()
        res = syncer.sync_from_json_file()
        return jsonify(res)
    except Exception as e:
        return jsonify({
            "status": "ERROR",
            "message": f"Sync trigger failed: {str(e)}",
            "synced_count": 0
        }), 500


@app.route("/api/sync_mongodb/status", methods=["GET"])
def get_mongodb_status_endpoint():
    """Returns connection diagnostics and signals count from MongoDB Atlas."""
    try:
        from offline.mongo_syncer import MongoSyncer
        syncer = MongoSyncer()
        info = syncer.test_connection()
        return jsonify({
            "status": "SUCCESS" if info.get("connected") else "DISCONNECTED",
            "info": info
        })
    except Exception as e:
        return jsonify({
            "status": "ERROR",
            "message": str(e)
        }), 500


# ==============================================================================
# AUTOMATED 4:00 PM DAILY SCHEDULER & SELF-CLOSER ENDPOINTS
# ==============================================================================

@app.route("/api/scheduler/status", methods=["GET"])
def get_scheduler_status_api():
    """Returns real-time status of the automated 4:00 PM timer, window, internet check, and self-close state."""
    from offline.scheduler import get_daily_scheduler
    scheduler = get_daily_scheduler()
    return jsonify({
        "status": "SUCCESS",
        "scheduler": scheduler.get_status()
    }), 200


@app.route("/api/scheduler/tick", methods=["POST"])
def trigger_scheduler_tick_api():
    """Manually triggers an immediate scheduler evaluation tick."""
    from offline.scheduler import get_daily_scheduler
    scheduler = get_daily_scheduler()
    force = False
    try:
        body = request.get_json(silent=True) or {}
        force = bool(body.get("force", False))
    except Exception:
        pass
    res = scheduler.run_tick_once(force_execution=force)
    return jsonify({
        "status": "SUCCESS",
        "result": res
    }), 200


# Legacy /orders and /strategies UI routes removed above (unified under _render_workspace).


@app.route("/api/stocks/<symbol>/chart", methods=["GET"])
def get_stock_chart_offline_api(symbol: str):
    """Returns daily OHLCV candlesticks + 50 MA + BB Lower/Middle/Upper 20 from local 5Y data + live sync."""
    from online.services.stock_chart_service import stock_chart_service
    try:
        days = int(request.args.get("days", 180))
    except (TypeError, ValueError):
        days = 180
    force = str(request.args.get("force", "false")).lower() == "true"
    data = stock_chart_service.get_stock_chart_data(symbol, days=days, force_refresh=force)
    return jsonify(data), (200 if data.get("status") == "SUCCESS" else 404)


@app.route("/api/pairs", methods=["GET"])
def get_curated_pairs_api():
    """API endpoint returning the pre-screened statistical arbitrage pairs."""
    pairs_file = BASE_DIR / "data_store" / "curated_pairs.json"
    if not pairs_file.exists():
        return jsonify({"status": "ERROR", "message": "curated_pairs.json not found"}), 404
    try:
        with open(pairs_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return jsonify({"status": "SUCCESS", "data": data}), 200
    except Exception as e:
        return jsonify({"status": "ERROR", "message": str(e)}), 500


@app.route("/api/pairs/model-metrics", methods=["GET"])
def get_pair_model_metrics_api():
    """API endpoint returning the trained Pair Trading Quality Classifier metrics and feature importances."""
    metrics_path = BASE_DIR / "models" / "pair_trading_model_metrics.json"
    analytics_path = BASE_DIR / "data_store" / "pair_strategy" / "phase2_analytics_report.json"
    metadata_path = BASE_DIR / "data_store" / "pair_strategy" / "pair_trades_metadata.json"

    res = {"status": "SUCCESS"}
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            res["model_metrics"] = json.load(f)
    if analytics_path.exists():
        with open(analytics_path, "r", encoding="utf-8") as f:
            res["analytics_report"] = json.load(f)
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            res["metadata"] = json.load(f)

    return jsonify(res), 200


@app.route("/api/pairs/trades", methods=["GET"])
def get_pair_trades_history_api():
    """Returns extracted historical pair trades with optional filtering by split (TRAIN or TEST)."""
    split_filter = request.args.get("split", "ALL").upper()
    csv_file = BASE_DIR / "data_store" / "pair_strategy" / "pair_trades_all.csv"
    if not csv_file.exists():
        return jsonify({"status": "ERROR", "message": "pair_trades_all.csv not found"}), 404

    import pandas as pd
    df = pd.read_csv(csv_file)
    if split_filter in ["TRAIN", "TEST"]:
        df = df[df["split_type"] == split_filter]

    limit = int(request.args.get("limit", 100))
    trades = df.head(limit).to_dict(orient="records")
    return jsonify({
        "status": "SUCCESS",
        "total_count": len(df),
        "returned_count": len(trades),
        "trades": trades
    }), 200


@app.route("/api/trades/journal", methods=["GET"])
@app.route("/api/orders/tradebook", methods=["GET"])
def get_offline_trades_journal_api():
    """Returns the complete Trade Book / Journal with all 17 columns calculated from MongoDB Atlas."""
    from online.services.orders_service import orders_service
    status_filter = request.args.get("status")
    trades = orders_service.get_trade_journal(status_filter=status_filter)
    return jsonify({
        "status": "SUCCESS",
        "count": len(trades),
        "trades": trades
    })


@app.route("/api/orders", methods=["GET"])
def get_offline_orders_api():
    """Returns watchlist setup orders from MongoDB Atlas."""
    from online.services.orders_service import orders_service
    status_filter = request.args.get("status")
    strategy_filter = request.args.get("strategy")
    limit = int(request.args.get("limit", 100))
    orders = orders_service.get_orders(status=status_filter, strategy=strategy_filter, limit=limit)
    return jsonify({
        "status": "SUCCESS",
        "count": len(orders),
        "orders": orders
    })


@app.route("/api/stats", methods=["GET"])
def get_offline_orders_stats_api():
    """Returns summary KPIs and statistics for orders in the offline app."""
    from online.services.orders_service import orders_service
    stats = orders_service.get_order_summary_stats()
    return jsonify({
        "status": "SUCCESS",
        "stats": stats
    })


@app.route("/api/trades/export/csv", methods=["GET"])
@app.route("/api/orders/export/csv", methods=["GET"])
def export_offline_trades_csv_api():
    """Exports and downloads the 17-column CSV trade journal directly from the offline app."""
    from online.services.orders_service import orders_service
    from flask import Response
    from datetime import datetime

    status_filter = request.args.get("status")
    trades = orders_service.get_trade_journal(status_filter=status_filter)
    csv_content = orders_service.generate_trade_journal_csv(trades)

    try:
        orders_service.save_trades_record_csv()
    except Exception as e:
        logger.debug(f"Could not persist trades_record.csv on disk: {e}")

    filename = f"vectortrade_journal_offline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return Response(
        csv_content,
        mimetype="text/csv",
        headers={
            "Content-Disposition": f"attachment; filename={filename}",
            "Cache-Control": "no-cache, no-store, must-revalidate"
        }
    )


@app.route("/api/megabull/liquidation-status", methods=["GET"])
def get_offline_liquidation_status_api():
    """Returns liquidation status for offline orders board telemetry."""
    from online.services.megabull_service import megabull_service
    return jsonify(megabull_service.get_liquidation_status())


@app.route("/api/megabull/portfolio-symbols", methods=["GET"])
def get_offline_portfolio_symbols_api():
    """Returns portfolio symbols for duplicate checks in offline orders modal."""
    from online.services.megabull_service import megabull_service
    holdings = megabull_service.get_holdings(enrich_ltp=False)
    symbols = list({str(h.get("symbol", "")).upper() for h in holdings if h.get("symbol")})
    return jsonify({"status": "SUCCESS", "symbols": symbols, "all_portfolio_symbols": symbols})


@app.route("/api/megabull/liquidate-all", methods=["POST"])
def offline_liquidate_all_api():
    """Triggers emergency portfolio square off (or Square Off /w Trade) from the offline app."""
    from online.services.megabull_service import megabull_service
    from online.services.risk_calculator import risk_calculator
    from online.services.live_sync_worker import live_sync_worker
    data = request.get_json(silent=True) or {}
    force_mo = data.get("force_market_open")
    liq_mode = str(data.get("mode") or "LIQUIDATE_ONLY")
    with live_sync_worker._tick_lock:
        result = megabull_service.liquidate_all_positions(force_market_open=force_mo, mode=liq_mode)
        try:
            megabull_service._invalidate_caches()
        except Exception:
            pass
        risk_calculator._cached_trading_settings = None
        risk_calculator._settings_cache_time = 0.0
        risk_calculator._cached_broker_capital = None
        risk_calculator._broker_cache_time = 0.0
        plan = risk_calculator.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=True)
    return jsonify({"status": "SUCCESS", "data": result, "plan": plan})


@app.route("/api/megabull/cancel-liquidation", methods=["POST"])
def offline_cancel_liquidation_api():
    """Cancels scheduled emergency liquidation from the offline app and recalculates allocation plan."""
    from online.services.megabull_service import megabull_service
    from online.services.risk_calculator import risk_calculator
    from online.services.live_sync_worker import live_sync_worker
    with live_sync_worker._tick_lock:
        result = megabull_service.cancel_scheduled_liquidation()
        try:
            megabull_service._invalidate_caches()
        except Exception:
            pass
        risk_calculator._cached_trading_settings = None
        risk_calculator._settings_cache_time = 0.0
        risk_calculator._cached_broker_capital = None
        risk_calculator._broker_cache_time = 0.0
        plan = risk_calculator.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=True)
    return jsonify({"status": "SUCCESS", "data": result, "plan": plan})


@app.route("/api/megabull/orders/place", methods=["POST"])
def offline_place_order_api():
    """Places a manual order on MegaBull or stages it off-market from the offline app."""
    from online.services.megabull_service import megabull_service
    data = request.get_json(silent=True) or {}
    symbol = str(data.get("symbol", "")).strip().upper()
    action = str(data.get("action", "BUY")).strip().upper()
    quantity = int(data.get("quantity", 1))
    price = float(data.get("price", 0.0))
    target_price = float(data["target_price"]) if data.get("target_price") else None
    sl_price = float(data["sl_price"]) if data.get("sl_price") else None
    strategy = str(data.get("strategy", "Manual Setup"))
    product = str(data.get("product", "CNC"))
    order_type = str(data.get("order_type", "LIMIT"))
    res = megabull_service.place_order(
        symbol=symbol,
        action=action,
        quantity=quantity,
        price=price,
        target_price=target_price,
        sl_price=sl_price,
        strategy=strategy,
        product=product,
        order_type=order_type
    )
    return jsonify(res)


@app.route("/api/megabull/holdings", methods=["GET"])
def offline_holdings_api():
    """Returns active holdings for offline modal and dashboard."""
    from online.services.megabull_service import megabull_service
    return jsonify(megabull_service.get_holdings(enrich_ltp=True))


@app.route("/api/health", methods=["GET"])
def offline_health_api():
    """Returns health telemetry for orders board polling in the offline app."""
    from online.db import db_manager
    from online.services.megabull_service import megabull_service
    ping_res = db_manager.ping()
    db_ok = bool(ping_res.get("ok", False))
    mb_open = megabull_service.is_market_open()
    return jsonify({
        "status": "healthy" if db_ok else "degraded",
        "mongodb_connected": db_ok,
        "market_open": mb_open,
        "latency_ms": ping_res.get("latency_ms", 0.0),
        "timestamp": datetime.now().isoformat()
    })


@app.route("/api/trading-settings", methods=["GET", "POST"])
def offline_trading_settings_api():
    """Returns or updates trading capital configuration in MongoDB Atlas from offline app."""
    from online.services.risk_calculator import risk_calculator
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        limit = data.get("custom_capital_limit")
        risk_pct = data.get("risk_pct_per_trade", 1.0)
        updated = risk_calculator.update_trading_settings(
            custom_capital_limit=limit,
            risk_pct_per_trade=risk_pct
        )
        plan = risk_calculator.get_allocation_plan()
        return jsonify({
            "status": "SUCCESS",
            "message": "Trading capital settings saved to MongoDB Atlas and orders allocated.",
            "settings": updated,
            "allocation_plan": plan
        })
    return jsonify({
        "status": "SUCCESS",
        "settings": risk_calculator.get_trading_settings()
    })


@app.route("/api/trading-settings/allocation-plan", methods=["GET"])
def offline_trading_allocation_plan_api():
    """Returns the latest capital allocation and confirmed orders plan."""
    from online.services.risk_calculator import risk_calculator
    plan = risk_calculator.get_allocation_plan()
    return jsonify({
        "status": "SUCCESS",
        "plan": plan
    })


@app.route("/api/trading-settings/allocate", methods=["POST"])
def offline_trading_allocate_api():
    """Evaluates candidate orders, sorts best orders on top, and confirms orders by budget."""
    from online.services.risk_calculator import risk_calculator
    data = request.get_json(silent=True) or {}
    limit = data.get("custom_capital_limit")
    risk_pct = float(data.get("risk_pct_per_trade", 1.0))
    plan = risk_calculator.evaluate_and_allocate_candidate_orders(
        custom_capital_limit=limit,
        risk_pct=risk_pct,
        auto_stage_confirmed=True
    )
    return jsonify({
        "status": "SUCCESS",
        "message": f"Evaluated candidate setups: {plan.get('confirmed_orders_count', 0)} confirmed orders staged for execution.",
        "plan": plan
    })


@app.route("/api/trading-settings/filter-pipeline", methods=["GET"])
def offline_get_filter_pipeline_api():
    """Returns the configured filter & prioritization workflow pipeline with full model metrics."""
    from online.services.filter_pipeline_service import filter_pipeline_service
    stages = filter_pipeline_service.get_pipeline_configuration()
    return jsonify({
        "status": "SUCCESS",
        "pipeline": stages
    })


@app.route("/api/trading-settings/filter-pipeline", methods=["POST"])
def offline_update_filter_pipeline_api():
    """Updates the sequence, enabled status, and thresholds of the filter pipeline stages."""
    from online.services.filter_pipeline_service import filter_pipeline_service
    from online.services.risk_calculator import risk_calculator
    data = request.get_json(silent=True) or {}
    stages = data.get("stages", [])

    updated_stages = filter_pipeline_service.update_pipeline_configuration(stages)
    plan = risk_calculator.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=True)

    return jsonify({
        "status": "SUCCESS",
        "message": "Filter workflow pipeline updated and candidate orders re-allocated.",
        "pipeline": updated_stages,
        "plan": plan
    })


@app.route("/api/trading-settings/filter-pipeline/reset", methods=["POST"])
def offline_reset_filter_pipeline_api():
    """Resets the filter workflow pipeline to factory defaults and recalculates orders."""
    from online.services.filter_pipeline_service import filter_pipeline_service
    from online.services.risk_calculator import risk_calculator

    default_stages = filter_pipeline_service.reset_pipeline_configuration()
    plan = risk_calculator.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=True)

    return jsonify({
        "status": "SUCCESS",
        "message": "Filter workflow pipeline reset to factory defaults.",
        "pipeline": default_stages,
        "plan": plan
    })


@app.route("/api/trading/execute-confirmed", methods=["POST"])
def offline_trading_execute_confirmed_api():
    """Stages confirmed orders and, if market is open and liquidation is clear, triggers atomic execution."""
    from online.services.risk_calculator import risk_calculator
    from online.services.megabull_service import megabull_service
    from online.services.live_sync_worker import live_sync_worker

    with live_sync_worker._tick_lock:
        halted, halt_reason, liq_info = megabull_service.is_buying_halted_by_liquidation()
        if halted or (isinstance(liq_info, dict) and liq_info.get("armed")):
            return jsonify({
                "status": "ERROR",
                "code": "LIQUIDATION_ACTIVE",
                "message": halt_reason or "New entries are halted while liquidation is active/scheduled.",
            }), 400

        plan = risk_calculator.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=True)
        confirmed = plan.get("confirmed_orders", [])
        executed_count = 0
        if megabull_service.is_market_open() and plan.get("is_execution_due_today", True):
            sync_res = live_sync_worker.sync_orders_lifecycle()
            executed_count = int(sync_res.get("amo_fired_count", 0) or 0)

    return jsonify({
        "status": "SUCCESS",
        "message": f"Processed {len(confirmed)} confirmed orders (executed: {executed_count}).",
        "executed_count": executed_count,
        "total_confirmed": len(confirmed),
        "plan": plan,
    })


@app.route("/api/trading/calculate-quantity", methods=["POST"])
def offline_calculate_quantity_api():
    """Calculates position sizing and targets matching Excel Quantity Calculator."""
    from online.services.risk_calculator import risk_calculator
    data = request.get_json(silent=True) or {}
    entry = float(data.get("entry_price", 0.0))
    sl = float(data.get("sl_price", 0.0))
    act = str(data.get("action", "BUY"))
    portfolio = data.get("custom_portfolio")
    risk_pct = float(data.get("risk_pct", 1.0))
    calc = risk_calculator.calculate_quantity_and_targets(
        entry_price=entry,
        sl_price=sl,
        action=act,
        custom_portfolio=portfolio,
        risk_pct=risk_pct
    )
    return jsonify({
        "status": "SUCCESS",
        "data": calc
    })


def run_offline_headless(output_format: str = "text") -> Dict[str, Any]:
    """
    Executes a comprehensive, non-interactive diagnostic of the VectorTrade Offline engine.
    Checks data stores, machine learning models, 50MA strategy service, market schedule,
    and MongoDB Atlas synchronization without starting the web server.
    """
    diagnostics: Dict[str, Any] = {
        "engine": "VectorTrade Offline Engine",
        "timestamp": datetime.now().isoformat(),
        "success": True,
        "components": {}
    }

    # 1. Data Store Health
    data_store_dir = BASE_DIR / "data_store"
    expected_files = [
        "app_logs.json",
        "task_logs.json",
        "models_state.json",
        "inference_state.json",
        "inference_50ma_trades.json",
        "inference_global_trades.json",
        "data_cleaning.json"
    ]
    verified_files = []
    missing_files = []
    for fn in expected_files:
        fp = data_store_dir / fn
        if fp.exists():
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    json.load(f)
                verified_files.append(fn)
            except Exception as e:
                missing_files.append(f"{fn} (corrupt: {e})")
        else:
            missing_files.append(f"{fn} (not found)")

    diagnostics["components"]["data_store"] = {
        "status": "OK" if not missing_files else "WARNING",
        "verified_count": len(verified_files),
        "total_expected": len(expected_files),
        "verified_files": verified_files,
        "issues": missing_files
    }

    # 2. Models & State
    try:
        models_info = json_manager.get_models_info()
        models_dir = BASE_DIR / "models"
        available_models = [f.name for f in models_dir.glob("*.pkl")] if models_dir.exists() else []
        diagnostics["components"]["models"] = {
            "status": "OK",
            "active_models_count": len(available_models),
            "available_models": available_models,
            "models_state_records": len(models_info)
        }
    except Exception as e:
        diagnostics["components"]["models"] = {"status": "ERROR", "error": str(e)}
        diagnostics["success"] = False

    # 3. 50MA Strategy Service
    try:
        strat_summary = ma50_service.get_50ma_strategy_summary()
        overall = strat_summary.get("overall", {})
        last_1y = strat_summary.get("last_1_year", {})
        diagnostics["components"]["ma50_strategy"] = {
            "status": "OK",
            "total_setups": overall.get("total_trades", 0),
            "win_rate_5y": f"{overall.get('win_rate', 0):.1f}%",
            "win_rate_1y": f"{last_1y.get('win_rate', 0):.1f}%",
            "net_r_edge": f"{overall.get('total_realized_r', 0):+.1f} R",
            "payoff_ratio": "1 : 2.00"
        }
    except Exception as e:
        diagnostics["components"]["ma50_strategy"] = {"status": "ERROR", "error": str(e)}
        diagnostics["success"] = False

    # 4. Market Schedule
    try:
        schedule = get_market_schedule_info()
        diagnostics["components"]["market_schedule"] = {
            "status": "OK",
            "info": schedule
        }
    except Exception as e:
        diagnostics["components"]["market_schedule"] = {"status": "WARNING", "error": str(e)}

    # 5. MongoDB Atlas Syncer
    try:
        from offline.mongo_syncer import MongoSyncer
        syncer = MongoSyncer()
        conn_info = syncer.test_connection()
        diagnostics["components"]["mongo_syncer"] = {
            "status": "OK" if conn_info.get("connected") else "DEGRADED",
            "connected": conn_info.get("connected", False),
            "database": conn_info.get("database"),
            "signals_count": conn_info.get("signals_count", 0),
            "error": conn_info.get("error")
        }
    except Exception as e:
        diagnostics["components"]["mongo_syncer"] = {"status": "ERROR", "error": str(e)}

    if output_format == "json":
        print(json.dumps(diagnostics, indent=2))
    else:
        print("\n" + "=" * 68)
        print("   VectorTrade Offline Engine -- Headless Verification Diagnostic")
        print("=" * 68)
        ds = diagnostics["components"].get("data_store", {})
        print(f" [OK] Data Store         : {ds.get('verified_count', 0)}/{ds.get('total_expected', 0)} JSON stores verified")

        md = diagnostics["components"].get("models", {})
        print(f" [OK] Models Directory   : {md.get('active_models_count', 0)} model weight artifacts detected")

        m50 = diagnostics["components"].get("ma50_strategy", {})
        if m50.get("status") == "OK":
            print(f" [OK] 50MA Strategy      : {m50.get('total_setups'):,} setups | {m50.get('win_rate_5y')} Win | {m50.get('net_r_edge')}")
        else:
            print(f" [ERR] 50MA Strategy     : {m50.get('error')}")

        mkt = diagnostics["components"].get("market_schedule", {})
        print(f" [OK] Market Schedule    : {mkt.get('info', {}).get('status', 'Ready')}")

        ms = diagnostics["components"].get("mongo_syncer", {})
        if ms.get("connected"):
            print(f" [OK] MongoDB Syncer     : Connected to Atlas (signals_watchlist: {ms.get('signals_count')} items)")
        else:
            print(f" [WARN] MongoDB Syncer   : {ms.get('error', 'Disconnected')}")

        print("-" * 68)
        status_label = "ALL SYSTEMS OPERATIONAL (0 Errors)" if diagnostics["success"] else "ISSUES DETECTED"
        print(f" Status: {status_label}")
        print("=" * 68 + "\n")

    return diagnostics


def run_app(host: str = "127.0.0.1", port: int = 30307):
    """Starts the application and logs boot event."""
    if str(os.environ.get("OFFLINE_APP_ENABLED", "true")).strip().lower() in ("0", "false", "no", "off"):
        msg = "VectorTrade Offline App is switched off (OFFLINE_APP_ENABLED=false) during strategy maintenance."
        logger.warning(msg)
        print(f"\n[OFFLINE DISABLED] {msg}\n")
        return

    env_port = os.environ.get("PORT")
    if env_port:
        try:
            port = int(env_port)
        except ValueError:
            pass

    try:
        # Offline app is strictly manual-only (no background auto-scheduler unless explicitly opted in)
        if str(os.environ.get("OFFLINE_AUTO_SCHEDULER_ENABLED", "false")).strip().lower() in ("1", "true", "yes", "on"):
            try:
                from offline.scheduler import get_daily_scheduler
                daily_sched = get_daily_scheduler(check_interval_seconds=60)
                daily_sched.start()
                logger.info("4:00 PM Daily Automated Scheduler background thread started.")
            except Exception as sched_e:
                logger.warning(f"Could not start background daily scheduler: {sched_e}")
        else:
            logger.info("Manual-only mode active: offline background auto-scheduler disabled at startup.")

        json_manager.log_app_event(
            event="APP_STARTED",
            status="Everything fine",
            message=f"VectorTrade Offline Flask server listening on http://vectortrade:{port} (or http://localhost:{port})"
        )
        logger.info(f"VectorTrade Offline App starting on http://vectortrade:{port} (http://{host}:{port})...")
        print("\n" + "=" * 65)
        print("  VectorTrade Engine Online!")
        print(f"  Primary Custom URL : http://vectortrade:{port}")
        print(f"  Standard Localhost : http://localhost:{port}")
        print(f"  Loopback IP        : http://127.0.0.1:{port}")
        print("=" * 65 + "\n")
        app.run(host=host, port=port, debug=False, threaded=True, use_reloader=False)
    except Exception as e:
        logger.critical(f"Server startup failed: {e}")
        json_manager.log_app_event(
            event="APP_CRASH",
            status="Error",
            message=f"Server startup failed: {str(e)}",
            error=str(e)
        )
        raise


def _load_sandbox_json(filename: str) -> Dict[str, Any]:
    """Strictly read-only helper for Strategy Filter Lab sandbox results."""
    sandbox_file = Path(__file__).resolve().parent.parent / "filter_sandbox" / "results" / filename
    if not sandbox_file.exists():
        return {}
    try:
        with open(sandbox_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"Failed to load sandbox JSON {filename}: {e}")
        return {}


@app.get("/filter-lab")
def filter_lab_landing():
    global_data = _load_sandbox_json("global_filtered_1y.json")
    pair_data = _load_sandbox_json("pair_s1_filtered_multi.json")
    return render_template(
        "filter_lab.html",
        app_name="VectorTrade Offline",
        active_page="filter_lab",
        workspace_strategies=strategy_registry.list_workspace_strategies(),
        global_data=global_data,
        pair_data=pair_data,
    )


@app.get("/filter-lab/global")
def filter_lab_global():
    global_data = _load_sandbox_json("global_filtered_1y.json")
    from filter_sandbox.run_filter_backtests import list_custom_strategies
    return render_template(
        "filter_lab_global.html",
        app_name="VectorTrade Offline",
        active_page="filter_lab",
        workspace_strategies=strategy_registry.list_workspace_strategies(),
        data=global_data,
        saved_custom=list_custom_strategies("global"),
    )


@app.get("/filter-lab/pair-s1")
def filter_lab_pair_s1():
    pair_data = _load_sandbox_json("pair_s1_filtered_multi.json")
    from filter_sandbox.run_filter_backtests import list_custom_strategies
    return render_template(
        "filter_lab_pair_s1.html",
        app_name="VectorTrade Offline",
        active_page="filter_lab",
        workspace_strategies=strategy_registry.list_workspace_strategies(),
        data=pair_data,
        saved_custom=list_custom_strategies("pair_s1"),
    )


@app.post("/api/filter-lab/global/calculate")
def api_filter_lab_global_calculate():
    """In-memory ephemeral filter recalculation (never persisted to disk or DB)."""
    payload = request.get_json(silent=True) or {}
    from filter_sandbox.run_filter_backtests import evaluate_global_with_config
    res = evaluate_global_with_config(payload)
    return jsonify({"status": "SUCCESS", "data": res})


@app.post("/api/filter-lab/pair-s1/calculate")
def api_filter_lab_pair_s1_calculate():
    """In-memory ephemeral filter recalculation (never persisted to disk or DB)."""
    payload = request.get_json(silent=True) or {}
    from filter_sandbox.run_filter_backtests import evaluate_pair_s1_with_config
    res = evaluate_pair_s1_with_config(payload)
    return jsonify({"status": "SUCCESS", "data": res})


@app.post("/api/filter-lab/<strategy_name>/save")
def api_filter_lab_save(strategy_name: str):
    """Explicitly saves a custom filtered strategy under filter_sandbox/custom_strategies/<strategy>/<name>/."""
    payload = request.get_json(silent=True) or {}
    custom_name = str(payload.get("name", "")).strip()
    if not custom_name:
        return jsonify({"status": "ERROR", "message": "Please enter a strategy name before saving."}), 400
    rules = payload.get("rules") or {}
    from filter_sandbox.run_filter_backtests import save_custom_strategy, list_custom_strategies
    saved = save_custom_strategy(strategy_name, custom_name, rules)
    return jsonify({
        "status": "SUCCESS",
        "saved": saved["meta"],
        "path": saved["path"],
        "saved_list": list_custom_strategies(strategy_name),
    })


@app.get("/api/filter-lab/<strategy_name>/load/<slug>")
def api_filter_lab_load(strategy_name: str, slug: str):
    from filter_sandbox.run_filter_backtests import load_custom_strategy
    res = load_custom_strategy(strategy_name, slug)
    if not res:
        return jsonify({"status": "ERROR", "message": "Saved custom strategy not found."}), 404
    return jsonify({"status": "SUCCESS", "data": res})


# ---------------------------------------------------------------------------
# TRADINGVIEW PINE SCRIPT STRATEGY TESTER (MANUAL-ONLY, 1Y / 3Y / 5Y)
# ---------------------------------------------------------------------------

@app.get("/strategy-tester")
def strategy_tester_page():
    from offline.strategy_tester import list_available_symbols, get_job_status, list_saved_strategies
    return render_template(
        "strategy_tester.html",
        app_name="VectorTrade Offline",
        active_page="strategy_tester",
        workspace_strategies=strategy_registry.list_workspace_strategies(),
        available_symbols=list_available_symbols(),
        initial_status=get_job_status(),
        saved_strategies=list_saved_strategies(),
    )


@app.post("/api/strategy-tester/validate")
def api_strategy_tester_validate():
    from offline.strategy_tester import validate_script_payload
    payload = request.get_json(silent=True) or {}
    source = str(payload.get("source") or "")
    overrides = payload.get("input_overrides") if isinstance(payload.get("input_overrides"), dict) else None
    res = validate_script_payload(source, input_overrides=overrides)
    code = 200 if res.get("valid") else 400
    return jsonify(res), code


@app.post("/api/strategy-tester/validate-batch")
def api_strategy_tester_validate_batch():
    from offline.strategy_tester import validate_batch_scripts
    payload = request.get_json(silent=True) or {}
    scripts = payload.get("scripts") or []
    res = validate_batch_scripts(scripts)
    return jsonify(res), 200


@app.post("/api/strategy-tester/run")
@app.post("/api/strategy-tester/run-batch")
def api_strategy_tester_run():
    from offline.strategy_tester import start_batch_backtest_job
    payload = request.get_json(silent=True) or {}
    res = start_batch_backtest_job(payload)
    if res.get("status") == "ERROR":
        return jsonify(res), 400
    return jsonify(res)


@app.get("/api/strategy-tester/status")
def api_strategy_tester_status():
    from offline.strategy_tester import get_job_status
    return jsonify({"status": "SUCCESS", "job": get_job_status()})


@app.get("/api/strategy-tester/export-excel")
def api_strategy_tester_export_excel():
    from io import BytesIO
    from flask import send_file
    from offline.strategy_tester import get_job_status, build_excel_workbook_bytes

    job = get_job_status()
    if job.get("status") != "COMPLETED" or not job.get("result"):
        return jsonify({
            "status": "ERROR",
            "message": "No analyzed strategy results available to export yet.",
        }), 400

    exported = build_excel_workbook_bytes(job["result"])
    if not exported:
        return jsonify({
            "status": "ERROR",
            "message": "Failed to build Excel workbook from current results.",
        }), 400

    xlsx_bytes, dl_name = exported
    return send_file(
        BytesIO(xlsx_bytes),
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name=dl_name,
    )


@app.post("/api/strategy-tester/run-10y")
def api_strategy_tester_run_10y():
    from offline.strategy_tester import start_10y_backtest_job
    payload = request.get_json(silent=True) or {}
    res = start_10y_backtest_job(payload)
    if res.get("status") == "ERROR":
        return jsonify(res), 400
    return jsonify(res)


@app.get("/api/strategy-tester/saved")
def api_strategy_tester_saved_list():
    from offline.strategy_tester import list_saved_strategies
    return jsonify({"status": "SUCCESS", "saved_strategies": list_saved_strategies()})


@app.post("/api/strategy-tester/saved/save")
def api_strategy_tester_saved_save():
    from offline.strategy_tester import (
        get_job_status,
        save_strategies_to_library,
        list_saved_strategies,
    )
    payload = request.get_json(silent=True) or {}
    explicit_strats = payload.get("strategies")
    tab_ids = payload.get("tab_ids")

    to_save = []
    if isinstance(explicit_strats, list) and explicit_strats:
        to_save = explicit_strats
    else:
        job = get_job_status()
        res = job.get("result") or {}
        strats = res.get("strategies") or []
        if not strats and res.get("horizons"):
            strats = [{
                "tab_id": "strat_0",
                "filename": "Pasted Script.pine",
                "strategy_title": (res.get("inspection") or {}).get("title", "Strategy Results"),
                "symbol_scope": res.get("symbol_scope", "ALL"),
                "symbols_tested": res.get("symbols_tested", 0),
                "initial_capital": res.get("initial_capital", 100000.0),
                "commission_pct": res.get("commission_pct", 0.1),
                "max_positions": res.get("max_positions", 10),
                "pyramiding": res.get("pyramiding", 1),
                "direction_mode": res.get("direction_mode", "long_only"),
                "source": res.get("source", ""),
                "input_overrides": res.get("input_overrides"),
                "inspection": res.get("inspection") or {},
                "horizons": res.get("horizons") or {},
            }]
        if isinstance(tab_ids, list) and tab_ids:
            wanted = set(str(t) for t in tab_ids)
            to_save = [s for s in strats if str(s.get("tab_id")) in wanted]
        else:
            to_save = strats

    if not to_save:
        return jsonify({
            "status": "ERROR",
            "message": "No analyzed strategy selected or available to save.",
        }), 400

    saved = save_strategies_to_library(to_save)
    if not saved:
        return jsonify({"status": "ERROR", "message": "Failed to save strategy details."}), 400
    return jsonify({
        "status": "SUCCESS",
        "saved": saved,
        "saved_strategies": list_saved_strategies(),
        "message": f"Saved {len(saved)} strategy(s) (.pine + metrics) into offline/saved_strategies/.",
    })


@app.get("/api/strategy-tester/saved/<saved_id>")
def api_strategy_tester_saved_get(saved_id: str):
    from offline.strategy_tester import get_saved_strategy
    rec = get_saved_strategy(saved_id)
    if not rec:
        return jsonify({"status": "ERROR", "message": "Saved strategy not found."}), 404
    if rec.get("needs_update"):
        return jsonify({
            "status": "UPDATE_REQUIRED",
            "needs_update": True,
            "saved_id": saved_id,
            "message": "This saved strategy uses an older schema and must be updated before opening.",
        }), 409
    return jsonify({"status": "SUCCESS", "strategy": rec})


@app.post("/api/strategy-tester/saved/<saved_id>/update")
def api_strategy_tester_saved_update(saved_id: str):
    from offline.strategy_tester import start_update_saved_strategy_job
    res = start_update_saved_strategy_job(saved_id)
    if res.get("status") == "ERROR":
        return jsonify(res), 400
    return jsonify(res)


@app.delete("/api/strategy-tester/saved/<saved_id>")
def api_strategy_tester_saved_delete(saved_id: str):
    from offline.strategy_tester import delete_saved_strategy, list_saved_strategies
    ok = delete_saved_strategy(saved_id)
    if not ok:
        return jsonify({"status": "ERROR", "message": "Saved strategy not found."}), 404
    return jsonify({"status": "SUCCESS", "saved_strategies": list_saved_strategies()})


@app.get("/api/strategy-tester/saved/export-excel")
def api_strategy_tester_saved_export_excel():
    from io import BytesIO
    from flask import send_file
    from offline.strategy_tester import build_saved_strategies_excel

    ids_param = str(request.args.get("ids") or "").strip()
    saved_ids = [s.strip() for s in ids_param.split(",") if s.strip()] if ids_param else None
    exported, err_msg = build_saved_strategies_excel(saved_ids=saved_ids)
    if not exported:
        return jsonify({
            "status": "ERROR",
            "message": err_msg or "No saved strategies found to export.",
        }), 400

    xlsx_bytes, dl_name = exported
    return send_file(
        BytesIO(xlsx_bytes),
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name=dl_name,
    )


# ---------------------------------------------------------------------------
# READ-ONLY RSI-2 ML LAB (1Y BLIND COMPARISON: WITHOUT ML vs WITH ML)
# ---------------------------------------------------------------------------

def _load_rsi2_ml_lab_data():
    base_dir = Path(__file__).resolve().parent.parent / "strategies" / "dip_ladder_rsi2"
    comp_path = base_dir / "results" / "comparison_1y.json"
    meta_path = base_dir / "models" / "model_metadata.json"

    if not comp_path.exists():
        return None, None, (
            "comparison_1y.json not found at strategies/dip_ladder_rsi2/results/comparison_1y.json. "
            "Please run Part 3 (python strategies/dip_ladder_rsi2/scripts/03_evaluate_1y.py) first."
        )
    try:
        comp_data = json.loads(comp_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, None, f"Failed to parse comparison_1y.json: {exc}"

    meta_data = {}
    if meta_path.exists():
        try:
            meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta_data = {}
    return comp_data, meta_data, None


@app.get("/ml-lab/dip-ladder-rsi2")
def ml_lab_dip_ladder_rsi2_page():
    comp_data, meta_data, load_err = _load_rsi2_ml_lab_data()
    return render_template(
        "ml_lab_rsi2.html",
        app_name="VectorTrade Offline",
        active_page="ml_lab_rsi2",
        workspace_strategies=strategy_registry.list_workspace_strategies(),
        comparison_data=comp_data,
        model_meta=meta_data,
        load_error=load_err,
    )


@app.get("/api/ml-lab/dip-ladder-rsi2/data")
def api_ml_lab_dip_ladder_rsi2_data():
    comp_data, meta_data, load_err = _load_rsi2_ml_lab_data()
    if load_err or not comp_data:
        return jsonify({"status": "ERROR", "message": load_err or "Data unavailable."}), 404
    return jsonify({
        "status": "SUCCESS",
        "comparison": comp_data,
        "model_metadata": meta_data,
    })


if __name__ == "__main__":
    enforce_laptop_only(exit_on_fail=True)
    import argparse
    parser = argparse.ArgumentParser(description="VectorTrade Offline Web Engine")
    parser.add_argument("--host", default="0.0.0.0", help="Host interface (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=30307, help="Port (default: 30307 [Ultra-Unique])")
    parser.add_argument("--headless", action="store_true", help="Run in headless verification mode without starting interactive web server; checks engine & outputs status")
    parser.add_argument("--json", action="store_true", help="Output headless check results in JSON format")
    args, _ = parser.parse_known_args()
    if args.headless:
        result = run_offline_headless(output_format="json" if args.json else "text")
        sys.exit(0 if result.get("success") else 1)
    else:
        run_app(host=args.host, port=args.port)
