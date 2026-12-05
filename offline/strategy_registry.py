"""
VectorTrade - Scalable Multi-Strategy Registry & Switch Coordinator
Provides a unified, adaptive plugin-like registry so adding any new strategy automatically
populates the Offline Home page, Primary Navigation, Strategy Tabs, ON/OFF Sync Switch,
and Live ML Inference routing without modifying core app or template code.

Toggle Persistence:
- Syncs `enabled` state across:
  1) strategies/<id>/config.json (and linked StrategyManager IDs such as global_regime / ma50_setup)
  2) data_store/strategy_settings.json (read by Offline Daily Analyzer & Online MegaBull guard)
  3) MongoDB Atlas `strategy_settings` collection (best-effort non-blocking sync for Online server)
"""

from __future__ import annotations
import sys
import json
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("VectorTrade.StrategyRegistry")

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from offline import json_manager
from offline import global_strategy_service
from offline import ma50_strategy_service
from offline import pair_live_service
from strategies.manager import StrategyManager

STRATEGY_SETTINGS_FILE = BASE_DIR / "data_store" / "strategy_settings.json"


def _default_ma50_state() -> Dict[str, Any]:
    return json_manager.read_json_file(
        BASE_DIR / "data_store" / "strategies" / "ma50" / "state.json", default_val={}
    ) or {}


def _default_ma50_results() -> Dict[str, Any]:
    return json_manager.read_json_file(
        BASE_DIR / "data_store" / "strategies" / "ma50" / "results.json", default_val={}
    ) or {}


def _default_pair_failed_state() -> Dict[str, Any]:
    from core.strategies.pair_backtest_suite import _read_json, SUITE_SUMMARY_PATH
    data = _read_json(SUITE_SUMMARY_PATH, default={}) or {}
    return {
        "manipulation_status": "COMPLETED" if data else "NOT_RUN",
        "last_manipulation_date": str(data.get("generated_at", ""))[:10] if data else "",
        "training_status": "BACKTEST_ONLY",
        "last_trained_date": str(data.get("generated_at", ""))[:10] if data else "",
    }


def _default_pair_failed_results() -> Dict[str, Any]:
    from core.strategies.pair_backtest_suite import get_pair_strategy_backtest
    bt4 = get_pair_strategy_backtest("s4", "1y")
    s4 = bt4.get("summary", {}) if isinstance(bt4, dict) else {}
    return {
        "model_version": "4.0.0",
        "last_trained_date": str(bt4.get("generated_at", ""))[:10] if bt4 else "",
        "test_start_date": s4.get("start_date"),
        "test_end_date": s4.get("end_date"),
        "summary": {
            "end_of_year_gain_pct": s4.get("net_return_pct"),
            "max_drawdown_pct": s4.get("max_drawdown_pct"),
            "up_win_rate_pct": s4.get("win_rate_pct"),
            "sim_total_trades": s4.get("total_trades"),
        } if s4 else {},
    }


def _default_pairs_state() -> Dict[str, Any]:
    local_state = json_manager.read_json_file(
        BASE_DIR / "data_store" / "strategies" / "pairs" / "state.json", default_val={}
    ) or {}
    from core.strategies.pair_backtest_suite import get_pair_strategy_backtest
    bt1 = get_pair_strategy_backtest("s1", "1y")
    gen_date = str(bt1.get("generated_at", ""))[:10] if isinstance(bt1, dict) and bt1 else ""
    return {
        "manipulation_status": local_state.get("status") or ("COMPLETED" if gen_date else "NOT_RUN"),
        "last_manipulation_date": local_state.get("last_scan_date") or gen_date,
        "training_status": "COMPLETED" if gen_date else "BACKTEST_ONLY",
        "last_trained_date": gen_date or local_state.get("last_scan_date") or "",
    }


def _default_pairs_results() -> Dict[str, Any]:
    from core.strategies.pair_backtest_suite import get_pair_strategy_backtest
    bt1 = get_pair_strategy_backtest("s1", "1y")
    s1 = bt1.get("summary", {}) if isinstance(bt1, dict) else {}
    trades = bt1.get("trades", []) if isinstance(bt1, dict) else []
    win_pnls = [float(t["net_pnl_pct"]) for t in trades if float(t.get("net_pnl_pct", 0.0)) > 0.0]
    loss_pnls = [abs(float(t["net_pnl_pct"])) for t in trades if float(t.get("net_pnl_pct", 0.0)) < 0.0]
    avg_win = round(sum(win_pnls) / len(win_pnls), 2) if win_pnls else None
    avg_loss = round(sum(loss_pnls) / len(loss_pnls), 2) if loss_pnls else None

    return {
        "model_version": s1.get("version", "1.0.0") if s1 else "1.0.0",
        "last_trained_date": str(bt1.get("generated_at", ""))[:10] if isinstance(bt1, dict) and bt1 else "",
        "test_start_date": s1.get("start_date"),
        "test_end_date": s1.get("end_date"),
        "summary": {
            "end_of_year_gain_pct": s1.get("net_return_pct"),
            "max_drawdown_pct": s1.get("max_drawdown_pct"),
            "up_win_rate_pct": s1.get("win_rate_pct"),
            "sim_total_trades": s1.get("total_trades"),
            "avg_predicted_upside_pct": avg_win,
            "avg_pred_sl_pct": avg_loss,
        } if s1 else {},
    }


def _default_weekly_snapback_state() -> Dict[str, Any]:
    from core.strategies.weekly_snapback import get_weekly_snapback_summary
    summary = get_weekly_snapback_summary()
    return {
        "manipulation_status": "COMPLETED" if summary else "NOT_RUN",
        "last_manipulation_date": str(summary.get("generated_at", ""))[:10] if summary else "",
        "training_status": "BACKTEST_ONLY",
        "last_trained_date": str(summary.get("generated_at", ""))[:10] if summary else "",
    }


def _default_weekly_snapback_results() -> Dict[str, Any]:
    from core.strategies.weekly_snapback import get_weekly_snapback_backtest
    bt1 = get_weekly_snapback_backtest("1y")
    s1 = bt1.get("summary", {}) if isinstance(bt1, dict) else {}
    return {
        "model_version": "1.0.0",
        "last_trained_date": str(bt1.get("generated_at", ""))[:10] if bt1 else "",
        "test_start_date": s1.get("start_date"),
        "test_end_date": s1.get("end_date"),
        "summary": {
            "end_of_year_gain_pct": s1.get("net_return_pct"),
            "max_drawdown_pct": s1.get("max_drawdown_pct"),
            "up_win_rate_pct": s1.get("win_rate_pct"),
            "sim_total_trades": s1.get("total_trades"),
        } if s1 else {},
    }


def _default_weekly_snapback_live() -> Dict[str, Any]:
    from core.strategies.weekly_snapback import get_weekly_snapback_live_setups
    live = get_weekly_snapback_live_setups()
    return {
        "signal_date": live.get("latest_date", "Not Run"),
        "up_signals": live.get("setups", []),
    } if isinstance(live, dict) else {}


def _default_ema200_macd_state() -> Dict[str, Any]:
    from core.strategies.ema200_macd import get_ema200_macd_summary
    summary = get_ema200_macd_summary()
    return {
        "manipulation_status": "COMPLETED" if summary else "NOT_RUN",
        "last_manipulation_date": str(summary.get("generated_at", ""))[:10] if summary else "",
        "training_status": "BACKTEST_ONLY",
        "last_trained_date": str(summary.get("generated_at", ""))[:10] if summary else "",
    }


def _default_ema200_macd_results() -> Dict[str, Any]:
    from core.strategies.ema200_macd import get_ema200_macd_backtest
    bt1 = get_ema200_macd_backtest("1y")
    s1 = bt1.get("summary", {}) if isinstance(bt1, dict) else {}
    return {
        "model_version": "1.0.0",
        "last_trained_date": str(bt1.get("generated_at", ""))[:10] if bt1 else "",
        "test_start_date": s1.get("start_date"),
        "test_end_date": s1.get("end_date"),
        "summary": {
            "end_of_year_gain_pct": s1.get("net_return_pct"),
            "max_drawdown_pct": s1.get("max_drawdown_pct"),
            "up_win_rate_pct": s1.get("win_rate_pct"),
            "sim_total_trades": s1.get("total_trades"),
        } if s1 else {},
    }


def _default_ema200_macd_live() -> Dict[str, Any]:
    from core.strategies.ema200_macd import get_ema200_macd_live_setups
    live = get_ema200_macd_live_setups()
    return {
        "signal_date": live.get("latest_date", "Not Run"),
        "up_signals": live.get("triggered_setups", []),
    } if isinstance(live, dict) else {}


def _default_ma_regime_sop_state() -> Dict[str, Any]:
    from core.strategies.ma_regime_sop import get_ma_regime_sop_summary
    summary = get_ma_regime_sop_summary()
    return {
        "manipulation_status": "COMPLETED" if summary else "NOT_RUN",
        "last_manipulation_date": str(summary.get("generated_at", ""))[:10] if summary else "",
        "training_status": "BACKTEST_ONLY",
        "last_trained_date": str(summary.get("generated_at", ""))[:10] if summary else "",
    }


def _default_ma_regime_sop_results() -> Dict[str, Any]:
    from core.strategies.ma_regime_sop import get_ma_regime_sop_backtest
    bt1 = get_ma_regime_sop_backtest("1y")
    s1 = bt1.get("summary", {}) if isinstance(bt1, dict) else {}
    return {
        "model_version": "1.0.0",
        "last_trained_date": str(bt1.get("generated_at", ""))[:10] if bt1 else "",
        "test_start_date": s1.get("start_date"),
        "test_end_date": s1.get("end_date"),
        "summary": {
            "end_of_year_gain_pct": s1.get("net_return_pct"),
            "max_drawdown_pct": s1.get("max_drawdown_pct"),
            "up_win_rate_pct": s1.get("win_rate_pct"),
            "sim_total_trades": s1.get("total_trades"),
        } if s1 else {},
    }


def _default_ma_regime_sop_live() -> Dict[str, Any]:
    from core.strategies.ma_regime_sop import get_ma_regime_sop_live_setups
    live = get_ma_regime_sop_live_setups()
    return {
        "signal_date": live.get("latest_date", "Not Run"),
        "up_signals": live.get("active_setups", []),
    } if isinstance(live, dict) else {}


# Core adaptive strategy definitions — new strategies can register via register_strategy(...)
STRATEGY_SPECS: List[Dict[str, Any]] = [
    {
        "strategy_id": "global",
        "name": "Global Strategy",
        "subtitle": "5-Year Multi-Model Consensus Swing Engine (UP / DOWN / NEUTRAL)",
        "route": "/global",
        "status": "active",
        "default_enabled": True,
        "show_on_home": True,
        "show_in_nav": True,
        "archived_failed": False,
        "linked_manager_ids": ["global", "global_regime"],
        "data_dir": "5_year_data/strategies/global/",
        "models_dir": "models/global_models/",
        "get_state": global_strategy_service.get_global_state,
        "get_results": global_strategy_service.get_global_results,
        "get_live": lambda: global_strategy_service.get_global_live_predictions("global")
        if hasattr(global_strategy_service, "get_global_live_predictions")
        else {},
        "run_live": lambda: global_strategy_service.run_global_live_inference(variant="global")
        if hasattr(global_strategy_service, "run_global_live_inference")
        else {"status": "ERROR", "message": "Live ML inference not available"},
    },
    {
        "strategy_id": "global2",
        "name": "Global Strategy 2",
        "subtitle": "10-Year History Multi-Model Consensus Swing Engine (UP / DOWN / NEUTRAL)",
        "route": "/failed-strategies/global2",
        "legacy_route": "/global2",
        "status": "archived_failed",
        "default_enabled": False,
        "show_on_home": False,
        "show_in_nav": False,
        "archived_failed": True,
        "linked_manager_ids": ["global2"],
        "data_dir": "stocks_past_data/strategies/global2/",
        "models_dir": "models/global2_models/",
        "get_state": lambda: global_strategy_service.get_global_state("global2"),
        "get_results": lambda: global_strategy_service.get_global_results("global2"),
        "get_live": lambda: global_strategy_service.get_global_live_predictions("global2")
        if hasattr(global_strategy_service, "get_global_live_predictions")
        else {},
        "run_live": lambda: global_strategy_service.run_global_live_inference(variant="global2")
        if hasattr(global_strategy_service, "run_global_live_inference")
        else {"status": "ERROR", "message": "Live ML inference not available"},
    },
    {
        "strategy_id": "ma50",
        "name": "50MA Strategy",
        "subtitle": "50MA Trend + Lower Bollinger Setup Selector (Setups 1 / 2 / 3 · 14D Horizon)",
        "route": "/failed-strategies/ma50",
        "legacy_route": "/ma50",
        "status": "archived_failed",
        "default_enabled": False,
        "show_on_home": False,
        "show_in_nav": False,
        "archived_failed": True,
        "linked_manager_ids": ["ma50_setup"],
        "data_dir": "5_year_data/strategies/ma50/",
        "models_dir": "models/strategies/ma50/",
        "get_state": ma50_strategy_service.get_ma50_state,
        "get_results": ma50_strategy_service.get_ma50_results,
        "get_live": lambda: {},
        "run_live": lambda: {"status": "BACKTEST_ONLY", "message": "50MA Strategy live scanning is kept OFF for now."},
    },
    {
        "strategy_id": "weekly_snapback",
        "name": "One Percent A Week (1%/W)",
        "subtitle": "TASC 2026.03 Rule-Based Weekly Snapback (-1% Dip · +1% Next-Day Target · -0.5% BE · Friday EOD)",
        "route": "/failed-strategies/weekly-snapback",
        "legacy_route": "/weekly-snapback",
        "status": "archived_failed",
        "default_enabled": False,
        "show_on_home": False,
        "show_in_nav": False,
        "archived_failed": True,
        "linked_manager_ids": ["weekly_snapback"],
        "data_dir": "data/weekly_snapback/",
        "models_dir": "Pure Rule Backtest (No ML)",
        "get_state": _default_weekly_snapback_state,
        "get_results": _default_weekly_snapback_results,
        "get_live": _default_weekly_snapback_live,
        "run_live": lambda: {"status": "BACKTEST_ONLY", "message": "One Percent A Week (1%/W) is archived under Failed Strategies."},
    },
    {
        "strategy_id": "ema200_macd",
        "name": "EMA200 MACD",
        "subtitle": "Trend Filter + MACD(12,26,9) Cross · 2.5x ATR Stop · Next-Bar Open · 0.30% CNC Cost",
        "route": "/failed-strategies/ema200-macd",
        "legacy_route": "/ema200-macd",
        "status": "archived_failed",
        "default_enabled": False,
        "show_on_home": False,
        "show_in_nav": False,
        "archived_failed": True,
        "linked_manager_ids": ["ema200_macd"],
        "data_dir": "strategies/ema200_macd/data/",
        "models_dir": "Pure Rule Backtest (No ML)",
        "get_state": _default_ema200_macd_state,
        "get_results": _default_ema200_macd_results,
        "get_live": _default_ema200_macd_live,
        "run_live": lambda: {"status": "BACKTEST_ONLY", "message": "EMA200 MACD is archived under Failed Strategies."},
    },
    {
        "strategy_id": "ma_regime_sop",
        "name": "MA Regime SOP",
        "subtitle": "5-SMA (20/50/100/200/300) Bull/Bear Staged State Machine · 1.0x NSE Spot · 0.30% CNC Cost",
        "route": "/failed-strategies/ma-regime-sop",
        "legacy_route": "/ma-regime-sop",
        "status": "archived_failed",
        "default_enabled": False,
        "show_on_home": False,
        "show_in_nav": False,
        "archived_failed": True,
        "linked_manager_ids": ["ma_regime_sop"],
        "data_dir": "strategies/ma_regime_sop/data/",
        "models_dir": "Pure Rule State Machine (No ML)",
        "get_state": _default_ma_regime_sop_state,
        "get_results": _default_ma_regime_sop_results,
        "get_live": _default_ma_regime_sop_live,
        "run_live": lambda: {"status": "BACKTEST_ONLY", "message": "MA Regime SOP is archived under Failed Strategies."},
    },
    {
        "strategy_id": "pair_trading_failed",
        "name": "Pair Trading (S2 · S3 · S4)",
        "subtitle": "Archived Pair Trading Variants: Staged TP v2 (S2), Alpha Max v3 (S3), Risk-Engineered v4 (S4)",
        "route": "/failed-strategies/pairs",
        "legacy_route": "/pairs/s2",
        "status": "archived_failed",
        "default_enabled": False,
        "show_on_home": False,
        "show_in_nav": False,
        "archived_failed": True,
        "linked_manager_ids": ["pair_trading_failed"],
        "data_dir": "data/pair_stat_arb_v4/",
        "models_dir": "Archived Variants (v2 / v3 / v4)",
        "get_state": _default_pair_failed_state,
        "get_results": _default_pair_failed_results,
        "get_live": lambda: {},
        "run_live": lambda: {"status": "BACKTEST_ONLY", "message": "Pair Trading S2, S3, and S4 are archived under Failed Strategies."},
    },
    {
        "strategy_id": "pairs",
        "name": "Pair Trading",
        "subtitle": "Cointegrated Sector Spread Mean-Reversion Engine (S1 · |Z| ≥ 2.0)",
        "route": "/pairs",
        "status": "active",
        "default_enabled": True,
        "show_on_home": True,
        "show_in_nav": True,
        "archived_failed": False,
        "linked_manager_ids": ["pair_trading", "pairs"],
        "data_dir": "5_year_data/strategies/pairs/",
        "models_dir": "Cointegrated Stat-Arb S1",
        "get_state": _default_pairs_state,
        "get_results": _default_pairs_results,
        "get_live": pair_live_service.get_pair_s1_live_signals,
        "run_live": pair_live_service.run_pair_s1_live_scan,
    },
]


def register_strategy(spec: Dict[str, Any]) -> None:
    """Allows any future strategy module to register dynamically without modifying UI/app boilerplate."""
    sid = str(spec["strategy_id"]).strip().lower()
    for idx, existing in enumerate(STRATEGY_SPECS):
        if existing["strategy_id"] == sid:
            STRATEGY_SPECS[idx] = spec
            return
    STRATEGY_SPECS.append(spec)


def _read_settings_map() -> Dict[str, bool]:
    raw = json_manager.read_json_file(STRATEGY_SETTINGS_FILE, default_val={}) or {}
    return {str(k): bool(v) for k, v in raw.items()}


def _write_settings_map(settings: Dict[str, bool]) -> None:
    json_manager.write_json_file(STRATEGY_SETTINGS_FILE, settings)


def is_strategy_active(strategy_id: str) -> bool:
    """Checks authoritative enabled status from strategy_settings.json + StrategyManager."""
    spec = get_strategy_spec(strategy_id)
    if not spec:
        return StrategyManager.is_strategy_enabled(strategy_id)
    settings = _read_settings_map()
    if strategy_id in settings:
        return bool(settings[strategy_id])
    for linked_id in spec.get("linked_manager_ids", []):
        if linked_id in settings:
            return bool(settings[linked_id])
    return bool(spec.get("default_enabled", False))


def get_strategy_spec(strategy_id: str) -> Optional[Dict[str, Any]]:
    sid = str(strategy_id or "").strip().lower()
    for spec in STRATEGY_SPECS:
        if spec["strategy_id"] == sid or sid in [m.lower() for m in spec.get("linked_manager_ids", [])]:
            return spec
    return None


def _sync_mongo_settings_async(settings: Dict[str, bool]) -> None:
    """Best-effort async sync to MongoDB `strategy_settings` collection so Online server stays synchronized."""
    def _worker():
        try:
            from online.db import db_manager
            col = db_manager.get_collection("strategy_settings")
            col.update_one(
                {"_id": "global_switches"},
                {
                    "$set": {
                        "switches": settings,
                        "updated_at": datetime.now().isoformat(),
                    }
                },
                upsert=True,
            )
        except Exception as e:
            logger.debug(f"Non-blocking Mongo strategy switch sync skipped: {e}")

    threading.Thread(target=_worker, daemon=True, name="VectorTrade-SwitchSync").start()


def set_strategy_active(strategy_id: str, enabled: bool) -> Dict[str, Any]:
    """
    Toggles a strategy ON/OFF atomically across config.json, StrategyManager,
    data_store/strategy_settings.json, and MongoDB Atlas (for Online coordination).
    """
    spec = get_strategy_spec(strategy_id)
    if not spec:
        ok = StrategyManager.set_strategy_enabled(strategy_id, bool(enabled))
        if not ok:
            return {"status": "ERROR", "message": f"Strategy '{strategy_id}' not found."}
        return {"status": "SUCCESS", "strategy_id": strategy_id, "enabled": bool(enabled)}

    sid = spec["strategy_id"]
    target = bool(enabled)

    settings = _read_settings_map()
    settings[sid] = target
    for linked in spec.get("linked_manager_ids", []):
        settings[linked] = target
        try:
            StrategyManager.set_strategy_enabled(linked, target)
        except Exception:
            pass

    # Persist directly inside strategies/<sid>/config.json if present
    cfg_path = BASE_DIR / "strategies" / sid / "config.json"
    if cfg_path.exists():
        cfg = json_manager.read_json_file(cfg_path, default_val=None)
        if isinstance(cfg, dict):
            cfg["enabled"] = target
            json_manager.write_json_file(cfg_path, cfg)

    _write_settings_map(settings)
    StrategyManager.initialize(force_reload=True)
    _sync_mongo_settings_async(settings)

    return {
        "status": "SUCCESS",
        "strategy_id": sid,
        "name": spec["name"],
        "enabled": target,
        "message": (
            f"{spec['name']} switched ON (enabled for live ML analysis & Online execution)."
            if target
            else f"{spec['name']} switched OFF (excluded from daily ML analysis & Online execution)."
        ),
    }


def list_workspace_strategies() -> List[Dict[str, Any]]:
    """Returns rich runtime metadata & real backtest KPIs for all registered strategies."""
    items: List[Dict[str, Any]] = []
    for spec in STRATEGY_SPECS:
        sid = spec["strategy_id"]
        st = spec["get_state"]() if callable(spec.get("get_state")) else {}
        res = spec["get_results"]() if callable(spec.get("get_results")) else {}
        live = spec["get_live"]() if callable(spec.get("get_live")) else {}
        summary = res.get("summary", {}) if isinstance(res, dict) else {}

        items.append({
            "strategy_id": sid,
            "name": spec["name"],
            "subtitle": spec["subtitle"],
            "route": spec["route"],
            "legacy_route": spec.get("legacy_route"),
            "status": spec["status"],
            "enabled": is_strategy_active(sid),
            "show_on_home": bool(spec.get("show_on_home", True)),
            "show_in_nav": bool(spec.get("show_in_nav", True)),
            "archived_failed": bool(spec.get("archived_failed", False)),
            "data_dir": spec["data_dir"],
            "models_dir": spec["models_dir"],
            "model_version": res.get("model_version") or st.get("model_version") or ("1.0.0" if spec["status"] != "active" else "3.0.0"),
            "last_trained_date": res.get("last_trained_date") or st.get("last_trained_date") or "Not Trained",
            "last_manipulation_date": st.get("last_manipulation_date") or "Not Run",
            "test_window": f"{res.get('test_start_date')} to {res.get('test_end_date')}" if res.get("test_start_date") else "--",
            "end_of_year_gain_pct": summary.get("end_of_year_gain_pct"),
            "max_drawdown_pct": summary.get("max_drawdown_pct"),
            "up_win_rate_pct": summary.get("up_win_rate_pct"),
            "sim_total_trades": summary.get("sim_total_trades"),
            "avg_pred_sl_pct": summary.get("avg_pred_sl_pct"),
            "avg_predicted_upside_pct": summary.get("avg_predicted_upside_pct"),
            "live_signals_date": live.get("signal_date", "Not Run"),
            "live_up_count": len(live.get("up_signals", [])) if isinstance(live, dict) else 0,
        })
    return items


def run_live_ml_inference_for_enabled_strategies() -> Dict[str, Any]:
    """
    Runs ONLY real `.pkl` ML model inference against latest raw OHLCV data for all strategies
    whose Home switch is ON. Completely ignores static results.json files.
    """
    ran: List[Dict[str, Any]] = []
    skipped: List[str] = []

    for spec in STRATEGY_SPECS:
        sid = spec["strategy_id"]
        if not is_strategy_active(sid):
            skipped.append(sid)
            continue
        if spec["status"] != "active":
            skipped.append(sid)
            continue
        runner = spec.get("run_live")
        if callable(runner):
            res = runner()
            ran.append({"strategy_id": sid, "name": spec["name"], "result": res})

    return {
        "status": "SUCCESS",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "executed_strategies": ran,
        "skipped_disabled_or_pending": skipped,
    }
