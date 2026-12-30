"""
VectorTrade - Live Full-Time Market & Order Synchronization Engine
Continuously fetches real-time prices (LTP), synchronizes order lifecycle statuses
(AMO, Pending, Running Bought/Short, Completed), places automated bracket orders (Target & SL),
and updates MongoDB Atlas live state collections.
"""

import os
import sys
import time
import socket
import asyncio
import logging
import threading
from typing import Dict, Any, List, Optional, Set
from datetime import datetime

logger = logging.getLogger("VectorTrade.LiveSyncWorker")
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] [LiveSync] %(message)s'))
    logger.addHandler(ch)
logger.setLevel(logging.INFO)

from online.services.megabull_service import megabull_service
from online.services.orders_service import orders_service
from online.db import db_manager
from core.schedule_utils import (
    get_ist_now,
    get_ist_today,
    is_execution_date_due,
    is_nse_market_open,
    get_market_cache_window_key,
)


class OrderLifecycleStage:
    """Explicit lifecycle stages for VectorTrade orders."""
    WILL_BE_PUT_AMO = "WILL_BE_PUT_AMO"                     # Queued off-market for 09:15 IST
    PENDING = "PENDING"                                     # Submitted to MegaBull, awaiting price trigger
    RUNNING_BOUGHT = "RUNNING_BOUGHT"                       # Filled long position active in portfolio
    RUNNING_SHORT_SELLED = "RUNNING_SHORT_SELLED"           # Filled short position active in portfolio
    COMPLETED_BOUGHT_TO_SOLD = "COMPLETED_BOUGHT_TO_SOLD"   # Round-trip closed: Bought -> Sold
    COMPLETED_SHORT_TO_COVERED = "COMPLETED_SHORT_TO_COVERED" # Round-trip closed: Short -> Covered


class LiveSyncWorker:
    """
    Full-time worker daemon that:
    1. Fetches and caches live prices (LTP) from MegaBull.
    2. Syncs orders lifecycle across the 4 key stages:
       - Will be put AMO (staged off-market)
       - Pending (order submitted to MegaBull, limit price not yet hit)
       - Order bought or short selled (running holding)
       - Completed (bought -> sold, or short sell -> covered)
    3. Automates Bracket Orders (Target & Stoploss) upon execution.
    4. Handles 1-day expiry by re-arming Target & SL next morning.
    5. Syncs live portfolio balance and P&L state to MongoDB Atlas.
    """

    def __init__(self, interval_seconds: int = 12):
        self.interval_seconds = interval_seconds
        self.is_running = False
        self._stop_requested = False
        self._tick_lock = threading.Lock()
        self._owner_id = f"{socket.gethostname()}:{os.getpid()}:{id(self)}"
        self.last_sync_time: Optional[str] = None
        self.sync_count: int = 0
        self.last_error: Optional[str] = None
        self.price_cache: Dict[str, Dict[str, Any]] = {}
        self._price_timestamps: Dict[str, float] = {}
        self._startup_reconciled: bool = False
        self.last_summary: Dict[str, Any] = {}
        self._monitored_symbols: Set[str] = set()
        self._exiting_symbols: Set[str] = set()
        self._last_closed_sync_win: str = ""
        self._last_csv_save_ts: float = 0.0
        self._last_csv_save_win: str = ""

    def _is_real_mongo_col(self, col: Any) -> bool:
        """Returns True only for an actual PyMongo collection (not Mock/None)."""
        if col is None or getattr(db_manager, "_mock_mode", False):
            return False
        tname = type(col).__name__
        return "Mock" not in tname and hasattr(col, "find_one_and_update")

    def _acquire_distributed_tick_lock(self, ttl_seconds: float = 90.0) -> bool:
        """Best-effort MongoDB lease across worker processes without breaking mock tests."""
        col = getattr(db_manager, "system_state", None)
        if not self._is_real_mongo_col(col):
            return True
        now_ts = time.time()
        exp_ts = now_ts + float(ttl_seconds)
        try:
            res = col.find_one_and_update(
                {
                    "_id": "lock_live_sync",
                    "$or": [
                        {"expires_at": {"$lte": now_ts}},
                        {"owner": self._owner_id},
                        {"expires_at": {"$exists": False}},
                    ],
                },
                {"$set": {"owner": self._owner_id, "acquired_at": now_ts, "expires_at": exp_ts}},
                upsert=True,
                return_document=True,
            )
            return isinstance(res, dict) and res.get("owner") == self._owner_id
        except Exception:
            # DuplicateKeyError when another live process currently holds the unexpired lease
            return False

    def _release_distributed_tick_lock(self) -> None:
        col = getattr(db_manager, "system_state", None)
        if not self._is_real_mongo_col(col):
            return
        try:
            col.delete_one({"_id": "lock_live_sync", "owner": self._owner_id})
        except Exception:
            pass

    def get_status(self) -> Dict[str, Any]:
        """Returns the current operational status of the live sync worker."""
        return {
            "is_running": self.is_running,
            "interval_seconds": self.interval_seconds,
            "last_sync_time": self.last_sync_time,
            "sync_count": self.sync_count,
            "cached_symbols_count": len(self.price_cache),
            "monitored_symbols_count": len(self._monitored_symbols),
            "last_error": self.last_error,
            "last_summary": self.last_summary,
            "market_open": megabull_service.is_market_open()
        }

    def stop(self):
        """Requests graceful shutdown of the worker loop."""
        self._stop_requested = True
        self.is_running = False
        logger.info("LiveSyncWorker stop requested.")

    def fetch_and_update_prices(self, symbols: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Gathers symbols from active holdings, pending orders, staged orders, and MongoDB watchlist,
        fetches their latest traded prices (LTP) from MegaBull, and updates the MongoDB `live_quotes` collection.
        """
        target_symbols: Set[str] = set(symbols) if symbols else set()

        if not target_symbols:
            # 1. From active holdings
            try:
                for h in megabull_service.get_holdings(enrich_ltp=False):
                    sym = str(h.get("symbol", "")).strip().upper()
                    if sym:
                        target_symbols.add(sym)
            except Exception as e:
                logger.debug(f"Could not load holdings for price fetch: {e}")

            # 2. From open orders
            try:
                for po in megabull_service.get_orders().get("open", []):
                    sym = str(po.get("instrumentName", po.get("symbol", ""))).strip().upper()
                    if sym:
                        target_symbols.add(sym)
            except Exception as e:
                logger.debug(f"Could not load open orders for price fetch: {e}")

            # 3. From MongoDB staged orders
            try:
                if db_manager.staged_orders is not None:
                    for doc in db_manager.staged_orders.find({"status": {"$in": ["STAGED_OFFMARKET", "PENDING", "ACTIVE"]}}):
                        sym = str(doc.get("symbol", "")).strip().upper()
                        if sym:
                            target_symbols.add(sym)
            except Exception as e:
                logger.debug(f"Could not load staged orders for price fetch: {e}")

            # 4. Only pull watchlist symbols if no active holdings, open orders, or staged orders exist
            if not target_symbols:
                try:
                    if db_manager.signals_watchlist is not None:
                        for doc in db_manager.signals_watchlist.find({}, {"symbol": 1}).limit(10):
                            sym = str(doc.get("symbol", "")).strip().upper()
                            if sym:
                                target_symbols.add(sym)
                except Exception as e:
                    logger.debug(f"Could not load signals watchlist for price fetch: {e}")

        # Baseline fallback list if nothing active
        if not target_symbols:
            target_symbols = {"RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "BHARTIARTL", "TATAMOTORS"}

        self._monitored_symbols = target_symbols
        quotes = megabull_service.fetch_live_quotes(list(target_symbols))

        # Update in-memory price cache with freshness timestamps
        now_ts = time.time()
        for sym, q in quotes.items():
            self.price_cache[sym] = q
            if float(q.get("ltp", 0.0) or 0.0) > 0:
                self._price_timestamps[sym] = now_ts

        return {
            "status": "SUCCESS",
            "updated_count": len(quotes),
            "quotes": quotes
        }

    def _fetch_yfinance_ltp(self, symbol: str) -> float:
        """Backup live price lookup via yfinance (.NS) when primary broker quote is unavailable/stale."""
        try:
            import yfinance as yf
            ticker = yf.Ticker(f"{symbol}.NS")
            fast = getattr(ticker, "fast_info", None)
            if fast is not None:
                px = float(fast.get("lastPrice") or fast.get("last_price") or 0.0)
                if px > 0:
                    return round(px, 2)
            hist = ticker.history(period="1d", interval="5m")
            if hist is not None and not hist.empty:
                px = float(hist["Close"].iloc[-1])
                if px > 0:
                    return round(px, 2)
        except Exception as e:
            logger.debug(f"Backup yfinance LTP failed for {symbol}: {e}")
        return 0.0

    def _get_fresh_ltp(self, symbol: str, holding: Dict[str, Any], max_age_seconds: float = 60.0) -> float:
        """
        Dual-source live price resolver (Primary: MegaBull holding/cache <= 60s, Backup: yfinance).
        Never falls back to entry_px so stale/missing quotes safely skip SL/TP triggers.
        """
        now_ts = time.time()
        # 1. Primary: holding LTP if explicitly provided and > 0
        h_ltp = float(holding.get("ltp") or 0.0)
        if h_ltp > 0:
            self._price_timestamps[symbol] = now_ts
            return h_ltp

        # 2. Primary cache if fresh
        cached_ltp = float(self.price_cache.get(symbol, {}).get("ltp") or 0.0)
        cached_ts = self._price_timestamps.get(symbol, 0.0)
        if cached_ltp > 0 and (now_ts - cached_ts) <= max_age_seconds:
            return cached_ltp

        # 3. Backup source: yfinance
        yf_ltp = self._fetch_yfinance_ltp(symbol)
        if yf_ltp > 0:
            self.price_cache[symbol] = {"ltp": yf_ltp, "source": "yfinance_backup"}
            self._price_timestamps[symbol] = now_ts
            return yf_ltp

        logger.warning(f"No fresh live price available for {symbol} (primary & backup failed). Skipping SL/TP check.")
        return 0.0

    def reconcile_startup_state(self) -> Dict[str, Any]:
        """
        Reconciles live MegaBull holdings with MongoDB staged_orders on startup or timeout recovery:
        1. ENTRY_SUBMITTED / NEEDS_RECONCILIATION / STAGED_OFFMARKET present in holdings -> promote to RUNNING.
        2. RUNNING / ACTIVE / EXIT_SUBMITTED absent from holdings -> promote to COMPLETED (ONLY if broker holdings API succeeded).
        3. Orphan MegaBull holdings missing from MongoDB -> create tracked RUNNING record with protective 2%/4% SL/TP.
        """
        timestamp_str = get_ist_now().strftime("%Y-%m-%d %H:%M:%S")
        promoted_running = 0
        promoted_completed = 0
        orphans_tracked = 0

        col_staged = db_manager.staged_orders
        if col_staged is None:
            self._startup_reconciled = True
            return {"status": "SKIPPED_NO_DB"}

        try:
            raw_holdings = megabull_service.get_holdings(enrich_ltp=False, force_refresh=True)
            health = megabull_service.get_api_health("holdings")
            holdings_ok = bool(health.get("ok", True)) if isinstance(health, dict) else True
            if not holdings_ok:
                logger.warning("Startup reconciliation deferred: MegaBull /api/holding/my unavailable.")
                return {"status": "DEFERRED_API_ERROR"}

            active_map = {
                str(h.get("symbol", "")).strip().upper(): h
                for h in raw_holdings if isinstance(h, dict) and int(h.get("qty", 0)) != 0
            }

            all_docs = list(col_staged.find({
                "status": {"$in": ["ENTRY_SUBMITTED", "NEEDS_RECONCILIATION", "STAGED_OFFMARKET", "AMO", "RUNNING", "ACTIVE", "FILLED", "EXIT_SUBMITTED"]}
            }))
            tracked_active_syms: Set[str] = set()

            for doc in all_docs:
                if doc.get("is_liquidation_order"):
                    continue
                d_id = doc.get("_id")
                d_sym = str(doc.get("symbol", "")).strip().upper()
                d_status = str(doc.get("status", "")).upper()

                if d_sym in active_map:
                    tracked_active_syms.add(d_sym)
                    if d_status in ("ENTRY_SUBMITTED", "NEEDS_RECONCILIATION", "STAGED_OFFMARKET", "AMO"):
                        h = active_map[d_sym]
                        avg_px = float(h.get("avg_buy_price") or h.get("avgBuyPrice") or h.get("priceAvg") or h.get("avg_price") or doc.get("price") or 0.0)
                        col_staged.update_one(
                            {"_id": d_id},
                            {"$set": {
                                "status": "RUNNING",
                                "fill_price": avg_px,
                                "price": avg_px,
                                "entry_price": avg_px,
                                "reconciled_at": timestamp_str,
                                "stage_reason": "Reconciled with live MegaBull holding"
                            }}
                        )
                        promoted_running += 1
                else:
                    if d_status in ("RUNNING", "ACTIVE", "FILLED", "EXIT_SUBMITTED"):
                        col_staged.update_one(
                            {"_id": d_id},
                            {"$set": {
                                "status": "COMPLETED",
                                "completed_at": timestamp_str,
                                "stage_reason": "Reconciled: holding closed on MegaBull"
                            }}
                        )
                        promoted_completed += 1

            # Track any orphan holdings in MegaBull not present in MongoDB
            for h_sym, h in active_map.items():
                if h_sym not in tracked_active_syms:
                    qty = int(h.get("qty", 0))
                    avg_px = float(h.get("avg_buy_price") or h.get("avgBuyPrice") or h.get("priceAvg") or h.get("avg_price") or 0.0)
                    is_long = qty > 0
                    sl_px = round(avg_px * (0.98 if is_long else 1.02), 2) if avg_px > 0 else 0.0
                    tgt_px = round(avg_px * (1.04 if is_long else 0.96), 2) if avg_px > 0 else 0.0
                    col_staged.update_one(
                        {"symbol": h_sym, "status": "RUNNING"},
                        {"$set": {
                            "symbol": h_sym,
                            "action": "BUY" if is_long else "SELL",
                            "quantity": abs(qty),
                            "price": avg_px,
                            "entry_price": avg_px,
                            "fill_price": avg_px,
                            "sl_price": sl_px,
                            "target_price": tgt_px,
                            "status": "RUNNING",
                            "is_orphan_reconciled": True,
                            "reconciled_at": timestamp_str
                        }},
                        upsert=True
                    )
                    orphans_tracked += 1

            self._startup_reconciled = True
            logger.info(
                f"Startup Reconciliation complete: promoted_running={promoted_running}, "
                f"promoted_completed={promoted_completed}, orphans_tracked={orphans_tracked}"
            )
            return {
                "status": "SUCCESS",
                "promoted_running": promoted_running,
                "promoted_completed": promoted_completed,
                "orphans_tracked": orphans_tracked
            }
        except Exception as e:
            logger.error(f"Startup reconciliation failed: {e}")
            return {"status": "ERROR", "error": str(e)}

    def sync_orders_lifecycle(self) -> Dict[str, Any]:
        """
        Synchronizes all order lifecycle states between MegaBull broker and MongoDB Atlas:
        1. WILL_BE_PUT_AMO: Check if market & execution window opened; handles liquidation FIRST
           (pausing Stage 1 in SQUARE_OFF_WITH_TRADE until armed=False; cancelling all staged entries
           in LIQUIDATE_ONLY), recovers stale locks, and executes Pair Trades ATOMICALLY (with Leg 1
           rollback if Leg 2 fails).
        2. PENDING: Checks if open broker order was filled on MegaBull; transitions to RUNNING.
        3. RUNNING (BOUGHT / SHORT SELLED): Calculates live P&L, places/re-arms brackets, triggers
           synthetic SL/TP exits (rolling out paired partner leg atomically too).
        4. COMPLETED: Trade exited (verified against healthy broker response); cancels opposing brackets,
           records completion metadata & Net P&L.
        """
        market_open = bool(megabull_service.is_market_open())
        exec_window_open = market_open
        if market_open and hasattr(megabull_service, "is_execution_window_open"):
            exec_window_open = bool(megabull_service.is_execution_window_open())
        now_ist = get_ist_now()
        timestamp_str = now_ist.strftime("%Y-%m-%d %H:%M:%S")
        today_ist_dt = get_ist_today()
        today_ist_str = today_ist_dt.strftime("%Y-%m-%d")

        # Pull live broker state (bypass short caches for execution accuracy)
        try:
            raw_holdings = megabull_service.get_holdings(enrich_ltp=True, force_refresh=True)
        except TypeError:
            raw_holdings = megabull_service.get_holdings(enrich_ltp=True)
        if not isinstance(raw_holdings, list):
            raw_holdings = []

        raw_positions: List[Dict[str, Any]] = []
        try:
            pos_res = megabull_service.get_positions(force_refresh=True)
            if isinstance(pos_res, list):
                raw_positions = pos_res
        except Exception:
            raw_positions = []

        try:
            raw_orders = megabull_service.get_orders(force_refresh=True)
        except TypeError:
            raw_orders = megabull_service.get_orders()
        if not isinstance(raw_orders, dict):
            raw_orders = {"open": [], "executed": []}
        open_orders = raw_orders.get("open", []) if isinstance(raw_orders.get("open"), list) else []
        executed_orders = raw_orders.get("executed", []) if isinstance(raw_orders.get("executed"), list) else []

        def _is_endpoint_ok(ep: str) -> bool:
            try:
                h_res = megabull_service.get_api_health(ep)
                if isinstance(h_res, dict) and "ok" in h_res:
                    return bool(h_res["ok"])
            except Exception:
                pass
            return True

        holdings_ok = _is_endpoint_ok("holdings")
        orders_ok = _is_endpoint_ok("orders")

        active_symbols_map: Dict[str, Dict[str, Any]] = {}
        for h in raw_holdings:
            if isinstance(h, dict) and int(h.get("qty", 0) or 0) != 0:
                hsym = str(h.get("symbol", h.get("instrumentName", ""))).strip().upper()
                if hsym:
                    active_symbols_map[hsym] = h
        for p in raw_positions:
            if isinstance(p, dict) and int(p.get("qty", 0) or 0) != 0:
                psym = str(p.get("instrumentName", p.get("symbol", ""))).strip().upper()
                if psym and psym not in active_symbols_map:
                    active_symbols_map[psym] = p

        # Track transitions
        amo_fired_count = 0
        pending_to_running_count = 0
        brackets_placed_count = 0
        completed_count = 0
        newly_submitted_symbols: Set[str] = set()
        orders_by_stage = {
            OrderLifecycleStage.WILL_BE_PUT_AMO: 0,
            OrderLifecycleStage.PENDING: 0,
            OrderLifecycleStage.RUNNING_BOUGHT: 0,
            OrderLifecycleStage.RUNNING_SHORT_SELLED: 0,
            OrderLifecycleStage.COMPLETED_BOUGHT_TO_SOLD: 0,
            OrderLifecycleStage.COMPLETED_SHORT_TO_COVERED: 0
        }

        # ------------------------------------------------------------------
        # EMERGENCY LIQUIDATION & MAINTENANCE HALT GUARD
        # ------------------------------------------------------------------
        is_liq_armed = False
        is_liq_halted = False
        liq_mode = "LIQUIDATE_ONLY"
        liq_halt_reason = ""
        is_maint_paused = False
        maint_reason = ""
        try:
            pause_res = megabull_service.is_trading_paused_for_maintenance()
            if isinstance(pause_res, tuple) and len(pause_res) >= 2:
                is_maint_paused, maint_reason = bool(pause_res[0]), str(pause_res[1] or "")
            liq_status = megabull_service.get_liquidation_status()
            if not isinstance(liq_status, dict):
                liq_status = {}
            liq_mode = str(liq_status.get("mode", "LIQUIDATE_ONLY")).upper()
            is_liq_armed = bool(liq_status.get("armed", False))

            if is_liq_armed and exec_window_open:
                logger.info(f"Market is OPEN & Liquidation Armed ({liq_mode}): Executing portfolio liquidation first.")
                liq_res = megabull_service.liquidate_all_positions(force_market_open=True, mode=liq_mode)
                post_liq = megabull_service.get_liquidation_status()
                if not isinstance(post_liq, dict):
                    post_liq = {}
                is_liq_armed = bool(post_liq.get("armed", False))
                if db_manager.staged_orders is not None and isinstance(liq_res, dict) and liq_res.get("status") == "SUCCESS" and not is_liq_armed:
                    if hasattr(db_manager.staged_orders, "update_many"):
                        db_manager.staged_orders.update_many(
                            {"is_liquidation_order": True},
                            {"$set": {"status": "EXECUTED", "executed_at": timestamp_str, "result": liq_res}}
                        )
                if isinstance(liq_res, dict) and liq_res.get("status") in ("SUCCESS", "PARTIAL"):
                    amo_fired_count += 1

                if liq_mode == "SQUARE_OFF_WITH_TRADE" and not is_liq_armed:
                    # Re-fetch now-cleared holdings/orders and invalidate risk caches before Stage 1
                    try:
                        megabull_service._invalidate_caches()
                    except Exception:
                        pass
                    try:
                        raw_holdings = megabull_service.get_holdings(enrich_ltp=True, force_refresh=True)
                    except TypeError:
                        raw_holdings = megabull_service.get_holdings(enrich_ltp=True)
                    if not isinstance(raw_holdings, list):
                        raw_holdings = []
                    try:
                        raw_orders = megabull_service.get_orders(force_refresh=True)
                    except TypeError:
                        raw_orders = megabull_service.get_orders()
                    if not isinstance(raw_orders, dict):
                        raw_orders = {"open": [], "executed": []}
                    open_orders = raw_orders.get("open", []) if isinstance(raw_orders.get("open"), list) else []
                    executed_orders = raw_orders.get("executed", []) if isinstance(raw_orders.get("executed"), list) else []
                    active_symbols_map = {
                        str(h.get("symbol", h.get("instrumentName", ""))).strip().upper(): h
                        for h in raw_holdings if isinstance(h, dict) and int(h.get("qty", 0) or 0) != 0
                    }
                    holdings_ok = _is_endpoint_ok("holdings")
                    orders_ok = _is_endpoint_ok("orders")
                    try:
                        from online.services.risk_calculator import risk_calculator
                        risk_calculator._cached_trading_settings = None
                        risk_calculator._settings_cache_time = 0.0
                        risk_calculator._cached_broker_capital = None
                        risk_calculator._broker_cache_time = 0.0
                    except Exception:
                        pass

            halt_res = megabull_service.is_buying_halted_by_liquidation()
            if isinstance(halt_res, tuple) and len(halt_res) >= 2:
                is_liq_halted, liq_halt_reason = bool(halt_res[0]), str(halt_res[1] or "")
                if len(halt_res) >= 3 and isinstance(halt_res[2], dict) and halt_res[2].get("mode"):
                    liq_mode = str(halt_res[2].get("mode")).upper()
            else:
                is_liq_halted = bool(is_liq_armed)
                liq_halt_reason = ""
            post_status = megabull_service.get_liquidation_status()
            if isinstance(post_status, dict) and "armed" in post_status:
                is_liq_armed = bool(post_status.get("armed", False))
        except Exception as e:
            logger.error(f"Error handling scheduled emergency liquidation: {e}")

        if is_maint_paused:
            logger.debug(f"[LiveSync] Maintenance trading pause active: {maint_reason}")
            return {
                "status": "PAUSED_MAINTENANCE",
                "message": maint_reason,
                "amo_fired": 0,
                "amo_fired_count": 0,
                "pending_to_running": 0,
                "pending_to_running_count": 0,
                "brackets_placed": 0,
                "brackets_placed_count": 0,
                "completed": 0,
                "completed_count": 0,
                "orders_by_stage": orders_by_stage,
                "timestamp": timestamp_str
            }

        # Only LIQUIDATE_ONLY cancels staged entries; SQUARE_OFF_WITH_TRADE pauses while armed, then places pairs!
        should_cancel_staged = bool(is_liq_halted and liq_mode != "SQUARE_OFF_WITH_TRADE")

        # ------------------------------------------------------------------
        # STAGE 1: WILL_BE_PUT_AMO (Staged Off-Market Orders & Atomic Pairs)
        # ------------------------------------------------------------------
        def _parse_dt_ts(s_val: Any) -> float:
            try:
                if not s_val:
                    return 0.0
                return datetime.strptime(str(s_val).strip()[:19], "%Y-%m-%d %H:%M:%S").timestamp()
            except Exception:
                return 0.0

        def _is_order_in_open(sym_chk: str) -> bool:
            return any(str(po.get("instrumentName", po.get("symbol", ""))).strip().upper() == sym_chk for po in open_orders)

        def _mark_doc_success(s_id_val: Any, s_sym_val: str, s_price_val: float, o_res: Dict[str, Any]) -> None:
            is_filled = o_res.get("case") == "FILLED" or (isinstance(o_res.get("order"), dict) and o_res["order"].get("status") == "FILLED")
            broker_oid = o_res.get("order_id") or (o_res.get("order", {}).get("order_id") if isinstance(o_res.get("order"), dict) else None)
            fill_px = o_res.get("fill_price") or (o_res.get("order", {}).get("fill_price") if isinstance(o_res.get("order"), dict) else None) or s_price_val
            col_staged.update_one(
                {"_id": s_id_val},
                {
                    "$set": {
                        "status": "RUNNING" if is_filled else "PENDING",
                        "broker_order_id": broker_oid,
                        "submitted_at": timestamp_str,
                        "fill_price": fill_px,
                        "order_response": o_res,
                    },
                    "$unset": {
                        "stage_reason": "",
                        "attempt_count": "",
                        "checked_at": "",
                        "locked_at": "",
                        "next_retry_at": "",
                    },
                },
            )

        def _record_failure(so_doc: Dict[str, Any], o_res: Dict[str, Any], force_terminal: bool = False) -> Dict[str, Any]:
            s_id_val = so_doc.get("_id")
            s_sym_val = str(so_doc.get("symbol", "")).strip().upper()
            code_val = str(o_res.get("code", "")).upper()
            status_val = str(o_res.get("status", "")).upper()
            err_msg = str(o_res.get("error") or o_res.get("message") or o_res.get("reason") or "Rejected by broker")
            if code_val == "INSUFFICIENT_ALLOCATED_CAPITAL":
                col_staged.update_one(
                    {"_id": s_id_val},
                    {"$set": {
                        "status": "SKIPPED_INSUFFICIENT_CAPITAL",
                        "stage_reason": err_msg,
                        "checked_at": timestamp_str,
                    }},
                )
                return {"status": "SKIPPED_INSUFFICIENT_CAPITAL", "terminal": True, "attempt_count": int(so_doc.get("attempt_count", 0) or 0)}
            is_market_closed_err = (
                "market closed" in err_msg.lower()
                or "market not open" in err_msg.lower()
                or code_val == "STAGED_OFFMARKET"
                or status_val == "STAGED_OFFMARKET"
            )
            now_ist_dt = get_ist_now()
            before_close = (now_ist_dt.hour < 15) or (now_ist_dt.hour == 15 and now_ist_dt.minute < 30)
            if is_market_closed_err and before_close and not force_terminal:
                upd_mc: Dict[str, Any] = {
                    "attempt_count": int(so_doc.get("attempt_count", 0) or 0) + 1,
                    "stage_reason": f"MegaBull Market Closed / Not Open ({err_msg}) — retaining in STAGED_OFFMARKET to retry until 15:30 IST.",
                    "checked_at": timestamp_str,
                    "status": "STAGED_OFFMARKET",
                    "next_retry_at": time.time() + 120,
                }
                logger.info(f"Staged order for {s_sym_val} deferred (Market Closed / Holiday): retrying every 2m until 15:30 IST.")
                col_staged.update_one({"_id": s_id_val}, {"$set": upd_mc})
                return {"status": "STAGED_OFFMARKET", "terminal": False, "attempt_count": upd_mc["attempt_count"], "next_retry_at": upd_mc["next_retry_at"]}

            is_retryable = bool(o_res.get("retryable", False))
            curr_attempts = int(so_doc.get("attempt_count", 0) or 0) + 1
            max_attempts = 5 if is_retryable else 3
            terminal = force_terminal or (curr_attempts >= max_attempts) or (code_val in ("BROKER_AUTH_ERROR", "STRATEGY_DISABLED", "MISSING_INSTRUMENT_TOKEN", "DUPLICATE_POSITION"))
            upd: Dict[str, Any] = {
                "attempt_count": curr_attempts,
                "stage_reason": err_msg,
                "checked_at": timestamp_str,
                "status": "REJECTED_BY_BROKER" if terminal else "STAGED_OFFMARKET",
            }
            if is_retryable and not terminal:
                backoff_s = min(60, 15 * (2 ** (curr_attempts - 1)))
                upd["next_retry_at"] = time.time() + backoff_s
            logger.warning(f"Staged order for {s_sym_val} attempt {curr_attempts}/{max_attempts}: {err_msg} (terminal={terminal})")
            col_staged.update_one({"_id": s_id_val}, {"$set": upd})
            return {"status": upd["status"], "terminal": terminal, "attempt_count": curr_attempts, "next_retry_at": upd.get("next_retry_at")}

        try:
            col_staged = db_manager.staged_orders
            if col_staged is not None:
                today_tag = today_ist_dt.strftime("%Y%m%d")
                existing_pending_staged = col_staged.count_documents({
                    "status": {"$in": ["STAGED_OFFMARKET", "AMO"]},
                    "is_liquidation_order": {"$ne": True}
                })
                staged_count_today = col_staged.count_documents({
                    "is_auto_allocated": True,
                    "status": {"$in": [
                        "ENTRY_SUBMITTED", "PENDING", "RUNNING", "ACTIVE", "FILLED",
                        "EXIT_SUBMITTED", "COMPLETED", "NEEDS_RECONCILIATION"
                    ]},
                    "$or": [{"execution_date": today_ist_str}, {"_id": {"$regex": f"_{today_tag}$"}}],
                })
                if exec_window_open and not is_liq_halted and not is_liq_armed and existing_pending_staged == 0 and staged_count_today == 0:
                    try:
                        from online.services.risk_calculator import risk_calculator
                        risk_calculator.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=True)
                    except Exception as alloc_e:
                        logger.debug(f"Market-open candidate auto-allocation skipped: {alloc_e}")

                raw_stage1 = list(col_staged.find({"status": {"$in": ["STAGED_OFFMARKET", "AMO", "ENTRY_SUBMITTED", "NEEDS_RECONCILIATION"]}}))
                # Recover stale ENTRY_SUBMITTED (>60s) and NEEDS_RECONCILIATION locks against live broker state
                now_epoch = time.time()
                now_naive_ts = now_ist.replace(tzinfo=None).timestamp()
                staged_docs: List[Dict[str, Any]] = []
                for so in raw_stage1:
                    if not isinstance(so, dict) or so.get("is_liquidation_order"):
                        continue
                    so_status = str(so.get("status", "")).strip().upper()
                    s_sym = str(so.get("symbol", "")).strip().upper()
                    if so_status == "NEEDS_RECONCILIATION":
                        if holdings_ok and orders_ok:
                            if s_sym in active_symbols_map:
                                # Check if this was part of a pair whose partner is missing
                                pid_rec = str(so.get("pair_id") or "").strip().upper()
                                partner_missing = False
                                if pid_rec:
                                    partner_missing = not any(
                                        isinstance(x, dict) and str(x.get("symbol", "")).strip().upper() != s_sym
                                        and (str(x.get("symbol", "")).strip().upper() in active_symbols_map or _is_order_in_open(str(x.get("symbol", "")).strip().upper()))
                                        for x in col_staged.find({"pair_id": so.get("pair_id")})
                                    )
                                rec_upd: Dict[str, Any] = {
                                    "status": "RUNNING",
                                    "stage_reason": "Recovered from NEEDS_RECONCILIATION into active RUNNING",
                                    "checked_at": timestamp_str,
                                }
                                if partner_missing:
                                    rec_upd["partner_exited"] = True
                                col_staged.update_one({"_id": so.get("_id")}, {"$set": rec_upd})
                            elif _is_order_in_open(s_sym):
                                col_staged.update_one(
                                    {"_id": so.get("_id")},
                                    {"$set": {"status": "PENDING", "stage_reason": "Recovered NEEDS_RECONCILIATION to PENDING", "checked_at": timestamp_str}}
                                )
                            else:
                                col_staged.update_one(
                                    {"_id": so.get("_id")},
                                    {"$set": {"status": "CANCELLED", "stage_reason": "Verified flat on broker during reconciliation", "checked_at": timestamp_str}}
                                )
                        continue
                    if so_status == "ENTRY_SUBMITTED":
                        lock_ts = _parse_dt_ts(so.get("locked_at"))
                        if lock_ts > 0 and abs(now_naive_ts - lock_ts) > 60.0 and holdings_ok and orders_ok:
                            if s_sym in active_symbols_map:
                                col_staged.update_one(
                                    {"_id": so.get("_id")},
                                    {"$set": {"status": "RUNNING", "stage_reason": "Recovered stale lock from active holding", "checked_at": timestamp_str}}
                                )
                            elif _is_order_in_open(s_sym):
                                col_staged.update_one(
                                    {"_id": so.get("_id")},
                                    {"$set": {"status": "PENDING", "stage_reason": "Recovered stale lock from open broker order", "checked_at": timestamp_str}}
                                )
                            else:
                                col_staged.update_one(
                                    {"_id": so.get("_id")},
                                    {"$set": {"status": "STAGED_OFFMARKET", "stage_reason": "Recovered stale ENTRY_SUBMITTED lock", "checked_at": timestamp_str}}
                                )
                                so["status"] = "STAGED_OFFMARKET"
                                staged_docs.append(so)
                        continue
                    if not so_status or so_status in ("STAGED_OFFMARKET", "AMO"):
                        staged_docs.append(so)

                # Group into atomic units: complete 2-leg pairs vs singletons
                stage1_units: List[Dict[str, Any]] = []
                stage1_pair_buckets: Dict[str, Dict[str, Any]] = {}
                for so in staged_docs:
                    orders_by_stage[OrderLifecycleStage.WILL_BE_PUT_AMO] += 1
                    pid = str(so.get("pair_id") or "").strip().upper()
                    if pid:
                        if pid not in stage1_pair_buckets:
                            bucket = {"is_pair": True, "pair_id": pid, "legs": []}
                            stage1_pair_buckets[pid] = bucket
                            stage1_units.append(bucket)
                        stage1_pair_buckets[pid]["legs"].append(so)
                    else:
                        stage1_units.append({"is_pair": False, "pair_id": None, "legs": [so]})

                # In LIQUIDATE_ONLY mode: cancel ALL pending staged orders (BOTH BUY & SELL)
                if should_cancel_staged:
                    for so in staged_docs:
                        col_staged.update_one(
                            {"_id": so.get("_id")},
                            {"$set": {
                                "status": "CANCELLED",
                                "cancel_reason": liq_halt_reason or "Blocked by Emergency Liquidation",
                                "cancelled_at": timestamp_str
                            }}
                        )
                elif exec_window_open and not is_liq_armed:
                    for unit in stage1_units:
                        is_pair = bool(unit["is_pair"])
                        pid = unit["pair_id"]
                        legs = unit["legs"]
                        if is_pair:
                            legs = sorted(legs, key=lambda x: int(x.get("leg_num") or 1))

                        # Execution date check across the unit
                        due_legs_expired = False
                        due_legs_future = False
                        now_ist_dt = get_ist_now()
                        past_1530 = (now_ist_dt.hour > 15) or (now_ist_dt.hour == 15 and now_ist_dt.minute >= 30)
                        for so in legs:
                            exec_date = str(so.get("execution_date") or so.get("valid_for_date") or "").strip()[:10]
                            if exec_date and not is_execution_date_due(exec_date, ref_date=today_ist_dt):
                                if exec_date < today_ist_str:
                                    due_legs_expired = True
                                else:
                                    due_legs_future = True
                            elif exec_date == today_ist_str and past_1530 and not market_open:
                                due_legs_expired = True
                        if due_legs_expired:
                            for so in legs:
                                ex_dt = str(so.get("execution_date") or so.get("valid_for_date") or "").strip()[:10]
                                col_staged.update_one(
                                    {"_id": so.get("_id")},
                                    {"$set": {
                                        "status": "EXPIRED",
                                        "stage_reason": f"Expired: scheduled execution_date {ex_dt} passed (today {today_ist_str}).",
                                        "checked_at": timestamp_str,
                                    }}
                                )
                            continue
                        if due_legs_future:
                            continue

                        # Respect retry backoff timer on transient errors
                        if any(float(so.get("next_retry_at", 0.0) or 0.0) > now_epoch for so in legs):
                            continue

                        if not is_pair:
                            so = legs[0]
                            s_id = so.get("_id")
                            s_sym = str(so.get("symbol", "")).strip().upper()
                            s_qty = int(so.get("quantity", so.get("qty", 1)) or 1)
                            raw_act = str(so.get("action", so.get("type", "BUY"))).upper()
                            s_action = "SELL" if "SELL" in raw_act or "SHORT" in raw_act else "BUY"
                            s_price = float(so.get("price") or so.get("entry_price") or 0.0)

                            if s_sym in active_symbols_map:
                                col_staged.update_one(
                                    {"_id": s_id},
                                    {"$set": {"status": "RUNNING", "stage_reason": "Already held in MegaBull", "checked_at": timestamp_str}}
                                )
                                continue

                            locked_doc = col_staged.find_one_and_update(
                                {"_id": s_id, "status": {"$in": ["STAGED_OFFMARKET", "AMO"]}},
                                {"$set": {"status": "ENTRY_SUBMITTED", "locked_at": timestamp_str}}
                            )
                            if locked_doc is None:
                                continue

                            logger.info(f"Market is OPEN: Submitting locked entry order for {s_sym} ({s_action} {s_qty} @ ₹{s_price:.2f}).")
                            try:
                                order_res = megabull_service.place_order(
                                    symbol=s_sym,
                                    action=s_action,
                                    quantity=s_qty,
                                    price=s_price,
                                    target_price=so.get("target_price"),
                                    sl_price=so.get("sl_price"),
                                    strategy=so.get("strategy", "Global Strategy"),
                                    product=so.get("product", "CNC"),
                                    order_type="MKT" if market_open else so.get("order_type", "LIMIT"),
                                    enforce_duplicate_check=True,
                                    is_exit=False,
                                    persist_staged=False,
                                    exclude_staged_id=s_id,
                                )
                            except Exception as broker_exc:
                                logger.error(f"Broker call exception for {s_sym}: {broker_exc}. Marking NEEDS_RECONCILIATION.")
                                col_staged.update_one(
                                    {"_id": s_id},
                                    {"$set": {"status": "NEEDS_RECONCILIATION", "stage_reason": str(broker_exc), "checked_at": timestamp_str}}
                                )
                                continue

                            if isinstance(order_res, dict) and order_res.get("status") == "SUCCESS":
                                _mark_doc_success(s_id, s_sym, s_price, order_res)
                                amo_fired_count += 1
                                newly_submitted_symbols.add(s_sym)
                            else:
                                _record_failure(so, order_res if isinstance(order_res, dict) else {"error": "Invalid broker response"})
                            continue

                        # ---------------- ATOMIC 2-LEG PAIR EXECUTION ----------------
                        leg_sides = {
                            ("SELL" if ("SELL" in str(so.get("action", "")).upper() or "SHORT" in str(so.get("action", "")).upper()) else "BUY")
                            for so in legs
                        }
                        if len(legs) != 2 or leg_sides != {"BUY", "SELL"}:
                            logger.warning(f"Skipping incomplete/invalid Pair {pid}: len={len(legs)}, sides={leg_sides}")
                            for so in legs:
                                col_staged.update_one(
                                    {"_id": so.get("_id")},
                                    {"$set": {
                                        "status": "SKIPPED_PAIR_INCOMPLETE",
                                        "stage_reason": f"Pair {pid} requires both BUY and SELL legs atomically (missing or mismatched partner).",
                                        "checked_at": timestamp_str,
                                    }}
                                )
                            continue

                        leg1, leg2 = legs[0], legs[1]
                        l1_sym = str(leg1.get("symbol", "")).strip().upper()
                        l2_sym = str(leg2.get("symbol", "")).strip().upper()
                        l1_act = "SELL" if ("SELL" in str(leg1.get("action", "")).upper() or "SHORT" in str(leg1.get("action", "")).upper()) else "BUY"
                        l2_act = "SELL" if ("SELL" in str(leg2.get("action", "")).upper() or "SHORT" in str(leg2.get("action", "")).upper()) else "BUY"
                        l1_qty = int(leg1.get("quantity", leg1.get("qty", 1)) or 1)
                        l2_qty = int(leg2.get("quantity", leg2.get("qty", 1)) or 1)
                        l1_px = float(leg1.get("price") or leg1.get("entry_price") or 0.0)
                        l2_px = float(leg2.get("price") or leg2.get("entry_price") or 0.0)

                        # Abort if either leg is already held or open on broker
                        if (l1_sym in active_symbols_map or l2_sym in active_symbols_map or _is_order_in_open(l1_sym) or _is_order_in_open(l2_sym)):
                            logger.warning(f"Skipping Pair {pid} atomically: {l1_sym} or {l2_sym} already active/open on broker.")
                            for so in (leg1, leg2):
                                s_chk = str(so.get("symbol", "")).strip().upper()
                                col_staged.update_one(
                                    {"_id": so.get("_id")},
                                    {"$set": {
                                        "status": "RUNNING" if s_chk in active_symbols_map else "CANCELLED",
                                        "stage_reason": f"Pair {pid} skipped: one leg already held/open in MegaBull.",
                                        "checked_at": timestamp_str,
                                    }}
                                )
                            continue

                        # Combined pair capital affordability check before executing Leg 1
                        try:
                            from online.services.risk_calculator import risk_calculator
                            pair_cap = risk_calculator.check_capital_for_trade(
                                quantity=l1_qty,
                                entry_price=l1_px,
                                action=l1_act,
                                is_exit=False,
                                pair_legs=[
                                    {"quantity": l1_qty, "entry_price": l1_px},
                                    {"quantity": l2_qty, "entry_price": l2_px},
                                ],
                            )
                            if isinstance(pair_cap, dict) and pair_cap.get("allowed") is False:
                                for so in (leg1, leg2):
                                    _record_failure(so, {"code": "INSUFFICIENT_ALLOCATED_CAPITAL", "error": pair_cap.get("reason", "Pair capital exceeded")})
                                continue
                        except Exception:
                            pass

                        # Atomically lock BOTH legs before touching the broker
                        lock1 = col_staged.find_one_and_update(
                            {"_id": leg1.get("_id"), "status": {"$in": ["STAGED_OFFMARKET", "AMO"]}},
                            {"$set": {"status": "ENTRY_SUBMITTED", "locked_at": timestamp_str}}
                        )
                        if lock1 is None:
                            continue
                        lock2 = col_staged.find_one_and_update(
                            {"_id": leg2.get("_id"), "status": {"$in": ["STAGED_OFFMARKET", "AMO"]}},
                            {"$set": {"status": "ENTRY_SUBMITTED", "locked_at": timestamp_str}}
                        )
                        if lock2 is None:
                            col_staged.update_one(
                                {"_id": leg1.get("_id"), "status": "ENTRY_SUBMITTED"},
                                {"$set": {"status": "STAGED_OFFMARKET"}}
                            )
                            continue

                        # Execute Leg 1
                        logger.info(f"Submitting Pair {pid} Leg 1: {l1_sym} ({l1_act} {l1_qty} @ ₹{l1_px:.2f}).")
                        try:
                            res1 = megabull_service.place_order(
                                symbol=l1_sym,
                                action=l1_act,
                                quantity=l1_qty,
                                price=l1_px,
                                target_price=leg1.get("target_price"),
                                sl_price=leg1.get("sl_price"),
                                strategy=leg1.get("strategy", "Pair Trading"),
                                product=leg1.get("product", "CNC"),
                                order_type="MKT" if market_open else leg1.get("order_type", "LIMIT"),
                                enforce_duplicate_check=True,
                                is_exit=False,
                                persist_staged=False,
                                exclude_staged_id=leg1.get("_id"),
                            )
                        except Exception as exc1:
                            col_staged.update_one({"_id": leg1.get("_id")}, {"$set": {"status": "NEEDS_RECONCILIATION", "stage_reason": str(exc1), "checked_at": timestamp_str}})
                            col_staged.update_one({"_id": leg2.get("_id")}, {"$set": {"status": "STAGED_OFFMARKET", "stage_reason": f"Partner {l1_sym} errored: {exc1}", "checked_at": timestamp_str}})
                            continue

                        if not isinstance(res1, dict) or res1.get("status") != "SUCCESS":
                            err1 = res1 if isinstance(res1, dict) else {"error": "Invalid broker response"}
                            _record_failure(leg1, err1)
                            _record_failure(leg2, {**err1, "error": f"Pair {pid} Leg 1 ({l1_sym}) failed: {err1.get('error', '')}"})
                            continue

                        # Execute Leg 2 (Leg 1 succeeded — MUST roll back Leg 1 cleanly if Leg 2 fails!)
                        logger.info(f"Submitting Pair {pid} Leg 2: {l2_sym} ({l2_act} {l2_qty} @ ₹{l2_px:.2f}).")
                        try:
                            res2 = megabull_service.place_order(
                                symbol=l2_sym,
                                action=l2_act,
                                quantity=l2_qty,
                                price=l2_px,
                                target_price=leg2.get("target_price"),
                                sl_price=leg2.get("sl_price"),
                                strategy=leg2.get("strategy", "Pair Trading"),
                                product=leg2.get("product", "CNC"),
                                order_type="MKT" if market_open else leg2.get("order_type", "LIMIT"),
                                enforce_duplicate_check=True,
                                is_exit=False,
                                persist_staged=False,
                                exclude_staged_id=leg2.get("_id"),
                            )
                        except Exception as exc2:
                            res2 = {"status": "ERROR", "code": "BROKER_UNAVAILABLE", "retryable": True, "error": str(exc2)}

                        if isinstance(res2, dict) and res2.get("status") == "SUCCESS":
                            _mark_doc_success(leg1.get("_id"), l1_sym, l1_px, res1)
                            _mark_doc_success(leg2.get("_id"), l2_sym, l2_px, res2)
                            amo_fired_count += 2
                            newly_submitted_symbols.add(l1_sym)
                            newly_submitted_symbols.add(l2_sym)
                        else:
                            # ATOMIC ROLLBACK of Leg 1 because Leg 2 failed!
                            err2 = res2 if isinstance(res2, dict) else {"error": "Invalid broker response"}
                            rb_action = "SELL" if l1_act == "BUY" else "BUY"
                            logger.error(
                                f"ATOMIC PAIR ROLLBACK for {pid}: Leg 2 ({l2_sym} {l2_act}) failed ({err2.get('error')}). "
                                f"Rolling back Leg 1 ({l1_sym} {l1_act} -> {rb_action})."
                            )
                            is_l1_pending = (res1.get("case") != "FILLED" and res1.get("order", {}).get("status") != "FILLED")
                            rb_ok = False
                            if is_l1_pending:
                                try:
                                    c_res = megabull_service.cancel_open_orders(symbol=l1_sym, preserve_staged_entries=True)
                                    if isinstance(c_res, dict) and c_res.get("broker_cancelled_count", 0) > 0:
                                        rb_ok = True
                                except Exception:
                                    pass
                                if not rb_ok:
                                    # Verify live broker state (ONLY if API responded cleanly!) before declaring cleared or firing reverse MKT
                                    try:
                                        chk_h = megabull_service.get_holdings(enrich_ltp=False, force_refresh=True)
                                        chk_o = megabull_service.get_orders(force_refresh=True).get("open", [])
                                        h_ok_chk = bool(megabull_service.get_api_health("holdings").get("ok", True))
                                        o_ok_chk = bool(megabull_service.get_api_health("orders").get("ok", True))
                                        is_held_now = any(str(h.get("symbol", "")).strip().upper() == l1_sym and int(h.get("qty", 0) or 0) != 0 for h in chk_h)
                                        is_open_now = any(str(o.get("instrumentName", o.get("symbol", ""))).strip().upper() == l1_sym for o in chk_o)
                                        if h_ok_chk and o_ok_chk and (not is_held_now) and (not is_open_now):
                                            rb_ok = True
                                        elif is_held_now:
                                            is_l1_pending = False
                                    except Exception:
                                        pass
                            if not is_l1_pending and not rb_ok:
                                try:
                                    rb_res = megabull_service.place_order(
                                        symbol=l1_sym,
                                        action=rb_action,
                                        quantity=l1_qty,
                                        price=0.0,
                                        strategy="EMERGENCY_PAIR_ROLLBACK",
                                        product=leg1.get("product", "CNC"),
                                        order_type="MKT",
                                        enforce_duplicate_check=False,
                                        is_exit=True,
                                        persist_staged=False,
                                    )
                                    rb_ok = isinstance(rb_res, dict) and rb_res.get("status") == "SUCCESS"
                                except Exception as rb_exc:
                                    logger.error(f"Pair {pid} Leg 1 rollback raised exception: {rb_exc}")

                            if rb_ok:
                                fail2_info = _record_failure(leg2, err2)
                                # Synchronize Leg 1 identically to Leg 2 (same status, terminal flag, attempt_count, and retry backoff)
                                _record_failure(
                                    leg1,
                                    {**err2, "error": f"Pair {pid} rolled back atomically after Leg 2 ({l2_sym}) failure: {err2.get('error', '')}"},
                                    force_terminal=fail2_info.get("terminal", False),
                                )
                            else:
                                col_staged.update_one(
                                    {"_id": leg1.get("_id")},
                                    {"$set": {
                                        "status": "NEEDS_RECONCILIATION",
                                        "partner_exited": True,
                                        "stage_reason": f"CRITICAL: Leg 2 ({l2_sym}) failed AND Leg 1 ({l1_sym}) rollback failed.",
                                        "checked_at": timestamp_str,
                                    }}
                                )
                                _record_failure(leg2, err2, force_terminal=True)
        except Exception as e:
            logger.error(f"Error handling STAGE 1 (WILL_BE_PUT_AMO): {e}")

        # ------------------------------------------------------------------
        # STAGE 2: PENDING (Submitted to MegaBull, Awaiting Price Trigger)
        # ------------------------------------------------------------------
        pending_transitioned_syms: Set[str] = set()
        for po in open_orders:
            po_sym = str(po.get("instrumentName", po.get("symbol", ""))).strip().upper()
            po_price = float(po.get("price", po.get("triggerPrice", 0.0)))
            po_id = str(po.get("orderId", po.get("id", "")))
            orders_by_stage[OrderLifecycleStage.PENDING] += 1

            # Check if this pending order was executed (holding is now present in active holdings)
            if po_sym in active_symbols_map:
                logger.info(f"Pending order {po_id} for {po_sym} executed! Transitioning to RUNNING.")
                pending_to_running_count += 1
                pending_transitioned_syms.add(po_sym)
                try:
                    if db_manager.staged_orders is not None:
                        db_manager.staged_orders.update_one(
                            {"symbol": po_sym, "status": "PENDING"},
                            {"$set": {"status": "RUNNING", "broker_order_id": po_id, "executed_at": timestamp_str, "fill_price": po_price}}
                        )
                except Exception:
                    pass

        # Transition filled LIMIT orders that moved from open_orders -> executed/holdings
        try:
            if db_manager.staged_orders is not None:
                for pdoc in list(db_manager.staged_orders.find({"status": "PENDING"})):
                    if not isinstance(pdoc, dict) or pdoc.get("is_liquidation_order"):
                        continue
                    p_sym = str(pdoc.get("symbol", "")).strip().upper()
                    if p_sym in active_symbols_map and p_sym not in pending_transitioned_syms:
                        h_fill = active_symbols_map[p_sym]
                        fill_px = float(h_fill.get("avg_buy_price") or pdoc.get("fill_price") or pdoc.get("price") or 0.0)
                        db_manager.staged_orders.update_one(
                            {"_id": pdoc.get("_id")},
                            {"$set": {"status": "RUNNING", "executed_at": timestamp_str, "fill_price": fill_px}}
                        )
                        pending_to_running_count += 1
                        pending_transitioned_syms.add(p_sym)
        except Exception:
            pass

        # ------------------------------------------------------------------
        # STAGE 3: RUNNING (Order Bought or Short Selled)
        # ------------------------------------------------------------------
        signals_map = {}
        try:
            if db_manager.signals_watchlist is not None:
                for doc in db_manager.signals_watchlist.find({}):
                    sym = str(doc.get("symbol", "")).strip().upper()
                    if sym:
                        signals_map[sym] = doc
        except Exception:
            pass

        for sym, holding in active_symbols_map.items():
            qty = int(holding.get("qty", 0))
            if qty == 0:
                continue
            is_long = qty > 0
            if is_long:
                orders_by_stage[OrderLifecycleStage.RUNNING_BOUGHT] += 1
            else:
                orders_by_stage[OrderLifecycleStage.RUNNING_SHORT_SELLED] += 1

            entry_px = float(holding.get("avg_buy_price") or holding.get("price") or 0.0)
            target_px = 0.0
            sl_px = 0.0

            # 1. Read active/running staged doc (NEVER read prior COMPLETED trade targets)
            stg_doc = None
            try:
                if db_manager.staged_orders is not None:
                    stg_doc = db_manager.staged_orders.find_one({
                        "symbol": sym,
                        "status": {"$in": ["RUNNING", "FILLED", "ACTIVE", "EXIT_SUBMITTED"]}
                    })
                    if stg_doc and not stg_doc.get("is_liquidation_order"):
                        target_px = float(stg_doc.get("target_price", 0.0) or 0.0)
                        sl_px = float(stg_doc.get("sl_price", 0.0) or 0.0)
                        if entry_px <= 0:
                            entry_px = float(stg_doc.get("fill_price") or stg_doc.get("entry_price") or stg_doc.get("price") or 0.0)
            except Exception:
                pass

            if entry_px <= 0:
                for eo in executed_orders:
                    if str(eo.get("instrumentName", eo.get("symbol", ""))).strip().upper() == sym:
                        entry_px = float(eo.get("price") or eo.get("priceAvg") or 0.0)
                        if entry_px > 0:
                            break

            if entry_px <= 0:
                entry_px = float(holding.get("ltp") or self.price_cache.get(sym, {}).get("ltp") or 0.0)

            sig = signals_map.get(sym, {})
            if target_px <= 0 or sl_px <= 0:
                target_px = float(sig.get("target_price", 0.0) or 0.0)
                sl_px = float(sig.get("sl_price", 0.0) or 0.0)

            profit_pct = float(sig.get("profit_pct", 0.0)) if sig else 0.0
            loss_pct = float(sig.get("loss_pct", 0.0)) if sig else 0.0

            if entry_px > 0:
                if is_long:
                    if target_px <= entry_px:
                        pct = profit_pct if profit_pct > 0 else 4.0
                        target_px = round(entry_px * (1.0 + pct / 100.0), 2)
                    if sl_px >= entry_px or sl_px <= 0:
                        pct = loss_pct if loss_pct > 0 else 2.0
                        sl_px = round(entry_px * (1.0 - pct / 100.0), 2)
                else:
                    if target_px >= entry_px or target_px <= 0:
                        pct = profit_pct if profit_pct > 0 else 4.0
                        target_px = round(entry_px * (1.0 - pct / 100.0), 2)
                    if sl_px <= entry_px or sl_px <= 0:
                        pct = loss_pct if loss_pct > 0 else 2.0
                        sl_px = round(entry_px * (1.0 + pct / 100.0), 2)

            has_open_bracket = any(
                str(bo.get("instrumentName", bo.get("symbol", ""))).strip().upper() == sym
                for bo in open_orders
            )

            # Never evaluate synthetic exits on synthetic avg_buy_price fallback LTP
            ltp = 0.0
            if str(holding.get("ltp_source", "")).upper() != "AVG_FALLBACK":
                ltp = self._get_fresh_ltp(sym, holding)
            else:
                h_clean = dict(holding)
                h_clean["ltp"] = 0.0
                ltp = self._get_fresh_ltp(sym, h_clean)

            geom_valid = (
                (is_long and target_px > entry_px and sl_px < entry_px) or
                (not is_long and target_px < entry_px and sl_px > entry_px)
            )
            partner_forced_exit = bool(isinstance(stg_doc, dict) and stg_doc.get("partner_exited"))
            pair_id_cur = str(stg_doc.get("pair_id") or "").strip().upper() if isinstance(stg_doc, dict) else ""
            if not partner_forced_exit and pair_id_cur and db_manager.staged_orders is not None:
                try:
                    for psib in list(db_manager.staged_orders.find({"pair_id": stg_doc.get("pair_id"), "status": {"$in": ["COMPLETED", "EXIT_SUBMITTED", "CANCELLED", "SKIPPED_PAIR_INCOMPLETE", "REJECTED_BY_BROKER", "SKIPPED_INSUFFICIENT_CAPITAL", "EXPIRED"]}})):
                        if isinstance(psib, dict) and str(psib.get("symbol", "")).strip().upper() not in ("", sym) and str(psib.get("symbol", "")).strip().upper() not in active_symbols_map:
                            partner_forced_exit = True
                            break
                except Exception:
                    pass

            if market_open and not is_liq_armed and sym not in self._exiting_symbols and (partner_forced_exit or (geom_valid and ltp > 0 and entry_px > 0)):
                target_hit = (not partner_forced_exit) and ((is_long and ltp >= target_px) or (not is_long and ltp <= target_px))
                sl_hit = (not partner_forced_exit) and ((is_long and ltp <= sl_px) or (not is_long and ltp >= sl_px))

                if partner_forced_exit or target_hit or sl_hit:
                    if partner_forced_exit:
                        hit_reason = f"PAIR PARTNER EXITED ({pair_id_cur}): squaring off remaining leg atomically"
                    elif target_hit:
                        hit_reason = f"TARGET HIT (LTP ₹{ltp:.2f} vs Target ₹{target_px:.2f}, Entry: ₹{entry_px:.2f})"
                    else:
                        hit_reason = f"STOP LOSS HIT (LTP ₹{ltp:.2f} vs SL ₹{sl_px:.2f}, Entry: ₹{entry_px:.2f})"
                    col_staged = db_manager.staged_orders
                    prev_status = stg_doc.get("status", "RUNNING") if isinstance(stg_doc, dict) else "RUNNING"
                    if col_staged is not None:
                        already_exiting = col_staged.find_one({"symbol": sym, "status": "EXIT_SUBMITTED"})
                        if already_exiting is not None:
                            continue
                        locked_exit = col_staged.find_one_and_update(
                            {"symbol": sym, "status": {"$in": ["RUNNING", "ACTIVE", "FILLED"]}},
                            {"$set": {
                                "status": "EXIT_SUBMITTED",
                                "exit_locked_at": timestamp_str,
                                "exit_reason": hit_reason
                            }}
                        )
                        if locked_exit is None:
                            col_staged.update_one(
                                {"symbol": sym, "status": "EXIT_SUBMITTED"},
                                {"$set": {
                                    "symbol": sym,
                                    "status": "EXIT_SUBMITTED",
                                    "exit_locked_at": timestamp_str,
                                    "exit_reason": hit_reason
                                }},
                                upsert=True
                            )

                    logger.info(f"Synthetic Exit Trigger for {sym}: {hit_reason}. Executing MARKET square off.")
                    self._exiting_symbols.add(sym)
                    exit_action = "SELL" if is_long else "BUY"
                    exit_res = megabull_service.place_order(
                        symbol=sym,
                        action=exit_action,
                        quantity=abs(qty),
                        price=0.0,
                        strategy="SYNTHETIC_BRACKET_EXIT",
                        order_type="MKT",
                        enforce_duplicate_check=False,
                        is_exit=True,
                        persist_staged=False,
                    )
                    if isinstance(exit_res, dict) and exit_res.get("status") == "SUCCESS":
                        logger.info(f"Synthetic bracket square-off successful for {sym}: {exit_res.get('message')}")
                        # Atomic Pair Exit: if this leg belongs to a live pair_id, exit HELD partner AND cancel PENDING partner!
                        if pair_id_cur and col_staged is not None:
                            try:
                                partner_docs = list(col_staged.find({
                                    "pair_id": stg_doc.get("pair_id"),
                                    "status": {"$in": ["RUNNING", "ACTIVE", "FILLED", "PENDING"]},
                                }))
                                for pdoc in partner_docs:
                                    if not isinstance(pdoc, dict):
                                        continue
                                    psym = str(pdoc.get("symbol", "")).strip().upper()
                                    if not psym or psym == sym:
                                        continue
                                    p_status = str(pdoc.get("status", "")).upper()
                                    if p_status == "PENDING" and psym not in active_symbols_map:
                                        megabull_service.cancel_open_orders(psym, preserve_staged_entries=True)
                                        col_staged.update_one(
                                            {"_id": pdoc.get("_id")},
                                            {"$set": {"status": "CANCELLED", "cancel_reason": f"Pair partner {sym} exited ({hit_reason})", "cancelled_at": timestamp_str}}
                                        )
                                        continue
                                    if psym in self._exiting_symbols or psym not in active_symbols_map:
                                        continue
                                    ph = active_symbols_map[psym]
                                    pqty = int(ph.get("qty", 0) or 0)
                                    if pqty == 0:
                                        continue
                                    plock = col_staged.find_one_and_update(
                                        {"_id": pdoc.get("_id"), "status": {"$in": ["RUNNING", "ACTIVE", "FILLED"]}},
                                        {"$set": {"status": "EXIT_SUBMITTED", "exit_locked_at": timestamp_str, "exit_reason": f"Pair partner {sym} exited ({hit_reason})"}}
                                    )
                                    if plock is not None:
                                        self._exiting_symbols.add(psym)
                                        pexit_act = "SELL" if pqty > 0 else "BUY"
                                        pres = megabull_service.place_order(
                                            symbol=psym,
                                            action=pexit_act,
                                            quantity=abs(pqty),
                                            price=0.0,
                                            strategy="PAIR_PARTNER_EXIT",
                                            order_type="MKT",
                                            enforce_duplicate_check=False,
                                            is_exit=True,
                                            persist_staged=False,
                                        )
                                        if not (isinstance(pres, dict) and pres.get("status") == "SUCCESS"):
                                            self._exiting_symbols.discard(psym)
                                            col_staged.update_one(
                                                {"_id": pdoc.get("_id")},
                                                {"$set": {"status": "RUNNING", "partner_exited": True}}
                                            )
                            except Exception as pair_exit_err:
                                logger.warning(f"Pair partner exit error for {pair_id_cur}: {pair_exit_err}")
                        continue
                    else:
                        # Exit failed transiently — release locks so next tick retries cleanly instead of deadlocking SL!
                        self._exiting_symbols.discard(sym)
                        if col_staged is not None:
                            col_staged.update_one(
                                {"symbol": sym, "status": "EXIT_SUBMITTED"},
                                {"$set": {"status": prev_status if prev_status in ("RUNNING", "ACTIVE", "FILLED") else "RUNNING", "stage_reason": f"Exit retry pending: {(exit_res or {}).get('error', 'Broker error')}"}}
                            )

            if market_open and sym not in self._exiting_symbols and not is_liq_armed and not is_liq_halted and not has_open_bracket and target_px > 0 and sl_px > 0:
                acct_info = megabull_service.get_account_details()
                is_free = str(acct_info.get("premium_type", "FREE")).upper() == "FREE"
                if is_free:
                    if db_manager.staged_orders is not None:
                        db_manager.staged_orders.update_one(
                            {"symbol": sym, "status": {"$in": ["RUNNING", "ACTIVE", "FILLED"]}},
                            {"$set": {"brackets_placed": True, "bracket_mode": "SYNTHETIC_FREE_TIER", "last_bracket_sync": timestamp_str}}
                        )
                else:
                    logger.info(f"Automating Bracket Orders for running holding {sym}: Target @ {target_px}, SL @ {sl_px}")
                    bracket_res = megabull_service.place_bracket_orders(sym, holding, target_px, sl_px)
                    brackets_placed_count += 1
                    try:
                        if db_manager.staged_orders is not None:
                            db_manager.staged_orders.update_one(
                                {"symbol": sym, "status": {"$in": ["RUNNING", "ACTIVE", "FILLED"]}},
                                {"$set": {
                                    "brackets_placed": True,
                                    "target_order": bracket_res.get("target_order"),
                                    "sl_order": bracket_res.get("sl_order"),
                                    "last_bracket_sync": timestamp_str
                                }}
                            )
                    except Exception:
                        pass

        # ------------------------------------------------------------------
        # STAGE 4: COMPLETED (Bought -> Sold, or Short Sell -> Covered)
        # ------------------------------------------------------------------
        try:
            col_staged = db_manager.staged_orders
            if col_staged is not None and holdings_ok:
                active_tracked = list(col_staged.find({"status": {"$in": ["ACTIVE", "RUNNING", "FILLED", "EXIT_SUBMITTED"]}}))
                for tracked in active_tracked:
                    if not isinstance(tracked, dict) or tracked.get("is_liquidation_order"):
                        continue
                    t_sym = str(tracked.get("symbol", "")).strip().upper()
                    if t_sym in newly_submitted_symbols:
                        continue
                    if t_sym not in active_symbols_map:
                        logger.info(f"Holding {t_sym} exited! Trade completed. Cancelling opposing open brackets.")
                        self._exiting_symbols.discard(t_sym)
                        has_future_staged = col_staged.find_one({"symbol": t_sym, "status": {"$in": ["STAGED_OFFMARKET", "AMO"]}})
                        if isinstance(has_future_staged, dict):
                            megabull_service.cancel_open_orders(t_sym, preserve_staged_entries=True)
                        else:
                            megabull_service.cancel_open_orders(t_sym)

                        t_action = str(tracked.get("action", "BUY")).upper()
                        is_short_roundtrip = "SELL" in t_action or "SHORT" in t_action
                        completion_stage = (
                            OrderLifecycleStage.COMPLETED_SHORT_TO_COVERED
                            if is_short_roundtrip
                            else OrderLifecycleStage.COMPLETED_BOUGHT_TO_SOLD
                        )
                        orders_by_stage[completion_stage] += 1
                        completed_count += 1

                        col_staged.update_one(
                            {"_id": tracked["_id"]},
                            {"$set": {
                                "status": "COMPLETED",
                                "lifecycle_stage": completion_stage,
                                "outcome": tracked.get("exit_reason") or "TARGET_OR_SL_HIT",
                                "completed_at": timestamp_str
                            }}
                        )

                        # Cascade closure to pair partner if one leg closed directly on broker
                        t_pid = tracked.get("pair_id")
                        if t_pid:
                            try:
                                for pdoc in list(col_staged.find({"pair_id": t_pid, "status": {"$in": ["RUNNING", "ACTIVE", "FILLED", "PENDING"]}})):
                                    if not isinstance(pdoc, dict):
                                        continue
                                    psym = str(pdoc.get("symbol", "")).strip().upper()
                                    if not psym or psym == t_sym:
                                        continue
                                    if str(pdoc.get("status", "")).upper() == "PENDING" and psym not in active_symbols_map:
                                        megabull_service.cancel_open_orders(psym, preserve_staged_entries=True)
                                        col_staged.update_one(
                                            {"_id": pdoc.get("_id")},
                                            {"$set": {"status": "CANCELLED", "cancel_reason": f"Pair partner {t_sym} completed", "cancelled_at": timestamp_str}}
                                        )
                                    elif psym in active_symbols_map and psym not in self._exiting_symbols:
                                        col_staged.update_one({"_id": pdoc.get("_id")}, {"$set": {"partner_exited": True}})
                                        ph = active_symbols_map[psym]
                                        pqty = int(ph.get("qty", 0) or 0)
                                        if market_open and not is_liq_armed and pqty != 0:
                                            plock = col_staged.find_one_and_update(
                                                {"_id": pdoc.get("_id"), "status": {"$in": ["RUNNING", "ACTIVE", "FILLED"]}},
                                                {"$set": {"status": "EXIT_SUBMITTED", "exit_locked_at": timestamp_str, "exit_reason": f"Pair partner {t_sym} completed"}}
                                            )
                                            if plock is not None:
                                                self._exiting_symbols.add(psym)
                                                pres = megabull_service.place_order(
                                                    symbol=psym,
                                                    action="SELL" if pqty > 0 else "BUY",
                                                    quantity=abs(pqty),
                                                    price=0.0,
                                                    strategy="PAIR_PARTNER_EXIT",
                                                    order_type="MKT",
                                                    enforce_duplicate_check=False,
                                                    is_exit=True,
                                                    persist_staged=False,
                                                )
                                                if not (isinstance(pres, dict) and pres.get("status") == "SUCCESS"):
                                                    self._exiting_symbols.discard(psym)
                                                    col_staged.update_one({"_id": pdoc.get("_id")}, {"$set": {"status": "RUNNING", "partner_exited": True}})
                            except Exception as stage4_pair_err:
                                logger.warning(f"Stage 4 pair partner cleanup error for {t_pid}: {stage4_pair_err}")
        except Exception as e:
            logger.error(f"Error handling STAGE 4 (COMPLETED): {e}")

        # Account for historical completed trades
        historical_closed = megabull_service.get_historical_completed_trades()
        for hc in historical_closed:
            if isinstance(hc, dict):
                stg = hc.get("lifecycle_stage", OrderLifecycleStage.COMPLETED_BOUGHT_TO_SOLD)
            else:
                stg = OrderLifecycleStage.COMPLETED_BOUGHT_TO_SOLD
            if stg in orders_by_stage:
                orders_by_stage[stg] += 1

        return {
            "status": "SUCCESS",
            "market_open": market_open,
            "timestamp": timestamp_str,
            "amo_fired_count": amo_fired_count,
            "pending_to_running_count": pending_to_running_count,
            "brackets_placed_count": brackets_placed_count,
            "completed_count": completed_count,
            "orders_by_stage": orders_by_stage
        }

    def sync_portfolio_state(self) -> Dict[str, Any]:
        """
        Synchronizes overall account balance, portfolio valuation, unrealized/realized P&L,
        and saves a unified snapshot into MongoDB `system_state` collection (`_id: "portfolio_live_state"`).
        """
        summary = megabull_service.get_portfolio_summary()
        now_str = get_ist_now().strftime("%Y-%m-%d %H:%M:%S")
        state_doc = {
            "_id": "portfolio_live_state",
            "account_balance": summary.get("total_capital_had", 0.0),
            "capital_put_in_stocks": summary.get("capital_put_in_stocks", 0.0),
            "capital_remaining": summary.get("capital_remaining", 0.0),
            "total_invested": summary.get("total_invested", 0.0),
            "current_valuation": summary.get("total_current", 0.0),
            "net_worth": summary.get("net_worth", 0.0),
            "total_pnl": summary.get("total_pnl", 0.0),
            "total_pnl_pct": summary.get("total_pnl_pct", 0.0),
            "total_charges_paid": summary.get("total_charges_paid", 0.0),
            "running_orders_count": summary.get("running_orders_count", 0),
            "pending_orders_count": summary.get("pending_orders_count", 0),
            "amo_orders_count": summary.get("amo_orders_count", 0),
            "completed_orders_count": summary.get("completed_orders_count", 0),
            "orders_by_stage": summary.get("orders_by_stage", {}),
            "market_open": megabull_service.is_market_open(),
            "last_updated_at": now_str
        }

        try:
            if db_manager.system_state is not None:
                db_manager.system_state.update_one(
                    {"_id": "portfolio_live_state"},
                    {"$set": state_doc},
                    upsert=True
                )
        except Exception as e:
            logger.debug(f"Could not persist portfolio_live_state: {e}")

        # Automatically update persistent trades record CSV on disk (throttled to 5 min open / once per closed window)
        try:
            win_key = get_market_cache_window_key()
            now_csv = time.time()
            should_save_csv = (
                win_key != self._last_csv_save_win
                or (not win_key.startswith("EOD_") and (now_csv - self._last_csv_save_ts) >= 300.0)
            )
            if should_save_csv:
                from online.services.orders_service import orders_service
                orders_service.save_trades_record_csv()
                self._last_csv_save_ts = now_csv
                self._last_csv_save_win = win_key
        except Exception as e:
            logger.debug(f"Could not auto-save trades_record.csv: {e}")

        return state_doc

    def tick(self) -> Dict[str, Any]:
        """
        Executes one complete live synchronization cycle:
        1. Acquires non-reentrant thread lock + distributed MongoDB lease to prevent overlapping ticks.
        2. Fetches and caches live prices (LTP).
        3. Reconciles and manages order lifecycle (AMO, Pending, Running, Completed).
        4. Syncs portfolio state to MongoDB Atlas.
        """
        now_str = get_ist_now().strftime("%Y-%m-%d %H:%M:%S")
        if not self._tick_lock.acquire(blocking=False):
            return {
                "status": "SKIPPED_OVERLAP",
                "tick_number": self.sync_count,
                "timestamp": now_str
            }

        if not self._acquire_distributed_tick_lock():
            self._tick_lock.release()
            return {
                "status": "SKIPPED_OVERLAP",
                "tick_number": self.sync_count,
                "timestamp": now_str
            }

        start_t = time.time()
        self.sync_count += 1
        self.last_sync_time = now_str

        try:
            if not self._startup_reconciled:
                self.reconcile_startup_state()
            try:
                from online.services.stock_chart_service import stock_chart_service
                stock_chart_service.purge_stale_cache(force=False)
            except Exception:
                pass
            prices_res = self.fetch_and_update_prices()
            lifecycle_res = self.sync_orders_lifecycle()
            portfolio_res = self.sync_portfolio_state()

            elapsed = round(time.time() - start_t, 3)
            summary = {
                "status": "SUCCESS",
                "tick_number": self.sync_count,
                "timestamp": now_str,
                "elapsed_seconds": elapsed,
                "market_open": lifecycle_res.get("market_open", False),
                "prices_updated": prices_res.get("updated_count", 0),
                "amo_fired": lifecycle_res.get("amo_fired_count", 0),
                "brackets_placed": lifecycle_res.get("brackets_placed_count", 0),
                "completed_count": lifecycle_res.get("completed_count", 0),
                "orders_by_stage": lifecycle_res.get("orders_by_stage", {}),
                "portfolio_net_worth": portfolio_res.get("net_worth", 0.0),
                "total_pnl": portfolio_res.get("total_pnl", 0.0)
            }
            self.last_summary = summary
            self.last_error = None
            return summary
        except Exception as e:
            logger.error(f"Error during LiveSyncWorker tick: {e}", exc_info=True)
            self.last_error = str(e)
            return {
                "status": "ERROR",
                "tick_number": self.sync_count,
                "timestamp": now_str,
                "error": str(e)
            }
        finally:
            self._release_distributed_tick_lock()
            self._tick_lock.release()

    def start_sync_loop(self, interval_seconds: Optional[int] = None, run_once: bool = False):
        """
        Runs the live synchronization loop continuously (for standalone CLI daemon execution).
        """
        if interval_seconds:
            self.interval_seconds = interval_seconds

        self.is_running = True
        self._stop_requested = False
        logger.info(f"LiveSyncWorker started. Poll interval: {self.interval_seconds}s (run_once={run_once})")

        try:
            while not self._stop_requested:
                res = self.tick()
                logger.info(
                    f"Tick #{res.get('tick_number')} | Market: {'OPEN' if res.get('market_open') else 'CLOSED'} | "
                    f"Prices: {res.get('prices_updated', 0)} | "
                    f"AMO: {res.get('orders_by_stage', {}).get(OrderLifecycleStage.WILL_BE_PUT_AMO, 0)} | "
                    f"Pending: {res.get('orders_by_stage', {}).get(OrderLifecycleStage.PENDING, 0)} | "
                    f"Bought: {res.get('orders_by_stage', {}).get(OrderLifecycleStage.RUNNING_BOUGHT, 0)} | "
                    f"Short: {res.get('orders_by_stage', {}).get(OrderLifecycleStage.RUNNING_SHORT_SELLED, 0)} | "
                    f"Done: {res.get('orders_by_stage', {}).get(OrderLifecycleStage.COMPLETED_BOUGHT_TO_SOLD, 0) + res.get('orders_by_stage', {}).get(OrderLifecycleStage.COMPLETED_SHORT_TO_COVERED, 0)}"
                )
                if run_once:
                    break
                time.sleep(self.interval_seconds)
        except KeyboardInterrupt:
            logger.info("LiveSyncWorker received KeyboardInterrupt. Exiting cleanly.")
        finally:
            self.is_running = False

    async def run_async_loop(self, interval_seconds: Optional[int] = None):
        """
        Runs the live synchronization loop asynchronously (for FastAPI lifespan background task).
        During NSE open hours (09:15-15:30 IST): syncs lifecycle every `interval_seconds` (15s).
        During closed hours / weekends: syncs ONCE per EOD window (15:30 / 16:00+) and sleeps 300s,
        while waking promptly at 09:15 IST on trading mornings.
        """
        if interval_seconds:
            self.interval_seconds = interval_seconds

        self.is_running = True
        self._stop_requested = False
        logger.info(f"Async LiveSyncWorker started. Open poll interval: {self.interval_seconds}s")

        try:
            while not self._stop_requested:
                now_ist = get_ist_now()
                market_open_now = is_nse_market_open(now_ist)
                if market_open_now:
                    self._last_closed_sync_win = ""
                    await asyncio.to_thread(self.tick)
                    await asyncio.sleep(max(5, int(self.interval_seconds or 15)))
                else:
                    win_key = get_market_cache_window_key(now_ist)
                    if self.sync_count == 0 or win_key != self._last_closed_sync_win:
                        await asyncio.to_thread(self.tick)
                        self._last_closed_sync_win = win_key
                    sleep_sec = 300.0
                    # Wake cleanly right at 09:15:00 IST on trading weekdays instead of sleeping past market open
                    if now_ist.weekday() < 5 and (now_ist.hour, now_ist.minute) < (9, 15):
                        open_dt = now_ist.replace(hour=9, minute=15, second=0, microsecond=0)
                        secs_to_open = max(5.0, (open_dt - now_ist).total_seconds())
                        sleep_sec = min(sleep_sec, secs_to_open)
                    await asyncio.sleep(sleep_sec)
        except asyncio.CancelledError:
            logger.info("Async LiveSyncWorker task cancelled cleanly.")
        finally:
            self.is_running = False


# Export singleton instance
live_sync_worker = LiveSyncWorker()
