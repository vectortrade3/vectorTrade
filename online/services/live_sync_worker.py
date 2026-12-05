"""
VectorTrade - Live Full-Time Market & Order Synchronization Engine
Continuously fetches real-time prices (LTP), synchronizes order lifecycle statuses
(AMO, Pending, Running Bought/Short, Completed), places automated bracket orders (Target & SL),
and updates MongoDB Atlas live state collections.
"""

import os
import sys
import time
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
from core.schedule_utils import get_ist_today, is_execution_date_due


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
        self.last_sync_time: Optional[str] = None
        self.sync_count: int = 0
        self.last_error: Optional[str] = None
        self.price_cache: Dict[str, Dict[str, Any]] = {}
        self._price_timestamps: Dict[str, float] = {}
        self._startup_reconciled: bool = False
        self.last_summary: Dict[str, Any] = {}
        self._monitored_symbols: Set[str] = set()
        self._exiting_symbols: Set[str] = set()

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

            # 4. From MongoDB signals watchlist
            try:
                if db_manager.signals_watchlist is not None:
                    for doc in db_manager.signals_watchlist.find({}, {"symbol": 1}).limit(20):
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
        2. RUNNING / ACTIVE / EXIT_SUBMITTED absent from holdings -> promote to COMPLETED.
        3. Orphan MegaBull holdings missing from MongoDB -> create tracked RUNNING record with protective 2%/4% SL/TP.
        """
        timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        promoted_running = 0
        promoted_completed = 0
        orphans_tracked = 0

        col_staged = db_manager.staged_orders
        if col_staged is None:
            self._startup_reconciled = True
            return {"status": "SKIPPED_NO_DB"}

        try:
            raw_holdings = megabull_service.get_holdings(enrich_ltp=False)
            active_map = {
                str(h.get("symbol", "")).strip().upper(): h
                for h in raw_holdings if int(h.get("qty", 0)) != 0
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
        1. WILL_BE_PUT_AMO: Check if market opened; if open, submits orders or triggers liquidation.
        2. PENDING: Checks if open broker order was filled on MegaBull; transitions to RUNNING.
        3. RUNNING (BOUGHT / SHORT SELLED): Calculates live P&L, places/re-arms Target & SL brackets.
        4. COMPLETED: Trade exited; cancels opposing brackets, records completion metadata & Net P&L.
        """
        market_open = megabull_service.is_market_open()
        timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Pull live broker state
        raw_holdings = megabull_service.get_holdings(enrich_ltp=True)
        raw_orders = megabull_service.get_orders()
        open_orders = raw_orders.get("open", [])
        executed_orders = raw_orders.get("executed", [])

        active_symbols_map = {
            str(h.get("symbol", "")).strip().upper(): h
            for h in raw_holdings if int(h.get("qty", 0)) != 0
        }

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
        liq_halt_reason = ""
        is_maint_paused = False
        maint_reason = ""
        try:
            pause_res = megabull_service.is_trading_paused_for_maintenance()
            if isinstance(pause_res, tuple) and len(pause_res) >= 2:
                is_maint_paused, maint_reason = bool(pause_res[0]), str(pause_res[1] or "")
            liq_status = megabull_service.get_liquidation_status()
            liq_mode = str(liq_status.get("mode", "LIQUIDATE_ONLY")).upper()
            is_liq_armed = bool(liq_status.get("armed", False))
            if is_liq_armed and market_open:
                logger.info(f"Market is OPEN & Liquidation Armed ({liq_mode}): Executing portfolio liquidation first.")
                liq_res = megabull_service.liquidate_all_positions(force_market_open=True, mode=liq_mode)
                if db_manager.staged_orders is not None and liq_res.get("status") == "SUCCESS":
                    db_manager.staged_orders.update_many(
                        {"is_liquidation_order": True},
                        {"$set": {"status": "EXECUTED", "executed_at": timestamp_str, "result": liq_res}}
                    )
                amo_fired_count += 1
                if liq_mode == "SQUARE_OFF_WITH_TRADE" and not bool(megabull_service.get_liquidation_status().get("armed", False)):
                    # Re-fetch now-cleared holdings/orders and proceed with today's confirmed entries in same cycle
                    raw_holdings = megabull_service.get_holdings(enrich_ltp=True)
                    raw_orders = megabull_service.get_orders()
                    open_orders = raw_orders.get("open", [])
                    executed_orders = raw_orders.get("executed", [])
                    active_symbols_map = {
                        str(h.get("symbol", "")).strip().upper(): h
                        for h in raw_holdings if int(h.get("qty", 0)) != 0
                    }
                    try:
                        from online.services.risk_calculator import risk_calculator
                        risk_calculator._cached_trading_settings = None
                        risk_calculator._cached_broker_capital = None
                    except Exception:
                        pass
            halt_res = megabull_service.is_buying_halted_by_liquidation()
            if isinstance(halt_res, tuple) and len(halt_res) >= 2:
                is_liq_halted, liq_halt_reason = bool(halt_res[0]), str(halt_res[1] or "")
            else:
                is_liq_halted = bool(liq_status.get("armed", False))
                liq_halt_reason = ""
            is_liq_armed = bool(megabull_service.get_liquidation_status().get("armed", False))
        except Exception as e:
            logger.error(f"Error handling scheduled emergency liquidation: {e}")

        if is_maint_paused:
            logger.debug(f"[LiveSync] Maintenance trading pause active: {maint_reason}")
            return {
                "status": "PAUSED_MAINTENANCE",
                "message": maint_reason,
                "amo_fired": 0,
                "pending_to_running": 0,
                "brackets_placed": 0,
                "completed": 0,
                "orders_by_stage": orders_by_stage,
                "timestamp": timestamp_str
            }

        # ------------------------------------------------------------------
        # STAGE 1: WILL_BE_PUT_AMO (Staged Off-Market Orders)
        # ------------------------------------------------------------------
        try:
            col_staged = db_manager.staged_orders
            if col_staged is not None:
                # If market is actively OPEN and no staged orders exist at all, auto-evaluate candidate setups
                # STRICT: Never auto-allocate or stage new buys while liquidation is armed or executed today
                today_tag = datetime.now().strftime("%Y%m%d")
                existing_pending_staged = col_staged.count_documents({
                    "status": {"$in": ["STAGED_OFFMARKET", "AMO"]},
                    "is_liquidation_order": {"$ne": True}
                })
                staged_count_today = col_staged.count_documents({"is_auto_allocated": True, "_id": {"$regex": f"_{today_tag}$"}})
                if market_open and not is_liq_halted and existing_pending_staged == 0 and staged_count_today == 0:
                    try:
                        from online.services.risk_calculator import risk_calculator
                        risk_calculator.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=True)
                    except Exception as alloc_e:
                        logger.debug(f"Market-open candidate auto-allocation skipped: {alloc_e}")

                staged_docs = list(col_staged.find({"status": {"$in": ["STAGED_OFFMARKET", "AMO"]}}))
                for so in staged_docs:
                    so_status = str(so.get("status", "")).strip().upper()
                    if so_status and so_status not in ("STAGED_OFFMARKET", "AMO"):
                        continue
                    s_id = so.get("_id")
                    s_sym = str(so.get("symbol", "")).strip().upper()
                    s_qty = int(so.get("quantity", so.get("qty", 1)))
                    raw_act = str(so.get("action", so.get("type", "BUY"))).upper()
                    s_action = "SELL" if "SELL" in raw_act or "SHORT" in raw_act else "BUY"
                    s_price = float(so.get("price", so.get("entry_price", 0.0)))
                    s_token = str(so.get("instrument_token", megabull_service.get_instrument_token(s_sym)))
                    is_liq = bool(so.get("is_liquidation_order", False))

                    if is_liq:
                        # Handled atomically above
                        continue

                    if is_liq_halted and s_action == "BUY":
                        col_staged.update_one(
                            {"_id": s_id},
                            {"$set": {
                                "status": "CANCELLED",
                                "cancel_reason": liq_halt_reason or "Blocked by Square Off day halt",
                                "cancelled_at": timestamp_str
                            }}
                        )
                        continue

                    orders_by_stage[OrderLifecycleStage.WILL_BE_PUT_AMO] += 1

                    # If market is OPEN, execute staged AMO order atomically ONLY on scheduled execution_date
                    if market_open:
                        exec_date = str(so.get("execution_date") or so.get("valid_for_date") or "").strip()[:10]
                        today_ist_dt = get_ist_today()
                        today_ist_str = today_ist_dt.strftime("%Y-%m-%d")
                        if exec_date and not is_execution_date_due(exec_date, ref_date=today_ist_dt):
                            if exec_date < today_ist_str:
                                col_staged.update_one(
                                    {"_id": s_id},
                                    {"$set": {
                                        "status": "EXPIRED",
                                        "stage_reason": f"Expired: scheduled execution_date {exec_date} passed (today {today_ist_str}).",
                                        "checked_at": timestamp_str,
                                    }}
                                )
                            else:
                                logger.debug(f"Holding staged order {s_sym} until execution_date={exec_date} (today={today_ist_str}).")
                            continue

                        # Guard 1: If already holding this symbol, promote to RUNNING instead of duplicate buy
                        if s_sym in active_symbols_map:
                            col_staged.update_one(
                                {"_id": s_id},
                                {"$set": {"status": "RUNNING", "stage_reason": "Already held in MegaBull", "checked_at": timestamp_str}}
                            )
                            continue

                        # Guard 2: Acquire atomic MongoDB lock before calling broker API
                        locked_doc = col_staged.find_one_and_update(
                            {"_id": s_id, "status": {"$in": ["STAGED_OFFMARKET", "AMO"]}},
                            {"$set": {"status": "ENTRY_SUBMITTED", "locked_at": timestamp_str}}
                        )
                        if locked_doc is None:
                            # Already claimed by another tick/worker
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
                                order_type="MKT" if megabull_service.is_market_open() else so.get("order_type", "LIMIT"),
                                enforce_duplicate_check=True
                            )
                        except Exception as broker_exc:
                            logger.error(f"Broker call exception for {s_sym}: {broker_exc}. Marking NEEDS_RECONCILIATION.")
                            col_staged.update_one(
                                {"_id": s_id},
                                {"$set": {"status": "NEEDS_RECONCILIATION", "stage_reason": str(broker_exc), "checked_at": timestamp_str}}
                            )
                            continue

                        if order_res.get("status") == "SUCCESS":
                            is_filled = order_res.get("case") == "FILLED" or order_res.get("order", {}).get("status") == "FILLED"
                            col_staged.update_one(
                                {"_id": s_id},
                                {"$set": {
                                    "status": "RUNNING" if is_filled else "PENDING",
                                    "broker_order_id": order_res.get("order_id") or order_res.get("order", {}).get("order_id"),
                                    "submitted_at": timestamp_str,
                                    "fill_price": order_res.get("fill_price") or order_res.get("order", {}).get("fill_price", s_price),
                                    "order_response": order_res
                                }}
                            )
                            amo_fired_count += 1
                            newly_submitted_symbols.add(s_sym)
                        elif order_res.get("code") == "INSUFFICIENT_ALLOCATED_CAPITAL":
                            logger.warning(f"Staged AMO order for {s_sym} held: {order_res.get('error')}")
                            col_staged.update_one(
                                {"_id": s_id},
                                {"$set": {
                                    "status": "SKIPPED_INSUFFICIENT_CAPITAL",
                                    "stage_reason": order_res.get("error"),
                                    "checked_at": timestamp_str
                                }}
                            )
                        else:
                            curr_attempts = int(so.get("attempt_count", 0)) + 1
                            err_msg = order_res.get("error", "Rejected by broker")
                            logger.warning(f"Staged order for {s_sym} attempt {curr_attempts} rejected: {err_msg}")
                            update_fields = {
                                "attempt_count": curr_attempts,
                                "stage_reason": err_msg,
                                "checked_at": timestamp_str,
                                "status": "REJECTED_BY_BROKER" if curr_attempts >= 3 else "STAGED_OFFMARKET"
                            }
                            if curr_attempts >= 3:
                                logger.error(f"Staged order for {s_sym} reached max retries (3). Marked as REJECTED_BY_BROKER.")
                            col_staged.update_one(
                                {"_id": s_id},
                                {"$set": update_fields}
                            )
        except Exception as e:
            logger.error(f"Error handling STAGE 1 (WILL_BE_PUT_AMO): {e}")

        # ------------------------------------------------------------------
        # STAGE 2: PENDING (Submitted to MegaBull, Awaiting Price Trigger)
        # ------------------------------------------------------------------
        for po in open_orders:
            po_sym = str(po.get("instrumentName", po.get("symbol", ""))).strip().upper()
            po_price = float(po.get("price", po.get("triggerPrice", 0.0)))
            po_id = str(po.get("orderId", po.get("id", "")))
            orders_by_stage[OrderLifecycleStage.PENDING] += 1

            # Check if this pending order was executed (holding is now present in active holdings)
            if po_sym in active_symbols_map:
                logger.info(f"Pending order {po_id} for {po_sym} executed! Transitioning to RUNNING.")
                pending_to_running_count += 1
                try:
                    if db_manager.staged_orders is not None:
                        db_manager.staged_orders.update_one(
                            {"symbol": po_sym, "status": "PENDING"},
                            {"$set": {"status": "ACTIVE", "executed_at": timestamp_str, "fill_price": po_price}}
                        )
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

            # Resolve target & stoploss prices with strict boundary validation
            entry_px = float(holding.get("avg_buy_price") or holding.get("price") or 0.0)
            target_px = 0.0
            sl_px = 0.0

            # 1. Try reading staged order for current trade
            stg_doc = None
            try:
                if db_manager.staged_orders is not None:
                    stg_doc = db_manager.staged_orders.find_one({"symbol": sym, "status": {"$in": ["RUNNING", "FILLED", "ACTIVE", "COMPLETED"]}})
                    if stg_doc:
                        target_px = float(stg_doc.get("target_price", 0.0))
                        sl_px = float(stg_doc.get("sl_price", 0.0))
                        if entry_px <= 0:
                            entry_px = float(stg_doc.get("fill_price") or stg_doc.get("entry_price") or stg_doc.get("price") or 0.0)
            except Exception:
                pass

            # 1b. Fallback for entry_px from executed broker orders
            if entry_px <= 0:
                for eo in executed_orders:
                    if str(eo.get("instrumentName", eo.get("symbol", ""))).strip().upper() == sym:
                        entry_px = float(eo.get("price") or eo.get("priceAvg") or 0.0)
                        if entry_px > 0:
                            break

            # 1c. Final fallback for entry_px from holding LTP
            if entry_px <= 0:
                entry_px = float(holding.get("ltp") or self.price_cache.get(sym, {}).get("ltp") or 0.0)

            # 2. Try signals_watchlist
            sig = signals_map.get(sym, {})
            if target_px <= 0 or sl_px <= 0:
                target_px = float(sig.get("target_price", 0.0))
                sl_px = float(sig.get("sl_price", 0.0))

            profit_pct = float(sig.get("profit_pct", 0.0)) if sig else 0.0
            loss_pct = float(sig.get("loss_pct", 0.0)) if sig else 0.0

            # 3. Mathematical validation: ensure target > entry > SL for Long (or vice-versa for Short)
            # Re-anchor target & stoploss to actual execution entry price if stale setup targets conflict!
            if entry_px > 0:
                if is_long:
                    if target_px <= entry_px:
                        pct = profit_pct if profit_pct > 0 else 4.0
                        target_px = round(entry_px * (1.0 + pct / 100.0), 2)
                    if sl_px >= entry_px or sl_px <= 0:
                        pct = loss_pct if loss_pct > 0 else 2.0
                        sl_px = round(entry_px * (1.0 - pct / 100.0), 2)
                else:
                    if target_px >= entry_px:
                        pct = profit_pct if profit_pct > 0 else 4.0
                        target_px = round(entry_px * (1.0 - pct / 100.0), 2)
                    if sl_px <= entry_px or sl_px <= 0:
                        pct = loss_pct if loss_pct > 0 else 2.0
                        sl_px = round(entry_px * (1.0 + pct / 100.0), 2)

            has_open_bracket = any(
                str(bo.get("instrumentName", bo.get("symbol", ""))).strip().upper() == sym
                for bo in open_orders
            )

            # Synthetic / Dynamic Target & Stop-loss execution
            # Especially vital for Free-tier accounts where broker restricts remote LIMIT/SL brackets
            ltp = self._get_fresh_ltp(sym, holding)

            # Guard: ensure geometry is strictly valid before evaluating hit
            geom_valid = (
                (is_long and target_px > entry_px and sl_px < entry_px) or
                (not is_long and target_px < entry_px and sl_px > entry_px)
            )

            if market_open and not is_liq_armed and geom_valid and ltp > 0 and entry_px > 0 and sym not in self._exiting_symbols:
                target_hit = (is_long and ltp >= target_px) or (not is_long and ltp <= target_px)
                sl_hit = (is_long and ltp <= sl_px) or (not is_long and ltp >= sl_px)

                if target_hit or sl_hit:
                    hit_reason = (
                        f"TARGET HIT (LTP ₹{ltp:.2f} >= Target ₹{target_px:.2f}, Entry: ₹{entry_px:.2f})"
                        if target_hit
                        else f"STOP LOSS HIT (LTP ₹{ltp:.2f} <= SL ₹{sl_px:.2f}, Entry: ₹{entry_px:.2f})"
                    )
                    # Persistent MongoDB Exit Lock (survives restarts, prevents double-selling)
                    col_staged = db_manager.staged_orders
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
                            # Orphan holding without a RUNNING doc: atomically insert EXIT_SUBMITTED lock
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
                        order_type="MKT",
                        enforce_duplicate_check=False
                    )
                    if exit_res.get("status") == "SUCCESS":
                        logger.info(f"Synthetic bracket square-off successful for {sym}: {exit_res.get('message')}")
                        continue

            # If market is open and brackets are not currently placed, handle bracket state
            # Guard: DO NOT place new bracket orders if emergency liquidation is armed
            if market_open and not is_liq_armed and not is_liq_halted and not has_open_bracket and target_px > 0 and sl_px > 0:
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
                                {"symbol": sym},
                                {"$set": {
                                    "brackets_placed": True,
                                    "target_order": bracket_res.get("target_order"),
                                    "sl_order": bracket_res.get("sl_order"),
                                    "last_bracket_sync": timestamp_str
                                }},
                                upsert=True
                            )
                    except Exception:
                        pass

        # ------------------------------------------------------------------
        # STAGE 4: COMPLETED (Bought -> Sold, or Short Sell -> Covered)
        # ------------------------------------------------------------------
        # Detect trades that were previously tracked as ACTIVE in MongoDB but are no longer in active holdings
        try:
            col_staged = db_manager.staged_orders
            if col_staged is not None:
                active_tracked = list(col_staged.find({"status": {"$in": ["ACTIVE", "RUNNING", "FILLED"]}}))
                for tracked in active_tracked:
                    if not isinstance(tracked, dict):
                        continue
                    t_sym = str(tracked.get("symbol", "")).strip().upper()
                    if t_sym in newly_submitted_symbols:
                        continue
                    if t_sym not in active_symbols_map:
                        # Holding has been closed (Target hit, SL hit, or squared off)
                        logger.info(f"Holding {t_sym} exited! Trade completed. Cancelling opposing open brackets.")
                        self._exiting_symbols.discard(t_sym)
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
                                "outcome": "TARGET_OR_SL_HIT",
                                "completed_at": timestamp_str
                            }}
                        )
        except Exception as e:
            logger.error(f"Error handling STAGE 4 (COMPLETED): {e}")

        # Account for historical completed trades (e.g. TVSMOTOR)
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
            "last_updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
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

        # Automatically update persistent trades record CSV on disk
        try:
            from online.services.orders_service import orders_service
            orders_service.save_trades_record_csv()
        except Exception as e:
            logger.debug(f"Could not auto-save trades_record.csv: {e}")

        return state_doc

    def tick(self) -> Dict[str, Any]:
        """
        Executes one complete live synchronization cycle:
        1. Acquires non-reentrant tick lock to prevent overlapping ticks.
        2. Fetches and caches live prices (LTP).
        3. Reconciles and manages order lifecycle (AMO, Pending, Running, Completed).
        4. Syncs portfolio state to MongoDB Atlas.
        """
        if not self._tick_lock.acquire(blocking=False):
            return {
                "status": "SKIPPED_OVERLAP",
                "tick_number": self.sync_count,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }

        start_t = time.time()
        self.sync_count += 1
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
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
        """
        if interval_seconds:
            self.interval_seconds = interval_seconds

        self.is_running = True
        self._stop_requested = False
        logger.info(f"Async LiveSyncWorker started. Poll interval: {self.interval_seconds}s")

        try:
            while not self._stop_requested:
                # Run the synchronous tick in a thread pool to avoid blocking the async event loop
                await asyncio.to_thread(self.tick)
                await asyncio.sleep(self.interval_seconds)
        except asyncio.CancelledError:
            logger.info("Async LiveSyncWorker task cancelled cleanly.")
        finally:
            self.is_running = False


# Export singleton instance
live_sync_worker = LiveSyncWorker()
