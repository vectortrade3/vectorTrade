"""
VectorTrade - Online Orders Domain Service
Handles business logic for retrieving, formatting, filtering, and summarizing
daily trade setups and buy orders stored in MongoDB Atlas `signals_watchlist`.
"""

import re
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from online.db import db_manager
from online.config import settings
from core.schedule_utils import get_ist_today

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
logger = logging.getLogger("VectorTrade.OrdersService")
logger.setLevel(logging.INFO)


class OrdersService:
    """Service for querying and analyzing live orders from MongoDB."""

    def __init__(self):
        self._cached_summary_stats: Optional[Dict[str, Any]] = None
        self._stats_cache_time: float = 0.0
        self._stats_db_key: Any = None
        self._stats_win_key: str = ""
        self.stats_cache_ttl: float = 300.0
        self._cached_trade_journal: Optional[List[Dict[str, Any]]] = None
        self._journal_cache_time: float = 0.0
        self._journal_db_key: Any = None
        self._journal_win_key: str = ""
        self.journal_cache_ttl: float = 300.0
        self._cached_default_orders: Optional[List[Dict[str, Any]]] = None
        self._orders_cache_time: float = 0.0
        self._orders_db_key: Any = None
        self._orders_win_key: str = ""
        self.orders_cache_ttl: float = 300.0
        self._report_snapshot_cache: Optional[Dict[str, Any]] = None
        self._report_snapshot_time: float = 0.0
        self._report_snapshot_win: str = ""
        self._report_snapshot_db_key: Any = None
        self.report_snapshot_ttl: float = 300.0
        self._cached_strategy_reports: Dict[tuple, tuple] = {}

    def invalidate_cache(self):
        """Invalidates internal in-memory caches on mutations."""
        self._cached_summary_stats = None
        self._stats_cache_time = 0.0
        self._stats_db_key = None
        self._stats_win_key = ""
        self._cached_trade_journal = None
        self._journal_cache_time = 0.0
        self._journal_db_key = None
        self._journal_win_key = ""
        self._cached_default_orders = None
        self._orders_cache_time = 0.0
        self._orders_db_key = None
        self._orders_win_key = ""
        self._report_snapshot_cache = None
        self._report_snapshot_time = 0.0
        self._report_snapshot_win = ""
        self._report_snapshot_db_key = None
        self._cached_strategy_reports.clear()

    @staticmethod
    def _current_db_key() -> tuple:
        return (bool(db_manager._mock_mode), id(db_manager.db))

    @staticmethod
    def _get_cache_window_key() -> str:
        try:
            from core.schedule_utils import get_market_cache_window_key
            return get_market_cache_window_key()
        except Exception:
            return "OPEN_FALLBACK"

    @classmethod
    def _extract_doc_date(cls, doc: Dict[str, Any]) -> str:
        """Extracts YYYY-MM-DD from known date fields or PyMongo ObjectId generation timestamp."""
        if not isinstance(doc, dict):
            return ""
        for k in (
            "execution_date", "valid_for_date", "closed_date", "buy_date",
            "sale_date", "signal_date", "staged_at", "filled_at", "closed_at",
            "date", "created_at", "updated_at", "timestamp",
        ):
            val = str(doc.get(k) or "").strip()
            if len(val) >= 10 and val[:4].isdigit() and val[4] == "-":
                return val[:10]
        oid = doc.get("_id")
        gen_t = getattr(oid, "generation_time", None)
        if gen_t is not None:
            try:
                from core.schedule_utils import IST_TZ
                return gen_t.astimezone(IST_TZ).strftime("%Y-%m-%d")
            except Exception:
                return str(gen_t)[:10]
        return ""

    @staticmethod
    def _normalize_strategy_name(raw_strat: Any) -> str:
        """Maps raw strategy IDs and aliases consistently to canonical display names."""
        s = str(raw_strat or "").strip()
        sl = s.lower()
        if "rsi" in sl or "dip_ladder" in sl or "dip ladder" in sl:
            return "RSI Strategy"
        if "pair" in sl:
            return "Pair Trading"
        if s in ("GLOBAL_FORECAST", "Global Forecast", "", "50MA_PULLBACK", "50_MA_SETUP"):
            return "Global Strategy"
        if "global" in sl:
            return "Global Strategy"
        return s or "Global Strategy"

    @staticmethod
    def normalize_order(doc: Dict[str, Any], trading_settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Converts MongoDB document into a normalized UI/API order object.
        Gracefully handles both legacy and modern schema variations.
        """
        if not doc:
            return {}

        order_id = str(doc.get("_id", ""))
        symbol = str(doc.get("symbol", "")).strip().upper()
        name = str(doc.get("name", symbol)).strip()
        sector = str(doc.get("sector", "General")).strip()
        date = str(doc.get("valid_for_date", doc.get("date", ""))).strip()

        strategy = OrdersService._normalize_strategy_name(doc.get("strategy", doc.get("strategy_id", "Global Strategy")))

        setup_subclass = str(doc.get("setup_subclass", "")).strip()
        setup_num = int(doc.get("setup_num", 1))

        # Default setup labels if missing
        if not setup_subclass:
            if doc.get("pair_id"):
                setup_subclass = f"Pair {doc.get('pair_id')}"
            else:
                setup_subclass = "Global ML Signal" if "Global" in strategy else f"Setup {setup_num}"

        action = str(doc.get("action", "BUY")).strip().upper()
        if "SELL" in action or "SHORT" in action:
            action = "STRONG SELL" if "STRONG" in action else "SELL"
        elif "STRONG" in action or "BUY" in action:
            action = "STRONG BUY" if "STRONG" in action else "BUY"

        # Price levels
        entry_price = float(doc.get("entry_price", doc.get("buy_trigger", 0.0)))
        sl_price = float(doc.get("sl_price", 0.0))
        target_price = float(doc.get("target_price", 0.0))

        # Dynamic Position Sizing & 1% Risk Geometry Model
        from online.services.risk_calculator import risk_calculator
        calc = risk_calculator.calculate_quantity_and_targets(
            entry_price=entry_price,
            sl_price=sl_price,
            action=action,
            trading_settings=trading_settings
        )

        risk_per_share = calc["sl_rupee_per_share"]

        # Use explicitly passed document quantity if valid and > 0, else use 1% risk calculated quantity
        raw_qty = doc.get("quantity")
        if raw_qty is not None and int(raw_qty) > 0:
            quantity = int(raw_qty)
        else:
            quantity = calc["quantity"] if calc["quantity"] > 0 else 1

        total_capital = float(doc.get("total_capital_required", round(entry_price * quantity, 2)))
        loss_at_sl = float(doc.get("loss_at_sl", round(risk_per_share * quantity, 2)))
        if target_price <= 0:
            target_price = calc["target_1_2"]
        profit_at_target = float(doc.get("profit_at_target", round(abs(target_price - entry_price) * quantity, 2)))

        # Capital Affordability Check against Allocated Remaining Capital
        is_exit_action = ("SQUARE" in action) or ("COVER" in action)
        cap_check = risk_calculator.check_capital_for_trade(
            quantity=quantity,
            entry_price=entry_price,
            action=action,
            trading_settings=trading_settings,
            is_exit=is_exit_action,
        )
        is_affordable = bool(cap_check.get("allowed", True))
        allocated_remaining = float(cap_check.get("allocated_remaining_capital", 0.0))
        capital_shortfall = float(cap_check.get("shortfall", 0.0))
        capital_reason = str(cap_check.get("reason", ""))

        is_short_order = ("SELL" in action or "SHORT" in action)
        loss_pct = float(doc.get("loss_pct", round((risk_per_share / entry_price * 100), 2) if entry_price > 0 else 0.0))
        calc_prof_pct = (
            round((entry_price - target_price) / entry_price * 100, 2)
            if is_short_order and entry_price > 0
            else (round((target_price - entry_price) / entry_price * 100, 2) if entry_price > 0 else 0.0)
        )
        profit_pct = float(doc.get("profit_pct", calc_prof_pct))
        risk_reward = str(doc.get("risk_reward", "1 : 2.00"))
        risk_reward_num = float(doc.get("risk_reward_num", 2.0))

        predicted_r = float(doc.get("predicted_r", 0.0))
        ml_confidence = float(doc.get("ml_confidence", round(min(max(predicted_r / 2.0, 0.0), 1.0), 2)))

        status = str(doc.get("status", doc.get("outcome", "ARMED"))).strip().upper()
        outcome_detail = str(doc.get("outcome_detail", "")).strip()
        if not outcome_detail:
            if status == "ARMED":
                outcome_detail = f"Armed for Execution: Buy Trigger ₹{entry_price:.2f}, SL ₹{sl_price:.2f}, Target ₹{target_price:.2f} (1:2 R:R)."
            elif status == "ACTIVE":
                outcome_detail = f"Trade Active: Filled at ₹{entry_price:.2f}."
            else:
                outcome_detail = f"Status: {status}"

        rationale = str(doc.get("rationale", "")).strip()
        if not rationale:
            rationale = f"{strategy} - {setup_subclass}. Strict 1:2.00 R:R geometry with AI expectancy of +{predicted_r:.2f} R."

        return {
            "id": order_id,
            "order_id": order_id,
            "symbol": symbol,
            "name": name,
            "sector": sector,
            "strategy": strategy,
            "setup_subclass": setup_subclass,
            "setup_num": setup_num,
            "action": action,
            "pair_id": doc.get("pair_id"),
            "leg_num": doc.get("leg_num"),
            "execution_date": str(doc.get("execution_date") or date),
            "buy_trigger": round(entry_price, 2),
            "entry_price": round(entry_price, 2),
            "sl_price": round(sl_price if sl_price > 0 else calc["sl_price"], 2),
            "target_price": round(target_price, 2),
            "target_1_1": calc["target_1_1"],
            "target_1_2": calc["target_1_2"],
            "target_1_3": calc["target_1_3"],
            "amt_1_1": calc["amt_1_1"],
            "amt_1_2": calc["amt_1_2"],
            "amt_1_3": calc["amt_1_3"],
            "within_1_pct_risk": loss_at_sl <= calc["risk_per_trade"],
            "risk_per_share": round(risk_per_share, 2),
            "quantity": quantity,
            "total_capital_required": round(total_capital, 2),
            "loss_at_sl": round(loss_at_sl, 2),
            "profit_at_target": round(profit_at_target, 2),
            "loss_pct": round(loss_pct, 2),
            "profit_pct": round(profit_pct, 2),
            "risk_reward": risk_reward,
            "risk_reward_num": round(risk_reward_num, 2),
            "predicted_r": round(predicted_r, 2),
            "ml_confidence": round(ml_confidence, 2),
            "status": status,
            "outcome_detail": outcome_detail,
            "rationale": rationale,
            "rsi": float(doc.get("rsi", 0.0)),
            "atr": float(doc.get("atr", 0.0)),
            "ma50": float(doc.get("ma50", 0.0)),
            "dist_low_bb": float(doc.get("dist_low_bb", 0.0)),
            "dist_low_ma50": float(doc.get("dist_low_ma50", 0.0)),
            "is_latest": bool(doc.get("is_latest", True)),
            "valid_for_date": date,
            "synced_at": str(doc.get("synced_at", "")),
            "is_in_portfolio": bool(doc.get("is_in_portfolio", False)),
            "portfolio_status": str(doc.get("portfolio_status", "NONE")),
            "portfolio_reason": doc.get("portfolio_reason"),
            "is_affordable": is_affordable,
            "allocated_remaining_capital": allocated_remaining,
            "capital_shortfall": capital_shortfall,
            "capital_reason": capital_reason
        }

    def get_orders(
        self,
        status: Optional[str] = None,
        strategy: Optional[str] = None,
        setup_num: Optional[int] = None,
        search: Optional[str] = None,
        session_date: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Queries signals_watchlist collection with filters, applies normalization,
        and returns orders sorted with ARMED first, then by predicted_r descending.
        """
        import time
        now = time.time()
        db_key = self._current_db_key()
        win_key = self._get_cache_window_key()
        is_default_query = (
            not status
            and not strategy
            and setup_num is None
            and not search
            and not session_date
            and limit == 100
        )
        if (
            is_default_query
            and self._cached_default_orders is not None
            and self._orders_db_key == db_key
            and self._orders_win_key == win_key
            and (win_key.startswith("EOD_") or (now - self._orders_cache_time) < self.orders_cache_ttl)
        ):
            return list(self._cached_default_orders)

        col = db_manager.signals_watchlist
        if col is None:
            logger.warning("MongoDB signals_watchlist collection is unavailable.")
            return []

        query: Dict[str, Any] = {}

        # Status filter
        if status and status.upper() != "ALL":
            query["status"] = status.upper()

        # Strategy filter
        if strategy and strategy.upper() != "ALL":
            strat_clean = strategy.strip()
            # Match either plain name or slug
            query["$or"] = [
                {"strategy": strat_clean},
                {"strategy_id": strat_clean.replace(" ", "_").upper()}
            ]

        # Setup filter
        if setup_num is not None and setup_num > 0:
            query["setup_num"] = setup_num

        # Date filter
        if session_date:
            query["valid_for_date"] = session_date

        # Search filter (Symbol or Name)
        if search:
            search_str = search.strip()
            regex = {"$regex": re.escape(search_str), "$options": "i"}
            if "$or" in query:
                # Merge into an $and query
                query = {"$and": [query, {"$or": [{"symbol": regex}, {"name": regex}]}]}
            else:
                query["$or"] = [{"symbol": regex}, {"name": regex}]

        try:
            cursor = col.find(query).limit(limit)
            raw_docs = list(cursor)
            if not session_date:
                raw_docs = self._filter_latest_active_signals(raw_docs)
            from online.services.risk_calculator import risk_calculator
            t_settings = risk_calculator.get_trading_settings()
            orders = [self.normalize_order(doc, trading_settings=t_settings) for doc in raw_docs]

            # Enrich orders with live MegaBull portfolio presence (duplicate check)
            try:
                from online.services.megabull_service import megabull_service
                holdings = megabull_service.get_holdings(enrich_ltp=False)
                open_orders = megabull_service.get_orders().get("open", [])

                held_symbols = {str(h.get("symbol", "")).strip().upper(): h for h in holdings if int(h.get("qty", 0)) != 0}
                pending_symbols = {str(o.get("instrumentName", o.get("symbol", ""))).strip().upper(): o for o in open_orders}

                # Check staged off-market (AMO) orders from MongoDB Atlas
                staged_symbols = {}
                if db_manager.staged_orders is not None:
                    try:
                        for so in db_manager.staged_orders.find({"status": {"$in": ["STAGED_OFFMARKET", "PENDING"]}}):
                            s_sym = str(so.get("symbol", "")).strip().upper()
                            if s_sym:
                                staged_symbols[s_sym] = so
                    except Exception as stg_err:
                        logger.debug(f"Could not read staged_orders collection: {stg_err}")

                for o in orders:
                    sym = o.get("symbol", "").upper()
                    if sym in held_symbols:
                        o["is_in_portfolio"] = True
                        o["portfolio_status"] = "RUNNING_HOLDING"
                        o["portfolio_reason"] = f"Symbol '{sym}' is already active in your portfolio holdings (Qty: {held_symbols[sym].get('qty')})."
                    elif sym in staged_symbols:
                        o["is_in_portfolio"] = True
                        o["portfolio_status"] = "WILL_BE_PUT_AMO"
                        o["portfolio_reason"] = f"Symbol '{sym}' has an AMO staged order (will be placed at market open 09:15)."
                    elif sym in pending_symbols:
                        o["is_in_portfolio"] = True
                        o["portfolio_status"] = "ORDER_PENDING"
                        o["portfolio_reason"] = f"Symbol '{sym}' already has a pending order waiting on MegaBull."
                    else:
                        o["is_in_portfolio"] = False
                        o["portfolio_status"] = "NONE"
                        o["portfolio_reason"] = None
            except Exception as e:
                logger.debug(f"Could not enrich orders with portfolio status: {e}")
                for o in orders:
                    o["is_in_portfolio"] = False
                    o["portfolio_status"] = "NONE"
                    o["portfolio_reason"] = None

            # Sorting: ARMED first, then by predicted_r desc, then symbol
            def sort_key(o):
                is_armed = 1 if o["status"] == "ARMED" else 0
                return (is_armed, o["predicted_r"], o["profit_pct"])

            orders.sort(key=sort_key, reverse=True)
            if is_default_query:
                self._cached_default_orders = list(orders)
                self._orders_cache_time = time.time()
                self._orders_db_key = db_key
                self._orders_win_key = win_key
            return orders
        except Exception as e:
            logger.error(f"Error querying signals_watchlist: {e}")
            return []

    def get_order_by_id(self, order_id: str) -> Optional[Dict[str, Any]]:
        """Returns a single order by ID or None."""
        col = db_manager.signals_watchlist
        if col is None:
            return None
        try:
            doc = col.find_one({"_id": order_id})
            if doc:
                return self.normalize_order(doc)
            return None
        except Exception as e:
            logger.error(f"Error finding order {order_id}: {e}")
            return None

    @staticmethod
    def _get_doc_execution_date(doc: Dict[str, Any]) -> str:
        """Extracts the YYYY-MM-DD execution/target date from a signal or staged order doc."""
        return str(
            doc.get("execution_date")
            or doc.get("valid_for_date")
            or doc.get("buy_date")
            or doc.get("date")
            or ""
        ).strip()[:10]

    @classmethod
    def _filter_latest_active_signals(cls, docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Keeps only non-expired/non-superseded signals whose execution_date >= today (IST),
        and if multiple upcoming dates exist, keeps only the latest execution_date batch.
        """
        if not docs:
            return []
        today_str = get_ist_today().strftime("%Y-%m-%d")
        valid_docs: List[Dict[str, Any]] = []
        upcoming_dates: List[str] = []

        for d in docs:
            st = str(d.get("status", d.get("outcome", "ARMED"))).strip().upper()
            if st in ("EXPIRED", "SUPERSEDED", "CANCELLED", "REJECTED"):
                continue
            exec_dt = cls._get_doc_execution_date(d)
            if exec_dt and len(exec_dt) == 10 and exec_dt < today_str and st in ("ARMED", "READY", "PENDING", "STAGED_OFFMARKET"):
                continue
            valid_docs.append(d)
            if exec_dt and len(exec_dt) == 10 and st in ("ARMED", "READY"):
                upcoming_dates.append(exec_dt)

        if upcoming_dates:
            latest_dt = max(upcoming_dates)
            valid_docs = [
                d for d in valid_docs
                if str(d.get("status", d.get("outcome", "ARMED"))).strip().upper() not in ("ARMED", "READY")
                or not cls._get_doc_execution_date(d)
                or cls._get_doc_execution_date(d) == latest_dt
            ]
        return valid_docs

    def _get_nav_orders_count(self, armed_count: int) -> int:
        """Returns true queued/scheduled orders count for the navbar badge."""
        try:
            from online.services.megabull_service import megabull_service
            halted, _, liq_data = megabull_service.is_buying_halted_by_liquidation()
            liq_mode = str((liq_data or {}).get("mode", "LIQUIDATE_ONLY")).upper()
            if halted and liq_mode == "LIQUIDATE_ONLY":
                staged_col = db_manager.staged_orders
                if staged_col is not None:
                    cnt = staged_col.count_documents({
                        "is_liquidation_order": True,
                        "status": "SCHEDULED_LIQUIDATION"
                    })
                    if cnt > 0:
                        return int(cnt)
                return len(megabull_service.get_scheduled_liquidation_orders())
        except Exception as e:
            logger.debug(f"Could not compute liquidation nav orders count: {e}")
        return int(armed_count)

    def get_order_summary_stats(self, force_refresh: bool = False) -> Dict[str, Any]:
        """Computes summary KPI statistics across all current signals (5m open TTL / EOD window hold)."""
        import time
        now = time.time()
        db_key = self._current_db_key()
        win_key = self._get_cache_window_key()
        if (
            not force_refresh
            and self._cached_summary_stats is not None
            and self._stats_db_key == db_key
            and self._stats_win_key == win_key
            and (win_key.startswith("EOD_") or (now - self._stats_cache_time) < self.stats_cache_ttl)
        ):
            return self._cached_summary_stats

        col = db_manager.signals_watchlist
        if col is None:
            return {
                "total_orders": 0,
                "armed_orders_count": 0,
                "nav_orders_count": self._get_nav_orders_count(0),
                "active_orders_count": 0,
                "avg_predicted_r": 0.0,
                "avg_profit_pct": 0.0,
                "avg_loss_pct": 0.0,
                "total_capital_required": 0.0,
                "total_risk_budget": 0.0,
                "strategies_breakdown": {},
                "setups_breakdown": {},
                "latest_date": "",
                "last_sync_timestamp": ""
            }

        try:
            all_docs = list(col.find({}))
            if not all_docs:
                t_settings = {}
                try:
                    from online.services.risk_calculator import risk_calculator
                    t_settings = risk_calculator.get_trading_settings()
                except Exception:
                    pass
                empty_res = {
                    "total_orders": 0,
                    "armed_orders_count": 0,
                    "nav_orders_count": self._get_nav_orders_count(0),
                    "active_orders_count": 0,
                    "avg_predicted_r": 0.0,
                    "avg_profit_pct": 0.0,
                    "avg_loss_pct": 0.0,
                    "total_capital_required": 0.0,
                    "total_risk_budget": 0.0,
                    "effective_capital": t_settings.get("effective_capital", 0.0),
                    "custom_capital_limit": t_settings.get("custom_capital_limit"),
                    "broker_total_capital": t_settings.get("broker_total_capital", 0.0),
                    "broker_available_balance": t_settings.get("broker_available_balance", 0.0),
                    "broker_used_capital": t_settings.get("broker_used_capital", 0.0),
                    "allocated_used_capital": t_settings.get("allocated_used_capital", 0.0),
                    "allocated_used_pct": t_settings.get("allocated_used_pct", 0.0),
                    "allocated_remaining_capital": t_settings.get("allocated_remaining_capital", 0.0),
                    "can_trade": t_settings.get("can_trade", False),
                    "risk_per_trade_inr": t_settings.get("risk_per_trade_inr", 0.0),
                    "risk_pct_per_trade": t_settings.get("risk_pct_per_trade", 0.0),
                    "is_custom_limit_active": t_settings.get("is_custom_limit_active", False),
                    "limit_status": t_settings.get("limit_status", "DEFAULT"),
                    "strategies_breakdown": {},
                    "setups_breakdown": {},
                    "latest_date": "",
                    "last_sync_timestamp": ""
                }
                self._cached_summary_stats = empty_res
                self._stats_cache_time = now
                return empty_res

            from online.services.risk_calculator import risk_calculator
            t_settings = risk_calculator.get_trading_settings()
            risk_per_trade_budget = float(t_settings.get("risk_per_trade_inr", 0.0))

            all_docs = self._filter_latest_active_signals(all_docs)
            total_orders = len(all_docs)
            armed_count = 0
            active_count = 0
            total_capital = 0.0
            total_risk = 0.0

            pred_r_vals = []
            profit_pct_vals = []
            loss_pct_vals = []

            strat_counts: Dict[str, int] = {}
            setup_counts: Dict[str, int] = {}
            dates = []
            synced_times = []

            for d in all_docs:
                st = str(d.get("status", d.get("outcome", "ARMED"))).strip().upper()
                if st == "ARMED":
                    armed_count += 1
                elif st == "ACTIVE":
                    active_count += 1

                # Strategy name clean up
                strat = OrdersService._normalize_strategy_name(d.get("strategy", d.get("strategy_id", "Global Strategy")))
                strat_counts[strat] = strat_counts.get(strat, 0) + 1

                setup_sub = str(d.get("setup_subclass", "")).strip()
                if not setup_sub:
                    setup_sub = f"Pair {d.get('pair_id')}" if d.get("pair_id") else f"Setup {int(d.get('setup_num', 1))}"
                setup_counts[setup_sub] = setup_counts.get(setup_sub, 0) + 1

                dt = str(d.get("valid_for_date", d.get("date", ""))).strip()
                if dt:
                    dates.append(dt)
                st_time = str(d.get("synced_at", "")).strip()
                if st_time:
                    synced_times.append(st_time)

                entry = float(d.get("entry_price", d.get("buy_trigger", 0.0)))
                sl = float(d.get("sl_price", 0.0))
                tgt = float(d.get("target_price", 0.0))
                act_s = str(d.get("action", "BUY")).upper()
                is_s_short = ("SELL" in act_s or "SHORT" in act_s)
                sl_diff = abs(entry - sl) if entry > 0 and sl > 0 else 0.0
                if tgt <= 0 and entry > 0 and sl_diff > 0:
                    tgt = (entry - 2.0 * sl_diff) if is_s_short else (entry + 2.0 * sl_diff)

                raw_qty = d.get("quantity")
                if raw_qty is not None and int(raw_qty) > 0:
                    qty = int(raw_qty)
                elif sl_diff > 0:
                    qty = max(1, int(risk_per_trade_budget // sl_diff))
                else:
                    qty = 1

                pr_r = float(d.get("predicted_r", 0.0))
                if pr_r > 0:
                    pred_r_vals.append(pr_r)

                if entry > 0:
                    raw_pp = round(((entry - tgt) / entry * 100), 2) if is_s_short else round(((tgt - entry) / entry * 100), 2)
                    p_pct = float(d.get("profit_pct", raw_pp))
                    l_pct = float(d.get("loss_pct", round((sl_diff / entry * 100), 2)))
                    if p_pct > 0:
                        profit_pct_vals.append(p_pct)
                    if l_pct > 0:
                        loss_pct_vals.append(l_pct)

                if st == "ARMED":
                    total_capital += round(entry * qty, 2)
                    total_risk += round(sl_diff * qty, 2)

            avg_pred_r = round(sum(pred_r_vals) / len(pred_r_vals), 2) if pred_r_vals else 0.0
            avg_profit_pct = round(sum(profit_pct_vals) / len(profit_pct_vals), 2) if profit_pct_vals else 0.0
            avg_loss_pct = round(sum(loss_pct_vals) / len(loss_pct_vals), 2) if loss_pct_vals else 0.0
            latest_date = max(dates) if dates else ""
            last_sync = max(synced_times) if synced_times else ""

            res = {
                "total_orders": total_orders,
                "armed_orders_count": armed_count,
                "nav_orders_count": self._get_nav_orders_count(armed_count),
                "active_orders_count": active_count,
                "avg_predicted_r": avg_pred_r,
                "avg_profit_pct": avg_profit_pct,
                "avg_loss_pct": avg_loss_pct,
                "total_capital_required": round(total_capital, 2),
                "total_risk_budget": round(total_risk, 2),
                "effective_capital": t_settings.get("effective_capital", 0.0),
                "custom_capital_limit": t_settings.get("custom_capital_limit"),
                "broker_total_capital": t_settings.get("broker_total_capital", 0.0),
                "broker_available_balance": t_settings.get("broker_available_balance", 0.0),
                "broker_used_capital": t_settings.get("broker_used_capital", 0.0),
                "allocated_used_capital": t_settings.get("allocated_used_capital", 0.0),
                "allocated_used_pct": t_settings.get("allocated_used_pct", 0.0),
                "allocated_remaining_capital": t_settings.get("allocated_remaining_capital", 0.0),
                "can_trade": t_settings.get("can_trade", False),
                "risk_per_trade_inr": t_settings.get("risk_per_trade_inr", 0.0),
                "risk_pct_per_trade": t_settings.get("risk_pct_per_trade", 0.0),
                "is_custom_limit_active": t_settings.get("is_custom_limit_active", False),
                "limit_status": t_settings.get("limit_status", "DEFAULT"),
                "strategies_breakdown": strat_counts,
                "setups_breakdown": setup_counts,
                "latest_date": latest_date,
                "last_sync_timestamp": last_sync
            }
            self._cached_summary_stats = res
            self._stats_cache_time = time.time()
            self._stats_db_key = db_key
            self._stats_win_key = win_key
            return res
        except Exception as e:
            logger.error(f"Error computing order summary stats: {e}")
            return {
                "total_orders": 0,
                "armed_orders_count": 0,
                "nav_orders_count": 0,
                "active_orders_count": 0,
                "avg_predicted_r": 0.0,
                "avg_profit_pct": 0.0,
                "avg_loss_pct": 0.0,
                "total_capital_required": 0.0,
                "total_risk_budget": 0.0,
                "strategies_breakdown": {},
                "setups_breakdown": {},
                "latest_date": "",
                "last_sync_timestamp": ""
            }

    @staticmethod
    def calculate_trade_journal_row(trade: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculates all 17 trading ledger columns from the 4 primary inputs
        (Stock Name, Entry, Stoploss, Target):
        1. Stock Name
        2. Buy Date
        3. Strategy Name
        4. TF (Timeframe: Daily)
        5. QTY (Quantity)
        6. Entry
        7. Stoploss
        8. RISK per share (|Entry - Stoploss|)
        9. Sale Date (blank until trade is completed)
        10. Target 1:2 (Entry +/- 2*Risk)
        11. Target 1:3 (Entry +/- 3*Risk)
        12. AMT. Invested (QTY * Entry)
        13. EXTRA P&L (Charges / dividend, negative regulatory fees)
        14. AMT. On Exit (blank until trade is completed)
        15. P/L Per Share (blank until trade is completed)
        16. P/L Per Share % (blank until trade is completed)
        17. NET P/L (blank until trade is completed)
        """
        symbol = str(trade.get("symbol", trade.get("stock_name", "UNKNOWN"))).strip().upper()

        # 2. Buy Date
        buy_date = str(trade.get("buy_date", trade.get("valid_for_date", trade.get("date", trade.get("created_at", ""))))).strip()[:10]
        if not buy_date or buy_date == "None":
            buy_date = ""

        # 3. Strategy Name
        strategy = OrdersService._normalize_strategy_name(
            trade.get("strategy_name", trade.get("strategy", trade.get("strategy_id", "Global Strategy")))
        )

        # 4. Timeframe (TF)
        tf = str(trade.get("tf", "Daily")).strip() or "Daily"

        # 5. QTY
        raw_qty = trade.get("quantity", trade.get("qty", 0))
        signed_qty = 0
        try:
            signed_qty = int(raw_qty)
            qty = abs(signed_qty)
        except (ValueError, TypeError):
            qty = 0

        act_upper = str(trade.get("action", "")).upper()
        lc_upper = str(trade.get("lifecycle_stage", "")).upper()
        is_closed_long = (
            "BUY & SELL" in act_upper
            or "BUY -> SELL" in act_upper
            or "BUY ➔ SELL" in act_upper
            or "BOUGHT_TO_SOLD" in lc_upper
        )
        is_short = (not is_closed_long) and (signed_qty < 0 or ("SHORT" in act_upper) or ("SELL" in act_upper))

        # 6. Entry
        try:
            entry = round(float(trade.get("entry", trade.get("entry_price", trade.get("buy_trigger", trade.get("order_price", trade.get("avg_buy_price", trade.get("price", 0.0))))))), 2)
        except (ValueError, TypeError):
            entry = 0.0

        # 7. Stoploss
        raw_sl = trade.get("stoploss", trade.get("sl_price", trade.get("sl")))
        if raw_sl is not None and float(raw_sl) > 0:
            stoploss = round(float(raw_sl), 2)
        else:
            # Default 2% stoploss geometry if not provided
            stoploss = round(entry * 1.02, 2) if is_short else round(entry * 0.98, 2)

        # 8. RISK per share
        risk_per_share = round(abs(entry - stoploss), 2)
        if risk_per_share <= 0:
            risk_per_share = max(round(entry * 0.02, 2), 1.0)

        # 10. Target 1:2 & 11. Target 1:3
        raw_tgt = trade.get("target", trade.get("target_price", trade.get("target_1_2")))
        if is_short:
            target_1_2 = round(entry - (2.0 * risk_per_share), 2)
            target_1_3 = round(entry - (3.0 * risk_per_share), 2)
        else:
            target_1_2 = round(entry + (2.0 * risk_per_share), 2)
            target_1_3 = round(entry + (3.0 * risk_per_share), 2)

        # 12. AMT. Invested
        amt_invested = round(qty * entry, 2)

        # 13. EXTRA P&L (Charges / dividend)
        raw_charges = trade.get("total_charges", trade.get("charges", trade.get("brokerage_and_taxes")))
        if raw_charges is not None and float(raw_charges) > 0:
            charges_val = round(float(raw_charges), 2)
        else:
            from online.services.megabull_service import megabull_service
            charges_calc = megabull_service.calculate_regulatory_charges(
                buy_price=entry,
                sell_price=entry,
                quantity=qty,
                product="MIS" if is_short else "CNC"
            )
            charges_val = charges_calc.get("total_charges", 0.0)
        extra_pnl = -round(charges_val, 2)

        # Status Check: Running vs Completed
        status = str(trade.get("status", "RUNNING")).strip().upper()
        category = str(trade.get("category", "")).strip().upper()
        is_completed = (
            status in ("COMPLETED", "CLOSED", "TARGET_HIT", "SL_HIT", "RESOLVED")
            or category == "COMPLETED"
            or bool(trade.get("closed_date"))
        )

        if is_completed:
            # 9. Sale Date
            sale_date = str(trade.get("closed_date", trade.get("sale_date", trade.get("exit_date", "")))).strip()[:10]
            if not sale_date or sale_date == "None":
                sale_date = ""

            # 14. AMT. On Exit
            exit_price = float(trade.get("exit_price", trade.get("ltp", entry)))
            amt_on_exit = round(qty * exit_price, 2)

            # 15. P/L Per Share
            if is_short:
                pnl_per_share = round(entry - exit_price, 2)
            else:
                pnl_per_share = round(exit_price - entry, 2)

            # 16. P/L Per Share %
            pnl_per_share_pct = round((pnl_per_share / entry * 100), 2) if entry > 0 else 0.0

            # 17. NET P/L
            gross_pnl = round(qty * pnl_per_share, 2)
            net_pnl = round(gross_pnl + extra_pnl, 2)
        else:
            # RUNNING trade: Sale date and exit parameters MUST be blank until trade is completed
            sale_date = ""
            amt_on_exit = None
            pnl_per_share = None
            pnl_per_share_pct = None
            net_pnl = None

        return {
            "stock_name": symbol,
            "symbol": symbol,
            "buy_date": buy_date,
            "strategy_name": strategy,
            "strategy": strategy,
            "tf": tf,
            "qty": qty,
            "quantity": qty,
            "entry": entry,
            "entry_price": entry,
            "stoploss": stoploss,
            "sl_price": stoploss,
            "risk_per_share": risk_per_share,
            "sale_date": sale_date,
            "target_1_2": target_1_2,
            "target_1_3": target_1_3,
            "amt_invested": amt_invested,
            "extra_pnl": extra_pnl,
            "amt_on_exit": amt_on_exit,
            "pnl_per_share": pnl_per_share,
            "pnl_per_share_pct": pnl_per_share_pct,
            "net_pnl": net_pnl,
            "status": "COMPLETED" if is_completed else "RUNNING",
            "action": "SELL (SHORT)" if is_short else "BUY (LONG)",
            "is_completed": is_completed,
            "lifecycle_stage": trade.get("lifecycle_stage", ("COMPLETED_BOUGHT_TO_SOLD" if not is_short else "COMPLETED_SHORT_TO_COVERED") if is_completed else ("RUNNING_BOUGHT" if not is_short else "RUNNING_SHORT_SELLED")),
            "lifecycle_label": trade.get("lifecycle_label", ("Completed: Bought ➔ Sold" if not is_short else "Completed: Short ➔ Covered") if is_completed else ("Running: Bought (Long)" if not is_short else "Running: Short Selled")),
            "is_liquidation_scheduled": bool(trade.get("is_liquidation_scheduled", False)),
            "scheduled_exit_action": trade.get("scheduled_exit_action"),
            "current_ltp": float(trade.get("ltp", entry))
        }

    def get_trade_journal(self, status_filter: Optional[str] = None, force_refresh: bool = False) -> List[Dict[str, Any]]:
        """
        Retrieves all running holdings and completed trades, cross-references
        MongoDB Atlas signals for exact 4 parameters (Stock Name, Entry, SL, Target),
        and dynamically computes all 17 journal columns (cached for 4s).
        """
        import time
        from concurrent.futures import ThreadPoolExecutor

        now = time.time()
        db_key = self._current_db_key()
        win_key = self._get_cache_window_key()
        if (
            not force_refresh
            and not status_filter
            and self._cached_trade_journal is not None
            and self._journal_db_key == db_key
            and self._journal_win_key == win_key
            and (win_key.startswith("EOD_") or (now - self._journal_cache_time) < self.journal_cache_ttl)
        ):
            return self._cached_trade_journal

        from online.services.megabull_service import megabull_service

        def _fetch_staged():
            try:
                col = db_manager.staged_orders
                if col is not None:
                    return list(col.find({"status": {"$in": ["ACTIVE", "COMPLETED", "PLACED"]}}))
            except Exception as e:
                logger.debug(f"Could not query staged_orders: {e}")
            return []

        def _fetch_signals_map():
            smap: Dict[str, Any] = {}
            try:
                sig_col = db_manager.signals_watchlist
                if sig_col is not None:
                    for doc in sig_col.find({}):
                        sym = str(doc.get("symbol", "")).strip().upper()
                        if sym and sym not in smap:
                            smap[sym] = doc
            except Exception as e:
                logger.debug(f"Could not build signals map: {e}")
            return smap

        with ThreadPoolExecutor(max_workers=4) as pool:
            f_holdings = pool.submit(megabull_service.get_holdings, True)
            f_completed = pool.submit(megabull_service.get_historical_completed_trades)
            f_staged = pool.submit(_fetch_staged)
            f_signals = pool.submit(_fetch_signals_map)

            holdings = f_holdings.result()
            completed = f_completed.result()
            staged = f_staged.result()
            signals_map = f_signals.result()

        journal_rows: List[Dict[str, Any]] = []
        seen_symbols = set()

        # Check staged liquidation orders from MongoDB Atlas
        staged_liquidation_map = {}
        try:
            col_staged = db_manager.staged_orders
            if col_staged is not None:
                staged_docs = list(col_staged.find({
                    "status": {"$in": ["SCHEDULED_LIQUIDATION", "STAGED_OFFMARKET", "PENDING", "RUNNING"]},
                    "is_liquidation_order": True
                }))
                for d in staged_docs:
                    s_sym = str(d.get("symbol", "")).strip().upper()
                    staged_liquidation_map[s_sym] = d
        except Exception as e:
            logger.debug(f"Could not load staged liquidation map: {e}")

        # A. Process running holdings
        for h in holdings:
            sym = str(h.get("symbol", "")).strip().upper()
            if not sym or int(h.get("qty", 0)) == 0:
                continue
            seen_symbols.add(sym)

            sig = signals_map.get(sym, {})
            staged_liq = staged_liquidation_map.get(sym)
            h_qty = int(h.get("qty", 1))
            live_entry = float(h.get("avg_buy_price", sig.get("buy_trigger", 0.0)) or 0.0)
            raw_sig_sl = sig.get("sl_price")
            raw_sig_tgt = sig.get("target_price")
            # Validate signal SL against actual live average price (prevent inverted SL when averaged down)
            valid_sl = None
            valid_tgt = None
            if raw_sig_sl is not None:
                try:
                    sl_f = float(raw_sig_sl)
                    if (h_qty >= 0 and 0 < sl_f < live_entry) or (h_qty < 0 and sl_f > live_entry > 0):
                        valid_sl = sl_f
                        valid_tgt = raw_sig_tgt
                except (TypeError, ValueError):
                    pass

            trade_raw = {
                "symbol": sym,
                "buy_date": sig.get("valid_for_date", h.get("entry_date", "")),
                "strategy": sig.get("strategy", "Global Strategy"),
                "tf": "Daily",
                "qty": h_qty,
                "entry": live_entry,
                "stoploss": valid_sl,
                "target": valid_tgt,
                "total_charges": h.get("total_charges"),
                "status": "RUNNING",
                "ltp": h.get("ltp", live_entry),
                "action": "SELL (SHORT)" if h_qty < 0 else "BUY (LONG)",
                "lifecycle_stage": "RUNNING_SHORT_SELLED" if h_qty < 0 else "RUNNING_BOUGHT",
                "lifecycle_label": "Running: Short Selled" if h_qty < 0 else "Running: Bought (Long)",
                "is_liquidation_scheduled": bool(staged_liq),
                "scheduled_exit_action": f"{staged_liq.get('action', 'SELL')} {staged_liq.get('quantity', abs(h_qty))} MKT" if staged_liq else None
            }
            journal_rows.append(self.calculate_trade_journal_row(trade_raw))

        # B. Process historical completed trades
        for c in completed:
            sym = str(c.get("symbol", "")).strip().upper()
            sig = signals_map.get(sym, {})
            trade_raw = {
                "symbol": sym,
                "buy_date": sig.get("valid_for_date", c.get("closed_date", "")),
                "strategy": sig.get("strategy", "Global Strategy"),
                "tf": "Daily",
                "qty": c.get("quantity", 1),
                "entry": c.get("order_price", sig.get("buy_trigger", 0.0)),
                "stoploss": None,
                "target": None,
                "total_charges": c.get("total_charges"),
                "status": "COMPLETED",
                "closed_date": c.get("closed_date", ""),
                "exit_price": c.get("exit_price", 0.0),
                "action": c.get("action", "BUY & SELL (CLOSED)"),
                "lifecycle_stage": c.get("lifecycle_stage", "COMPLETED_BOUGHT_TO_SOLD"),
                "lifecycle_label": c.get("lifecycle_label", "Completed: Bought ➔ Sold")
            }
            journal_rows.append(self.calculate_trade_journal_row(trade_raw))

        # C. Process any active staged orders not yet seen (skip liquidation exits and invalid completed phantoms)
        for s in staged:
            if s.get("is_liquidation_order"):
                continue
            sym = str(s.get("symbol", "")).strip().upper()
            st_up = str(s.get("status", "RUNNING")).strip().upper()
            if sym in seen_symbols and st_up != "COMPLETED":
                continue
            exit_px = float(s.get("exit_price", 0.0) or 0.0)
            if st_up == "COMPLETED" and exit_px <= 0:
                continue
            trade_raw = {
                "symbol": sym,
                "action": s.get("action", "BUY"),
                "pair_id": s.get("pair_id"),
                "buy_date": str(s.get("created_at", ""))[:10],
                "strategy": s.get("strategy", "Global Strategy"),
                "tf": "Daily",
                "qty": s.get("quantity", 1),
                "entry": s.get("entry_price", s.get("price", 0.0)),
                "stoploss": s.get("sl_price"),
                "target": s.get("target_price"),
                "status": st_up,
                "closed_date": str(s.get("completed_at", ""))[:10],
                "exit_price": exit_px if st_up == "COMPLETED" else s.get("target_price", s.get("price", 0.0))
            }
            journal_rows.append(self.calculate_trade_journal_row(trade_raw))

        if not status_filter:
            self._cached_trade_journal = journal_rows
            self._journal_cache_time = time.time()
            self._journal_db_key = db_key
            self._journal_win_key = win_key

        if status_filter:
            sf = status_filter.strip().upper()
            if sf in ("RUNNING", "ACTIVE"):
                journal_rows = [r for r in journal_rows if not r["is_completed"]]
            elif sf in ("COMPLETED", "CLOSED"):
                journal_rows = [r for r in journal_rows if r["is_completed"]]

        return journal_rows

    def generate_trade_journal_csv(self, journal_rows: Optional[List[Dict[str, Any]]] = None) -> str:
        """
        Generates RFC 4180 compliant CSV string for the trade journal containing all 17 columns:
        Stock Name, Buy Date, Strategy Name, TF, QTY, Entry, Stoploss, RISK per share,
        Sale Date, Target 1:2, Target 1:3, AMT. Invested, EXTRA P&L (Charges / dividend),
        AMT. On Exit, P/L Per Share, P/L Per Share %, NET P/L, Lifecycle Status
        """
        import csv
        import io

        if journal_rows is None:
            journal_rows = self.get_trade_journal()

        output = io.StringIO()
        writer = csv.writer(output, lineterminator="\n")

        headers = [
            "Stock Name", "Buy Date", "Strategy Name", "TF", "QTY", "Entry", "Stoploss",
            "RISK per share", "Sale Date", "Target 1:2", "Target 1:3", "AMT. Invested",
            "EXTRA P&L (Charges / dividend)", "AMT. On Exit", "P/L Per Share",
            "P/L Per Share %", "NET P/L", "Lifecycle Status"
        ]
        writer.writerow(headers)

        for row in journal_rows:
            is_comp = row.get("is_completed", False)
            writer.writerow([
                row.get("stock_name", row.get("symbol", "")),
                row.get("buy_date", ""),
                row.get("strategy_name", row.get("strategy", "")),
                row.get("tf", "Daily"),
                row.get("qty", row.get("quantity", 0)),
                f"{row.get('entry', 0.0):.2f}",
                f"{row.get('stoploss', 0.0):.2f}",
                f"{row.get('risk_per_share', 0.0):.2f}",
                row.get("sale_date", "") if is_comp else "",
                f"{row.get('target_1_2', 0.0):.2f}",
                f"{row.get('target_1_3', 0.0):.2f}",
                f"{row.get('amt_invested', 0.0):.2f}",
                f"{row.get('extra_pnl', 0.0):.2f}",
                f"{row.get('amt_on_exit', 0.0):.2f}" if (is_comp and row.get("amt_on_exit") is not None) else "",
                f"{row.get('pnl_per_share', 0.0):.2f}" if (is_comp and row.get("pnl_per_share") is not None) else "",
                f"{row.get('pnl_per_share_pct', 0.0):.2f}%" if (is_comp and row.get("pnl_per_share_pct") is not None) else "",
                f"{row.get('net_pnl', 0.0):.2f}" if (is_comp and row.get("net_pnl") is not None) else "",
                row.get("lifecycle_label", row.get("lifecycle_stage", row.get("status", "")))
            ])

        return output.getvalue()

    def save_trades_record_csv(self, filepath: Optional[str] = None) -> str:
        """
        Saves the complete trade journal to a CSV file on disk (default: data_store/trades_record.csv).
        """
        if not filepath:
            target_dir = PROJECT_ROOT / "data_store"
            target_dir.mkdir(parents=True, exist_ok=True)
            filepath = str(target_dir / "trades_record.csv")

        csv_content = self.generate_trade_journal_csv()
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(csv_content)
        logger.info(f"Saved trades record CSV to {filepath}")
        return filepath

    def get_previous_orders_by_date(self, query_date: Optional[str] = None) -> Dict[str, Any]:
        """
        Queries MongoDB Atlas (`daily_orders_audit`, with fallback/enrichment across `signals_watchlist`,
        `staged_orders`, `trade_history`, and `daily_analysis_signals`) for a chosen calendar date
        (`YYYY-MM-DD`) and returns every candidate order across Global Strategy, Pair Trading, and
        RSI Strategy, clearly distinguishing SELECTED vs NOT_SELECTED and live execution status.
        """
        q_date = str(query_date or "").strip()[:10]
        if not q_date:
            q_date = get_ist_today().strftime("%Y-%m-%d")

        records: List[Dict[str, Any]] = []
        signal_date_found = ""
        execution_date_found = q_date
        source_mode = "NO_RECORDS"
        available_dates: List[str] = []

        # Collect live staged_orders & trade_history execution lookup for enrichment
        staged_by_sym_date: Dict[tuple, Dict[str, Any]] = {}
        history_by_sym_date: Dict[tuple, Dict[str, Any]] = {}
        try:
            if db_manager.staged_orders is not None:
                for so in db_manager.staged_orders.find(
                    {"$or": [{"execution_date": q_date}, {"valid_for_date": q_date}, {"date": q_date}]}
                ):
                    sym = str(so.get("symbol", "")).strip().upper()
                    strat = self._normalize_strategy_name(so.get("strategy", ""))
                    if sym:
                        staged_by_sym_date[(strat, sym)] = so
                        staged_by_sym_date[("", sym)] = so
            if db_manager.trade_history is not None:
                for th in db_manager.trade_history.find(
                    {"$or": [{"buy_date": q_date}, {"execution_date": q_date}, {"valid_for_date": q_date}, {"date": q_date}]}
                ):
                    sym = str(th.get("symbol", th.get("stock_name", ""))).strip().upper()
                    strat = self._normalize_strategy_name(th.get("strategy_name", th.get("strategy", "")))
                    if sym:
                        history_by_sym_date[(strat, sym)] = th
                        history_by_sym_date[("", sym)] = th
        except Exception as exc:
            logger.debug(f"Could not inspect staged/history enrichment for {q_date}: {exc}")

        # Collect recent available dates from audit + signals collections for quick calendar jump hints
        try:
            dates_set: set = set()
            if db_manager.daily_orders_audit is not None:
                for ad in db_manager.daily_orders_audit.find({}, {"execution_date": 1, "signal_date": 1}).sort("execution_date", -1).limit(30):
                    if ad.get("execution_date"):
                        dates_set.add(str(ad["execution_date"])[:10])
                    if ad.get("signal_date"):
                        dates_set.add(str(ad["signal_date"])[:10])
            if db_manager.signals_watchlist is not None:
                for sd in db_manager.signals_watchlist.find({}, {"valid_for_date": 1, "execution_date": 1}).limit(150):
                    dt = str(sd.get("execution_date") or sd.get("valid_for_date") or "")[:10]
                    if dt:
                        dates_set.add(dt)
            available_dates = sorted([d for d in dates_set if len(d) == 10], reverse=True)[:20]
        except Exception:
            available_dates = []

        # 1. Primary lookup: daily_orders_audit (tracks Selected AND Not Selected across all 3 strategies)
        try:
            audit_col = db_manager.daily_orders_audit
            if audit_col is not None:
                adoc = audit_col.find_one({"execution_date": q_date})
                if not adoc:
                    adoc = audit_col.find_one({"signal_date": q_date})
                if isinstance(adoc, dict) and adoc.get("records"):
                    source_mode = "AUDIT_COLLECTION"
                    signal_date_found = str(adoc.get("signal_date", "") or "")
                    execution_date_found = str(adoc.get("execution_date", q_date) or q_date)
                    for raw_rec in adoc.get("records") or []:
                        rec = dict(raw_rec)
                        rec["strategy"] = self._normalize_strategy_name(rec.get("strategy", "Global Strategy"))
                        records.append(rec)
        except Exception as exc:
            logger.debug(f"Could not query daily_orders_audit for {q_date}: {exc}")

        # 2. Fallback for older dates before daily_orders_audit existed
        if not records:
            seen_fallback: set = set()
            try:
                if db_manager.signals_watchlist is not None:
                    sig_docs = list(db_manager.signals_watchlist.find(
                        {"$or": [{"execution_date": q_date}, {"valid_for_date": q_date}, {"signal_date": q_date}, {"date": q_date}]}
                    ))
                    for d in sig_docs:
                        sym = str(d.get("symbol", "")).strip().upper()
                        strat = self._normalize_strategy_name(d.get("strategy", d.get("strategy_id", "Global Strategy")))
                        pid = str(d.get("pair_id") or "").strip().upper()
                        k = (strat, sym, pid)
                        if not sym or k in seen_fallback:
                            continue
                        seen_fallback.add(k)
                        st_u = str(d.get("status", "ARMED")).strip().upper()
                        is_sel = st_u not in ("EXPIRED", "CANCELLED", "REJECTED", "SUPERSEDED", "SKIPPED_ML_GATE")
                        records.append({
                            "symbol": sym,
                            "pair_id": pid or None,
                            "leg_num": d.get("leg_num"),
                            "strategy": strat,
                            "model_name": (
                                "RSI LightGBM + XGBoost (50/50)" if strat == "RSI Strategy"
                                else ("Pair Trading S1 (90D OLS)" if strat == "Pair Trading" else "Global XGB-Top80 V4")
                            ),
                            "action": str(d.get("action", "BUY")).upper(),
                            "sector": str(d.get("sector", "General")),
                            "signal_date": str(d.get("signal_date", "")),
                            "execution_date": str(d.get("execution_date") or d.get("valid_for_date") or q_date)[:10],
                            "entry_price": round(float(d.get("entry_price", 0.0) or 0.0), 2),
                            "sl_price": round(float(d.get("sl_price", 0.0) or 0.0), 2),
                            "target_price": round(float(d.get("target_price", 0.0) or 0.0), 2),
                            "risk_per_share": round(float(d.get("risk_per_share", 0.0) or 0.0), 2),
                            "quantity": int(d.get("quantity", 0) or 0),
                            "investment_amount": 0.0,
                            "ml_prob": d.get("ml_prob", d.get("ml_confidence")),
                            "lgbm_prob": d.get("lgbm_prob"),
                            "xgb_prob": d.get("xgb_prob"),
                            "optimal_threshold": d.get("optimal_threshold"),
                            "ml_decision": "TAKE" if is_sel else "SKIP",
                            "selection_stage": "SELECTED" if is_sel else "NOT_SELECTED",
                            "allocation_status": st_u,
                            "selection_reason": str(d.get("rationale") or f"Synced watchlist signal ({st_u})."),
                        })
                    if records:
                        source_mode = "SIGNALS_FALLBACK"
            except Exception as exc:
                logger.debug(f"Could not fallback to signals_watchlist for {q_date}: {exc}")

            if not records:
                for (strat, sym), doc in list(staged_by_sym_date.items()) + list(history_by_sym_date.items()):
                    if not strat or not sym:
                        continue
                    pid = str(doc.get("pair_id") or "").strip().upper()
                    k = (strat, sym, pid)
                    if k in seen_fallback:
                        continue
                    seen_fallback.add(k)
                    qty = abs(int(doc.get("quantity", doc.get("qty", 0)) or 0))
                    ep = round(float(doc.get("entry_price", doc.get("price", 0.0)) or 0.0), 2)
                    records.append({
                        "symbol": sym,
                        "pair_id": pid or None,
                        "leg_num": doc.get("leg_num"),
                        "strategy": strat,
                        "model_name": (
                            "RSI LightGBM + XGBoost (50/50)" if strat == "RSI Strategy"
                            else ("Pair Trading S1 (90D OLS)" if strat == "Pair Trading" else "Global XGB-Top80 V4")
                        ),
                        "action": str(doc.get("action", "BUY")).upper(),
                        "sector": str(doc.get("sector", "General")),
                        "signal_date": str(doc.get("signal_date", "")),
                        "execution_date": q_date,
                        "entry_price": ep,
                        "sl_price": round(float(doc.get("sl_price", doc.get("stoploss", 0.0)) or 0.0), 2),
                        "target_price": round(float(doc.get("target_price", 0.0) or 0.0), 2),
                        "risk_per_share": round(float(doc.get("risk_per_share", 0.0) or 0.0), 2),
                        "quantity": qty,
                        "investment_amount": round(qty * ep, 2),
                        "ml_prob": doc.get("ml_prob"),
                        "lgbm_prob": doc.get("lgbm_prob"),
                        "xgb_prob": doc.get("xgb_prob"),
                        "optimal_threshold": doc.get("optimal_threshold"),
                        "ml_decision": "TAKE",
                        "selection_stage": "SELECTED",
                        "allocation_status": str(doc.get("status", "EXECUTED")).upper(),
                        "selection_reason": str(doc.get("stage_reason") or "Broker/staged historical record."),
                    })
                if records:
                    source_mode = "EXECUTION_HISTORY_FALLBACK"

        # Enrich SELECTED records with live execution outcome if placed/completed
        for rec in records:
            if str(rec.get("selection_stage", "")).upper() == "NOT_SELECTED":
                rec["broker_status"] = "NOT_PLACED"
                continue
            strat = self._normalize_strategy_name(rec.get("strategy", "Global Strategy"))
            sym = str(rec.get("symbol", "")).strip().upper()
            stg = staged_by_sym_date.get((strat, sym)) or staged_by_sym_date.get(("", sym))
            hist = history_by_sym_date.get((strat, sym)) or history_by_sym_date.get(("", sym))
            if hist:
                rec["broker_status"] = str(hist.get("status", "COMPLETED")).upper()
                if not rec.get("quantity"):
                    rec["quantity"] = abs(int(hist.get("qty", hist.get("quantity", 0)) or 0))
                rec["exit_price"] = hist.get("exit_price")
                rec["net_pnl"] = hist.get("net_pnl")
            elif stg:
                rec["broker_status"] = str(stg.get("status", "STAGED_OFFMARKET")).upper()
                if not rec.get("quantity"):
                    rec["quantity"] = abs(int(stg.get("quantity", 0) or 0))
                if stg.get("stage_reason"):
                    rec["broker_note"] = str(stg.get("stage_reason"))
            else:
                rec["broker_status"] = str(rec.get("allocation_status", "WATCHLIST"))

        # Sort cleanly: Selected first, then strategy name, then ml_prob descending
        records.sort(
            key=lambda r: (
                0 if str(r.get("selection_stage", "")).upper() == "SELECTED" else 1,
                str(r.get("strategy", "")),
                -float(r.get("ml_prob") or 0.0),
                str(r.get("symbol", "")),
            )
        )

        from offline.mongo_syncer import MongoSyncer
        summary = MongoSyncer._summarize_audit_records(records)
        return {
            "status": "SUCCESS",
            "query_date": q_date,
            "execution_date": execution_date_found,
            "signal_date": signal_date_found,
            "source_mode": source_mode,
            "available_dates": available_dates,
            "summary": summary,
            "orders": records,
        }

    def _get_report_mongo_snapshot(self, force_refresh: bool = False) -> Dict[str, List[Dict[str, Any]]]:
        """Fetches historical audit, staged, history, and signal collections in parallel (15s DB-keyed cache)."""
        import time
        from concurrent.futures import ThreadPoolExecutor

        now = time.time()
        db_key = self._current_db_key()
        win_key = self._get_cache_window_key()
        if (
            not force_refresh
            and self._report_snapshot_cache is not None
            and self._report_snapshot_db_key == db_key
            and self._report_snapshot_win == win_key
            and (win_key.startswith("EOD_") or (now - self._report_snapshot_time) < self.report_snapshot_ttl)
        ):
            return self._report_snapshot_cache

        def _read_col(col_obj) -> List[Dict[str, Any]]:
            try:
                if col_obj is not None:
                    return list(col_obj.find({}))
            except Exception as exc:
                logger.debug(f"Could not read Mongo collection for report snapshot: {exc}")
            return []

        with ThreadPoolExecutor(max_workers=4) as pool:
            f_staged = pool.submit(_read_col, db_manager.staged_orders)
            f_history = pool.submit(_read_col, db_manager.trade_history)
            f_audit = pool.submit(_read_col, db_manager.daily_orders_audit)
            f_signals = pool.submit(_read_col, db_manager.signals_watchlist)

            snap = {
                "staged_orders": f_staged.result(),
                "trade_history": f_history.result(),
                "daily_orders_audit": f_audit.result(),
                "signals_watchlist": f_signals.result(),
            }

        self._report_snapshot_cache = snap
        self._report_snapshot_time = time.time()
        self._report_snapshot_win = win_key
        self._report_snapshot_db_key = db_key
        return snap

    def get_strategy_report_data(
        self,
        raw_summary: Dict[str, Any],
        strategy_filter: Optional[str] = None,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Builds a strategy-attributed portfolio report combining:
          - Currently Open Trades (holdings + intraday positions)
          - Settled Trades (closed MegaBull trades)
          - Old / Past Orders (historical audit, staged, history & watchlist records)
          - Exact capital deployed (`total_money_put_in`, `currently_put_in`) & P&L metrics
            both overall (`ALL`) and per strategy (`Global Strategy`, `Pair Trading`, `RSI Strategy`).
        """
        canonical_strategies = ("Global Strategy", "Pair Trading", "RSI Strategy")
        raw_sf = str(strategy_filter or "").strip()
        if not raw_sf or raw_sf.upper() == "ALL":
            selected_strategy = "ALL"
        else:
            norm_s = self._normalize_strategy_name(raw_sf)
            selected_strategy = norm_s if norm_s in canonical_strategies else "ALL"

        fd = (from_date or "").strip()[:10]
        td = (to_date or "").strip()[:10]
        date_filter_active = bool(fd or td)
        today_ist_str = get_ist_today().strftime("%Y-%m-%d")

        import time
        db_key = self._current_db_key()
        win_key = self._get_cache_window_key()
        summary_marker = (
            str(raw_summary.get("last_synced") or ""),
            str(raw_summary.get("status") or ""),
            int(raw_summary.get("completed_orders_count", 0) or 0),
            int(raw_summary.get("running_orders_count", 0) or 0),
        )
        rep_cache_k = (db_key, win_key, summary_marker, selected_strategy, fd, td)
        cached_rep = self._cached_strategy_reports.get(rep_cache_k)
        if cached_rep is not None:
            c_ts, c_data = cached_rep
            if win_key.startswith("EOD_") or (time.time() - c_ts) < self.report_snapshot_ttl:
                return c_data

        def _in_range(dt_val: Any) -> bool:
            s = str(dt_val or "").strip()[:10]
            if not s or s == "-":
                return False
            if fd and s < fd:
                return False
            if td and s > td:
                return False
            return True

        snap = self._get_report_mongo_snapshot()
        staged_docs = snap.get("staged_orders") or []
        history_docs = snap.get("trade_history") or []
        audit_docs = snap.get("daily_orders_audit") or []
        signal_docs = snap.get("signals_watchlist") or []

        # Build attribution index: sym -> list of candidate records
        # Tuple fields: (date_str, priority, is_active_stage, strategy, sl_price, target_price, pair_id, source)
        sym_attr_index: Dict[str, List[tuple]] = {}
        staged_by_key: Dict[tuple, Dict[str, Any]] = {}
        history_by_key: Dict[tuple, Dict[str, Any]] = {}

        def _push_attr(sym: str, dt_s: str, prio: int, is_active: bool, strat: str, sl_px: Any, tgt_px: Any, pid: str, src: str):
            if not sym:
                return
            sym_attr_index.setdefault(sym, []).append(
                (str(dt_s or "")[:10], prio, is_active, strat, sl_px, tgt_px, pid, src)
            )

        for th in history_docs:
            if not isinstance(th, dict):
                continue
            sym = str(th.get("symbol", th.get("stock_name", ""))).strip().upper()
            strat = self._normalize_strategy_name(th.get("strategy_name", th.get("strategy", "")))
            buy_dt = str(th.get("buy_date") or th.get("execution_date") or th.get("valid_for_date") or th.get("date") or "")[:10]
            close_dt = str(th.get("closed_date") or th.get("sale_date") or buy_dt)[:10]
            pid = str(th.get("pair_id") or "").strip().upper()
            _push_attr(sym, close_dt or buy_dt, 0, False, strat, th.get("stoploss", th.get("sl_price")), th.get("target_price"), pid, "TRADE_HISTORY")
            if sym:
                history_by_key[(buy_dt or close_dt, strat, sym)] = th
                history_by_key[("", strat, sym)] = th

        active_staged_statuses = {"RUNNING", "ACTIVE", "FILLED", "PENDING", "STAGED_OFFMARKET", "SCHEDULED_LIQUIDATION", "EXIT_SUBMITTED"}
        for so in staged_docs:
            if not isinstance(so, dict):
                continue
            sym = str(so.get("symbol", "")).strip().upper()
            strat = self._normalize_strategy_name(so.get("strategy", so.get("strategy_id", "")))
            dt_s = self._extract_doc_date(so)
            st_u = str(so.get("status", "")).strip().upper()
            is_liq = bool(so.get("is_liquidation_order", False))
            pid = str(so.get("pair_id") or "").strip().upper()
            if not is_liq:
                _push_attr(sym, dt_s, 1, st_u in active_staged_statuses, strat, so.get("sl_price", so.get("stoploss")), so.get("target_price"), pid, "STAGED_ORDERS")
            if sym:
                staged_by_key[(dt_s, strat, sym)] = so
                staged_by_key[("", strat, sym)] = so

        for ad in audit_docs:
            if not isinstance(ad, dict):
                continue
            exec_dt = str(ad.get("execution_date") or ad.get("signal_date") or "")[:10]
            for rec in (ad.get("records") or []):
                if not isinstance(rec, dict):
                    continue
                sym = str(rec.get("symbol", "")).strip().upper()
                strat = self._normalize_strategy_name(rec.get("strategy", ""))
                sel_u = str(rec.get("selection_stage", "")).strip().upper()
                pid = str(rec.get("pair_id") or "").strip().upper()
                prio = 2 if sel_u == "SELECTED" else 4
                _push_attr(sym, str(rec.get("execution_date") or exec_dt)[:10], prio, sel_u == "SELECTED", strat, rec.get("sl_price"), rec.get("target_price"), pid, "AUDIT")

        for sd in signal_docs:
            if not isinstance(sd, dict):
                continue
            sym = str(sd.get("symbol", "")).strip().upper()
            strat = self._normalize_strategy_name(sd.get("strategy", sd.get("strategy_id", "")))
            dt_s = str(sd.get("execution_date") or sd.get("valid_for_date") or sd.get("signal_date") or sd.get("date") or "")[:10]
            pid = str(sd.get("pair_id") or "").strip().upper()
            st_u = str(sd.get("status", "ARMED")).strip().upper()
            _push_attr(sym, dt_s, 3, st_u in ("ARMED", "ACTIVE", "FILLED"), strat, sd.get("sl_price"), sd.get("target_price"), pid, "SIGNALS")

        def _resolve_attribution(symbol: str, ref_date: str = "", is_open: bool = False) -> Dict[str, Any]:
            sym_u = str(symbol or "").strip().upper()
            cands = sym_attr_index.get(sym_u, [])
            if not cands:
                return {"strategy": "Global Strategy", "buy_date": ref_date, "sl_price": None, "target_price": None, "pair_id": None}
            if is_open:
                active_staged = [c for c in cands if c[1] == 1 and c[2]]
                if active_staged:
                    best = max(active_staged, key=lambda c: c[0] or "")
                else:
                    best = min(cands, key=lambda c: (c[1], -(int(c[0].replace("-", "")) if c[0] and len(c[0]) == 10 and c[0].replace("-", "").isdigit() else 0)))
                return {
                    "strategy": best[3],
                    "buy_date": best[0],
                    "sl_price": best[4],
                    "target_price": best[5],
                    "pair_id": best[6] or None,
                }
            ref_s = str(ref_date or "")[:10]
            prior_or_eq = [c for c in cands if c[0] and ref_s and c[0] <= ref_s]
            if prior_or_eq:
                best = max(prior_or_eq, key=lambda c: (c[0], -c[1]))
            else:
                best = min(cands, key=lambda c: (c[1], c[0] or "9999-99-99"))
            return {
                "strategy": best[3],
                "buy_date": best[0],
                "sl_price": best[4],
                "target_price": best[5],
                "pair_id": best[6] or None,
            }

        # 1. Enrich Open Trades (running holdings & intraday positions)
        raw_valid = list(raw_summary.get("valid_orders") or [])
        raw_running = [dict(o) for o in raw_valid if o.get("category") == "RUNNING"]
        if not raw_running:
            for h in (raw_summary.get("holdings") or []):
                qty_h = int(h.get("qty", 0) or 0)
                if qty_h == 0:
                    continue
                avg_p = float(h.get("avg_buy_price", 0.0) or 0.0)
                ltp_p = float(h.get("ltp", avg_p) or avg_p)
                inv_v = float(h.get("invested_value", round(avg_p * abs(qty_h), 2)))
                cur_v = float(h.get("current_value", round(ltp_p * abs(qty_h), 2)))
                unr = float(h.get("unrealized_pnl", round(cur_v - inv_v, 2)))
                raw_running.append({
                    "order_id": f"HOLD_{h.get('symbol', '')}",
                    "symbol": str(h.get("symbol", "")).upper(),
                    "category": "RUNNING",
                    "action": "BUY (LONG)" if qty_h >= 0 else "SELL (SHORT)",
                    "quantity": abs(qty_h),
                    "order_price": avg_p,
                    "ltp": ltp_p,
                    "capital_put": inv_v,
                    "current_valuation": cur_v,
                    "unrealized_pnl": unr,
                    "gross_pnl": unr,
                    "net_pnl": float(h.get("net_pnl", unr)),
                    "pnl_pct": float(h.get("pnl_pct", 0.0)),
                    "status": "RUNNING",
                    "product": "CNC (Delivery Long)" if qty_h >= 0 else "Short",
                })

        open_trades_all: List[Dict[str, Any]] = []
        open_symbols_set = set()
        for o in raw_running:
            sym = str(o.get("symbol", "")).strip().upper()
            if sym:
                open_symbols_set.add(sym)
            attr = _resolve_attribution(sym, is_open=True)
            o_row = dict(o)
            o_row["strategy"] = attr["strategy"]
            o_row["buy_date"] = str(o.get("buy_date") or attr["buy_date"] or "")[:10]
            o_row["pair_id"] = attr["pair_id"]
            if o_row.get("sl_price") is None and attr["sl_price"] is not None:
                o_row["sl_price"] = attr["sl_price"]
            if o_row.get("target_price") is None and attr["target_price"] is not None:
                o_row["target_price"] = attr["target_price"]
            o_row["capital_put"] = round(float(o_row.get("capital_put", 0.0) or 0.0), 2)
            o_row["current_valuation"] = round(float(o_row.get("current_valuation", o_row["capital_put"]) or 0.0), 2)
            o_row["unrealized_pnl"] = round(float(o_row.get("unrealized_pnl", 0.0) or 0.0), 2)
            o_row["net_pnl"] = round(float(o_row.get("net_pnl", o_row["unrealized_pnl"]) or 0.0), 2)
            open_trades_all.append(o_row)

        # 2. Enrich Settled Trades (historical closed MegaBull realizations)
        settled_trades_all: List[Dict[str, Any]] = []
        for c in (raw_summary.get("completed_orders") or []):
            c_row = dict(c)
            sym = str(c_row.get("symbol", "")).strip().upper()
            c_date = str(c_row.get("closed_date") or c_row.get("date") or "")[:10]
            attr = _resolve_attribution(sym, ref_date=c_date, is_open=False)
            c_row["strategy"] = attr["strategy"]
            c_row["buy_date"] = str(c_row.get("buy_date") or attr["buy_date"] or "")[:10]
            c_row["pair_id"] = attr["pair_id"]
            c_row["capital_put"] = round(float(c_row.get("capital_put", 0.0) or 0.0), 2)
            c_row["gross_pnl"] = round(float(c_row.get("gross_pnl", 0.0) or 0.0), 2)
            c_row["brokerage"] = round(float(c_row.get("brokerage", 0.0) or 0.0), 2)
            c_row["taxes"] = round(float(c_row.get("taxes", 0.0) or 0.0), 2)
            c_row["net_pnl"] = round(float(c_row.get("net_pnl", c_row.get("realized_pnl", 0.0)) or 0.0), 2)
            settled_trades_all.append(c_row)

        # 3. Aggregate Old / Past Orders (across daily_orders_audit, staged_orders, trade_history, signals_watchlist)
        old_orders_all: List[Dict[str, Any]] = []
        seen_old_keys = set()

        for ad in audit_docs:
            if not isinstance(ad, dict):
                continue
            exec_dt = str(ad.get("execution_date") or ad.get("signal_date") or "")[:10]
            sig_dt = str(ad.get("signal_date") or "")[:10]
            for raw_rec in (ad.get("records") or []):
                if not isinstance(raw_rec, dict):
                    continue
                sym = str(raw_rec.get("symbol", "")).strip().upper()
                strat = self._normalize_strategy_name(raw_rec.get("strategy", "Global Strategy"))
                pid = str(raw_rec.get("pair_id") or "").strip().upper()
                o_date = str(raw_rec.get("execution_date") or exec_dt)[:10]
                if not sym:
                    continue
                dedupe_k = (o_date, strat, sym, pid)
                if dedupe_k in seen_old_keys:
                    continue
                seen_old_keys.add(dedupe_k)

                sel_stage = str(raw_rec.get("selection_stage", "SELECTED")).upper()
                stg = staged_by_key.get((o_date, strat, sym)) or staged_by_key.get(("", strat, sym))
                hst = history_by_key.get((o_date, strat, sym)) or history_by_key.get(("", strat, sym))
                qty_v = abs(int(raw_rec.get("quantity", 0) or (stg.get("quantity", 0) if stg else 0) or 0))
                ep_v = round(float(raw_rec.get("entry_price", 0.0) or 0.0), 2)
                inv_v = round(float(raw_rec.get("investment_amount", 0.0) or (qty_v * ep_v)), 2)

                if sel_stage == "NOT_SELECTED":
                    b_status = "NOT_PLACED"
                elif hst:
                    b_status = str(hst.get("status", "COMPLETED")).upper()
                elif stg:
                    b_status = str(stg.get("status", "STAGED")).upper()
                elif sym in open_symbols_set:
                    b_status = "RUNNING"
                else:
                    b_status = str(raw_rec.get("allocation_status", "SELECTED")).upper()

                old_orders_all.append({
                    "order_date": o_date,
                    "signal_date": str(raw_rec.get("signal_date") or sig_dt)[:10],
                    "symbol": sym,
                    "pair_id": pid or None,
                    "strategy": strat,
                    "action": str(raw_rec.get("action", "BUY")).upper(),
                    "entry_price": ep_v,
                    "sl_price": round(float(raw_rec.get("sl_price", 0.0) or 0.0), 2),
                    "target_price": round(float(raw_rec.get("target_price", 0.0) or 0.0), 2),
                    "quantity": qty_v,
                    "capital_put": inv_v,
                    "ml_prob": raw_rec.get("ml_prob"),
                    "selection_stage": sel_stage,
                    "broker_status": b_status,
                    "reason": str(raw_rec.get("selection_reason") or raw_rec.get("stage_reason") or ""),
                    "source": "AUDIT",
                })

        for so in staged_docs:
            if not isinstance(so, dict) or so.get("is_liquidation_order"):
                continue
            sym = str(so.get("symbol", "")).strip().upper()
            strat = self._normalize_strategy_name(so.get("strategy", so.get("strategy_id", "Global Strategy")))
            pid = str(so.get("pair_id") or "").strip().upper()
            o_date = self._extract_doc_date(so)
            dedupe_k = (o_date, strat, sym, pid)
            if not sym or dedupe_k in seen_old_keys:
                continue
            seen_old_keys.add(dedupe_k)
            qty_v = abs(int(so.get("quantity", so.get("qty", 0)) or 0))
            ep_v = round(float(so.get("entry_price", so.get("price", 0.0)) or 0.0), 2)
            old_orders_all.append({
                "order_date": o_date,
                "signal_date": str(so.get("signal_date", ""))[:10],
                "symbol": sym,
                "pair_id": pid or None,
                "strategy": strat,
                "action": str(so.get("action", "BUY")).upper(),
                "entry_price": ep_v,
                "sl_price": round(float(so.get("sl_price", so.get("stoploss", 0.0)) or 0.0), 2),
                "target_price": round(float(so.get("target_price", 0.0) or 0.0), 2),
                "quantity": qty_v,
                "capital_put": round(qty_v * ep_v, 2),
                "ml_prob": so.get("ml_prob"),
                "selection_stage": "SELECTED",
                "broker_status": str(so.get("status", "PLACED")).upper(),
                "reason": str(so.get("stage_reason") or "Staged / Executed Order"),
                "source": "STAGED_ORDERS",
            })

        for th in history_docs:
            if not isinstance(th, dict):
                continue
            sym = str(th.get("symbol", th.get("stock_name", ""))).strip().upper()
            strat = self._normalize_strategy_name(th.get("strategy_name", th.get("strategy", "Global Strategy")))
            pid = str(th.get("pair_id") or "").strip().upper()
            o_date = str(th.get("buy_date") or th.get("execution_date") or th.get("closed_date") or th.get("date") or "")[:10]
            dedupe_k = (o_date, strat, sym, pid)
            if not sym or dedupe_k in seen_old_keys:
                continue
            seen_old_keys.add(dedupe_k)
            qty_v = abs(int(th.get("qty", th.get("quantity", 0)) or 0))
            ep_v = round(float(th.get("entry_price", th.get("buy_price", 0.0)) or 0.0), 2)
            old_orders_all.append({
                "order_date": o_date,
                "signal_date": o_date,
                "symbol": sym,
                "pair_id": pid or None,
                "strategy": strat,
                "action": str(th.get("action", "BUY")).upper(),
                "entry_price": ep_v,
                "sl_price": round(float(th.get("stoploss", th.get("sl_price", 0.0)) or 0.0), 2),
                "target_price": round(float(th.get("target_price", 0.0) or 0.0), 2),
                "quantity": qty_v,
                "capital_put": round(float(th.get("amt_invested", qty_v * ep_v) or 0.0), 2),
                "ml_prob": th.get("ml_prob"),
                "selection_stage": "SELECTED",
                "broker_status": str(th.get("status", "COMPLETED")).upper(),
                "reason": "Historical trade record",
                "source": "TRADE_HISTORY",
            })

        for sd in signal_docs:
            if not isinstance(sd, dict):
                continue
            sym = str(sd.get("symbol", "")).strip().upper()
            strat = self._normalize_strategy_name(sd.get("strategy", sd.get("strategy_id", "Global Strategy")))
            pid = str(sd.get("pair_id") or "").strip().upper()
            o_date = str(sd.get("execution_date") or sd.get("valid_for_date") or sd.get("signal_date") or sd.get("date") or "")[:10]
            dedupe_k = (o_date, strat, sym, pid)
            if not sym or dedupe_k in seen_old_keys:
                continue
            seen_old_keys.add(dedupe_k)
            st_u = str(sd.get("status", "ARMED")).strip().upper()
            is_sel = st_u not in ("EXPIRED", "CANCELLED", "REJECTED", "SUPERSEDED", "SKIPPED_ML_GATE")
            qty_v = abs(int(sd.get("quantity", 0) or 0))
            ep_v = round(float(sd.get("entry_price", 0.0) or 0.0), 2)
            old_orders_all.append({
                "order_date": o_date,
                "signal_date": str(sd.get("signal_date", ""))[:10],
                "symbol": sym,
                "pair_id": pid or None,
                "strategy": strat,
                "action": str(sd.get("action", "BUY")).upper(),
                "entry_price": ep_v,
                "sl_price": round(float(sd.get("sl_price", 0.0) or 0.0), 2),
                "target_price": round(float(sd.get("target_price", 0.0) or 0.0), 2),
                "quantity": qty_v,
                "capital_put": round(qty_v * ep_v, 2),
                "ml_prob": sd.get("ml_prob", sd.get("ml_confidence")),
                "selection_stage": "SELECTED" if is_sel else "NOT_SELECTED",
                "broker_status": st_u,
                "reason": str(sd.get("rationale") or f"Synced watchlist signal ({st_u})"),
                "source": "SIGNALS_WATCHLIST",
            })

        old_orders_all.sort(
            key=lambda r: (
                r.get("order_date", "") or "",
                1 if r.get("selection_stage") == "SELECTED" else 0,
            ),
            reverse=True,
        )

        # 4. Date filter predicates
        include_open_in_range = (not td) or (td >= today_ist_str)

        def _open_in_range(o: Dict[str, Any]) -> bool:
            if not date_filter_active:
                return True
            if not include_open_in_range:
                return False
            bdt = str(o.get("buy_date") or "").strip()[:10]
            if not bdt:
                return True
            if fd and bdt < fd:
                return False
            if td and bdt > td:
                return False
            return True

        def _settled_in_range(c: Dict[str, Any]) -> bool:
            if not date_filter_active:
                return True
            return _in_range(c.get("closed_date") or c.get("date"))

        def _old_in_range(r: Dict[str, Any]) -> bool:
            if not date_filter_active:
                return True
            return _in_range(r.get("order_date") or r.get("signal_date"))

        date_open = [o for o in open_trades_all if _open_in_range(o)]
        date_settled = [c for c in settled_trades_all if _settled_in_range(c)]
        date_old = [r for r in old_orders_all if _old_in_range(r)]

        # Ensure every Settled/Open trade in the filtered range is also visible in Tracked Orders History
        covered_in_old = {(str(r.get("strategy") or ""), str(r.get("symbol") or "").upper()) for r in date_old}
        for c in date_settled:
            c_sym = str(c.get("symbol") or "").strip().upper()
            c_strat = str(c.get("strategy") or "Global Strategy")
            if c_sym and (c_strat, c_sym) not in covered_in_old:
                covered_in_old.add((c_strat, c_sym))
                c_dt = str(c.get("buy_date") or c.get("closed_date") or c.get("date") or "")[:10]
                date_old.append({
                    "order_date": str(c.get("closed_date") or c_dt)[:10],
                    "signal_date": c_dt,
                    "symbol": c_sym,
                    "pair_id": c.get("pair_id"),
                    "strategy": c_strat,
                    "action": str(c.get("action") or "BUY & SELL").upper(),
                    "entry_price": round(float(c.get("order_price", 0.0) or 0.0), 2),
                    "sl_price": 0.0,
                    "target_price": round(float(c.get("exit_price", 0.0) or 0.0), 2),
                    "quantity": abs(int(c.get("quantity", 0) or 0)),
                    "capital_put": round(float(c.get("capital_put", 0.0) or 0.0), 2),
                    "ml_prob": None,
                    "selection_stage": "SELECTED",
                    "broker_status": "COMPLETED",
                    "reason": f"MegaBull settled trade (closed {c.get('closed_date') or c_dt})",
                    "source": "MEGABULL_SETTLED",
                })
        for o in date_open:
            o_sym = str(o.get("symbol") or "").strip().upper()
            o_strat = str(o.get("strategy") or "Global Strategy")
            if o_sym and (o_strat, o_sym) not in covered_in_old:
                covered_in_old.add((o_strat, o_sym))
                o_dt = str(o.get("buy_date") or today_ist_str)[:10]
                date_old.append({
                    "order_date": o_dt,
                    "signal_date": o_dt,
                    "symbol": o_sym,
                    "pair_id": o.get("pair_id"),
                    "strategy": o_strat,
                    "action": str(o.get("action") or "BUY").upper(),
                    "entry_price": round(float(o.get("order_price", 0.0) or 0.0), 2),
                    "sl_price": round(float(o.get("sl_price", 0.0) or 0.0), 2),
                    "target_price": round(float(o.get("target_price", 0.0) or 0.0), 2),
                    "quantity": abs(int(o.get("quantity", 0) or 0)),
                    "capital_put": round(float(o.get("capital_put", 0.0) or 0.0), 2),
                    "ml_prob": None,
                    "selection_stage": "SELECTED",
                    "broker_status": str(o.get("status") or "RUNNING").upper(),
                    "reason": "MegaBull open position",
                    "source": "MEGABULL_OPEN",
                })
        date_old.sort(
            key=lambda r: (
                r.get("order_date", "") or "",
                1 if r.get("selection_stage") == "SELECTED" else 0,
            ),
            reverse=True,
        )

        # 5. Per-Strategy Breakdown Cards
        strategy_breakdown: Dict[str, Dict[str, Any]] = {}
        for s_name in canonical_strategies:
            s_open = [o for o in date_open if o.get("strategy") == s_name]
            s_set = [c for c in date_settled if c.get("strategy") == s_name]
            s_old = [r for r in date_old if r.get("strategy") == s_name]

            s_curr_put = round(sum(o.get("capital_put", 0.0) for o in s_open), 2)
            s_set_put = round(sum(c.get("capital_put", 0.0) for c in s_set), 2)
            s_tot_put = round(s_curr_put + s_set_put, 2)
            s_open_pnl = round(sum(o.get("unrealized_pnl", 0.0) for o in s_open), 2)
            s_gross_pnl = round(sum(c.get("gross_pnl", 0.0) for c in s_set), 2)
            s_net_pnl = round(sum(c.get("net_pnl", 0.0) for c in s_set), 2)
            s_brok = round(sum(c.get("brokerage", 0.0) for c in s_set), 2)
            s_tax = round(sum(c.get("taxes", 0.0) for c in s_set), 2)
            s_overall = round(s_net_pnl + s_open_pnl, 2)

            strategy_breakdown[s_name] = {
                "strategy": s_name,
                "open_count": len(s_open),
                "settled_count": len(s_set),
                "old_orders_count": len(s_old),
                "old_selected_count": sum(1 for r in s_old if r.get("selection_stage") == "SELECTED"),
                "currently_put_in": s_curr_put,
                "settled_capital_put": s_set_put,
                "total_money_put_in": s_tot_put,
                "open_unrealized_pnl": s_open_pnl,
                "settled_gross_pnl": s_gross_pnl,
                "settled_net_pnl": s_net_pnl,
                "brokerage_paid": s_brok,
                "taxes_paid": s_tax,
                "charges_paid": round(s_brok + s_tax, 2),
                "overall_profit": s_overall,
            }

        # 6. Apply selected strategy filter for displayed tables & headline KPIs
        if selected_strategy == "ALL":
            disp_open = date_open
            disp_settled = date_settled
            disp_old = date_old
        else:
            disp_open = [o for o in date_open if o.get("strategy") == selected_strategy]
            disp_settled = [c for c in date_settled if c.get("strategy") == selected_strategy]
            disp_old = [r for r in date_old if r.get("strategy") == selected_strategy]

        currently_put_in = round(sum(o.get("capital_put", 0.0) for o in disp_open), 2)
        open_current_val = round(sum(o.get("current_valuation", o.get("capital_put", 0.0)) for o in disp_open), 2)
        open_unrealized_pnl = round(sum(o.get("unrealized_pnl", 0.0) for o in disp_open), 2)
        settled_capital_put = round(sum(c.get("capital_put", 0.0) for c in disp_settled), 2)
        total_money_put_in = round(currently_put_in + settled_capital_put, 2)

        gross_sum = round(sum(c.get("gross_pnl", 0.0) for c in disp_settled), 2)
        brok_sum = round(sum(c.get("brokerage", 0.0) for c in disp_settled), 2)
        tax_sum = round(sum(c.get("taxes", 0.0) for c in disp_settled), 2)
        fees_sum = round(brok_sum + tax_sum, 2)
        net_sum = round(sum(c.get("net_pnl", 0.0) for c in disp_settled), 2)

        # When ALL strategies + no custom date filter -> preserve MegaBull authoritative totals identically
        if selected_strategy == "ALL" and not date_filter_active:
            gross_sum = round(float(raw_summary.get("gross_realized_pnl", gross_sum) or 0.0), 2)
            brok_sum = round(float(raw_summary.get("total_brokerage_paid", brok_sum) or 0.0), 2)
            tax_sum = round(float(raw_summary.get("total_taxes_paid", tax_sum) or 0.0), 2)
            fees_sum = round(float(raw_summary.get("total_charges_paid", fees_sum) or 0.0), 2)
            net_sum = round(float(raw_summary.get("net_realized_pnl", net_sum) or 0.0), 2)
            open_unrealized_pnl = round(float(raw_summary.get("total_pnl", open_unrealized_pnl) or 0.0), 2)

        # Full calendar month authoritative override when ALL strategies selected + exact monthly date range
        monthly_reports = dict(raw_summary.get("monthly_reports") or {})
        if selected_strategy == "ALL" and date_filter_active and monthly_reports and fd:
            try:
                import calendar
                from datetime import datetime as _dt
                today_ist_date = _dt.strptime(today_ist_str, "%Y-%m-%d").date()
                s_dt = _dt.strptime(fd, "%Y-%m-%d").date()
                e_str = td or today_ist_str
                e_dt = _dt.strptime(e_str, "%Y-%m-%d").date()
                e_last_day = calendar.monthrange(e_dt.year, e_dt.month)[1]
                is_full_month_end = (
                    (e_dt.day == e_last_day)
                    or ((e_dt.year, e_dt.month) == (today_ist_date.year, today_ist_date.month) and e_str >= today_ist_str)
                )
                if s_dt.day == 1 and s_dt <= e_dt and is_full_month_end:
                    covered_keys = []
                    cy, cm = s_dt.year, s_dt.month
                    while (cy, cm) <= (e_dt.year, e_dt.month):
                        covered_keys.append(f"{cy:04d}-{cm:02d}")
                        if cm == 12:
                            cy, cm = cy + 1, 1
                        else:
                            cm += 1
                    matched_months = [monthly_reports[k] for k in covered_keys if k in monthly_reports]
                    if matched_months:
                        gross_sum = round(sum(float(m.get("pl_before_tax", 0.0) or 0.0) for m in matched_months), 2)
                        brok_sum = round(sum(float(m.get("brokerage", 0.0) or 0.0) for m in matched_months), 2)
                        tax_sum = round(sum(float(m.get("tax", 0.0) or 0.0) for m in matched_months), 2)
                        fees_sum = round(brok_sum + tax_sum, 2)
                        net_sum = round(sum(float(m.get("pl_after_tax", 0.0) or 0.0) for m in matched_months), 2)
            except Exception:
                pass

        overall_profit = round(net_sum + open_unrealized_pnl, 2)

        all_txs = list(raw_summary.get("transactions") or [])
        if date_filter_active:
            all_txs = [t for t in all_txs if _in_range(t.get("date"))]
        if selected_strategy != "ALL":
            strat_syms = {str(o.get("symbol", "")).upper() for o in (disp_open + disp_settled) if o.get("symbol")}
            all_txs = [t for t in all_txs if str(t.get("symbol", "")).upper() in strat_syms]

        out_bundle = {
            "selected_strategy": selected_strategy,
            "canonical_strategies": list(canonical_strategies),
            "strategy_breakdown": strategy_breakdown,
            "open_trades": disp_open,
            "open_trades_count": len(disp_open),
            "settled_trades": disp_settled,
            "settled_trades_count": len(disp_settled),
            "old_orders": disp_old,
            "old_orders_count": len(disp_old),
            "transactions": all_txs,
            "transactions_count": len(all_txs),
            "currently_put_in": currently_put_in,
            "open_current_val": open_current_val,
            "open_unrealized_pnl": open_unrealized_pnl,
            "settled_capital_put": settled_capital_put,
            "total_money_put_in": total_money_put_in,
            "gross_realized_pnl": gross_sum,
            "total_brokerage_paid": brok_sum,
            "total_taxes_paid": tax_sum,
            "total_charges_paid": fees_sum,
            "net_realized_pnl": net_sum,
            "total_net_pnl": overall_profit,
        }
        self._cached_strategy_reports[rep_cache_k] = (time.time(), out_bundle)
        return out_bundle


orders_service = OrdersService()
