"""
VectorTrade - Risk Management & Dynamic Position Sizing Calculator
Implements the 1% Risk-per-Trade Excel geometry model with MongoDB persistence:
- Configurable trading capital allocation (custom threshold vs paper broker balance).
- Upper bound guard: min(custom_capital_limit, broker_balance) if limit set, else broker_balance.
- Strict 1% risk ceiling per trade: Quantity = floor(Risk_per_trade / SL_rupee_per_share).
- Mathematical guarantee: Actual Trade Risk <= 1.0% of Capital Base.
- Calculates Target 1 (1:1), Target 2 (1:2), Target 3 (1:3), AMT 1:2, AMT 1:3, and Investment.
"""

from __future__ import annotations
import math
import time
import logging
from datetime import datetime
from typing import Dict, Any, Optional, List

from online.db import db_manager
from core.schedule_utils import get_ist_now, get_ist_today, is_execution_date_due

logger = logging.getLogger("VectorTrade.RiskCalculator")
logger.setLevel(logging.INFO)

SETTINGS_DOC_ID = "global_trading_settings"
DEFAULT_BASE_CAPITAL = 100000.00
DEFAULT_CLEAN_CAPITAL_LIMIT = 100000.00
DEFAULT_RISK_PCT = 1.0  # 1% per trade


class RiskCalculator:
    """Dynamic position sizing and capital allocation manager."""

    def __init__(self):
        self._cached_broker_capital: Optional[float] = None
        self._broker_cache_time: float = 0.0
        self._broker_win_key: str = ""
        self._cached_trading_settings: Optional[Dict[str, Any]] = None
        self._settings_cache_time: float = 0.0
        self._settings_db_key: Any = None
        self._settings_win_key: str = ""
        self.settings_cache_ttl: float = 300.0
        self._cached_allocation_plan: Optional[Dict[str, Any]] = None
        self._alloc_cache_time: float = 0.0
        self._alloc_db_key: Any = None
        self._alloc_win_key: str = ""
        self.alloc_cache_ttl: float = 300.0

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

    def _fetch_broker_total_capital(self) -> float:
        """Pulls total capital from MegaBull paper account (5m open TTL / EOD hold)."""
        now = time.time()
        win_key = self._get_cache_window_key()
        if (
            self._cached_broker_capital is not None
            and self._broker_win_key == win_key
            and (win_key.startswith("EOD_") or (now - self._broker_cache_time) < 300.0)
        ):
            return self._cached_broker_capital

        try:
            from online.services.megabull_service import megabull_service
            acc = megabull_service.get_account_details()
            virtual_money = float(acc.get("virtual_money", 0.0))
            if virtual_money > 0:
                self._cached_broker_capital = round(virtual_money, 2)
                self._broker_cache_time = now
                self._broker_win_key = win_key
                return self._cached_broker_capital
        except Exception as e:
            logger.debug(f"Could not fetch broker account details: {e}")

        # Fallback to default if broker offline
        return DEFAULT_BASE_CAPITAL

    def invalidate_cache(self) -> None:
        """Clears cached broker balance, trading settings, and allocation plan so fresh state applies."""
        self._cached_broker_capital = None
        self._broker_cache_time = 0.0
        self._broker_win_key = ""
        self._cached_trading_settings = None
        self._settings_cache_time = 0.0
        self._settings_db_key = None
        self._settings_win_key = ""
        self._cached_allocation_plan = None
        self._alloc_cache_time = 0.0
        self._alloc_db_key = None
        self._alloc_win_key = ""
        try:
            from online.services.orders_service import orders_service
            orders_service.invalidate_cache()
        except Exception:
            pass

    def get_trading_settings(self, force_refresh: bool = False) -> Dict[str, Any]:
        """
        Retrieves current trading capital settings from MongoDB Atlas
        and computes effective capital against the paper trading broker balance.
        Cached in-memory (300s when market open, held across closed window) to eliminate latency spikes.
        """
        now = time.time()
        db_key = self._current_db_key()
        win_key = self._get_cache_window_key()
        if (
            not force_refresh
            and self._cached_trading_settings is not None
            and self._settings_db_key == db_key
            and self._settings_win_key == win_key
            and (win_key.startswith("EOD_") or (now - self._settings_cache_time) < self.settings_cache_ttl)
        ):
            return self._cached_trading_settings

        custom_capital_limit: Optional[float] = DEFAULT_CLEAN_CAPITAL_LIMIT
        risk_pct_per_trade: float = DEFAULT_RISK_PCT
        updated_at: str = get_ist_now().strftime("%Y-%m-%d %H:%M:%S")

        # 1. Fetch saved preference from MongoDB
        try:
            col = db_manager.trading_settings
            if col is not None:
                doc = col.find_one({"_id": SETTINGS_DOC_ID})
                if doc:
                    if "custom_capital_limit" in doc:
                        raw_limit = doc.get("custom_capital_limit")
                        custom_capital_limit = round(float(raw_limit), 2) if (raw_limit is not None and float(raw_limit) > 0) else None
                    risk_pct_per_trade = float(doc.get("risk_pct_per_trade", DEFAULT_RISK_PCT))
                    updated_at = str(doc.get("updated_at", updated_at))
        except Exception as e:
            logger.warning(f"Failed to read trading_settings from MongoDB: {e}")

        # 2. Fetch broker paper money
        broker_total_capital = self._fetch_broker_total_capital()

        # Fetch free available balance and blocked margin if possible
        broker_available = broker_total_capital
        broker_blocked = 0.0
        try:
            from online.services.megabull_service import megabull_service
            acc = megabull_service.get_account_details(force_refresh=force_refresh)
            vm_raw = acc.get("virtual_money_left")
            vb_raw = acc.get("virtual_money_blocked")
            if acc.get("status") != "ERROR" and vm_raw is not None:
                broker_available = round(max(0.0, float(vm_raw)), 2)
            if acc.get("status") != "ERROR" and vb_raw is not None:
                broker_blocked = round(max(0.0, float(vb_raw)), 2)
        except Exception:
            pass

        # Calculate actual capital currently blocked / used in positions
        calc_used = round(max(0.0, broker_total_capital - broker_available), 2)
        broker_used_capital = round(max(calc_used, broker_blocked), 2)

        # 3. Apply Threshold Logic:
        # - If user sets a limit less than broker balance, that limit is the active threshold.
        # - If user sets a limit greater than broker balance, ignore user limit and use money we actually have.
        # - If no limit is set (None), by default use total paper money.
        if custom_capital_limit is not None and custom_capital_limit > 0:
            if custom_capital_limit < broker_total_capital:
                effective_capital = custom_capital_limit
                is_custom_active = True
                limit_status = "CUSTOM_THRESHOLD_APPLIED"
            else:
                effective_capital = broker_total_capital
                is_custom_active = False
                limit_status = "EXCEEDS_BROKER_CAPITAL_FALLBACK_TO_ACTUAL"
        else:
            effective_capital = broker_total_capital
            is_custom_active = False
            limit_status = "DEFAULT_FULL_PAPER_CAPITAL"

        # 4. Allocated Capital Remaining Calculation:
        # User Rule:
        # If overall broker capital = 5 Lakh, remaining free cash = 4.10 Lakh (Used = 90k).
        # Threshold set = 1 Lakh.
        # Allocated remaining capital to trade = Threshold - Used = 1 Lakh - 90k = 10k only!
        # If trade amount (quantity * entry) exceeds allocated remaining, do not place trade.
        if is_custom_active:
            allocated_remaining_capital = round(max(0.0, min(effective_capital - broker_used_capital, broker_available)), 2)
            allocated_used_capital = round(min(broker_used_capital, effective_capital), 2)
        else:
            allocated_remaining_capital = round(max(0.0, broker_available), 2)
            allocated_used_capital = broker_used_capital

        allocated_used_pct = round((allocated_used_capital / effective_capital * 100.0), 2) if effective_capital > 0 else 0.0

        risk_per_trade_inr = round(effective_capital * (risk_pct_per_trade / 100.0), 2)

        res = {
            "custom_capital_limit": custom_capital_limit,
            "broker_total_capital": broker_total_capital,
            "broker_available_balance": broker_available,
            "broker_used_capital": broker_used_capital,
            "effective_capital": round(effective_capital, 2),
            "allocated_used_capital": allocated_used_capital,
            "allocated_used_pct": allocated_used_pct,
            "allocated_remaining_capital": allocated_remaining_capital,
            "can_trade": allocated_remaining_capital > 0,
            "risk_pct_per_trade": round(risk_pct_per_trade, 2),
            "risk_per_trade_inr": risk_per_trade_inr,
            "is_custom_limit_active": is_custom_active,
            "limit_status": limit_status,
            "updated_at": updated_at
        }
        self._cached_trading_settings = res
        self._settings_cache_time = time.time()
        self._settings_db_key = db_key
        self._settings_win_key = win_key
        return res

    def update_trading_settings(
        self,
        custom_capital_limit: Optional[float] = None,
        risk_pct_per_trade: float = 1.0
    ) -> Dict[str, Any]:
        """
        Updates and persists trading capital settings in MongoDB Atlas.
        Passing custom_capital_limit <= 0 or None resets to full broker paper account balance.
        """
        now_str = get_ist_now().strftime("%Y-%m-%d %H:%M:%S")

        cleaned_limit: Optional[float] = None
        if custom_capital_limit is not None and float(custom_capital_limit) > 0:
            cleaned_limit = round(float(custom_capital_limit), 2)

        cleaned_risk_pct = max(0.1, min(10.0, float(risk_pct_per_trade)))

        doc = {
            "_id": SETTINGS_DOC_ID,
            "custom_capital_limit": cleaned_limit,
            "risk_pct_per_trade": cleaned_risk_pct,
            "updated_at": now_str
        }

        try:
            col = db_manager.trading_settings
            if col is not None:
                col.update_one(
                    {"_id": SETTINGS_DOC_ID},
                    {"$set": doc},
                    upsert=True
                )
                logger.info(
                    f"Trading settings persisted to MongoDB: custom_limit={cleaned_limit}, "
                    f"risk_pct={cleaned_risk_pct}%"
                )
        except Exception as e:
            logger.error(f"Failed to persist trading settings to MongoDB: {e}")

        # Invalidate cached settings and allocation BEFORE evaluating so new capital limits apply immediately
        self.invalidate_cache()

        # Automatically evaluate and allocate candidate orders with the updated capital limit
        try:
            self.evaluate_and_allocate_candidate_orders(
                custom_capital_limit=cleaned_limit,
                risk_pct=cleaned_risk_pct,
                auto_stage_confirmed=True
            )
        except Exception as alloc_err:
            logger.warning(f"Error auto-allocating candidate orders on settings update: {alloc_err}")

        self._cached_trading_settings = None
        self._settings_cache_time = 0.0
        return self.get_trading_settings(force_refresh=True)

    def get_effective_capital(self) -> float:
        """Returns the effective trading capital (in INR) taking into account custom limits."""
        settings_info = self.get_trading_settings()
        return float(settings_info.get("effective_capital", DEFAULT_BASE_CAPITAL))

    def get_allocated_remaining_capital(self) -> float:
        """Returns the remaining allocated capital available for taking trades (in INR)."""
        settings_info = self.get_trading_settings()
        return float(settings_info.get("allocated_remaining_capital", 0.0))

    def check_capital_for_trade(
        self,
        quantity: int,
        entry_price: float,
        action: str = "BUY",
        trading_settings: Optional[Dict[str, Any]] = None,
        is_exit: Optional[bool] = None,
        pair_legs: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Validates whether a trade (or combined 2-leg pair trade) is affordable under the active capital threshold.
        - `is_exit=True` (or SQUARE/COVER, or legacy bare SELL when `is_exit is None`) releases capital and is allowed.
        - `is_exit=False` explicitly enforces capital validation for BOTH BUY and SHORT SELL entry legs.
        """
        act = str(action).strip().upper()
        if is_exit is not None:
            is_closing_or_exit = bool(is_exit) or ("SQUARE" in act) or ("COVER" in act)
        else:
            is_closing_or_exit = (act == "SELL" or "SQUARE" in act or "COVER" in act) and not act.startswith("SHORT")

        try:
            qty = abs(int(quantity))
        except (ValueError, TypeError):
            qty = 0

        try:
            px = max(0.0, float(entry_price))
        except (ValueError, TypeError):
            px = 0.0

        if pair_legs:
            trade_amount = round(
                sum(abs(int(l.get("quantity", 0) or 0)) * max(0.0, float(l.get("entry_price", l.get("price", 0.0)) or 0.0)) for l in pair_legs),
                2,
            )
        else:
            trade_amount = round(qty * px, 2)
        settings = trading_settings if trading_settings is not None else self.get_trading_settings()
        allocated_remaining = float(settings.get("allocated_remaining_capital", 0.0))
        effective_capital = float(settings.get("effective_capital", 0.0))
        broker_used = float(settings.get("broker_used_capital", 0.0))

        # Exits / square-offs release capital and are always permitted
        if is_closing_or_exit:
            return {
                "allowed": True,
                "trade_amount": trade_amount,
                "allocated_remaining_capital": allocated_remaining,
                "shortfall": 0.0,
                "effective_capital": effective_capital,
                "broker_used_capital": broker_used,
                "reason": "Square off / exit order does not consume capital allocation."
            }

        # New trade entry (BUY or short SELL): verify affordability
        if trade_amount <= allocated_remaining:
            return {
                "allowed": True,
                "trade_amount": trade_amount,
                "allocated_remaining_capital": allocated_remaining,
                "shortfall": 0.0,
                "effective_capital": effective_capital,
                "broker_used_capital": broker_used,
                "reason": f"Trade amount ₹{trade_amount:,.2f} is within allocated remaining capital ₹{allocated_remaining:,.2f}."
            }
        else:
            shortfall = round(trade_amount - allocated_remaining, 2)
            return {
                "allowed": False,
                "trade_amount": trade_amount,
                "allocated_remaining_capital": allocated_remaining,
                "shortfall": shortfall,
                "effective_capital": effective_capital,
                "broker_used_capital": broker_used,
                "reason": (
                    f"Trade amount ₹{trade_amount:,.2f} (Qty: {qty} @ ₹{px:,.2f}) exceeds allocated "
                    f"remaining capital ₹{allocated_remaining:,.2f} (Threshold: ₹{effective_capital:,.2f}, "
                    f"Used: ₹{broker_used:,.2f}). Shortfall: ₹{shortfall:,.2f}. Order cannot be placed."
                )
            }

    def calculate_quantity_and_targets(
        self,
        entry_price: float,
        sl_price: float,
        action: str = "BUY",
        custom_portfolio: Optional[float] = None,
        risk_pct: float = 1.0,
        max_position_pct: Optional[float] = None,
        trading_settings: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Calculates position quantity and multi-target payoffs exactly matching the Excel model:
        1. Portfolio = Effective Capital (or custom_portfolio if explicitly passed)
        2. 1% Risk per Trade = Portfolio * 1%
        3. SL Rupee per share = |Entry - StopLoss| (Entry - SL for BUY, SL - Entry for SHORT SELL)
        4. Total shares to trade (Quantity) = floor(Risk per trade / SL Rupee per share)
           * Subject to: Quantity <= floor(Portfolio / Entry) to prevent over-allocation.
           * Mathematical guarantee: Actual Risk <= 1% of Portfolio.
        5. Investment amount = Entry * Quantity
        6. Target 1 (1:1) = Entry +/- SL Rupee per share
        7. Target 2 (1:2) = Entry +/- 2 * SL Rupee per share
        8. Target 3 (1:3) = Entry +/- 3 * SL Rupee per share
        9. AMT 1:2 = Investment + (Quantity * 2 * SL Rupee per share)
        10. AMT 1:3 = Investment + (Quantity * 3 * SL Rupee per share)
        11. Actual RISK = Quantity * SL Rupee per share
        """
        try:
            entry = round(float(entry_price), 2)
        except (ValueError, TypeError):
            entry = 0.0

        try:
            sl = round(float(sl_price), 2)
        except (ValueError, TypeError):
            sl = 0.0

        act = str(action).strip().upper()
        is_short = ("SHORT" in act) or ("SELL" in act)

        # 1. Determine Portfolio Base Capital
        if custom_portfolio is not None and float(custom_portfolio) > 0:
            portfolio = round(float(custom_portfolio), 2)
        elif trading_settings is not None:
            portfolio = float(trading_settings.get("effective_capital", DEFAULT_BASE_CAPITAL))
        else:
            portfolio = self.get_effective_capital()

        # 2. Risk per Trade (Default 1.0%)
        risk_pct_clean = max(0.01, float(risk_pct))
        risk_per_trade = round(portfolio * (risk_pct_clean / 100.0), 2)

        # 3. SL Rupee per Share
        if is_short:
            # For Short Sell: StopLoss is above Entry
            raw_sl_diff = sl - entry
        else:
            # For Buy: StopLoss is below Entry
            raw_sl_diff = entry - sl

        if raw_sl_diff <= 0:
            # Fallback to standard 2% stop loss buffer if entry and SL are inverted or equal
            sl_rupee_per_share = max(round(entry * 0.02, 2), 0.05) if entry > 0 else 1.0
            if is_short:
                sl = round(entry + sl_rupee_per_share, 2)
            else:
                sl = round(max(0.05, entry - sl_rupee_per_share), 2)
        else:
            sl_rupee_per_share = round(raw_sl_diff, 2)

        # 4. Total Shares to Trade (Quantity)
        # Quantity = floor(Risk per trade / SL per share)
        if sl_rupee_per_share > 0:
            qty_by_risk = int(math.floor(risk_per_trade / sl_rupee_per_share))
        else:
            qty_by_risk = 0

        # Boundary guard: Capital ceiling & Max Position Size Constraint
        # Professional Risk Parity rule: Cap any single stock at max_position_pct (e.g. 10% of portfolio)
        max_pos_pct = max_position_pct
        if max_pos_pct is None and trading_settings:
            max_pos_pct = trading_settings.get("max_position_pct")
        if max_pos_pct is None and portfolio >= 50000.0:
            max_pos_pct = 10.0

        if max_pos_pct is not None and max_pos_pct > 0 and max_pos_pct < 100:
            max_stock_capital = portfolio * (float(max_pos_pct) / 100.0)
            qty_by_capital = int(math.floor(max_stock_capital / entry)) if entry > 0 else 0
        elif entry > 0:
            qty_by_capital = int(math.floor(portfolio / entry))
        else:
            qty_by_capital = 0

        quantity = max(0, min(qty_by_risk, qty_by_capital))

        # 5. Investment Amount
        investment_amount = round(entry * quantity, 2)

        # 6. Actual Risk (Quantity * SL per share)
        # Strictly <= risk_per_trade
        actual_risk = round(quantity * sl_rupee_per_share, 2)

        # 7. Targets (Risk to Reward 1:1, 1:2, 1:3)
        if is_short:
            target_1_1 = round(entry - sl_rupee_per_share, 2)
            target_1_2 = round(entry - (2.0 * sl_rupee_per_share), 2)
            target_1_3 = round(entry - (3.0 * sl_rupee_per_share), 2)
        else:
            target_1_1 = round(entry + sl_rupee_per_share, 2)
            target_1_2 = round(entry + (2.0 * sl_rupee_per_share), 2)
            target_1_3 = round(entry + (3.0 * sl_rupee_per_share), 2)

        # 8. Amounts at Targets (Investment + Payoff)
        amt_1_1 = round(investment_amount + (quantity * sl_rupee_per_share), 2)
        amt_1_2 = round(investment_amount + (quantity * 2.0 * sl_rupee_per_share), 2)
        amt_1_3 = round(investment_amount + (quantity * 3.0 * sl_rupee_per_share), 2)

        actual_risk_pct = round((actual_risk / portfolio * 100.0), 2) if portfolio > 0 else 0.0

        return {
            "portfolio": portfolio,
            "total_capital": portfolio,
            "risk_pct_per_trade": risk_pct_clean,
            "risk_per_trade": risk_per_trade,
            "entry_price": entry,
            "sl_price": sl,
            "stop_loss_price": sl,
            "action": "SELL" if is_short else "BUY",
            "is_short": is_short,
            "sl_rupee_per_share": sl_rupee_per_share,
            "quantity": quantity,
            "total_shares_to_trade": quantity,
            "investment_amount": investment_amount,
            "actual_risk": actual_risk,
            "actual_risk_pct": actual_risk_pct,
            "within_1_pct_risk": actual_risk <= risk_per_trade,
            "target_1_1": target_1_1,
            "target_1_2": target_1_2,
            "target_1_3": target_1_3,
            "amt_1_1": amt_1_1,
            "amt_1_2": amt_1_2,
            "amt_1_3": amt_1_3
        }

    def get_candidate_setups(self, include_held_symbols: bool = False) -> List[Dict[str, Any]]:
        """
        Retrieves candidate setups from MongoDB signals_watchlist,
        with fallback to local daily_analysis.json.
        Filters by enabled strategies and removes active holdings unless `include_held_symbols=True`
        (used when Square Off /w Trade clears existing holdings at market open).
        """
        candidates: List[Dict[str, Any]] = []

        # 1. Try reading ONLY live ARMED/READY candidates from db_manager.signals_watchlist
        try:
            col = db_manager.signals_watchlist
            if col is not None:
                docs = list(col.find({"$or": [{"status": {"$in": ["ARMED", "READY"]}}, {"status": {"$exists": False}}]}))
                for d in docs:
                    candidates.append(d)
        except Exception as e:
            logger.debug(f"Could not load candidates from MongoDB signals_watchlist: {e}")

        # 2. Fallback to local daily_analysis.json if MongoDB is empty/unavailable
        if not candidates:
            try:
                from offline import json_manager
                info = json_manager.get_daily_analysis_info()
                finalized = info.get("finalized_trades") or []
                for f in finalized:
                    candidates.append(f)
            except Exception as e:
                logger.debug(f"Could not load fallback candidates from daily_analysis.json: {e}")

        # 2b. Filter out stale past-date candidates and keep only the latest upcoming execution_date batch
        if candidates:
            today_str = get_ist_today().strftime("%Y-%m-%d")
            fresh_candidates = []
            upcoming_dates = []
            for c in candidates:
                exec_dt = str(
                    c.get("execution_date")
                    or c.get("valid_for_date")
                    or c.get("buy_date")
                    or c.get("date")
                    or ""
                ).strip()[:10]
                if exec_dt and len(exec_dt) == 10 and exec_dt < today_str:
                    continue
                fresh_candidates.append(c)
                if exec_dt and len(exec_dt) == 10:
                    upcoming_dates.append(exec_dt)
            if upcoming_dates:
                latest_dt = max(upcoming_dates)
                candidates = [
                    c for c in fresh_candidates
                    if not str(c.get("execution_date") or c.get("valid_for_date") or c.get("buy_date") or c.get("date") or "").strip()[:10]
                    or str(c.get("execution_date") or c.get("valid_for_date") or c.get("buy_date") or c.get("date") or "").strip()[:10] == latest_dt
                ]
            else:
                candidates = fresh_candidates

        # 3. Filter by enabled strategies
        try:
            from strategies.manager import StrategyManager
            strat_mgr = StrategyManager()
            active_strats = strat_mgr.get_enabled_strategies()
            enabled_ids = {str(s.get("strategy_id", s.get("id"))).strip().lower() for s in active_strats}
            enabled_names = {str(s.get("name", "")).strip().lower() for s in active_strats}

            if enabled_ids or enabled_names or strat_mgr.get_all_strategies():
                filtered = []
                for c in candidates:
                    s_id = str(c.get("strategy_id", "")).strip().lower()
                    s_name = str(c.get("strategy", "")).strip().lower()
                    if (
                        (s_id in enabled_ids)
                        or (s_name in enabled_names)
                        or StrategyManager.is_strategy_enabled(s_name)
                        or StrategyManager.is_strategy_enabled(s_id)
                    ):
                        filtered.append(c)
                candidates = filtered
        except Exception as e:
            logger.debug(f"Could not filter candidates by enabled strategies: {e}")

        # 4. Filter out active holdings, positions, broker open orders & active staged entries
        if not include_held_symbols:
            try:
                from online.services.megabull_service import megabull_service
                holdings = megabull_service.get_holdings(enrich_ltp=False)
                positions = megabull_service.get_positions()
                open_orders = megabull_service.get_orders().get("open", [])
                blocked_symbols = (
                    {str(h.get("symbol", "")).strip().upper() for h in holdings if int(h.get("qty", 0)) != 0}
                    | {str(p.get("instrumentName", p.get("symbol", ""))).strip().upper() for p in positions if int(p.get("qty", 0)) != 0}
                    | {str(o.get("instrumentName", o.get("symbol", ""))).strip().upper() for o in open_orders}
                )
                if db_manager.staged_orders is not None:
                    active_staged = db_manager.staged_orders.find({
                        "is_liquidation_order": {"$ne": True},
                        "status": {"$in": ["ENTRY_SUBMITTED", "PENDING", "RUNNING", "ACTIVE", "FILLED"]}
                    })
                    for sdoc in active_staged:
                        if isinstance(sdoc, dict) and sdoc.get("symbol"):
                            blocked_symbols.add(str(sdoc["symbol"]).strip().upper())
                    manual_staged = db_manager.staged_orders.find({
                        "is_auto_allocated": False,
                        "is_liquidation_order": {"$ne": True},
                        "status": "STAGED_OFFMARKET"
                    })
                    for mdoc in manual_staged:
                        if isinstance(mdoc, dict) and mdoc.get("symbol"):
                            blocked_symbols.add(str(mdoc["symbol"]).strip().upper())
                candidates = [c for c in candidates if str(c.get("symbol", "")).strip().upper() not in blocked_symbols]
            except Exception as e:
                logger.debug(f"Could not filter active holdings from candidates: {e}")

        return candidates

    def evaluate_and_allocate_candidate_orders(
        self,
        custom_capital_limit: Optional[float] = None,
        risk_pct: float = 1.0,
        max_position_pct: Optional[float] = None,
        max_daily_budget_pct: Optional[float] = None,
        max_daily_trades: Optional[int] = None,
        auto_stage_confirmed: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluates all candidate setups from active strategies (Global Strategy & Pair Trading),
        ranks them cleanly by confluence & payoff expectancy (without artificial filter gates or
        max-3 trade limits), sizes positions with 10% cap + 1% risk, enforces atomic 2-leg Pair
        budget checks (either both legs fit in budget or neither is placed), and supports
        `SQUARE_OFF_WITH_TRADE` post-liquidation trade confirmation tagged `After Square Off`
        while keeping displayed budget/buffer figures strictly equal to current real numbers.
        """
        db_key = self._current_db_key()
        win_key = self._get_cache_window_key()
        is_default_readonly = (
            not auto_stage_confirmed
            and custom_capital_limit is None
            and max_position_pct is None
            and max_daily_budget_pct is None
            and max_daily_trades is None
            and risk_pct == 1.0
        )
        if (
            is_default_readonly
            and self._cached_allocation_plan is not None
            and self._alloc_db_key == db_key
            and self._alloc_win_key == win_key
            and (win_key.startswith("EOD_") or (time.time() - self._alloc_cache_time) < self.alloc_cache_ttl)
        ):
            return self._cached_allocation_plan

        if auto_stage_confirmed:
            self._cached_allocation_plan = None
            self._alloc_cache_time = 0.0
            self._alloc_db_key = None
            self._alloc_win_key = ""

        # Detect liquidation / Square Off /w Trade state first
        liquidation_halted = False
        liquidation_halt_reason = ""
        liquidation_mode = "LIQUIDATE_ONLY"
        is_sq_with_trade = False
        is_liq_armed = False
        try:
            from online.services.megabull_service import megabull_service
            liq_state = megabull_service.get_liquidation_status()
            liquidation_mode = str(liq_state.get("mode", "LIQUIDATE_ONLY")).upper()
            is_liq_armed = bool(liq_state.get("armed", False))
            # Post-square-off planning/After-Square-Off badge ONLY applies while Square Off /w Trade is armed;
            # once disarmed (armed=False), real broker cash already reflects cleared holdings.
            is_sq_with_trade = bool(
                liquidation_mode == "SQUARE_OFF_WITH_TRADE"
                and is_liq_armed
            )
            paused, pause_reason = megabull_service.is_trading_paused_for_maintenance()
            if paused:
                liquidation_halted = True
                liquidation_halt_reason = pause_reason
            else:
                halted_raw, liquidation_halt_reason, _ = megabull_service.is_buying_halted_by_liquidation()
                # Allow Square Off /w Trade planning (`After Square Off`) when liquidation is armed/executed today,
                # while keeping live execution halted until armed=False.
                liquidation_halted = bool(halted_raw and not is_sq_with_trade)
        except Exception:
            pass

        candidates = self.get_candidate_setups(include_held_symbols=is_sq_with_trade)

        def _cand_sort_key(c: Dict[str, Any]):
            strat_str = str(c.get("strategy", c.get("strategy_id", "")))
            is_conf = bool(c.get("is_multi_strategy", False) or (" + " in strat_str))
            st_upper = str(c.get("status", "ARMED")).strip().upper()
            is_armed = 1 if st_upper == "ARMED" else 0
            pred_r = float(c.get("predicted_r", 0.0) or 0.0)
            prof_pct = float(c.get("profit_pct", 0.0) or 0.0)
            ml_conf = float(c.get("ml_confidence", 0.0) or 0.0)
            sym_str = str(c.get("symbol", "")).strip().upper()
            pair_str = str(c.get("pair_id") or "").strip().upper()
            leg_n = int(c.get("leg_num") or 0)
            if is_conf:
                return (0, 0, sym_str, pair_str, leg_n, -pred_r)
            return (1, -is_armed, -pred_r, -prof_pct, -ml_conf, pair_str, leg_n, sym_str)

        sorted_candidates = sorted(candidates, key=_cand_sort_key)

        # Settings resolution (strictly real current numbers)
        settings = self.get_trading_settings()
        broker_total = float(settings.get("broker_total_capital", DEFAULT_BASE_CAPITAL))
        if custom_capital_limit is not None and float(custom_capital_limit) > 0:
            if float(custom_capital_limit) < broker_total:
                effective_cap = round(float(custom_capital_limit), 2)
            else:
                effective_cap = broker_total
        else:
            effective_cap = float(settings.get("effective_capital", broker_total))

        broker_used = float(settings.get("broker_used_capital", 0.0))
        broker_avail = float(settings.get("broker_available_balance", effective_cap))

        # REAL current remaining capital available right now
        real_allocated_remaining = round(max(0.0, min(effective_cap - broker_used, broker_avail)), 2)

        # When Square Off /w Trade is armed, estimate freed proceeds accurately from holdings liquidation value
        post_square_off_budget = real_allocated_remaining
        if is_sq_with_trade:
            freed_estimate = broker_used
            try:
                from online.services.megabull_service import megabull_service
                live_h = megabull_service.get_holdings(enrich_ltp=False)
                val_sum = sum(
                    max(0.0, float(h.get("current_value", 0.0) or 0.0) - float(h.get("total_charges", 0.0) or 0.0))
                    for h in live_h if int(h.get("qty", 0) or 0) != 0
                )
                if val_sum > 0:
                    freed_estimate = val_sum
            except Exception:
                pass
            post_square_off_budget = round(min(effective_cap, broker_avail + freed_estimate), 2)

        risk_pct_clean = max(0.1, min(10.0, float(risk_pct or settings.get("risk_pct_per_trade", 1.0))))
        risk_per_trade = round(effective_cap * (risk_pct_clean / 100.0), 2)

        # Position size ceiling (10% max per stock when effective_cap >= 50k)
        pos_cap_pct = max_position_pct
        if pos_cap_pct is None:
            pos_cap_pct = settings.get("max_position_pct", 10.0 if effective_cap >= 50000.0 else None)

        # Deploy up to full budget unless caller/settings explicitly pass a smaller cap
        daily_budget_pct = max_daily_budget_pct
        if daily_budget_pct is None:
            daily_budget_pct = settings.get("max_daily_budget_pct", 100.0)

        # No artificial 3-trade ceiling — place all orders that fit within active budget
        trades_limit = max_daily_trades
        if trades_limit is None:
            trades_limit = int(settings.get("max_daily_trades", 9999))

        if daily_budget_pct is not None and 0 < float(daily_budget_pct) < 100:
            daily_deployment_limit = round(effective_cap * (float(daily_budget_pct) / 100.0), 2)
            budget_remaining = round(min(post_square_off_budget, daily_deployment_limit), 2)
        else:
            daily_deployment_limit = effective_cap
            budget_remaining = post_square_off_budget

        real_cash_left = real_allocated_remaining
        real_committed_capital = 0.0
        total_committed_capital = 0.0
        total_risk_committed = 0.0
        confirmed_orders: List[Dict[str, Any]] = []
        skipped_orders: List[Dict[str, Any]] = []
        seen_symbols: set = set()

        # Query user-dismissed confirmed symbols if any
        dismissed_symbols: set = set()
        try:
            if db_manager.trading_settings is not None:
                d_doc = db_manager.trading_settings.find_one({"key": "dismissed_confirmed_symbols"})
                if d_doc and isinstance(d_doc.get("symbols"), list):
                    dismissed_symbols = set(d_doc.get("symbols", []))
        except Exception:
            pass

        # Group candidates into atomic execution units: single stock vs 2-leg Pair Trade
        execution_units: List[Dict[str, Any]] = []
        pair_buckets: Dict[str, Dict[str, Any]] = {}
        for cand in sorted_candidates:
            sym = str(cand.get("symbol", "")).strip().upper()
            if not sym:
                continue
            pid = str(cand.get("pair_id") or "").strip().upper()
            if pid:
                if pid not in pair_buckets:
                    unit_obj = {"is_pair": True, "pair_id": pid, "legs": []}
                    pair_buckets[pid] = unit_obj
                    execution_units.append(unit_obj)
                # Avoid duplicate symbol inside the exact same pair bucket
                if not any(str(x.get("symbol", "")).upper() == sym for x in pair_buckets[pid]["legs"]):
                    pair_buckets[pid]["legs"].append(cand)
            else:
                if sym in seen_symbols:
                    continue
                seen_symbols.add(sym)
                execution_units.append({"is_pair": False, "pair_id": None, "legs": [cand]})

        # Sort atomic units consistently by their strongest leg priority
        execution_units.sort(key=lambda u: min(_cand_sort_key(l) for l in u["legs"]))

        priority_counter = 0
        confirmed_symbols_set: set = set()

        def _build_leg_metrics(cand: Dict[str, Any], rank_idx: int) -> Dict[str, Any]:
            sym = str(cand.get("symbol", "")).strip().upper()
            entry_px = float(cand.get("entry_price") or cand.get("buy_trigger") or 0.0)
            sl_px = float(cand.get("sl_price") or 0.0)
            act = str(cand.get("action") or "BUY").upper()
            calc = self.calculate_quantity_and_targets(
                entry_price=entry_px,
                sl_price=sl_px,
                action=act,
                custom_portfolio=effective_cap,
                risk_pct=risk_pct_clean,
                max_position_pct=pos_cap_pct,
            )
            return {
                "cand": cand,
                "rank": rank_idx,
                "symbol": sym,
                "entry_px": entry_px,
                "sl_px": sl_px,
                "act": act,
                "calc": calc,
                "qty": calc["quantity"],
                "investment": calc["investment_amount"],
                "actual_risk": calc["actual_risk"],
            }

        def _make_skipped(m: Dict[str, Any], status_code: str, ui_status: str, reason: str, shortfall: float = 0.0, is_dismissed: bool = False) -> Dict[str, Any]:
            cand = m["cand"]
            calc = m["calc"]
            return {
                "priority_rank": m["rank"],
                "symbol": m["symbol"],
                "name": cand.get("name", m["symbol"]),
                "strategy": cand.get("strategy", cand.get("strategy_id", "Global Strategy")),
                "action": m["act"],
                "pair_id": cand.get("pair_id"),
                "leg_num": cand.get("leg_num"),
                "entry_price": m["entry_px"],
                "buy_trigger": m["entry_px"],
                "sl_price": m["sl_px"],
                "stop_loss": m["sl_px"],
                "target_1_1": calc["target_1_1"],
                "target_1_2": calc["target_1_2"],
                "target_1_3": calc["target_1_3"],
                "target_price": calc["target_1_2"],
                "amt_1_2": calc["amt_1_2"],
                "amt_1_3": calc["amt_1_3"],
                "sl_rupee_per_share": calc["sl_rupee_per_share"],
                "quantity": m["qty"],
                "investment_amount": m["investment"],
                "actual_risk": m["actual_risk"],
                "risk_pct_per_trade": risk_pct_clean,
                "predicted_r": float(cand.get("predicted_r", 0.0)),
                "profit_pct": float(cand.get("profit_pct", 0.0)),
                "allocation_status": status_code,
                "status": ui_status,
                "is_dismissed": is_dismissed,
                "is_confirmed": False,
                "can_take": False,
                "shortfall": round(max(0.0, shortfall), 2),
                "reason": reason,
            }

        for unit in execution_units:
            is_pair = bool(unit["is_pair"])
            pid = unit["pair_id"]
            raw_legs = unit["legs"]
            if is_pair:
                raw_legs = sorted(raw_legs, key=lambda x: int(x.get("leg_num") or 1))

            leg_metrics: List[Dict[str, Any]] = []
            for cand in raw_legs:
                priority_counter += 1
                leg_metrics.append(_build_leg_metrics(cand, priority_counter))

            # Guard 1: Liquidation halt
            if liquidation_halted:
                for m in leg_metrics:
                    skipped_orders.append(_make_skipped(
                        m,
                        "SKIPPED_LIQUIDATION_HALTED",
                        "HALTED",
                        liquidation_halt_reason or "New entries halted due to scheduled/active Square Off session.",
                    ))
                continue

            # Guard 2: User-dismissed legs (atomic for pairs: if either leg is dismissed, skip whole pair)
            if any(m["symbol"] in dismissed_symbols for m in leg_metrics):
                msg = (
                    f"Pair {pid} skipped: one or both legs removed by user."
                    if is_pair else "Removed from confirmed plan by user."
                )
                for m in leg_metrics:
                    skipped_orders.append(_make_skipped(m, "REMOVED_BY_USER", "UNCONFIRMED", msg, is_dismissed=True))
                continue

            # Guard 3: Incomplete pair or non-opposite sides (must always have both BUY & SELL legs!)
            leg_actions = {str(m["act"]).upper() for m in leg_metrics}
            if is_pair and (len(leg_metrics) != 2 or leg_actions != {"BUY", "SELL"}):
                for m in leg_metrics:
                    skipped_orders.append(_make_skipped(
                        m,
                        "SKIPPED_PAIR_INCOMPLETE",
                        "UNCONFIRMED",
                        f"Pair {pid} requires both opposite legs (BUY + SELL); partner leg unavailable or invalid.",
                    ))
                continue

            # Guard 4: Symbol conflict with already-confirmed earlier position (applies to pairs AND singletons)
            if any(m["symbol"] in confirmed_symbols_set for m in leg_metrics):
                conflict_msg = (
                    f"Pair {pid} skipped atomically because one leg symbol is already committed in another trade."
                    if is_pair
                    else "Symbol already committed in a higher-priority confirmed pair/trade."
                )
                for m in leg_metrics:
                    skipped_orders.append(_make_skipped(
                        m,
                        "SKIPPED_PAIR_SYMBOL_CONFLICT" if is_pair else "SKIPPED_SYMBOL_CONFLICT",
                        "UNCONFIRMED",
                        conflict_msg,
                    ))
                continue

            # Guard 5: Invalid quantity or pricing
            if any(m["qty"] < 1 or m["investment"] <= 0 for m in leg_metrics):
                msg = (
                    f"Pair {pid} skipped: calculated quantity is 0 or invalid pricing on one leg."
                    if is_pair else "Calculated quantity is 0 or invalid entry/SL pricing."
                )
                for m in leg_metrics:
                    skipped_orders.append(_make_skipped(m, "SKIPPED_INVALID_PRICING", "UNCONFIRMED", msg))
                continue

            unit_cost = round(sum(m["investment"] for m in leg_metrics), 2)
            slots_ok = (len(confirmed_orders) + len(leg_metrics)) <= trades_limit

            if slots_ok and unit_cost <= budget_remaining:
                # Determine whether this unit fits inside ALREADY FREE cash or relies on post-Square-Off cash
                if unit_cost <= real_cash_left:
                    after_sq_flag = False
                    real_cash_left = round(real_cash_left - unit_cost, 2)
                    real_committed_capital = round(real_committed_capital + unit_cost, 2)
                else:
                    after_sq_flag = True

                budget_remaining = round(budget_remaining - unit_cost, 2)
                total_committed_capital = round(total_committed_capital + unit_cost, 2)

                for m in leg_metrics:
                    cand = m["cand"]
                    calc = m["calc"]
                    confirmed_symbols_set.add(m["symbol"])
                    total_risk_committed = round(total_risk_committed + m["actual_risk"], 2)
                    leg_reason = (
                        (
                            f"After Square Off · Pair {pid} leg ({m['act']} {m['qty']} @ ₹{m['entry_px']:.2f}; pair total ₹{unit_cost:,.2f})."
                            if is_pair
                            else f"After Square Off · ₹{m['investment']:,.2f} allocated (Qty: {m['qty']} @ ₹{m['entry_px']:.2f}) once holdings clear."
                        )
                        if after_sq_flag
                        else (
                            f"Confirmed Pair {pid} leg ({m['act']} {m['qty']} @ ₹{m['entry_px']:.2f}; both legs ₹{unit_cost:,.2f} fit budget)."
                            if is_pair
                            else f"Confirmed: ₹{m['investment']:,.2f} allocated (Qty: {m['qty']} @ ₹{m['entry_px']:.2f}). Max 10% cap & 1% risk enforced."
                        )
                    )
                    order_doc = {
                        "priority_rank": m["rank"],
                        "symbol": m["symbol"],
                        "name": cand.get("name", m["symbol"]),
                        "strategy": cand.get("strategy", cand.get("strategy_id", "Global Strategy")),
                        "action": m["act"],
                        "pair_id": pid,
                        "leg_num": cand.get("leg_num"),
                        "is_pair_trade": is_pair,
                        "pair_total_investment": unit_cost if is_pair else None,
                        "execution_date": str(cand.get("execution_date") or cand.get("valid_for_date") or cand.get("date") or "").strip()[:10],
                        "valid_for_date": str(cand.get("valid_for_date") or cand.get("execution_date") or cand.get("date") or "").strip()[:10],
                        "entry_price": m["entry_px"],
                        "buy_trigger": m["entry_px"],
                        "sl_price": m["sl_px"],
                        "stop_loss": m["sl_px"],
                        "target_1_1": calc["target_1_1"],
                        "target_1_2": calc["target_1_2"],
                        "target_1_3": calc["target_1_3"],
                        "target_price": calc["target_1_2"],
                        "amt_1_2": calc["amt_1_2"],
                        "amt_1_3": calc["amt_1_3"],
                        "sl_rupee_per_share": calc["sl_rupee_per_share"],
                        "quantity": m["qty"],
                        "investment_amount": m["investment"],
                        "actual_risk": m["actual_risk"],
                        "risk_pct_per_trade": risk_pct_clean,
                        "predicted_r": float(cand.get("predicted_r", 0.0)),
                        "profit_pct": float(cand.get("profit_pct", 0.0)),
                        "allocation_status": "CONFIRMED",
                        "status": "AFTER_SQUARE_OFF" if after_sq_flag else "CONFIRMED",
                        "after_square_off": after_sq_flag,
                        "after_square_off_label": "After Square Off" if after_sq_flag else "",
                        "is_confirmed": True,
                        "can_take": True,
                        "remaining_budget_after": budget_remaining,
                        "reason": leg_reason,
                    }
                    confirmed_orders.append(order_doc)
            else:
                shortfall = round(max(0.0, unit_cost - budget_remaining), 2)
                if not slots_ok:
                    skip_status = "SKIPPED_DAILY_LIMIT"
                    skip_reason = f"Daily trade limit reached ({trades_limit} trades limit)."
                elif is_pair:
                    skip_status = "SKIPPED_PAIR_INSUFFICIENT_BUDGET"
                    skip_reason = (
                        f"Insufficient remaining capital for both legs of pair {pid} "
                        f"(Needs ₹{unit_cost:,.2f} total, only ₹{budget_remaining:,.2f} available). Both legs skipped."
                    )
                else:
                    skip_status = "SKIPPED_INSUFFICIENT_BUDGET"
                    skip_reason = (
                        f"Insufficient remaining capital (Requires ₹{unit_cost:,.2f}, "
                        f"only ₹{budget_remaining:,.2f} available). Shortfall: ₹{shortfall:,.2f}."
                    )
                for m in leg_metrics:
                    skipped_orders.append(_make_skipped(m, skip_status, "UNCONFIRMED", skip_reason, shortfall=shortfall))

        # Auto-stage confirmed orders into db_manager.staged_orders if requested
        if auto_stage_confirmed and db_manager.staged_orders is not None:
            try:
                from online.services.megabull_service import megabull_service
                is_mkt_open = megabull_service.is_market_open()
                acct = megabull_service.get_account_details()
                is_free_tier = acct.get("premium_type", "FREE").upper() == "FREE"
                chosen_order_type = "MKT" if is_free_tier else "LIMIT"

                # Clean up previous unexecuted auto-allocated orders (is_auto_allocated is False on liquidation exits)
                db_manager.staged_orders.delete_many({
                    "is_auto_allocated": True,
                    "status": "STAGED_OFFMARKET"
                })
                protected_ids: set = set()
                try:
                    existing_cursor = db_manager.staged_orders.find(
                        {"status": {"$in": [
                            "ENTRY_SUBMITTED", "PENDING", "RUNNING", "ACTIVE", "FILLED",
                            "EXIT_SUBMITTED", "COMPLETED", "NEEDS_RECONCILIATION", "AMO"
                        ]}},
                        {"_id": 1}
                    )
                    for row in existing_cursor:
                        if isinstance(row, dict) and row.get("_id"):
                            protected_ids.add(row["_id"])
                except Exception:
                    pass

                now_ts = get_ist_now().strftime("%Y-%m-%d %H:%M:%S")
                today_ist_dt = get_ist_today()
                today_ist_str = today_ist_dt.strftime("%Y-%m-%d")
                staged_docs = []
                for o in confirmed_orders:
                    raw_act = str(o["action"]).upper()
                    norm_act = "SELL" if "SELL" in raw_act or "SHORT" in raw_act else "BUY"
                    sym = o["symbol"]
                    exec_dt = str(o.get("execution_date") or o.get("valid_for_date") or "").strip()[:10] or today_ist_str
                    date_tag = exec_dt.replace("-", "")
                    doc_id = f"STAGED_{sym}_{date_tag}"
                    if doc_id in protected_ids:
                        continue
                    tok = megabull_service.get_instrument_token(sym)
                    staged_docs.append({
                        "_id": doc_id,
                        "order_id": doc_id,
                        "symbol": sym,
                        "name": o["name"],
                        "action": norm_act,
                        "pair_id": o.get("pair_id"),
                        "leg_num": o.get("leg_num"),
                        "after_square_off": bool(o.get("after_square_off", False)),
                        "execution_date": exec_dt,
                        "valid_for_date": exec_dt,
                        "due_today": is_execution_date_due(exec_dt, ref_date=today_ist_dt),
                        "quantity": o["quantity"],
                        "price": o["entry_price"],
                        "entry_price": o["entry_price"],
                        "sl_price": o["sl_price"],
                        "target_price": o["target_1_2"],
                        "target_1_1": o["target_1_1"],
                        "target_1_2": o["target_1_2"],
                        "target_1_3": o["target_1_3"],
                        "amt_1_2": o["amt_1_2"],
                        "amt_1_3": o["amt_1_3"],
                        "strategy": o["strategy"],
                        "predicted_r": o["predicted_r"],
                        "profit_pct": o["profit_pct"],
                        "investment_amount": o["investment_amount"],
                        "actual_risk": o["actual_risk"],
                        "instrument_token": tok,
                        "product": "CNC",
                        "order_type": chosen_order_type,
                        "status": "STAGED_OFFMARKET",
                        "is_auto_allocated": True,
                        "created_at": now_ts
                    })

                # Atomically strip incomplete pair staged docs (never leave half of a pair staged)
                staged_pairs: Dict[str, List[Dict[str, Any]]] = {}
                for sd in staged_docs:
                    sp = str(sd.get("pair_id") or "").strip().upper()
                    if sp:
                        staged_pairs.setdefault(sp, []).append(sd)
                incomplete_pair_ids = {sp for sp, legs in staged_pairs.items() if len(legs) != 2}
                if incomplete_pair_ids:
                    staged_docs = [sd for sd in staged_docs if str(sd.get("pair_id") or "").strip().upper() not in incomplete_pair_ids]

                if staged_docs:
                    for doc in staged_docs:
                        db_manager.staged_orders.update_one({"_id": doc["_id"]}, {"$set": doc}, upsert=True)
                    logger.info(f"Auto-staged {len(staged_docs)} confirmed orders in MongoDB staged_orders (live execution handled atomically by LiveSyncWorker).")

                    try:
                        from online.services.orders_service import orders_service
                        orders_service.invalidate_cache()
                    except Exception:
                        pass
            except Exception as stage_e:
                logger.error(f"Failed to auto-stage confirmed orders: {stage_e}")

        # Construct all_orders combining confirmed and unconfirmed/skipped orders
        all_candidate_orders = []
        for o in confirmed_orders:
            o_copy = dict(o)
            o_copy["is_confirmed"] = True
            all_candidate_orders.append(o_copy)
        for o in skipped_orders:
            o_copy = dict(o)
            o_copy["is_confirmed"] = False
            all_candidate_orders.append(o_copy)

        # Strictly real current unallocated cash buffer (never inflated with post-square-off projections)
        real_unallocated_buffer = round(max(0.0, real_allocated_remaining - real_committed_capital), 2)
        daily_cap_val = (
            daily_deployment_limit
            if (daily_budget_pct is not None and 0 < float(daily_budget_pct) < 100)
            else real_allocated_remaining
        )

        exec_dates = sorted({str(o.get("execution_date", "")).strip() for o in confirmed_orders if o.get("execution_date")})
        today_ist_dt = get_ist_today()
        today_ist_str = today_ist_dt.strftime("%Y-%m-%d")
        valid_exec_dates = [d for d in exec_dates if d >= today_ist_str]
        sched_exec_date = valid_exec_dates[0] if valid_exec_dates else (exec_dates[-1] if exec_dates else "")

        if auto_stage_confirmed and sched_exec_date:
            try:
                from offline.mongo_syncer import MongoSyncer
                MongoSyncer().update_daily_audit_allocation(sched_exec_date, confirmed_orders, skipped_orders)
            except Exception as aud_upd_err:
                logger.debug(f"Could not reconcile daily_orders_audit after allocation: {aud_upd_err}")
        is_due_today = any(
            is_execution_date_due(str(o.get("execution_date") or "").strip(), ref_date=today_ist_dt)
            for o in confirmed_orders
        ) if confirmed_orders else False

        plan_summary = {
            "effective_capital": effective_cap,
            "broker_used_capital": broker_used,
            "allocated_remaining_capital": real_allocated_remaining,
            "risk_pct_per_trade": risk_pct_clean,
            "risk_per_trade": risk_per_trade,
            "total_committed_capital": total_committed_capital,
            "real_committed_capital": real_committed_capital,
            "total_risk_committed": total_risk_committed,
            "remaining_unallocated_cash": real_unallocated_buffer,
            "daily_budget_remaining": budget_remaining,
            "daily_deployment_limit": daily_cap_val,
            "confirmed_orders_count": len(confirmed_orders),
            "after_square_off_orders_count": sum(1 for o in confirmed_orders if o.get("after_square_off")),
            "skipped_orders_count": len(skipped_orders),
            "total_candidates_evaluated": len(all_candidate_orders),
            "confirmed_orders": confirmed_orders,
            "skipped_orders": skipped_orders,
            "all_orders": all_candidate_orders,
            "today_ist": today_ist_str,
            "scheduled_execution_date": sched_exec_date or today_ist_str,
            "is_execution_due_today": is_due_today,
            "liquidation_halted": liquidation_halted,
            "liquidation_halt_reason": liquidation_halt_reason,
            "liquidation_mode": liquidation_mode,
            "square_off_with_trade": is_sq_with_trade,
            "updated_at": get_ist_now().strftime("%Y-%m-%d %H:%M:%S")
        }

        # Persist plan in system_state
        try:
            if db_manager.system_state is not None:
                db_manager.system_state.update_one(
                    {"_id": "portfolio_allocation_plan"},
                    {"$set": plan_summary},
                    upsert=True
                )
        except Exception as save_e:
            logger.debug(f"Could not persist allocation plan: {save_e}")

        if is_default_readonly:
            self._cached_allocation_plan = plan_summary
            self._alloc_cache_time = time.time()
            self._alloc_db_key = db_key
            self._alloc_win_key = win_key

        return plan_summary

    def _resolve_pair_symbols(self, sym_clean: str) -> List[str]:
        """Resolves active/staged leg symbols sharing a pair_id with `sym_clean` so pair dismiss/restore stays atomic."""
        syms = {sym_clean}
        pair_ids: set = set()
        active_statuses = ["ARMED", "READY", "STAGED_OFFMARKET", "AMO", "PENDING"]
        try:
            for col in (db_manager.staged_orders, db_manager.signals_watchlist):
                if col is None:
                    continue
                for doc in col.find({"symbol": sym_clean, "status": {"$in": active_statuses}}):
                    if isinstance(doc, dict) and doc.get("pair_id"):
                        pair_ids.add(str(doc["pair_id"]).strip().upper())
            if pair_ids:
                for col in (db_manager.staged_orders, db_manager.signals_watchlist):
                    if col is None:
                        continue
                    for doc in col.find({"pair_id": {"$in": list(pair_ids)}, "status": {"$in": active_statuses}}):
                        if isinstance(doc, dict) and doc.get("symbol"):
                            syms.add(str(doc["symbol"]).strip().upper())
        except Exception:
            pass
        return sorted(syms)

    def dismiss_confirmed_order(self, symbol: str) -> bool:
        """Removes a symbol (and its partner leg if part of a Pair Trade) from confirmed orders and persists to MongoDB."""
        sym_clean = str(symbol).strip().upper()
        if not sym_clean:
            return False
        try:
            target_syms = self._resolve_pair_symbols(sym_clean)
            if db_manager.trading_settings is not None:
                db_manager.trading_settings.update_one(
                    {"key": "dismissed_confirmed_symbols"},
                    {"$addToSet": {"symbols": {"$each": target_syms}}},
                    upsert=True
                )
            if db_manager.staged_orders is not None:
                db_manager.staged_orders.delete_many({
                    "symbol": {"$in": target_syms},
                    "is_auto_allocated": True,
                    "status": "STAGED_OFFMARKET",
                })
            # Recompute and persist allocation plan safely
            self.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=True)
            return True
        except Exception as e:
            logger.error(f"Error dismissing confirmed order for {symbol}: {e}")
            return False

    def restore_confirmed_order(self, symbol: str) -> bool:
        """Restores a previously dismissed symbol (and its partner leg if paired) so it can be confirmed again."""
        sym_clean = str(symbol).strip().upper()
        if not sym_clean:
            return False
        try:
            target_syms = self._resolve_pair_symbols(sym_clean)
            if db_manager.trading_settings is not None:
                db_manager.trading_settings.update_one(
                    {"key": "dismissed_confirmed_symbols"},
                    {"$pullAll": {"symbols": target_syms}},
                    upsert=True
                )
            # Recompute and persist allocation plan cleanly
            self.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=True)
            return True
        except Exception as e:
            logger.error(f"Error restoring confirmed order for {symbol}: {e}")
            return False

    def get_allocation_plan(self) -> Dict[str, Any]:
        """Returns the latest persisted allocation plan or computes one safely without side-effect staging."""
        try:
            if db_manager.system_state is not None:
                doc = db_manager.system_state.find_one({"_id": "portfolio_allocation_plan"})
                if doc:
                    doc.pop("_id", None)
                    return doc
        except Exception:
            pass
        return self.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=False)


# Global singleton instance
risk_calculator = RiskCalculator()
