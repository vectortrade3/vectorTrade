"""
VectorTrade - Offline to MongoDB Atlas Synchronization Engine
Syncs daily scanned setups, entry triggers, stop-losses, and profit targets
to MongoDB Atlas (`signals_watchlist` collection) for the online application.
"""

import os
import sys
import logging
import pytz
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

# Optimize DNS resolution for MongoDB Atlas SRV on machines with virtual adapters (WSL/Docker/VPN)
try:
    import dns.resolver
    _default_resolver = dns.resolver.get_default_resolver()
    if _default_resolver and hasattr(_default_resolver, "nameservers"):
        # Prioritize Google/Cloudflare public DNS while keeping existing nameservers as fallback
        public_dns = ["8.8.8.8", "1.1.1.1"]
        _default_resolver.nameservers = [ns for ns in public_dns if ns not in _default_resolver.nameservers] + _default_resolver.nameservers
        _default_resolver.lifetime = 6.0
except Exception:
    pass

import pymongo
from pymongo import UpdateOne
from dotenv import load_dotenv

from core.schedule_utils import get_ist_today, get_next_working_date

logger = logging.getLogger("VectorTrade.MongoSyncer")
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(ch)
logger.setLevel(logging.INFO)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)


class MongoSyncer:
    """
    Manages robust synchronization between local offline analysis results
    and the MongoDB Atlas database used by the online application.
    """

    def __init__(self, uri: Optional[str] = None, db_name: Optional[str] = None, timeout_ms: int = 4000):
        self.uri = uri or os.getenv("MONGODB_URI")
        self.db_name = db_name or os.getenv("MONGODB_DATABASE", "vectortrade")
        self.timeout_ms = timeout_ms
        self._client: Optional[pymongo.MongoClient] = None
        self._db = None

    def get_client(self) -> Optional[pymongo.MongoClient]:
        """Returns or creates a MongoClient with short timeout for responsiveness."""
        if not self.uri:
            logger.warning("MONGODB_URI not set in environment or .env file.")
            return None

        if self._client is None:
            try:
                self._client = pymongo.MongoClient(
                    self.uri,
                    serverSelectionTimeoutMS=self.timeout_ms,
                    connectTimeoutMS=self.timeout_ms,
                    socketTimeoutMS=self.timeout_ms
                )
            except Exception as e:
                logger.error(f"Failed to create MongoClient: {e}")
                self._client = None
        return self._client

    def get_db(self):
        """Returns the database instance or None if connection fails."""
        client = self.get_client()
        if client is None:
            return None
        return client[self.db_name]

    def test_connection(self) -> Dict[str, Any]:
        """Tests MongoDB connectivity and returns status."""
        try:
            client = self.get_client()
            if not client:
                return {"connected": False, "error": "MONGODB_URI not configured"}
            # Send a ping
            client.admin.command("ping")
            db = self.get_db()
            cols = db.list_collection_names()
            return {
                "connected": True,
                "database": self.db_name,
                "collections": cols,
                "signals_count": db.signals_watchlist.count_documents({}) if "signals_watchlist" in cols else 0
            }
        except Exception as e:
            logger.warning(f"MongoDB connection test failed: {e}")
            return {"connected": False, "error": str(e)}

    @staticmethod
    def format_trade_to_signal(trade: Dict[str, Any], default_risk_budget: float = 10000.0) -> Dict[str, Any]:
        """
        Normalizes a trade dictionary from offline scanner into standard
        MongoDB signal document compatible with both legacy and new online specs.
        """
        symbol = str(trade.get("symbol", "")).strip().upper()
        name = str(trade.get("name", symbol)).strip()
        sector = str(trade.get("sector", "")).strip()
        date = str(trade.get("date", get_ist_today().strftime("%Y-%m-%d")))
        strategy = str(trade.get("strategy", "50 MA Setup")).strip()
        setup_subclass = str(trade.get("setup_subclass", "")).strip()
        setup_num = int(trade.get("setup_num", 1))
        action = str(trade.get("action", "STRONG BUY")).strip()

        entry_price = round(float(trade.get("entry_price", trade.get("buy_trigger", 0.0))), 2)
        sl_price = round(float(trade.get("sl_price", 0.0)), 2)
        target_price = round(float(trade.get("target_price", 0.0)), 2)

        # Dynamic Position Sizing & 1% Risk Geometry Model
        from online.services.risk_calculator import risk_calculator
        calc = risk_calculator.calculate_quantity_and_targets(
            entry_price=entry_price,
            sl_price=sl_price,
            action=action
        )

        explicit_rps = trade.get("risk_per_share")
        if explicit_rps is not None and float(explicit_rps) > 0:
            risk_per_share = round(float(explicit_rps), 2)
        else:
            risk_per_share = calc["sl_rupee_per_share"]
        raw_trade_qty = trade.get("quantity")
        if raw_trade_qty is not None and int(raw_trade_qty) >= 1:
            quantity = int(raw_trade_qty)
        else:
            quantity = calc["quantity"] if calc["quantity"] > 0 else 1

        is_short = ("SELL" in action.upper() or "SHORT" in action.upper())
        total_capital = round(entry_price * quantity, 2)
        loss_at_sl = round(risk_per_share * quantity, 2)
        if target_price <= 0:
            target_price = calc["target_1_2"]
        profit_at_target = round(abs(target_price - entry_price) * quantity, 2)

        loss_pct = round(float(trade.get("loss_pct", (risk_per_share / entry_price * 100) if entry_price > 0 else 0.0)), 2)
        raw_profit_pct = (
            ((entry_price - target_price) / entry_price * 100.0)
            if is_short and entry_price > 0
            else (((target_price - entry_price) / entry_price * 100.0) if entry_price > 0 else 0.0)
        )
        profit_pct = round(float(trade.get("profit_pct", raw_profit_pct)), 2)
        rr_num = round(abs(target_price - entry_price) / max(0.01, risk_per_share), 2) if risk_per_share > 0 else 2.0
        risk_reward = str(trade.get("risk_reward", f"1 : {rr_num:.2f}"))
        risk_reward_num = round(float(trade.get("risk_reward_num", rr_num)), 2)

        predicted_r = round(float(trade.get("predicted_r", rr_num)), 2)
        ml_confidence = round(float(trade.get("ml_confidence", min(max(predicted_r / 2.0, 0.0), 1.0))), 2)

        # Multi-Strategy Confluence & Per-Stock Temporary Model Attributes
        is_multi_strategy = bool(trade.get("is_multi_strategy", False) or (" + " in strategy))
        confluence_priority = int(trade.get("confluence_priority", 1 if is_multi_strategy else 0))
        stock_temp_model_score = round(float(trade.get("stock_temp_model_score", predicted_r)), 2)
        stock_temp_model_r = str(trade.get("stock_temp_model_r", f"{stock_temp_model_score:+.2f} R"))

        outcome = str(trade.get("outcome", trade.get("status", "ARMED"))).strip()
        status = outcome  # For backward-compatibility with online runner
        outcome_detail = str(trade.get("outcome_detail", "")).strip()
        rationale = str(trade.get("rationale", "")).strip()

        kolkata_tz = pytz.timezone("Asia/Kolkata")
        synced_at = datetime.now(kolkata_tz).isoformat()

        pair_id = str(trade.get("pair_id") or "").strip().upper()
        exec_date = str(trade.get("execution_date") or date).strip() or date
        sig_date = str(trade.get("signal_date") or "").strip()

        strat_slug = strategy.replace(" ", "_").replace("-", "_").upper()
        if pair_id:
            doc_id = f"SIG_{strat_slug}_{pair_id}_{symbol}_{exec_date}"
        else:
            doc_id = f"SIG_{strat_slug}_{symbol}_{exec_date}"

        return {
            "_id": doc_id,
            "symbol": symbol,
            "name": name,
            "sector": sector,
            "strategy": strategy,
            "strategy_id": strat_slug,
            "setup_subclass": setup_subclass,
            "setup_num": setup_num,
            "action": action,
            "buy_trigger": entry_price,
            "entry_price": entry_price,
            "sl_price": sl_price,
            "target_price": target_price,
            "target_1_1": calc["target_1_1"],
            "target_1_2": calc["target_1_2"],
            "target_1_3": calc["target_1_3"],
            "amt_1_1": calc["amt_1_1"],
            "amt_1_2": calc["amt_1_2"],
            "amt_1_3": calc["amt_1_3"],
            "within_1_pct_risk": loss_at_sl <= calc["risk_per_trade"],
            "risk_per_share": risk_per_share,
            "quantity": quantity,
            "total_capital_required": total_capital,
            "loss_at_sl": loss_at_sl,
            "profit_at_target": profit_at_target,
            "loss_pct": loss_pct,
            "profit_pct": profit_pct,
            "risk_reward": risk_reward,
            "risk_reward_num": risk_reward_num,
            "predicted_r": predicted_r,
            "ml_confidence": ml_confidence,
            "is_multi_strategy": is_multi_strategy,
            "confluence_priority": confluence_priority,
            "stock_temp_model_score": stock_temp_model_score,
            "stock_temp_model_r": stock_temp_model_r,
            "outcome": outcome,
            "status": status,
            "outcome_detail": outcome_detail,
            "rationale": rationale,
            "pair_id": pair_id or None,
            "leg_num": trade.get("leg_num"),
            "pair_zscore": trade.get("zscore"),
            "pair_beta": trade.get("beta"),
            "rsi": float(trade.get("rsi", 0.0)),
            "atr": float(trade.get("atr", 0.0)),
            "ma50": float(trade.get("ma50", 0.0)),
            "dist_low_bb": float(trade.get("dist_low_bb", 0.0)),
            "dist_low_ma50": float(trade.get("dist_low_ma50", 0.0)),
            "is_latest": bool(trade.get("is_latest", True)),
            "signal_date": sig_date,
            "execution_date": exec_date,
            "valid_for_date": exec_date,
            "synced_at": synced_at
        }

    def sync_trades(self, trades: List[Dict[str, Any]], session_date: Optional[str] = None) -> Dict[str, Any]:
        """
        Upserts the list of finalized trades into MongoDB Atlas signals_watchlist collection.
        Returns a summary report of operations.
        """
        if not trades:
            logger.info("No trades to sync to MongoDB.")
            return {"status": "SKIPPED", "synced_count": 0, "message": "No trades provided"}

        # Filter out any trades belonging to deselected strategies
        try:
            from strategies.manager import StrategyManager
            active_trades = [t for t in trades if StrategyManager.is_strategy_enabled(t.get("strategy", ""))]
            if not active_trades:
                logger.info("All provided trades belong to deselected strategies. MongoDB sync skipped.")
                return {"status": "SKIPPED", "synced_count": 0, "message": "All trades belong to deselected strategies"}
            trades = active_trades
        except Exception as filter_err:
            logger.debug(f"Strategy filter check in MongoSyncer: {filter_err}")

        db = self.get_db()
        if db is None:
            msg = "Could not connect to MongoDB Atlas. Sync skipped (offline mode)."
            logger.warning(msg)
            return {"status": "OFFLINE_FALLBACK", "synced_count": 0, "message": msg}

        try:
            signals_col = db["signals_watchlist"]
            
            # Ensure indexes exist
            signals_col.create_index([("valid_for_date", pymongo.DESCENDING)])
            signals_col.create_index([("status", pymongo.ASCENDING)])
            signals_col.create_index([("symbol", pymongo.ASCENDING)])
            signals_col.create_index([("strategy", pymongo.ASCENDING)])

            active_session = session_date or get_next_working_date().strftime("%Y-%m-%d")
            today_ist_str = get_ist_today().strftime("%Y-%m-%d")
            # Expire stale ARMED signals older than today IST atomically
            expired_count = 0
            try:
                exp_res = signals_col.update_many(
                    {"status": "ARMED", "valid_for_date": {"$lt": today_ist_str}},
                    {"$set": {"status": "EXPIRED", "expired_at": datetime.now(pytz.utc).isoformat()}}
                )
                expired_count = int(exp_res.modified_count)
                if expired_count > 0:
                    logger.info(f"Expired {expired_count} stale ARMED signals older than {active_session}.")
            except Exception as exp_err:
                logger.debug(f"Stale signal expiration skipped: {exp_err}")

            operations = []
            armed_count = 0
            # Filter out orphan half-pairs if any Pair Trading item is missing its partner leg
            pair_groups: Dict[str, List[Dict[str, Any]]] = {}
            valid_trades: List[Dict[str, Any]] = []
            for t in trades:
                pid = str(t.get("pair_id") or "").strip().upper()
                if pid:
                    pair_groups.setdefault(pid, []).append(t)
                else:
                    valid_trades.append(t)
            for pid, p_legs in pair_groups.items():
                sides = {
                    ("SELL" if ("SELL" in str(x.get("action", "")).upper() or "SHORT" in str(x.get("action", "")).upper()) else "BUY")
                    for x in p_legs
                }
                syms = {str(x.get("symbol", "")).strip().upper() for x in p_legs if str(x.get("symbol", "")).strip()}
                if len(p_legs) == 2 and len(syms) == 2 and sides == {"BUY", "SELL"}:
                    valid_trades.extend(p_legs)
                else:
                    logger.warning(f"Skipping incomplete/malformed pair {pid} during MongoSyncer sync_trades.")

            for trade in valid_trades:
                doc = self.format_trade_to_signal(trade)
                if doc["status"] == "ARMED":
                    armed_count += 1
                operations.append(UpdateOne({"_id": doc["_id"]}, {"$set": doc}, upsert=True))

            if operations:
                result = signals_col.bulk_write(operations, ordered=False)
                upserted = len(result.upserted_ids) if result.upserted_ids else 0
                modified = result.modified_count
                total_processed = len(operations)

                # Record sync telemetry in system_audit collection
                try:
                    audit_col = db["system_audit"]
                    audit_col.insert_one({
                        "event": "OFFLINE_SIGNALS_SYNC",
                        "session_date": session_date or get_ist_today().strftime("%Y-%m-%d"),
                        "total_synced": total_processed,
                        "armed_count": armed_count,
                        "upserted_count": upserted,
                        "modified_count": modified,
                        "timestamp": datetime.now(pytz.utc).isoformat()
                    })
                except Exception as audit_err:
                    logger.debug(f"Audit log write failed (non-critical): {audit_err}")

                msg = f"Successfully synced {total_processed} setups to MongoDB Atlas (Armed: {armed_count}, Upserted: {upserted}, Modified: {modified})."
                logger.info(msg)
                return {
                    "status": "SUCCESS",
                    "synced_count": total_processed,
                    "armed_count": armed_count,
                    "upserted_count": upserted,
                    "modified_count": modified,
                    "message": msg
                }
            return {"status": "SUCCESS", "synced_count": 0, "message": "Zero operations executed"}

        except Exception as e:
            err_msg = f"Error during MongoDB sync: {e}"
            logger.error(err_msg)
            return {"status": "ERROR", "synced_count": 0, "message": err_msg}

    def sync_home_analysis_to_mongo(
        self,
        global_payload: Optional[Dict[str, Any]] = None,
        pair_payload: Optional[Dict[str, Any]] = None,
        execution_date: Optional[str] = None,
        rsi_payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Normalizes Global ML BUY setups + Pair Trading (S1) 2-leg setups + RSI Strategy setups,
        sets `execution_date` (`valid_for_date`) = next working day (skipping Saturday/Sunday -> Monday),
        saves `data_store/daily_analysis.json`, syncs to MongoDB Atlas (`signals_watchlist`,
        `daily_analysis_signals`), and persists full Selected vs Not-Selected audit logs
        into `daily_orders_audit` for the Previous Orders dashboard.
        """
        from offline import json_manager

        exec_date = str(execution_date or get_next_working_date().strftime("%Y-%m-%d")).strip()
        g_data = global_payload or {}
        p_data = pair_payload or {}
        r_data = rsi_payload or {}
        up_signals = g_data.get("up_signals") or []
        pair_signals = p_data.get("pair_signals") or []
        rsi_take_signals = r_data.get("up_signals") or r_data.get("take_signals") or []
        rsi_rejected_signals = r_data.get("rejected_signals") or []
        rsi_all_candidates = r_data.get("all_candidates") or (list(rsi_take_signals) + list(rsi_rejected_signals))

        signal_dates = [
            str(d)
            for d in (g_data.get("signal_date"), p_data.get("signal_date"), r_data.get("signal_date"))
            if d and str(d) != "--"
        ]
        latest_signal_date = max(signal_dates) if signal_dates else get_ist_today().strftime("%Y-%m-%d")

        combined_trades: List[Dict[str, Any]] = []
        valid_up_signals: List[Dict[str, Any]] = []
        valid_pairs: List[Dict[str, Any]] = []
        valid_rsi_signals: List[Dict[str, Any]] = []
        audit_records: List[Dict[str, Any]] = []

        for s in up_signals:
            sym_g = str(s.get("symbol", "")).strip().upper()
            entry_px = round(float(s.get("pred_entry_price", 0.0) or 0.0), 2)
            sl_px = round(float(s.get("pred_sl_price", 0.0) or 0.0), 2)
            target_px = round(float(s.get("pred_target_price", 0.0) or 0.0), 2)
            if not sym_g or entry_px <= 0 or sl_px <= 0 or target_px <= 0 or not (sl_px < entry_px < target_px):
                logger.warning(f"Skipping invalid global signal {sym_g} (entry={entry_px}, sl={sl_px}, target={target_px}).")
                continue
            valid_up_signals.append(s)
            rps = round(float(s.get("risk_per_share", max(0.01, entry_px - sl_px))), 2)
            sig_dt = str(s.get("date") or latest_signal_date)
            combined_trades.append({
                "symbol": sym_g,
                "name": sym_g,
                "sector": str(s.get("sector", "General")),
                "strategy": "Global Strategy",
                "setup_subclass": "XGB-Top80 V4 (BUY)",
                "setup_num": 1,
                "action": "BUY",
                "entry_price": entry_px,
                "sl_price": sl_px,
                "target_price": target_px,
                "risk_per_share": rps,
                "loss_pct": float(s.get("pred_sl_pct", 0.0)),
                "profit_pct": float(s.get("pred_gain_pct", 0.0)),
                "predicted_r": float(s.get("rr_ratio", 2.0)),
                "ml_confidence": float(s.get("prob_up", 0.5)),
                "signal_date": sig_dt,
                "execution_date": exec_date,
                "date": exec_date,
                "outcome": "ARMED",
                "is_latest": True,
                "rationale": f"Global ML BUY setup ({s.get('consensus_pct', 0)}% consensus) scheduled for {exec_date}.",
            })
            audit_records.append({
                "symbol": sym_g,
                "pair_id": None,
                "leg_num": None,
                "strategy": "Global Strategy",
                "model_name": "Global XGB-Top80 V4",
                "action": "BUY",
                "sector": str(s.get("sector", "General")),
                "signal_date": sig_dt,
                "execution_date": exec_date,
                "entry_price": entry_px,
                "sl_price": sl_px,
                "target_price": target_px,
                "risk_per_share": rps,
                "quantity": 0,
                "investment_amount": 0.0,
                "ml_prob": round(float(s.get("prob_up", 0.5)), 4),
                "lgbm_prob": None,
                "xgb_prob": round(float(s.get("prob_up", 0.5)), 4),
                "optimal_threshold": None,
                "ml_decision": "TAKE",
                "selection_stage": "SELECTED",
                "allocation_status": "PENDING_ALLOCATION",
                "selection_reason": f"Selected by Global ML consensus ({s.get('consensus_pct', 0)}% consensus, prob_up={s.get('prob_up_pct', 0)}%).",
            })

        def _geom_ok(side: str, entry: float, sl: float, tgt: float) -> bool:
            if min(entry, sl, tgt) <= 0:
                return False
            return (sl < entry < tgt) if side == "BUY" else (tgt < entry < sl)

        for pair in pair_signals:
            pid = str(pair.get("pair_id", "")).upper()
            p_sig_date = str(pair.get("signal_date") or latest_signal_date)
            z_val = float(pair.get("zscore", 0.0))
            beta_val = float(pair.get("beta", 1.0))
            hl_val = float(pair.get("half_life_days", 12.0))
            leg1 = pair.get("leg1") or {}
            leg2 = pair.get("leg2") or {}
            sym1 = str(leg1.get("symbol", "")).strip().upper()
            sym2 = str(leg2.get("symbol", "")).strip().upper()
            side1 = str(leg1.get("side", leg1.get("action", ""))).strip().upper()
            side2 = str(leg2.get("side", leg2.get("action", ""))).strip().upper()
            e1, sl1, t1 = float(leg1.get("entry_price", 0.0) or 0.0), float(leg1.get("sl_price", 0.0) or 0.0), float(leg1.get("target_price", 0.0) or 0.0)
            e2, sl2, t2 = float(leg2.get("entry_price", 0.0) or 0.0), float(leg2.get("sl_price", 0.0) or 0.0), float(leg2.get("target_price", 0.0) or 0.0)
            if not (pid and sym1 and sym2 and sym1 != sym2 and {side1, side2} == {"BUY", "SELL"} and _geom_ok(side1, e1, sl1, t1) and _geom_ok(side2, e2, sl2, t2)):
                logger.warning(f"Skipping invalid/incomplete pair {pid} in sync_home_analysis_to_mongo.")
                continue
            valid_pairs.append(pair)
            for leg_num, leg in ((1, leg1), (2, leg2)):
                sym = str(leg.get("symbol", "")).strip().upper()
                side = str(leg.get("side", leg.get("action", "BUY"))).strip().upper()
                entry_px = round(float(leg.get("entry_price", 0.0)), 2)
                sl_px = round(float(leg.get("sl_price", 0.0)), 2)
                target_px = round(float(leg.get("target_price", 0.0)), 2)
                rps = round(float(leg.get("risk_per_share", max(0.01, abs(entry_px - sl_px)))), 2)
                combined_trades.append({
                    "symbol": sym,
                    "name": f"{sym} ({pid})",
                    "sector": str(pair.get("sector", "Pairs")),
                    "strategy": "Pair Trading",
                    "setup_subclass": f"Pair S1 {pair.get('direction', '')} (Z={z_val:+.2f})",
                    "setup_num": 1,
                    "action": side,
                    "pair_id": pid,
                    "leg_num": leg_num,
                    "zscore": z_val,
                    "beta": beta_val,
                    "entry_price": entry_px,
                    "sl_price": sl_px,
                    "target_price": target_px,
                    "risk_per_share": rps,
                    "predicted_r": round(abs(target_px - entry_px) / max(0.01, rps), 2),
                    "signal_date": p_sig_date,
                    "execution_date": exec_date,
                    "date": exec_date,
                    "outcome": "ARMED",
                    "is_latest": True,
                    "rationale": f"Pair S1 ({pid}, Z={z_val:+.2f}, β={beta_val:.2f}, HL={hl_val:.1f}d) {side} leg for {exec_date}.",
                })
                audit_records.append({
                    "symbol": sym,
                    "pair_id": pid,
                    "leg_num": leg_num,
                    "strategy": "Pair Trading",
                    "model_name": "Pair Trading S1 (90D OLS)",
                    "action": side,
                    "sector": str(pair.get("sector", "Pairs")),
                    "signal_date": p_sig_date,
                    "execution_date": exec_date,
                    "entry_price": entry_px,
                    "sl_price": sl_px,
                    "target_price": target_px,
                    "risk_per_share": rps,
                    "quantity": 0,
                    "investment_amount": 0.0,
                    "ml_prob": None,
                    "lgbm_prob": None,
                    "xgb_prob": None,
                    "optimal_threshold": None,
                    "zscore": round(z_val, 3),
                    "ml_decision": "TAKE",
                    "selection_stage": "SELECTED",
                    "allocation_status": "PENDING_ALLOCATION",
                    "selection_reason": f"Selected Pair S1 ({pid}, |Z|={abs(z_val):.2f} >= 2.0, HL={hl_val:.1f}d).",
                })

        for r in rsi_all_candidates:
            sym_r = str(r.get("symbol", "")).strip().upper()
            entry_px = round(float(r.get("entry_price", 0.0) or 0.0), 2)
            sl_px = round(float(r.get("sl_price", 0.0) or 0.0), 2)
            target_px = round(float(r.get("target_price", 0.0) or 0.0), 2)
            if not sym_r or entry_px <= 0 or sl_px <= 0 or target_px <= 0 or not (sl_px < entry_px < target_px):
                continue
            rps = round(float(r.get("risk_per_share", max(0.01, entry_px - sl_px))), 2)
            ml_prob = round(float(r.get("ml_prob", 0.0) or 0.0), 4)
            lgbm_prob = round(float(r.get("lgbm_prob", 0.0) or 0.0), 4)
            xgb_prob = round(float(r.get("xgb_prob", 0.0) or 0.0), 4)
            opt_th = round(float(r.get("optimal_threshold", 0.67) or 0.67), 2)
            is_take = str(r.get("ml_decision", "TAKE" if r.get("selected", True) else "SKIP")).upper() == "TAKE"
            sig_dt_r = str(r.get("signal_date") or r.get("date") or latest_signal_date)

            audit_records.append({
                "symbol": sym_r,
                "pair_id": None,
                "leg_num": None,
                "strategy": "RSI Strategy",
                "model_name": "RSI LightGBM + XGBoost (50/50)",
                "action": "BUY",
                "sector": str(r.get("sector", "General")),
                "signal_date": sig_dt_r,
                "execution_date": exec_date,
                "entry_price": entry_px,
                "sl_price": sl_px,
                "target_price": target_px,
                "risk_per_share": rps,
                "quantity": 0,
                "investment_amount": 0.0,
                "ml_prob": ml_prob,
                "lgbm_prob": lgbm_prob,
                "xgb_prob": xgb_prob,
                "optimal_threshold": opt_th,
                "rsi_2": round(float(r.get("rsi_2", 0.0) or 0.0), 2),
                "ml_decision": "TAKE" if is_take else "SKIP",
                "selection_stage": "SELECTED" if is_take else "NOT_SELECTED",
                "allocation_status": "PENDING_ALLOCATION" if is_take else "SKIPPED_ML_GATE",
                "selection_reason": str(
                    r.get("selection_reason")
                    or (
                        f"Selected by RSI ML Ensemble (prob {ml_prob:.4f} >= {opt_th:.2f})"
                        if is_take
                        else f"Not Selected by ML Gate (prob {ml_prob:.4f} < {opt_th:.2f})"
                    )
                ),
            })
            if is_take:
                valid_rsi_signals.append(r)
                combined_trades.append({
                    "symbol": sym_r,
                    "name": sym_r,
                    "sector": str(r.get("sector", "General")),
                    "strategy": "RSI Strategy",
                    "strategy_id": "RSI_STRATEGY",
                    "setup_subclass": f"Dip Ladder RSI-2 (prob {ml_prob*100:.1f}%)",
                    "setup_num": 1,
                    "action": "BUY",
                    "entry_price": entry_px,
                    "sl_price": sl_px,
                    "target_price": target_px,
                    "target_1_2": round(float(r.get("target_1_2", target_px) or target_px), 2),
                    "risk_per_share": rps,
                    "loss_pct": float(r.get("loss_pct", 0.0)),
                    "profit_pct": float(r.get("profit_pct", 0.0)),
                    "predicted_r": float(r.get("predicted_r", 0.75)),
                    "ml_confidence": ml_prob,
                    "ml_prob": ml_prob,
                    "lgbm_prob": lgbm_prob,
                    "xgb_prob": xgb_prob,
                    "optimal_threshold": opt_th,
                    "rsi": float(r.get("rsi_2", 0.0) or 0.0),
                    "atr": float(r.get("atr_14", 0.0) or 0.0),
                    "signal_date": sig_dt_r,
                    "execution_date": exec_date,
                    "date": exec_date,
                    "outcome": "ARMED",
                    "is_latest": True,
                    "rationale": f"RSI Strategy ML BUY (RSI2={r.get('rsi_2', '--')}, prob={ml_prob*100:.1f}% >= {opt_th*100:.0f}%) for {exec_date}.",
                })

        # Persist locally using filtered valid signals only
        kolkata_tz = pytz.timezone("Asia/Kolkata")
        now_ist = datetime.now(kolkata_tz).isoformat()
        today_ist_str = get_ist_today().strftime("%Y-%m-%d")
        daily_analysis_file = PROJECT_ROOT / "data_store" / "daily_analysis.json"
        json_manager.write_json_file(daily_analysis_file, {
            "status": "COMPLETED",
            "signal_date": latest_signal_date,
            "market_session_date": exec_date,
            "execution_date": exec_date,
            "generated_at": now_ist,
            "global_count": len(valid_up_signals),
            "pair_count": len(valid_pairs),
            "rsi_count": len(valid_rsi_signals),
            "rsi_rejected_count": len(rsi_rejected_signals),
            "total_legs": len(combined_trades),
            "global_signals": valid_up_signals,
            "pair_signals": valid_pairs,
            "rsi_signals": valid_rsi_signals,
            "rsi_rejected_signals": rsi_rejected_signals,
            "finalized_trades": combined_trades,
        })

        db_pre = self.get_db()
        if db_pre is not None:
            try:
                db_pre["signals_watchlist"].update_many(
                    {"status": "ARMED", "valid_for_date": exec_date},
                    {"$set": {"status": "SUPERSEDED", "superseded_at": now_ist}},
                )
                db_pre["signals_watchlist"].update_many(
                    {"status": "ARMED", "valid_for_date": {"$lt": today_ist_str}},
                    {"$set": {"status": "EXPIRED", "expired_at": now_ist}},
                )
                # Replace auto-staged unexecuted orders for this exec_date so re-runs never duplicate stocks
                db_pre["staged_orders"].update_many(
                    {
                        "status": {"$in": ["STAGED_OFFMARKET", "AMO"]},
                        "execution_date": exec_date,
                        "is_liquidation_order": {"$ne": True},
                    },
                    {"$set": {"status": "SUPERSEDED", "superseded_at": now_ist}},
                )
            except Exception as sup_err:
                logger.debug(f"Could not supersede/expire prior signals for {exec_date}: {sup_err}")

        signals_sync_res = (
            self.sync_trades(combined_trades, session_date=exec_date)
            if combined_trades
            else {"status": "SUCCESS", "synced_count": 0, "message": "0 directional/pair/RSI trades active."}
        )

        # Store structured Home snapshot in daily_analysis_signals & full candidate audit in daily_orders_audit
        db = self.get_db()
        snapshot_saved = False
        if db is not None:
            try:
                snap_col = db["daily_analysis_signals"]
                snap_payload = {
                    "signal_date": latest_signal_date,
                    "execution_date": exec_date,
                    "valid_for_date": exec_date,
                    "synced_at": now_ist,
                    "global_count": len(valid_up_signals),
                    "pair_count": len(valid_pairs),
                    "rsi_count": len(valid_rsi_signals),
                    "rsi_rejected_count": len(rsi_rejected_signals),
                    "total_legs": len(combined_trades),
                    "global_signals": valid_up_signals,
                    "pair_signals": valid_pairs,
                    "rsi_signals": valid_rsi_signals,
                    "rsi_rejected_signals": rsi_rejected_signals,
                    "status": "READY",
                }
                snap_col.update_one({"_id": f"HOME_{exec_date}"}, {"$set": snap_payload}, upsert=True)
                snap_col.update_one({"_id": "LATEST_HOME_SIGNALS"}, {"$set": snap_payload}, upsert=True)
                snapshot_saved = True
            except Exception as snap_err:
                logger.warning(f"Could not write daily_analysis_signals snapshot to MongoDB: {snap_err}")

            try:
                audit_summary = self._summarize_audit_records(audit_records)
                db["daily_orders_audit"].update_one(
                    {"_id": f"AUDIT_{exec_date}"},
                    {"$set": {
                        "_id": f"AUDIT_{exec_date}",
                        "execution_date": exec_date,
                        "signal_date": latest_signal_date,
                        "updated_at": now_ist,
                        "summary": audit_summary,
                        "records": audit_records,
                    }},
                    upsert=True,
                )
            except Exception as aud_err:
                logger.warning(f"Could not write daily_orders_audit to MongoDB: {aud_err}")

        sync_status = signals_sync_res.get("status", "OFFLINE_FALLBACK")
        if db is None:
            sync_status = "OFFLINE_FALLBACK"

        return {
            "status": sync_status,
            "execution_date": exec_date,
            "signal_date": latest_signal_date,
            "global_count": len(valid_up_signals),
            "pair_count": len(valid_pairs),
            "rsi_count": len(valid_rsi_signals),
            "rsi_rejected_count": len(rsi_rejected_signals),
            "audit_records_count": len(audit_records),
            "synced_count": int(signals_sync_res.get("synced_count", 0) or 0),
            "snapshot_saved": snapshot_saved,
            "message": (
                f"Synced {len(valid_up_signals)} Global BUY + {len(valid_pairs)} Pair S1 + {len(valid_rsi_signals)} RSI setups to MongoDB for execution date {exec_date}."
                if snapshot_saved
                else f"Saved local Home snapshot for {exec_date}; MongoDB sync returned {sync_status}: {signals_sync_res.get('message', '')}"
            ),
        }

    @staticmethod
    def _summarize_audit_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregates selected vs not-selected counts overall and per strategy."""
        by_strategy: Dict[str, Dict[str, int]] = {
            "Global Strategy": {"selected": 0, "not_selected": 0, "total": 0},
            "Pair Trading": {"selected": 0, "not_selected": 0, "total": 0},
            "RSI Strategy": {"selected": 0, "not_selected": 0, "total": 0},
        }
        selected_cnt = 0
        not_selected_cnt = 0
        for rec in records:
            strat = str(rec.get("strategy") or "Global Strategy")
            if strat not in by_strategy:
                by_strategy[strat] = {"selected": 0, "not_selected": 0, "total": 0}
            stage = str(rec.get("selection_stage") or "SELECTED").upper()
            by_strategy[strat]["total"] += 1
            if stage == "SELECTED":
                selected_cnt += 1
                by_strategy[strat]["selected"] += 1
            else:
                not_selected_cnt += 1
                by_strategy[strat]["not_selected"] += 1
        return {
            "total_candidates": len(records),
            "selected_count": selected_cnt,
            "not_selected_count": not_selected_cnt,
            "by_strategy": by_strategy,
        }

    def update_daily_audit_allocation(
        self,
        execution_date: str,
        confirmed_orders: List[Dict[str, Any]],
        skipped_orders: List[Dict[str, Any]],
    ) -> None:
        """
        Reconciles `daily_orders_audit` after `risk_calculator` applies portfolio caps & atomic sizing,
        updating `selection_stage` (SELECTED vs NOT_SELECTED), `quantity`, `investment_amount`, and reasons.
        """
        exec_dt = str(execution_date or "").strip()[:10]
        if not exec_dt:
            return
        db = self.get_db()
        if db is None:
            return
        try:
            col = db["daily_orders_audit"]
            doc_id = f"AUDIT_{exec_dt}"
            existing = col.find_one({"_id": doc_id})
            records: List[Dict[str, Any]] = list(existing.get("records") or []) if isinstance(existing, dict) else []

            def _key(item: Dict[str, Any]) -> tuple:
                return (
                    str(item.get("strategy") or "").strip().lower(),
                    str(item.get("symbol") or "").strip().upper(),
                    str(item.get("pair_id") or "").strip().upper(),
                )

            conf_map = {_key(o): o for o in confirmed_orders if o.get("symbol")}
            skip_map = {_key(o): o for o in skipped_orders if o.get("symbol")}
            skipped_pairs = {
                str(o.get("pair_id") or "").strip().upper(): o
                for o in skipped_orders if o.get("pair_id")
            }

            updated_keys: set = set()
            for rec in records:
                k = _key(rec)
                rec_pid = str(rec.get("pair_id") or "").strip().upper()
                if k in conf_map:
                    o = conf_map[k]
                    rec["quantity"] = int(o.get("quantity", 0) or 0)
                    rec["investment_amount"] = round(float(o.get("investment_amount", 0.0) or 0.0), 2)
                    rec["selection_stage"] = "SELECTED"
                    rec["allocation_status"] = str(o.get("allocation_status", "CONFIRMED"))
                    rec["selection_reason"] = str(o.get("reason") or rec.get("selection_reason") or "Confirmed in execution plan.")
                    updated_keys.add(k)
                elif k in skip_map:
                    o = skip_map[k]
                    rec["quantity"] = int(o.get("quantity", 0) or 0)
                    rec["investment_amount"] = round(float(o.get("investment_amount", 0.0) or 0.0), 2)
                    rec["selection_stage"] = "NOT_SELECTED"
                    rec["allocation_status"] = str(o.get("allocation_status", "SKIPPED"))
                    rec["selection_reason"] = str(o.get("reason") or rec.get("selection_reason") or "Skipped during allocation.")
                    updated_keys.add(k)
                elif rec_pid and rec_pid in skipped_pairs:
                    po = skipped_pairs[rec_pid]
                    rec["quantity"] = 0
                    rec["investment_amount"] = 0.0
                    rec["selection_stage"] = "NOT_SELECTED"
                    rec["allocation_status"] = str(po.get("allocation_status", "SKIPPED_PAIR_INCOMPLETE"))
                    rec["selection_reason"] = str(po.get("reason") or f"Pair {rec_pid} skipped atomically.")
                    updated_keys.add(k)
                elif str(rec.get("allocation_status", "")).upper() == "PENDING_ALLOCATION":
                    rec["quantity"] = 0
                    rec["investment_amount"] = 0.0
                    rec["selection_stage"] = "NOT_SELECTED"
                    rec["allocation_status"] = "SKIPPED_ALREADY_IN_PORTFOLIO"
                    rec["selection_reason"] = "Already active/open in MegaBull portfolio or filtered before allocation."
                    updated_keys.add(k)

            # Ensure any candidate present in allocation plan but absent in initial audit doc is also appended
            for is_conf, mapping in ((True, conf_map), (False, skip_map)):
                for k, o in mapping.items():
                    if k in updated_keys:
                        continue
                    strat = str(o.get("strategy") or "Global Strategy")
                    records.append({
                        "symbol": str(o.get("symbol", "")).strip().upper(),
                        "pair_id": o.get("pair_id"),
                        "leg_num": o.get("leg_num"),
                        "strategy": strat,
                        "model_name": (
                            "RSI LightGBM + XGBoost (50/50)" if "rsi" in strat.lower()
                            else ("Pair Trading S1 (90D OLS)" if "pair" in strat.lower() else "Global XGB-Top80 V4")
                        ),
                        "action": str(o.get("action", "BUY")).upper(),
                        "sector": str(o.get("sector", "General")),
                        "signal_date": str(existing.get("signal_date", "") if isinstance(existing, dict) else ""),
                        "execution_date": exec_dt,
                        "entry_price": round(float(o.get("entry_price", 0.0) or 0.0), 2),
                        "sl_price": round(float(o.get("sl_price", 0.0) or 0.0), 2),
                        "target_price": round(float(o.get("target_price", 0.0) or 0.0), 2),
                        "risk_per_share": round(float(o.get("sl_rupee_per_share", 0.0) or 0.0), 2),
                        "quantity": int(o.get("quantity", 0) or 0),
                        "investment_amount": round(float(o.get("investment_amount", 0.0) or 0.0), 2),
                        "ml_prob": None,
                        "lgbm_prob": None,
                        "xgb_prob": None,
                        "optimal_threshold": None,
                        "ml_decision": "TAKE",
                        "selection_stage": "SELECTED" if is_conf else "NOT_SELECTED",
                        "allocation_status": str(o.get("allocation_status", "CONFIRMED" if is_conf else "SKIPPED")),
                        "selection_reason": str(o.get("reason") or ""),
                    })

            kolkata_tz = pytz.timezone("Asia/Kolkata")
            now_ist = datetime.now(kolkata_tz).isoformat()
            col.update_one(
                {"_id": doc_id},
                {"$set": {
                    "_id": doc_id,
                    "execution_date": exec_dt,
                    "signal_date": str(existing.get("signal_date", exec_dt) if isinstance(existing, dict) else exec_dt),
                    "updated_at": now_ist,
                    "summary": self._summarize_audit_records(records),
                    "records": records,
                }},
                upsert=True,
            )
        except Exception as exc:
            logger.debug(f"Could not update daily_orders_audit for {exec_dt}: {exc}")

    def sync_from_json_file(self, json_path: Optional[Path] = None) -> Dict[str, Any]:
        """Reads trades from daily_analysis.json and syncs them to MongoDB."""
        import json
        if json_path is None:
            json_path = PROJECT_ROOT / "data_store" / "daily_analysis.json"

        if not json_path.exists():
            return {"status": "ERROR", "message": f"File not found: {json_path}", "synced_count": 0}

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            trades = data.get("finalized_trades", [])
            session_date = data.get("market_session_date", "")
            return self.sync_trades(trades, session_date=session_date)
        except Exception as e:
            return {"status": "ERROR", "message": f"Failed reading {json_path}: {e}", "synced_count": 0}


if __name__ == "__main__":
    syncer = MongoSyncer()
    print("Testing MongoDB connection...")
    info = syncer.test_connection()
    print("Connection info:", info)
    print("Syncing existing daily_analysis.json...")
    res = syncer.sync_from_json_file()
    print("Sync result:", res)
