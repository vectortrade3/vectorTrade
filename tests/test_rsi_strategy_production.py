"""
End-to-End Verification Tests for Live RSI Strategy Promotion,
3-Strategy MongoDB Audit Tracking (`daily_orders_audit`), and `/previous-orders`.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from offline.mongo_syncer import MongoSyncer
from offline.rsi_live_service import run_rsi_live_inference
from online.app import app
from online.config import settings
from online.db import db_manager
from online.services.orders_service import orders_service
from strategies.manager import StrategyManager


class _InMemoryCollection:
    def __init__(self):
        self.docs = {}

    def _matches(self, doc, filt):
        if not filt:
            return True
        for k, v in filt.items():
            if k == "$or":
                if not any(self._matches(doc, sub) for sub in v):
                    return False
                continue
            if k == "$and":
                if not all(self._matches(doc, sub) for sub in v):
                    return False
                continue
            val = doc.get(k)
            if isinstance(v, dict):
                if "$in" in v and val not in v["$in"]:
                    return False
                if "$lt" in v and not (val is not None and val < v["$lt"]):
                    return False
                if "$ne" in v and val == v["$ne"]:
                    return False
            elif val != v:
                return False
        return True

    def create_index(self, *args, **kwargs):
        return None

    def find_one(self, filt=None, projection=None):
        for doc in self.docs.values():
            if self._matches(doc, filt or {}):
                return dict(doc)
        return None

    def find(self, filt=None, projection=None):
        res = [dict(d) for d in self.docs.values() if self._matches(d, filt or {})]
        return _Cursor(res)

    def count_documents(self, filt=None):
        return len(self.find(filt)._items)

    def update_one(self, filt, update, upsert=False):
        existing_id = None
        for _id, doc in self.docs.items():
            if self._matches(doc, filt):
                existing_id = _id
                break
        if existing_id is None and upsert:
            new_doc = dict(filt)
            if "$set" in update:
                new_doc.update(update["$set"])
            doc_id = new_doc.get("_id", f"auto_{len(self.docs)+1}")
            new_doc["_id"] = doc_id
            self.docs[doc_id] = new_doc
        elif existing_id is not None and "$set" in update:
            self.docs[existing_id].update(update["$set"])

    def update_many(self, filt, update):
        for doc in self.docs.values():
            if self._matches(doc, filt) and "$set" in update:
                doc.update(update["$set"])

    def delete_many(self, filt):
        to_del = [k for k, d in self.docs.items() if self._matches(d, filt)]
        for k in to_del:
            del self.docs[k]

    def bulk_write(self, ops, ordered=False):
        class _Res:
            upserted_count = 0
            upserted_ids = {}
            modified_count = 0
        res = _Res()
        for op in ops:
            filt = getattr(op, "_filter", {})
            doc = getattr(op, "_doc", {})
            if "$set" in doc:
                self.update_one(filt, doc, upsert=True)
                res.modified_count += 1
        return res


class _Cursor:
    def __init__(self, items):
        self._items = list(items)

    def sort(self, key, direction=1):
        self._items.sort(key=lambda x: str(x.get(key, "")), reverse=(direction < 0))
        return self

    def limit(self, n):
        self._items = self._items[:n]
        return self

    def __iter__(self):
        return iter(self._items)


class _InMemoryMongoDB:
    def __init__(self):
        self._cols = {}

    def __getitem__(self, name):
        if name not in self._cols:
            self._cols[name] = _InMemoryCollection()
        return self._cols[name]

    def command(self, name):
        return {"ok": 1}


def _make_synthetic_stock_csv(path: Path, trigger: bool = True, signal_date: str = "2026-12-23"):
    n = 260
    dates = pd.bdate_range(end=signal_date, periods=n)
    close = np.linspace(100.0, 200.0, n)
    if trigger:
        # Sharp 2-day pullback above SMA(200) -> RSI(2) drops < 10
        close[-2] = 192.0
        close[-1] = 180.0
    else:
        # Overbought rally -> RSI(2) > 90 -> does NOT trigger
        close[-2] = 205.0
        close[-1] = 212.0

    open_px = close * 1.005
    high_px = close * 1.02
    low_px = close * 0.98
    vol = np.full(n, 500000.0)
    vol[-1] = 750000.0

    df = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Open": np.round(open_px, 2),
        "High": np.round(high_px, 2),
        "Low": np.round(low_px, 2),
        "Close": np.round(close, 2),
        "Volume": vol,
        "Sector": "Financial Services",
    })
    df.to_csv(path, index=False)


def test_rsi_strategy_registered_and_enabled():
    StrategyManager.initialize(force_reload=True)
    assert StrategyManager.is_strategy_enabled("rsi_strategy")
    assert StrategyManager.is_strategy_enabled("RSI Strategy")
    assert orders_service._normalize_strategy_name("RSI Strategy") == "RSI Strategy"
    assert orders_service._normalize_strategy_name("RSI_STRATEGY") == "RSI Strategy"
    assert orders_service._normalize_strategy_name("PAIR_TRADING") == "Pair Trading"
    assert orders_service._normalize_strategy_name("GLOBAL_FORECAST") == "Global Strategy"


def test_rsi_live_inference_and_mongo_audit_selected_vs_not_selected():
    tmp_dir = Path(tempfile.mkdtemp(prefix="rsi_prod_test_"))
    fake_db = _InMemoryMongoDB()
    try:
        _make_synthetic_stock_csv(tmp_dir / "HDFCBANK_data.csv", trigger=True, signal_date="2026-12-23")
        _make_synthetic_stock_csv(tmp_dir / "TCS_data.csv", trigger=True, signal_date="2026-12-23")
        _make_synthetic_stock_csv(tmp_dir / "INFY_data.csv", trigger=False, signal_date="2026-12-23")

        res = run_rsi_live_inference(raw_dir=tmp_dir, save_features_csv=False)
        assert res["status"] == "SUCCESS"
        assert res["evaluated_stocks"] == 3
        assert res["triggered_count"] == 2
        assert len(res["all_candidates"]) == 2
        for cand in res["all_candidates"]:
            assert cand["sl_price"] < cand["entry_price"] < cand["target_price"]
            assert 0.0 <= cand["ml_prob"] <= 1.0
            assert cand["ml_decision"] in ("TAKE", "SKIP")

        # Force deterministic mix of TAKE and SKIP in MongoSyncer test
        cand_take = dict(res["all_candidates"][0], symbol="HDFCBANK", ml_prob=0.81, ml_prob_pct=81.0, ml_decision="TAKE", selected=True)
        cand_skip = dict(res["all_candidates"][1], symbol="TCS", ml_prob=0.52, ml_prob_pct=52.0, ml_decision="SKIP", selected=False)
        rsi_payload = {
            **res,
            "up_signals": [cand_take],
            "take_signals": [cand_take],
            "rejected_signals": [cand_skip],
            "all_candidates": [cand_take, cand_skip],
        }
        global_payload = {
            "signal_date": "2026-12-23",
            "up_signals": [{
                "symbol": "RELIANCE",
                "date": "2026-12-23",
                "pred_entry_price": 1300.0,
                "pred_sl_price": 1270.0,
                "pred_target_price": 1360.0,
                "risk_per_share": 30.0,
                "pred_sl_pct": 2.31,
                "pred_gain_pct": 4.62,
                "rr_ratio": 2.0,
                "prob_up": 0.72,
                "prob_up_pct": 72.0,
                "consensus_pct": 72.0,
            }],
        }
        pair_payload = {
            "signal_date": "2026-12-23",
            "pair_signals": [{
                "pair_id": "SBIN-AXISBANK",
                "sector": "Banking",
                "signal_date": "2026-12-23",
                "direction": "SHORT_Y_LONG_X",
                "zscore": 2.35,
                "beta": 0.91,
                "half_life_days": 9.5,
                "leg1": {"symbol": "SBIN", "side": "SELL", "entry_price": 800.0, "sl_price": 825.0, "target_price": 750.0, "risk_per_share": 25.0},
                "leg2": {"symbol": "AXISBANK", "side": "BUY", "entry_price": 1150.0, "sl_price": 1115.0, "target_price": 1220.0, "risk_per_share": 35.0},
            }],
        }

        syncer = MongoSyncer(uri="mongodb://unused")
        with patch.object(syncer, "get_db", return_value=fake_db):
            sync_out = syncer.sync_home_analysis_to_mongo(
                global_payload=global_payload,
                pair_payload=pair_payload,
                execution_date="2026-12-24",
                rsi_payload=rsi_payload,
            )
            assert sync_out["global_count"] == 1
            assert sync_out["pair_count"] == 1
            assert sync_out["rsi_count"] == 1
            assert sync_out["audit_records_count"] == 5

            # Reconcile budget allocation: confirm HDFCBANK + Pair SBIN/AXISBANK; reject RELIANCE on budget
            syncer.update_daily_audit_allocation(
                execution_date="2026-12-24",
                confirmed_orders=[
                    {
                        "symbol": "HDFCBANK",
                        "strategy": "RSI Strategy",
                        "action": "BUY",
                        "quantity": 5,
                        "investment_amount": 900.0,
                        "allocation_status": "CONFIRMED",
                        "reason": "Confirmed in budget",
                    },
                    {
                        "symbol": "SBIN",
                        "pair_id": "SBIN-AXISBANK",
                        "leg_num": 1,
                        "strategy": "Pair Trading",
                        "action": "SELL",
                        "quantity": 10,
                        "investment_amount": 8000.0,
                        "allocation_status": "CONFIRMED",
                        "reason": "Confirmed Pair leg",
                    },
                    {
                        "symbol": "AXISBANK",
                        "pair_id": "SBIN-AXISBANK",
                        "leg_num": 2,
                        "strategy": "Pair Trading",
                        "action": "BUY",
                        "quantity": 8,
                        "investment_amount": 9200.0,
                        "allocation_status": "CONFIRMED",
                        "reason": "Confirmed Pair leg",
                    },
                ],
                skipped_orders=[{
                    "symbol": "RELIANCE",
                    "strategy": "Global Strategy",
                    "action": "BUY",
                    "quantity": 7,
                    "investment_amount": 9100.0,
                    "allocation_status": "SKIPPED_INSUFFICIENT_BUDGET",
                    "reason": "Insufficient remaining capital",
                }],
            )

        db_manager.set_mock_db(fake_db)
        try:
            prev = orders_service.get_previous_orders_by_date("2026-12-24")
            assert prev["status"] == "SUCCESS"
            assert prev["source_mode"] == "AUDIT_COLLECTION"
            assert prev["summary"]["total_candidates"] == 5
            assert prev["summary"]["selected_count"] == 3  # HDFCBANK + SBIN + AXISBANK
            assert prev["summary"]["not_selected_count"] == 2  # TCS (ML Skip) + RELIANCE (Budget Skip)
            by_s = prev["summary"]["by_strategy"]
            assert by_s["RSI Strategy"]["selected"] == 1
            assert by_s["RSI Strategy"]["not_selected"] == 1
            assert by_s["Global Strategy"]["not_selected"] == 1
            assert by_s["Pair Trading"]["selected"] == 2
        finally:
            db_manager.reset_client()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_online_pages_strategies_rsi_and_previous_orders():
    fake_db = _InMemoryMongoDB()
    fake_db["daily_orders_audit"].update_one(
        {"_id": "AUDIT_2026-12-24"},
        {"$set": {
            "_id": "AUDIT_2026-12-24",
            "execution_date": "2026-12-24",
            "signal_date": "2026-12-23",
            "summary": {
                "total_candidates": 2,
                "selected_count": 1,
                "not_selected_count": 1,
                "by_strategy": {
                    "Global Strategy": {"selected": 0, "not_selected": 0, "total": 0},
                    "Pair Trading": {"selected": 0, "not_selected": 0, "total": 0},
                    "RSI Strategy": {"selected": 1, "not_selected": 1, "total": 2},
                },
            },
            "records": [
                {
                    "symbol": "HDFCBANK",
                    "strategy": "RSI Strategy",
                    "model_name": "RSI LightGBM + XGBoost (50/50)",
                    "action": "BUY",
                    "signal_date": "2026-12-23",
                    "execution_date": "2026-12-24",
                    "entry_price": 1750.0,
                    "sl_price": 1700.0,
                    "target_price": 1787.5,
                    "quantity": 5,
                    "ml_prob": 0.78,
                    "selection_stage": "SELECTED",
                    "selection_reason": "Selected by RSI ML Ensemble",
                },
                {
                    "symbol": "TCS",
                    "strategy": "RSI Strategy",
                    "model_name": "RSI LightGBM + XGBoost (50/50)",
                    "action": "BUY",
                    "signal_date": "2026-12-23",
                    "execution_date": "2026-12-24",
                    "entry_price": 4100.0,
                    "sl_price": 4000.0,
                    "target_price": 4175.0,
                    "quantity": 0,
                    "ml_prob": 0.54,
                    "selection_stage": "NOT_SELECTED",
                    "selection_reason": "Not Selected by ML Gate",
                },
            ],
        }},
        upsert=True,
    )
    db_manager.set_mock_db(fake_db)
    try:
        with TestClient(app) as client:
            client.post(
                "/login",
                data={"username": settings.auth_username, "password": settings.auth_password},
                follow_redirects=False,
            )

            for path in ("/", "/strategies", "/strategies/rsi", "/strategy/rsi", "/previous-orders?date=2026-12-24"):
                resp = client.get(path)
                assert resp.status_code == 200, f"{path} returned {resp.status_code}"

            r_home = client.get("/")
            assert "RSI Strategy" in r_home.text
            assert "/previous-orders" in r_home.text

            r_strats = client.get("/strategies")
            assert "Global Strategy" in r_strats.text
            assert "Pair Trading" in r_strats.text
            assert "RSI Strategy" in r_strats.text
            assert "3 Configured Engines" in r_strats.text

            r_rsi = client.get("/strategies/rsi")
            comp = json.loads(Path("strategies/dip_ladder_rsi2/results/comparison_1y.json").read_text(encoding="utf-8"))
            assert str(comp["summary_with_ml"]["total_net_return_pct"]) in r_rsi.text
            assert str(comp["summary_with_ml"]["win_rate_pct"]) in r_rsi.text

            r_prev = client.get("/previous-orders?date=2026-12-24")
            assert "prevOrderDateInput" in r_prev.text
            assert "HDFCBANK" in r_prev.text
            assert "TCS" in r_prev.text

            r_api = client.get("/api/previous-orders?date=2026-12-24")
            assert r_api.status_code == 200
            payload = r_api.json()
            assert payload["summary"]["selected_count"] == 1
            assert payload["summary"]["not_selected_count"] == 1
    finally:
        db_manager.reset_client()
