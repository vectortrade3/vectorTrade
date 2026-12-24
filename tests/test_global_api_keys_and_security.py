"""
Verification Tests for:
1. Server-wide Credential Enforcement & Security Headers Middleware
2. Admin (`root` only) Encrypted Secret API Key Generation, Listing & Revocation
3. Single-Stock Global Strategy ML Endpoint (`/strategies/api/global/{stockname}`)
4. Strict Token Scoping (secret key rejected on all non-global-API routes)
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from online.app import app
from online.config import settings
from online.db import db_manager
from online.services.security_service import security_service


class _MemCol:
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

    def find_one(self, filt=None, projection=None):
        for d in self.docs.values():
            if self._matches(d, filt or {}):
                return dict(d)
        return None

    def find(self, filt=None, projection=None):
        return [dict(d) for d in self.docs.values() if self._matches(d, filt or {})]

    def count_documents(self, filt=None):
        return len(self.find(filt))

    def update_one(self, filt, update, upsert=False):
        class _Res:
            matched_count = 0

        res = _Res()
        for k, d in self.docs.items():
            if self._matches(d, filt):
                if "$set" in update:
                    d.update(update["$set"])
                if "$inc" in update:
                    for ik, iv in update["$inc"].items():
                        d[ik] = int(d.get(ik, 0) or 0) + int(iv)
                res.matched_count = 1
                return res
        if upsert:
            nd = dict(filt)
            if "$set" in update:
                nd.update(update["$set"])
            doc_id = nd.get("_id", f"id_{len(self.docs)+1}")
            nd["_id"] = doc_id
            self.docs[doc_id] = nd
        return res

    def delete_many(self, filt):
        for k in [k for k, d in self.docs.items() if self._matches(d, filt)]:
            del self.docs[k]


class _MemDB:
    def __init__(self):
        self.cols = {}

    def __getitem__(self, name):
        if name not in self.cols:
            self.cols[name] = _MemCol()
        return self.cols[name]

    def command(self, name):
        return {"ok": 1}


def test_strict_auth_and_global_api_key_lifecycle():
    mem_db = _MemDB()
    tmp_dir = Path(tempfile.mkdtemp(prefix="vt_global_api_"))
    try:
        # Prepare a valid 120-bar RELIANCE CSV in tmp_dir
        dates = pd.bdate_range(end="2026-12-23", periods=150)
        close = np.linspace(1200.0, 1320.0, 150)
        pd.DataFrame({
            "Date": dates.strftime("%Y-%m-%d"),
            "Open": close * 0.998,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(150, 1200000.0),
            "Sector": "Energy",
        }).to_csv(tmp_dir / "RELIANCE_data.csv", index=False)

        security_service.invalidate_cache()
        db_manager.set_mock_db(mem_db)

        with TestClient(app, follow_redirects=False) as anon:
            # 1. Public health check remains 200
            r_h = anon.get("/api/health")
            assert r_h.status_code == 200
            assert r_h.headers.get("x-content-type-options") == "nosniff"
            assert r_h.headers.get("x-frame-options") == "DENY"

            # 2. All internal pages & APIs deny unauthenticated callers
            assert anon.get("/").status_code == 303
            assert anon.get("/strategies").status_code == 303
            assert anon.get("/api/stats").status_code == 401
            assert anon.get("/api/orders").status_code == 401
            assert anon.get("/api/admin/api-keys").status_code == 401
            r_no_key = anon.get("/strategies/api/global/RELIANCE")
            assert r_no_key.status_code == 401
            assert r_no_key.content == b""
            assert r_no_key.text == ""
            r_bad_key = anon.get(
                "/strategies/api/global/RELIANCE",
                headers={"Authorization": "Bearer vt_glb_invalid_token_123456"},
            )
            assert r_bad_key.status_code == 401
            assert r_bad_key.content == b""
            assert r_bad_key.text == ""

        with TestClient(app, follow_redirects=False) as admin_client:
            # 3. Root admin logs in
            login = admin_client.post(
                "/login",
                data={"username": settings.auth_username, "password": settings.auth_password},
            )
            assert login.status_code == 303

            # `/strategies` renders the Global Model External API Vault for root
            r_strat = admin_client.get("/strategies")
            assert r_strat.status_code == 200
            assert "Global Model External API Access" in r_strat.text
            assert "/strategies/api/global/{stockname}" in r_strat.text

            # 4. Generate encrypted secret API key
            gen_resp = admin_client.post(
                "/api/admin/api-keys/generate",
                json={"label": "Portfolio App"},
            )
            assert gen_resp.status_code == 200
            gen_data = gen_resp.json()
            assert gen_data["status"] == "SUCCESS"
            raw_secret = gen_data["secret_key"]
            key_id = gen_data["key_id"]
            assert raw_secret.startswith("vt_glb_")
            assert gen_data["scope"] == "global_model"

            # Raw secret must NEVER be stored in plaintext in DB
            stored_doc = mem_db["api_keys"].find_one({"key_id": key_id})
            assert stored_doc is not None
            assert raw_secret not in str(stored_doc)
            assert stored_doc["encrypted_envelope"]
            dec = security_service.decrypt_payload(stored_doc["encrypted_envelope"])
            assert dec["key_id"] == key_id
            assert dec["scope"] == "global_model"

            # Listing keys only reveals masked prefix
            list_resp = admin_client.get("/api/admin/api-keys")
            assert list_resp.status_code == 200
            keys = list_resp.json()["keys"]
            assert len(keys) == 1
            assert keys[0]["masked_key"] == gen_data["masked_key"]
            assert raw_secret not in list_resp.text

            # 5. Token-only inference works on `/strategies/api/global/{stockname}`
            from offline import global_strategy_service
            orig_raw_dir = global_strategy_service.RAW_DIR
            try:
                global_strategy_service.RAW_DIR = tmp_dir
                with TestClient(app, follow_redirects=False) as ext_client:
                    r_pred = ext_client.get(
                        "/strategies/api/global/RELIANCE",
                        headers={"Authorization": f"Bearer {raw_secret}"},
                    )
                    assert r_pred.status_code == 200
                    pjson = r_pred.json()
                    assert pjson["status"] == "SUCCESS"
                    assert pjson["symbol"] == "RELIANCE"
                    assert pjson["strategy"] == "Global Strategy"
                    assert pjson["direction"] in ("UP", "DOWN", "NEUTRAL")
                    assert pjson["signal"] in ("BUY", "SELL", "HOLD")
                    assert pjson["entry_price"] > 0
                    assert pjson["sl_price"] > 0
                    assert pjson["target_price"] > 0

                    # Optional encrypted response envelope works and decrypts cleanly
                    r_enc = ext_client.get(
                        "/strategies/api/global/RELIANCE?encrypted=1",
                        headers={"X-API-Key": raw_secret},
                    )
                    assert r_enc.status_code == 200
                    enc_body = r_enc.json()
                    assert enc_body["encrypted"] is True
                    decrypted = security_service.decrypt_payload(enc_body["payload"])
                    assert decrypted["symbol"] == "RELIANCE"

                    # Secret token ONLY grants Global API — blocked everywhere else!
                    assert ext_client.get("/api/orders", headers={"Authorization": f"Bearer {raw_secret}"}).status_code == 401
                    assert ext_client.get("/orders", headers={"Authorization": f"Bearer {raw_secret}"}).status_code == 303
            finally:
                global_strategy_service.RAW_DIR = orig_raw_dir

            # Even a logged-in admin session cannot call Global API without secret key (no output)
            r_cookie_only = admin_client.get("/strategies/api/global/RELIANCE")
            assert r_cookie_only.status_code == 401
            assert r_cookie_only.content == b""
            assert r_cookie_only.text == ""

            # 6. Deleting key permanently removes it from app & immediately blocks further token requests with empty body
            del_resp = admin_client.post("/api/admin/api-keys/delete", json={"key_id": key_id})
            assert del_resp.status_code == 200
            assert mem_db["api_keys"].find_one({"key_id": key_id}) is None
            list_after_del = admin_client.get("/api/admin/api-keys")
            assert list_after_del.status_code == 200
            assert list_after_del.json()["keys"] == []
            with TestClient(app, follow_redirects=False) as ext_client2:
                r_deleted = ext_client2.get(
                    "/strategies/api/global/RELIANCE",
                    headers={"Authorization": f"Bearer {raw_secret}"},
                )
                assert r_deleted.status_code == 401
                assert r_deleted.content == b""
                assert r_deleted.text == ""
    finally:
        db_manager.reset_client()
        security_service.invalidate_cache()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_per_key_rate_limit_10_per_minute_no_daily_limit():
    import time as pytime
    from datetime import datetime
    import pytz

    mem_db = _MemDB()
    tmp_dir = Path(tempfile.mkdtemp(prefix="vt_rate_limit_"))
    from offline import global_strategy_service

    orig_raw_dir = global_strategy_service.RAW_DIR
    orig_cache_file = global_strategy_service.GLOBAL_DAILY_CACHE_FILE
    try:
        dates = pd.bdate_range(end="2026-12-24", periods=150)
        close = np.linspace(1200.0, 1320.0, 150)
        pd.DataFrame({
            "Date": dates.strftime("%Y-%m-%d"),
            "Open": close * 0.998,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(150, 1200000.0),
            "Sector": "Energy",
        }).to_csv(tmp_dir / "RELIANCE_data.csv", index=False)

        security_service.invalidate_cache()
        global_strategy_service._DAILY_STOCK_CACHE_MEM.clear()
        global_strategy_service.RAW_DIR = tmp_dir
        global_strategy_service.GLOBAL_DAILY_CACHE_FILE = tmp_dir / "daily_stock_cache.json"
        db_manager.set_mock_db(mem_db)

        with TestClient(app, follow_redirects=False) as admin_client:
            admin_client.post(
                "/login",
                data={"username": settings.auth_username, "password": settings.auth_password},
            )
            k1 = admin_client.post("/api/admin/api-keys/generate", json={"label": "Key-1"}).json()["secret_key"]
            k2 = admin_client.post("/api/admin/api-keys/generate", json={"label": "Key-2"}).json()["secret_key"]

        fake_now = [1_700_000_000.0]
        with patch("online.services.security_service.time.time", side_effect=lambda: fake_now[0]):
            with TestClient(app, follow_redirects=False) as ext_client:
                for idx in range(10):
                    resp = ext_client.get("/strategies/api/global/RELIANCE", headers={"Authorization": f"Bearer {k1}"})
                    assert resp.status_code == 200
                    assert resp.headers.get("x-ratelimit-limit") == "10"
                    assert resp.headers.get("x-ratelimit-remaining") == str(9 - idx)

                # 11th call within the same 60s window for Key-1 is blocked with 429
                blocked = ext_client.get("/strategies/api/global/RELIANCE", headers={"Authorization": f"Bearer {k1}"})
                assert blocked.status_code == 429
                assert int(blocked.headers.get("retry-after", "0")) >= 1

                # Key-2 has its own independent 10/min bucket
                other = ext_client.get("/strategies/api/global/RELIANCE", headers={"Authorization": f"Bearer {k2}"})
                assert other.status_code == 200

                # After 61 seconds pass, Key-1 can send another 10 requests (no daily cap)
                fake_now[0] += 61.0
                reset_resp = ext_client.get("/strategies/api/global/RELIANCE", headers={"Authorization": f"Bearer {k1}"})
                assert reset_resp.status_code == 200
    finally:
        global_strategy_service.RAW_DIR = orig_raw_dir
        global_strategy_service.GLOBAL_DAILY_CACHE_FILE = orig_cache_file
        global_strategy_service._DAILY_STOCK_CACHE_MEM.clear()
        db_manager.reset_client()
        security_service.invalidate_cache()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_smart_daily_cache_market_phases_and_4pm_skip():
    from datetime import datetime
    import pytz
    from offline import global_strategy_service

    ist = pytz.timezone("Asia/Kolkata")
    tmp_dir = Path(tempfile.mkdtemp(prefix="vt_daily_cache_"))
    orig_cache_file = global_strategy_service.GLOBAL_DAILY_CACHE_FILE

    try:
        global_strategy_service._DAILY_STOCK_CACHE_MEM.clear()
        global_strategy_service.GLOBAL_DAILY_CACHE_FILE = tmp_dir / "daily_stock_cache.json"

        # 2026-12-24 is Thursday (trading day), 2026-12-23 is Wednesday
        dates = pd.bdate_range(end="2026-12-24", periods=150)
        for sym, sector in [("RELIANCE", "Energy"), ("TCS", "Information Technology"), ("TESTEXTRA", "Energy")]:
            close = np.linspace(1000.0, 1150.0, 150)
            pd.DataFrame({
                "Date": dates.strftime("%Y-%m-%d"),
                "Open": close * 0.997,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": np.full(150, 900000.0),
                "Sector": sector,
            }).to_csv(tmp_dir / f"{sym}_data.csv", index=False)

        # 1. During market hours (11:00 AM IST): strictly predicts on last completed day (2026-12-23 < 2026-12-24)
        t_11am = ist.localize(datetime(2026, 12, 24, 11, 0, 0))
        res_am_1 = global_strategy_service.run_global_single_stock_inference(
            "RELIANCE", raw_dir=tmp_dir, allow_live_fetch=False, now_ist=t_11am
        )
        assert res_am_1["status"] == "SUCCESS"
        assert res_am_1["signal_date"] == "2026-12-23"
        assert res_am_1["market_phase"] == "MARKET_LIVE_LAST_DAY"
        assert res_am_1["from_daily_cache"] is False

        # Immediate second call at 11:05 AM reuses same-day last-day cache
        res_am_2 = global_strategy_service.run_global_single_stock_inference(
            "RELIANCE", raw_dir=tmp_dir, allow_live_fetch=False, now_ist=t_11am
        )
        assert res_am_2["cached"] is True
        assert res_am_2["signal_date"] == "2026-12-23"

        # 2. Between 15:30 and 16:00 PM IST (market paused): computes & saves TODAY'S bar (2026-12-24)
        t_1545 = ist.localize(datetime(2026, 12, 24, 15, 45, 0))
        res_pm_paused = global_strategy_service.run_global_single_stock_inference(
            "RELIANCE", raw_dir=tmp_dir, allow_live_fetch=False, now_ist=t_1545
        )
        assert res_pm_paused["status"] == "SUCCESS"
        assert res_pm_paused["signal_date"] == "2026-12-24"
        assert res_pm_paused["market_phase"] == "POST_MARKET_EOD"
        assert res_pm_paused["from_daily_cache"] is False

        # 3. At 16:00 PM IST: automated script SKIPS RELIANCE (already saved today!) and evaluates TCS
        t_1600 = ist.localize(datetime(2026, 12, 24, 16, 0, 0))
        orig_score = global_strategy_service._score_live_dataframe
        scored_symbols = []

        def _spy_score(live_df, assets):
            scored_symbols.extend(list(live_df["symbol"].astype(str)))
            return orig_score(live_df, assets)

        with patch("offline.global_strategy_service._score_live_dataframe", side_effect=_spy_score):
            live_run = global_strategy_service.run_global_live_inference(
                raw_dir=tmp_dir, variant="global", save_features_csv=False, now_ist=t_1600
            )
        assert live_run["status"] == "SUCCESS"
        assert live_run["skipped_already_done_count"] == 1
        assert "RELIANCE" not in scored_symbols
        assert "TCS" in scored_symbols

        # 4. At 16:15 PM IST: API request for TCS (in 207 list) hits saved today's cache WITHOUT running ML!
        t_1615 = ist.localize(datetime(2026, 12, 24, 16, 15, 0))
        with patch("offline.global_strategy_service._score_live_dataframe", side_effect=AssertionError("Should not rerun ML for saved universe stock!")):
            res_tcs_cached = global_strategy_service.run_global_single_stock_inference(
                "TCS", raw_dir=tmp_dir, allow_live_fetch=False, now_ist=t_1615
            )
        assert res_tcs_cached["status"] == "SUCCESS"
        assert res_tcs_cached["from_daily_cache"] is True
        assert res_tcs_cached["saved_date"] == "2026-12-24"

        # 5. Non-207 symbol (TESTEXTRA) is NOT served from 207 saved universe shortcut — runs analysis fresh
        res_extra = global_strategy_service.run_global_single_stock_inference(
            "TESTEXTRA", raw_dir=tmp_dir, allow_live_fetch=False, now_ist=t_1615
        )
        assert res_extra["status"] == "SUCCESS"
        assert res_extra["from_daily_cache"] is False

        # 6. Next calendar day (2026-12-25): saved_date != today -> stale yesterday cache is NOT returned
        t_next_day = ist.localize(datetime(2026, 12, 25, 10, 0, 0))
        res_next = global_strategy_service.run_global_single_stock_inference(
            "RELIANCE", raw_dir=tmp_dir, allow_live_fetch=False, now_ist=t_next_day
        )
        assert res_next["status"] == "SUCCESS"
        assert res_next["from_daily_cache"] is False
        assert res_next["saved_date"] == "2026-12-25"
    finally:
        global_strategy_service.GLOBAL_DAILY_CACHE_FILE = orig_cache_file
        global_strategy_service._DAILY_STOCK_CACHE_MEM.clear()
        shutil.rmtree(tmp_dir, ignore_errors=True)
