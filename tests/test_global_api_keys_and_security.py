"""
Verification Tests for:
1. Server-wide Credential Enforcement & Security Headers Middleware
2. Admin (`root` only) Encrypted Secret API Key Generation, Listing & Revocation
3. Single-Stock Global Strategy ML Endpoint (`/strategies/api/global/{stockname}`)
4. Strict Token Scoping (secret key rejected on all non-global-API routes)
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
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
            for method, ep in [
                ("GET", "/strategies/api/global/handshake"),
                ("POST", "/strategies/api/global"),
                ("POST", "/strategies/api/global/RELIANCE"),
            ]:
                r_ep = anon.request(method, ep)
                assert r_ep.status_code == 401
                assert r_ep.content == b""
                assert r_ep.text == ""
            r_bad_key = anon.get(
                "/strategies/api/global/RELIANCE",
                headers={"Authorization": "Bearer vt_glb_invalid_token_123456"},
            )
            assert r_bad_key.status_code == 401
            assert r_bad_key.content == b""
            assert r_bad_key.text == ""
            r_bad_hs = anon.get(
                "/strategies/api/global/handshake",
                headers={"Authorization": "Bearer vt_glb_invalid_token_123456"},
            )
            assert r_bad_hs.status_code == 401
            assert r_bad_hs.content == b""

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
                    # GET /strategies/api/global/{stockname} NEVER returns plaintext — always HKDF-SHA256-AES-256-GCM
                    r_pred = ext_client.get(
                        "/strategies/api/global/RELIANCE",
                        headers={"Authorization": f"Bearer {raw_secret}"},
                    )
                    assert r_pred.status_code == 200
                    assert "RELIANCE" not in r_pred.text
                    assert "entry_price" not in r_pred.text
                    enc_body = r_pred.json()
                    assert enc_body["encrypted"] is True
                    assert enc_body["alg"] == "HKDF-SHA256-AES-256-GCM"
                    salt = base64.b64decode(enc_body["salt"])
                    iv = base64.b64decode(enc_body["iv"])
                    ct = base64.b64decode(enc_body["ciphertext"])
                    aes_key = HKDF(
                        algorithm=hashes.SHA256(),
                        length=32,
                        salt=salt,
                        info=b"vt-key-aes256gcm-v1",
                    ).derive(raw_secret.encode("utf-8"))
                    pjson = json.loads(AESGCM(aes_key).decrypt(iv, ct, None).decode("utf-8"))
                    assert pjson["status"] == "SUCCESS"
                    assert pjson["symbol"] == "RELIANCE"
                    assert pjson["strategy"] == "Global Strategy"
                    assert pjson["direction"] in ("UP", "DOWN", "NEUTRAL")
                    assert pjson["signal"] in ("BUY", "SELL", "HOLD")
                    assert pjson["entry_price"] > 0
                    assert pjson["sl_price"] > 0
                    assert pjson["target_price"] > 0

                    # X-API-Key header works cleanly and also returns HKDF-SHA256-AES-256-GCM ciphertext
                    r_enc = ext_client.get(
                        "/strategies/api/global/RELIANCE",
                        headers={"X-API-Key": raw_secret},
                    )
                    assert r_enc.status_code == 200
                    enc2 = r_enc.json()
                    assert enc2["encrypted"] is True
                    assert enc2["alg"] == "HKDF-SHA256-AES-256-GCM"
                    k2_dec = HKDF(
                        algorithm=hashes.SHA256(),
                        length=32,
                        salt=base64.b64decode(enc2["salt"]),
                        info=b"vt-key-aes256gcm-v1",
                    ).derive(raw_secret.encode("utf-8"))
                    decrypted = json.loads(
                        AESGCM(k2_dec).decrypt(base64.b64decode(enc2["iv"]), base64.b64decode(enc2["ciphertext"]), None).decode("utf-8")
                    )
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


def _client_ecdh_encrypt(server_jwk: dict, ticket: str, payload: dict, aad_prefix: str = "req"):
    """Client-side ECDH SECP256R1 + HKDF-SHA256 + AES-256-GCM helper matching browser/app clients."""
    client_priv = ec.generate_private_key(ec.SECP256R1())
    c_nums = client_priv.public_key().public_numbers()
    b64u = lambda b: base64.urlsafe_b64encode(b).rstrip(b"=").decode("ascii")
    client_jwk = {
        "kty": "EC",
        "crv": "P-256",
        "x": b64u(c_nums.x.to_bytes(32, "big")),
        "y": b64u(c_nums.y.to_bytes(32, "big")),
    }
    b64d = lambda s: base64.urlsafe_b64decode(s + ("=" * (-len(s) % 4)))
    s_pub = ec.EllipticCurvePublicNumbers(
        int.from_bytes(b64d(server_jwk["x"]), "big"),
        int.from_bytes(b64d(server_jwk["y"]), "big"),
        ec.SECP256R1(),
    ).public_key()
    shared = client_priv.exchange(ec.ECDH(), s_pub)
    aes_key = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=hashlib.sha256(ticket.encode("utf-8")).digest(),
        info=b"vt-ecdh-aes256gcm-v1",
    ).derive(shared)
    iv = secrets.token_bytes(12)
    ct = AESGCM(aes_key).encrypt(
        iv,
        json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        f"{aad_prefix}:{ticket}".encode("utf-8"),
    )
    body = {
        "clientPublicKey": client_jwk,
        "ticket": ticket,
        "iv": base64.b64encode(iv).decode("ascii"),
        "ciphertext": base64.b64encode(ct).decode("ascii"),
    }
    return body, aes_key


def test_ecdh_p256_end_to_end_encryption_and_replay_guards():
    mem_db = _MemDB()
    tmp_dir = Path(tempfile.mkdtemp(prefix="vt_ecdh_"))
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
            key_a = admin_client.post("/api/admin/api-keys/generate", json={"label": "ECDH-A"}).json()["secret_key"]
            key_b = admin_client.post("/api/admin/api-keys/generate", json={"label": "ECDH-B"}).json()["secret_key"]
            key_c = admin_client.post("/api/admin/api-keys/generate", json={"label": "ECDH-C"}).json()["secret_key"]

        fake_now = [1_700_000_000.0]
        with patch("online.services.security_service.time.time", side_effect=lambda: fake_now[0]):
            with TestClient(app, follow_redirects=False) as client:
                # 1. Unauthenticated / missing encrypted body checks
                assert client.get("/strategies/api/global/handshake").status_code == 401
                assert client.get("/strategies/api/global/handshake").content == b""
                assert client.post("/strategies/api/global", json={"symbol": "RELIANCE"}).status_code == 401
                assert client.post(
                    "/strategies/api/global",
                    headers={"Authorization": f"Bearer {key_a}"},
                    json={"symbol": "RELIANCE"},
                ).status_code == 400

                # 2. Full ECDH P-256 + HKDF-SHA256 + AES-256-GCM handshake & roundtrip on POST /strategies/api/global
                hs = client.get("/strategies/api/global/handshake", headers={"Authorization": f"Bearer {key_a}"})
                assert hs.status_code == 200
                hs_json = hs.json()
                assert hs_json["alg"] == "ECDH-P256-HKDF-AES256GCM"
                assert hs_json["expiresInMs"] == 60000
                assert hs_json["serverPublicKey"]["kty"] == "EC"
                assert hs_json["serverPublicKey"]["crv"] == "P-256"

                nonce_1 = secrets.token_hex(12)
                req_body, aes_key = _client_ecdh_encrypt(
                    hs_json["serverPublicKey"],
                    hs_json["ticket"],
                    {"symbol": "RELIANCE", "ts": int(fake_now[0] * 1000), "nonce": nonce_1},
                )
                r_ok = client.post(
                    "/strategies/api/global",
                    headers={"Authorization": f"Bearer {key_a}"},
                    json=req_body,
                )
                assert r_ok.status_code == 200
                assert "RELIANCE" not in r_ok.text
                assert "entry_price" not in r_ok.text
                r_env = r_ok.json()
                assert r_env["encrypted"] is True
                assert r_env["alg"] == "AES-256-GCM"
                dec = json.loads(
                    AESGCM(aes_key).decrypt(
                        base64.b64decode(r_env["iv"]),
                        base64.b64decode(r_env["ciphertext"]),
                        f"res:{hs_json['ticket']}".encode("utf-8"),
                    ).decode("utf-8")
                )
                assert dec["status"] == "SUCCESS"
                assert dec["symbol"] == "RELIANCE"
                assert dec["entry_price"] > 0

                # Encrypted POST /strategies/api/global/{stockname} works identically with fresh nonce
                req_body_2, aes_key_2 = _client_ecdh_encrypt(
                    hs_json["serverPublicKey"],
                    hs_json["ticket"],
                    {"symbol": "RELIANCE", "ts": int(fake_now[0] * 1000), "nonce": secrets.token_hex(12)},
                )
                r_ok_2 = client.post(
                    "/strategies/api/global/RELIANCE",
                    headers={"X-API-Key": key_a},
                    json=req_body_2,
                )
                assert r_ok_2.status_code == 200
                r_env_2 = r_ok_2.json()
                dec_2 = json.loads(
                    AESGCM(aes_key_2).decrypt(
                        base64.b64decode(r_env_2["iv"]),
                        base64.b64decode(r_env_2["ciphertext"]),
                        f"res:{hs_json['ticket']}".encode("utf-8"),
                    ).decode("utf-8")
                )
                assert dec_2["symbol"] == "RELIANCE"

                # 3. Replayed nonce rejected (401)
                r_replay = client.post(
                    "/strategies/api/global",
                    headers={"Authorization": f"Bearer {key_a}"},
                    json=req_body,
                )
                assert r_replay.status_code == 401

                # 4. Tampered ciphertext rejected (401)
                tampered = dict(req_body)
                ct_mut = bytearray(base64.b64decode(req_body["ciphertext"]))
                ct_mut[-1] ^= 0xFF
                tampered["ciphertext"] = base64.b64encode(bytes(ct_mut)).decode("ascii")
                assert client.post(
                    "/strategies/api/global",
                    headers={"Authorization": f"Bearer {key_a}"},
                    json=tampered,
                ).status_code == 401

                # 5. Wrong AAD rejected (401)
                bad_aad_body, _ = _client_ecdh_encrypt(
                    hs_json["serverPublicKey"],
                    hs_json["ticket"],
                    {"symbol": "RELIANCE", "ts": int(fake_now[0] * 1000), "nonce": secrets.token_hex(12)},
                    aad_prefix="tampered",
                )
                assert client.post(
                    "/strategies/api/global",
                    headers={"Authorization": f"Bearer {key_a}"},
                    json=bad_aad_body,
                ).status_code == 401

                # 6. Wrong API key binding rejected (key_a's ticket sent with key_b's Bearer token)
                hs_b_body, _ = _client_ecdh_encrypt(
                    hs_json["serverPublicKey"],
                    hs_json["ticket"],
                    {"symbol": "RELIANCE", "ts": int(fake_now[0] * 1000), "nonce": secrets.token_hex(12)},
                )
                assert client.post(
                    "/strategies/api/global",
                    headers={"Authorization": f"Bearer {key_b}"},
                    json=hs_b_body,
                ).status_code == 401

                # 7. Expired ticket rejected (advance fake clock past 60s TTL)
                hs_c = client.get("/strategies/api/global/handshake", headers={"Authorization": f"Bearer {key_c}"}).json()
                fake_now[0] += 65.0
                exp_body, _ = _client_ecdh_encrypt(
                    hs_c["serverPublicKey"],
                    hs_c["ticket"],
                    {"symbol": "RELIANCE", "ts": int(fake_now[0] * 1000), "nonce": secrets.token_hex(12)},
                )
                r_exp = client.post(
                    "/strategies/api/global",
                    headers={"Authorization": f"Bearer {key_c}"},
                    json=exp_body,
                )
                assert r_exp.status_code == 401
    finally:
        global_strategy_service.RAW_DIR = orig_raw_dir
        global_strategy_service.GLOBAL_DAILY_CACHE_FILE = orig_cache_file
        global_strategy_service._DAILY_STOCK_CACHE_MEM.clear()
        db_manager.reset_client()
        security_service.invalidate_cache()
        shutil.rmtree(tmp_dir, ignore_errors=True)
