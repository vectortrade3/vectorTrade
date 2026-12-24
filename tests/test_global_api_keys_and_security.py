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

            # 6. Revoking key immediately blocks further token requests with empty body
            rev_resp = admin_client.post("/api/admin/api-keys/revoke", json={"key_id": key_id})
            assert rev_resp.status_code == 200
            with TestClient(app, follow_redirects=False) as ext_client2:
                r_revoked = ext_client2.get(
                    "/strategies/api/global/RELIANCE",
                    headers={"Authorization": f"Bearer {raw_secret}"},
                )
                assert r_revoked.status_code == 401
                assert r_revoked.content == b""
                assert r_revoked.text == ""
    finally:
        db_manager.reset_client()
        security_service.invalidate_cache()
        shutil.rmtree(tmp_dir, ignore_errors=True)
