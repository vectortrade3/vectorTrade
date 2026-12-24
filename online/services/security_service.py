"""
VectorTrade - Encrypted Secret API Key & Payload Security Service
=================================================================
- Cryptographically random secret tokens (`vt_glb_<urlsafe_32B>`) generated only by admin (`user == AUTH_USERNAME`, e.g. `root`).
- Constant-time HMAC-SHA256 verification + Fernet AES-128-CBC / HMAC-SHA256 encrypted envelope at rest in MongoDB `api_keys`
  (with encrypted local fallback when offline/mocked). Raw tokens are NEVER persisted in plaintext.
- Strictly scoped (`global_model` only) so tokens can query `/strategies/api/global/{stockname}` and nothing else.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import math
import secrets
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from cryptography.fernet import Fernet, InvalidToken

from online.config import settings
from online.db import db_manager

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOCAL_KEYS_FALLBACK_FILE = PROJECT_ROOT / "data_store" / "api_keys.enc.json"

logger = logging.getLogger("VectorTrade.Security")
logger.setLevel(logging.INFO)

ALLOWED_API_SCOPE = "global_model"
TOKEN_PREFIX = "vt_glb_"
RATE_LIMIT_MAX_REQUESTS = 10
RATE_LIMIT_WINDOW_SECONDS = 60.0


class SecurityService:
    """Manages admin-issued encrypted API keys, per-key rate limits, verification cache, and Fernet envelopes."""

    def __init__(self, cache_ttl_seconds: float = 30.0):
        self._lock = threading.RLock()
        self._verify_cache: Dict[str, tuple[float, Dict[str, Any]]] = {}
        self._rate_limits: Dict[str, Deque[float]] = {}
        self.cache_ttl = cache_ttl_seconds

    @staticmethod
    def _master_secret() -> str:
        return str(settings.api_encryption_secret or settings.session_secret_key or "vectortrade-default-key").strip()

    @classmethod
    def _get_fernet(cls) -> Fernet:
        digest = hashlib.sha256(b"VectorTrade::FernetKey::v1::" + cls._master_secret().encode("utf-8")).digest()
        return Fernet(base64.urlsafe_b64encode(digest))

    @classmethod
    def _get_pepper(cls) -> bytes:
        pepper_raw = str(settings.api_key_pepper or cls._master_secret()).encode("utf-8")
        return hashlib.sha256(b"VectorTrade::ApiKeyPepper::v1::" + pepper_raw).digest()

    @classmethod
    def hash_token(cls, raw_token: str) -> str:
        return hmac.new(cls._get_pepper(), raw_token.encode("utf-8"), hashlib.sha256).hexdigest()

    @classmethod
    def mask_token(cls, raw_token: str) -> str:
        if len(raw_token) <= 14:
            return f"{raw_token[:6]}****"
        return f"{raw_token[:11]}...{raw_token[-4:]}"

    @classmethod
    def is_admin_user(cls, username: Optional[str]) -> bool:
        expected = str(settings.auth_username or "root").strip()
        actual = str(username or "").strip()
        return bool(actual) and hmac.compare_digest(actual.encode("utf-8"), expected.encode("utf-8"))

    @classmethod
    def encrypt_payload(cls, payload: Dict[str, Any]) -> str:
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return cls._get_fernet().encrypt(raw).decode("ascii")

    @classmethod
    def decrypt_payload(cls, token: str) -> Dict[str, Any]:
        plain = cls._get_fernet().decrypt(token.encode("ascii"))
        data = json.loads(plain.decode("utf-8"))
        return data if isinstance(data, dict) else {}

    def _load_local_store(self) -> List[Dict[str, Any]]:
        if not LOCAL_KEYS_FALLBACK_FILE.exists():
            return []
        try:
            wrapper = json.loads(LOCAL_KEYS_FALLBACK_FILE.read_text(encoding="utf-8"))
            if isinstance(wrapper, dict) and wrapper.get("ciphertext"):
                dec = self.decrypt_payload(str(wrapper["ciphertext"]))
                keys = dec.get("keys")
                return keys if isinstance(keys, list) else []
        except Exception as exc:
            logger.debug(f"Could not decrypt local api_keys fallback: {exc}")
        return []

    def _save_local_store(self, docs: List[Dict[str, Any]]) -> None:
        try:
            LOCAL_KEYS_FALLBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
            ct = self.encrypt_payload({"keys": docs, "updated_at": datetime.utcnow().isoformat()})
            LOCAL_KEYS_FALLBACK_FILE.write_text(json.dumps({"v": 1, "ciphertext": ct}, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.debug(f"Could not save local encrypted api_keys store: {exc}")

    def invalidate_cache(self) -> None:
        with self._lock:
            self._verify_cache.clear()

    def generate_api_key(self, admin_user: str, label: str = "External Client", scope: str = ALLOWED_API_SCOPE) -> Dict[str, Any]:
        if not self.is_admin_user(admin_user):
            raise PermissionError("Only the authorized root admin can generate API keys.")

        scope_clean = ALLOWED_API_SCOPE if scope != ALLOWED_API_SCOPE else scope
        label_clean = (str(label or "External Client").strip()[:60]) or "External Client"

        raw_token = f"{TOKEN_PREFIX}{secrets.token_urlsafe(32)}"
        key_id = f"KEY_{secrets.token_hex(6).upper()}"
        key_hash = self.hash_token(raw_token)
        masked = self.mask_token(raw_token)
        now_iso = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")

        envelope = self.encrypt_payload({
            "key_id": key_id,
            "scope": scope_clean,
            "created_by": admin_user,
            "label": label_clean,
            "fingerprint": key_hash[:16],
        })

        doc = {
            "_id": key_id,
            "key_id": key_id,
            "label": label_clean,
            "masked_key": masked,
            "key_hash": key_hash,
            "encrypted_envelope": envelope,
            "scope": scope_clean,
            "active": True,
            "created_by": admin_user,
            "created_at": now_iso,
            "last_used_at": "",
            "usage_count": 0,
        }

        saved_mongo = False
        try:
            col = db_manager.api_keys
            if col is not None:
                col.update_one({"_id": key_id}, {"$set": doc}, upsert=True)
                saved_mongo = True
        except Exception as exc:
            logger.warning(f"MongoDB api_keys write failed, using encrypted local store: {exc}")

        if not saved_mongo:
            with self._lock:
                docs = self._load_local_store()
                docs.append(doc)
                self._save_local_store(docs)

        self.invalidate_cache()
        logger.info(f"Admin '{admin_user}' generated scoped API key {key_id} ({masked}) for scope={scope_clean}.")
        return {
            "status": "SUCCESS",
            "key_id": key_id,
            "label": label_clean,
            "scope": scope_clean,
            "masked_key": masked,
            "secret_key": raw_token,
            "created_at": now_iso,
            "storage": "mongodb_encrypted" if saved_mongo else "local_encrypted",
            "message": "Copy this secret key now — it will never be shown again.",
        }

    def list_api_keys(self, admin_user: str) -> List[Dict[str, Any]]:
        if not self.is_admin_user(admin_user):
            raise PermissionError("Admin access required.")

        raw_docs: List[Dict[str, Any]] = []
        mongo_ok = False
        try:
            col = db_manager.api_keys
            if col is not None:
                raw_docs = list(col.find({}))
                mongo_ok = True
        except Exception as exc:
            logger.debug(f"MongoDB api_keys read failed: {exc}")

        if not mongo_ok:
            raw_docs = self._load_local_store()

        out: List[Dict[str, Any]] = []
        for d in raw_docs:
            if not bool(d.get("active", True)):
                continue
            out.append({
                "key_id": str(d.get("key_id") or d.get("_id") or ""),
                "label": str(d.get("label") or "API Key"),
                "masked_key": str(d.get("masked_key") or "vt_glb_****"),
                "scope": str(d.get("scope") or ALLOWED_API_SCOPE),
                "active": True,
                "created_by": str(d.get("created_by") or "root"),
                "created_at": str(d.get("created_at") or ""),
                "last_used_at": str(d.get("last_used_at") or ""),
                "usage_count": int(d.get("usage_count", 0) or 0),
            })
        out.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return out

    def delete_api_key(self, key_id: str, admin_user: str) -> bool:
        """Permanently deletes an API key from MongoDB / encrypted store so no entry remains."""
        if not self.is_admin_user(admin_user):
            raise PermissionError("Admin access required.")

        kid = str(key_id or "").strip()
        if not kid:
            return False

        deleted = False
        try:
            col = db_manager.api_keys
            if col is not None:
                existed = col.find_one({"$or": [{"key_id": kid}, {"_id": kid}]}) is not None
                res = col.delete_many({"$or": [{"key_id": kid}, {"_id": kid}]})
                del_cnt = getattr(res, "deleted_count", None)
                if del_cnt is not None:
                    deleted = del_cnt > 0 or existed
                else:
                    deleted = existed and (col.find_one({"$or": [{"key_id": kid}, {"_id": kid}]}) is None)
        except Exception as exc:
            logger.debug(f"MongoDB api_keys delete failed: {exc}")

        with self._lock:
            docs = self._load_local_store()
            remaining = [d for d in docs if str(d.get("key_id")) != kid and str(d.get("_id")) != kid]
            if len(remaining) != len(docs):
                self._save_local_store(remaining)
                deleted = True
            self._rate_limits.pop(kid, None)

        self.invalidate_cache()
        if deleted:
            logger.info(f"Admin '{admin_user}' permanently deleted API key {kid}.")
        return deleted

    def revoke_api_key(self, key_id: str, admin_user: str) -> bool:
        """Backward-compatible alias that permanently deletes the API key."""
        return self.delete_api_key(key_id=key_id, admin_user=admin_user)

    def check_rate_limit(
        self,
        key_id: str,
        max_requests: int = RATE_LIMIT_MAX_REQUESTS,
        window_seconds: float = RATE_LIMIT_WINDOW_SECONDS,
    ) -> Tuple[bool, int, int]:
        """
        Enforces a sliding-window per-key rate limit (10 requests / 60s, no daily cap).
        Returns (allowed, remaining_requests, retry_after_seconds).
        """
        kid = str(key_id or "").strip()
        if not kid:
            return False, 0, int(window_seconds)

        now = time.time()
        cutoff = now - float(window_seconds)
        with self._lock:
            dq = self._rate_limits.setdefault(kid, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= max_requests:
                retry_after = max(1, int(math.ceil((dq[0] + float(window_seconds)) - now)))
                return False, 0, retry_after
            dq.append(now)
            remaining = max(0, int(max_requests - len(dq)))
            return True, remaining, 0

    def verify_api_key(self, raw_token: Optional[str], required_scope: str = ALLOWED_API_SCOPE) -> Optional[Dict[str, Any]]:
        token = str(raw_token or "").strip()
        if not token or not token.startswith(TOKEN_PREFIX) or len(token) < 20:
            return None

        key_hash = self.hash_token(token)
        now = time.time()

        with self._lock:
            cached = self._verify_cache.get(key_hash)
            if cached and (now - cached[0]) < self.cache_ttl:
                meta = cached[1]
                if meta.get("active") and meta.get("scope") == required_scope:
                    return dict(meta)

        doc = None
        from_mongo = False
        try:
            col = db_manager.api_keys
            if col is not None:
                doc = col.find_one({"key_hash": key_hash, "active": True})
                from_mongo = doc is not None
        except Exception as exc:
            logger.debug(f"MongoDB api_keys lookup failed: {exc}")

        if doc is None:
            for item in self._load_local_store():
                if item.get("active") and hmac.compare_digest(str(item.get("key_hash", "")), key_hash):
                    doc = item
                    break

        if not isinstance(doc, dict) or not doc.get("active"):
            return None

        stored_hash = str(doc.get("key_hash") or "")
        if not hmac.compare_digest(stored_hash, key_hash):
            return None

        # Verify encrypted envelope authenticity via Fernet HMAC
        env_tok = str(doc.get("encrypted_envelope") or "")
        if env_tok:
            try:
                env_data = self.decrypt_payload(env_tok)
                if env_data.get("scope") != required_scope or env_data.get("fingerprint") != key_hash[:16]:
                    return None
            except (InvalidToken, Exception):
                return None

        if str(doc.get("scope") or "") != required_scope:
            return None

        meta_out = {
            "key_id": str(doc.get("key_id") or ""),
            "label": str(doc.get("label") or ""),
            "scope": str(doc.get("scope") or required_scope),
            "active": True,
            "created_by": str(doc.get("created_by") or "root"),
        }

        with self._lock:
            self._verify_cache[key_hash] = (now, meta_out)

        # Best-effort non-blocking usage counter update
        usage_ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
        def _bump():
            try:
                if from_mongo and db_manager.api_keys is not None:
                    db_manager.api_keys.update_one(
                        {"key_id": meta_out["key_id"]},
                        {"$set": {"last_used_at": usage_ts}, "$inc": {"usage_count": 1}},
                    )
            except Exception:
                pass

        threading.Thread(target=_bump, daemon=True).start()
        return meta_out


security_service = SecurityService()
