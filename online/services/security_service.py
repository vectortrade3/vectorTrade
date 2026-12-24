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
import secrets
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from cryptography.fernet import Fernet, InvalidToken

from online.config import settings
from online.db import db_manager

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOCAL_KEYS_FALLBACK_FILE = PROJECT_ROOT / "data_store" / "api_keys.enc.json"

logger = logging.getLogger("VectorTrade.Security")
logger.setLevel(logging.INFO)

ALLOWED_API_SCOPE = "global_model"
TOKEN_PREFIX = "vt_glb_"


class SecurityService:
    """Manages admin-issued encrypted API keys, verification cache, and Fernet envelopes."""

    def __init__(self, cache_ttl_seconds: float = 30.0):
        self._lock = threading.RLock()
        self._verify_cache: Dict[str, tuple[float, Dict[str, Any]]] = {}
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
        try:
            col = db_manager.api_keys
            if col is not None:
                raw_docs = list(col.find({}))
        except Exception as exc:
            logger.debug(f"MongoDB api_keys read failed: {exc}")

        if not raw_docs:
            raw_docs = self._load_local_store()

        out: List[Dict[str, Any]] = []
        for d in raw_docs:
            out.append({
                "key_id": str(d.get("key_id") or d.get("_id") or ""),
                "label": str(d.get("label") or "API Key"),
                "masked_key": str(d.get("masked_key") or "vt_glb_****"),
                "scope": str(d.get("scope") or ALLOWED_API_SCOPE),
                "active": bool(d.get("active", True)),
                "created_by": str(d.get("created_by") or "root"),
                "created_at": str(d.get("created_at") or ""),
                "last_used_at": str(d.get("last_used_at") or ""),
                "usage_count": int(d.get("usage_count", 0) or 0),
                "revoked_at": str(d.get("revoked_at") or ""),
            })
        out.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return out

    def revoke_api_key(self, key_id: str, admin_user: str) -> bool:
        if not self.is_admin_user(admin_user):
            raise PermissionError("Admin access required.")

        kid = str(key_id or "").strip()
        if not kid:
            return False
        now_iso = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")

        revoked = False
        try:
            col = db_manager.api_keys
            if col is not None:
                res = col.update_one(
                    {"key_id": kid},
                    {"$set": {"active": False, "revoked_at": now_iso, "revoked_by": admin_user}},
                )
                matched = getattr(res, "matched_count", None)
                if matched is None:
                    revoked = col.find_one({"key_id": kid, "active": False}) is not None
                else:
                    revoked = matched > 0
        except Exception as exc:
            logger.debug(f"MongoDB api_keys revoke failed: {exc}")

        if not revoked:
            with self._lock:
                docs = self._load_local_store()
                for d in docs:
                    if str(d.get("key_id")) == kid:
                        d["active"] = False
                        d["revoked_at"] = now_iso
                        d["revoked_by"] = admin_user
                        revoked = True
                if revoked:
                    self._save_local_store(docs)

        self.invalidate_cache()
        return revoked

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
