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

from cryptography.exceptions import InvalidTag
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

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
TICKET_AAD = b"vt-oracle-ticket-v1"
ECDH_HKDF_INFO = b"vt-ecdh-aes256gcm-v1"
APIKEY_HKDF_INFO = b"vt-key-aes256gcm-v1"
HANDSHAKE_TTL_MS = 60_000


class CryptoValidationError(Exception):
    """Raised when ECDH handshake ticket, ciphertext, AAD, timestamp, or nonce validation fails."""

    def __init__(self, message: str, status_code: int = 401):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class SecurityService:
    """Manages admin-issued encrypted API keys, per-key rate limits, verification cache, and AES-256-GCM/ECDH envelopes."""

    def __init__(self, cache_ttl_seconds: float = 30.0):
        self._lock = threading.RLock()
        self._verify_cache: Dict[str, tuple[float, Dict[str, Any]]] = {}
        self._rate_limits: Dict[str, Deque[float]] = {}
        self._seen_nonces: Dict[str, int] = {}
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
            self._seen_nonces.clear()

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

    # --------------------------------------------------------------------------
    # End-to-End ECDH (P-256) + HKDF-SHA256 + AES-256-GCM Helpers
    # --------------------------------------------------------------------------

    @classmethod
    def _ticket_aes_key(cls) -> bytes:
        return hashlib.sha256(cls._master_secret().encode("utf-8")).digest()

    @staticmethod
    def _b64_decode(raw_str: Any) -> bytes:
        s = str(raw_str or "").strip()
        if not s:
            raise ValueError("Empty base64 string")
        padded = s + ("=" * (-len(s) % 4))
        if "-" in s or "_" in s:
            return base64.urlsafe_b64decode(padded.encode("ascii"))
        return base64.b64decode(padded.encode("ascii"), validate=True)

    @staticmethod
    def _b64url_encode(data: bytes) -> str:
        return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")

    @classmethod
    def _jwk_to_ec_public_key(cls, jwk: Any) -> ec.EllipticCurvePublicKey:
        if not isinstance(jwk, dict) or jwk.get("kty") != "EC" or jwk.get("crv") != "P-256":
            raise CryptoValidationError("Invalid clientPublicKey JWK (expected EC P-256).", status_code=400)
        try:
            x_bytes = cls._b64_decode(jwk.get("x"))
            y_bytes = cls._b64_decode(jwk.get("y"))
            if len(x_bytes) != 32 or len(y_bytes) != 32:
                raise ValueError("P-256 coordinates must be 32 bytes")
            x_int = int.from_bytes(x_bytes, "big")
            y_int = int.from_bytes(y_bytes, "big")
            return ec.EllipticCurvePublicNumbers(x_int, y_int, ec.SECP256R1()).public_key()
        except Exception as exc:
            raise CryptoValidationError(f"Malformed clientPublicKey JWK: {exc}", status_code=400)

    def create_ecdh_handshake(self, key_id: str) -> Dict[str, Any]:
        """Generates an ephemeral SECP256R1 server keypair & seals state into a 60s AES-256-GCM ticket."""
        priv = ec.generate_private_key(ec.SECP256R1())
        priv_pem = priv.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ).decode("ascii")

        pub_nums = priv.public_key().public_numbers()
        server_jwk = {
            "kty": "EC",
            "crv": "P-256",
            "x": self._b64url_encode(pub_nums.x.to_bytes(32, "big")),
            "y": self._b64url_encode(pub_nums.y.to_bytes(32, "big")),
        }

        now_ms = int(time.time() * 1000)
        ticket_payload = {
            "priv_pem": priv_pem,
            "exp": now_ms + HANDSHAKE_TTL_MS,
            "key_id": str(key_id),
            "nonce": secrets.token_hex(16),
        }
        ticket_iv = secrets.token_bytes(12)
        ticket_bytes = json.dumps(ticket_payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ticket_ct = AESGCM(self._ticket_aes_key()).encrypt(ticket_iv, ticket_bytes, TICKET_AAD)
        ticket = self._b64url_encode(ticket_iv + ticket_ct)

        return {
            "status": "SUCCESS",
            "alg": "ECDH-P256-HKDF-AES256GCM",
            "serverPublicKey": server_jwk,
            "ticket": ticket,
            "expiresInMs": HANDSHAKE_TTL_MS,
        }

    def decrypt_ecdh_request(
        self,
        body: Dict[str, Any],
        expected_key_id: str,
    ) -> Tuple[Dict[str, Any], bytes, str]:
        """Unseals ECDH handshake ticket, derives session AES-256-GCM key, decrypts & replay-checks request."""
        if not isinstance(body, dict):
            raise CryptoValidationError("Encrypted JSON body is required.", status_code=400)

        ticket = str(body.get("ticket") or "").strip()
        client_jwk = body.get("clientPublicKey")
        iv_raw = body.get("iv")
        ct_raw = body.get("ciphertext")
        if not ticket or not isinstance(client_jwk, dict) or not iv_raw or not ct_raw:
            raise CryptoValidationError("Missing clientPublicKey, ticket, iv, or ciphertext.", status_code=400)

        now_ms = int(time.time() * 1000)
        try:
            t_raw = self._b64_decode(ticket)
            if len(t_raw) < 28:
                raise ValueError("Ticket too short")
            t_iv, t_ct = t_raw[:12], t_raw[12:]
            t_plain = AESGCM(self._ticket_aes_key()).decrypt(t_iv, t_ct, TICKET_AAD)
            t_data = json.loads(t_plain.decode("utf-8"))
            if not isinstance(t_data, dict):
                raise ValueError("Invalid ticket structure")
        except Exception:
            raise CryptoValidationError("Invalid handshake ticket.", status_code=401)

        if int(t_data.get("exp") or 0) < now_ms:
            raise CryptoValidationError("Handshake ticket expired.", status_code=401)

        if not hmac.compare_digest(str(t_data.get("key_id") or ""), str(expected_key_id)):
            raise CryptoValidationError("Handshake ticket does not belong to this API key.", status_code=401)

        client_pub = self._jwk_to_ec_public_key(client_jwk)
        try:
            server_priv = serialization.load_pem_private_key(
                str(t_data.get("priv_pem") or "").encode("ascii"),
                password=None,
            )
            shared_secret = server_priv.exchange(ec.ECDH(), client_pub)
        except Exception as exc:
            raise CryptoValidationError(f"ECDH key agreement failed: {exc}", status_code=401)

        aes_key = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=hashlib.sha256(ticket.encode("utf-8")).digest(),
            info=ECDH_HKDF_INFO,
        ).derive(shared_secret)

        try:
            iv_bytes = self._b64_decode(iv_raw)
            ct_bytes = self._b64_decode(ct_raw)
            if len(iv_bytes) != 12 or len(ct_bytes) < 16:
                raise ValueError("Invalid AES-GCM IV/ciphertext length")
        except Exception as exc:
            raise CryptoValidationError(f"Malformed encrypted payload framing: {exc}", status_code=400)

        try:
            req_plain = AESGCM(aes_key).decrypt(iv_bytes, ct_bytes, f"req:{ticket}".encode("utf-8"))
            req_data = json.loads(req_plain.decode("utf-8"))
            if not isinstance(req_data, dict):
                raise ValueError("Decrypted payload must be JSON object")
        except (InvalidTag, Exception):
            raise CryptoValidationError("Ciphertext or AAD verification failed.", status_code=401)

        try:
            ts_ms = int(req_data.get("ts"))
        except Exception:
            raise CryptoValidationError("Missing or invalid request timestamp.", status_code=400)

        if abs(now_ms - ts_ms) > HANDSHAKE_TTL_MS:
            raise CryptoValidationError("Request timestamp expired.", status_code=401)

        nonce_str = str(req_data.get("nonce") or "").strip()
        if not nonce_str:
            raise CryptoValidationError("Missing request nonce.", status_code=400)

        replay_key = f"{expected_key_id}:{nonce_str}"
        with self._lock:
            expired_keys = [k for k, exp_ts in self._seen_nonces.items() if exp_ts <= now_ms]
            for ek in expired_keys:
                del self._seen_nonces[ek]
            if replay_key in self._seen_nonces:
                raise CryptoValidationError("Replayed nonce detected.", status_code=401)
            self._seen_nonces[replay_key] = now_ms + HANDSHAKE_TTL_MS

        return req_data, aes_key, ticket

    @staticmethod
    def encrypt_ecdh_response(aes_key: bytes, ticket: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Encrypts JSON inference response using session ECDH AES-256-GCM key + `res:{ticket}` AAD."""
        iv = secrets.token_bytes(12)
        plain = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ct = AESGCM(aes_key).encrypt(iv, plain, f"res:{ticket}".encode("utf-8"))
        return {
            "encrypted": True,
            "alg": "AES-256-GCM",
            "iv": base64.b64encode(iv).decode("ascii"),
            "ciphertext": base64.b64encode(ct).decode("ascii"),
        }

    @staticmethod
    def encrypt_with_api_key(raw_secret_key: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Encrypts JSON inference response with HKDF-SHA256(secret_key, salt, info='vt-key-aes256gcm-v1') + AES-256-GCM."""
        salt = secrets.token_bytes(16)
        iv = secrets.token_bytes(12)
        aes_key = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            info=APIKEY_HKDF_INFO,
        ).derive(str(raw_secret_key).encode("utf-8"))
        plain = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ct = AESGCM(aes_key).encrypt(iv, plain, None)
        return {
            "encrypted": True,
            "alg": "HKDF-SHA256-AES-256-GCM",
            "salt": base64.b64encode(salt).decode("ascii"),
            "iv": base64.b64encode(iv).decode("ascii"),
            "ciphertext": base64.b64encode(ct).decode("ascii"),
        }


security_service = SecurityService()
