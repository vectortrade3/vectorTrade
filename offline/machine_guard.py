"""
VectorTrade - Offline Machine-Lock Security Guard
Ensures the heavy Offline ML Scanner, 5-year Data Pipeline, and Flask Control Panel
execute ONLY on the owner's authorized personal Windows laptop (under ANY local user account),
and strictly refuse to boot on cloud VMs (Oracle/AWS/Render) or unauthorized machines.
"""

from __future__ import annotations
import os
import platform
import socket
import subprocess
import sys
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("VectorTrade.MachineGuard")

BASE_DIR = Path(__file__).resolve().parent.parent
_CACHED_SMBIOS_UUID: Optional[str] = None


class OfflineMachineLockError(RuntimeError):
    """Raised when VectorTrade Offline is launched on an unauthorized machine or server."""


def _load_env_file() -> None:
    """Loads .env from project root without overwriting already-exported process vars."""
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(env_path, override=False)
    except Exception:
        # Fallback lightweight parser if python-dotenv is unavailable
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
        except Exception:
            pass


def get_windows_machine_guid() -> str:
    """Reads HKLM\\SOFTWARE\\Microsoft\\Cryptography\\MachineGuid (shared across all Windows accounts)."""
    if platform.system() != "Windows":
        return ""
    try:
        import winreg
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Cryptography",
            0,
            winreg.KEY_READ | winreg.KEY_WOW64_64KEY,
        ) as key:
            val, _ = winreg.QueryValueEx(key, "MachineGuid")
            return str(val).strip()
    except Exception:
        return ""


def get_smbios_uuid() -> str:
    """Reads motherboard SMBIOS UUID on Windows (hardware-bound, identical across OS accounts)."""
    global _CACHED_SMBIOS_UUID
    if _CACHED_SMBIOS_UUID is not None:
        return _CACHED_SMBIOS_UUID
    if platform.system() != "Windows":
        _CACHED_SMBIOS_UUID = ""
        return ""

    uuid_val = ""
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_ComputerSystemProduct).UUID"],
            stderr=subprocess.DEVNULL,
            timeout=4,
            text=True,
        ).strip()
        if out and len(out) >= 8 and not out.lower().startswith("ffff"):
            uuid_val = out
    except Exception:
        pass

    _CACHED_SMBIOS_UUID = uuid_val
    return uuid_val


def get_machine_identity() -> Dict[str, object]:
    """Collects non-user-specific hardware/OS identifiers for this host."""
    os_name = platform.system()
    hostname = (os.environ.get("COMPUTERNAME") or socket.gethostname() or "").strip()
    machine_guid = get_windows_machine_guid()
    smbios_uuid = get_smbios_uuid()
    detected_ids = [x for x in (smbios_uuid, machine_guid) if x]
    return {
        "os": os_name,
        "hostname": hostname,
        "machine_guid": machine_guid,
        "smbios_uuid": smbios_uuid,
        "detected_ids": detected_ids,
    }


def verify_laptop_environment() -> Tuple[bool, str, Dict[str, object]]:
    """
    Validates that the current host matches `.env` OFFLINE_ALLOWED_MACHINE_IDS
    and runs on the authorized Windows laptop (not a cloud server).
    """
    _load_env_file()
    ident = get_machine_identity()

    if ident["os"] != "Windows":
        return (
            False,
            f"VectorTrade Offline is locked to the owner's Windows laptop; detected OS '{ident['os']}' ({ident['hostname']}).",
            ident,
        )

    raw_allowed = os.environ.get("OFFLINE_ALLOWED_MACHINE_IDS", "").strip()
    if not raw_allowed:
        return (
            False,
            "OFFLINE_ALLOWED_MACHINE_IDS is not configured in .env. Refusing to start Offline engine on unverified host.",
            ident,
        )

    allowed_ids = {item.strip().lower() for item in raw_allowed.split(",") if item.strip()}
    detected_lower = {item.strip().lower() for item in ident["detected_ids"] if item}

    if not detected_lower or not (allowed_ids & detected_lower):
        return (
            False,
            f"Machine hardware ID does not match .env OFFLINE_ALLOWED_MACHINE_IDS (host='{ident['hostname']}').",
            ident,
        )

    raw_hosts = os.environ.get("OFFLINE_ALLOWED_HOSTS", "").strip()
    if raw_hosts:
        allowed_hosts = {h.strip().lower() for h in raw_hosts.split(",") if h.strip()}
        if ident["hostname"].lower() not in allowed_hosts:
            return (
                False,
                f"Hostname '{ident['hostname']}' is not in .env OFFLINE_ALLOWED_HOSTS.",
                ident,
            )

    return True, f"Authorized laptop verified ({ident['hostname']}).", ident


def enforce_laptop_only(exit_on_fail: bool = False) -> Dict[str, object]:
    """
    Enforces the offline laptop-only guard.
    Raises OfflineMachineLockError (or exits with code 1 when exit_on_fail=True) if unauthorized.
    """
    ok, msg, ident = verify_laptop_environment()
    if not ok:
        logger.critical(f"[OFFLINE MACHINE GUARD] BLOCKED: {msg}")
        if exit_on_fail:
            print(f"\n[BLOCKED] {msg}\n", file=sys.stderr)
            raise SystemExit(1)
        raise OfflineMachineLockError(msg)
    return ident
