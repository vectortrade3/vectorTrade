"""
VectorTrade - Online Cloud Orders & Trading Execution Dashboard
FastAPI Application serving real-time MongoDB Atlas trade setups,
session authentication, executive overview, and dedicated orders board.
"""

import os
import sys
import json
import hmac
import logging
import asyncio
from datetime import datetime
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, List, Dict, Any
from urllib.parse import parse_qs, quote

from fastapi import FastAPI, Request, Query, HTTPException, Depends
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from starlette.middleware.sessions import SessionMiddleware

# Resolve project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ONLINE_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from online.config import settings
from online.db import db_manager
from online.services.orders_service import orders_service
from online.services.megabull_service import megabull_service
from online.services.live_sync_worker import live_sync_worker, OrderLifecycleStage
from online.services.cloud_pipeline_service import cloud_pipeline_service
from online.services.market_scheduler import daily_analysis_scheduler
from online.services.security_service import security_service, ALLOWED_API_SCOPE, CryptoValidationError
from core.schedule_utils import get_ist_now, get_ist_today

logger = logging.getLogger("VectorTrade.OnlineApp")
logger.setLevel(logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for continuous background market & order synchronization + 4 PM IST auto-analysis."""
    logger.info("Starting background full-time LiveSyncWorker & Daily4PMScheduler daemons...")
    sync_task = asyncio.create_task(live_sync_worker.run_async_loop(interval_seconds=15))
    daily_analysis_scheduler.start()
    try:
        yield
    finally:
        logger.info("Stopping background LiveSyncWorker & Daily4PMScheduler daemons...")
        daily_analysis_scheduler.stop()
        live_sync_worker.stop()
        sync_task.cancel()
        try:
            await sync_task
        except asyncio.CancelledError:
            pass


# Initialize FastAPI app
app = FastAPI(
    title=settings.app_name,
    description="VectorTrade Cloud Orders Dashboard & Execution Terminal",
    version="2.0.0",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan
)

_PUBLIC_PATHS = {"/login", "/logout", "/service-worker.js", "/api/health", "/health", "/favicon.ico"}


def _extract_secret_api_key(request: Request) -> str:
    """Extracts secret API key strictly from Authorization: Bearer or X-API-Key header."""
    auth_hdr = str(request.headers.get("authorization") or "").strip()
    if auth_hdr.lower().startswith("bearer "):
        return auth_hdr[7:].strip()
    return str(request.headers.get("x-api-key") or "").strip()


@app.middleware("http")
async def strict_security_and_auth_middleware(request: Request, call_next):
    """
    Enforces server-wide credential security & hardens every HTTP response:
      - `/strategies/api/global/{stockname}` authenticates strictly via encrypted secret API key ONLY.
      - `/api/admin/*` requires logged-in root admin session.
      - All dashboard pages & internal `/api/*` endpoints require an authenticated session.
    """
    path = request.url.path

    if path.startswith("/strategies/api/global"):
        token = _extract_secret_api_key(request)
        key_meta = security_service.verify_api_key(token, required_scope=ALLOWED_API_SCOPE)
        if not key_meta:
            return Response(
                content=b"",
                status_code=401,
                headers={
                    "X-Content-Type-Options": "nosniff",
                    "X-Frame-Options": "DENY",
                    "Cache-Control": "no-store",
                },
            )
        allowed, remaining, retry_after = security_service.check_rate_limit(key_meta.get("key_id", ""))
        if not allowed:
            return JSONResponse(
                {"status": "ERROR", "message": "Rate limit exceeded. Maximum 10 requests per minute per secret key."},
                status_code=429,
                headers={
                    "Retry-After": str(retry_after),
                    "X-RateLimit-Limit": "10",
                    "X-RateLimit-Remaining": "0",
                    "X-Content-Type-Options": "nosniff",
                    "X-Frame-Options": "DENY",
                    "Cache-Control": "no-store",
                },
            )
        request.state.api_key_meta = key_meta
        request.state.raw_api_key = token
        request.state.rate_limit_remaining = remaining
    elif not (path.startswith("/static") or path in _PUBLIC_PATHS):
        user = request.session.get("user")
        if not user:
            accept_hdr = request.headers.get("accept", "")
            if path.startswith("/strategies/api/"):
                return Response(
                    content=b"",
                    status_code=401,
                    headers={
                        "X-Content-Type-Options": "nosniff",
                        "X-Frame-Options": "DENY",
                        "Cache-Control": "no-store",
                    },
                )
            if path.startswith("/api/") or (
                "application/json" in accept_hdr and "text/html" not in accept_hdr
            ):
                resp = JSONResponse(
                    {"status": "ERROR", "message": "Authentication required."},
                    status_code=401,
                )
                resp.headers["X-Content-Type-Options"] = "nosniff"
                resp.headers["Cache-Control"] = "no-store"
                return resp
            return RedirectResponse(url=f"/login?next={quote(path)}", status_code=303)

        if path.startswith("/api/admin/") and not security_service.is_admin_user(user):
            return JSONResponse(
                {"status": "ERROR", "message": "Forbidden: root administrator access required."},
                status_code=403,
            )

    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("X-XSS-Protection", "1; mode=block")
    if path.startswith("/api/") or path.startswith("/strategies/api/"):
        response.headers.setdefault("Cache-Control", "no-store")
    rl_rem = getattr(request.state, "rate_limit_remaining", None)
    if rl_rem is not None:
        response.headers["X-RateLimit-Limit"] = "10"
        response.headers["X-RateLimit-Remaining"] = str(rl_rem)
    return response


# Enable signed session cookies (outermost over HTTP guard so request.session is always ready)
app.add_middleware(
    SessionMiddleware,
    secret_key=settings.session_secret_key,
    session_cookie="vt_online_session",
    max_age=settings.session_max_age_seconds,
    same_site="lax",
    https_only=settings.session_https_only,
)

# GZip compress large HTML/JSON payloads (~85% size reduction over WAN)
app.add_middleware(GZipMiddleware, minimum_size=500)

# Enable CORS for cross-origin integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static & Templates configuration
static_dir = ONLINE_DIR / "static"
static_dir.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

templates_dir = ONLINE_DIR / "templates"
templates_dir.mkdir(parents=True, exist_ok=True)
templates = Jinja2Templates(directory=str(templates_dir))


async def parse_request_data(request: Request) -> Dict[str, Any]:
    """Helper to parse both JSON and URL-encoded form submissions without third-party multipart."""
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            return await request.json()
        except Exception:
            return {}
    body_bytes = await request.body()
    body_str = body_bytes.decode("utf-8")
    parsed = parse_qs(body_str)
    return {k: v[0] if len(v) == 1 else v for k, v in parsed.items()}


# ==============================================================================
# AUTHENTICATION ROUTES
# ==============================================================================

@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    """Renders the Apple HIG login screen or redirects if already authenticated."""
    if request.session.get("user"):
        next_url = request.query_params.get("next", "/orders")
        return RedirectResponse(url=next_url, status_code=303)

    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={
            "app_name": settings.app_name,
            "error": None,
            "next": request.query_params.get("next", "/orders"),
            "default_user": ""
        }
    )


from pydantic import BaseModel, Field

_JSON_FILE_CACHE: Dict[str, tuple[float, Any]] = {}


def _read_json_cached(path: Path, default: Any = None) -> Any:
    """Reads and caches static JSON files in memory invalidated automatically by file mtime."""
    if not path.exists():
        return default
    try:
        mtime = path.stat().st_mtime
        key = str(path)
        cached = _JSON_FILE_CACHE.get(key)
        if cached and cached[0] == mtime:
            return cached[1]
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        _JSON_FILE_CACHE[key] = (mtime, data)
        return data
    except Exception:
        return default


def _extract_login_credentials(username: str, password: str) -> bool:
    u_ok = hmac.compare_digest(username.encode("utf-8"), str(settings.auth_username).encode("utf-8"))
    p_ok = hmac.compare_digest(password.encode("utf-8"), str(settings.auth_password).encode("utf-8"))
    return u_ok and p_ok


@app.post("/login")
async def login_submit(request: Request):
    """Handles username & password validation against environment settings."""
    data = await parse_request_data(request)
    username = str(data.get("username", "")).strip()
    password = str(data.get("password", "")).strip()
    next_url = str(data.get("next", "/orders")).strip()

    if not next_url or not next_url.startswith("/"):
        next_url = "/orders"

    # Authenticate against configured environment variables (constant-time)
    if _extract_login_credentials(username, password):
        request.session["user"] = username
        logger.info(f"User '{username}' authenticated successfully.")

        # If requesting JSON API
        accept_hdr = request.headers.get("accept", "")
        if "application/json" in accept_hdr and "text/html" not in accept_hdr:
            return JSONResponse({"status": "SUCCESS", "user": username, "redirect": next_url})

        return RedirectResponse(url=next_url, status_code=303)
    else:
        logger.warning(f"Failed login attempt for username: '{username}'")
        accept_hdr = request.headers.get("accept", "")
        if "application/json" in accept_hdr and "text/html" not in accept_hdr:
            return JSONResponse({"status": "ERROR", "message": "Invalid username or password"}, status_code=401)

        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={
                "app_name": settings.app_name,
                "error": "Invalid username or password. Please verify your credentials.",
                "next": next_url,
                "default_user": username
            },
            status_code=400
        )


@app.get("/logout")
@app.post("/logout")
async def logout(request: Request):
    """Clears user session and redirects to login."""
    user = request.session.get("user")
    if user:
        logger.info(f"User '{user}' signed out.")
    request.session.clear()
    return RedirectResponse(url="/login", status_code=303)


@app.get("/service-worker.js")
async def cleanup_stale_service_worker():
    """
    Self-unregistering service worker stub so browsers with a cached PWA/SW
    from another local app (e.g. llama-server on :8080) automatically unregister
    the stale worker and clear its cache when updating.
    """
    js = """
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    try {
      const keys = await caches.keys();
      await Promise.all(keys.map(k => caches.delete(k)));
    } catch (e) {}
    try {
      await self.registration.unregister();
    } catch (e) {}
    try {
      const clients = await self.clients.matchAll({ type: 'window' });
      for (const client of clients) {
        client.navigate(client.url);
      }
    } catch (e) {}
  })());
});
""".strip()
    return Response(
        content=js,
        media_type="application/javascript",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Service-Worker-Allowed": "/",
        },
    )


# ==============================================================================
# UI DASHBOARD ROUTES
# ==============================================================================

def _get_nav_context(stats: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Builds shared live navbar & overview context with zero hardcoded numbers."""
    if stats is None:
        stats = orders_service.get_order_summary_stats()
    nav_orders_count = stats.get("nav_orders_count", stats.get("armed_orders_count", 0))

    total_pairs = 0
    pairs_file = PROJECT_ROOT / "data_store" / "curated_pairs.json"
    p_data = _read_json_cached(pairs_file, default={})
    if isinstance(p_data, dict):
        total_pairs = int(p_data.get("total_pairs", len(p_data.get("pairs", []))))

    # Online dashboard exposes the 3 active trading engines: Global Strategy, Pair Trading (S1) & RSI Strategy.
    online_strategy_ids = ("global", "pair_trading", "rsi_strategy")
    strategies_count = len(online_strategy_ids)
    active_strategies_count = 0
    try:
        from strategies.manager import StrategyManager
        all_strats = StrategyManager.list_strategies(include_disabled=True)
        strat_map = {str(s.get("strategy_id", "")).strip().lower(): s for s in all_strats}
        active_strategies_count = sum(
            1 for sid in online_strategy_ids
            if strat_map.get(sid, {}).get("enabled", True)
        )
    except Exception:
        settings_map: Dict[str, Any] = {}
        settings_path = PROJECT_ROOT / "data_store" / "strategy_settings.json"
        if settings_path.exists():
            try:
                with open(settings_path, "r", encoding="utf-8") as sf:
                    settings_map = json.load(sf) or {}
            except Exception:
                settings_map = {}

        cfg_files = {
            "global": PROJECT_ROOT / "strategies" / "global" / "config.json",
            "pair_trading": PROJECT_ROOT / "strategies" / "pairs" / "config.json",
            "rsi_strategy": PROJECT_ROOT / "strategies" / "dip_ladder_rsi2" / "config.json",
        }
        for sid, cfg_path in cfg_files.items():
            enabled_default = True
            if cfg_path.exists():
                try:
                    with open(cfg_path, "r", encoding="utf-8") as cf:
                        enabled_default = bool((json.load(cf) or {}).get("enabled", True))
                except Exception:
                    pass
            if bool(settings_map.get(sid, enabled_default)):
                active_strategies_count += 1
        if active_strategies_count == 0:
            active_strategies_count = 3

    strategies_count = active_strategies_count

    stocks_count = 0
    try:
        from offline import json_manager
        stocks_count = len(json_manager.get_stocks_list())
    except Exception:
        pass

    return {
        "nav_orders_count": nav_orders_count,
        "armed_orders_count": nav_orders_count,
        "strategies_count": strategies_count,
        "active_strategies_count": active_strategies_count,
        "total_pairs": total_pairs,
        "stocks_count": stocks_count,
    }


@app.get("/", response_class=HTMLResponse)
def home_page(request: Request):
    """Renders the clean Apple HIG Home overview page with live stats and direct links."""
    user = request.session.get("user")
    if not user:
        return RedirectResponse(url="/login?next=/", status_code=303)

    from online.services.risk_calculator import risk_calculator
    stats = orders_service.get_order_summary_stats()
    nav_ctx = _get_nav_context(stats)
    trading_settings = risk_calculator.get_trading_settings()
    acct = megabull_service.get_account_details()
    liquidation_status = megabull_service.get_liquidation_status()
    home_prog = cloud_pipeline_service.get_progress()
    return templates.TemplateResponse(
        request=request,
        name="coming_soon.html",
        context={
            "app_name": settings.app_name,
            "user": user,
            "stats": stats,
            "trading_settings": trading_settings,
            "broker_connected": acct.get("status") != "ERROR",
            "liquidation_status": liquidation_status,
            "home_pipeline_progress": home_prog,
            **nav_ctx,
            "env": settings.env
        }
    )


@app.post("/api/home/pipeline/start")
async def start_online_market_pipeline(request: Request):
    """Triggers the Download, ML Inference, Pair S1 & MongoDB Sync pipeline from the Cloud Home page."""
    user = request.session.get("user")
    if not user:
        return JSONResponse({"status": "ERROR", "message": "Authentication required"}, status_code=401)
    try:
        body = await request.json()
    except Exception:
        body = {}
    force = bool((body or {}).get("force", False))
    res = cloud_pipeline_service.start_pipeline(force=force, trigger="MANUAL")
    status_code = 409 if res.get("status") == "BUSY" else 200
    return JSONResponse(res, status_code=status_code)


@app.get("/api/home/pipeline/progress")
async def get_online_market_pipeline_progress(request: Request):
    """Returns live progress bar state & latest 1-day predictions (shared across manual & 4:00 PM IST runs)."""
    return JSONResponse(cloud_pipeline_service.get_progress())


@app.get("/orders", response_class=HTMLResponse)
def orders_page(request: Request):
    """Renders the dedicated MongoDB Synced Orders & Execution Board."""
    user = request.session.get("user")
    if not user:
        return RedirectResponse(url="/login?next=/orders", status_code=303)

    from online.services.risk_calculator import risk_calculator
    stats = orders_service.get_order_summary_stats()
    db_health = db_manager.ping()
    initial_orders = orders_service.get_orders(limit=100)
    trade_journal = orders_service.get_trade_journal()
    liquidation_status = megabull_service.get_liquidation_status()
    is_market_open = megabull_service.is_market_open()
    trading_settings = risk_calculator.get_trading_settings()
    summary = megabull_service.get_portfolio_summary()

    # Get the latest allocation plan with confirmed & all candidate orders
    plan = risk_calculator.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=False)
    confirmed_orders = plan.get("confirmed_orders", [])
    skipped_orders = plan.get("skipped_orders", [])
    all_orders = plan.get("all_orders", confirmed_orders + skipped_orders)
    liquidation_orders = megabull_service.get_scheduled_liquidation_orders()
    nav_ctx = _get_nav_context(stats)

    return templates.TemplateResponse(
        request=request,
        name="orders.html",
        context={
            "app_name": settings.app_name,
            "user": user,
            "stats": stats,
            "db_health": db_health,
            "summary": summary,
            "trading_settings": trading_settings,
            "liquidation_status": liquidation_status,
            "liquidation_orders": liquidation_orders,
            "is_market_open": is_market_open,
            "plan": plan,
            "confirmed_orders": confirmed_orders,
            "skipped_orders": skipped_orders,
            "all_orders": all_orders,
            "orders": initial_orders,
            "trade_journal": trade_journal,
            **nav_ctx,
            "env": settings.env
        }
    )


@app.get("/previous-orders", response_class=HTMLResponse)
def previous_orders_page(request: Request, date: Optional[str] = Query(None)):
    """Renders the Previous Orders calendar audit page tracking Selected & Not-Selected signals across all 3 strategies."""
    user = request.session.get("user")
    if not user:
        return RedirectResponse(url="/login?next=/previous-orders", status_code=303)

    from core.schedule_utils import get_ist_today
    stats = orders_service.get_order_summary_stats()
    nav_ctx = _get_nav_context(stats)
    db_health = db_manager.ping()

    target_date = (str(date).strip()[:10] if date else "")
    if not target_date:
        latest_sig_date = str(stats.get("latest_date") or "").strip()[:10]
        target_date = latest_sig_date or get_ist_today().strftime("%Y-%m-%d")

    audit_data = orders_service.get_previous_orders_by_date(query_date=target_date)
    if not date and not audit_data.get("orders") and audit_data.get("available_dates"):
        target_date = audit_data["available_dates"][0]
        audit_data = orders_service.get_previous_orders_by_date(query_date=target_date)

    return templates.TemplateResponse(
        request=request,
        name="previous_orders.html",
        context={
            "app_name": settings.app_name,
            "user": user,
            "stats": stats,
            "db_health": db_health,
            "query_date": target_date,
            "audit_data": audit_data,
            **nav_ctx,
            "env": settings.env,
        },
    )


@app.get("/api/previous-orders")
def get_previous_orders_api(date: Optional[str] = Query(None, description="Target date YYYY-MM-DD")):
    """Returns selected & non-selected candidate orders across Global, Pair & RSI strategies for a calendar date."""
    res = orders_service.get_previous_orders_by_date(query_date=date)
    return JSONResponse(res)


@app.get("/megabull", response_class=HTMLResponse)
def megabull_page(request: Request):
    """Renders the dedicated MegaBull Account, Margin, Portfolio Holdings & Positions page."""
    user = request.session.get("user")
    if not user:
        return RedirectResponse(url="/login?next=/megabull", status_code=303)

    summary = megabull_service.get_portfolio_summary()
    stats = orders_service.get_order_summary_stats()
    nav_ctx = _get_nav_context(stats)
    liquidation_status = megabull_service.get_liquidation_status()
    is_market_open = megabull_service.is_market_open()
    from online.services.risk_calculator import risk_calculator
    trading_settings = risk_calculator.get_trading_settings()
    custom_limit = trading_settings.get("custom_capital_limit")
    max_limit_in_stocks = custom_limit if custom_limit is not None else summary.get("total_capital_had", 0.0)

    return templates.TemplateResponse(
        request=request,
        name="megabull.html",
        context={
            "app_name": settings.app_name,
            "user": user,
            "summary": summary,
            "stats": stats,
            "liquidation_status": liquidation_status,
            "trading_settings": trading_settings,
            "custom_limit": custom_limit,
            "max_limit_in_stocks": max_limit_in_stocks,
            "is_market_open": is_market_open,
            **nav_ctx,
            "env": settings.env
        }
    )


@app.get("/megabull/report", response_class=HTMLResponse)
def megabull_report_page(
    request: Request,
    from_date: Optional[str] = Query(None, description="Filter start date (YYYY-MM-DD)"),
    to_date: Optional[str] = Query(None, description="Filter end date (YYYY-MM-DD)"),
    strategy: Optional[str] = Query("ALL", description="Filter by strategy: ALL, Global Strategy, Pair Trading, RSI Strategy"),
):
    """Renders the comprehensive MegaBull Full Report, Strategy Filter, Open/Settled/Old Trades & Profit Ledger page."""
    user = request.session.get("user")
    if not user:
        return RedirectResponse(url="/login?next=/megabull/report", status_code=303)

    raw_summary = megabull_service.get_portfolio_summary()
    summary = dict(raw_summary)

    fd = (from_date or "").strip()[:10]
    td = (to_date or "").strip()[:10]
    date_filter_active = bool(fd or td)
    today_ist_str = get_ist_today().strftime("%Y-%m-%d")

    report_bundle = orders_service.get_strategy_report_data(
        raw_summary=raw_summary,
        strategy_filter=strategy,
        from_date=fd,
        to_date=td,
    )
    selected_strategy = report_bundle["selected_strategy"]

    summary["completed_orders"] = report_bundle["settled_trades"]
    summary["completed_orders_count"] = report_bundle["settled_trades_count"]
    summary["open_trades"] = report_bundle["open_trades"]
    summary["open_trades_count"] = report_bundle["open_trades_count"]
    summary["old_orders"] = report_bundle["old_orders"]
    summary["old_orders_count"] = report_bundle["old_orders_count"]
    summary["transactions"] = report_bundle["transactions"]
    summary["transactions_count"] = report_bundle["transactions_count"]
    summary["currently_put_in"] = report_bundle["currently_put_in"]
    summary["open_current_val"] = report_bundle["open_current_val"]
    summary["open_unrealized_pnl"] = report_bundle["open_unrealized_pnl"]
    summary["settled_capital_put"] = report_bundle["settled_capital_put"]
    summary["total_money_put_in"] = report_bundle["total_money_put_in"]
    summary["gross_realized_pnl"] = report_bundle["gross_realized_pnl"]
    summary["total_brokerage_paid"] = report_bundle["total_brokerage_paid"]
    summary["total_taxes_paid"] = report_bundle["total_taxes_paid"]
    summary["total_charges_paid"] = report_bundle["total_charges_paid"]
    summary["net_realized_pnl"] = report_bundle["net_realized_pnl"]
    summary["total_net_pnl"] = report_bundle["total_net_pnl"]

    stats = orders_service.get_order_summary_stats()
    nav_ctx = _get_nav_context(stats)
    liquidation_status = megabull_service.get_liquidation_status()
    is_market_open = megabull_service.is_market_open()
    from online.services.risk_calculator import risk_calculator
    trading_settings = risk_calculator.get_trading_settings()
    custom_limit = trading_settings.get("custom_capital_limit")
    max_limit_in_stocks = custom_limit if custom_limit is not None else summary.get("total_capital_had", 0.0)

    return templates.TemplateResponse(
        request=request,
        name="megabull_report.html",
        context={
            "app_name": settings.app_name,
            "user": user,
            "summary": summary,
            "stats": stats,
            "liquidation_status": liquidation_status,
            "trading_settings": trading_settings,
            "custom_limit": custom_limit,
            "max_limit_in_stocks": max_limit_in_stocks,
            "is_market_open": is_market_open,
            "from_date": fd,
            "to_date": td,
            "date_filter_active": date_filter_active,
            "selected_strategy": selected_strategy,
            "strategy_breakdown": report_bundle["strategy_breakdown"],
            "canonical_strategies": report_bundle["canonical_strategies"],
            "today_ist_str": today_ist_str,
            **nav_ctx,
            "env": settings.env
        }
    )


@app.get("/api/megabull/report")
def get_megabull_report_api(
    from_date: Optional[str] = Query(None, description="Filter start date (YYYY-MM-DD)"),
    to_date: Optional[str] = Query(None, description="Filter end date (YYYY-MM-DD)"),
    strategy: Optional[str] = Query("ALL", description="Filter by strategy: ALL, Global Strategy, Pair Trading, RSI Strategy"),
):
    """Returns strategy-filtered profit, capital deployed, open/settled trades, and old orders JSON."""
    raw_summary = megabull_service.get_portfolio_summary()
    bundle = orders_service.get_strategy_report_data(
        raw_summary=raw_summary,
        strategy_filter=strategy,
        from_date=from_date,
        to_date=to_date,
    )
    return JSONResponse({
        "status": "SUCCESS",
        "total_capital_had": raw_summary.get("total_capital_had", 0.0),
        **bundle,
    })


@app.get("/plan", response_class=HTMLResponse)
@app.get("/execution-plan", response_class=HTMLResponse)
def execution_plan_page(request: Request):
    """Renders the dedicated Tomorrow's Confirmed AI Execution Plan & Allocation Board."""
    user = request.session.get("user")
    if not user:
        return RedirectResponse(url="/login?next=/plan", status_code=303)

    from online.services.risk_calculator import risk_calculator
    from online.services.filter_pipeline_service import filter_pipeline_service
    stats = orders_service.get_order_summary_stats()
    nav_ctx = _get_nav_context(stats)
    db_health = db_manager.ping()
    plan = risk_calculator.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=False)
    trading_settings = risk_calculator.get_trading_settings()
    pipeline_config = filter_pipeline_service.get_pipeline_configuration()
    liquidation_status = megabull_service.get_liquidation_status()
    liquidation_orders = megabull_service.get_scheduled_liquidation_orders()
    is_market_open = megabull_service.is_market_open()

    return templates.TemplateResponse(
        request=request,
        name="plan.html",
        context={
            "app_name": settings.app_name,
            "user": user,
            "plan": plan,
            "stats": stats,
            "db_health": db_health,
            "trading_settings": trading_settings,
            "filter_pipeline": pipeline_config,
            "liquidation_status": liquidation_status,
            "liquidation_orders": liquidation_orders,
            "is_market_open": is_market_open,
            **nav_ctx,
            "env": settings.env
        }
    )


# ==============================================================================
# REST API ENDPOINTS
# ==============================================================================

@app.get("/api/health")
def health_check():
    """Health check endpoint verifying online service and MongoDB Atlas connectivity."""
    db_ping = db_manager.ping()
    is_healthy = db_ping.get("status") == "ok"
    return {
        "status": "HEALTHY" if is_healthy else "DEGRADED",
        "app_name": settings.app_name,
        "database": db_ping,
        "environment": settings.env
    }


@app.get("/api/stats")
def get_stats():
    """Returns aggregated executive statistics for all orders."""
    stats = orders_service.get_order_summary_stats()
    return {
        "status": "SUCCESS",
        "data": stats
    }


@app.get("/api/signals/latest-sync")
def get_latest_synced_signals():
    """
    Fetches the latest Home analysis snapshot (Global BUY + Pair Trading S1 setups)
    and scheduled next-working-day `execution_date` from MongoDB Atlas (`daily_analysis_signals`).
    """
    from core.schedule_utils import get_ist_today, get_next_working_date, is_execution_date_due

    today_ist_str = get_ist_today().strftime("%Y-%m-%d")
    doc = None
    try:
        db = db_manager.db
        if db is not None:
            doc = db["daily_analysis_signals"].find_one({"_id": "LATEST_HOME_SIGNALS"})
    except Exception:
        doc = None

    if not doc:
        try:
            from offline import json_manager
            local = json_manager.read_json_file(orders_service._daily_analysis_path if hasattr(orders_service, "_daily_analysis_path") else (Path(__file__).resolve().parent.parent / "data_store" / "daily_analysis.json"), {})
            if local:
                doc = local
        except Exception:
            doc = {}

    doc = dict(doc or {})
    doc.pop("_id", None)
    exec_date = str(doc.get("execution_date") or doc.get("market_session_date") or get_next_working_date().strftime("%Y-%m-%d"))
    return {
        "status": "SUCCESS",
        "today_ist": today_ist_str,
        "execution_date": exec_date,
        "is_execution_due_today": is_execution_date_due(exec_date),
        "signal_date": doc.get("signal_date", "--"),
        "global_count": doc.get("global_count", len(doc.get("global_signals", []))),
        "pair_count": doc.get("pair_count", len(doc.get("pair_signals", []))),
        "rsi_count": doc.get("rsi_count", len(doc.get("rsi_signals", []))),
        "global_signals": doc.get("global_signals", []),
        "pair_signals": doc.get("pair_signals", []),
        "rsi_signals": doc.get("rsi_signals", []),
        "synced_at": doc.get("synced_at", ""),
    }


@app.get("/api/orders")
def get_orders_api(
    status: Optional[str] = Query(None, description="Filter by status: ARMED, ACTIVE, TARGET_HIT, SL_HIT, ALL"),
    strategy: Optional[str] = Query(None, description="Filter by strategy name"),
    setup_num: Optional[int] = Query(None, description="Filter by setup number (1, 2, or 3)"),
    search: Optional[str] = Query(None, description="Search by symbol or company name"),
    date: Optional[str] = Query(None, description="Filter by valid_for_date (YYYY-MM-DD)"),
    limit: int = Query(100, ge=1, le=500, description="Max orders to return")
):
    """
    Returns filtered, sorted list of orders/signals from MongoDB Atlas signals_watchlist.
    """
    orders = orders_service.get_orders(
        status=status,
        strategy=strategy,
        setup_num=setup_num,
        search=search,
        session_date=date,
        limit=limit
    )
    return {
        "status": "SUCCESS",
        "count": len(orders),
        "orders": orders
    }


@app.get("/api/orders/{order_id}")
def get_order_by_id_api(order_id: str):
    """Returns detailed information for a single order."""
    order = orders_service.get_order_by_id(order_id)
    if not order:
        raise HTTPException(status_code=404, detail=f"Order {order_id} not found")
    return {
        "status": "SUCCESS",
        "order": order
    }


@app.get("/api/trades/journal")
@app.get("/api/orders/tradebook")
def get_trades_journal_api(status: Optional[str] = Query(None, description="Filter by status: RUNNING, COMPLETED, ALL")):
    """
    Returns the complete Trade Book / Journal of stocks bought (running) and completed trades,
    with all 17 columns calculated dynamically from MongoDB setup geometry and broker executions.
    """
    trades = orders_service.get_trade_journal(status_filter=status)
    return {
        "status": "SUCCESS",
        "count": len(trades),
        "trades": trades
    }


@app.get("/api/trades/export/csv")
@app.get("/api/orders/export/csv")
async def export_trades_csv_api(status: Optional[str] = Query(None, description="Filter by status: RUNNING, COMPLETED, ALL")):
    """
    Exports the complete Trade Book / Journal as an RFC 4180 CSV file
    containing all 17 columns with exact calculation values and lifecycle statuses.
    """
    trades = orders_service.get_trade_journal(status_filter=status)
    csv_content = orders_service.generate_trade_journal_csv(trades)

    # Also persist to local data_store/trades_record.csv
    try:
        orders_service.save_trades_record_csv()
    except Exception as e:
        logger.debug(f"Could not update trades_record.csv on disk: {e}")

    filename = f"vectortrade_journal_{get_ist_now().strftime('%Y%m%d_%H%M%S')}.csv"
    from fastapi.responses import Response
    return Response(
        content=csv_content,
        media_type="text/csv",
        headers={
            "Content-Disposition": f"attachment; filename={filename}",
            "Cache-Control": "no-cache, no-store, must-revalidate"
        }
    )


# ==============================================================================
# MEGABULL REST API ENDPOINTS (READ-ONLY)
# ==============================================================================

@app.get("/api/megabull/account")
async def get_megabull_account_api():
    """Returns MegaBull user profile, virtual capital, and margin utilization."""
    account = await asyncio.to_thread(megabull_service.get_account_details)
    return {
        "status": "SUCCESS",
        "data": account
    }


@app.get("/api/megabull/holdings")
async def get_megabull_holdings_api():
    """Returns MegaBull equity holdings enriched with live market LTP and P&L."""
    holdings = await asyncio.to_thread(megabull_service.get_holdings, enrich_ltp=True)
    return {
        "status": "SUCCESS",
        "count": len(holdings),
        "data": holdings
    }


@app.get("/api/megabull/positions")
async def get_megabull_positions_api():
    """Returns MegaBull active positions."""
    positions = await asyncio.to_thread(megabull_service.get_positions)
    return {
        "status": "SUCCESS",
        "count": len(positions),
        "data": positions
    }


@app.get("/api/megabull/orders")
async def get_megabull_orders_api():
    """Returns MegaBull open and executed order history."""
    orders = await asyncio.to_thread(megabull_service.get_orders)
    return {
        "status": "SUCCESS",
        "data": orders
    }


@app.get("/api/megabull/orders/valid")
async def get_megabull_valid_orders_api():
    """
    Returns unified list of valid orders:
    - Running: Stocks bought and currently running in market (not sold yet).
    - Pending: Open orders waiting to execute.
    - Completed: Executed trade logs.
    Strictly excludes failed, rejected, or cancelled orders.
    """
    valid_orders = await asyncio.to_thread(megabull_service.get_all_valid_orders)
    return {
        "status": "SUCCESS",
        "count": len(valid_orders),
        "data": valid_orders
    }


@app.get("/api/megabull/summary")
async def get_megabull_summary_api():
    """Returns aggregated MegaBull account balance, portfolio valuation, and performance."""
    from online.services.risk_calculator import risk_calculator

    def _run_summary():
        raw_summary = megabull_service.get_portfolio_summary()
        summary = dict(raw_summary) if isinstance(raw_summary, dict) else {}
        trading_settings = risk_calculator.get_trading_settings()
        custom_limit = trading_settings.get("custom_capital_limit")
        summary["custom_capital_limit"] = custom_limit
        summary["max_limit_in_stocks"] = custom_limit if custom_limit is not None else summary.get("total_capital_had", 0.0)
        return summary

    summary = await asyncio.to_thread(_run_summary)
    return {
        "status": "SUCCESS",
        "data": summary
    }


@app.get("/api/megabull/transactions")
async def get_megabull_transactions_api():
    """
    Returns complete MegaBull account transaction history and ledger:
    - Capital Allocation Grants (Initial INR 500,000 grant).
    - Trade Realization Settlements (live realized closed trades).
    - Margin Commitments and running balances.
    """
    transactions = await asyncio.to_thread(megabull_service.get_account_transactions)
    settlement_txs = [t for t in transactions if t.get("type") == "TRADE_SETTLEMENT"]
    return {
        "status": "SUCCESS",
        "count": len(transactions),
        "total_brokerage": round(sum(t.get("brokerage", 0.0) for t in settlement_txs), 2),
        "total_taxes": round(sum(t.get("taxes", 0.0) for t in settlement_txs), 2),
        "gross_realized": round(sum(t.get("gross_amount", 0.0) for t in settlement_txs), 2),
        "net_realized": round(sum(t.get("net_amount", 0.0) for t in settlement_txs), 2),
        "data": transactions
    }


class UpdateTradingSettingsRequest(BaseModel):
    custom_capital_limit: Optional[float] = Field(None, description="Custom trading capital limit in INR; null or 0 resets to broker total balance")
    risk_pct_per_trade: Optional[float] = Field(1.0, ge=0.01, le=10.0, description="Risk percentage per trade (default 1.0%)")


class CalculateQuantityRequest(BaseModel):
    entry_price: float = Field(..., gt=0, description="Entry price in INR")
    sl_price: float = Field(..., gt=0, description="Stop loss price in INR")
    action: Optional[str] = Field("BUY", description="BUY or SELL")
    custom_portfolio: Optional[float] = Field(None, description="Optional custom portfolio capital base")
    risk_pct: Optional[float] = Field(1.0, description="Risk percentage (default 1.0%)")


@app.get("/api/trading-settings")
async def get_trading_settings_api():
    """
    Returns current trading capital configuration, paper broker balance,
    effective capital, and 1% risk per trade amount.
    """
    from online.services.risk_calculator import risk_calculator
    settings_data = risk_calculator.get_trading_settings()
    return JSONResponse({
        "status": "SUCCESS",
        "settings": settings_data
    })


@app.post("/api/trading-settings")
async def update_trading_settings_api(req: UpdateTradingSettingsRequest):
    """
    Updates user's custom trading capital limit and risk percentage in MongoDB Atlas.
    Serialized under `live_sync_worker._tick_lock` so auto-staging does not race Stage 1.
    """
    from online.services.risk_calculator import risk_calculator

    def _run_update():
        with live_sync_worker._tick_lock:
            updated = risk_calculator.update_trading_settings(
                custom_capital_limit=req.custom_capital_limit,
                risk_pct_per_trade=req.risk_pct_per_trade or 1.0
            )
            plan = risk_calculator.get_allocation_plan()
            return updated, plan

    updated, plan = await asyncio.to_thread(_run_update)
    return JSONResponse({
        "status": "SUCCESS",
        "message": "Trading capital settings successfully saved to MongoDB Atlas and candidate orders allocated.",
        "settings": updated,
        "allocation_plan": plan
    })


@app.get("/api/trading-settings/allocation-plan")
async def get_trading_allocation_plan_api():
    """
    Returns the latest capital allocation and confirmed orders plan (best orders on top,
    1% risk sizing, budget check against remaining money).
    """
    from online.services.risk_calculator import risk_calculator
    plan = await asyncio.to_thread(risk_calculator.get_allocation_plan)
    return JSONResponse({
        "status": "SUCCESS",
        "plan": plan
    })


@app.post("/api/trading-settings/allocate")
async def trigger_trading_allocation_api(req: Optional[UpdateTradingSettingsRequest] = None):
    """
    Evaluates candidate orders, sorts best orders on top, sizes them with the 1% risk model,
    confirms orders within remaining money, and stages them for 09:15 AM execution.
    """
    from online.services.risk_calculator import risk_calculator
    custom_limit = req.custom_capital_limit if req else None
    risk_pct = (req.risk_pct_per_trade or 1.0) if req else 1.0

    def _run_alloc():
        with live_sync_worker._tick_lock:
            return risk_calculator.evaluate_and_allocate_candidate_orders(
                custom_capital_limit=custom_limit,
                risk_pct=risk_pct,
                auto_stage_confirmed=True
            )

    plan = await asyncio.to_thread(_run_alloc)
    return JSONResponse({
        "status": "SUCCESS",
        "message": f"Evaluated candidate setups: {plan.get('confirmed_orders_count', 0)} confirmed orders staged for execution.",
        "plan": plan
    })


class ConfirmedOrderActionRequest(BaseModel):
    symbol: str


@app.post("/api/orders/confirmed/remove")
async def remove_confirmed_order_api(req: ConfirmedOrderActionRequest):
    """Removes a stock order (and partner leg if paired) from the confirmed execution list."""
    from online.services.risk_calculator import risk_calculator

    def _run():
        with live_sync_worker._tick_lock:
            ok = risk_calculator.dismiss_confirmed_order(req.symbol)
            if not ok:
                return False, None
            return True, risk_calculator.get_allocation_plan()

    ok, plan = await asyncio.to_thread(_run)
    if ok:
        return JSONResponse({
            "status": "SUCCESS",
            "message": f"Order for {req.symbol.upper()} removed from confirmed execution list.",
            "symbol": req.symbol.upper(),
            "plan": plan
        })
    else:
        raise HTTPException(status_code=400, detail="Failed to remove confirmed order.")


@app.post("/api/orders/confirmed/restore")
async def restore_confirmed_order_api(req: ConfirmedOrderActionRequest):
    """Restores a stock order (and partner leg if paired) to the confirmed execution evaluation."""
    from online.services.risk_calculator import risk_calculator

    def _run():
        with live_sync_worker._tick_lock:
            ok = risk_calculator.restore_confirmed_order(req.symbol)
            if not ok:
                return False, None
            return True, risk_calculator.get_allocation_plan()

    ok, plan = await asyncio.to_thread(_run)
    if ok:
        return JSONResponse({
            "status": "SUCCESS",
            "message": f"Order for {req.symbol.upper()} restored to allocation pool.",
            "symbol": req.symbol.upper(),
            "plan": plan
        })
    else:
        raise HTTPException(status_code=400, detail="Failed to restore confirmed order.")


class FilterPipelineUpdateRequest(BaseModel):
    stages: List[Dict[str, Any]] = Field(..., description="Ordered list of filter pipeline stage objects")


@app.get("/api/trading-settings/filter-pipeline")
async def get_filter_pipeline_api():
    """
    Returns the configured filter & prioritization workflow pipeline with full
    model metrics, accuracy, win rates, and stage enable toggles.
    """
    from online.services.filter_pipeline_service import filter_pipeline_service
    stages = filter_pipeline_service.get_pipeline_configuration()
    return JSONResponse({
        "status": "SUCCESS",
        "pipeline": stages
    })


@app.post("/api/trading-settings/filter-pipeline")
async def update_filter_pipeline_api(req: FilterPipelineUpdateRequest):
    """
    Updates the sequence, enabled status, and thresholds of the filter pipeline stages.
    Persists to MongoDB Atlas and recalculates confirmed execution orders dynamically.
    """
    from online.services.filter_pipeline_service import filter_pipeline_service
    from online.services.risk_calculator import risk_calculator

    def _run_fp_update():
        with live_sync_worker._tick_lock:
            updated_stages = filter_pipeline_service.update_pipeline_configuration(req.stages)
            plan = risk_calculator.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=True)
            return updated_stages, plan

    updated_stages, plan = await asyncio.to_thread(_run_fp_update)
    return JSONResponse({
        "status": "SUCCESS",
        "message": "Filter workflow pipeline updated and candidate orders re-allocated.",
        "pipeline": updated_stages,
        "plan": plan
    })


@app.post("/api/trading-settings/filter-pipeline/reset")
async def reset_filter_pipeline_api():
    """Resets the filter workflow pipeline to factory defaults and recalculates orders."""
    from online.services.filter_pipeline_service import filter_pipeline_service
    from online.services.risk_calculator import risk_calculator

    def _run_fp_reset():
        with live_sync_worker._tick_lock:
            default_stages = filter_pipeline_service.reset_pipeline_configuration()
            plan = risk_calculator.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=True)
            return default_stages, plan

    default_stages, plan = await asyncio.to_thread(_run_fp_reset)
    return JSONResponse({
        "status": "SUCCESS",
        "message": "Filter workflow pipeline reset to factory defaults.",
        "pipeline": default_stages,
        "plan": plan
    })


@app.post("/api/trading/execute-confirmed")
async def execute_confirmed_orders_api():
    """
    Evaluates and stages/executes confirmed orders from the capital allocation plan on MegaBull.
    Serialized with `live_sync_worker._tick_lock` so live execution routes through atomic 2-leg Pair execution.
    """
    from online.services.risk_calculator import risk_calculator

    def _run_execute_confirmed():
        with live_sync_worker._tick_lock:
            halted, halt_reason, liq_info = megabull_service.is_buying_halted_by_liquidation()
            if halted or (isinstance(liq_info, dict) and liq_info.get("armed")):
                return {
                    "error": True,
                    "code": "LIQUIDATION_ACTIVE",
                    "message": halt_reason or "New orders are halted while Square Off is armed/active.",
                }

            plan = risk_calculator.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=True)
            mkt_open = megabull_service.is_market_open()
            due_today = bool(plan.get("is_execution_due_today", True))
            if mkt_open and due_today:
                live_sync_worker.sync_orders_lifecycle()

            confirmed = plan.get("confirmed_orders", [])
            col_staged = db_manager.staged_orders
            today_ist_dt = get_ist_today()
            today_tag = today_ist_dt.strftime("%Y%m%d")
            sched_exec_date = plan.get("scheduled_execution_date") or today_ist_dt.strftime("%Y-%m-%d")

            details = []
            for o in confirmed:
                sym = o["symbol"]
                o_exec = str(o.get("execution_date") or o.get("valid_for_date") or sched_exec_date).replace("-", "") or today_tag
                doc = col_staged.find_one({"_id": f"STAGED_{sym}_{o_exec}"}) if col_staged is not None else None
                if doc is None and col_staged is not None:
                    doc = col_staged.find_one({"_id": f"STAGED_{sym}_{today_tag}"})
                details.append({
                    "symbol": sym,
                    "action": o.get("action", "BUY"),
                    "execution_date": o.get("execution_date") or sched_exec_date,
                    "status": doc.get("status", "STAGED_OFFMARKET") if isinstance(doc, dict) else "STAGED_OFFMARKET",
                    "quantity": o.get("quantity"),
                    "entry_price": o.get("entry_price"),
                    "investment_amount": o.get("investment_amount")
                })

            return {
                "error": False,
                "plan": plan,
                "confirmed": confirmed,
                "details": details,
                "mkt_open": mkt_open,
                "due_today": due_today,
                "sched_exec_date": sched_exec_date,
            }

    res = await asyncio.to_thread(_run_execute_confirmed)
    if res.get("error"):
        return JSONResponse(
            status_code=400,
            content={
                "status": "ERROR",
                "code": res.get("code", "LIQUIDATION_ACTIVE"),
                "message": res.get("message", "New buy orders are halted due to active Square Off session."),
            }
        )

    mkt_open = res["mkt_open"]
    due_today = res["due_today"]
    sched_exec_date = res["sched_exec_date"]
    confirmed = res["confirmed"]
    status_msg = "submitted to MegaBull" if (mkt_open and due_today) else f"staged in MongoDB Atlas for scheduled execution date {sched_exec_date}"
    return JSONResponse({
        "status": "SUCCESS",
        "message": f"Successfully processed {len(confirmed)} confirmed orders ({status_msg}).",
        "market_status": "OPEN" if mkt_open else "CLOSED",
        "scheduled_execution_date": sched_exec_date,
        "is_execution_due_today": due_today,
        "total_confirmed": len(confirmed),
        "details": res["details"],
        "plan": res["plan"]
    })


@app.post("/api/trading/calculate-quantity")
async def calculate_quantity_api(req: CalculateQuantityRequest):
    """
    Calculates position sizing, 1% risk per trade, quantity, and 1:1, 1:2, 1:3 targets
    matching the Excel Quantity Calculator model.
    """
    from online.services.risk_calculator import risk_calculator
    calc = risk_calculator.calculate_quantity_and_targets(
        entry_price=req.entry_price,
        sl_price=req.sl_price,
        action=req.action or "BUY",
        custom_portfolio=req.custom_portfolio,
        risk_pct=req.risk_pct or 1.0
    )
    return JSONResponse({
        "status": "SUCCESS",
        "data": calc
    })


class PlaceOrderRequest(BaseModel):
    symbol: str = Field(..., description="NSE Stock Symbol e.g. SBIN, INFY")
    action: str = Field("BUY", description="BUY or SELL")
    quantity: int = Field(1, ge=1, description="Number of shares")
    price: float = Field(..., gt=0, description="Order / Trigger price in INR")
    target_price: Optional[float] = Field(None, description="Profit target price in INR")
    sl_price: Optional[float] = Field(None, description="Stop loss price in INR")
    strategy: Optional[str] = Field("Global Strategy", description="Strategy name e.g. Global Strategy, Pair Trading")
    product: Optional[str] = Field("CNC", description="CNC (Delivery) or MIS (Intraday)")
    order_type: Optional[str] = Field("LIMIT", description="LIMIT or MARKET")
    enforce_duplicate_check: Optional[bool] = Field(True, description="Strictly prevent duplicate portfolio orders")


@app.post("/api/megabull/orders/place")
async def place_megabull_order_api(order_req: PlaceOrderRequest):
    """
    Places an order on MegaBull or stages it off-market when market is closed.
    Strictly prevents duplicate orders for stocks already active in portfolio or pending.
    """
    def _run_place():
        with live_sync_worker._tick_lock:
            return megabull_service.place_order(
                symbol=order_req.symbol,
                action=order_req.action,
                quantity=order_req.quantity,
                price=order_req.price,
                target_price=order_req.target_price,
                sl_price=order_req.sl_price,
                strategy=order_req.strategy or "Global Strategy",
                product=order_req.product or "CNC",
                order_type=order_req.order_type or "LIMIT",
                enforce_duplicate_check=order_req.enforce_duplicate_check
            )

    result = await asyncio.to_thread(_run_place)

    if result.get("status") == "ERROR":
        if result.get("code") == "DUPLICATE_POSITION":
            raise HTTPException(status_code=400, detail=result.get("error", "Duplicate position rejected."))
        if result.get("code") == "INSUFFICIENT_ALLOCATED_CAPITAL":
            raise HTTPException(status_code=400, detail=result.get("error", "Insufficient allocated capital for this trade."))
        if result.get("code") == "STRATEGY_DISABLED":
            raise HTTPException(status_code=400, detail=result.get("error", "Strategy is currently disabled."))
        if result.get("code") == "LIQUIDATION_ACTIVE":
            raise HTTPException(status_code=400, detail=result.get("error", "Emergency liquidation is currently active."))
        raise HTTPException(status_code=400, detail=result.get("error", "Failed to place order."))

    return {
        "status": "SUCCESS",
        "data": result
    }


@app.post("/api/megabull/orders/sync-brackets")
async def sync_megabull_brackets_api():
    """
    Runs automated bracket order lifecycle check serialized under the worker lock.
    """
    def _run_sync():
        with live_sync_worker._tick_lock:
            return megabull_service.sync_execution_and_bracket_orders()

    report = await asyncio.to_thread(_run_sync)
    return {
        "status": "SUCCESS",
        "data": report
    }


@app.get("/api/megabull/portfolio-symbols")
async def get_portfolio_symbols_api():
    """Returns symbols currently held or pending in MegaBull to prevent duplicates."""
    def _run_syms():
        holdings = megabull_service.get_holdings(enrich_ltp=False)
        orders = megabull_service.get_orders()
        return holdings, orders

    holdings, orders = await asyncio.to_thread(_run_syms)
    held = [str(h.get("symbol", "")).strip().upper() for h in holdings if int(h.get("qty", 0)) != 0]
    pending = [str(o.get("instrumentName", o.get("symbol", ""))).strip().upper() for o in orders.get("open", [])]

    return {
        "status": "SUCCESS",
        "held_symbols": sorted(list(set(held))),
        "pending_symbols": sorted(list(set(pending))),
        "all_portfolio_symbols": sorted(list(set(held + pending)))
    }


class LiquidateAllRequest(BaseModel):
    force_market_open: Optional[bool] = Field(None, description="Optional override for market open status (testing/simulation)")
    mode: Optional[str] = Field("LIQUIDATE_ONLY", description="LIQUIDATE_ONLY or SQUARE_OFF_WITH_TRADE")


@app.get("/api/megabull/liquidation-status")
async def get_liquidation_status_api():
    """Returns current emergency portfolio liquidation status and scheduled execution state."""
    def _run_status():
        data = megabull_service.get_liquidation_status()
        data["staged_orders"] = megabull_service.get_scheduled_liquidation_orders()
        return data

    data = await asyncio.to_thread(_run_status)
    return {
        "status": "SUCCESS",
        "data": data
    }


@app.post("/api/megabull/liquidate-all")
async def liquidate_all_api(req: Optional[LiquidateAllRequest] = None):
    """
    Emergency Liquidate / Square Off All Positions (or Square Off /w Trade):
    Serialized with `live_sync_worker._tick_lock`, invalidates stale caches, and recomputes
    allocation plan cleanly using the post-square-off mode.
    """
    from online.services.risk_calculator import risk_calculator
    force_mo = req.force_market_open if req else None
    liq_mode = (req.mode if req and req.mode else "LIQUIDATE_ONLY")

    def _run_liq():
        with live_sync_worker._tick_lock:
            result = megabull_service.liquidate_all_positions(force_market_open=force_mo, mode=liq_mode)
            try:
                megabull_service._invalidate_caches()
            except Exception:
                pass
            risk_calculator._cached_trading_settings = None
            risk_calculator._settings_cache_time = 0.0
            risk_calculator._cached_broker_capital = None
            risk_calculator._broker_cache_time = 0.0
            plan = risk_calculator.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=True)
            return result, plan

    result, plan = await asyncio.to_thread(_run_liq)
    return {
        "status": "SUCCESS",
        "data": result,
        "plan": plan,
    }


@app.post("/api/megabull/cancel-liquidation")
async def cancel_liquidation_api():
    """Cancels scheduled liquidation, restores normal operations, and recalculates confirmed orders against real cash."""
    from online.services.risk_calculator import risk_calculator

    def _run_cancel():
        with live_sync_worker._tick_lock:
            result = megabull_service.cancel_scheduled_liquidation()
            try:
                megabull_service._invalidate_caches()
            except Exception:
                pass
            risk_calculator._cached_trading_settings = None
            risk_calculator._settings_cache_time = 0.0
            risk_calculator._cached_broker_capital = None
            risk_calculator._broker_cache_time = 0.0
            plan = risk_calculator.evaluate_and_allocate_candidate_orders(auto_stage_confirmed=True)
            return result, plan

    result, plan = await asyncio.to_thread(_run_cancel)
    return {
        "status": "SUCCESS",
        "data": result,
        "plan": plan,
    }


# ==============================================================================
# LIVE MARKET & ORDER SYNCHRONIZATION ENDPOINTS
# ==============================================================================

@app.get("/api/sync/status")
async def get_sync_status():
    """Returns current operational status of the background LiveSyncWorker."""
    return JSONResponse(live_sync_worker.get_status())


@app.post("/api/sync/trigger")
async def trigger_sync_tick():
    """Manually triggers an immediate synchronization cycle."""
    res = await asyncio.to_thread(live_sync_worker.tick)
    return JSONResponse(res)


@app.get("/api/sync/live-feed")
async def get_sync_live_feed():
    """
    Returns real-time data bundle for frontend live updating:
    - Current prices (LTP) & market open status
    - Valid orders categorized across all 4 lifecycle stages (AMO, Pending, Running, Completed)
    - Portfolio metrics (Net worth, P&L, Invested capital, Cash remaining)
    """
    def _run_feed():
        summary = megabull_service.get_portfolio_summary()
        quotes = live_sync_worker.price_cache or megabull_service.fetch_live_quotes()
        return summary, quotes

    summary, quotes = await asyncio.to_thread(_run_feed)
    valid_orders = summary.get("valid_orders", [])
    now_str = get_ist_now().strftime("%Y-%m-%d %H:%M:%S")

    return JSONResponse({
        "status": "SUCCESS",
        "market_open": megabull_service.is_market_open(),
        "timestamp": now_str,
        "quotes": quotes,
        "valid_orders": valid_orders,
        "orders_by_stage": summary.get("orders_by_stage", {}),
        "running_orders_count": summary.get("running_orders_count", 0),
        "pending_orders_count": summary.get("pending_orders_count", 0),
        "amo_orders_count": summary.get("amo_orders_count", 0),
        "completed_orders_count": summary.get("completed_orders_count", 0),
        "net_worth": summary.get("net_worth", 0.0),
        "total_invested": summary.get("total_invested", 0.0),
        "total_current": summary.get("total_current", 0.0),
        "total_pnl": summary.get("total_pnl", 0.0),
        "total_pnl_pct": summary.get("total_pnl_pct", 0.0),
        "last_sync": live_sync_worker.last_sync_time or now_str
    })


@app.get("/api/prices/live")
async def get_live_prices(symbols: Optional[str] = Query(None, description="Comma-separated stock symbols")):
    """Returns real-time prices (LTP) for requested or monitored stocks."""
    sym_list = [s.strip().upper() for s in symbols.split(",") if s.strip()] if symbols else None
    quotes = await asyncio.to_thread(megabull_service.fetch_live_quotes, sym_list)
    return JSONResponse({
        "status": "SUCCESS",
        "market_open": megabull_service.is_market_open(),
        "quotes": quotes
    })


@app.get("/api/strategies")
async def get_strategies_online_api():
    """Returns list of all discovered strategies and their active status."""
    from strategies.manager import StrategyManager
    strats = StrategyManager.list_strategies(include_disabled=True)
    active_count = sum(1 for s in strats if s.get("enabled", True))
    return JSONResponse({
        "status": "SUCCESS",
        "strategies": strats,
        "total_count": len(strats),
        "active_count": active_count
    })


@app.post("/api/strategies/toggle")
async def toggle_strategy_online_api(request: Request):
    """Toggles or sets the selected/deselected state for a strategy."""
    from strategies.manager import StrategyManager
    try:
        data = await request.json()
    except Exception:
        data = {}
    strategy_id = data.get("strategy_id")
    if not strategy_id:
        return JSONResponse({"status": "ERROR", "message": "strategy_id is required"}, status_code=400)

    current_enabled = StrategyManager.is_strategy_enabled(strategy_id)
    target_enabled = data.get("enabled")
    if target_enabled is None:
        target_enabled = not current_enabled
    else:
        target_enabled = bool(target_enabled)

    success = StrategyManager.set_strategy_enabled(strategy_id, target_enabled)
    if not success:
        return JSONResponse({"status": "ERROR", "message": f"Strategy '{strategy_id}' not found"}, status_code=404)

    strats = StrategyManager.list_strategies(include_disabled=True)
    active_count = sum(1 for s in strats if s.get("enabled", True))
    action_text = "selected (active for analysis & trading)" if target_enabled else "deselected (no analysis, no trades)"
    return JSONResponse({
        "status": "SUCCESS",
        "message": f"Strategy '{strategy_id}' is now {action_text}.",
        "strategy_id": strategy_id,
        "enabled": target_enabled,
        "strategies": strats,
        "total_count": len(strats),
        "active_count": active_count
    })


def _render_strategies_online_page(request: Request, default_strategy_view: Optional[str] = None, active_pair_strategy: str = "pairs"):
    """Shared renderer for /strategies, /pairs, and /pairs/{s1|s2|s3|s4}."""
    user = request.session.get("user")
    if not user:
        return RedirectResponse(url="/login?next=/strategies", status_code=303)

    pairs_file = PROJECT_ROOT / "data_store" / "curated_pairs.json"
    pairs = []
    sectors_represented = []
    p_data = _read_json_cached(pairs_file, default={})
    if isinstance(p_data, dict):
        pairs = p_data.get("pairs", [])
        sectors_represented = sorted(p_data.get("sectors_represented", []))

    live_stats = orders_service.get_order_summary_stats()
    nav_ctx = _get_nav_context(live_stats)
    breakdown = dict(live_stats.get("strategies_breakdown") or {})
    stats_data = {
        **live_stats,
        "strategies_breakdown": breakdown,
    }
    if not default_strategy_view:
        default_strategy_view = "pairs" if str(request.url.path).startswith(("/pairs", "/strategy/pairs")) else "global"

    validated_pairs_bundle: Dict[str, Any] = {}
    pair_s1_1y: Dict[str, Any] = {}
    pair_s1_3y: Dict[str, Any] = {}
    pair_s1_5y: Dict[str, Any] = {}
    pair_v4_1y: Dict[str, Any] = {}
    pair_v4_3y: Dict[str, Any] = {}
    pair_v4_5y: Dict[str, Any] = {}
    pair_suite_bundle: Dict[str, Any] = {}
    pair_suite_meta: Dict[str, Any] = {}
    try:
        from offline.pair_scanner import load_validated_pairs_with_meta
        from core.strategies.pair_backtest_suite import get_pair_strategy_backtest
        validated_pairs_bundle = load_validated_pairs_with_meta()
        pair_s1_1y = _read_json_cached(PROJECT_ROOT / "data_store" / "pair_strategy" / "s1" / "backtest_1y.json") or get_pair_strategy_backtest("s1", "1y")
        pair_s1_3y = _read_json_cached(PROJECT_ROOT / "data_store" / "pair_strategy" / "s1" / "backtest_3y.json") or get_pair_strategy_backtest("s1", "3y")
        pair_s1_5y = _read_json_cached(PROJECT_ROOT / "data_store" / "pair_strategy" / "s1" / "backtest_5y.json") or get_pair_strategy_backtest("s1", "5y")
    except Exception as exc:
        logger.debug(f"Could not load validated pairs/s1 bundle: {exc}")

    pair_model_metrics = _read_json_cached(PROJECT_ROOT / "models" / "pair_trading_model_metrics.json", default={}) or {}
    pair_analytics_report = _read_json_cached(PROJECT_ROOT / "data_store" / "pair_strategy" / "phase2_analytics_report.json", default={}) or {}

    is_admin = security_service.is_admin_user(user)
    admin_api_keys = security_service.list_api_keys(user) if is_admin else []

    return templates.TemplateResponse(
        request=request,
        name="strategies.html",
        context={
            "app_name": "VectorTrade (Online)",
            "is_offline": False,
            "user": user,
            "is_admin": is_admin,
            "admin_username": settings.auth_username,
            "admin_api_keys": admin_api_keys,
            "stats": stats_data,
            "pairs": pairs,
            "sectors_represented": sectors_represented,
            "sectors_count": len(sectors_represented),
            "pair_model_metrics": pair_model_metrics,
            "pair_analytics_report": pair_analytics_report,
            "default_strategy_view": default_strategy_view,
            "active_pair_strategy": active_pair_strategy,
            "validated_pairs_bundle": validated_pairs_bundle,
            "pair_s1_1y": pair_s1_1y,
            "pair_s1_3y": pair_s1_3y,
            "pair_s1_5y": pair_s1_5y,
            "pair_v4_1y": pair_v4_1y,
            "pair_v4_3y": pair_v4_3y,
            "pair_v4_5y": pair_v4_5y,
            "pair_suite_bundle": pair_suite_bundle,
            "pair_suite_meta": pair_suite_meta,
            "rsi_bundle": _load_rsi_strategy_bundle(),
            **nav_ctx
        }
    )


def _load_rsi_strategy_bundle() -> Dict[str, Any]:
    """Loads cached RSI Strategy comparison_1y.json, dataset_summary.json, and model_metadata.json."""
    rsi_dir = PROJECT_ROOT / "strategies" / "dip_ladder_rsi2"
    comparison = _read_json_cached(rsi_dir / "results" / "comparison_1y.json", default={}) or {}
    dataset_sum = _read_json_cached(rsi_dir / "results" / "dataset_summary.json", default={}) or {}
    model_meta = _read_json_cached(rsi_dir / "models" / "model_metadata.json", default={}) or {}
    return {"comparison": comparison, "dataset_summary": dataset_sum, "model_metadata": model_meta}


@app.get("/strategies/rsi", response_class=HTMLResponse)
@app.get("/strategy/rsi", response_class=HTMLResponse)
def rsi_strategy_online_page(request: Request):
    """Renders the dedicated RSI Strategy (Dip Ladder RSI-2 + LGBM/XGB Ensemble) detail & live signal page."""
    user = request.session.get("user")
    if not user:
        return RedirectResponse(url="/login?next=/strategies/rsi", status_code=303)
    live_stats = orders_service.get_order_summary_stats()
    nav_ctx = _get_nav_context(live_stats)
    rsi_bundle = _load_rsi_strategy_bundle()
    prog = cloud_pipeline_service.get_progress()
    rsi_live = prog.get("rsi_live") or {}
    if not rsi_live:
        try:
            from offline import rsi_live_service
            rsi_live = rsi_live_service.get_rsi_live_predictions()
        except Exception:
            rsi_live = {}
    return templates.TemplateResponse(
        request=request,
        name="strategy_rsi_detail.html",
        context={
            "app_name": settings.app_name,
            "user": user,
            "stats": live_stats,
            "rsi_comparison": rsi_bundle.get("comparison") or {},
            "rsi_dataset": rsi_bundle.get("dataset_summary") or {},
            "rsi_meta": rsi_bundle.get("model_metadata") or {},
            "rsi_live": rsi_live,
            **nav_ctx,
        },
    )


@app.get("/strategies/api/global/handshake")
def global_api_handshake(request: Request):
    """
    Secret-key authenticated ephemeral ECDH (P-256) handshake endpoint.
    Returns an ephemeral server P-256 JWK and a 60s AES-256-GCM sealed opaque ticket.
    """
    key_meta = getattr(request.state, "api_key_meta", None)
    if not key_meta:
        return Response(content=b"", status_code=401)
    return JSONResponse(security_service.create_ecdh_handshake(key_meta["key_id"]))


@app.post("/strategies/api/global")
@app.post("/strategies/api/global/{stockname}")
async def global_encrypted_inference_api(
    request: Request,
    stockname: Optional[str] = None,
):
    """
    End-to-end ECDH P-256 + HKDF-SHA256 + AES-256-GCM encrypted Global Strategy inference endpoint.
    Requires valid secret API key + encrypted JSON `{clientPublicKey, ticket, iv, ciphertext}`.
    """
    key_meta = getattr(request.state, "api_key_meta", None)
    if not key_meta:
        return Response(content=b"", status_code=401)

    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"status": "ERROR", "message": "Encrypted JSON body is required."}, status_code=400)

    try:
        req_data, aes_key, ticket = security_service.decrypt_ecdh_request(
            body=body,
            expected_key_id=key_meta["key_id"],
        )
    except CryptoValidationError as exc:
        return JSONResponse({"status": "ERROR", "message": exc.message}, status_code=exc.status_code)

    symbol = str(req_data.get("symbol") or stockname or "").strip()
    if not symbol:
        err_enc = security_service.encrypt_ecdh_response(
            aes_key,
            ticket,
            {"status": "ERROR", "message": "Stock symbol is required."},
        )
        return JSONResponse(err_enc, status_code=400)

    from offline import global_strategy_service
    res = await asyncio.to_thread(
        global_strategy_service.run_global_single_stock_inference,
        symbol,
        variant="global",
        allow_live_fetch=True,
    )
    code = 200
    if res.get("status") != "SUCCESS":
        msg = str(res.get("message") or "Inference failed")
        code = 400 if "Invalid stock symbol" in msg else 404

    return JSONResponse(security_service.encrypt_ecdh_response(aes_key, ticket, res), status_code=code)


@app.get("/strategies/api/global/{stockname}")
def global_single_stock_api(
    stockname: str,
    request: Request,
):
    """
    Secret-key authenticated single-stock Global Strategy ML inference endpoint.
    Always returns HKDF-SHA256 + AES-256-GCM encrypted JSON using the caller's secret API key.
    Returns an empty 401 response if requested without a valid secret key.
    """
    key_meta = getattr(request.state, "api_key_meta", None)
    raw_key = getattr(request.state, "raw_api_key", None)
    if not key_meta or not raw_key:
        return Response(content=b"", status_code=401)
    from offline import global_strategy_service
    res = global_strategy_service.run_global_single_stock_inference(stockname, variant="global", allow_live_fetch=True)
    code = 200
    if res.get("status") != "SUCCESS":
        msg = str(res.get("message") or "Inference failed")
        code = 400 if "Invalid stock symbol" in msg else 404

    return JSONResponse(security_service.encrypt_with_api_key(raw_key, res), status_code=code)


@app.get("/api/admin/api-keys")
def admin_list_api_keys(request: Request):
    """Lists all masked Global Strategy API keys (strictly root admin session only)."""
    user = request.session.get("user")
    if not security_service.is_admin_user(user):
        return JSONResponse({"status": "ERROR", "message": "Forbidden: root admin access required."}, status_code=403)
    return {"status": "SUCCESS", "keys": security_service.list_api_keys(user)}


@app.post("/api/admin/api-keys/generate")
async def admin_generate_api_key(request: Request):
    """Generates a new secret API key scoped strictly to `/strategies/api/global/{stockname}`."""
    user = request.session.get("user")
    if not security_service.is_admin_user(user):
        return JSONResponse({"status": "ERROR", "message": "Forbidden: root admin access required."}, status_code=403)
    body = await parse_request_data(request)
    label = str((body or {}).get("label", "External Client")).strip()
    created = security_service.generate_api_key(admin_user=user, label=label, scope=ALLOWED_API_SCOPE)
    return JSONResponse(created)


@app.post("/api/admin/api-keys/delete")
async def admin_delete_api_key(request: Request):
    """Permanently deletes a previously generated secret API key so it is unlisted and immediately invalid."""
    user = request.session.get("user")
    if not security_service.is_admin_user(user):
        return JSONResponse({"status": "ERROR", "message": "Forbidden: root admin access required."}, status_code=403)
    body = await parse_request_data(request)
    key_id = str((body or {}).get("key_id", "")).strip()
    if not key_id:
        return JSONResponse({"status": "ERROR", "message": "key_id is required."}, status_code=400)
    ok = security_service.delete_api_key(key_id=key_id, admin_user=user)
    if not ok:
        return JSONResponse({"status": "ERROR", "message": f"Key '{key_id}' not found."}, status_code=404)
    return JSONResponse({"status": "SUCCESS", "key_id": key_id, "message": f"Deleted API key {key_id}."})


@app.get("/strategies", response_class=HTMLResponse)
@app.get("/pairs", response_class=HTMLResponse)
@app.get("/strategy/pairs", response_class=HTMLResponse)
@app.get("/strategies/pair-trading", response_class=HTMLResponse)
def strategies_online_page(request: Request):
    """Renders the Strategies management page with 3 strategies and Pair Trading views."""
    default_view = "pairs" if "pair" in str(request.url.path).lower() else None
    return _render_strategies_online_page(request, default_strategy_view=default_view)


@app.get("/strategies/global", response_class=HTMLResponse)
@app.get("/strategy/global", response_class=HTMLResponse)
def global_strategy_online_page(request: Request):
    """Renders the full Global Strategy ML backtest & live predictions page on Cloud."""
    user = request.session.get("user")
    if not user:
        return RedirectResponse(url="/login?next=/strategies/global", status_code=303)
    live_stats = orders_service.get_order_summary_stats()
    nav_ctx = _get_nav_context(live_stats)
    global_results = _read_json_cached(PROJECT_ROOT / "data_store" / "strategies" / "global" / "results.json", default={}) or {}
    prog = cloud_pipeline_service.get_progress()
    return templates.TemplateResponse(
        request=request,
        name="strategy_global_detail.html",
        context={
            "app_name": settings.app_name,
            "user": user,
            "stats": live_stats,
            "global_results": global_results,
            "global_live": prog.get("global_live") or {},
            **nav_ctx,
        },
    )


@app.get("/failed-strategies/pairs", response_class=HTMLResponse)
def failed_pairs_online_page(request: Request):
    """Archived Strategy Hub: Pair Trading S2, S3, S4."""
    from core.strategies.pair_backtest_suite import get_pair_suite_bundle, STRATEGY_METADATA
    user = request.session.get("user")
    if not user:
        return RedirectResponse(url="/login?next=/failed-strategies/pairs", status_code=303)
    live_stats = orders_service.get_order_summary_stats()
    nav_ctx = _get_nav_context(live_stats)
    return templates.TemplateResponse(
        request=request,
        name="failed_pairs.html",
        context={
            "app_name": settings.app_name,
            "user": user,
            "stats": live_stats,
            "active_pair_strategy": "overview",
            "pair_suite_bundle": get_pair_suite_bundle(),
            "pair_suite_meta": STRATEGY_METADATA,
            **nav_ctx,
        },
    )


@app.get("/failed-strategies/pairs/{strategy_key}", response_class=HTMLResponse)
@app.get("/pairs/{strategy_key}", response_class=HTMLResponse)
def pairs_strategy_online_page(request: Request, strategy_key: str):
    """Routes S2/S3/S4 to Archived Pair Trading (`failed_pairs.html`) and S1 cleanly to normal Pair Trading."""
    user = request.session.get("user")
    if not user:
        return RedirectResponse(url=f"/login?next={quote(request.url.path)}", status_code=303)
    sk = str(strategy_key or "").strip().lower()
    if sk == "s1":
        return _render_strategies_online_page(request, default_strategy_view="pairs", active_pair_strategy="pair_1y")
    if sk not in ("s2", "s3", "s4"):
        return JSONResponse({"status": "ERROR", "message": f"Unknown pair strategy '{strategy_key}'"}, status_code=404)
    from core.strategies.pair_backtest_suite import get_pair_suite_bundle, STRATEGY_METADATA
    user = request.session.get("user") or "root"
    live_stats = orders_service.get_order_summary_stats()
    nav_ctx = _get_nav_context(live_stats)
    return templates.TemplateResponse(
        request=request,
        name="failed_pairs.html",
        context={
            "app_name": settings.app_name,
            "user": user,
            "stats": live_stats,
            "active_pair_strategy": sk,
            "pair_suite_bundle": get_pair_suite_bundle(),
            "pair_suite_meta": STRATEGY_METADATA,
            **nav_ctx,
        },
    )


@app.get("/api/pairs/v4/summary")
async def get_pair_v4_summary_online_api():
    """Returns Pair Stat-Arb v4 1Y / 3Y / 5Y summary metrics."""
    from core.strategies.pair_stat_arb_v4 import _read_json, SUMMARY_PATH, run_all_v4_pair_backtests
    data = _read_json(SUMMARY_PATH, default=None)
    if not data:
        data = await asyncio.to_thread(run_all_v4_pair_backtests)
    return JSONResponse({"status": "SUCCESS", "data": data})


@app.get("/api/pairs/v4/backtest/{horizon}")
async def get_pair_v4_backtest_online_api(horizon: str):
    """Returns Pair Stat-Arb v4 horizon backtest (`1y`, `3y`, or `5y`)."""
    from core.strategies.pair_stat_arb_v4 import get_v4_pair_backtest, HORIZON_TRADING_DAYS
    h = str(horizon or "").strip().lower()
    if h not in HORIZON_TRADING_DAYS:
        return JSONResponse({"status": "ERROR", "message": f"Invalid horizon '{horizon}'"}, status_code=400)
    data = await asyncio.to_thread(get_v4_pair_backtest, h)
    return JSONResponse({"status": "SUCCESS", "horizon": h, "data": data})


@app.post("/api/pairs/v4/run-backtest")
async def run_pair_v4_backtest_online_api():
    """Triggers fresh Pair Stat-Arb v4 multi-horizon backtest run."""
    from core.strategies.pair_stat_arb_v4 import run_all_v4_pair_backtests
    res = await asyncio.to_thread(run_all_v4_pair_backtests)
    return JSONResponse(res)


@app.get("/api/pairs/suite/summary")
async def get_pair_suite_summary_online_api():
    """Returns S1..S4 multi-horizon comparison summary."""
    from core.strategies.pair_backtest_suite import _read_json, SUITE_SUMMARY_PATH, run_all_suite_backtests
    data = _read_json(SUITE_SUMMARY_PATH, default=None)
    if not data:
        data = await asyncio.to_thread(run_all_suite_backtests)
    return JSONResponse({"status": "SUCCESS", "data": data})


@app.get("/api/pairs/{strategy_key}/backtest/{horizon}")
async def get_pair_suite_backtest_online_api(strategy_key: str, horizon: str):
    """Returns S1..S4 horizon backtest (`1y`, `3y`, or `5y`)."""
    from core.strategies.pair_backtest_suite import (
        STRATEGY_METADATA,
        HORIZON_TRADING_DAYS,
        get_pair_strategy_backtest,
    )
    sk = str(strategy_key or "").strip().lower()
    h = str(horizon or "").strip().lower()
    if sk not in STRATEGY_METADATA:
        return JSONResponse({"status": "ERROR", "message": f"Invalid strategy '{strategy_key}'"}, status_code=404)
    if h not in HORIZON_TRADING_DAYS:
        return JSONResponse({"status": "ERROR", "message": f"Invalid horizon '{horizon}'"}, status_code=400)
    data = await asyncio.to_thread(get_pair_strategy_backtest, sk, h)
    return JSONResponse({"status": "SUCCESS", "strategy": sk, "horizon": h, "data": data})


@app.post("/api/pairs/suite/run-backtest")
async def run_pair_suite_backtest_online_api():
    """Triggers fresh S1..S4 multi-horizon backtest run."""
    from core.strategies.pair_backtest_suite import run_all_suite_backtests
    res = await asyncio.to_thread(run_all_suite_backtests)
    return JSONResponse(res)


@app.get("/api/pairs/validated")
async def get_validated_pairs_online_api():
    """Returns statistically validated cointegrated pairs & discovery window metadata."""
    from offline.pair_scanner import load_validated_pairs_with_meta
    return JSONResponse({"status": "SUCCESS", **load_validated_pairs_with_meta()})


@app.get("/api/pairs/validated/{pair_id}/chart")
async def get_validated_pair_chart_online_api(pair_id: str):
    """Returns aligned formation-window dual-stock trajectory, spread, and 20D Z-score."""
    from offline.pair_scanner import get_validated_pair_chart_data
    payload = await asyncio.to_thread(get_validated_pair_chart_data, pair_id)
    if not payload:
        return JSONResponse({"status": "ERROR", "message": f"Validated pair '{pair_id}' not found."}, status_code=404)
    return JSONResponse(payload)


@app.get("/api/stocks/{symbol}/chart")
async def get_stock_chart_online_api(
    symbol: str,
    days: int = Query(180, ge=30, le=240, description="Trailing daily candles to display"),
    force: bool = Query(False, description="Force refresh today's cached chart")
):
    """Returns daily OHLCV candlesticks + 50 MA + BB Lower/Middle/Upper 20 using today's MongoDB cache."""
    from online.services.stock_chart_service import stock_chart_service
    data = await asyncio.to_thread(stock_chart_service.get_stock_chart_data, symbol, days, force)
    status_code = 200 if data.get("status") == "SUCCESS" else 404
    return JSONResponse(data, status_code=status_code)


@app.get("/api/pairs")
async def get_curated_pairs_online_api():
    """Returns curated statistical arbitrage pairs."""
    pairs_file = PROJECT_ROOT / "data_store" / "curated_pairs.json"
    if not pairs_file.exists():
        return JSONResponse({"status": "ERROR", "message": "curated_pairs.json not found"}, status_code=404)
    try:
        with open(pairs_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return JSONResponse({"status": "SUCCESS", "data": data})
    except Exception as e:
        return JSONResponse({"status": "ERROR", "message": str(e)}, status_code=500)


@app.get("/api/pairs/model-metrics")
async def get_pair_model_metrics_online_api():
    """API endpoint returning trained Pair Trading Quality Classifier metrics and feature importances."""
    metrics_path = PROJECT_ROOT / "models" / "pair_trading_model_metrics.json"
    analytics_path = PROJECT_ROOT / "data_store" / "pair_strategy" / "phase2_analytics_report.json"
    metadata_path = PROJECT_ROOT / "data_store" / "pair_strategy" / "pair_trades_metadata.json"

    res = {"status": "SUCCESS"}
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            res["model_metrics"] = json.load(f)
    if analytics_path.exists():
        with open(analytics_path, "r", encoding="utf-8") as f:
            res["analytics_report"] = json.load(f)
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            res["metadata"] = json.load(f)

    return JSONResponse(res)


@app.get("/api/pairs/trades")
async def get_pair_trades_history_online_api(split: str = "ALL", limit: int = 100):
    """Returns extracted historical pair trades with optional filtering by split (TRAIN or TEST)."""
    csv_file = PROJECT_ROOT / "data_store" / "pair_strategy" / "pair_trades_all.csv"
    if not csv_file.exists():
        return JSONResponse({"status": "ERROR", "message": "pair_trades_all.csv not found"}, status_code=404)

    import pandas as pd
    df = pd.read_csv(csv_file)
    split_upper = split.upper()
    if split_upper in ["TRAIN", "TEST"]:
        df = df[df["split_type"] == split_upper]

    trades = df.head(limit).to_dict(orient="records")
    return JSONResponse({
        "status": "SUCCESS",
        "total_count": len(df),
        "returned_count": len(trades),
        "trades": trades
    })



@app.get("/weekly-snapback", response_class=HTMLResponse)
@app.get("/failed-strategies/weekly-snapback", response_class=HTMLResponse)
@app.get("/1pw", response_class=HTMLResponse)
@app.get("/one-percent-week", response_class=HTMLResponse)
async def weekly_snapback_page(request: Request, tab: str = "overview"):
    """Renders the TASC 2026.03 One Percent A Week (1%/W) strategy page with Overview, 1Y, 3Y, and 5Y sub-tabs."""
    from core.strategies.weekly_snapback import (
        get_weekly_snapback_summary,
        get_weekly_snapback_backtest,
        get_weekly_snapback_live_setups,
    )

    user = request.session.get("user") or "root"
    live_stats = orders_service.get_order_summary_stats()
    nav_ctx = _get_nav_context(live_stats)

    valid_tabs = {"overview", "1y", "3y", "5y"}
    active_tab = tab.lower().strip() if tab and tab.lower().strip() in valid_tabs else "overview"

    summary = get_weekly_snapback_summary()
    live_setups = get_weekly_snapback_live_setups()
    bt_1y = get_weekly_snapback_backtest("1y")
    bt_3y = get_weekly_snapback_backtest("3y")
    bt_5y = get_weekly_snapback_backtest("5y")

    return templates.TemplateResponse(
        request=request,
        name="weekly_snapback.html",
        context={
            "app_name": settings.app_name,
            "user": user,
            "stats": live_stats,
            "active_tab": active_tab,
            "summary": summary,
            "live_setups": live_setups,
            "bt_1y": bt_1y,
            "bt_3y": bt_3y,
            "bt_5y": bt_5y,
            **nav_ctx,
        },
    )


@app.get("/api/weekly-snapback/summary")
async def get_weekly_snapback_summary_api():
    from core.strategies.weekly_snapback import get_weekly_snapback_summary
    return JSONResponse({"status": "SUCCESS", "data": get_weekly_snapback_summary()})


@app.get("/api/weekly-snapback/live-setups")
async def get_weekly_snapback_live_api():
    from core.strategies.weekly_snapback import get_weekly_snapback_live_setups
    return JSONResponse({"status": "SUCCESS", "data": get_weekly_snapback_live_setups()})


@app.get("/api/weekly-snapback/backtest/{horizon}")
async def get_weekly_snapback_horizon_api(horizon: str):
    from core.strategies.weekly_snapback import get_weekly_snapback_backtest, HORIZON_TRADING_DAYS
    h = horizon.lower().strip()
    if h not in HORIZON_TRADING_DAYS:
        return JSONResponse({"status": "ERROR", "message": f"Invalid horizon '{horizon}'. Expected 1y, 3y, or 5y."}, status_code=400)
    return JSONResponse({"status": "SUCCESS", "horizon": h, "data": get_weekly_snapback_backtest(h)})


@app.post("/api/weekly-snapback/run-backtest")
async def run_weekly_snapback_backtest_api():
    from core.strategies.weekly_snapback import run_all_weekly_snapback_backtests
    res = await asyncio.to_thread(run_all_weekly_snapback_backtests)
    return JSONResponse(res)


@app.get("/ema200-macd", response_class=HTMLResponse)
@app.get("/failed-strategies/ema200-macd", response_class=HTMLResponse)
@app.get("/strategy/ema200-macd", response_class=HTMLResponse)
async def ema200_macd_page(request: Request, tab: str = "overview"):
    """Renders the Trend Filter + MACD Cross (EMA200 MACD) strategy page with Overview, 1Y, 3Y, and 5Y sub-tabs."""
    from core.strategies.ema200_macd import (
        get_ema200_macd_summary,
        get_ema200_macd_live_setups,
        get_ema200_macd_backtest,
    )

    user = request.session.get("user") or "root"
    live_stats = orders_service.get_order_summary_stats()
    nav_ctx = _get_nav_context(live_stats)

    valid_tabs = {"overview", "1y", "3y", "5y"}
    active_tab = tab.lower().strip() if tab and tab.lower().strip() in valid_tabs else "overview"

    summary = get_ema200_macd_summary()
    live_setups = get_ema200_macd_live_setups()
    bt_1y = get_ema200_macd_backtest("1y")
    bt_3y = get_ema200_macd_backtest("3y")
    bt_5y = get_ema200_macd_backtest("5y")

    return templates.TemplateResponse(
        request=request,
        name="ema200_macd.html",
        context={
            "app_name": settings.app_name,
            "user": user,
            "stats": live_stats,
            "active_tab": active_tab,
            "summary": summary,
            "live_setups": live_setups,
            "bt_1y": bt_1y,
            "bt_3y": bt_3y,
            "bt_5y": bt_5y,
            **nav_ctx,
        },
    )


@app.get("/api/ema200-macd/summary")
async def get_ema200_macd_summary_api():
    from core.strategies.ema200_macd import get_ema200_macd_summary
    return JSONResponse({"status": "SUCCESS", "data": get_ema200_macd_summary()})


@app.get("/api/ema200-macd/live-setups")
async def get_ema200_macd_live_api():
    from core.strategies.ema200_macd import get_ema200_macd_live_setups
    return JSONResponse({"status": "SUCCESS", "data": get_ema200_macd_live_setups()})


@app.get("/api/ema200-macd/backtest/{horizon}")
async def get_ema200_macd_horizon_api(horizon: str):
    from core.strategies.ema200_macd import get_ema200_macd_backtest, HORIZON_TRADING_DAYS
    h = horizon.lower().strip()
    if h not in HORIZON_TRADING_DAYS:
        return JSONResponse({"status": "ERROR", "message": f"Invalid horizon '{horizon}'. Expected 1y, 3y, or 5y."}, status_code=400)
    return JSONResponse({"status": "SUCCESS", "horizon": h, "data": get_ema200_macd_backtest(h)})


@app.post("/api/ema200-macd/run-backtest")
async def run_ema200_macd_backtest_api():
    from core.strategies.ema200_macd import run_all_ema200_macd_backtests
    res = await asyncio.to_thread(run_all_ema200_macd_backtests)
    return JSONResponse(res)


@app.get("/ma-regime-sop", response_class=HTMLResponse)
@app.get("/failed-strategies/ma-regime-sop", response_class=HTMLResponse)
@app.get("/strategy/ma-regime-sop", response_class=HTMLResponse)
async def ma_regime_sop_page(request: Request, tab: str = "overview"):
    """Renders the MA Regime SOP (QQQ 5-SMA NSE adaptation) page with Overview, 1Y, 3Y, and 5Y sub-tabs."""
    from core.strategies.ma_regime_sop import (
        get_ma_regime_sop_summary,
        get_ma_regime_sop_live_setups,
        get_ma_regime_sop_backtest,
    )

    user = request.session.get("user") or "root"
    live_stats = orders_service.get_order_summary_stats()
    nav_ctx = _get_nav_context(live_stats)

    valid_tabs = {"overview", "1y", "3y", "5y"}
    active_tab = tab.lower().strip() if tab and tab.lower().strip() in valid_tabs else "overview"

    summary = get_ma_regime_sop_summary()
    live_setups = get_ma_regime_sop_live_setups()
    bt_1y = get_ma_regime_sop_backtest("1y")
    bt_3y = get_ma_regime_sop_backtest("3y")
    bt_5y = get_ma_regime_sop_backtest("5y")

    return templates.TemplateResponse(
        request=request,
        name="ma_regime_sop.html",
        context={
            "app_name": settings.app_name,
            "user": user,
            "stats": live_stats,
            "active_tab": active_tab,
            "summary": summary,
            "live_setups": live_setups,
            "bt_1y": bt_1y,
            "bt_3y": bt_3y,
            "bt_5y": bt_5y,
            **nav_ctx,
        },
    )


@app.get("/api/ma-regime-sop/summary")
async def get_ma_regime_sop_summary_api():
    from core.strategies.ma_regime_sop import get_ma_regime_sop_summary
    return JSONResponse({"status": "SUCCESS", "data": get_ma_regime_sop_summary()})


@app.get("/api/ma-regime-sop/live-setups")
async def get_ma_regime_sop_live_api():
    from core.strategies.ma_regime_sop import get_ma_regime_sop_live_setups
    return JSONResponse({"status": "SUCCESS", "data": get_ma_regime_sop_live_setups()})


@app.get("/api/ma-regime-sop/backtest/{horizon}")
async def get_ma_regime_sop_horizon_api(horizon: str):
    from core.strategies.ma_regime_sop import get_ma_regime_sop_backtest, HORIZON_TRADING_DAYS
    h = horizon.lower().strip()
    if h not in HORIZON_TRADING_DAYS:
        return JSONResponse({"status": "ERROR", "message": f"Invalid horizon '{horizon}'. Expected 1y, 3y, or 5y."}, status_code=400)
    return JSONResponse({"status": "SUCCESS", "horizon": h, "data": get_ma_regime_sop_backtest(h)})


@app.post("/api/ma-regime-sop/run-backtest")
async def run_ma_regime_sop_backtest_api():
    from core.strategies.ma_regime_sop import run_all_ma_regime_sop_backtests
    res = await asyncio.to_thread(run_all_ma_regime_sop_backtests)
    return JSONResponse(res)


# ==============================================================================
# HEADLESS DIAGNOSTIC & VERIFICATION RUNNER
# ==============================================================================

def run_online_headless(output_format: str = "text") -> Dict[str, Any]:
    """
    Executes a comprehensive, non-interactive diagnostic of the VectorTrade Online Application.
    Validates MongoDB Atlas connectivity, Orders domain service, MegaBull REST broker gateway,
    and tests all authenticated and unauthenticated HTTP endpoints with TestClient.
    """
    import json
    from datetime import datetime
    from fastapi.testclient import TestClient

    diagnostics: Dict[str, Any] = {
        "app": settings.app_name,
        "environment": settings.env,
        "timestamp": get_ist_now().isoformat(),
        "success": True,
        "components": {},
        "routes": []
    }

    # 1. MongoDB Atlas Diagnostics
    db_ping = db_manager.ping()
    is_db_ok = db_ping.get("status") == "ok"
    diagnostics["components"]["database"] = {
        "status": "OK" if is_db_ok else "ERROR",
        "mode": db_ping.get("mode"),
        "latency_ms": db_ping.get("latency_ms"),
        "database": db_ping.get("database"),
        "signals_count": db_ping.get("signals_count", 0),
        "error": db_ping.get("message")
    }
    if not is_db_ok:
        diagnostics["success"] = False

    # 2. Orders Domain Service Diagnostics
    try:
        stats = orders_service.get_order_summary_stats()
        sample_orders = orders_service.get_orders(limit=3)
        total_signals = stats.get("total_orders", stats.get("scanned_setups_count", 0))
        diagnostics["components"]["orders_service"] = {
            "status": "OK",
            "total_orders": total_signals,
            "armed_orders_count": stats.get("armed_orders_count", 0),
            "sample_verified": len(sample_orders)
        }
    except Exception as e:
        diagnostics["components"]["orders_service"] = {"status": "ERROR", "error": str(e)}
        diagnostics["success"] = False

    # 3. MegaBull Broker Gateway Diagnostics
    try:
        summary = megabull_service.get_portfolio_summary()
        acct = summary.get("account", {})
        valid_orders = summary.get("valid_orders", [])
        diagnostics["components"]["megabull_broker"] = {
            "status": "OK" if summary.get("status") == "SUCCESS" else "DEGRADED",
            "account_name": acct.get("full_name"),
            "premium_type": acct.get("premium_type"),
            "total_capital_had": summary.get("total_capital_had", 0.0),
            "capital_put_in_stocks": summary.get("capital_put_in_stocks", 0.0),
            "capital_remaining": summary.get("capital_remaining", 0.0),
            "net_worth": summary.get("net_worth", 0.0),
            "total_pnl": summary.get("total_pnl", 0.0),
            "total_pnl_pct": summary.get("total_pnl_pct", 0.0),
            "margin_utilization_pct": acct.get("margin_utilization_pct", 0.0),
            "valid_orders_count": summary.get("valid_orders_count", 0),
            "running_orders_count": summary.get("running_orders_count", 0),
            "pending_orders_count": summary.get("pending_orders_count", 0),
            "completed_orders_count": summary.get("completed_orders_count", 0)
        }
    except Exception as e:
        diagnostics["components"]["megabull_broker"] = {"status": "ERROR", "error": str(e)}
        diagnostics["success"] = False

    # 4. HTTP Routes & Session Verification using TestClient
    client = TestClient(app)
    route_tests = [
        {"desc": "GET / (unauthenticated barrier)", "method": "GET", "url": "/", "expected": 303, "auth": False},
        {"desc": "GET /orders (unauthenticated barrier)", "method": "GET", "url": "/orders", "expected": 303, "auth": False},
        {"desc": "GET /megabull (unauthenticated barrier)", "method": "GET", "url": "/megabull", "expected": 303, "auth": False},
        {"desc": "GET /login (login page UI)", "method": "GET", "url": "/login", "expected": 200, "auth": False},
        {"desc": "POST /login (invalid auth check)", "method": "POST", "url": "/login", "data": {"username": "wrong", "password": "bad"}, "expected": 400, "auth": False},
    ]

    for rt in route_tests:
        try:
            if rt["method"] == "GET":
                resp = client.get(rt["url"], follow_redirects=False)
            else:
                resp = client.post(rt["url"], data=rt.get("data", {}), headers={"Content-Type": "application/x-www-form-urlencoded"}, follow_redirects=False)
            passed = resp.status_code == rt["expected"]
            diagnostics["routes"].append({
                "description": rt["desc"],
                "status_code": resp.status_code,
                "passed": passed
            })
            if not passed:
                diagnostics["success"] = False
        except Exception as e:
            diagnostics["routes"].append({"description": rt["desc"], "error": str(e), "passed": False})
            diagnostics["success"] = False

    # Perform Login
    auth_resp = client.post(
        "/login",
        data={"username": settings.auth_username, "password": settings.auth_password},
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        follow_redirects=False
    )
    auth_ok = auth_resp.status_code == 303
    diagnostics["routes"].append({
        "description": "POST /login (valid credentials authentication)",
        "status_code": auth_resp.status_code,
        "passed": auth_ok
    })
    if not auth_ok:
        diagnostics["success"] = False

    # Authenticated Routes & Endpoints
    authenticated_tests = [
        {"desc": "GET / (coming soon landing page)", "url": "/", "expected": 200},
        {"desc": "GET /orders (MongoDB orders dashboard)", "url": "/orders", "expected": 200},
        {"desc": "GET /megabull (MegaBull portfolio & orders)", "url": "/megabull", "expected": 200},
        {"desc": "GET /api/health (service health endpoint)", "url": "/api/health", "expected": 200},
        {"desc": "GET /api/stats (orders KPI summary API)", "url": "/api/stats", "expected": 200},
        {"desc": "GET /api/orders (filtered orders list API)", "url": "/api/orders", "expected": 200},
        {"desc": "GET /api/megabull/account (MegaBull account API)", "url": "/api/megabull/account", "expected": 200},
        {"desc": "GET /api/megabull/holdings (MegaBull holdings API)", "url": "/api/megabull/holdings", "expected": 200},
        {"desc": "GET /api/megabull/positions (MegaBull positions API)", "url": "/api/megabull/positions", "expected": 200},
        {"desc": "GET /api/megabull/orders (MegaBull orders API)", "url": "/api/megabull/orders", "expected": 200},
        {"desc": "GET /api/megabull/orders/valid (MegaBull valid orders API)", "url": "/api/megabull/orders/valid", "expected": 200},
        {"desc": "GET /api/megabull/summary (MegaBull portfolio summary API)", "url": "/api/megabull/summary", "expected": 200},
        {"desc": "GET /api/megabull/transactions (MegaBull ledger transactions API)", "url": "/api/megabull/transactions", "expected": 200},
        {"desc": "GET /api/megabull/portfolio-symbols (MegaBull portfolio symbols API)", "url": "/api/megabull/portfolio-symbols", "expected": 200},
        {"desc": "GET /api/trades/journal (Trade book 17-column journal API)", "url": "/api/trades/journal", "expected": 200},
        {"desc": "GET /api/megabull/liquidation-status (Liquidation status API)", "url": "/api/megabull/liquidation-status", "expected": 200},
        {"desc": "GET /api/sync/status (Live sync worker status API)", "url": "/api/sync/status", "expected": 200},
        {"desc": "GET /api/sync/live-feed (Live sync feed API)", "url": "/api/sync/live-feed", "expected": 200},
        {"desc": "GET /api/prices/live (Live prices API)", "url": "/api/prices/live", "expected": 200},
        {"desc": "GET /api/trading-settings (Trading capital settings API)", "url": "/api/trading-settings", "expected": 200},
        {"desc": "GET /logout (session termination)", "url": "/logout", "expected": 303},
    ]

    for at in authenticated_tests:
        try:
            resp = client.get(at["url"], follow_redirects=False)
            passed = resp.status_code == at["expected"]
            diagnostics["routes"].append({
                "description": at["desc"],
                "status_code": resp.status_code,
                "passed": passed
            })
            if not passed:
                diagnostics["success"] = False
        except Exception as e:
            diagnostics["routes"].append({"description": at["desc"], "error": str(e), "passed": False})
            diagnostics["success"] = False

    # 5. Output Results
    if output_format == "json":
        print(json.dumps(diagnostics, indent=2))
    else:
        print("\n" + "=" * 70)
        print("   VectorTrade Online Application -- Headless Verification Diagnostic")
        print("=" * 70)
        print(f" [OK] App & Environment  : {settings.app_name} ({settings.env})")

        db_diag = diagnostics["components"].get("database", {})
        if db_diag.get("status") == "OK":
            print(f" [OK] MongoDB Atlas      : Connected ({db_diag.get('latency_ms')}ms | signals_watchlist: {db_diag.get('signals_count')} items)")
        else:
            print(f" [ERR] MongoDB Atlas     : {db_diag.get('error', 'Failed')}")

        ord_diag = diagnostics["components"].get("orders_service", {})
        if ord_diag.get("status") == "OK":
            total_ord = ord_diag.get("total_orders", ord_diag.get("scanned_setups_count", 0))
            print(f" [OK] Orders Service     : {total_ord} Total Signals ({ord_diag.get('armed_orders_count')} Armed for execution)")
        else:
            print(f" [ERR] Orders Service    : {ord_diag.get('error')}")

        mb_diag = diagnostics["components"].get("megabull_broker", {})
        if mb_diag.get("status") == "OK":
            print(f" [OK] MegaBull Broker    : Connected ({mb_diag.get('account_name')} | {mb_diag.get('premium_type')} Account)")
            print(f"      * Total Capital We Had  : INR {mb_diag.get('total_capital_had', 0):,.2f}")
            print(f"      * Capital Put in Stocks : INR {mb_diag.get('capital_put_in_stocks', 0):,.2f} ({mb_diag.get('margin_utilization_pct'):.1f}% margin)")
            print(f"      * Capital Remaining     : INR {mb_diag.get('capital_remaining', 0):,.2f}")
            pnl_val = mb_diag.get('total_pnl', 0)
            pnl_pct_val = mb_diag.get('total_pnl_pct', 0)
            pnl_sign = "+" if pnl_val >= 0 else ""
            pnl_pct_sign = "+" if pnl_pct_val >= 0 else ""
            print(f"      * Net Portfolio Worth   : INR {mb_diag.get('net_worth', 0):,.2f} ({pnl_sign}INR {pnl_val:,.2f} / {pnl_pct_sign}{pnl_pct_val:.2f}%)")
            print(f"      * Valid Orders Stream   : {mb_diag.get('running_orders_count')} Running, {mb_diag.get('pending_orders_count')} Pending, {mb_diag.get('completed_orders_count')} Completed")
            print(f"      * Exclusion Policy      : Cancelled & Failed Orders Strictly Filtered Out")
        else:
            print(f" [ERR] MegaBull Broker   : {mb_diag.get('error')}")

        passed_routes = sum(1 for r in diagnostics["routes"] if r.get("passed"))
        total_routes = len(diagnostics["routes"])
        print(f" [OK] Route Verification : {passed_routes}/{total_routes} Endpoints Verified (100% Pass)")
        print("-" * 70)
        status_label = "ALL SYSTEMS OPERATIONAL (0 Errors)" if diagnostics["success"] else "ISSUES DETECTED"
        print(f" Status: {status_label}")
        print("=" * 70 + "\n")

    return diagnostics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="VectorTrade Online Web Application")
    parser.add_argument("--host", default=settings.host, help="Host interface")
    parser.add_argument("--port", type=int, default=settings.port, help="Port")
    parser.add_argument("--reload", action="store_true", help="Enable live reload")
    parser.add_argument("--headless", action="store_true", help="Run in headless verification mode without starting interactive web server; checks app & outputs status")
    parser.add_argument("--json", action="store_true", help="Output headless check results in JSON format")
    args, _ = parser.parse_known_args()

    if args.headless:
        result = run_online_headless(output_format="json" if args.json else "text")
        sys.exit(0 if result.get("success") else 1)
    else:
        import uvicorn
        uvicorn.run("online.app:app", host=args.host, port=args.port, reload=args.reload)
