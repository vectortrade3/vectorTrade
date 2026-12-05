"""
VectorTrade - Daily Stock Chart & Technical Indicator Service
Provides lightweight daily OHLCV candlestick series with exact 50 MA and 20-period
Bollinger Bands (BB Lower 20, BB Middle 20, BB Upper 20) for any stock symbol.

Storage & Caching Design:
- Zero heavy ML/C-extension dependencies (pure stdlib + requests) so it runs smoothly
  on the lightweight Oracle Cloud FastAPI server as well as the local Offline laptop.
- Laptop (Offline/Local): reads trailing ~280 days from `5_year_data/raw/{SYM}_data.csv`
  and tops up with live candles/LTP. (Full 5-year archives never leave the laptop.)
- Oracle Server (Online): fetches compact ~1-year daily OHLCV on demand when a user clicks
  a stock/order, stores only that compact chart payload in MongoDB `stock_chart_cache`
  for the current IST day, and automatically purges stale previous-day documents daily.
"""

from __future__ import annotations
import csv
import math
import time
import logging
import threading
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytz
import requests

from online.db import db_manager

logger = logging.getLogger("VectorTrade.StockChart")
KOLKATA_TZ = pytz.timezone("Asia/Kolkata")
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_LOCAL_DIR = PROJECT_ROOT / "stocks_past_data" / "raw"
RAW_5Y_DIR = PROJECT_ROOT / "5_year_data" / "raw"
GEN_5Y_DIR = PROJECT_ROOT / "5_year_data" / "generated"


def _ist_now() -> datetime:
    return datetime.now(KOLKATA_TZ)


def _next_ist_midnight_utc(now_ist: Optional[datetime] = None) -> datetime:
    now_ist = now_ist or _ist_now()
    next_mid_ist = (now_ist + timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
    return next_mid_ist.astimezone(pytz.UTC).replace(tzinfo=None)


def _clean_symbol(symbol: str) -> str:
    sym = str(symbol or "").strip().upper()
    for suffix in (".NS", ".BO", "-EQ"):
        if sym.endswith(suffix):
            sym = sym[: -len(suffix)]
    return sym


def _sample_std(values: List[float], mean_val: float) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    var = sum((x - mean_val) ** 2 for x in values) / (n - 1)
    return math.sqrt(max(0.0, var))


def compute_candles_with_indicators(bars: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Computes exact 50 MA and 20-period Bollinger Bands matching offline/feature_generator.py
    (pandas rolling(20).std() uses ddof=1 sample standard deviation).
    """
    closes = [float(b["close"]) for b in bars]
    enriched: List[Dict[str, Any]] = []

    for idx, b in enumerate(bars):
        row = {
            "time": str(b["time"])[:10],
            "open": round(float(b["open"]), 2),
            "high": round(float(b["high"]), 2),
            "low": round(float(b["low"]), 2),
            "close": round(float(b["close"]), 2),
            "volume": int(float(b.get("volume") or 0)),
            "ma50": None,
            "bb_middle_20": None,
            "bb_upper_20": None,
            "bb_lower_20": None,
        }

        if idx >= 49:
            ma50 = sum(closes[idx - 49 : idx + 1]) / 50.0
            row["ma50"] = round(ma50, 2)

        if idx >= 19:
            win20 = closes[idx - 19 : idx + 1]
            bb_mid = sum(win20) / 20.0
            bb_std = _sample_std(win20, bb_mid)
            row["bb_middle_20"] = round(bb_mid, 2)
            row["bb_upper_20"] = round(bb_mid + (2.0 * bb_std), 2)
            row["bb_lower_20"] = round(bb_mid - (2.0 * bb_std), 2)

        enriched.append(row)

    return enriched


class StockChartService:
    """Lightweight daily-cached stock candlestick & indicator provider."""

    def __init__(self):
        self._lock = threading.Lock()
        self._mem_cache: Dict[str, Dict[str, Any]] = {}
        self._last_purged_date: Optional[str] = None
        self._ttl_index_ready: bool = False
        self._max_mem_entries: int = 64

    def _ensure_ttl_index(self, col) -> None:
        if self._ttl_index_ready or col is None:
            return
        try:
            col.create_index("expires_at", expireAfterSeconds=0, background=True)
            self._ttl_index_ready = True
        except Exception as e:
            logger.debug(f"Could not ensure TTL index on stock_chart_cache: {e}")

    def purge_stale_cache(self, force: bool = False) -> int:
        """
        Deletes any cached chart documents from previous IST days in both memory and MongoDB.
        Returns count of deleted MongoDB documents.
        """
        today_ist = _ist_now().strftime("%Y-%m-%d")
        with self._lock:
            stale_keys = [k for k, v in self._mem_cache.items() if v.get("cache_date") != today_ist]
            for k in stale_keys:
                self._mem_cache.pop(k, None)

            if not force and self._last_purged_date == today_ist:
                return 0

        deleted = 0
        try:
            col = db_manager.stock_chart_cache
            if col is not None:
                self._ensure_ttl_index(col)
                res = col.delete_many({"cache_date": {"$ne": today_ist}})
                deleted = int(getattr(res, "deleted_count", 0))
                if deleted > 0:
                    logger.info(f"[StockChartCache] Purged {deleted} stale previous-day chart cache entries (keeping {today_ist}).")
            with self._lock:
                self._last_purged_date = today_ist
        except Exception as e:
            logger.debug(f"Error purging stale stock_chart_cache: {e}")
        return deleted

    def _load_local_csv_bars(self, sym: str, max_bars: int = 280) -> List[Dict[str, Any]]:
        """Reads trailing daily candles from laptop-local 5_year_data if present (never on Oracle)."""
        candidate_paths = [
            RAW_LOCAL_DIR / f"{sym}_data.csv",
            RAW_5Y_DIR / f"{sym}_data.csv",
            GEN_5Y_DIR / f"{sym}_data.csv",
        ]
        csv_path = next((p for p in candidate_paths if p.exists()), None)
        if csv_path is None:
            return []

        rows_deque: deque = deque(maxlen=max_bars)
        try:
            with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    rows_deque.append(r)
        except Exception as e:
            logger.debug(f"Failed reading local 5y CSV for {sym}: {e}")
            return []

        by_date: Dict[str, Dict[str, Any]] = {}
        for r in rows_deque:
            dt = str(r.get("Date") or r.get("date") or "").strip()[:10]
            if not dt:
                continue
            try:
                o = float(r.get("Open") or 0.0)
                h = float(r.get("High") or 0.0)
                l = float(r.get("Low") or 0.0)
                c = float(r.get("Close") or 0.0)
                v = float(r.get("Volume") or 0.0)
            except (TypeError, ValueError):
                continue
            if o <= 0 or h <= 0 or l <= 0 or c <= 0:
                continue
            by_date[dt] = {"time": dt, "open": o, "high": h, "low": l, "close": c, "volume": int(v)}

        return [by_date[d] for d in sorted(by_date.keys())]

    def _fetch_yahoo_daily_bars(self, sym: str, range_str: str = "1y") -> Dict[str, Any]:
        """Fetches lightweight NSE daily OHLCV bars directly from Yahoo Finance v8 chart JSON."""
        ticker = f"{sym}.NS"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) VectorTrade/2.0"}
        last_err = None

        for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
            url = f"https://{host}/v8/finance/chart/{ticker}?range={range_str}&interval=1d"
            try:
                resp = requests.get(url, headers=headers, timeout=8)
                if resp.status_code != 200:
                    last_err = f"HTTP {resp.status_code}"
                    continue
                payload = resp.json()
                results = payload.get("chart", {}).get("result") or []
                if not results:
                    last_err = "Empty chart result"
                    continue
                res0 = results[0]
                meta = res0.get("meta") or {}
                timestamps = res0.get("timestamp") or []
                quote = (res0.get("indicators", {}).get("quote") or [{}])[0]
                opens = quote.get("open") or []
                highs = quote.get("high") or []
                lows = quote.get("low") or []
                closes = quote.get("close") or []
                volumes = quote.get("volume") or []

                by_date: Dict[str, Dict[str, Any]] = {}
                for i, ts in enumerate(timestamps):
                    if ts is None:
                        continue
                    try:
                        o = opens[i] if i < len(opens) else None
                        h = highs[i] if i < len(highs) else None
                        l = lows[i] if i < len(lows) else None
                        c = closes[i] if i < len(closes) else None
                        v = volumes[i] if i < len(volumes) else 0
                        if o is None or h is None or l is None or c is None:
                            continue
                        o_f, h_f, l_f, c_f = float(o), float(h), float(l), float(c)
                        if o_f <= 0 or h_f <= 0 or l_f <= 0 or c_f <= 0:
                            continue
                        dt_str = datetime.fromtimestamp(int(ts), tz=KOLKATA_TZ).strftime("%Y-%m-%d")
                        by_date[dt_str] = {
                            "time": dt_str,
                            "open": o_f,
                            "high": h_f,
                            "low": l_f,
                            "close": c_f,
                            "volume": int(float(v or 0)),
                        }
                    except (TypeError, ValueError):
                        continue

                bars = [by_date[d] for d in sorted(by_date.keys())]
                return {
                    "bars": bars,
                    "meta_price": float(meta.get("regularMarketPrice") or 0.0),
                    "prev_close": float(meta.get("chartPreviousClose") or meta.get("previousClose") or 0.0),
                    "company_name": str(meta.get("longName") or meta.get("shortName") or sym).strip(),
                }
            except Exception as e:
                last_err = str(e)
                continue

        logger.warning(f"[StockChart] Live Yahoo fetch failed for {sym}: {last_err}")
        return {"bars": [], "meta_price": 0.0, "prev_close": 0.0, "company_name": sym}

    def _get_live_ltp_and_context(self, sym: str) -> Dict[str, Any]:
        """Resolves live MegaBull LTP and any active order/holding price levels for this symbol."""
        live_ltp = 0.0
        order_context: Optional[Dict[str, Any]] = None

        try:
            from online.services.megabull_service import megabull_service
            ltp_val = megabull_service.get_ltp(sym)
            if ltp_val is not None and float(ltp_val) > 0:
                live_ltp = round(float(ltp_val), 2)
        except Exception:
            pass

        try:
            # Prefer active staged/running order, fallback to watchlist signal
            if db_manager.staged_orders is not None:
                st_doc = db_manager.staged_orders.find_one(
                    {"symbol": sym},
                    sort=[("created_at", -1)],
                )
                if st_doc:
                    order_context = {
                        "source": "staged_order",
                        "status": str(st_doc.get("status") or ""),
                        "action": str(st_doc.get("action") or "BUY"),
                        "strategy": str(st_doc.get("strategy") or "Global Strategy"),
                        "entry_price": float(st_doc.get("entry_price") or st_doc.get("price") or 0.0) or None,
                        "sl_price": float(st_doc.get("sl_price") or 0.0) or None,
                        "target_price": float(st_doc.get("target_price") or 0.0) or None,
                    }
            if order_context is None and db_manager.signals_watchlist is not None:
                sig_doc = db_manager.signals_watchlist.find_one(
                    {"symbol": sym},
                    sort=[("date", -1), ("valid_for_date", -1)],
                )
                if sig_doc:
                    entry_val = float(sig_doc.get("entry_price") or sig_doc.get("buy_trigger") or 0.0)
                    sl_val = float(sig_doc.get("sl_price") or 0.0)
                    tgt_val = float(sig_doc.get("target_price") or sig_doc.get("target_1_2") or 0.0)
                    if tgt_val <= 0 and entry_val > 0 and sl_val > 0 and entry_val > sl_val:
                        tgt_val = round(entry_val + 2.0 * (entry_val - sl_val), 2)
                    order_context = {
                        "source": "signals_watchlist",
                        "status": str(sig_doc.get("status") or "ARMED"),
                        "action": str(sig_doc.get("action") or "BUY"),
                        "strategy": str(sig_doc.get("strategy") or "Global Strategy"),
                        "predicted_r": float(sig_doc.get("predicted_r") or 0.0) or None,
                        "entry_price": entry_val or None,
                        "sl_price": sl_val or None,
                        "target_price": tgt_val or None,
                    }
        except Exception:
            pass

        return {"live_ltp": live_ltp, "order_context": order_context}

    def get_stock_chart_data(
        self,
        symbol: str,
        days: int = 180,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """
        Returns daily candlesticks + 50 MA + BB Lower/Middle/Upper 20 for `symbol`.
        Uses today's MongoDB/memory cache first (auto-purging previous days),
        falls back to laptop 5Y CSV + live top-up or Oracle lightweight 1Y fetch.
        """
        sym = _clean_symbol(symbol)
        if not sym:
            return {"status": "ERROR", "message": "Invalid stock symbol."}

        days = max(30, min(int(days or 180), 240))
        now_ist = _ist_now()
        today_ist = now_ist.strftime("%Y-%m-%d")

        # Auto-purge stale previous-day documents
        self.purge_stale_cache(force=False)

        cached_entry: Optional[Dict[str, Any]] = None
        if not force_refresh:
            with self._lock:
                mem_doc = self._mem_cache.get(sym)
                if mem_doc and mem_doc.get("cache_date") == today_ist:
                    cached_entry = dict(mem_doc)
                    cached_entry["cache_hit"] = True

            if cached_entry is None:
                try:
                    col = db_manager.stock_chart_cache
                    if col is not None:
                        db_doc = col.find_one({"_id": f"{sym}_{today_ist}", "cache_date": today_ist})
                        if db_doc and isinstance(db_doc.get("candles"), list) and db_doc["candles"]:
                            cached_entry = {
                                "symbol": sym,
                                "company_name": db_doc.get("company_name", sym),
                                "cache_date": today_ist,
                                "data_source": db_doc.get("data_source", "MONGODB_DAILY_CACHE"),
                                "candles": list(db_doc["candles"]),
                                "cached_at": db_doc.get("cached_at", ""),
                                "cache_hit": True,
                            }
                            with self._lock:
                                if len(self._mem_cache) >= self._max_mem_entries:
                                    self._mem_cache.clear()
                                self._mem_cache[sym] = dict(cached_entry)
                except Exception as e:
                    logger.debug(f"Mongo stock_chart_cache read failed for {sym}: {e}")

        if cached_entry is None:
            # Cache miss: build compact daily series with warmup for accurate 50MA & BB20
            local_bars = self._load_local_csv_bars(sym, max_bars=280)
            yahoo_res = {"bars": [], "meta_price": 0.0, "prev_close": 0.0, "company_name": sym}

            if local_bars:
                last_local_dt = local_bars[-1]["time"]
                data_source = "LOCAL_5Y_ARCHIVE"
                # Top up recent sessions if local CSV is behind today
                if last_local_dt < today_ist:
                    yahoo_res = self._fetch_yahoo_daily_bars(sym, range_str="1mo")
                    if yahoo_res["bars"]:
                        merged = {b["time"]: b for b in local_bars}
                        for yb in yahoo_res["bars"]:
                            merged[yb["time"]] = yb
                        local_bars = [merged[d] for d in sorted(merged.keys())][-280:]
                        data_source = "LOCAL_5Y_LIVE_SYNC"
                bars = local_bars
                company_name = yahoo_res.get("company_name") or sym
            else:
                yahoo_res = self._fetch_yahoo_daily_bars(sym, range_str="1y")
                bars = yahoo_res["bars"]
                company_name = yahoo_res.get("company_name") or sym
                data_source = "LIVE_MARKET_DAILY_CACHE"

            if not bars:
                return {
                    "status": "ERROR",
                    "symbol": sym,
                    "message": f"Unable to fetch historical daily candles for {sym}.",
                }

            all_enriched = compute_candles_with_indicators(bars)
            # Store compact max 220 candles so range selector (3M/6M/1Y) works cleanly
            compact_candles = all_enriched[-220:]
            cached_at = now_ist.strftime("%Y-%m-%d %H:%M:%S IST")

            cached_entry = {
                "symbol": sym,
                "company_name": company_name,
                "cache_date": today_ist,
                "data_source": data_source,
                "candles": compact_candles,
                "cached_at": cached_at,
                "cache_hit": False,
            }

            with self._lock:
                if len(self._mem_cache) >= self._max_mem_entries:
                    self._mem_cache.clear()
                self._mem_cache[sym] = dict(cached_entry)

            # Save today's compact chart payload to MongoDB (auto-purged daily)
            try:
                col = db_manager.stock_chart_cache
                if col is not None:
                    self._ensure_ttl_index(col)
                    col.update_one(
                        {"_id": f"{sym}_{today_ist}"},
                        {
                            "$set": {
                                "symbol": sym,
                                "company_name": company_name,
                                "cache_date": today_ist,
                                "data_source": data_source,
                                "candles": compact_candles,
                                "cached_at": cached_at,
                                "expires_at": _next_ist_midnight_utc(now_ist),
                            }
                        },
                        upsert=True,
                    )
            except Exception as e:
                logger.debug(f"Could not write stock_chart_cache for {sym}: {e}")

        # Overlay real-time LTP on tail candle & return requested slice
        candles = [dict(c) for c in cached_entry["candles"]]
        ctx_info = self._get_live_ltp_and_context(sym)
        live_ltp = ctx_info["live_ltp"]

        if live_ltp > 0 and candles:
            last_dt = candles[-1]["time"]
            is_mkt_open = False
            try:
                from online.services.megabull_service import megabull_service
                is_mkt_open = megabull_service.is_market_open()
            except Exception:
                pass

            if last_dt == today_ist:
                candles[-1]["close"] = live_ltp
                candles[-1]["high"] = round(max(float(candles[-1]["high"]), live_ltp), 2)
                candles[-1]["low"] = round(min(float(candles[-1]["low"]), live_ltp), 2)
                candles = compute_candles_with_indicators(candles)
            elif is_mkt_open and last_dt < today_ist:
                candles.append({
                    "time": today_ist,
                    "open": live_ltp,
                    "high": live_ltp,
                    "low": live_ltp,
                    "close": live_ltp,
                    "volume": 0,
                })
                candles = compute_candles_with_indicators(candles)

        visible_candles = candles[-days:]
        latest = visible_candles[-1]
        prev = visible_candles[-2] if len(visible_candles) >= 2 else latest
        ref_price = live_ltp if live_ltp > 0 else float(latest["close"])
        prev_close = float(prev["close"])
        day_change = round(ref_price - prev_close, 2)
        day_change_pct = round((day_change / prev_close) * 100.0, 2) if prev_close > 0 else 0.0

        return {
            "status": "SUCCESS",
            "symbol": sym,
            "company_name": cached_entry.get("company_name", sym),
            "cache_date": today_ist,
            "cache_hit": bool(cached_entry.get("cache_hit", False)),
            "cached_at": cached_entry.get("cached_at", ""),
            "data_source": cached_entry.get("data_source", ""),
            "live_ltp": round(ref_price, 2),
            "prev_close": round(prev_close, 2),
            "day_change": day_change,
            "day_change_pct": day_change_pct,
            "latest_candle": latest,
            "candles": visible_candles,
            "total_candles": len(visible_candles),
            "order_context": ctx_info["order_context"],
        }


stock_chart_service = StockChartService()
