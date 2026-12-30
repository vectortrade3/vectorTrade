"""
Verification Tests for Strategy-Filtered Profit, Capital & Orders Report (`/megabull/report` & `/api/megabull/report`):
  - Filter across All Strategies, Global Strategy, Pair Trading, and RSI Strategy
  - Accurate Open Trades, Settled Trades, and Old / Past Orders visibility per strategy
  - Exact Total Money Put In, Currently Put In, and Overall Profit calculations per strategy
  - Combined Strategy + Date Range filtering
"""

from __future__ import annotations

from unittest.mock import patch
from fastapi.testclient import TestClient

from online.app import app
from online.config import settings
from online.db import db_manager
from online.services.orders_service import orders_service


class _MemCol:
    def __init__(self, docs=None):
        self.docs = list(docs or [])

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
                if "$nin" in v and val in v["$nin"]:
                    return False
            elif val != v:
                return False
        return True

    def find_one(self, filt=None, projection=None):
        for d in self.docs:
            if self._matches(d, filt or {}):
                return dict(d)
        return None

    def find(self, filt=None, projection=None):
        return [dict(d) for d in self.docs if self._matches(d, filt or {})]

    def count_documents(self, filt=None):
        return len(self.find(filt))


class _MemDB:
    def __init__(self, seed_cols):
        self.cols = {k: _MemCol(v) for k, v in seed_cols.items()}

    def __getitem__(self, name):
        if name not in self.cols:
            self.cols[name] = _MemCol()
        return self.cols[name]

    def command(self, name):
        return {"ok": 1}


def test_megabull_report_strategy_filter_open_settled_old_and_capital():
    seed = {
        "staged_orders": [
            # Active running Global holding
            {
                "symbol": "INFY",
                "strategy": "Global Strategy",
                "action": "BUY",
                "quantity": 10,
                "entry_price": 1500.0,
                "sl_price": 1440.0,
                "target_price": 1620.0,
                "execution_date": "2026-12-28",
                "status": "RUNNING",
            },
            # Active running Pair leg
            {
                "symbol": "AXISBANK",
                "strategy": "Pair Trading",
                "pair_id": "AXISBANK-SBIN",
                "action": "BUY",
                "quantity": 10,
                "entry_price": 1100.0,
                "sl_price": 1060.0,
                "target_price": 1180.0,
                "execution_date": "2026-12-29",
                "status": "RUNNING",
            },
            # Active running RSI holding
            {
                "symbol": "TCS",
                "strategy": "RSI Strategy",
                "action": "BUY",
                "quantity": 5,
                "entry_price": 4000.0,
                "sl_price": 3800.0,
                "target_price": 4300.0,
                "execution_date": "2026-12-29",
                "status": "RUNNING",
            },
            # Historical staged entry now completed
            {
                "symbol": "SBIN",
                "strategy": "Pair Trading",
                "pair_id": "AXISBANK-SBIN",
                "action": "SELL",
                "quantity": 20,
                "entry_price": 800.0,
                "execution_date": "2026-12-10",
                "status": "COMPLETED",
            },
            {
                "symbol": "WIPRO",
                "strategy": "RSI Strategy",
                "action": "BUY",
                "quantity": 50,
                "entry_price": 300.0,
                "execution_date": "2026-12-15",
                "status": "COMPLETED",
            },
        ],
        "trade_history": [
            {
                "symbol": "RELIANCE",
                "strategy_name": "Global Strategy",
                "buy_date": "2026-12-02",
                "closed_date": "2026-12-08",
                "qty": 10,
                "entry_price": 1300.0,
                "amt_invested": 13000.0,
                "net_pnl": 1200.0,
                "status": "COMPLETED",
            },
        ],
        "daily_orders_audit": [
            {
                "execution_date": "2026-12-29",
                "signal_date": "2026-12-28",
                "records": [
                    {
                        "symbol": "TCS",
                        "strategy": "RSI Strategy",
                        "action": "BUY",
                        "entry_price": 4000.0,
                        "sl_price": 3800.0,
                        "target_price": 4300.0,
                        "quantity": 5,
                        "investment_amount": 20000.0,
                        "selection_stage": "SELECTED",
                    },
                    {
                        "symbol": "HCLTECH",
                        "strategy": "RSI Strategy",
                        "action": "BUY",
                        "entry_price": 1800.0,
                        "sl_price": 1700.0,
                        "target_price": 1950.0,
                        "quantity": 0,
                        "investment_amount": 0.0,
                        "selection_stage": "NOT_SELECTED",
                        "selection_reason": "ML prob below cutoff",
                    },
                ],
            },
        ],
        "signals_watchlist": [],
    }

    fake_summary = {
        "status": "SUCCESS",
        "total_capital_had": 500000.0,
        "capital_put_in_stocks": 46000.0,
        "capital_remaining": 454000.0,
        "holdings": [],
        "holdings_count": 3,
        "total_pnl": 1500.0,
        "valid_orders": [
            {
                "order_id": "HOLD_INFY",
                "symbol": "INFY",
                "category": "RUNNING",
                "action": "BUY (LONG)",
                "quantity": 10,
                "order_price": 1500.0,
                "ltp": 1550.0,
                "capital_put": 15000.0,
                "current_valuation": 15500.0,
                "unrealized_pnl": 500.0,
                "net_pnl": 430.0,
                "pnl_pct": 3.33,
                "status": "RUNNING",
                "product": "CNC (Delivery Long)",
            },
            {
                "order_id": "HOLD_AXISBANK",
                "symbol": "AXISBANK",
                "category": "RUNNING",
                "action": "BUY (LONG)",
                "quantity": 10,
                "order_price": 1100.0,
                "ltp": 1080.0,
                "capital_put": 11000.0,
                "current_valuation": 10800.0,
                "unrealized_pnl": -200.0,
                "net_pnl": -255.0,
                "pnl_pct": -1.82,
                "status": "RUNNING",
                "product": "CNC (Delivery Long)",
            },
            {
                "order_id": "HOLD_TCS",
                "symbol": "TCS",
                "category": "RUNNING",
                "action": "BUY (LONG)",
                "quantity": 5,
                "order_price": 4000.0,
                "ltp": 4240.0,
                "capital_put": 20000.0,
                "current_valuation": 21200.0,
                "unrealized_pnl": 1200.0,
                "net_pnl": 1110.0,
                "pnl_pct": 6.0,
                "status": "RUNNING",
                "product": "CNC (Delivery Long)",
            },
        ],
        "incomplete_orders_count": 3,
        "running_orders_count": 3,
        "completed_orders": [
            {
                "order_id": "CLOSED_1",
                "symbol": "RELIANCE",
                "category": "COMPLETED",
                "action": "BUY & SELL (CLOSED)",
                "quantity": 10,
                "order_price": 1300.0,
                "exit_price": 1425.0,
                "capital_put": 13000.0,
                "gross_pnl": 1250.0,
                "brokerage": 40.0,
                "taxes": 10.0,
                "total_charges": 50.0,
                "net_pnl": 1200.0,
                "pnl_pct": 9.23,
                "product": "CNC (Delivery)",
                "closed_date": "2026-12-08",
            },
            {
                "order_id": "CLOSED_2",
                "symbol": "SBIN",
                "category": "COMPLETED",
                "action": "BUY & SELL (CLOSED)",
                "quantity": 20,
                "order_price": 800.0,
                "exit_price": 780.0,
                "capital_put": 16000.0,
                "gross_pnl": -400.0,
                "brokerage": 40.0,
                "taxes": 10.0,
                "total_charges": 50.0,
                "net_pnl": -450.0,
                "pnl_pct": -2.81,
                "product": "CNC (Delivery)",
                "closed_date": "2026-12-12",
            },
            {
                "order_id": "CLOSED_3",
                "symbol": "WIPRO",
                "category": "COMPLETED",
                "action": "BUY & SELL (CLOSED)",
                "quantity": 50,
                "order_price": 300.0,
                "exit_price": 321.0,
                "capital_put": 15000.0,
                "gross_pnl": 1050.0,
                "brokerage": 40.0,
                "taxes": 10.0,
                "total_charges": 50.0,
                "net_pnl": 1000.0,
                "pnl_pct": 6.67,
                "product": "CNC (Delivery)",
                "closed_date": "2026-12-18",
            },
        ],
        "completed_orders_count": 3,
        "transactions": [
            {"transaction_id": "TX1", "date": "2026-12-08", "time": "15:30:00", "type": "TRADE_SETTLEMENT", "badge": "SELL", "particulars": "RELIANCE", "symbol": "RELIANCE", "action": "CREDIT", "gross_amount": 1250.0, "brokerage": 40.0, "taxes": 10.0, "net_amount": 1200.0, "running_balance": 501200.0, "status": "SETTLED"},
            {"transaction_id": "TX2", "date": "2026-12-12", "time": "15:30:00", "type": "TRADE_SETTLEMENT", "badge": "SELL", "particulars": "SBIN", "symbol": "SBIN", "action": "DEBIT", "gross_amount": -400.0, "brokerage": 40.0, "taxes": 10.0, "net_amount": -450.0, "running_balance": 500750.0, "status": "SETTLED"},
            {"transaction_id": "TX3", "date": "2026-12-18", "time": "15:30:00", "type": "TRADE_SETTLEMENT", "badge": "SELL", "particulars": "WIPRO", "symbol": "WIPRO", "action": "CREDIT", "gross_amount": 1050.0, "brokerage": 40.0, "taxes": 10.0, "net_amount": 1000.0, "running_balance": 501750.0, "status": "SETTLED"},
        ],
        "transactions_count": 3,
        "total_brokerage_paid": 120.0,
        "total_taxes_paid": 30.0,
        "total_charges_paid": 150.0,
        "gross_realized_pnl": 1900.0,
        "net_realized_pnl": 1750.0,
        "total_net_pnl": 3250.0,
        "monthly_reports": {},
    }

    mem_db = _MemDB(seed)
    db_manager.set_mock_db(mem_db)
    orders_service.invalidate_cache()

    try:
        with patch("online.services.megabull_service.megabull_service.get_portfolio_summary", return_value=fake_summary):
            with TestClient(app, follow_redirects=False) as client:
                login_r = client.post(
                    "/login",
                    data={"username": settings.auth_username, "password": settings.auth_password},
                )
                assert login_r.status_code == 303

                # 1. All Strategies view renders Open, Settled, Old Orders & Breakdown
                r_all = client.get("/megabull/report")
                assert r_all.status_code == 200
                html = r_all.text
                assert "Strategy Filter" in html
                assert "Currently Open Trades" in html
                assert "Old / Past Orders Log" in html
                assert "Total Money Put In (All)" in html
                assert "Currently Put In (Open Trades)" in html
                assert "₹90,000.00" in html  # Total Money Put In = 46,000 open + 44,000 settled
                assert "₹46,000.00" in html  # Currently Put In = INFY 15k + AXIS 11k + TCS 20k

                # 2. Global Strategy Filter
                r_glb = client.get("/api/megabull/report?strategy=Global%20Strategy").json()
                assert r_glb["selected_strategy"] == "Global Strategy"
                assert [o["symbol"] for o in r_glb["open_trades"]] == ["INFY"]
                assert [c["symbol"] for c in r_glb["settled_trades"]] == ["RELIANCE"]
                assert r_glb["currently_put_in"] == 15000.0
                assert r_glb["settled_capital_put"] == 13000.0
                assert r_glb["total_money_put_in"] == 28000.0
                assert r_glb["net_realized_pnl"] == 1200.0
                assert r_glb["open_unrealized_pnl"] == 500.0
                assert r_glb["total_net_pnl"] == 1700.0

                # 3. Pair Trading Filter
                r_pair = client.get("/api/megabull/report?strategy=Pair%20Trading").json()
                assert r_pair["selected_strategy"] == "Pair Trading"
                assert [o["symbol"] for o in r_pair["open_trades"]] == ["AXISBANK"]
                assert [c["symbol"] for c in r_pair["settled_trades"]] == ["SBIN"]
                assert r_pair["currently_put_in"] == 11000.0
                assert r_pair["total_money_put_in"] == 27000.0
                assert r_pair["net_realized_pnl"] == -450.0
                assert r_pair["open_unrealized_pnl"] == -200.0
                assert r_pair["total_net_pnl"] == -650.0
                assert sorted(r["symbol"] for r in r_pair["old_orders"]) == ["AXISBANK", "SBIN"]

                # 4. RSI Strategy Filter (both HTML & API + Date combination)
                r_rsi_html = client.get("/megabull/report?strategy=RSI%20Strategy")
                assert r_rsi_html.status_code == 200
                assert "WIPRO" in r_rsi_html.text
                assert "TCS" in r_rsi_html.text
                assert "HCLTECH" in r_rsi_html.text
                assert "RELIANCE" not in r_rsi_html.text  # Global trade excluded cleanly

                r_rsi = client.get("/api/megabull/report?strategy=RSI%20Strategy").json()
                assert r_rsi["currently_put_in"] == 20000.0
                assert r_rsi["settled_capital_put"] == 15000.0
                assert r_rsi["total_money_put_in"] == 35000.0
                assert r_rsi["net_realized_pnl"] == 1000.0
                assert r_rsi["open_unrealized_pnl"] == 1200.0
                assert r_rsi["total_net_pnl"] == 2200.0
                assert sorted(r["symbol"] for r in r_rsi["old_orders"]) == ["HCLTECH", "TCS", "WIPRO"]

                # 5. Date + Strategy combined filter (only historical settled window 2026-12-10..2026-12-20)
                r_rsi_range = client.get(
                    "/api/megabull/report?strategy=RSI%20Strategy&from_date=2026-12-10&to_date=2026-12-20"
                ).json()
                assert r_rsi_range["open_trades_count"] == 0
                assert [c["symbol"] for c in r_rsi_range["settled_trades"]] == ["WIPRO"]
                assert r_rsi_range["currently_put_in"] == 0.0
                assert r_rsi_range["total_money_put_in"] == 15000.0
                assert r_rsi_range["total_net_pnl"] == 1000.0
    finally:
        db_manager.reset_client()
        orders_service.invalidate_cache()


def test_megabull_401_api_expired_danger_banner():
    mem_db = _MemDB({"staged_orders": [], "trade_history": [], "daily_orders_audit": [], "signals_watchlist": []})
    err_summary = {
        "status": "ERROR",
        "account": {
            "status": "ERROR",
            "http_status": 401,
            "error": 'HTTP 401: {"error":"AuthenticationException","message":["Invalid or expired API key"]}',
            "full_name": "MegaBull User",
            "premium_type": "FREE",
            "brokerage": 20.0,
            "virtual_money": 0.0,
            "virtual_money_blocked": 0.0,
            "virtual_money_left": 0.0,
            "margin_utilization_pct": 0.0,
        },
        "total_capital_had": 0.0,
        "capital_put_in_stocks": 0.0,
        "capital_remaining": 0.0,
        "holdings": [],
        "holdings_count": 0,
        "total_invested": 0.0,
        "total_current": 0.0,
        "total_pnl": 0.0,
        "total_pnl_pct": 0.0,
        "net_worth": 0.0,
        "positions": [],
        "positions_count": 0,
        "orders": {"open": [], "executed": []},
        "valid_orders": [],
        "incomplete_orders": [],
        "incomplete_orders_count": 0,
        "running_orders_count": 0,
        "pending_orders_count": 0,
        "completed_orders": [],
        "completed_orders_count": 0,
        "transactions": [],
        "transactions_count": 0,
        "total_brokerage_paid": 0.0,
        "total_taxes_paid": 0.0,
        "total_charges_paid": 0.0,
        "gross_realized_pnl": 0.0,
        "net_realized_pnl": 0.0,
        "total_net_pnl": 0.0,
        "monthly_reports": {},
        "last_synced": "2026-12-30 16:30:00",
    }

    db_manager.set_mock_db(mem_db)
    orders_service.invalidate_cache()

    try:
        with patch("online.services.megabull_service.megabull_service.get_portfolio_summary", return_value=err_summary):
            with TestClient(app, follow_redirects=False) as client:
                assert client.post(
                    "/login",
                    data={"username": settings.auth_username, "password": settings.auth_password},
                ).status_code == 303

                for url in ("/megabull", "/megabull/report"):
                    resp = client.get(url)
                    assert resp.status_code == 200
                    assert 'id="megabullApiErrorBanner"' in resp.text
                    assert "API Key Expired" in resp.text
                    assert "MEGABULL_API_KEY" in resp.text
                    assert "Invalid or expired API key" in resp.text

                r_mb = client.get("/megabull")
                assert "Auth Error (401)" in r_mb.text
    finally:
        db_manager.reset_client()
        orders_service.invalidate_cache()


def test_megabull_report_settled_trades_populate_old_orders_even_when_staged_dateless_under_date_filter():
    """
    Regression test for: `0 Orders` shown alongside `3 Settled` (+₹453.91) when filtered by strategy & date range.
    Even when MongoDB staged_orders lack explicit dates (or settled trades come from prior entry sessions),
    settled/open trades in the filtered range must appear in `old_orders` (Tracked Orders History).
    """
    from bson import ObjectId
    from datetime import datetime, timezone

    oid_1 = ObjectId.from_datetime(datetime(2026, 12, 10, 9, 15, tzinfo=timezone.utc))
    seed = {
        "staged_orders": [
            # Dateless MongoDB order except ObjectId generation time in range, plus NO staged doc for WIPRO/SBIN
            {
                "_id": oid_1,
                "symbol": "ITC",
                "strategy": "Global Strategy",
                "action": "BUY",
                "quantity": 10,
                "entry_price": 450.0,
                "status": "COMPLETED",
            },
        ],
        "daily_orders_audit": [],
        "trading_settings": [{"_id": "default_trading_settings", "custom_capital_limit": 100000.0}],
    }
    mem_db = _MemDB(seed)
    fake_summary = {
        "account": {"virtual_money": 523616.38, "virtual_money_left": 523616.38, "virtual_money_blocked": 0.0},
        "holdings": [],
        "completed_orders": [
            {
                "symbol": "ITC",
                "qty": 10,
                "entry_price": 450.0,
                "exit_price": 470.0,
                "capital_put": 4500.0,
                "gross_pnl": 200.0,
                "brokerage": 40.0,
                "taxes": 22.0,
                "net_pnl": 138.0,
                "closed_date": "2026-12-15",
            },
            {
                "symbol": "WIPRO",
                "qty": 20,
                "entry_price": 500.0,
                "exit_price": 512.0,
                "capital_put": 10000.0,
                "gross_pnl": 240.0,
                "brokerage": 40.0,
                "taxes": 26.0,
                "net_pnl": 174.0,
                "closed_date": "2026-12-18",
            },
            {
                "symbol": "SBIN",
                "qty": 15,
                "entry_price": 779.18,
                "exit_price": 793.12,
                "capital_put": 11687.75,
                "gross_pnl": 209.15,
                "brokerage": 40.0,
                "taxes": 27.24,
                "net_pnl": 141.91,
                "closed_date": "2026-12-22",
            },
        ],
        "incomplete_orders": [],
        "orders": {"open": [], "executed": []},
        "total_capital_had": 523616.38,
        "capital_put_in_stocks": 0.0,
        "capital_remaining": 523616.38,
        "total_pnl": 0.0,
        "last_synced": "2026-12-30 16:30:00",
    }

    db_manager.set_mock_db(mem_db)
    orders_service.invalidate_cache()
    try:
        rep = orders_service.get_strategy_report_data(
            raw_summary=fake_summary,
            strategy_filter="Global Strategy",
            from_date="2026-12-01",
            to_date="2026-12-30",
        )
        assert rep["settled_trades_count"] == 3
        assert rep["old_orders_count"] >= 3
        syms_in_old = {r["symbol"] for r in rep["old_orders"]}
        assert {"ITC", "WIPRO", "SBIN"}.issubset(syms_in_old)
        assert round(rep["net_realized_pnl"], 2) == 453.91
    finally:
        db_manager.reset_client()
        orders_service.invalidate_cache()


def test_market_aware_cache_windows_and_eod_reuse():
    """
    Verifies:
      1. `get_market_cache_window_key` switches cleanly at 09:15 OPEN, 15:30 EOD, and 16:00 EOD.
      2. MegaBullService caches across the closed EOD window (zero repeated HTTP requests)
         while respecting a 5-min (300s) TTL during open market hours.
    """
    from datetime import datetime
    from core.schedule_utils import get_market_cache_window_key, is_nse_market_open, IST_TZ
    from online.services.megabull_service import MegaBullService

    pre_open = IST_TZ.localize(datetime(2026, 12, 30, 9, 10))
    open_mkt = IST_TZ.localize(datetime(2026, 12, 30, 10, 30))
    post_close = IST_TZ.localize(datetime(2026, 12, 30, 15, 35))
    post_4pm = IST_TZ.localize(datetime(2026, 12, 30, 16, 5))
    weekend_sat = IST_TZ.localize(datetime(2026, 12, 26, 12, 0))

    assert is_nse_market_open(pre_open) is False
    assert is_nse_market_open(open_mkt) is True
    assert is_nse_market_open(post_close) is False
    assert is_nse_market_open(weekend_sat) is False

    assert get_market_cache_window_key(pre_open) == "EOD_2026-12-29_1600"
    assert get_market_cache_window_key(open_mkt) == "OPEN_2026-12-30"
    assert get_market_cache_window_key(post_close) == "EOD_2026-12-30_1530"
    assert get_market_cache_window_key(post_4pm) == "EOD_2026-12-30_1600"
    assert get_market_cache_window_key(weekend_sat) == "EOD_2026-12-25_1600"

    svc = MegaBullService(api_key="test_key", user_id="1", base_url="http://mock.local")
    assert svc.cache_ttl == 300

    calls = {"n": 0}

    def fake_get(*args, **kwargs):
        calls["n"] += 1
        class _Resp:
            status_code = 200
            def json(self):
                return {"data": {"user": {"virtualMoney": 100000, "virtualMoneyLeft": 100000, "virtualMoneyBlocked": 0}}}
        return _Resp()

    # Closed EOD window should reuse cached value even if > 300s have elapsed
    with patch("core.schedule_utils.get_market_cache_window_key", return_value="EOD_2026-12-30_1600"), \
         patch("online.services.megabull_service.requests.get", side_effect=fake_get):
        svc.get_account_details()
        # Simulate 2 hours passing within the same EOD window
        svc._cache_time["account_details"] -= 7200
        svc.get_account_details()
        assert calls["n"] == 1

        # Rolling into an open window refreshes cleanly, then reuses within 5-min (300s) TTL, and refreshes after 300s
        with patch("core.schedule_utils.get_market_cache_window_key", return_value="OPEN_2026-12-31"):
            svc.get_account_details()
            assert calls["n"] == 2
            svc.get_account_details()
            assert calls["n"] == 2
            svc._cache_time["account_details"] -= 301
            svc.get_account_details()
            assert calls["n"] == 3

