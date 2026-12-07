"""
VectorTrade Online Upgrade Tests:
1. Full active budget utilization (no max-3 cap and no 50% daily cap).
2. Atomic 2-leg Pair Trading allocation (both legs confirmed together or both skipped).
3. Square Off /w Trade (SQUARE_OFF_WITH_TRADE):
   - Off-market click arms exit AND recomputes Confirmed Orders using freed capital,
     marking unlocked rows with `after_square_off=True` while keeping displayed
     remaining/budget KPIs at real current values.
   - Market-open LiveSyncWorker exits holdings first then submits same-day trades.
   - Standard Square Off All (LIQUIDATE_ONLY) keeps new buys halted.
4. UI route smoke checks confirming removal of 50 MA / Filter Pipeline and addition
   of Square Off /w Trade.
"""

import unittest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from online.services.risk_calculator import RiskCalculator
from online.services.megabull_service import MegaBullService
from online.services.live_sync_worker import LiveSyncWorker
from online.app import app


class TestOnlinePairAndSquareOffTrade(unittest.TestCase):
    def test_01_full_budget_no_3_trade_or_half_budget_cap(self):
        """More than 3 affordable setups (>50% of 100k) are all confirmed until 100k budget exhausts."""
        candidates = [
            {
                "symbol": f"STK{i}",
                "name": f"Stock {i}",
                "status": "ARMED",
                "strategy": "Global Strategy",
                "action": "BUY",
                "predicted_r": 2.5 - i * 0.05,
                "entry_price": 100.0,
                "sl_price": 90.0,  # Rs 10 risk -> 1% of 100k = 100 shares -> Rs 10,000 each
            }
            for i in range(1, 9)  # 8 x Rs 10,000 = Rs 80,000 (80% of 100k)
        ]

        calc = RiskCalculator()
        with patch.object(calc, "get_candidate_setups", return_value=candidates), \
             patch.object(calc, "get_trading_settings", return_value={
                 "custom_capital_limit": 100000.0,
                 "broker_total_capital": 500000.0,
                 "broker_available_balance": 500000.0,
                 "broker_used_capital": 0.0,
                 "effective_capital": 100000.0,
                 "allocated_used_capital": 0.0,
                 "allocated_remaining_capital": 100000.0,
                 "risk_pct_per_trade": 1.0,
             }), \
             patch("online.services.megabull_service.megabull_service.get_liquidation_status", return_value={"armed": False, "status": "NONE"}), \
             patch("online.services.megabull_service.megabull_service.is_buying_halted_by_liquidation", return_value=(False, "", {})), \
             patch("online.services.megabull_service.megabull_service.get_holdings", return_value=[]):
            plan = calc.evaluate_and_allocate_candidate_orders(custom_capital_limit=100000.0, auto_stage_confirmed=False)

        self.assertEqual(plan["confirmed_orders_count"], 8)
        self.assertAlmostEqual(plan["total_committed_capital"], 80000.0, places=2)
        self.assertAlmostEqual(plan["remaining_unallocated_cash"], 20000.0, places=2)

    def test_02_atomic_pair_trade_skips_both_legs_when_only_one_fits(self):
        """
        With Rs 15,000 remaining cash, a pair needing Rs 10,000 + Rs 10,000 = Rs 20,000
        MUST skip BOTH legs rather than placing only Leg 1.
        """
        # Risk = 1% of 100,000 = 1,000; 10% position cap = 10,000 per stock -> qty*entry = 10,000
        candidates = [
            {
                "symbol": "BIGBUY",
                "status": "ARMED",
                "strategy": "Global Strategy",
                "action": "BUY",
                "predicted_r": 3.0,
                "entry_price": 1000.0,
                "sl_price": 990.0,  # diff 10 -> 1000/10=100, capped at 10 shares = 10,000
            },
            {
                "symbol": "PAIR_A",
                "status": "ARMED",
                "strategy": "Pair Trading",
                "pair_id": "PAIR_A-PAIR_B",
                "action": "BUY",
                "predicted_r": 2.4,
                "entry_price": 100.0,
                "sl_price": 90.0,  # 10,000
            },
            {
                "symbol": "PAIR_B",
                "status": "ARMED",
                "strategy": "Pair Trading",
                "pair_id": "PAIR_A-PAIR_B",
                "action": "SELL",
                "predicted_r": 2.4,
                "entry_price": 200.0,
                "sl_price": 220.0,  # 50 shares -> 10,000
            },
        ]

        calc = RiskCalculator()
        with patch.object(calc, "get_candidate_setups", return_value=candidates), \
             patch.object(calc, "get_trading_settings", return_value={
                 "custom_capital_limit": 100000.0,
                 "broker_total_capital": 500000.0,
                 "broker_available_balance": 420000.0,
                 "broker_used_capital": 80000.0,
                 "effective_capital": 100000.0,
                 "allocated_used_capital": 80000.0,
                 "allocated_remaining_capital": 20000.0,  # Fits BIGBUY (10k) leaving 10k < 20k pair!
                 "risk_pct_per_trade": 1.0,
             }), \
             patch("online.services.megabull_service.megabull_service.get_liquidation_status", return_value={"armed": False, "status": "NONE"}), \
             patch("online.services.megabull_service.megabull_service.is_buying_halted_by_liquidation", return_value=(False, "", {})), \
             patch("online.services.megabull_service.megabull_service.get_holdings", return_value=[]):
            plan = calc.evaluate_and_allocate_candidate_orders(custom_capital_limit=100000.0, auto_stage_confirmed=False)

        conf_syms = [o["symbol"] for o in plan["confirmed_orders"]]
        skip_syms = [o["symbol"] for o in plan["skipped_orders"]]
        self.assertEqual(conf_syms, ["BIGBUY"])
        self.assertEqual(sorted(skip_syms), ["PAIR_A", "PAIR_B"])
        for o in plan["skipped_orders"]:
            self.assertEqual(o["allocation_status"], "SKIPPED_PAIR_INSUFFICIENT_BUDGET")

    def test_03_atomic_pair_trade_confirms_both_legs_when_both_fit(self):
        """When remaining budget covers Leg 1 + Leg 2 together, BOTH are confirmed together."""
        candidates = [
            {
                "symbol": "PAIR_A",
                "status": "ARMED",
                "strategy": "Pair Trading",
                "pair_id": "PAIR_A-PAIR_B",
                "action": "BUY",
                "predicted_r": 2.4,
                "entry_price": 100.0,
                "sl_price": 90.0,  # 10,000
            },
            {
                "symbol": "PAIR_B",
                "status": "ARMED",
                "strategy": "Pair Trading",
                "pair_id": "PAIR_A-PAIR_B",
                "action": "SELL",
                "predicted_r": 2.4,
                "entry_price": 200.0,
                "sl_price": 220.0,  # 10,000
            },
        ]

        calc = RiskCalculator()
        with patch.object(calc, "get_candidate_setups", return_value=candidates), \
             patch.object(calc, "get_trading_settings", return_value={
                 "custom_capital_limit": 100000.0,
                 "broker_total_capital": 500000.0,
                 "broker_available_balance": 475000.0,
                 "broker_used_capital": 75000.0,
                 "effective_capital": 100000.0,
                 "allocated_used_capital": 75000.0,
                 "allocated_remaining_capital": 25000.0,  # 25k >= 20k -> fits both legs!
                 "risk_pct_per_trade": 1.0,
             }), \
             patch("online.services.megabull_service.megabull_service.get_liquidation_status", return_value={"armed": False, "status": "NONE"}), \
             patch("online.services.megabull_service.megabull_service.is_buying_halted_by_liquidation", return_value=(False, "", {})), \
             patch("online.services.megabull_service.megabull_service.get_holdings", return_value=[]):
            plan = calc.evaluate_and_allocate_candidate_orders(custom_capital_limit=100000.0, auto_stage_confirmed=False)

        self.assertEqual([o["symbol"] for o in plan["confirmed_orders"]], ["PAIR_A", "PAIR_B"])
        self.assertEqual(plan["skipped_orders_count"], 0)

    def test_04_square_off_with_trade_real_kpis_and_after_square_off_badge(self):
        """
        With Rs 10,000 current free cash (90,000 currently deployed in holdings) and
        SQUARE_OFF_WITH_TRADE armed:
        - KPIs MUST still report real current cash (`allocated_remaining_capital = 10,000`).
        - Confirmed Orders MUST recalculate against full 100,000 freed capital,
          marking newly unlocked trades (>10k current cash) with `after_square_off=True`.
        """
        candidates = [
            {
                "symbol": "NOW_FIT",
                "status": "ARMED",
                "strategy": "Global Strategy",
                "action": "BUY",
                "predicted_r": 2.9,
                "entry_price": 100.0,
                "sl_price": 90.0,  # 10,000 -> fits right now too
            },
            {
                "symbol": "HELD_AND_SIGNAL",
                "status": "ARMED",
                "strategy": "Global Strategy",
                "action": "BUY",
                "predicted_r": 2.5,
                "entry_price": 100.0,
                "sl_price": 90.0,  # Currently held, will be freed on square-off!
            },
            {
                "symbol": "UNLOCKED_3",
                "status": "ARMED",
                "strategy": "Global Strategy",
                "action": "BUY",
                "predicted_r": 2.1,
                "entry_price": 100.0,
                "sl_price": 90.0,  # Needs freed cash -> tagged After Square Off!
            },
        ]

        calc = RiskCalculator()
        with patch.object(calc, "get_candidate_setups", return_value=candidates), \
             patch.object(calc, "get_trading_settings", return_value={
                 "custom_capital_limit": 100000.0,
                 "broker_total_capital": 500000.0,
                 "broker_available_balance": 410000.0,
                 "broker_used_capital": 90000.0,
                 "effective_capital": 100000.0,
                 "allocated_used_capital": 90000.0,
                 "allocated_remaining_capital": 10000.0,  # Real current cash = 10k
                 "risk_pct_per_trade": 1.0,
             }), \
             patch("online.services.megabull_service.megabull_service.get_liquidation_status", return_value={
                 "armed": True,
                 "status": "SCHEDULED_FOR_MARKET_OPEN",
                 "mode": "SQUARE_OFF_WITH_TRADE",
             }), \
             patch("online.services.megabull_service.megabull_service.is_buying_halted_by_liquidation", return_value=(False, "", {"mode": "SQUARE_OFF_WITH_TRADE"})), \
             patch("online.services.megabull_service.megabull_service.get_holdings", return_value=[{"symbol": "HELD_AND_SIGNAL", "qty": 100}]):
            plan = calc.evaluate_and_allocate_candidate_orders(custom_capital_limit=100000.0, auto_stage_confirmed=False)

        # KPIs strictly real current balances
        self.assertAlmostEqual(plan["allocated_remaining_capital"], 10000.0, places=2)
        self.assertEqual(plan["liquidation_mode"], "SQUARE_OFF_WITH_TRADE")

        # All 3 candidates fit into 100k post-square-off budget
        conf = {o["symbol"]: o for o in plan["confirmed_orders"]}
        self.assertEqual(set(conf.keys()), {"NOW_FIT", "HELD_AND_SIGNAL", "UNLOCKED_3"})
        self.assertFalse(conf["NOW_FIT"]["after_square_off"])
        self.assertTrue(conf["HELD_AND_SIGNAL"]["after_square_off"])
        self.assertTrue(conf["UNLOCKED_3"]["after_square_off"])
        self.assertEqual(conf["UNLOCKED_3"]["after_square_off_label"], "After Square Off")

    def test_05_live_sync_worker_square_off_with_trade_exits_first_then_places_same_day_orders(self):
        """
        At market open with SQUARE_OFF_WITH_TRADE armed, LiveSyncWorker:
        1) Liquidates all existing holdings FIRST via liquidate_all_positions(mode="SQUARE_OFF_WITH_TRADE")
        2) Places confirmed same-day staged orders immediately after liquidation succeeds.
        """
        svc = MegaBullService()
        svc._liquidation_state = {
            "armed": True,
            "status": "SCHEDULED_FOR_MARKET_OPEN",
            "mode": "SQUARE_OFF_WITH_TRADE",
            "holdings_count": 1,
        }
        worker = LiveSyncWorker()
        today_str = svc.get_ist_now().strftime("%Y-%m-%d")

        staged_docs = [
            {
                "_id": "STK1",
                "symbol": "STK1",
                "action": "BUY",
                "quantity": 10,
                "entry_price": 100.0,
                "target_price": 120.0,
                "sl_price": 90.0,
                "strategy": "Global Strategy",
                "status": "STAGED_OFFMARKET",
                "execution_date": today_str,
                "is_liquidation_order": False,
            }
        ]

        mock_staged_col = MagicMock()
        mock_staged_col.find.return_value = staged_docs
        mock_staged_col.find_one_and_update.return_value = staged_docs[0]
        mock_staged_col.count_documents.return_value = 1

        call_sequence = []

        def fake_liquidate_all(**kwargs):
            call_sequence.append("LIQUIDATE_ALL")
            svc._liquidation_state = {
                "armed": False,
                "status": "EXECUTED_AT_MARKET_OPEN",
                "mode": "SQUARE_OFF_WITH_TRADE",
                "executed_at": f"{today_str} 09:15:01",
            }
            return {"status": "SUCCESS", "mode": "SQUARE_OFF_WITH_TRADE", "holdings_squared_off": 1}

        def fake_place_order(**kwargs):
            call_sequence.append(f"PLACE_{kwargs.get('symbol')}")
            return {"status": "SUCCESS", "data": {"order_id": "ORD123", "executed_immediately": True, "order_status": "EXECUTED"}}

        with patch("online.services.live_sync_worker.megabull_service", svc), \
             patch("online.services.live_sync_worker.db_manager") as mock_db, \
             patch.object(svc, "is_market_open", return_value=True), \
             patch.object(svc, "get_liquidation_status", side_effect=lambda force_refresh=False: dict(svc._liquidation_state)), \
             patch.object(svc, "is_trading_paused_for_maintenance", return_value=(False, "")), \
             patch.object(svc, "liquidate_all_positions", side_effect=fake_liquidate_all), \
             patch.object(svc, "get_holdings", return_value=[]), \
             patch.object(svc, "get_orders", return_value={"open": [], "executed": []}), \
             patch.object(svc, "get_historical_completed_trades", return_value=[]), \
             patch.object(svc, "place_order", side_effect=fake_place_order):
            mock_db.staged_orders = mock_staged_col
            mock_db.signals_watchlist = MagicMock()
            mock_db.signals_watchlist.find.return_value = []

            res = worker.sync_orders_lifecycle()

        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(call_sequence, ["LIQUIDATE_ALL", "PLACE_STK1"])
        self.assertEqual(res["amo_fired_count"], 2)

    def test_06_online_routes_clean_without_50ma_or_filter_and_have_square_off_w_trade(self):
        """Online pages render cleanly with Square Off /w Trade and without 50MA / Filter Pipeline UI."""
        from online.config import settings
        client = TestClient(app)
        resp_login = client.post(
            "/login",
            data={"username": settings.auth_username, "password": settings.auth_password},
        )
        self.assertIn(resp_login.status_code, (200, 303))

        for path in ("/", "/orders", "/plan", "/megabull", "/strategies"):
            r = client.get(path)
            self.assertEqual(r.status_code, 200, f"{path} failed with {r.status_code}")
            self.assertNotIn("50 MA Setup", r.text, f"50 MA Setup leaked into {path}")
            self.assertNotIn("Filter Pipeline", r.text, f"Filter Pipeline leaked into {path}")

        r_orders = client.get("/orders")
        self.assertIn("Square Off /w Trade", r_orders.text)
        r_mb = client.get("/megabull")
        self.assertIn("Square Off /w Trade", r_mb.text)
        r_strat = client.get("/strategies")
        self.assertIn("2 Configured Engines", r_strat.text)
        self.assertNotIn("3 Configured Engines", r_strat.text)
        self.assertNotIn("Global Regime", r_strat.text)
        self.assertIn("Global Strategy", r_strat.text)
        self.assertIn("Pair Trading", r_strat.text)
        r_modal_js = client.get("/static/js/stock-chart-modal.js")
        self.assertEqual(r_modal_js.status_code, 200)
        self.assertNotIn("50 MA", r_modal_js.text)
        self.assertNotIn("50MA", r_modal_js.text)
        self.assertNotIn("BB Lower", r_modal_js.text)
        r_sw = client.get("/service-worker.js")
        self.assertEqual(r_sw.status_code, 200)
        self.assertIn("unregister()", r_sw.text)

    def test_07_dec7_repro_square_off_w_trade_pauses_pairs_retries_safely_and_executes_atomically(self):
        """
        Full Dec 7 Incident Reproduction Test:
        - Portfolio has 2 open holdings + 5 staged BUY legs + 5 staged SELL legs (5 pairs).
        - SQUARE_OFF_WITH_TRADE is armed off-market.
        - Tick 1 (09:15:05 warmup): is_execution_window_open() == False -> NO liquidation, NO BUY cancel, NO naked SELL fired!
        - Tick 2 (09:15:25): broker holdings API transiently fails (HTTP 503) -> liquidation defers as API_ERROR_RETRYING, stays armed, pairs stay untouched!
        - Tick 3 (09:15:35): 1 holding exits & 1 holding fails transiently -> status becomes PARTIAL_RETRYING (armed=True), pairs STILL paused (zero SELLs fired)!
        - Tick 4 (09:15:45): remaining holding exits cleanly (armed=False) -> Stage 1 immediately fires all 5 complete pairs (10 orders) in atomic BUY+SELL pairs with ZERO re-liquidation!
        """
        svc = MegaBullService(api_key="live_key")
        svc._liquidation_state = {
            "armed": True,
            "status": "SCHEDULED_FOR_MARKET_OPEN",
            "mode": "SQUARE_OFF_WITH_TRADE",
            "holdings_count": 2,
            "holdings_snapshot": [
                {"symbol": "LGEINDIA", "qty": 5, "exit_action": "SELL", "duration": "CNC", "instrument_token": "111"},
                {"symbol": "LENSKART", "qty": 15, "exit_action": "SELL", "duration": "CNC", "instrument_token": "222"},
            ],
        }
        worker = LiveSyncWorker()
        today_str = svc.get_ist_now().strftime("%Y-%m-%d")

        from tests.test_online_idempotency import FakeStagedCollection

        pairs = [
            ("PAIR_AXISBANK_SBIN", "SBIN", "BUY", "AXISBANK", "SELL"),
            ("PAIR_BANKBARODA_CANBK", "CANBK", "BUY", "BANKBARODA", "SELL"),
            ("PAIR_CIPLA_LUPIN", "LUPIN", "BUY", "CIPLA", "SELL"),
            ("PAIR_GAIL_ONGC", "ONGC", "BUY", "GAIL", "SELL"),
            ("PAIR_LICHSGFIN_MAHABANK", "LICHSGFIN", "BUY", "MAHABANK", "SELL"),
        ]
        init_docs = []
        for pid, b_sym, b_act, s_sym, s_act in pairs:
            init_docs.append({
                "_id": f"STAGED_{b_sym}_{today_str.replace('-', '')}",
                "symbol": b_sym, "action": b_act, "pair_id": pid, "leg_num": 1,
                "quantity": 5, "price": 500.0, "entry_price": 500.0, "target_price": 530.0, "sl_price": 485.0,
                "strategy": "Pair Trading", "status": "STAGED_OFFMARKET", "execution_date": today_str,
                "is_auto_allocated": True, "is_liquidation_order": False,
            })
            init_docs.append({
                "_id": f"STAGED_{s_sym}_{today_str.replace('-', '')}",
                "symbol": s_sym, "action": s_act, "pair_id": pid, "leg_num": 2,
                "quantity": 5, "price": 500.0, "entry_price": 500.0, "target_price": 470.0, "sl_price": 515.0,
                "strategy": "Pair Trading", "status": "STAGED_OFFMARKET", "execution_date": today_str,
                "is_auto_allocated": True, "is_liquidation_order": False,
            })
        fake_staged = FakeStagedCollection(init_docs)
        fake_sys = MagicMock()
        fake_sys.find_one.side_effect = lambda q: dict(svc._liquidation_state) if isinstance(q, dict) and q.get("_id") == "emergency_liquidation" else None

        placed_entries = []
        def fake_place_order(**kwargs):
            placed_entries.append((kwargs["symbol"], kwargs["action"], kwargs.get("is_exit")))
            return {"status": "SUCCESS", "case": "FILLED", "order_id": f"ORD_{kwargs['symbol']}", "fill_price": kwargs["price"]}

        # Simulated state transitions per tick
        # Tick 1: inside 09:15:05 warmup window
        with patch("online.services.live_sync_worker.megabull_service", svc), \
             patch("online.services.live_sync_worker.db_manager") as mock_db, \
             patch("online.db.db_manager", mock_db), \
             patch.object(svc, "is_market_open", return_value=True), \
             patch.object(svc, "is_execution_window_open", return_value=False), \
             patch.object(svc, "is_trading_paused_for_maintenance", return_value=(False, "")), \
             patch.object(svc, "get_holdings", return_value=[]), \
             patch.object(svc, "get_positions", return_value=[]), \
             patch.object(svc, "get_orders", return_value={"open": [], "executed": []}), \
             patch.object(svc, "get_historical_completed_trades", return_value=[]), \
             patch.object(svc, "liquidate_all_positions") as mock_liq, \
             patch.object(svc, "place_order", side_effect=fake_place_order):
            mock_db._mock_mode = True
            mock_db.staged_orders = fake_staged
            mock_db.system_state = fake_sys
            mock_db.signals_watchlist = MagicMock()
            mock_db.signals_watchlist.find.return_value = []
            worker.sync_orders_lifecycle()
            mock_liq.assert_not_called()
            self.assertEqual(placed_entries, [])
            for d in fake_staged.docs.values():
                self.assertEqual(d["status"], "STAGED_OFFMARKET")

        # Tick 2: broker holdings API transiently fails (HTTP 503) inside liquidate_all_positions
        with patch("online.services.live_sync_worker.megabull_service", svc), \
             patch("online.services.live_sync_worker.db_manager") as mock_db, \
             patch("online.db.db_manager", mock_db), \
             patch.object(svc, "is_market_open", return_value=True), \
             patch.object(svc, "is_execution_window_open", return_value=True), \
             patch.object(svc, "is_trading_paused_for_maintenance", return_value=(False, "")), \
             patch("requests.get") as mock_get, \
             patch.object(svc, "get_historical_completed_trades", return_value=[]), \
             patch.object(svc, "place_order", side_effect=fake_place_order):
            mock_db._mock_mode = True
            mock_db.staged_orders = fake_staged
            mock_db.system_state = fake_sys
            mock_db.signals_watchlist = MagicMock()
            mock_db.signals_watchlist.find.return_value = []
            resp_503 = MagicMock(status_code=503, text="Order service not ready")
            mock_get.return_value = resp_503
            svc._last_liquidation_time = 0.0
            worker.sync_orders_lifecycle()
            self.assertTrue(svc._liquidation_state["armed"])
            self.assertEqual(placed_entries, [])
            for d in fake_staged.docs.values():
                self.assertEqual(d["status"], "STAGED_OFFMARKET")

        # Tick 3: 1 holding succeeds, 1 fails (PARTIAL_RETRYING -> armed=True, pairs MUST stay paused)
        holdings_tick3 = [
            {"symbol": "LGEINDIA", "qty": 5, "avg_buy_price": 1700.0, "ltp": 1733.0, "instrument_token": "111"},
            {"symbol": "LENSKART", "qty": 15, "avg_buy_price": 700.0, "ltp": 719.0, "instrument_token": "222"},
        ]
        post_calls = []
        def mock_post_partial(url, headers=None, json=None, timeout=10):
            post_calls.append((json["instrumentToken"], json["type"]))
            if json["instrumentToken"] == "111":
                return MagicMock(status_code=200, json=lambda: {"orderId": "LIQ_111"})
            return MagicMock(status_code=503, text="Temporary failure")

        with patch("online.services.live_sync_worker.megabull_service", svc), \
             patch("online.services.live_sync_worker.db_manager") as mock_db, \
             patch("online.db.db_manager", mock_db), \
             patch.object(svc, "is_market_open", return_value=True), \
             patch.object(svc, "is_execution_window_open", return_value=True), \
             patch.object(svc, "is_trading_paused_for_maintenance", return_value=(False, "")), \
             patch.object(svc, "get_holdings", return_value=holdings_tick3), \
             patch.object(svc, "get_positions", return_value=[]), \
             patch.object(svc, "get_orders", return_value={"open": [], "executed": []}), \
             patch.object(svc, "get_historical_completed_trades", return_value=[]), \
             patch("requests.post", side_effect=mock_post_partial), \
             patch.object(svc, "place_order", side_effect=fake_place_order):
            svc._last_api_status = {"holdings": {"ok": True}, "positions": {"ok": True}, "orders": {"ok": True}}
            svc._last_liquidation_time = 0.0
            mock_db._mock_mode = True
            mock_db.staged_orders = fake_staged
            mock_db.system_state = fake_sys
            mock_db.signals_watchlist = MagicMock()
            mock_db.signals_watchlist.find.return_value = []
            worker.sync_orders_lifecycle()
            self.assertTrue(svc._liquidation_state["armed"])
            self.assertEqual(svc._liquidation_state["status"], "PARTIAL_RETRYING")
            self.assertEqual(placed_entries, [])
            for d in fake_staged.docs.values():
                self.assertEqual(d["status"], "STAGED_OFFMARKET")

        # Tick 4: Remaining holding exits cleanly (armed=False) -> ALL 5 PAIRS (10 legs) fire in BUY+SELL pairs!
        holdings_tick4 = [
            {"symbol": "LENSKART", "qty": 15, "avg_buy_price": 700.0, "ltp": 719.0, "instrument_token": "222"},
        ]
        with patch("online.services.live_sync_worker.megabull_service", svc), \
             patch("online.services.live_sync_worker.db_manager") as mock_db, \
             patch("online.db.db_manager", mock_db), \
             patch.object(svc, "is_market_open", return_value=True), \
             patch.object(svc, "is_execution_window_open", return_value=True), \
             patch.object(svc, "is_trading_paused_for_maintenance", return_value=(False, "")), \
             patch.object(svc, "get_holdings", side_effect=[holdings_tick4, holdings_tick4, [], []]), \
             patch.object(svc, "get_positions", return_value=[]), \
             patch.object(svc, "get_orders", return_value={"open": [], "executed": []}), \
             patch.object(svc, "get_historical_completed_trades", return_value=[]), \
             patch("requests.post", return_value=MagicMock(status_code=200, json=lambda: {"orderId": "LIQ_222"})), \
             patch.object(svc, "place_order", side_effect=fake_place_order):
            svc._last_api_status = {"holdings": {"ok": True}, "positions": {"ok": True}, "orders": {"ok": True}}
            svc._last_liquidation_time = 0.0
            mock_db._mock_mode = True
            mock_db.staged_orders = fake_staged
            mock_db.system_state = fake_sys
            mock_db.signals_watchlist = MagicMock()
            mock_db.signals_watchlist.find.return_value = []
            worker.sync_orders_lifecycle()
            self.assertFalse(svc._liquidation_state["armed"])
            self.assertEqual(svc._liquidation_state["status"], "EXECUTED_AT_MARKET_OPEN")
            # All 5 BUY + 5 SELL legs submitted cleanly after liquidation finished
            self.assertEqual(len(placed_entries), 10)
            self.assertEqual(sum(1 for _, act, _ in placed_entries if act == "BUY"), 5)
            self.assertEqual(sum(1 for _, act, _ in placed_entries if act == "SELL"), 5)
            for d in fake_staged.docs.values():
                self.assertEqual(d["status"], "RUNNING")

    def test_08_pair_atomic_rollback_and_broker_auth_error_never_stages_offmarket(self):
        """
        Verifies:
        1) When Leg 1 executes and Leg 2 fails (HTTP 503), LiveSyncWorker immediately executes
           EMERGENCY_PAIR_ROLLBACK on Leg 1 so no naked 1-legged exposure survives.
        2) Broker HTTP 401/503 during market open returns ERROR (never STAGED_OFFMARKET) and never writes staged docs.
        3) ANTI-RE-LIQUIDATION: PARTIAL_RETRYING liquidation ignores newly opened short holdings outside snapshot.
        """
        svc = MegaBullService(api_key="live_key")
        with patch.object(svc, "is_market_open", return_value=True), \
             patch.object(svc, "is_symbol_in_portfolio", return_value={"exists": False}), \
             patch.object(svc, "get_account_details", return_value={"status": "SUCCESS", "premium_type": "FREE", "virtual_money": 500000.0}), \
             patch.object(svc, "is_buying_halted_by_liquidation", return_value=(False, "", {})), \
             patch("online.services.risk_calculator.risk_calculator.check_capital_for_trade", return_value={"allowed": True}), \
             patch.object(svc, "_persist_staged_order") as mock_persist, \
             patch("requests.post", return_value=MagicMock(status_code=401, json=lambda: {"message": ["Invalid or expired API key"]})):
            res_401 = svc.place_order("AXISBANK", "SELL", 5, 1400.0, strategy="Pair Trading", is_exit=False)
            self.assertEqual(res_401["status"], "ERROR")
            self.assertEqual(res_401["code"], "BROKER_AUTH_ERROR")
            self.assertFalse(res_401["retryable"])
            mock_persist.assert_not_called()

        # Pair rollback test
        from tests.test_online_idempotency import FakeStagedCollection
        today_str = svc.get_ist_now().strftime("%Y-%m-%d")
        fake_staged = FakeStagedCollection([
            {
                "_id": f"STAGED_SBIN_{today_str.replace('-', '')}",
                "symbol": "SBIN", "action": "BUY", "pair_id": "AXISBANK_SBIN", "leg_num": 1,
                "quantity": 10, "price": 800.0, "entry_price": 800.0, "target_price": 840.0, "sl_price": 780.0,
                "strategy": "Pair Trading", "status": "STAGED_OFFMARKET", "execution_date": today_str,
                "is_liquidation_order": False,
            },
            {
                "_id": f"STAGED_AXISBANK_{today_str.replace('-', '')}",
                "symbol": "AXISBANK", "action": "SELL", "pair_id": "AXISBANK_SBIN", "leg_num": 2,
                "quantity": 6, "price": 1400.0, "entry_price": 1400.0, "target_price": 1330.0, "sl_price": 1440.0,
                "strategy": "Pair Trading", "status": "STAGED_OFFMARKET", "execution_date": today_str,
                "is_liquidation_order": False,
            },
        ])
        worker = LiveSyncWorker()
        calls = []
        def mock_place_pair(**kwargs):
            calls.append((kwargs["symbol"], kwargs["action"], kwargs.get("strategy"), kwargs.get("is_exit")))
            if kwargs["symbol"] == "SBIN" and kwargs["action"] == "BUY":
                return {"status": "SUCCESS", "case": "FILLED", "order_id": "ORD_SBIN", "fill_price": 800.0}
            if kwargs["symbol"] == "AXISBANK" and kwargs["action"] == "SELL":
                return {"status": "ERROR", "code": "BROKER_UNAVAILABLE", "retryable": True, "error": "Service not ready"}
            if kwargs["symbol"] == "SBIN" and kwargs["action"] == "SELL":
                return {"status": "SUCCESS", "case": "FILLED", "order_id": "RB_SBIN", "fill_price": 800.0}
            return {"status": "ERROR"}

        with patch("online.services.live_sync_worker.megabull_service", svc), \
             patch("online.services.live_sync_worker.db_manager") as mock_db, \
             patch.object(svc, "is_market_open", return_value=True), \
             patch.object(svc, "is_execution_window_open", return_value=True), \
             patch.object(svc, "get_liquidation_status", return_value={"armed": False, "mode": "LIQUIDATE_ONLY"}), \
             patch.object(svc, "is_buying_halted_by_liquidation", return_value=(False, "", {})), \
             patch.object(svc, "is_trading_paused_for_maintenance", return_value=(False, "")), \
             patch.object(svc, "get_holdings", return_value=[]), \
             patch.object(svc, "get_positions", return_value=[]), \
             patch.object(svc, "get_orders", return_value={"open": [], "executed": []}), \
             patch.object(svc, "get_historical_completed_trades", return_value=[]), \
             patch.object(svc, "place_order", side_effect=mock_place_pair):
            mock_db._mock_mode = True
            mock_db.staged_orders = fake_staged
            mock_db.signals_watchlist = MagicMock()
            mock_db.signals_watchlist.find.return_value = []
            worker.sync_orders_lifecycle()

        self.assertEqual(calls, [
            ("SBIN", "BUY", "Pair Trading", False),
            ("AXISBANK", "SELL", "Pair Trading", False),
            ("SBIN", "SELL", "EMERGENCY_PAIR_ROLLBACK", True),
        ])

        # Anti-re-liquidation check: snapshot has ONLY LONG TITAN; newly opened SHORT AXISBANK must be ignored
        svc._liquidation_state = {
            "armed": True,
            "status": "PARTIAL_RETRYING",
            "mode": "SQUARE_OFF_WITH_TRADE",
            "holdings_snapshot": [{"symbol": "TITAN", "qty": 10, "exit_action": "SELL", "duration": "CNC"}],
        }
        mixed_holdings = [
            {"symbol": "TITAN", "qty": 10, "avg_buy_price": 3500.0, "ltp": 3510.0, "instrument_token": "T1"},
            {"symbol": "AXISBANK", "qty": -6, "avg_buy_price": 1440.0, "ltp": 1442.0, "instrument_token": "A1"},
        ]
        liq_syms = []
        with patch.object(svc, "get_liquidation_status", return_value=dict(svc._liquidation_state)), \
             patch.object(svc, "get_holdings", return_value=mixed_holdings), \
             patch.object(svc, "get_positions", return_value=[]), \
             patch.object(svc, "cancel_open_orders", return_value={"broker_cancelled_count": 0}), \
             patch("requests.post", side_effect=lambda u, **kw: (liq_syms.append(kw["json"]["instrumentToken"]) or MagicMock(status_code=200, json=lambda: {"orderId": "L1"}))):
            svc._last_api_status = {"holdings": {"ok": True}, "positions": {"ok": True}}
            svc.liquidate_all_positions(force_market_open=True, mode="SQUARE_OFF_WITH_TRADE")
        self.assertEqual(liq_syms, ["T1"])  # AXISBANK untouched!

    def test_09_liquidate_only_cancels_buy_and_sell_and_risk_vm_left_zero_and_strong_sell(self):
        """
        Verifies:
        1) LIQUIDATE_ONLY cancels BOTH BUY and SELL staged entries (not BUY-only) and blocks SELL short entries.
        2) RiskCalculator handles virtual_money_left == 0.0 without falling back to broker_total_capital.
        3) orders_service preserves STRONG SELL and computes short profit_pct accurately.
        4) Stage 4 does NOT mark RUNNING trades COMPLETED if get_holdings API failed (holdings_ok=False).
        """
        from online.services.orders_service import orders_service
        norm_short = orders_service.normalize_order({
            "symbol": "AXISBANK", "action": "STRONG SELL", "entry_price": 1400.0, "sl_price": 1450.0, "target_price": 1300.0
        })
        self.assertEqual(norm_short["action"], "STRONG SELL")
        self.assertAlmostEqual(norm_short["profit_pct"], round((1400.0 - 1300.0) / 1400.0 * 100.0, 2), places=2)

        # vm_left == 0.0 must yield 0 allocated_remaining_capital
        calc = RiskCalculator()
        with patch("online.services.megabull_service.megabull_service.get_account_details", return_value={
            "status": "SUCCESS", "virtual_money": 500000.0, "virtual_money_left": 0.0, "virtual_money_blocked": 500000.0
        }):
            ts = calc.get_trading_settings(force_refresh=True)
            self.assertEqual(ts["broker_available_balance"], 0.0)
            self.assertEqual(ts["allocated_remaining_capital"], 0.0)

        # LIQUIDATE_ONLY cancels both BUY and SELL & Stage 4 preserves RUNNING on holdings API error
        from tests.test_online_idempotency import FakeStagedCollection
        fake_staged = FakeStagedCollection([
            {"_id": "B1", "symbol": "SBIN", "action": "BUY", "pair_id": "P1", "status": "STAGED_OFFMARKET", "price": 800.0},
            {"_id": "S1", "symbol": "AXISBANK", "action": "SELL", "pair_id": "P1", "status": "STAGED_OFFMARKET", "price": 1400.0},
            {"_id": "R1", "symbol": "TITAN", "action": "BUY", "status": "RUNNING", "price": 3500.0},
        ])
        svc = MegaBullService(api_key="live_key")
        worker = LiveSyncWorker()
        with patch("online.services.live_sync_worker.megabull_service", svc), \
             patch("online.services.live_sync_worker.db_manager") as mock_db, \
             patch.object(svc, "is_market_open", return_value=True), \
             patch.object(svc, "is_execution_window_open", return_value=True), \
             patch.object(svc, "get_liquidation_status", return_value={"armed": False, "status": "EXECUTED_AT_MARKET_OPEN", "mode": "LIQUIDATE_ONLY", "executed_at": f"{svc.get_ist_now().strftime('%Y-%m-%d')} 09:15:10"}), \
             patch.object(svc, "is_trading_paused_for_maintenance", return_value=(False, "")), \
             patch("requests.get", return_value=MagicMock(status_code=503, text="Down")), \
             patch.object(svc, "get_historical_completed_trades", return_value=[]):
            mock_db._mock_mode = True
            mock_db.staged_orders = fake_staged
            mock_db.signals_watchlist = MagicMock()
            mock_db.signals_watchlist.find.return_value = []
            worker.sync_orders_lifecycle()

        self.assertEqual(fake_staged.docs["B1"]["status"], "CANCELLED")
        self.assertEqual(fake_staged.docs["S1"]["status"], "CANCELLED")
        self.assertEqual(fake_staged.docs["R1"]["status"], "RUNNING")  # Protected by holdings_ok=False!

        # Blocking place_order(action="SELL", is_exit=False) when liquidation halted
        with patch.object(svc, "is_buying_halted_by_liquidation", return_value=(True, "Halted today", {})), \
             patch.object(svc, "is_symbol_in_portfolio", return_value={"exists": False}):
            short_blocked = svc.place_order("AXISBANK", "SELL", 5, 1400.0, strategy="Pair Trading", is_exit=False)
            self.assertEqual(short_blocked["status"], "ERROR")
            self.assertEqual(short_blocked["code"], "LIQUIDATION_ACTIVE")

    def test_10_pass2_to_pass5_regression_edge_cases(self):
        """
        Verifies deep logical edge cases found across 5 verification passes:
        1) Stage 2 transitions filled PENDING docs to RUNNING even after leaving broker open_orders.
        2) Stage 3 short orphan with target_price=0 gets valid target (< entry) and triggers partner exit atomically.
        3) Offline mongo_syncer does NOT turn pair_id=None into string 'NONE'.
        4) STRONG SELL uses short geometry in RiskCalculator & OrdersService Trade Journal.
        5) HTTP 200 {"status": "ERROR"} in get_account_details & get_orders is treated as ERROR without caching.
        """
        from offline.mongo_syncer import MongoSyncer
        from online.services.orders_service import orders_service
        from tests.test_online_idempotency import FakeStagedCollection

        # 3) pair_id=None stays empty, never "NONE"
        sig = MongoSyncer.format_trade_to_signal({
            "symbol": "RELIANCE", "pair_id": None, "entry_price": 1300.0, "sl_price": 1270.0,
            "target_price": 1360.0, "strategy": "Global Strategy", "action": "BUY", "date": "2026-12-07"
        })
        self.assertIsNone(sig["pair_id"])
        self.assertNotIn("NONE", sig["_id"])

        # 4) STRONG SELL short geometry
        calc = RiskCalculator()
        short_calc = calc.calculate_quantity_and_targets(1000.0, 1020.0, "STRONG SELL", custom_portfolio=100000.0)
        self.assertTrue(short_calc["is_short"])
        self.assertEqual(short_calc["action"], "SELL")
        self.assertLess(short_calc["target_1_2"], 1000.0)
        jrow = orders_service.calculate_trade_journal_row({
            "symbol": "AXISBANK", "action": "STRONG SELL", "qty": 5, "entry": 1000.0, "stoploss": 1020.0
        })
        self.assertEqual(jrow["action"], "SELL (SHORT)")
        self.assertLess(jrow["target_1_2"], 1000.0)

        # 5) HTTP 200 logical ERROR handling
        svc = MegaBullService(api_key="live_key")
        with patch("requests.get", return_value=MagicMock(status_code=200, json=lambda: {"status": "ERROR", "message": "Auth expired"})):
            acc = svc.get_account_details(force_refresh=True)
            self.assertEqual(acc["status"], "ERROR")
            self.assertIsNone(svc._get_cached("account_details"))
            ords = svc.get_orders(force_refresh=True)
            self.assertEqual(ords, {"open": [], "executed": []})
            self.assertFalse(svc.get_api_health("orders")["ok"])

        # 1) & 2) Stage 2 PENDING->RUNNING + Stage 3 short orphan target & partner exit
        fake_staged = FakeStagedCollection([
            {
                "_id": "P_LONG", "symbol": "SBIN", "action": "BUY", "pair_id": "AX_SB",
                "quantity": 10, "price": 800.0, "entry_price": 800.0, "target_price": 840.0, "sl_price": 780.0,
                "status": "PENDING",
            },
            {
                "_id": "P_SHORT", "symbol": "AXISBANK", "action": "SELL", "pair_id": "AX_SB",
                "quantity": 5, "price": 1400.0, "entry_price": 1400.0, "target_price": 0.0, "sl_price": 1430.0,
                "status": "RUNNING",
            },
        ])
        holdings = [
            {"symbol": "SBIN", "qty": 10, "avg_buy_price": 800.0, "ltp": 810.0},
            {"symbol": "AXISBANK", "qty": -5, "avg_buy_price": 1400.0, "ltp": 1330.0},  # below auto 4% target (1344.0)!
        ]
        exits = []
        def mock_exit_place(**kwargs):
            exits.append((kwargs["symbol"], kwargs["action"], kwargs.get("is_exit"), kwargs.get("strategy")))
            return {"status": "SUCCESS", "case": "FILLED", "order_id": f"EX_{kwargs['symbol']}"}

        worker = LiveSyncWorker()
        with patch("online.services.live_sync_worker.megabull_service", svc), \
             patch("online.services.live_sync_worker.db_manager") as mock_db, \
             patch.object(svc, "is_market_open", return_value=True), \
             patch.object(svc, "is_execution_window_open", return_value=True), \
             patch.object(svc, "get_liquidation_status", return_value={"armed": False, "mode": "LIQUIDATE_ONLY"}), \
             patch.object(svc, "is_buying_halted_by_liquidation", return_value=(False, "", {})), \
             patch.object(svc, "is_trading_paused_for_maintenance", return_value=(False, "")), \
             patch.object(svc, "get_account_details", return_value={"status": "SUCCESS", "premium_type": "FREE"}), \
             patch.object(svc, "get_holdings", return_value=holdings), \
             patch.object(svc, "get_positions", return_value=[]), \
             patch.object(svc, "get_orders", return_value={"open": [], "executed": []}), \
             patch.object(svc, "get_historical_completed_trades", return_value=[]), \
             patch.object(svc, "place_order", side_effect=mock_exit_place):
            svc._last_api_status = {"holdings": {"ok": True}, "orders": {"ok": True}, "positions": {"ok": True}}
            mock_db._mock_mode = True
            mock_db.staged_orders = fake_staged
            mock_db.signals_watchlist = MagicMock()
            mock_db.signals_watchlist.find.return_value = []
            res = worker.sync_orders_lifecycle()

        self.assertGreaterEqual(res["pending_to_running_count"], 1)
        self.assertEqual(exits, [
            ("AXISBANK", "BUY", True, "SYNTHETIC_BRACKET_EXIT"),
            ("SBIN", "SELL", True, "PAIR_PARTNER_EXIT"),
        ])
        self.assertEqual(fake_staged.docs["P_SHORT"]["status"], "EXIT_SUBMITTED")
        self.assertEqual(fake_staged.docs["P_LONG"]["status"], "EXIT_SUBMITTED")


if __name__ == "__main__":
    unittest.main()
