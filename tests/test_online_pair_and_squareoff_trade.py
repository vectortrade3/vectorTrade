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


if __name__ == "__main__":
    unittest.main()
