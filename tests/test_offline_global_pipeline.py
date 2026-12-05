import re
import sys
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from offline import app as offline_app_module
from offline import global_strategy_service as gss
from offline import strategy_registry as sreg


class TestOfflineGlobalPipelineAndUI(unittest.TestCase):
    def setUp(self):
        offline_app_module.app.config["TESTING"] = True
        self.client = offline_app_module.app.test_client()

    def test_01_adaptive_navbar_home_and_secondary_tabs(self):
        # Home page has adaptive navbar + Strategy Control Center + Live ML Predictions table
        resp_home = self.client.get("/")
        self.assertEqual(resp_home.status_code, 200)
        home_html = resp_home.get_data(as_text=True)
        self.assertIn("Strategy Control Center", home_html)
        self.assertIn("Live ML Signals", home_html)
        self.assertIn('id="strat-card-global"', home_html)
        self.assertNotIn('id="strat-card-global2"', home_html)
        self.assertNotIn('id="strat-card-ma50"', home_html)
        self.assertNotIn('class="secondary-nav-wrap"', home_html)

        resp_failed = self.client.get("/failed-strategies")
        self.assertEqual(resp_failed.status_code, 200)
        failed_html = resp_failed.get_data(as_text=True)
        self.assertIn("Failed Strategies Archive", failed_html)
        self.assertIn('id="failed-card-global2"', failed_html)
        self.assertIn('id="failed-card-ma50"', failed_html)
        self.assertIn('id="failed-card-weekly_snapback"', failed_html)
        self.assertIn('id="failed-card-ema200_macd"', failed_html)
        self.assertIn('id="failed-card-ma_regime_sop"', failed_html)
        self.assertIn('id="failed-card-pair_trading_failed"', failed_html)
        self.assertIn('href="/failed-strategies/global2"', failed_html)
        self.assertIn('href="/failed-strategies/ma50"', failed_html)
        self.assertIn('href="/failed-strategies/weekly-snapback"', failed_html)
        self.assertIn('href="/failed-strategies/ema200-macd"', failed_html)
        self.assertIn('href="/failed-strategies/ma-regime-sop"', failed_html)
        self.assertIn('href="/failed-strategies/pairs"', failed_html)
        self.assertIn("stocks_past_data/strategies/global2/", failed_html)
        self.assertIn("5_year_data/strategies/ma50/", failed_html)
        self.assertIn("data/weekly_snapback/", failed_html)
        self.assertIn("strategies/ema200_macd/data/", failed_html)
        self.assertIn("strategies/ma_regime_sop/data/", failed_html)

        for route in ("/", "/global", "/failed-strategies", "/failed-strategies/global2", "/failed-strategies/ma50", "/failed-strategies/weekly-snapback", "/failed-strategies/ema200-macd", "/failed-strategies/ma-regime-sop", "/failed-strategies/pairs", "/global2", "/ma50", "/weekly-snapback", "/ema200-macd", "/ma-regime-sop", "/pairs", "/strategy/global"):
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200, f"Route {route} failed")
            html = resp.get_data(as_text=True)

            nav_match = re.search(r'<nav class="primary-links".*?</nav>', html, re.S)
            self.assertIsNotNone(nav_match, f"Missing primary nav on {route}")
            nav_html = nav_match.group(0)
            links = re.findall(r'<a class="primary-link[^"]*"[^>]*>(.*?)</a>', nav_html, re.S)
            self.assertEqual(
                [x.strip() for x in links],
                ["Home", "Global Strategy", "Pair Trading", "Failed Strategies", "Orders"],
                f"Unexpected primary nav items on {route}: {links}",
            )

            if route in ("/weekly-snapback", "/failed-strategies/weekly-snapback"):
                for tab_title in ("Overview &amp; Live Setups", "Results &mdash; 1 Year", "Results &mdash; 3 Years", "Results &mdash; 5 Years"):
                    self.assertIn(tab_title, html, f"Missing 1%/W sub-tab {tab_title}")
            elif route in ("/ema200-macd", "/failed-strategies/ema200-macd"):
                for tab_title in ("Overview &amp; Live Setups", "Result 1 Year", "Result 3 Years", "Result 5 Years"):
                    self.assertIn(tab_title, html, f"Missing EMA200 MACD sub-tab {tab_title}")
            elif route in ("/ma-regime-sop", "/failed-strategies/ma-regime-sop"):
                for tab_title in ("Overview &amp; Live Setups", "Result 1 Year", "Result 3 Years", "Result 5 Years"):
                    self.assertIn(tab_title, html, f"Missing MA Regime SOP sub-tab {tab_title}")
            elif route == "/failed-strategies/pairs":
                for tab_title in ("S2 · Staged TP v2", "S3 · Alpha Max v3", "S4 · Risk-Engineered v4"):
                    self.assertIn(tab_title, html, f"Missing archived pair strategy {tab_title}")
            elif route == "/pairs":
                for tab_title in ("<span>Pairs</span>", "<span>Result 1 Year</span>", "<span>Result 3 Years</span>", "<span>Result 5 Years</span>"):
                    self.assertIn(tab_title, html, f"Missing Pairs sub-tab {tab_title}")
            elif route not in ("/", "/failed-strategies"):
                for tab_title in ("Data Download", "Data Manipulation", "Model Training", "Results"):
                    self.assertIn(tab_title, html, f"Missing secondary tab {tab_title} on {route}")

        # Orders page has the exact same adaptive primary navbar and Coming Soon state
        resp_orders = self.client.get("/orders")
        self.assertEqual(resp_orders.status_code, 200)
        orders_html = resp_orders.get_data(as_text=True)
        self.assertIn("Offline Orders Workspace", orders_html)
        self.assertIn("Coming Soon", orders_html)
        self.assertNotIn('class="secondary-nav-wrap"', orders_html)

    def test_02_ma50_completed_and_pairs_coming_soon_isolated(self):
        ma50_html = self.client.get("/ma50").get_data(as_text=True)
        self.assertIn("50MA Strategy", ma50_html)
        self.assertIn("5_year_data/strategies/ma50/", ma50_html)
        self.assertIn("Run 50MA Data Manipulation", ma50_html)
        self.assertIn("Train 50MA Models", ma50_html)
        self.assertIn("Last 1-Year Confusion Matrix", ma50_html)

        pairs_html = self.client.get("/pairs").get_data(as_text=True)
        self.assertIn("Pair Trading", pairs_html)
        self.assertIn("Validated Pairs Directory", pairs_html)
        self.assertIn("Pair Trading &mdash; Result 1 Year", pairs_html)
        failed_pairs_html = self.client.get("/failed-strategies/pairs").get_data(as_text=True)
        self.assertIn("Cointegrated Stat-Arb v4", failed_pairs_html)

    def test_03_global_manipulation_exact_1y_split_and_training_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            global_dir = tmp_path / "strategies" / "global"
            state_dir = tmp_path / "state" / "global"
            models_dir = tmp_path / "models" / "global"
            for d in (raw_dir, global_dir, state_dir, models_dir):
                d.mkdir(parents=True, exist_ok=True)

            # Generate 450 business days (~1.8 years) for 3 synthetic NSE stocks up to 2026-11-30
            dates = pd.bdate_range(end="2026-11-30", periods=450)
            rng = np.random.default_rng(42)
            for sym_idx, sym in enumerate(["SYNTHA", "SYNTHB", "SYNTHC"]):
                trend = np.linspace(100 + sym_idx * 50, 160 + sym_idx * 50, len(dates))
                noise = np.sin(np.arange(len(dates)) / 7.0) * 3.0 + rng.normal(0, 0.8, len(dates))
                close = np.maximum(20.0, trend + noise)
                df_raw = pd.DataFrame({
                    "Date": dates.strftime("%Y-%m-%d"),
                    "Open": close * 0.995,
                    "High": close * 1.018,
                    "Low": close * 0.985,
                    "Close": close,
                    "Volume": rng.integers(100_000, 900_000, len(dates)),
                })
                df_raw.to_csv(raw_dir / f"{sym}_data.csv", index=False)

            train_csv = global_dir / "train.csv"
            test_csv = global_dir / "test_1y.csv"
            state_file = state_dir / "state.json"
            results_file = state_dir / "results.json"
            manip_prog = state_dir / "manipulation_progress.json"
            train_prog = state_dir / "training_progress.json"
            best_cfg_file = models_dir / "best_model_config.json"
            strat_cfg_file = state_dir / "config.json"
            live_file = state_dir / "live_predictions.json"

            with (
                patch.object(gss, "RAW_DIR", raw_dir),
                patch.object(gss, "GLOBAL_DATA_DIR", global_dir),
                patch.object(gss, "GLOBAL_STATE_DIR", state_dir),
                patch.object(gss, "GLOBAL_MODELS_DIR", models_dir),
                patch.object(gss, "GLOBAL_TRAIN_CSV", train_csv),
                patch.object(gss, "GLOBAL_TEST_CSV", test_csv),
                patch.object(gss, "GLOBAL_STATE_FILE", state_file),
                patch.object(gss, "GLOBAL_RESULTS_FILE", results_file),
                patch.object(gss, "GLOBAL_MANIP_PROGRESS_FILE", manip_prog),
                patch.object(gss, "GLOBAL_TRAIN_PROGRESS_FILE", train_prog),
                patch.object(gss, "GLOBAL_BEST_CONFIG_FILE", best_cfg_file),
                patch.object(gss, "GLOBAL_STRATEGY_CONFIG_FILE", strat_cfg_file),
                patch.object(gss, "GLOBAL_LIVE_FILE", live_file),
            ):
                manip_res = gss.run_global_data_manipulation(force=True)
                self.assertEqual(manip_res["status"], "SUCCESS")
                self.assertTrue(train_csv.exists())
                self.assertTrue(test_csv.exists())

                tr_df = pd.read_csv(train_csv)
                te_df = pd.read_csv(test_csv)
                self.assertGreater(len(tr_df), 0)
                self.assertGreater(len(te_df), 0)

                # Verify exact chronological separation across cutoff 2025-11-30
                cutoff_str = manip_res["state"]["cutoff_date"]
                self.assertEqual(cutoff_str, "2025-11-30")
                self.assertLessEqual(str(tr_df["date"].max()), cutoff_str)
                self.assertGreater(str(te_df["date"].min()), cutoff_str)

                # Now run training strictly on train_csv and evaluate on test_csv
                train_res = gss.run_global_model_training(force=True)
                self.assertEqual(train_res["status"], "SUCCESS")

                st_saved = gss.get_global_state()
                res_saved = gss.get_global_results()
                self.assertEqual(st_saved["last_trained_date"], res_saved["last_trained_date"])
                self.assertTrue(bool(res_saved["last_trained_date"]))

                summary = res_saved["summary"]
                for key in (
                    "end_of_year_gain_pct",
                    "max_drawdown_pct",
                    "sim_total_trades",
                    "actionable_accuracy_pct",
                    "predicted_up_count",
                    "predicted_up_correct",
                    "predicted_down_count",
                    "predicted_neutral_count",
                    "up_win_rate_pct",
                    "target_level_reached_pct",
                    "gain_bias_pct",
                    "gain_mae_pct",
                    "price_mae_inr",
                ):
                    self.assertIn(key, summary)

                self.assertGreater(len(res_saved["audit_rows"]), 0)
                sample_row = res_saved["audit_rows"][0]
                for field in ("pred_direction", "pred_entry_price", "pred_target_price", "pred_sl_price"):
                    self.assertIn(field, sample_row)
                self.assertIn(sample_row["pred_direction"], ("UP", "DOWN", "NEUTRAL"))

                # Ensure all specialist + overall consensus artifacts + tuned config exist in models/global_models/
                self.assertTrue((models_dir / "up_binary_model.pkl").exists())
                self.assertTrue((models_dir / "direction_3class_model.pkl").exists())
                self.assertTrue((models_dir / "target_model.pkl").exists())
                self.assertTrue((models_dir / "sl_model.pkl").exists())
                self.assertTrue((models_dir / "sl_safe_model.pkl").exists())
                self.assertTrue((models_dir / "overall_model.pkl").exists())
                self.assertTrue((models_dir / "entry_model.pkl").exists())
                self.assertTrue((models_dir / "features_main.txt").exists())
                self.assertTrue((models_dir / "features_sl.txt").exists())
                self.assertTrue(best_cfg_file.exists())

                # Verify live ML inference feeds raw OHLCV directly through trained .pkl models
                live_res = gss.run_global_live_inference(raw_dir=raw_dir)
                self.assertEqual(live_res["status"], "SUCCESS")
                self.assertEqual(live_res["source"], "LIVE_ML_MODELS")
                self.assertEqual(live_res["evaluated_stocks"], 3)
                self.assertEqual(live_res["model_input_rows"], 3)
                self.assertTrue((global_dir / "live_features_dataset.csv").exists())
                self.assertTrue(live_file.exists())
                all_live_sigs = live_res.get("up_signals", []) + live_res.get("down_signals", [])
                for sig in all_live_sigs:
                    expected_rps = round(max(0.0, sig["pred_entry_price"] - sig["pred_sl_price"]), 2)
                    self.assertEqual(sig["risk_per_share"], expected_rps)

    def test_04_global_api_endpoints_and_chart_api(self):
        st_resp = self.client.get("/api/global/state")
        self.assertEqual(st_resp.status_code, 200)
        self.assertEqual(st_resp.get_json()["status"], "SUCCESS")

        res_resp = self.client.get("/api/global/results")
        self.assertEqual(res_resp.status_code, 200)
        self.assertEqual(res_resp.get_json()["status"], "SUCCESS")

        g2_st_resp = self.client.get("/api/global2/state")
        self.assertEqual(g2_st_resp.status_code, 200)
        self.assertEqual(g2_st_resp.get_json()["status"], "SUCCESS")

        g2_res_resp = self.client.get("/api/global2/results")
        self.assertEqual(g2_res_resp.status_code, 200)
        self.assertEqual(g2_res_resp.get_json()["status"], "SUCCESS")

        chart_resp = self.client.get("/api/stocks/SBIN/chart?days=90")
        self.assertEqual(chart_resp.status_code, 200)
        chart_data = chart_resp.get_json()
        self.assertEqual(chart_data["status"], "SUCCESS")
        self.assertGreater(len(chart_data["candles"]), 20)

        live_resp = self.client.get("/api/global/live-predictions")
        self.assertEqual(live_resp.status_code, 200)
        live_payload = live_resp.get_json()
        self.assertEqual(live_payload["status"], "SUCCESS")
        self.assertEqual(live_payload["data"].get("source"), "LIVE_ML_MODELS")

    def test_05_workspace_registry_and_switch_toggle(self):
        list_resp = self.client.get("/api/workspace/strategies")
        self.assertEqual(list_resp.status_code, 200)
        payload = list_resp.get_json()
        self.assertEqual(payload["status"], "SUCCESS")
        ids = [s["strategy_id"] for s in payload["strategies"]]
        self.assertEqual(ids, ["global", "global2", "ma50", "weekly_snapback", "ema200_macd", "ma_regime_sop", "pair_trading_failed", "pairs"])

        was_enabled = sreg.is_strategy_active("global")
        try:
            with patch.object(sreg, "_sync_mongo_settings_async"):
                off_resp = self.client.post(
                    "/api/strategies/global/toggle",
                    json={"enabled": False},
                )
                self.assertEqual(off_resp.status_code, 200)
                self.assertFalse(off_resp.get_json()["enabled"])
                self.assertFalse(sreg.is_strategy_active("global"))

                on_resp = self.client.post(
                    "/api/strategies/global/toggle",
                    json={"enabled": True},
                )
                self.assertEqual(on_resp.status_code, 200)
                self.assertTrue(on_resp.get_json()["enabled"])
                self.assertTrue(sreg.is_strategy_active("global"))
        finally:
            with patch.object(sreg, "_sync_mongo_settings_async"):
                sreg.set_strategy_active("global", was_enabled)

    def test_06_home_unified_pipeline_progress_and_two_tables(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)

        # Two strategy cards with switches + unified Download/Save/Analyse button + Progress Bar
        self.assertIn('id="strat-card-global"', html)
        self.assertIn('id="strat-card-pairs"', html)
        p_card_match = re.search(r'<article[^>]*id="strat-card-pairs".*?</article>', html, re.S)
        self.assertIsNotNone(p_card_match)
        self.assertNotIn("Not Trained", p_card_match.group(0))
        self.assertIn("Executed: 86 trades", p_card_match.group(0))
        self.assertIn("2025-11-25 to 2026-12-02", p_card_match.group(0))
        self.assertIn("Download, Save &amp; Analyse Market", html)
        self.assertIn('id="homePipelineProgressCard"', html)
        self.assertIn('id="homePipeFill"', html)

        # Two live signal tables on Home: Global (Table 1) + Pair Trading (Table 2)
        self.assertIn('id="homeGlobalSignalsCard"', html)
        self.assertIn('id="homePairSignalsCard"', html)

        # Table 1 exact headers: Stock, Entry Price, SL, Target, Risk / Share (no Avg Hold column)
        g_card_match = re.search(
            r'<section class="card" id="homeGlobalSignalsCard">.*?<thead>(.*?)</thead>',
            html,
            re.S,
        )
        self.assertIsNotNone(g_card_match)
        headers = re.findall(r"<th>(.*?)</th>", g_card_match.group(1), re.S)
        self.assertEqual(headers, ["Stock", "Entry Price", "SL", "Target", "Risk / Share"])
        self.assertNotIn("Avg Hold", g_card_match.group(1))

        # Test unified Home pipeline endpoint (/api/home/pipeline/start + /progress)
        import time
        with tempfile.TemporaryDirectory() as tmp:
            prog_file = Path(tmp) / "home_pipeline_progress.json"
            fake_dl = {
                "status": "SUCCESS",
                "rows_appended": 207,
                "last_downloaded_date": "2026-12-04",
                "message": "Appended 207 bars.",
            }
            fake_ml = {
                "status": "SUCCESS",
                "source": "LIVE_ML_MODELS",
                "signal_date": "2026-12-04",
                "evaluated_stocks": 200,
                "up_signals_count": 1,
                "saved_features_path": "5_year_data/strategies/global/live_features_dataset.csv",
                "up_signals": [{
                    "symbol": "INFY",
                    "pred_direction": "UP",
                    "pred_entry_price": 1500.0,
                    "pred_sl_price": 1465.0,
                    "pred_target_price": 1590.0,
                    "risk_per_share": 35.0,
                    "pred_gain_pct": 6.0,
                    "pred_sl_pct": 2.33,
                }],
            }
            fake_pair = {
                "status": "SUCCESS",
                "source": "PAIR_S1_LIVE_SCAN",
                "signal_date": "2026-12-04",
                "execution_date": "2026-12-07",
                "evaluated_pairs": 22,
                "pair_signals_count": 1,
                "pair_signals": [{
                    "pair_id": "BANKBARODA_CANBK",
                    "pair_label": "BANKBARODA / CANBK",
                    "sector": "Financial Services",
                    "direction": "SHORT_Y_LONG_X",
                    "zscore": 2.15,
                    "beta": 0.55,
                    "half_life_days": 10.7,
                    "signal_date": "2026-12-04",
                    "execution_date": "2026-12-07",
                    "leg1": {"symbol": "BANKBARODA", "side": "SELL", "entry_price": 275.0, "sl_price": 282.0, "target_price": 265.0, "risk_per_share": 7.0},
                    "leg2": {"symbol": "CANBK", "side": "BUY", "entry_price": 130.0, "sl_price": 127.0, "target_price": 135.0, "risk_per_share": 3.0},
                }],
            }
            fake_mongo = {
                "status": "SUCCESS",
                "execution_date": "2026-12-07",
                "synced_count": 3,
            }
            with (
                patch.object(offline_app_module, "HOME_PIPELINE_PROGRESS_FILE", prog_file),
                patch.object(offline_app_module, "run_stock_download_pipeline", return_value=fake_dl),
                patch.object(offline_app_module.strategy_registry, "is_strategy_active", return_value=True),
                patch.object(offline_app_module.global_strategy_service, "run_global_live_inference", return_value=fake_ml),
                patch.object(offline_app_module.global_strategy_service, "get_global_live_predictions", return_value=fake_ml),
                patch.object(offline_app_module.pair_live_service, "run_pair_s1_live_scan", return_value=fake_pair),
                patch.object(offline_app_module.pair_live_service, "get_pair_s1_live_signals", return_value=fake_pair),
                patch.object(offline_app_module.MongoSyncer, "sync_home_analysis_to_mongo", return_value=fake_mongo),
            ):
                start_resp = self.client.post("/api/home/pipeline/start", json={})
                self.assertEqual(start_resp.status_code, 200)
                self.assertEqual(start_resp.get_json()["status"], "STARTED")
                for _ in range(30):
                    p_resp = self.client.get("/api/home/pipeline/progress")
                    p_data = p_resp.get_json()
                    if p_data.get("status") == "COMPLETED":
                        break
                    time.sleep(0.05)
                self.assertEqual(p_data.get("status"), "COMPLETED")
                self.assertEqual(p_data.get("percentage"), 100.0)
                self.assertEqual(p_data.get("up_signals_count"), 1)
                self.assertEqual(p_data.get("pair_signals_count"), 1)
                self.assertEqual(p_data["global_live"]["up_signals"][0]["risk_per_share"], 35.0)
                self.assertEqual(p_data["pair_live"]["pair_signals"][0]["leg1"]["side"], "SELL")
                self.assertEqual(p_data["pair_live"]["pair_signals"][0]["leg2"]["side"], "BUY")

    def test_07_pair_s1_two_row_table_next_working_day_and_online_date_guard(self):
        from datetime import date as dt_date
        from unittest.mock import MagicMock
        from core.schedule_utils import get_next_working_date, is_execution_date_due
        from offline import downloader as dl_mod
        from offline import mongo_syncer as ms_mod

        # 1. Weekend-aware next working day checks (tomorrow Sat/Sun -> Monday; weekday -> tomorrow)
        self.assertEqual(get_next_working_date(dt_date(2026, 12, 4)), dt_date(2026, 12, 7))  # Fri -> Mon
        self.assertEqual(get_next_working_date(dt_date(2026, 12, 5)), dt_date(2026, 12, 7))  # Sat -> Mon
        self.assertEqual(get_next_working_date(dt_date(2026, 12, 6)), dt_date(2026, 12, 7))  # Sun -> Mon
        self.assertEqual(get_next_working_date(dt_date(2026, 12, 7)), dt_date(2026, 12, 8))  # Mon -> Tue
        self.assertFalse(is_execution_date_due("2026-12-07", ref_date=dt_date(2026, 12, 5)))
        self.assertTrue(is_execution_date_due("2026-12-07", ref_date=dt_date(2026, 12, 7)))

        # 2. Pair Table 2 exact headers & 2-row merged Pair Name HTML layout
        sample_pair_live = {
            "source": "PAIR_S1_LIVE_SCAN",
            "signal_date": "2026-12-04",
            "execution_date": "2026-12-07",
            "evaluated_pairs": 22,
            "pair_signals_count": 1,
            "generated_at": "2026-12-05 12:30:00",
            "pair_signals": [{
                "pair_id": "BANKBARODA_CANBK",
                "pair_label": "BANKBARODA / CANBK",
                "zscore": 2.09,
                "beta": 0.55,
                "leg1": {"symbol": "BANKBARODA", "side": "SELL", "entry_price": 275.75, "sl_price": 282.52, "target_price": 265.99, "risk_per_share": 6.77},
                "leg2": {"symbol": "CANBK", "side": "BUY", "entry_price": 130.40, "sl_price": 127.28, "target_price": 135.18, "risk_per_share": 3.12},
            }],
        }
        with patch.object(offline_app_module.pair_live_service, "get_pair_s1_live_signals", return_value=sample_pair_live):
            html = self.client.get("/").get_data(as_text=True)

        p_head = re.search(r'<section class="card" id="homePairSignalsCard">.*?<thead>(.*?)</thead>', html, re.S)
        self.assertIsNotNone(p_head)
        p_cols = re.findall(r"<th>(.*?)</th>", p_head.group(1), re.S)
        self.assertEqual(p_cols, ["Pair Name", "Stock Name", "Entry", "SL", "Target", "Risk"])

        p_body = re.search(r'<tbody id="pairSignalsBody">(.*?)</tbody>', html, re.S)
        self.assertIsNotNone(p_body)
        rows = re.findall(r"<tr[^>]*>.*?</tr>", p_body.group(1), re.S)
        self.assertEqual(len(rows), 2)
        self.assertIn('rowspan="2"', rows[0])
        self.assertIn("BANKBARODA / CANBK", rows[0])
        self.assertIn("BANKBARODA", rows[0])
        self.assertIn("SELL", rows[0])
        self.assertNotIn("rowspan=", rows[1])
        self.assertIn("CANBK", rows[1])
        self.assertIn("BUY", rows[1])

        # 3. Downloader skip verification when JSON & task logs show completed today
        today_str = str(dt_date.today())
        with (
            patch.object(dl_mod.json_manager, "get_stocks_list", return_value=["SBIN"]),
            patch.object(dl_mod.json_manager, "get_stocks_download_info", return_value={
                "status": "COMPLETED",
                "last_downloaded_date": today_str,
                "last_append_date": today_str,
                "last_download_run_date": today_str,
            }),
            patch.object(dl_mod.json_manager, "read_json_file", return_value=[
                {"task_name": "STOCKS_DOWNLOAD", "status": "COMPLETED", "timestamp": f"{today_str} 09:00:00"}
            ]),
            patch.object(dl_mod.json_manager, "update_stocks_download_info"),
            patch.object(dl_mod.json_manager, "update_download_progress"),
            patch.object(dl_mod.json_manager, "log_task_entry"),
            patch.object(dl_mod.yf, "download") as mock_yf,
        ):
            dl_res = dl_mod.run_stock_download_pipeline(force=False)
            self.assertTrue(dl_res.get("skipped"))
            mock_yf.assert_not_called()

        # 4. MongoSyncer format supports SELL legs + explicit pair_id in _id + execution_date
        sig_sell = ms_mod.MongoSyncer.format_trade_to_signal({
            "symbol": "BANKBARODA",
            "strategy": "Pair Trading",
            "action": "SELL",
            "pair_id": "BANKBARODA_CANBK",
            "leg_num": 1,
            "entry_price": 275.75,
            "sl_price": 282.52,
            "target_price": 265.99,
            "risk_per_share": 6.77,
            "execution_date": "2026-12-07",
            "signal_date": "2026-12-04",
        })
        self.assertEqual(sig_sell["_id"], "SIG_PAIR_TRADING_BANKBARODA_CANBK_BANKBARODA_2026-12-07")
        self.assertEqual(sig_sell["valid_for_date"], "2026-12-07")
        self.assertEqual(sig_sell["execution_date"], "2026-12-07")
        self.assertEqual(sig_sell["target_price"], 265.99)

        # 5. Online execution date guard: blocks live broker placement when execution_date != today IST
        from online.services.live_sync_worker import LiveSyncWorker
        lsw_mod = sys.modules["online.services.live_sync_worker"]
        from online import db as online_db_mod

        fake_staged = MagicMock()
        fake_staged.count_documents.return_value = 1
        fake_staged.find.return_value = [{
            "_id": "STAGED_INFY_20261207",
            "symbol": "INFY",
            "status": "STAGED_OFFMARKET",
            "action": "BUY",
            "quantity": 5,
            "price": 1500.0,
            "execution_date": "2026-12-07",
            "valid_for_date": "2026-12-07",
        }]
        fake_mongo_db = MagicMock()
        fake_mongo_db.staged_orders = fake_staged
        fake_mongo_db.__getitem__.side_effect = lambda name: fake_staged if name == "staged_orders" else MagicMock()
        worker = LiveSyncWorker()
        orig_db = online_db_mod.db_manager._db
        orig_mock = online_db_mod.db_manager._mock_mode
        try:
            online_db_mod.db_manager.set_mock_db(fake_mongo_db)
            with (
                patch.object(lsw_mod.megabull_service, "is_market_open", return_value=True),
                patch.object(lsw_mod.megabull_service, "is_trading_paused_for_maintenance", return_value=(False, "")),
                patch.object(lsw_mod.megabull_service, "get_liquidation_status", return_value={"armed": False}),
                patch.object(lsw_mod.megabull_service, "is_buying_halted_by_liquidation", return_value=(False, "", {})),
                patch.object(lsw_mod.megabull_service, "get_holdings", return_value=[]),
                patch.object(lsw_mod.megabull_service, "get_positions", return_value=[]),
                patch.object(lsw_mod.megabull_service, "get_orders", return_value={"open": [], "closed": []}),
                patch.object(lsw_mod, "get_ist_today", return_value=dt_date(2026, 12, 5)),
                patch.object(lsw_mod.megabull_service, "place_order") as mock_place_before,
            ):
                worker.sync_orders_lifecycle()
                fake_staged.find.assert_called()
                mock_place_before.assert_not_called()

            # On exact execution_date (Monday 2026-12-07), staged order executes cleanly
            fake_staged.find_one_and_update.return_value = {
                "_id": "STAGED_INFY_20261207",
                "symbol": "INFY",
                "status": "ENTRY_SUBMITTED",
            }
            with (
                patch.object(lsw_mod.megabull_service, "is_market_open", return_value=True),
                patch.object(lsw_mod.megabull_service, "is_trading_paused_for_maintenance", return_value=(False, "")),
                patch.object(lsw_mod.megabull_service, "get_liquidation_status", return_value={"armed": False}),
                patch.object(lsw_mod.megabull_service, "is_buying_halted_by_liquidation", return_value=(False, "", {})),
                patch.object(lsw_mod.megabull_service, "get_holdings", return_value=[]),
                patch.object(lsw_mod.megabull_service, "get_positions", return_value=[]),
                patch.object(lsw_mod.megabull_service, "get_orders", return_value={"open": [], "closed": []}),
                patch.object(lsw_mod, "get_ist_today", return_value=dt_date(2026, 12, 7)),
                patch.object(lsw_mod.megabull_service, "place_order", return_value={"status": "SUCCESS", "order_id": "ORD1"}) as mock_place_on_day,
            ):
                worker.sync_orders_lifecycle()
                mock_place_on_day.assert_called_once()
        finally:
            online_db_mod.db_manager._db = orig_db
            online_db_mod.db_manager._mock_mode = orig_mock

        # 6. Online /api/signals/latest-sync returns Mongo-synced execution_date + tables cleanly
        from fastapi.testclient import TestClient
        from online import app as online_app_mod
        online_client = TestClient(online_app_mod.app)
        fake_snap = MagicMock()
        fake_snap.find_one.return_value = {
            "_id": "LATEST_HOME_SIGNALS",
            "signal_date": "2026-12-04",
            "execution_date": "2026-12-07",
            "global_count": 2,
            "pair_count": 1,
            "global_signals": [{"symbol": "INFY"}],
            "pair_signals": [{"pair_id": "BANKBARODA_CANBK"}],
        }
        fake_mongo_api = MagicMock()
        fake_mongo_api.__getitem__.return_value = fake_snap
        with patch.object(online_db_mod.db_manager, "_db", fake_mongo_api), patch.object(online_db_mod.db_manager, "_mock_mode", True):
            sync_resp = online_client.get("/api/signals/latest-sync")
            self.assertEqual(sync_resp.status_code, 200)
            sync_json = sync_resp.json()
            self.assertEqual(sync_json["execution_date"], "2026-12-07")
            self.assertEqual(sync_json["global_count"], 2)
            self.assertEqual(sync_json["pair_count"], 1)


if __name__ == "__main__":
    unittest.main()
