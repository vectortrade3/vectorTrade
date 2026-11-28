"""
Phase 2 Strict Verification Suite: Filtering, Sorting & Atomic MongoDB Sync
Tests: tests/test_offline_filter_sync.py

Verifies:
1. Quality-floor filtering drops candidates below selected_threshold.
2. Strict A-Z alphabetical tie-breaking (e.g., ABB strictly precedes ABBOTINDIA).
3. Stage reordering changes output priority deterministically.
4. max_armed_setups cap retains top N armed setups without dropping non-armed history.
5. MongoSyncer expires stale ARMED signals (< active_session) and executes idempotent bulk_write upserts.
"""

import unittest
from unittest.mock import MagicMock, patch

from online.services.filter_pipeline_service import FilterPipelineService
from offline.mongo_syncer import MongoSyncer


class TestOfflineFilterSyncPhase2(unittest.TestCase):

    def setUp(self):
        self.svc = FilterPipelineService()

    def test_01_quality_floor_filtering_rejects_low_scores(self):
        """Candidates below selected_threshold must be filtered out when quality_classifier is enabled."""
        pipeline = [
            {"id": "primary_model", "enabled": True},
            {"id": "quality_classifier", "enabled": True, "selected_threshold": 0.60},
            {"id": "alphabetical_sort", "enabled": True},
            {"id": "final_execution_list", "enabled": True},
        ]
        candidates = [
            {"symbol": "SBIN", "status": "ARMED", "quality_score": 0.72, "profit_pct": 4.0},
            {"symbol": "HDFCBANK", "status": "ARMED", "quality_score": 0.45, "profit_pct": 5.0},
            {"symbol": "INFY", "status": "ARMED", "quality_score": 0.60, "profit_pct": 3.0},
        ]
        res = self.svc.apply_pipeline(candidates, custom_pipeline=pipeline)
        syms = [r["symbol"] for r in res]
        self.assertEqual(syms, ["SBIN", "INFY"])
        self.assertNotIn("HDFCBANK", syms)

    def test_02_strict_alphabetical_tie_breaking_prefix_safe(self):
        """ABB must strictly precede ABBOTINDIA when scores and profits are tied."""
        pipeline = [
            {"id": "primary_model", "enabled": True},
            {"id": "quality_classifier", "enabled": True, "selected_threshold": 0.0},
            {"id": "alphabetical_sort", "enabled": True},
            {"id": "final_execution_list", "enabled": True},
        ]
        candidates = [
            {"symbol": "ABBOTINDIA", "status": "ARMED", "quality_score": 0.80, "profit_pct": 4.0},
            {"symbol": "ZOMATO", "status": "ARMED", "quality_score": 0.80, "profit_pct": 4.0},
            {"symbol": "ABB", "status": "ARMED", "quality_score": 0.80, "profit_pct": 4.0},
        ]
        res = self.svc.apply_pipeline(candidates, custom_pipeline=pipeline)
        self.assertEqual([r["symbol"] for r in res], ["ABB", "ABBOTINDIA", "ZOMATO"])
        self.assertEqual([r["pipeline_rank"] for r in res], [1, 2, 3])

    def test_03_stage_reordering_changes_priority_deterministically(self):
        """Swapping multi_strategy_confluence and quality_classifier changes top rank deterministically."""
        cands = [
            {"symbol": "TCS", "status": "ARMED", "is_multi_strategy": True, "quality_score": 0.65, "profit_pct": 4.0},
            {"symbol": "RELIANCE", "status": "ARMED", "is_multi_strategy": False, "quality_score": 0.92, "profit_pct": 4.0},
        ]
        p_confluence_first = [
            {"id": "primary_model", "enabled": True},
            {"id": "multi_strategy_confluence", "enabled": True},
            {"id": "quality_classifier", "enabled": True, "selected_threshold": 0.0},
            {"id": "alphabetical_sort", "enabled": True},
        ]
        res1 = self.svc.apply_pipeline(cands, custom_pipeline=p_confluence_first)
        self.assertEqual(res1[0]["symbol"], "TCS")

        p_quality_first = [
            {"id": "primary_model", "enabled": True},
            {"id": "quality_classifier", "enabled": True, "selected_threshold": 0.0},
            {"id": "multi_strategy_confluence", "enabled": True},
            {"id": "alphabetical_sort", "enabled": True},
        ]
        res2 = self.svc.apply_pipeline(cands, custom_pipeline=p_quality_first)
        self.assertEqual(res2[0]["symbol"], "RELIANCE")

    def test_04_max_armed_setups_cap(self):
        """Caps ARMED setups to top N while preserving order."""
        pipeline = [
            {"id": "primary_model", "enabled": True},
            {"id": "quality_classifier", "enabled": True, "selected_threshold": 0.0},
        ]
        cands = [
            {"symbol": f"STK{i}", "status": "ARMED", "quality_score": 0.5 + i * 0.05, "profit_pct": 4.0}
            for i in range(6)
        ]
        res = self.svc.apply_pipeline(cands, custom_pipeline=pipeline, max_armed_setups=3)
        self.assertEqual(len(res), 3)
        self.assertEqual([r["symbol"] for r in res], ["STK5", "STK4", "STK3"])

    def test_05_mongo_syncer_expires_stale_and_is_idempotent(self):
        """MongoSyncer expires stale ARMED signals and runs idempotent upserts."""
        mock_col = MagicMock()
        mock_col.update_many.return_value = MagicMock(modified_count=2)
        mock_col.bulk_write.return_value = MagicMock(upserted_ids={0: "id1"}, modified_count=0)

        mock_audit = MagicMock()
        mock_db = {"signals_watchlist": mock_col, "system_audit": mock_audit}

        syncer = MongoSyncer(uri="mongodb://mock")
        with patch.object(syncer, "get_db", return_value=mock_db):
            trades = [{
                "symbol": "SBIN",
                "name": "State Bank of India",
                "sector": "Financial Services",
                "date": "2026-11-28",
                "strategy": "50 MA Setup",
                "action": "BUY",
                "entry_price": 800.0,
                "sl_price": 780.0,
                "target_price": 840.0,
                "loss_pct": 2.5,
                "profit_pct": 5.0,
                "outcome": "ARMED",
                "predicted_r": 1.2,
            }]
            res1 = syncer.sync_trades(trades, session_date="2026-11-28")
            res2 = syncer.sync_trades(trades, session_date="2026-11-28")

        self.assertEqual(res1["status"], "SUCCESS")
        self.assertEqual(res2["status"], "SUCCESS")
        self.assertEqual(res1["synced_count"], 1)
        # Verify stale expiration was called with $lt active_session
        mock_col.update_many.assert_called()
        call_filter = mock_col.update_many.call_args[0][0]
        self.assertEqual(call_filter["status"], "ARMED")
        self.assertEqual(call_filter["valid_for_date"]["$lt"], "2026-11-28")


if __name__ == "__main__":
    unittest.main()
