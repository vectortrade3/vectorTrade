"""
Verification tests for the Read-Only Offline RSI-2 ML Lab UI
(`/ml-lab/dip-ladder-rsi2` & `/api/ml-lab/dip-ladder-rsi2/data`).
"""

from __future__ import annotations

import json
from pathlib import Path

from offline.app import app


def test_rsi2_ml_lab_route_nav_and_data_parity():
    client = app.test_client()

    # 1. Navbar includes "RSI-2 ML Lab" link + SANDBOX badge across ALL offline navbars
    for route in ("/", "/orders", "/pairs", "/strategies", "/strategy-tester", "/filter-lab", "/ml-lab/dip-ladder-rsi2"):
        r_nav = client.get(route)
        assert r_nav.status_code == 200, f"Route {route} failed"
        nav_html = r_nav.get_data(as_text=True)
        assert "RSI-2 ML Lab" in nav_html, f"Missing nav text on {route}"
        assert "/ml-lab/dip-ladder-rsi2" in nav_html, f"Missing nav href on {route}"

    # 2. Lab page renders all 5 sections cleanly with 100% dynamic JSON data
    r_lab = client.get("/ml-lab/dip-ladder-rsi2")
    assert r_lab.status_code == 200
    html = r_lab.get_data(as_text=True)

    comp = json.loads(
        Path("strategies/dip_ladder_rsi2/results/comparison_1y.json").read_text(encoding="utf-8")
    )
    meta_json = json.loads(
        Path("strategies/dip_ladder_rsi2/models/model_metadata.json").read_text(encoding="utf-8")
    )

    assert f"{comp['metadata']['strategy_name']} — 1-Year Blind Test" in html
    assert f"Fit on {meta_json['train_rows']:,} Train rows" in html
    assert f"LightGBM (50%) + XGBoost (50%)" in html
    assert "₹1,00,000 Starting Capital" not in html  # dynamically formatted in JS from metadata
    assert "0.00% (Gross Strategy Only)" in html
    assert "0.30%" not in html
    assert "2025-12-04" in html and "2026-12-11" in html
    assert comp["metadata"]["cost_per_trade_pct"] == 0.0
    assert comp["metadata"]["commission_per_leg"] == 0.0
    assert comp["metadata"]["slippage"] == 0.0
    assert comp["metadata"]["taxes"] == 0.0
    assert comp["metadata"]["test_date_range"]["window_start"] == "2025-12-04"
    assert comp["metadata"]["test_date_range"]["exit_max"] == "2026-12-11"
    assert all(t["gross_pnl_pct"] == t["net_pnl_pct"] for t in comp["trades_without_ml"])
    assert "READ-ONLY RESEARCH SANDBOX" in html
    assert "rsi2ComparisonChart" in html
    assert "topFeaturesChart" in html
    assert "btnChartEq" in html and "btnChartDd" in html
    assert "btnLogWithoutMl" in html and "btnLogWithMl" in html
    assert "tradeSearchInput" in html and "tradeOutcomeFilter" in html
    assert "visibleRowCountBadge" in html

    # Verify KPI parity against actual exported JSON
    wo = comp["summary_without_ml"]
    wi = comp["summary_with_ml"]
    assert f"{wi['total_net_return_pct']:.2f}%" in html
    assert f"{wo['total_net_return_pct']:.2f}%" in html
    assert f"{wi['win_rate_pct']:.2f}%" in html
    assert f"{wo['win_rate_pct']:.2f}%" in html
    assert f"{comp['ml_diagnostics']['roc_auc']:.4f}" in html
    assert f">{comp['ml_diagnostics']['confusion_matrix']['TP']}<" in html
    assert f">{comp['ml_diagnostics']['confusion_matrix']['TN']}<" in html

    # 3. API endpoint returns exact payload without mutating anything
    r_api = client.get("/api/ml-lab/dip-ladder-rsi2/data")
    assert r_api.status_code == 200
    api_json = r_api.get_json()
    assert api_json["status"] == "SUCCESS"
    assert len(api_json["comparison"]["trades_without_ml"]) == wo["total_trades"]
    assert len(api_json["comparison"]["trades_with_ml"]) == wi["total_trades"]
    assert all(t["ml_decision"] == "TAKE" for t in api_json["comparison"]["trades_with_ml"])
