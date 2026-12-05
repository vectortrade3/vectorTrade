"""
VectorTrade - Cointegrated Stat-Arb v4 Multi-Horizon Backtest Engine
Module: core/strategies/pair_stat_arb_v4.py

Implements `pair_strategy_v4_config.json` faithfully for NSE 200 F&O equities
with strict zero-lookahead anti-leakage guarantees:

1. Point-in-Time Rolling Window (NO LOOKAHEAD):
   - Every trading day t computes OLS hedge ratio (beta_t), intercept (alpha_t),
     spread mean (mu_t), spread std (sigma_t), and OU half-life (HL_t) strictly
     over the trailing [t - lookback_days, t - 1] window (default 90 trading days).
   - Signal on day t close executes at day t + 1 Open (never same-bar Close fill).
2. Indian NSE Market Adaptations:
   - India VIX (^INDIAVIX): freeze new entries when VIX >= 25.0; halve sizing if VIX >= 32.0.
   - Indian F&O Liquidity Filter: both legs must pass trailing 20D turnover >= Rs 1 Cr.
   - Indian F&O Costs: 0.45% round-trip cost deducted on every pair trade (4 legs total).
   - Earnings Blackout: pre=5, post=2 trading days (gracefully skipped & logged where
     historical earnings dates are unavailable).
3. Sizing, Risk Dampener & Exits:
   - Volatility-inverse sizing targeting 3.5% spread vol, clamped [0.40x, 1.25x].
   - Drawdown dampener: scales active capital by 0.70x whenever portfolio DD > 20.0%.
   - Exits in strict priority:
     1) Mean-reversion target: |Z| <= 0.40 (TARGET_Z0.40)
     2) Dynamic stop-loss: |Z| >= 2.85 with 1.15x adverse slippage cushion (STOP_LOSS_Z2.85)
     3) Half-life time stop: hold_days >= clamp(round(2.5 * HL), 4, 22) (TIME_STOP_HL)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("VectorTrade.PairStatArbV4")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = BASE_DIR / "stocks_past_data" / "raw"
CONFIG_V4_PATH = BASE_DIR / "pair_strategy_v4_config.json"
VALIDATED_PAIRS_PATH = BASE_DIR / "config" / "validated_pairs.json"
STRATEGY_DATA_DIR = BASE_DIR / "data" / "pair_stat_arb_v4"

INDIA_VIX_CSV = STRATEGY_DATA_DIR / "india_vix.csv"
EARNINGS_CACHE_JSON = STRATEGY_DATA_DIR / "earnings_dates.json"
SUMMARY_PATH = STRATEGY_DATA_DIR / "summary.json"

FNO_ROUND_TRIP_COST_PCT = 0.45
MIN_TURNOVER_20D_INR = 1e7  # Rs 1 Cr/day minimum F&O turnover filter
MAX_CONCURRENT_PAIR_POSITIONS = 8
BASE_SLOT_ALLOC_PCT = 12.5

HORIZON_TRADING_DAYS: Dict[str, int] = {
    "1y": 252,
    "3y": 756,
    "5y": 1260,
}

HORIZON_LABELS: Dict[str, str] = {
    "1y": "Result 1 Year",
    "3y": "Result 3 Years",
    "5y": "Result 5 Years",
}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def load_v4_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    path = config_path or CONFIG_V4_PATH
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_india_vix_series(
    vix_csv: Optional[Path] = None,
    refresh_online: bool = True,
) -> pd.Series:
    """
    Loads India VIX (^INDIAVIX) daily closing values indexed by YYYY-MM-DD string.
    Caches locally under `data/pair_stat_arb_v4/india_vix.csv`.
    """
    cache_path = vix_csv or INDIA_VIX_CSV
    need_fetch = not cache_path.exists()
    if cache_path.exists() and refresh_online:
        try:
            age_hours = (datetime.now().timestamp() - cache_path.stat().st_mtime) / 3600.0
            if age_hours > 24.0:
                need_fetch = True
        except Exception:
            pass

    if need_fetch and refresh_online:
        try:
            import yfinance as yf

            df_vix = yf.download("^INDIAVIX", start="2017-01-01", progress=False)
            if df_vix is not None and not df_vix.empty:
                if isinstance(df_vix.columns, pd.MultiIndex):
                    close_col = df_vix["Close"].iloc[:, 0]
                else:
                    close_col = df_vix["Close"]
                out_df = pd.DataFrame({
                    "Date": pd.to_datetime(close_col.index).strftime("%Y-%m-%d"),
                    "Close": pd.to_numeric(close_col.values, errors="coerce"),
                }).dropna()
                out_df = out_df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                out_df.to_csv(cache_path, index=False)
        except Exception as exc:
            logger.warning(f"[StatArbV4] Could not refresh India VIX online: {exc}")

    if cache_path.exists():
        try:
            df = pd.read_csv(cache_path)
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
            df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
            df = df.dropna().drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
            return df.set_index("Date")["Close"].astype(float)
        except Exception as exc:
            logger.warning(f"[StatArbV4] Failed reading cached India VIX CSV: {exc}")

    return pd.Series(dtype=float)


def load_earnings_calendar(
    symbols: List[str],
    cache_path: Optional[Path] = None,
    refresh_missing: bool = False,
) -> Dict[str, List[str]]:
    """
    Loads cached NSE quarterly earnings dates per ticker when available.
    Gracefully skips unavailable historical dates without failing backtests.
    """
    path = cache_path or EARNINGS_CACHE_JSON
    data: Dict[str, List[str]] = _read_json(path, default={}) or {}
    if refresh_missing:
        missing = [s for s in symbols if s not in data]
        if missing:
            try:
                import yfinance as yf

                for sym in missing:
                    try:
                        ed = yf.Ticker(f"{sym}.NS").get_earnings_dates(limit=24)
                        if ed is not None and not ed.empty:
                            dt_list = sorted({pd.to_datetime(idx).strftime("%Y-%m-%d") for idx in ed.index})
                            data[sym] = dt_list
                        else:
                            data[sym] = []
                    except Exception:
                        data[sym] = []
                _write_json(path, data)
            except Exception as exc:
                logger.warning(f"[StatArbV4] Earnings calendar refresh skipped: {exc}")
    return data


def _fast_ols(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    vx = float(np.dot(dx, dx))
    if vx <= 1e-14:
        return 0.0, ym
    slope = float(np.dot(dx, y - ym) / vx)
    intercept = ym - slope * xm
    return slope, intercept


def _estimate_ou_half_life(spread_hist: np.ndarray, default_hl: float = 12.0) -> float:
    if len(spread_hist) < 25:
        return default_hl
    s_lag = spread_hist[:-1]
    ds = np.diff(spread_hist)
    lam, _ = _fast_ols(s_lag, ds)
    if not np.isfinite(lam) or lam >= -1e-6:
        return default_hl
    hl = float(-np.log(2.0) / lam)
    return float(np.clip(hl, 2.0, 30.0))


def compute_rolling_pair_signals(
    df_y: pd.DataFrame,
    df_x: pd.DataFrame,
    lookback_days: int = 90,
    min_valid_bars: int = 30,
    default_hl: float = 12.0,
) -> pd.DataFrame:
    """
    Computes strictly causal point-in-time rolling OLS hedge ratios, intercepts,
    trailing spread mean/std, Z-score, velocity, half-life, and turnover for a pair.

    Every day t uses ONLY trailing window [t - lookback_days, t - 1] (zero lookahead!).
    Uses dividend-adjusted Open/Close prices (`Adj Close` and scaled `Open * Adj/Close`).
    """
    def _prep_leg(df: pd.DataFrame, pfx: str) -> pd.DataFrame:
        w = df.copy()
        w["Date"] = pd.to_datetime(w["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
        for col in ("Open", "Close", "Volume"):
            w[col] = pd.to_numeric(w[col], errors="coerce")
        if "Adj Close" in w.columns:
            w["Adj Close"] = pd.to_numeric(w["Adj Close"], errors="coerce").fillna(w["Close"])
        else:
            w["Adj Close"] = w["Close"]
        w = w.dropna(subset=["Date", "Open", "Close", "Adj Close"]).drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
        w = w[(w["Open"] > 0.0) & (w["Close"] > 0.0) & (w["Adj Close"] > 0.0)]
        adj_factor = w["Adj Close"] / w["Close"]
        out = pd.DataFrame({
            "date": w["Date"].values,
            f"open_{pfx}": (w["Open"] * adj_factor).values.astype(float),
            f"close_{pfx}": w["Adj Close"].values.astype(float),
            f"turn20_{pfx}": (w["Close"] * w["Volume"].fillna(0.0)).rolling(20, min_periods=10).mean().values.astype(float),
        })
        return out

    ly = _prep_leg(df_y, "y")
    lx = _prep_leg(df_x, "x")
    m = pd.merge(ly, lx, on="date", how="inner").sort_values("date").reset_index(drop=True)
    n = len(m)
    if n <= max(lookback_days, min_valid_bars) + 2:
        return pd.DataFrame()

    log_y = np.log(m["close_y"].values)
    log_x = np.log(m["close_x"].values)

    betas = np.full(n, np.nan)
    alphas = np.full(n, np.nan)
    spreads = np.full(n, np.nan)
    zscores = np.full(n, np.nan)
    spread_vols = np.full(n, np.nan)
    half_lives = np.full(n, np.nan)

    for i in range(lookback_days, n):
        wy = log_y[i - lookback_days : i]
        wx = log_x[i - lookback_days : i]
        if len(wy) < min_valid_bars:
            continue
        beta_t, alpha_t = _fast_ols(wx, wy)
        if not np.isfinite(beta_t) or beta_t <= 0.15 or beta_t > 4.0:
            continue
        sp_hist = wy - (alpha_t + beta_t * wx)
        mu_t = float(np.mean(sp_hist))
        sd_t = float(np.std(sp_hist, ddof=1))
        if not np.isfinite(sd_t) or sd_t <= 1e-7:
            continue

        sp_t = float(log_y[i] - (alpha_t + beta_t * log_x[i]))
        z_t = (sp_t - mu_t) / sd_t

        betas[i] = beta_t
        alphas[i] = alpha_t
        spreads[i] = sp_t
        zscores[i] = z_t
        spread_vols[i] = sd_t * 100.0
        half_lives[i] = _estimate_ou_half_life(sp_hist, default_hl=default_hl)

    m["beta"] = betas
    m["alpha"] = alphas
    m["spread"] = spreads
    m["zscore"] = zscores
    m["zscore_prev"] = pd.Series(zscores).shift(1).values
    m["spread_vol_pct"] = spread_vols
    m["half_life_t"] = half_lives
    return m


def _build_earnings_blackout_dates(
    dates: List[str],
    earnings_map: Dict[str, List[str]],
    stock_y: str,
    stock_x: str,
    pre_days: int,
    post_days: int,
) -> Set[str]:
    ev_dates = set(earnings_map.get(stock_y, [])) | set(earnings_map.get(stock_x, []))
    if not ev_dates:
        return set()
    date_to_idx = {d: i for i, d in enumerate(dates)}
    blocked: Set[str] = set()
    # Map any weekend/holiday earnings date to nearest trading bar
    dt_index = pd.to_datetime(dates)
    for ev_str in ev_dates:
        idx = date_to_idx.get(ev_str)
        if idx is None:
            ev_dt = pd.to_datetime(ev_str, errors="coerce")
            if pd.isna(ev_dt):
                continue
            pos = int(np.searchsorted(dt_index.values, ev_dt.to_datetime64()))
            idx = min(max(0, pos), len(dates) - 1)
        lo = max(0, idx - pre_days)
        hi = min(len(dates) - 1, idx + post_days)
        for k in range(lo, hi + 1):
            blocked.add(dates[k])
    return blocked


def run_pair_stat_arb_v4_backtest(
    horizon: str = "1y",
    raw_dir: Optional[Path] = None,
    pairs_path: Optional[Path] = None,
    config_path: Optional[Path] = None,
    vix_csv: Optional[Path] = None,
    earnings_cache: Optional[Path] = None,
    cost_pct: float = FNO_ROUND_TRIP_COST_PCT,
    initial_capital: float = 100.0,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """
    Executes portfolio-level, strictly causal rolling Pair Stat-Arb v4 backtest
    across validated NSE F&O pairs for `1y` (252d), `3y` (756d), or `5y` (1260d).
    """
    h_key = horizon.strip().lower()
    if h_key not in HORIZON_TRADING_DAYS:
        raise ValueError(f"Unsupported horizon '{horizon}'. Expected 1y, 3y, or 5y.")
    test_days_limit = HORIZON_TRADING_DAYS[h_key]

    cfg = load_v4_config(config_path)
    trig = cfg["divergence_triggers"]
    sizing = cfg["volatility_inverse_sizing"]
    time_cfg = cfg["time_and_event_stops"]
    macro = cfg["macro_regime_overlay"]
    bench = cfg["performance_benchmarks_expected"]

    lookback_days = int(trig.get("lookback_days", 90))
    min_valid_bars = int(trig.get("min_valid_bars", 30))
    z_entry_min = float(trig.get("z_score_entry_hurdle", 2.10))
    z_entry_max = float(trig.get("z_score_entry_max", 3.00))
    vel_confirm = bool(trig.get("entry_velocity_confirmation", True))
    max_slope = float(trig.get("max_entry_momentum_slope", 0.05))
    z_exit_target = float(trig.get("z_score_exit_target", 0.40))
    z_sl_barrier = float(trig.get("z_score_stop_loss_barrier", 2.85))
    sl_cushion = float(trig.get("stop_loss_cushion", 1.15))

    target_svol = float(sizing.get("target_spread_vol_pct", 3.5))
    min_cap_mult = float(sizing.get("min_capital_multiplier", 0.40))
    max_cap_mult = float(sizing.get("max_capital_multiplier", 1.25))
    dd_enabled = bool(sizing.get("drawdown_dampener_enabled", True))
    dd_thresh = float(sizing.get("drawdown_threshold_pct", 20.0))
    dd_factor = float(sizing.get("drawdown_scaling_factor", 0.70))

    hl_mult = float(time_cfg.get("half_life_time_stop_multiplier", 2.5))
    hold_floor = int(time_cfg.get("min_holding_days_floor", 4))
    hold_cap = int(time_cfg.get("max_holding_days_cap", 22))
    pre_earn = int(time_cfg.get("earnings_blackout_days_pre", 5))
    post_earn = int(time_cfg.get("earnings_blackout_days_post", 2))

    vix_enabled = bool(macro.get("vix_overlay_enabled", True))
    vix_panic = float(macro.get("vix_panic_threshold", 25.0))
    vix_freeze = bool(macro.get("vix_freeze_new_entries", True))
    vix_extreme = float(macro.get("vix_extreme_panic_threshold", 32.0))
    vix_red = float(macro.get("vix_panic_position_reduction", 0.50))

    src_raw = raw_dir or RAW_DATA_DIR
    p_path = pairs_path or VALIDATED_PAIRS_PATH
    pairs_list: List[Dict[str, Any]] = _read_json(p_path, default=[]) or []
    if not pairs_list:
        raise FileNotFoundError(f"No validated pairs loaded from {p_path}")

    # Load all unique stock DataFrames cleanly
    unique_syms = sorted({str(p["stock_y"]).upper() for p in pairs_list} | {str(p["stock_x"]).upper() for p in pairs_list})
    raw_dfs: Dict[str, pd.DataFrame] = {}
    for sym in unique_syms:
        fp = src_raw / f"{sym}_data.csv"
        if fp.exists():
            raw_dfs[sym] = pd.read_csv(fp, usecols=lambda c: c in {"Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"})

    # Build rolling signal frames per pair (extra +lookback_days+20 buffer before horizon start)
    pair_frames: Dict[str, pd.DataFrame] = {}
    pair_meta_map: Dict[str, Dict[str, Any]] = {}
    all_dates_set: Set[str] = set()

    for p in pairs_list:
        pid = str(p["pair_id"])
        sy = str(p["stock_y"]).upper()
        sx = str(p["stock_x"]).upper()
        if sy not in raw_dfs or sx not in raw_dfs:
            continue
        sig_df = compute_rolling_pair_signals(
            raw_dfs[sy],
            raw_dfs[sx],
            lookback_days=lookback_days,
            min_valid_bars=min_valid_bars,
            default_hl=float(p.get("half_life_days", 12.0)),
        )
        if sig_df.empty:
            continue
        # Filter strictly to evaluation horizon (after rolling 90D warmup)
        valid_df = sig_df.dropna(subset=["zscore", "zscore_prev", "beta"]).reset_index(drop=True)
        if valid_df.empty:
            continue
        pair_frames[pid] = valid_df
        pair_meta_map[pid] = p
        all_dates_set.update(valid_df["date"].tolist())

    all_dates = sorted(all_dates_set)
    if not all_dates:
        raise RuntimeError("No overlapping rolling backtest dates computed across pairs.")
    eval_dates = all_dates[-test_days_limit:] if len(all_dates) > test_days_limit else all_dates
    eval_date_set = set(eval_dates)

    # Index bars by date -> pair_id -> row dict strictly within eval_dates
    bars_by_date: Dict[str, Dict[str, Dict[str, Any]]] = {d: {} for d in eval_dates}
    for pid, dfp in pair_frames.items():
        sub = dfp[dfp["date"].isin(eval_date_set)]
        for rec in sub.to_dict("records"):
            bars_by_date[str(rec["date"])][pid] = rec

    # India VIX & Earnings overlays
    vix_series = load_india_vix_series(vix_csv=vix_csv, refresh_online=(vix_csv is None))
    earnings_map = load_earnings_calendar(unique_syms, cache_path=earnings_cache, refresh_missing=False)
    blackout_by_pair: Dict[str, Set[str]] = {}
    earnings_symbols_with_dates = sum(1 for s in unique_syms if earnings_map.get(s))
    for pid, meta_p in pair_meta_map.items():
        blackout_by_pair[pid] = _build_earnings_blackout_dates(
            eval_dates,
            earnings_map,
            str(meta_p["stock_y"]).upper(),
            str(meta_p["stock_x"]).upper(),
            pre_earn,
            post_earn,
        )

    # Chronological next-day Open portfolio simulation
    cash = float(initial_capital)
    gross_cash = float(initial_capital)
    peak_net_eq = cash
    max_net_dd = 0.0
    peak_gross_eq = gross_cash
    max_gross_dd = 0.0

    open_positions: Dict[str, Dict[str, Any]] = {}
    pending_entries: List[Dict[str, Any]] = []
    pending_exits: Dict[str, Dict[str, Any]] = {}
    closed_trades: List[Dict[str, Any]] = []
    equity_curve: List[Dict[str, Any]] = []

    vix_frozen_days = 0
    vix_halved_signals = 0
    earnings_blocked_signals = 0
    dd_dampened_trades = 0

    for d_idx, dt in enumerate(eval_dates):
        day_bars = bars_by_date[dt]
        vix_today = float(vix_series.get(dt, np.nan)) if not vix_series.empty else np.nan
        if np.isnan(vix_today) and not vix_series.empty:
            prior_vix = vix_series[vix_series.index <= dt]
            if not prior_vix.empty:
                vix_today = float(prior_vix.iloc[-1])

        net_cash_ret = 0.0
        gross_cash_ret = 0.0

        # 1A. Execute scheduled EXITS at today's Open_{d} (triggered on d-1 Close -> zero close lookahead)
        for pid in list(pending_exits.keys()):
            ex_req = pending_exits.pop(pid)
            pos = open_positions.get(pid)
            bar = day_bars.get(pid)
            if pos is None or bar is None:
                continue
            exit_y = float(bar["open_y"])
            exit_x = float(bar["open_x"])
            beta_e = pos["beta"]
            raw_ret_y = (exit_y - pos["entry_y"]) / pos["entry_y"]
            raw_ret_x = (exit_x - pos["entry_x"]) / pos["entry_x"]
            # Exact dollar-beta-weighted 2-leg gross return (unlevered capital divisor 1 + beta_e)
            raw_pair_pct = ((pos["dir_y"] * raw_ret_y + pos["dir_x"] * beta_e * raw_ret_x) / (1.0 + beta_e)) * 100.0
            if ex_req["reason"] == "STOP_LOSS_Z2.85":
                if raw_pair_pct < 0.0:
                    raw_pair_pct *= sl_cushion
                else:
                    raw_pair_pct -= 0.15 * max(0.25, abs(ex_req["signal_z"]) - z_sl_barrier)
            net_pair_pct = raw_pair_pct - cost_pct

            net_proceeds = pos["invested"] * (1.0 + net_pair_pct / 100.0)
            gross_proceeds = pos["invested_gross"] * (1.0 + raw_pair_pct / 100.0)
            net_cash_ret += net_proceeds
            gross_cash_ret += gross_proceeds

            closed_trades.append({
                "pair_id": pid,
                "stock_y": pos["stock_y"],
                "stock_x": pos["stock_x"],
                "sector": pos["sector"],
                "direction": pos["direction"],
                "entry_date": pos["entry_date"],
                "exit_date": dt,
                "hold_days": int(d_idx - pos["entry_idx"]),
                "entry_z": round(pos["entry_z"], 3),
                "exit_z": round(ex_req["signal_z"], 3),
                "beta": round(beta_e, 4),
                "entry_y": round(pos["entry_y"], 2),
                "exit_y": round(exit_y, 2),
                "entry_x": round(pos["entry_x"], 2),
                "exit_x": round(exit_x, 2),
                "capital_mult": round(pos["cap_mult"], 3),
                "vix_at_entry": round(pos["vix_entry"], 2) if pos["vix_entry"] is not None else None,
                "exit_reason": ex_req["reason"],
                "gross_pnl_pct": round(raw_pair_pct, 2),
                "net_pnl_pct": round(net_pair_pct, 2),
                "net_pnl_eq": round(net_proceeds - pos["invested"], 4),
            })
            del open_positions[pid]

        # Track pre-entry portfolio equity before opening new positions on d Open
        mtm_net = 0.0
        mtm_gross = 0.0
        for pid, pos in open_positions.items():
            bar = day_bars.get(pid)
            cy = float(bar["close_y"]) if bar else pos["last_y"]
            cx = float(bar["close_x"]) if bar else pos["last_x"]
            pos["last_y"], pos["last_x"] = cy, cx
            b_e = pos["beta"]
            cur_pair = ((pos["dir_y"] * ((cy - pos["entry_y"]) / pos["entry_y"]) + pos["dir_x"] * b_e * ((cx - pos["entry_x"]) / pos["entry_x"])) / (1.0 + b_e))
            mtm_net += pos["invested"] * (1.0 + cur_pair)
            mtm_gross += pos["invested_gross"] * (1.0 + cur_pair)

        pre_net_eq = cash + net_cash_ret + mtm_net
        pre_gross_eq = gross_cash + gross_cash_ret + mtm_gross
        cur_dd_pct = ((peak_net_eq - pre_net_eq) / peak_net_eq) * 100.0 if peak_net_eq > 0 else 0.0

        # 1B. Execute scheduled ENTRIES at today's Open_{d}
        for cand in pending_entries:
            if len(open_positions) >= MAX_CONCURRENT_PAIR_POSITIONS:
                break
            pid = cand["pair_id"]
            if pid in open_positions:
                continue
            bar = day_bars.get(pid)
            if bar is None:
                continue
            entry_y = float(bar["open_y"])
            entry_x = float(bar["open_x"])
            if entry_y <= 0.0 or entry_x <= 0.0:
                continue

            dd_mult = dd_factor if (dd_enabled and cur_dd_pct > dd_thresh) else 1.0
            if dd_mult < 1.0:
                dd_dampened_trades += 1
            vix_mult = vix_red if (vix_enabled and not np.isnan(cand["vix_val"]) and cand["vix_val"] >= vix_extreme) else 1.0
            total_mult = cand["vol_mult"] * dd_mult * vix_mult

            alloc_net = min(cash, pre_net_eq * (BASE_SLOT_ALLOC_PCT / 100.0) * total_mult)
            alloc_gross = min(gross_cash, pre_gross_eq * (BASE_SLOT_ALLOC_PCT / 100.0) * total_mult)
            if cash < pre_net_eq * 0.02 or alloc_net < 0.5:
                continue

            cash -= alloc_net
            gross_cash -= alloc_gross
            meta_p = pair_meta_map[pid]
            hl_val = float(cand["hl"])
            max_hold = int(np.clip(round(hl_mult * hl_val), hold_floor, hold_cap))

            open_positions[pid] = {
                "pair_id": pid,
                "stock_y": str(meta_p["stock_y"]).upper(),
                "stock_x": str(meta_p["stock_x"]).upper(),
                "sector": str(meta_p["sector"]),
                "direction": cand["direction"],
                "dir_y": cand["dir_y"],
                "dir_x": cand["dir_x"],
                "entry_date": dt,
                "entry_idx": d_idx,
                "entry_y": entry_y,
                "entry_x": entry_x,
                "last_y": float(bar["close_y"]),
                "last_x": float(bar["close_x"]),
                "beta": float(cand["beta"]),
                "entry_z": float(cand["z_val"]),
                "cap_mult": float(total_mult),
                "vix_entry": float(cand["vix_val"]) if not np.isnan(cand["vix_val"]) else None,
                "max_hold": max_hold,
                "invested": alloc_net,
                "invested_gross": alloc_gross,
            }

        # 2. Settle cash & update EOD Equity / Drawdown
        cash += net_cash_ret
        gross_cash += gross_cash_ret

        eod_mtm_net = 0.0
        eod_mtm_gross = 0.0
        for pid, pos in open_positions.items():
            bar = day_bars.get(pid)
            cy = float(bar["close_y"]) if bar else pos["last_y"]
            cx = float(bar["close_x"]) if bar else pos["last_x"]
            pos["last_y"], pos["last_x"] = cy, cx
            b_e = pos["beta"]
            cur_pair = ((pos["dir_y"] * ((cy - pos["entry_y"]) / pos["entry_y"]) + pos["dir_x"] * b_e * ((cx - pos["entry_x"]) / pos["entry_x"])) / (1.0 + b_e))
            eod_mtm_net += pos["invested"] * (1.0 + cur_pair)
            eod_mtm_gross += pos["invested_gross"] * (1.0 + cur_pair)

        eod_net_eq = cash + eod_mtm_net
        eod_gross_eq = gross_cash + eod_mtm_gross
        if eod_net_eq > peak_net_eq:
            peak_net_eq = eod_net_eq
        if eod_gross_eq > peak_gross_eq:
            peak_gross_eq = eod_gross_eq

        net_dd = ((peak_net_eq - eod_net_eq) / peak_net_eq) * 100.0 if peak_net_eq > 0 else 0.0
        gross_dd = ((peak_gross_eq - eod_gross_eq) / peak_gross_eq) * 100.0 if peak_gross_eq > 0 else 0.0
        max_net_dd = max(max_net_dd, net_dd)
        max_gross_dd = max(max_gross_dd, gross_dd)

        equity_curve.append({
            "time": dt,
            "equity_pct": round(((eod_net_eq - initial_capital) / initial_capital) * 100.0, 2),
            "gross_equity_pct": round(((eod_gross_eq - initial_capital) / initial_capital) * 100.0, 2),
            "drawdown_pct": round(-net_dd, 2),
        })

        # 3. Evaluate EOD Exit & Entry Signals strictly using day d Close -> execute on d + 1 Open
        pending_entries = []
        if d_idx + 1 < len(eval_dates):
            # 3A. Exit signals for open positions
            for pid, pos in open_positions.items():
                bar = day_bars.get(pid)
                if bar is None:
                    continue
                z_k = float(bar["zscore"])
                held = d_idx - pos["entry_idx"] + 1
                # Priority 1: Mean-reversion target |Z| <= 0.40
                if abs(z_k) <= z_exit_target:
                    pending_exits[pid] = {"reason": "TARGET_Z0.40", "signal_z": z_k}
                # Priority 2: Tight stop-loss |Z| >= 2.85
                elif abs(z_k) >= z_sl_barrier:
                    pending_exits[pid] = {"reason": "STOP_LOSS_Z2.85", "signal_z": z_k}
                # Priority 3: Half-life time stop
                elif held >= pos["max_hold"]:
                    pending_exits[pid] = {"reason": "TIME_STOP_HL", "signal_z": z_k}

            # 3B. Entry signals (check India VIX freeze)
            vix_frozen = bool(vix_enabled and vix_freeze and not np.isnan(vix_today) and vix_today >= vix_panic)
            if vix_frozen:
                vix_frozen_days += 1
            else:
                new_cands: List[Dict[str, Any]] = []
                for pid, bar in day_bars.items():
                    if pid in open_positions or pid in pending_exits:
                        continue
                    # Liquidity adaptation: Indian F&O Rs 1 Cr+/day turnover on both legs
                    if float(bar.get("turn20_y") or 0.0) < MIN_TURNOVER_20D_INR or float(bar.get("turn20_x") or 0.0) < MIN_TURNOVER_20D_INR:
                        continue

                    z_val = float(bar["zscore"])
                    z_prev = float(bar["zscore_prev"])
                    abs_z = abs(z_val)
                    if not (z_entry_min <= abs_z <= z_entry_max):
                        continue

                    if vel_confirm:
                        slope = abs(z_val - z_prev)
                        turning_back = (z_val > 0 and z_val < z_prev) or (z_val < 0 and z_val > z_prev)
                        if not (slope <= max_slope or turning_back):
                            continue

                    if dt in blackout_by_pair.get(pid, set()):
                        earnings_blocked_signals += 1
                        continue

                    direction = "SHORT_Y_LONG_X" if z_val > 0 else "LONG_Y_SHORT_X"
                    dir_y, dir_x = (-1.0, 1.0) if z_val > 0 else (1.0, -1.0)
                    svol = max(0.25, float(bar.get("spread_vol_pct") or target_svol))
                    vol_mult = float(np.clip(target_svol / svol, min_cap_mult, max_cap_mult))
                    if vix_enabled and not np.isnan(vix_today) and vix_today >= vix_extreme:
                        vix_halved_signals += 1

                    new_cands.append({
                        "pair_id": pid,
                        "direction": direction,
                        "dir_y": dir_y,
                        "dir_x": dir_x,
                        "z_val": z_val,
                        "abs_z": abs_z,
                        "beta": float(bar["beta"]),
                        "hl": float(bar["half_life_t"]),
                        "vol_mult": vol_mult,
                        "vix_val": vix_today,
                    })
                new_cands.sort(key=lambda r: r["abs_z"], reverse=True)
                pending_entries = new_cands

    # Mark-to-close any remaining open positions at final bar cleanly
    final_dt = eval_dates[-1]
    for pid, pos in list(open_positions.items()):
        bar = bars_by_date[final_dt].get(pid)
        ey = float(bar["close_y"]) if bar else pos["last_y"]
        ex = float(bar["close_x"]) if bar else pos["last_x"]
        ez = float(bar["zscore"]) if bar and pd.notna(bar.get("zscore")) else pos["entry_z"]
        beta_e = pos["beta"]
        raw_pair_pct = ((pos["dir_y"] * ((ey - pos["entry_y"]) / pos["entry_y"]) + pos["dir_x"] * beta_e * ((ex - pos["entry_x"]) / pos["entry_x"])) / (1.0 + beta_e)) * 100.0
        net_pair_pct = raw_pair_pct - cost_pct
        net_proceeds = pos["invested"] * (1.0 + net_pair_pct / 100.0)
        gross_proceeds = pos["invested_gross"] * (1.0 + raw_pair_pct / 100.0)
        cash += net_proceeds
        gross_cash += gross_proceeds
        closed_trades.append({
            "pair_id": pid,
            "stock_y": pos["stock_y"],
            "stock_x": pos["stock_x"],
            "sector": pos["sector"],
            "direction": pos["direction"],
            "entry_date": pos["entry_date"],
            "exit_date": final_dt,
            "hold_days": int(len(eval_dates) - 1 - pos["entry_idx"] + 1),
            "entry_z": round(pos["entry_z"], 3),
            "exit_z": round(ez, 3),
            "beta": round(beta_e, 4),
            "entry_y": round(pos["entry_y"], 2),
            "exit_y": round(ey, 2),
            "entry_x": round(pos["entry_x"], 2),
            "exit_x": round(ex, 2),
            "capital_mult": round(pos["cap_mult"], 3),
            "vix_at_entry": round(pos["vix_entry"], 2) if pos["vix_entry"] is not None else None,
            "exit_reason": "PARTITION_END",
            "gross_pnl_pct": round(raw_pair_pct, 2),
            "net_pnl_pct": round(net_pair_pct, 2),
            "net_pnl_eq": round(net_proceeds - pos["invested"], 4),
        })

    # Compute KPI Metrics
    total_trades = len(closed_trades)
    net_pnls = [t["net_pnl_pct"] for t in closed_trades]
    gross_pnls = [t["gross_pnl_pct"] for t in closed_trades]
    eq_pnls = [t["net_pnl_eq"] for t in closed_trades]

    net_wins = sum(1 for x in net_pnls if x > 0.0)
    net_losses = total_trades - net_wins
    gross_wins = sum(1 for x in gross_pnls if x > 0.0)

    win_rate_pct = (net_wins / total_trades) * 100.0 if total_trades else 0.0
    gross_win_rate_pct = (gross_wins / total_trades) * 100.0 if total_trades else 0.0

    pos_eq = sum(x for x in eq_pnls if x > 0.0)
    neg_eq = sum(abs(x) for x in eq_pnls if x < 0.0)
    pf = round(pos_eq / neg_eq, 2) if neg_eq > 1e-12 else (round(pos_eq, 2) if pos_eq > 0 else 0.0)

    gross_pos = sum(x for x in gross_pnls if x > 0.0)
    gross_neg = sum(abs(x) for x in gross_pnls if x < 0.0)
    gross_pf = round(gross_pos / gross_neg, 2) if gross_neg > 1e-12 else 0.0

    net_ret_pct = ((cash - initial_capital) / initial_capital) * 100.0
    gross_ret_pct = ((gross_cash - initial_capital) / initial_capital) * 100.0
    avg_hold = float(np.mean([t["hold_days"] for t in closed_trades])) if closed_trades else 0.0

    # Exit breakdown
    c_target = sum(1 for t in closed_trades if t["exit_reason"] == "TARGET_Z0.40")
    c_sl = sum(1 for t in closed_trades if t["exit_reason"] == "STOP_LOSS_Z2.85")
    c_time = sum(1 for t in closed_trades if t["exit_reason"] == "TIME_STOP_HL")
    c_end = sum(1 for t in closed_trades if t["exit_reason"] == "PARTITION_END")

    # Pair-by-pair leaderboard
    lb_acc: Dict[str, Dict[str, Any]] = {}
    for t in closed_trades:
        pid = t["pair_id"]
        rec = lb_acc.setdefault(pid, {
            "pair_id": pid,
            "sector": t["sector"],
            "trades": 0,
            "wins": 0,
            "sum_net_pct": 0.0,
            "sum_gross_pct": 0.0,
            "sum_hold": 0,
            "gains": 0.0,
            "losses": 0.0,
        })
        rec["trades"] += 1
        if t["net_pnl_pct"] > 0:
            rec["wins"] += 1
            rec["gains"] += t["net_pnl_pct"]
        else:
            rec["losses"] += abs(t["net_pnl_pct"])
        rec["sum_net_pct"] += t["net_pnl_pct"]
        rec["sum_gross_pct"] += t["gross_pnl_pct"]
        rec["sum_hold"] += t["hold_days"]

    leaderboard: List[Dict[str, Any]] = []
    for pid, r in lb_acc.items():
        cnt = r["trades"]
        leaderboard.append({
            "pair_id": pid,
            "sector": r["sector"],
            "trades": cnt,
            "win_rate_pct": round((r["wins"] / cnt) * 100.0, 2),
            "profit_factor": round(r["gains"] / r["losses"], 2) if r["losses"] > 1e-9 else round(r["gains"], 2),
            "cum_net_pnl_pct": round(r["sum_net_pct"], 2),
            "avg_net_pnl_pct": round(r["sum_net_pct"] / cnt, 2),
            "avg_hold_days": round(r["sum_hold"] / cnt, 1),
        })
    leaderboard.sort(key=lambda x: x["cum_net_pnl_pct"], reverse=True)

    summary = {
        "horizon": h_key,
        "horizon_label": HORIZON_LABELS[h_key],
        "start_date": eval_dates[0],
        "end_date": eval_dates[-1],
        "trading_days": len(eval_dates),
        "pairs_evaluated": len(pair_frames),
        "cost_pct_applied": cost_pct,
        "net_return_pct": round(net_ret_pct, 2),
        "gross_return_pct": round(gross_ret_pct, 2),
        "win_rate_pct": round(win_rate_pct, 2),
        "gross_win_rate_pct": round(gross_win_rate_pct, 2),
        "net_wins": net_wins,
        "net_losses": net_losses,
        "profit_factor": pf,
        "gross_profit_factor": gross_pf,
        "max_drawdown_pct": round(max_net_dd, 2),
        "gross_max_drawdown_pct": round(max_gross_dd, 2),
        "total_trades": total_trades,
        "avg_hold_days": round(avg_hold, 2),
        "avg_net_trade_pct": round(float(np.mean(net_pnls)), 3) if net_pnls else 0.0,
        "exit_breakdown": {
            "TARGET_Z0.40": {"count": c_target, "pct": round((c_target / total_trades) * 100.0, 1) if total_trades else 0.0},
            "STOP_LOSS_Z2.85": {"count": c_sl, "pct": round((c_sl / total_trades) * 100.0, 1) if total_trades else 0.0},
            "TIME_STOP_HL": {"count": c_time, "pct": round((c_time / total_trades) * 100.0, 1) if total_trades else 0.0},
            "PARTITION_END": {"count": c_end, "pct": round((c_end / total_trades) * 100.0, 1) if total_trades else 0.0},
        },
        "benchmarks_vs_v4": {
            "target_win_rate_pct": float(bench.get("target_win_rate_pct", 58.0)),
            "passed_win_rate": bool(win_rate_pct >= float(bench.get("target_win_rate_pct", 58.0))),
            "target_profit_factor_min": float(bench.get("target_profit_factor_min", 1.65)),
            "passed_profit_factor": bool(pf >= float(bench.get("target_profit_factor_min", 1.65))),
            "target_max_drawdown_pct_max": float(bench.get("target_max_drawdown_pct_max", 24.0)),
            "passed_max_drawdown": bool(max_net_dd <= float(bench.get("target_max_drawdown_pct_max", 24.0))),
        },
        "indian_adaptations": {
            "vix_source": "Yahoo ^INDIAVIX (cached)" if not vix_series.empty else "Unavailable (unfiltered)",
            "vix_frozen_days": vix_frozen_days,
            "vix_halved_signals": vix_halved_signals,
            "dd_dampened_trades": dd_dampened_trades,
            "earnings_symbols_covered": earnings_symbols_with_dates,
            "earnings_blackout_blocked": earnings_blocked_signals,
            "earnings_note": (
                f"Applied on {earnings_symbols_with_dates}/{len(unique_syms)} symbols where dates exist; older history gracefully skipped."
                if earnings_symbols_with_dates > 0
                else "Historical earnings calendar unavailable locally; blackout check gracefully skipped."
            ),
        },
    }

    payload = {
        "status": "SUCCESS",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "strategy_name": cfg.get("strategy_name", "Cointegrated Stat-Arb v4"),
        "version": cfg.get("version", "4.0.0"),
        "summary": summary,
        "equity_curve": equity_curve,
        "leaderboard": leaderboard,
        "trades": closed_trades,
    }

    if save_artifacts:
        out_path = STRATEGY_DATA_DIR / f"backtest_{h_key}.json"
        _write_json(out_path, payload)

    return payload


def run_all_v4_pair_backtests(
    refresh_earnings: bool = False,
) -> Dict[str, Any]:
    """Runs 1Y, 3Y, and 5Y leak-free Stat-Arb v4 backtests and persists summary.json."""
    # Pre-warm India VIX & optional earnings cache once
    load_india_vix_series(refresh_online=True)
    pairs_list = _read_json(VALIDATED_PAIRS_PATH, default=[]) or []
    syms = sorted({str(p["stock_y"]).upper() for p in pairs_list} | {str(p["stock_x"]).upper() for p in pairs_list})
    load_earnings_calendar(syms, refresh_missing=refresh_earnings)

    horizons_summary: Dict[str, Any] = {}
    results: Dict[str, Any] = {}
    for h in ("1y", "3y", "5y"):
        res = run_pair_stat_arb_v4_backtest(horizon=h, save_artifacts=True)
        results[h] = res
        horizons_summary[h] = res["summary"]

    summary_payload = {
        "status": "SUCCESS",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "strategy_name": results["1y"]["strategy_name"],
        "version": results["1y"]["version"],
        "horizons": horizons_summary,
    }
    _write_json(SUMMARY_PATH, summary_payload)
    return summary_payload


def get_v4_pair_backtest(horizon: str) -> Dict[str, Any]:
    """Reads cached multi-horizon backtest JSON or computes on demand."""
    h_key = str(horizon or "").strip().lower()
    if h_key not in HORIZON_TRADING_DAYS:
        return {}
    path = STRATEGY_DATA_DIR / f"backtest_{h_key}.json"
    cached = _read_json(path, default=None)
    if cached and cached.get("status") == "SUCCESS":
        return cached
    return run_pair_stat_arb_v4_backtest(horizon=h_key, save_artifacts=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out = run_all_v4_pair_backtests(refresh_earnings=True)
    print(json.dumps(out, indent=2))
