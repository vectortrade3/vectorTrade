"""
VectorTrade - Unified Multi-Version Cointegrated Stat-Arb Engine (S1, S2, S3, S4)
Module: core/strategies/pair_backtest_suite.py

Runs leak-free multi-horizon (1Y / 3Y / 5Y) NSE F&O backtests for all 4 Strategy versions:
  - s1 (v1.0.0): Classic Mean Reversion (|Z|>=2.0, Target Z=0.0, SL=3.50, equal slot)
  - s2 (v2.0.0): Confirmed Hook & Staged Exits (Peak>=2.10 -> <=1.85, 50% TP1@0.80 + BE stop, TP2@0.20, SL=3.20, HL*1.75 [10..25], Earn+-5d)
  - s3 (v3.0.0): Asymmetric Alpha Maximizer (|Z|>=2.0, Overshoot Runner 0.05->-0.20, Ratchet@0.70->1.50, Conviction Tiers [1.45/1.0/0.6], HL*2.2 [10..35], Earn+-3d)
  - s4 (v4.0.0): Risk-Engineered Stat-Arb (2.10<=|Z|<=3.00 + slope<=0.05, India VIX overlay, Vol-Inverse [0.40..1.25], DD<=20%->0.70, Target@0.40, SL@2.85*1.15, HL*2.5 [4..22], Earn[-5,+2])

Guarantees:
  - Strict causal rolling [t - 90, t - 1] OLS (beta_t, alpha_t, mu_t, sigma_t, HL_t, R^2).
  - Signal on day t close executes on day t + 1 Open (same for exits).
  - Exact 0.45% 4-leg Indian F&O round-trip cost and >= Rs 1 Cr/day F&O turnover filter.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("VectorTrade.PairSuite")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = BASE_DIR / "stocks_past_data" / "raw"
VALIDATED_PAIRS_PATH = BASE_DIR / "config" / "validated_pairs.json"
STRATEGY_DATA_DIR = BASE_DIR / "data" / "pair_stat_arb_v4"

INDIA_VIX_CSV = STRATEGY_DATA_DIR / "india_vix.csv"
EARNINGS_CACHE_JSON = STRATEGY_DATA_DIR / "earnings_dates.json"
SUMMARY_PATH = STRATEGY_DATA_DIR / "summary.json"
SUITE_SUMMARY_PATH = STRATEGY_DATA_DIR / "suite_summary.json"

STRATEGY_CONFIG_PATHS: Dict[str, Path] = {
    "s1": BASE_DIR / "pair_strategy_config.json",
    "s2": BASE_DIR / "pair_strategy_v2_config.json",
    "s3": BASE_DIR / "pair_strategy_v3_config.json",
    "s4": BASE_DIR / "pair_strategy_v4_config.json",
}

STRATEGY_METADATA: Dict[str, Dict[str, str]] = {
    "s1": {
        "key": "s1",
        "short_label": "S1 · Classic v1",
        "title": "Strategy 1: Cointegrated Stat-Arb v1 (Classic)",
        "tagline": "Entry |Z|>=2.0 · Exit Z=0.0 · SL Z=3.50 · Equal Beta-Neutral Units",
    },
    "s2": {
        "key": "s2",
        "short_label": "S2 · Staged TP v2",
        "title": "Strategy 2: Cointegrated Stat-Arb v2 (Confirmed Hook & Staged Exits)",
        "tagline": "Hook <=1.85 (from >=2.10) · 50% TP1@0.80 + BE Stop · TP2@0.20 · HL*1.75",
    },
    "s3": {
        "key": "s3",
        "short_label": "S3 · Alpha Max v3",
        "title": "Strategy 3: Cointegrated Stat-Arb v3 (Asymmetric Alpha Maximizer)",
        "tagline": "Conviction Sizing (0.6x–1.45x) · Ratchet@0.70->1.50 · Overshoot -0.20 · HL*2.2",
    },
    "s4": {
        "key": "s4",
        "short_label": "S4 · Risk-Engineered v4",
        "title": "Strategy 4: Cointegrated Stat-Arb v4 (Risk-Engineered Pure Alpha)",
        "tagline": "2.10<=|Z|<=3.00 + Velocity · India VIX Overlay · Vol-Inverse · Target 0.40 · SL 2.85",
    },
}

FNO_ROUND_TRIP_COST_PCT = 0.45
MIN_TURNOVER_20D_INR = 1e7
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


def load_strategy_config(strategy_key: str = "s4", config_path: Optional[Path] = None) -> Dict[str, Any]:
    skey = strategy_key.strip().lower()
    if skey not in STRATEGY_CONFIG_PATHS and config_path is None:
        raise ValueError(f"Unknown pair strategy '{strategy_key}'. Expected s1, s2, s3, or s4.")
    path = config_path or STRATEGY_CONFIG_PATHS[skey]
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_india_vix_series(vix_csv: Optional[Path] = None, refresh_online: bool = True) -> pd.Series:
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
                close_col = df_vix["Close"].iloc[:, 0] if isinstance(df_vix.columns, pd.MultiIndex) else df_vix["Close"]
                out_df = pd.DataFrame({
                    "Date": pd.to_datetime(close_col.index).strftime("%Y-%m-%d"),
                    "Close": pd.to_numeric(close_col.values, errors="coerce"),
                }).dropna().drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                out_df.to_csv(cache_path, index=False)
        except Exception as exc:
            logger.warning(f"[PairSuite] Could not refresh India VIX online: {exc}")

    if cache_path.exists():
        try:
            df = pd.read_csv(cache_path)
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
            df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
            df = df.dropna().drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
            return df.set_index("Date")["Close"].astype(float)
        except Exception as exc:
            logger.warning(f"[PairSuite] Failed reading India VIX CSV: {exc}")

    return pd.Series(dtype=float)


def load_earnings_calendar(
    symbols: List[str],
    cache_path: Optional[Path] = None,
    refresh_missing: bool = False,
) -> Dict[str, List[str]]:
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
                            data[sym] = sorted({pd.to_datetime(idx).strftime("%Y-%m-%d") for idx in ed.index})
                        else:
                            data[sym] = []
                    except Exception:
                        data[sym] = []
                _write_json(path, data)
            except Exception as exc:
                logger.warning(f"[PairSuite] Earnings calendar refresh skipped: {exc}")
    return data


def _fast_ols_with_r2(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    dy = y - ym
    vx = float(np.dot(dx, dx))
    vy = float(np.dot(dy, dy))
    if vx <= 1e-14:
        return 0.0, ym, 0.0
    cov = float(np.dot(dx, dy))
    slope = cov / vx
    intercept = ym - slope * xm
    r2 = (cov * cov) / (vx * vy) if vy > 1e-14 else 0.0
    return slope, intercept, float(np.clip(r2, 0.0, 1.0))


def _estimate_ou_half_life(spread_hist: np.ndarray, default_hl: float = 12.0) -> float:
    if len(spread_hist) < 25:
        return default_hl
    s_lag = spread_hist[:-1]
    ds = np.diff(spread_hist)
    lam, _, _ = _fast_ols_with_r2(s_lag, ds)
    if not np.isfinite(lam) or lam >= -1e-6:
        return default_hl
    return float(np.clip(-np.log(2.0) / lam, 2.0, 35.0))


def compute_rolling_pair_signals(
    df_y: pd.DataFrame,
    df_x: pd.DataFrame,
    lookback_days: int = 90,
    min_valid_bars: int = 30,
    default_hl: float = 12.0,
) -> pd.DataFrame:
    """
    Computes strictly causal point-in-time rolling OLS hedge ratios, intercepts,
    R^2, composite quality scores, trailing spread mean/std, Z-score, velocity,
    half-life, and turnover over trailing [t - lookback_days, t - 1].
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
        return pd.DataFrame({
            "date": w["Date"].values,
            f"open_{pfx}": (w["Open"] * adj_factor).values.astype(float),
            f"close_{pfx}": w["Adj Close"].values.astype(float),
            f"turn20_{pfx}": (w["Close"] * w["Volume"].fillna(0.0)).rolling(20, min_periods=10).mean().values.astype(float),
        })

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
    r2_arr = np.full(n, np.nan)
    comp_scores = np.full(n, np.nan)

    for i in range(lookback_days, n):
        wy = log_y[i - lookback_days : i]
        wx = log_x[i - lookback_days : i]
        if len(wy) < min_valid_bars:
            continue
        beta_t, alpha_t, r2_t = _fast_ols_with_r2(wx, wy)
        if not np.isfinite(beta_t) or beta_t <= 0.15 or beta_t > 4.0:
            continue
        sp_hist = wy - (alpha_t + beta_t * wx)
        mu_t = float(np.mean(sp_hist))
        sd_t = float(np.std(sp_hist, ddof=1))
        if not np.isfinite(sd_t) or sd_t <= 1e-7:
            continue

        sp_t = float(log_y[i] - (alpha_t + beta_t * log_x[i]))
        z_t = (sp_t - mu_t) / sd_t
        svol_pct = sd_t * 100.0

        # Causal 0-100 composite quality score over trailing window (used by S3 Conviction Kelly Tiers)
        ret_corr = float(np.corrcoef(np.diff(wy), np.diff(wx))[0, 1]) if np.std(np.diff(wy)) > 1e-12 and np.std(np.diff(wx)) > 1e-12 else 0.5
        overlap_score = np.clip(100.0 * (1.0 - abs((wy[-1] - wy[0]) - beta_t * (wx[-1] - wx[0])) * 2.5), 25.0, 100.0)
        comov_score = np.clip(100.0 * (0.5 * max(0.0, ret_corr) + 0.5 * r2_t), 0.0, 100.0)
        tight_score = np.clip(100.0 * (1.0 - svol_pct / 7.5), 0.0, 100.0)
        div_score = np.clip(100.0 * (min(abs(z_t), 3.0) / 3.0), 0.0, 100.0)
        c_score = 0.30 * overlap_score + 0.35 * comov_score + 0.20 * tight_score + 0.15 * div_score

        betas[i] = beta_t
        alphas[i] = alpha_t
        spreads[i] = sp_t
        zscores[i] = z_t
        spread_vols[i] = svol_pct
        half_lives[i] = _estimate_ou_half_life(sp_hist, default_hl=default_hl)
        r2_arr[i] = r2_t
        comp_scores[i] = float(c_score)

    m["beta"] = betas
    m["alpha"] = alphas
    m["spread"] = spreads
    m["zscore"] = zscores
    z_s = pd.Series(zscores)
    m["zscore_prev"] = z_s.shift(1).values
    m["zscore_abs_max3_prev"] = z_s.abs().shift(1).rolling(3, min_periods=1).max().values
    m["spread_vol_pct"] = spread_vols
    m["half_life_t"] = half_lives
    m["r2"] = r2_arr
    m["composite_score"] = comp_scores
    return m


def _build_earnings_blackout_dates(
    dates: List[str],
    earnings_map: Dict[str, List[str]],
    stock_y: str,
    stock_x: str,
    pre_days: int,
    post_days: int,
) -> Set[str]:
    if pre_days <= 0 and post_days <= 0:
        return set()
    ev_dates = set(earnings_map.get(stock_y, [])) | set(earnings_map.get(stock_x, []))
    if not ev_dates:
        return set()
    date_to_idx = {d: i for i, d in enumerate(dates)}
    blocked: Set[str] = set()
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


def _build_precomputed_universe(
    pairs_list: List[Dict[str, Any]],
    raw_dir: Path,
    lookback_days: int = 90,
    min_valid_bars: int = 30,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Dict[str, Any]], List[str]]:
    unique_syms = sorted({str(p["stock_y"]).upper() for p in pairs_list} | {str(p["stock_x"]).upper() for p in pairs_list})
    raw_dfs: Dict[str, pd.DataFrame] = {}
    for sym in unique_syms:
        fp = raw_dir / f"{sym}_data.csv"
        if fp.exists():
            raw_dfs[sym] = pd.read_csv(fp, usecols=lambda c: c in {"Date", "Open", "Close", "Adj Close", "Volume"})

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
        valid_df = sig_df.dropna(subset=["zscore", "zscore_prev", "beta"]).reset_index(drop=True)
        if valid_df.empty:
            continue
        pair_frames[pid] = valid_df
        pair_meta_map[pid] = p
        all_dates_set.update(valid_df["date"].tolist())

    return pair_frames, pair_meta_map, sorted(all_dates_set)


def run_pair_strategy_backtest(
    strategy_key: str = "s4",
    horizon: str = "1y",
    raw_dir: Optional[Path] = None,
    pairs_path: Optional[Path] = None,
    config_path: Optional[Path] = None,
    vix_csv: Optional[Path] = None,
    earnings_cache: Optional[Path] = None,
    cost_pct: float = FNO_ROUND_TRIP_COST_PCT,
    initial_capital: float = 100.0,
    save_artifacts: bool = True,
    precomputed: Optional[Tuple[Dict[str, pd.DataFrame], Dict[str, Dict[str, Any]], List[str]]] = None,
) -> Dict[str, Any]:
    """
    Unified point-in-time backtest simulator for S1, S2, S3, and S4 over `1y` / `3y` / `5y`.
    """
    skey = strategy_key.strip().lower()
    h_key = horizon.strip().lower()
    if h_key not in HORIZON_TRADING_DAYS:
        raise ValueError(f"Unsupported horizon '{horizon}'. Expected 1y, 3y, or 5y.")
    test_days_limit = HORIZON_TRADING_DAYS[h_key]

    cfg = load_strategy_config(skey, config_path=config_path)
    trig = cfg.get("divergence_triggers", {})
    macro = cfg.get("macro_regime_overlay", {})

    lookback_days = int(trig.get("lookback_days", 90))
    min_valid_bars = int(trig.get("min_valid_bars", 30))

    # Extract strategy-specific parameters accurately from respective config JSON
    if skey == "s1":
        z_entry_min = float(trig.get("z_score_entry_threshold", 2.0))
        z_entry_max = 99.0
        z_exit_target = float(trig.get("z_score_exit_target", 0.0))
        z_sl_barrier = float(trig.get("z_score_stop_loss_barrier", 3.5))
        sl_cushion = 1.0
        max_svol = float(cfg.get("spread_volatility_tiers", {}).get("max_allowed_spread_vol_pct", 7.0))
        pre_earn, post_earn = 0, 0
        hl_mult, hold_floor, hold_cap = None, 0, 9999
    elif skey == "s2":
        z_hurdle = float(trig.get("z_score_hurdle", 2.10))
        z_hook = float(trig.get("z_score_hook_entry", 1.85))
        z_tp1 = float(trig.get("z_score_exit_tp1", 0.80))
        z_tp2 = float(trig.get("z_score_exit_tp2", 0.20))
        z_sl_barrier = float(trig.get("z_score_stop_loss_barrier", 3.20))
        tm = cfg.get("trade_management", {})
        staged_tp_enabled = bool(tm.get("staged_take_profit_enabled", True))
        tp1_alloc_frac = float(tm.get("tp1_allocation_pct", 50)) / 100.0
        move_be_on_tp1 = bool(tm.get("move_stop_to_breakeven_on_tp1", True))
        hl_mult = float(tm.get("half_life_time_stop_multiplier", 1.75))
        hold_floor = int(tm.get("min_holding_days_floor", 10))
        hold_cap = int(tm.get("max_holding_days_cap", 25))
        earn_d = int(tm.get("earnings_blackout_days", 5))
        pre_earn, post_earn = earn_d, earn_d
        sl_cushion = 1.0
        max_svol = 999.0
    elif skey == "s3":
        z_entry_min = float(trig.get("z_score_entry_threshold", 2.00))
        z_entry_max = 99.0
        z_exit_target = float(trig.get("z_score_exit_target", 0.05))
        z_overshoot = float(trig.get("z_score_overshoot_runner", -0.20))
        z_sl_barrier = float(trig.get("z_score_stop_loss_barrier", 3.50))
        conv = cfg.get("conviction_position_sizing", {})
        asym = cfg.get("asymmetric_risk_management", {})
        ratchet_enabled = bool(asym.get("ratchet_disaster_floor_enabled", True))
        ratchet_arm_z = float(asym.get("ratchet_activation_recovery_z", 0.70))
        ratchet_stop_z = float(asym.get("ratchet_protected_stop_z", 1.50))
        hl_mult = float(asym.get("half_life_time_stop_multiplier", 2.20))
        hold_floor = int(asym.get("min_holding_days_floor", 10))
        hold_cap = int(asym.get("max_holding_days_cap", 35))
        earn_d = int(asym.get("earnings_blackout_days", 3))
        pre_earn, post_earn = earn_d, earn_d
        sl_cushion = 1.0
        max_svol = float(cfg.get("spread_volatility_tiers", {}).get("max_allowed_spread_vol_pct", 7.5))
    else:  # s4
        sizing = cfg["volatility_inverse_sizing"]
        time_cfg = cfg["time_and_event_stops"]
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
        max_svol = 999.0

    vix_enabled = bool(macro.get("vix_overlay_enabled", skey == "s4")) if skey == "s4" else False
    vix_panic = float(macro.get("vix_panic_threshold", 25.0))
    vix_freeze = bool(macro.get("vix_freeze_new_entries", True))
    vix_extreme = float(macro.get("vix_extreme_panic_threshold", 32.0))
    vix_red = float(macro.get("vix_panic_position_reduction", 0.50))

    src_raw = raw_dir or RAW_DATA_DIR
    p_path = pairs_path or VALIDATED_PAIRS_PATH
    if precomputed is not None:
        pair_frames, pair_meta_map, all_dates = precomputed
    else:
        pairs_list = _read_json(p_path, default=[]) or []
        if not pairs_list:
            raise FileNotFoundError(f"No validated pairs loaded from {p_path}")
        pair_frames, pair_meta_map, all_dates = _build_precomputed_universe(
            pairs_list, raw_dir=src_raw, lookback_days=lookback_days, min_valid_bars=min_valid_bars
        )

    if not all_dates:
        raise RuntimeError("No overlapping rolling backtest dates computed across pairs.")
    eval_dates = all_dates[-test_days_limit:] if len(all_dates) > test_days_limit else all_dates
    eval_date_set = set(eval_dates)

    bars_by_date: Dict[str, Dict[str, Dict[str, Any]]] = {d: {} for d in eval_dates}
    for pid, dfp in pair_frames.items():
        sub = dfp[dfp["date"].isin(eval_date_set)]
        for rec in sub.to_dict("records"):
            bars_by_date[str(rec["date"])][pid] = rec

    unique_syms = sorted(
        {str(m["stock_y"]).upper() for m in pair_meta_map.values()}
        | {str(m["stock_x"]).upper() for m in pair_meta_map.values()}
    )
    vix_series = load_india_vix_series(vix_csv=vix_csv, refresh_online=(vix_csv is None and skey == "s4"))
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

    cash = float(initial_capital)
    gross_cash = float(initial_capital)
    peak_net_eq = cash
    max_net_dd = 0.0
    peak_gross_eq = gross_cash
    max_gross_dd = 0.0

    open_positions: Dict[str, Dict[str, Any]] = {}
    pending_entries: List[Dict[str, Any]] = []
    pending_actions: Dict[str, Dict[str, Any]] = {}  # exit or tp1_partial
    closed_trades: List[Dict[str, Any]] = []
    equity_curve: List[Dict[str, Any]] = []

    vix_frozen_days = 0
    vix_halved_signals = 0
    earnings_blocked_signals = 0
    dd_dampened_trades = 0
    exit_counts: Dict[str, int] = {}

    def _pair_ret_pct(pos: Dict[str, Any], cur_y: float, cur_x: float) -> float:
        b_e = pos["beta"]
        ry = (cur_y - pos["entry_y"]) / pos["entry_y"]
        rx = (cur_x - pos["entry_x"]) / pos["entry_x"]
        return ((pos["dir_y"] * ry + pos["dir_x"] * b_e * rx) / (1.0 + b_e)) * 100.0

    for d_idx, dt in enumerate(eval_dates):
        day_bars = bars_by_date[dt]
        vix_today = float("nan")
        if vix_enabled and not vix_series.empty:
            if dt in vix_series.index:
                vix_today = float(vix_series.loc[dt])
            else:
                prior = vix_series[vix_series.index <= dt]
                if not prior.empty:
                    vix_today = float(prior.iloc[-1])

        net_cash_ret = 0.0
        gross_cash_ret = 0.0

        # 1A. Execute scheduled EXITS / TP1 PARTIALS at today's Open_{d}
        for pid in list(pending_actions.keys()):
            act = pending_actions.pop(pid)
            pos = open_positions.get(pid)
            bar = day_bars.get(pid)
            if pos is None or bar is None:
                continue
            exit_y = float(bar["open_y"])
            exit_x = float(bar["open_x"])
            raw_pair_pct = _pair_ret_pct(pos, exit_y, exit_x)

            if act["type"] == "TP1_PARTIAL":
                frac = act["frac"]
                net_leg_pct = raw_pair_pct - cost_pct
                cut_net = pos["invested"] * frac
                cut_gross = pos["invested_gross"] * frac
                pos["invested"] -= cut_net
                pos["invested_gross"] -= cut_gross
                net_cash_ret += cut_net * (1.0 + net_leg_pct / 100.0)
                gross_cash_ret += cut_gross * (1.0 + raw_pair_pct / 100.0)
                pos["tp1_done"] = True
                pos["tp1_net_pct"] = net_leg_pct
                pos["tp1_gross_pct"] = raw_pair_pct
                pos["tp1_frac"] = frac
                continue

            # Full Exit (or second leg after TP1)
            if act["reason"].startswith("STOP_LOSS") and sl_cushion > 1.0:
                if raw_pair_pct < 0.0:
                    raw_pair_pct *= sl_cushion
                else:
                    raw_pair_pct -= 0.15 * max(0.25, abs(act["signal_z"]) - z_sl_barrier)
            net_leg2_pct = raw_pair_pct - cost_pct
            net_proceeds = pos["invested"] * (1.0 + net_leg2_pct / 100.0)
            gross_proceeds = pos["invested_gross"] * (1.0 + raw_pair_pct / 100.0)
            net_cash_ret += net_proceeds
            gross_cash_ret += gross_proceeds

            if pos.get("tp1_done"):
                f1 = pos["tp1_frac"]
                f2 = 1.0 - f1
                blended_gross = f1 * pos["tp1_gross_pct"] + f2 * raw_pair_pct
                blended_net = f1 * pos["tp1_net_pct"] + f2 * net_leg2_pct
                tot_net_eq = (pos["init_invested"] * (1.0 + blended_net / 100.0)) - pos["init_invested"]
                rsn_label = f"TP1+{act['reason']}"
            else:
                blended_gross = raw_pair_pct
                blended_net = net_leg2_pct
                tot_net_eq = net_proceeds - pos["init_invested"]
                rsn_label = act["reason"]

            exit_counts[rsn_label] = exit_counts.get(rsn_label, 0) + 1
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
                "exit_z": round(act["signal_z"], 3),
                "beta": round(pos["beta"], 4),
                "entry_y": round(pos["entry_y"], 2),
                "exit_y": round(exit_y, 2),
                "entry_x": round(pos["entry_x"], 2),
                "exit_x": round(exit_x, 2),
                "capital_mult": round(pos["cap_mult"], 3),
                "vix_at_entry": round(pos["vix_entry"], 2) if pos["vix_entry"] is not None else None,
                "exit_reason": rsn_label,
                "gross_pnl_pct": round(blended_gross, 2),
                "net_pnl_pct": round(blended_net, 2),
                "net_pnl_eq": round(tot_net_eq, 4),
            })
            del open_positions[pid]

        # Pre-entry Equity & Drawdown snapshot
        mtm_net, mtm_gross = 0.0, 0.0
        for pid, pos in open_positions.items():
            bar = day_bars.get(pid)
            cy = float(bar["close_y"]) if bar else pos["last_y"]
            cx = float(bar["close_x"]) if bar else pos["last_x"]
            pos["last_y"], pos["last_x"] = cy, cx
            cur_pair = _pair_ret_pct(pos, cy, cx) / 100.0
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
            entry_y, entry_x = float(bar["open_y"]), float(bar["open_x"])
            if entry_y <= 0.0 or entry_x <= 0.0:
                continue

            dd_mult = 1.0
            vix_mult = 1.0
            if skey == "s4":
                if dd_enabled and cur_dd_pct > dd_thresh:
                    dd_mult = dd_factor
                    dd_dampened_trades += 1
                if vix_enabled and not np.isnan(cand["vix_val"]) and cand["vix_val"] >= vix_extreme:
                    vix_mult = vix_red

            total_mult = cand["cap_mult"] * dd_mult * vix_mult
            alloc_net = min(cash, pre_net_eq * (BASE_SLOT_ALLOC_PCT / 100.0) * total_mult)
            alloc_gross = min(gross_cash, pre_gross_eq * (BASE_SLOT_ALLOC_PCT / 100.0) * total_mult)
            if cash < pre_net_eq * 0.02 or alloc_net < 0.5:
                continue

            cash -= alloc_net
            gross_cash -= alloc_gross
            meta_p = pair_meta_map[pid]
            hl_val = float(cand["hl"])
            max_hold = int(np.clip(round(hl_mult * hl_val), hold_floor, hold_cap)) if hl_mult is not None else 9999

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
                "init_invested": alloc_net,
                "tp1_done": False,
                "ratchet_armed": False,
                "runner_armed": False,
            }

        # 2. EOD Equity & Drawdown
        cash += net_cash_ret
        gross_cash += gross_cash_ret

        eod_mtm_net, eod_mtm_gross = 0.0, 0.0
        for pid, pos in open_positions.items():
            bar = day_bars.get(pid)
            cy = float(bar["close_y"]) if bar else pos["last_y"]
            cx = float(bar["close_x"]) if bar else pos["last_x"]
            pos["last_y"], pos["last_x"] = cy, cx
            cur_pair = _pair_ret_pct(pos, cy, cx) / 100.0
            eod_mtm_net += pos["invested"] * (1.0 + cur_pair)
            eod_mtm_gross += pos["invested_gross"] * (1.0 + cur_pair)

        eod_net_eq = cash + eod_mtm_net
        eod_gross_eq = gross_cash + eod_mtm_gross
        peak_net_eq = max(peak_net_eq, eod_net_eq)
        peak_gross_eq = max(peak_gross_eq, eod_gross_eq)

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

        # 3. Evaluate EOD Exit & Entry Signals strictly on day d Close -> execute d + 1 Open
        pending_entries = []
        if d_idx + 1 < len(eval_dates):
            # 3A. Exit signals per strategy version
            for pid, pos in open_positions.items():
                bar = day_bars.get(pid)
                if bar is None:
                    continue
                z_k = float(bar["zscore"])
                held = d_idx - pos["entry_idx"] + 1
                is_short_y = (pos["dir_y"] < 0)

                if skey == "s1":
                    crossed_zero = (z_k <= z_exit_target) if is_short_y else (z_k >= -z_exit_target)
                    if crossed_zero:
                        pending_actions[pid] = {"type": "EXIT", "reason": "TARGET_Z0.00", "signal_z": z_k}
                    elif abs(z_k) >= z_sl_barrier:
                        pending_actions[pid] = {"type": "EXIT", "reason": "STOP_LOSS_Z3.50", "signal_z": z_k}

                elif skey == "s2":
                    if staged_tp_enabled and not pos["tp1_done"]:
                        if abs(z_k) <= z_tp2:
                            pending_actions[pid] = {"type": "EXIT", "reason": "TARGET_TP2_Z0.20", "signal_z": z_k}
                        elif abs(z_k) <= z_tp1:
                            pending_actions[pid] = {"type": "TP1_PARTIAL", "frac": tp1_alloc_frac, "signal_z": z_k}
                        elif abs(z_k) >= z_sl_barrier:
                            pending_actions[pid] = {"type": "EXIT", "reason": "STOP_LOSS_Z3.20", "signal_z": z_k}
                        elif held >= pos["max_hold"]:
                            pending_actions[pid] = {"type": "EXIT", "reason": "TIME_STOP_HL", "signal_z": z_k}
                    else:
                        if abs(z_k) <= z_tp2:
                            pending_actions[pid] = {"type": "EXIT", "reason": "TARGET_TP2_Z0.20", "signal_z": z_k}
                        elif move_be_on_tp1 and (_pair_ret_pct(pos, float(bar["close_y"]), float(bar["close_x"])) <= 0.0 or abs(z_k) >= z_hurdle):
                            pending_actions[pid] = {"type": "EXIT", "reason": "BE_STOP_AFTER_TP1", "signal_z": z_k}
                        elif abs(z_k) >= z_sl_barrier:
                            pending_actions[pid] = {"type": "EXIT", "reason": "STOP_LOSS_Z3.20", "signal_z": z_k}
                        elif held >= pos["max_hold"]:
                            pending_actions[pid] = {"type": "EXIT", "reason": "TIME_STOP_HL", "signal_z": z_k}

                elif skey == "s3":
                    overshoot_hit = (z_k <= z_overshoot) if is_short_y else (z_k >= -z_overshoot)
                    if abs(z_k) <= z_exit_target:
                        pos["runner_armed"] = True
                    if ratchet_enabled and abs(z_k) <= ratchet_arm_z:
                        pos["ratchet_armed"] = True

                    if overshoot_hit:
                        pending_actions[pid] = {"type": "EXIT", "reason": "OVERSHOOT_RUNNER_Z-0.20", "signal_z": z_k}
                    elif pos["runner_armed"] and abs(z_k) > z_exit_target:
                        pending_actions[pid] = {"type": "EXIT", "reason": "TARGET_Z0.05", "signal_z": z_k}
                    elif pos["ratchet_armed"] and abs(z_k) >= ratchet_stop_z:
                        pending_actions[pid] = {"type": "EXIT", "reason": "RATCHET_STOP_Z1.50", "signal_z": z_k}
                    elif abs(z_k) >= z_sl_barrier:
                        pending_actions[pid] = {"type": "EXIT", "reason": "STOP_LOSS_Z3.50", "signal_z": z_k}
                    elif held >= pos["max_hold"]:
                        pending_actions[pid] = {"type": "EXIT", "reason": "TIME_STOP_HL", "signal_z": z_k}

                else:  # s4
                    if abs(z_k) <= z_exit_target:
                        pending_actions[pid] = {"type": "EXIT", "reason": "TARGET_Z0.40", "signal_z": z_k}
                    elif abs(z_k) >= z_sl_barrier:
                        pending_actions[pid] = {"type": "EXIT", "reason": "STOP_LOSS_Z2.85", "signal_z": z_k}
                    elif held >= pos["max_hold"]:
                        pending_actions[pid] = {"type": "EXIT", "reason": "TIME_STOP_HL", "signal_z": z_k}

            # 3B. Entry signals per strategy version
            vix_frozen = bool(vix_enabled and vix_freeze and not np.isnan(vix_today) and vix_today >= vix_panic)
            if vix_frozen:
                vix_frozen_days += 1
            else:
                new_cands: List[Dict[str, Any]] = []
                for pid, bar in day_bars.items():
                    if pid in open_positions or pid in pending_actions:
                        continue
                    if float(bar.get("turn20_y") or 0.0) < MIN_TURNOVER_20D_INR or float(bar.get("turn20_x") or 0.0) < MIN_TURNOVER_20D_INR:
                        continue

                    z_val = float(bar["zscore"])
                    z_prev = float(bar["zscore_prev"])
                    abs_z = abs(z_val)
                    svol = float(bar.get("spread_vol_pct") or 3.5)

                    if skey == "s1":
                        if abs_z < z_entry_min or svol > max_svol:
                            continue
                        cap_mult = 1.0
                    elif skey == "s2":
                        peak3 = float(bar.get("zscore_abs_max3_prev") or 0.0)
                        same_sign = (z_val * z_prev) > 0.0
                        hooked = (peak3 >= z_hurdle) and (0.85 <= abs_z <= z_hook) and same_sign and (abs_z < abs(z_prev))
                        if not hooked:
                            continue
                        cap_mult = 1.0
                    elif skey == "s3":
                        if abs_z < z_entry_min or svol > max_svol:
                            continue
                        comp = float(bar.get("composite_score") or 70.0)
                        if comp >= float(conv.get("tier1_composite_score_min", 82.0)) and svol <= float(conv.get("tier1_spread_vol_max_pct", 4.5)):
                            cap_mult = float(conv.get("tier1_capital_multiplier", 1.45))
                        elif comp >= float(conv.get("tier2_composite_score_min", 70.0)):
                            cap_mult = float(conv.get("tier2_capital_multiplier", 1.00))
                        else:
                            cap_mult = float(conv.get("tier3_capital_multiplier", 0.60))
                    else:  # s4
                        if not (z_entry_min <= abs_z <= z_entry_max):
                            continue
                        if vel_confirm:
                            slope = abs(z_val - z_prev)
                            turning_back = (z_val > 0 and z_val < z_prev) or (z_val < 0 and z_val > z_prev)
                            if not (slope <= max_slope or turning_back):
                                continue
                        cap_mult = float(np.clip(target_svol / max(0.25, svol), min_cap_mult, max_cap_mult))
                        if vix_enabled and not np.isnan(vix_today) and vix_today >= vix_extreme:
                            vix_halved_signals += 1

                    if dt in blackout_by_pair.get(pid, set()):
                        earnings_blocked_signals += 1
                        continue

                    direction = "SHORT_Y_LONG_X" if z_val > 0 else "LONG_Y_SHORT_X"
                    dir_y, dir_x = (-1.0, 1.0) if z_val > 0 else (1.0, -1.0)
                    new_cands.append({
                        "pair_id": pid,
                        "direction": direction,
                        "dir_y": dir_y,
                        "dir_x": dir_x,
                        "z_val": z_val,
                        "abs_z": abs_z,
                        "beta": float(bar["beta"]),
                        "hl": float(bar["half_life_t"]),
                        "cap_mult": cap_mult,
                        "vix_val": vix_today,
                    })
                new_cands.sort(key=lambda r: r["abs_z"], reverse=True)
                pending_entries = new_cands

    # Mark-to-close any open position at final partition bar
    final_dt = eval_dates[-1]
    for pid, pos in list(open_positions.items()):
        bar = bars_by_date[final_dt].get(pid)
        ey = float(bar["close_y"]) if bar else pos["last_y"]
        ex = float(bar["close_x"]) if bar else pos["last_x"]
        ez = float(bar["zscore"]) if bar and pd.notna(bar.get("zscore")) else pos["entry_z"]
        raw_pair_pct = _pair_ret_pct(pos, ey, ex)
        net_leg2_pct = raw_pair_pct - cost_pct
        net_proceeds = pos["invested"] * (1.0 + net_leg2_pct / 100.0)
        gross_proceeds = pos["invested_gross"] * (1.0 + raw_pair_pct / 100.0)
        cash += net_proceeds
        gross_cash += gross_proceeds

        if pos.get("tp1_done"):
            f1 = pos["tp1_frac"]
            f2 = 1.0 - f1
            blended_gross = f1 * pos["tp1_gross_pct"] + f2 * raw_pair_pct
            blended_net = f1 * pos["tp1_net_pct"] + f2 * net_leg2_pct
            tot_net_eq = (pos["init_invested"] * (1.0 + blended_net / 100.0)) - pos["init_invested"]
            rsn_label = "TP1+PARTITION_END"
        else:
            blended_gross = raw_pair_pct
            blended_net = net_leg2_pct
            tot_net_eq = net_proceeds - pos["init_invested"]
            rsn_label = "PARTITION_END"

        exit_counts[rsn_label] = exit_counts.get(rsn_label, 0) + 1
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
            "beta": round(pos["beta"], 4),
            "entry_y": round(pos["entry_y"], 2),
            "exit_y": round(ey, 2),
            "entry_x": round(pos["entry_x"], 2),
            "exit_x": round(ex, 2),
            "capital_mult": round(pos["cap_mult"], 3),
            "vix_at_entry": round(pos["vix_entry"], 2) if pos["vix_entry"] is not None else None,
            "exit_reason": rsn_label,
            "gross_pnl_pct": round(blended_gross, 2),
            "net_pnl_pct": round(blended_net, 2),
            "net_pnl_eq": round(tot_net_eq, 4),
        })

    # Summary Metrics
    total_trades = len(closed_trades)
    net_pnls = [t["net_pnl_pct"] for t in closed_trades]
    gross_pnls = [t["gross_pnl_pct"] for t in closed_trades]
    eq_pnls = [t["net_pnl_eq"] for t in closed_trades]

    net_wins = sum(1 for x in net_pnls if x > 0.0)
    net_losses = total_trades - net_wins
    win_rate_pct = (net_wins / total_trades) * 100.0 if total_trades else 0.0
    gross_win_rate_pct = (sum(1 for x in gross_pnls if x > 0.0) / total_trades) * 100.0 if total_trades else 0.0

    pos_eq = sum(x for x in eq_pnls if x > 0.0)
    neg_eq = sum(abs(x) for x in eq_pnls if x < 0.0)
    pf = round(pos_eq / neg_eq, 2) if neg_eq > 1e-12 else (round(pos_eq, 2) if pos_eq > 0 else 0.0)
    g_pos = sum(x for x in gross_pnls if x > 0.0)
    g_neg = sum(abs(x) for x in gross_pnls if x < 0.0)
    gross_pf = round(g_pos / g_neg, 2) if g_neg > 1e-12 else 0.0

    net_ret_pct = ((cash - initial_capital) / initial_capital) * 100.0
    gross_ret_pct = ((gross_cash - initial_capital) / initial_capital) * 100.0
    avg_hold = float(np.mean([t["hold_days"] for t in closed_trades])) if closed_trades else 0.0

    exit_breakdown = {
        k: {"count": v, "pct": round((v / total_trades) * 100.0, 1) if total_trades else 0.0}
        for k, v in sorted(exit_counts.items(), key=lambda kv: kv[1], reverse=True)
    }

    lb_acc: Dict[str, Dict[str, Any]] = {}
    for t in closed_trades:
        pid = t["pair_id"]
        rec = lb_acc.setdefault(pid, {
            "pair_id": pid, "sector": t["sector"], "trades": 0, "wins": 0,
            "sum_net_pct": 0.0, "sum_hold": 0, "gains": 0.0, "losses": 0.0,
        })
        rec["trades"] += 1
        if t["net_pnl_pct"] > 0:
            rec["wins"] += 1
            rec["gains"] += t["net_pnl_pct"]
        else:
            rec["losses"] += abs(t["net_pnl_pct"])
        rec["sum_net_pct"] += t["net_pnl_pct"]
        rec["sum_hold"] += t["hold_days"]

    leaderboard = [
        {
            "pair_id": pid,
            "sector": r["sector"],
            "trades": r["trades"],
            "win_rate_pct": round((r["wins"] / r["trades"]) * 100.0, 2),
            "profit_factor": round(r["gains"] / r["losses"], 2) if r["losses"] > 1e-9 else round(r["gains"], 2),
            "cum_net_pnl_pct": round(r["sum_net_pct"], 2),
            "avg_net_pnl_pct": round(r["sum_net_pct"] / r["trades"], 2),
            "avg_hold_days": round(r["sum_hold"] / r["trades"], 1),
        }
        for pid, r in lb_acc.items()
    ]
    leaderboard.sort(key=lambda x: x["cum_net_pnl_pct"], reverse=True)

    bench = cfg.get("performance_benchmarks_expected", cfg.get("performance_targets_vs_strategy1", {}))
    summary = {
        "strategy_key": skey,
        "strategy_title": STRATEGY_METADATA[skey]["title"],
        "version": cfg.get("version", skey),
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
        "exit_breakdown": exit_breakdown,
        "benchmarks_vs_v4": {
            "target_win_rate_pct": float(bench.get("target_win_rate_pct", 58.0)),
            "passed_win_rate": bool(win_rate_pct >= float(bench.get("target_win_rate_pct", 58.0))),
            "target_profit_factor_min": float(bench.get("target_profit_factor_min", bench.get("target_profit_factor", 1.65))),
            "passed_profit_factor": bool(pf >= float(bench.get("target_profit_factor_min", bench.get("target_profit_factor", 1.65)))),
            "target_max_drawdown_pct_max": float(bench.get("target_max_drawdown_pct_max", 24.0)),
            "passed_max_drawdown": bool(max_net_dd <= float(bench.get("target_max_drawdown_pct_max", 24.0))),
        },
        "indian_adaptations": {
            "vix_source": "Yahoo ^INDIAVIX (cached)" if (vix_enabled and not vix_series.empty) else ("Disabled in config" if not vix_enabled else "Unavailable"),
            "vix_frozen_days": vix_frozen_days,
            "vix_halved_signals": vix_halved_signals,
            "dd_dampened_trades": dd_dampened_trades,
            "earnings_symbols_covered": earnings_symbols_with_dates if (pre_earn or post_earn) else 0,
            "earnings_blackout_blocked": earnings_blocked_signals,
            "earnings_note": (
                f"Applied on {earnings_symbols_with_dates}/{len(unique_syms)} symbols (pre={pre_earn}d, post={post_earn}d); older history gracefully skipped."
                if (pre_earn or post_earn) and earnings_symbols_with_dates > 0
                else ("No earnings blackout configured for this strategy." if not (pre_earn or post_earn) else "Historical earnings unavailable locally; gracefully skipped.")
            ),
        },
    }

    payload = {
        "status": "SUCCESS",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "strategy_key": skey,
        "strategy_name": cfg.get("strategy_name", STRATEGY_METADATA[skey]["title"]),
        "version": cfg.get("version", "1.0.0"),
        "summary": summary,
        "equity_curve": equity_curve,
        "leaderboard": leaderboard,
        "trades": closed_trades,
    }

    if save_artifacts:
        if skey == "s4":
            _write_json(STRATEGY_DATA_DIR / f"backtest_{h_key}.json", payload)
        _write_json(STRATEGY_DATA_DIR / skey / f"backtest_{h_key}.json", payload)

    return payload


def run_all_suite_backtests(refresh_earnings: bool = False) -> Dict[str, Any]:
    """Runs all 4 strategies (s1, s2, s3, s4) x 3 horizons (1y, 3y, 5y) sharing precomputed rolling OLS."""
    pairs_list = _read_json(VALIDATED_PAIRS_PATH, default=[]) or []
    if not pairs_list:
        raise FileNotFoundError(f"No validated pairs loaded from {VALIDATED_PAIRS_PATH}")
    syms = sorted({str(p["stock_y"]).upper() for p in pairs_list} | {str(p["stock_x"]).upper() for p in pairs_list})

    load_india_vix_series(refresh_online=True)
    load_earnings_calendar(syms, refresh_missing=refresh_earnings)
    precomp = _build_precomputed_universe(pairs_list, raw_dir=RAW_DATA_DIR, lookback_days=90, min_valid_bars=30)

    suite_summary: Dict[str, Any] = {
        "status": "SUCCESS",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "strategies": {},
    }
    v4_summary_horizons: Dict[str, Any] = {}

    for skey in ("s1", "s2", "s3", "s4"):
        h_map: Dict[str, Any] = {}
        for h in ("1y", "3y", "5y"):
            res = run_pair_strategy_backtest(strategy_key=skey, horizon=h, save_artifacts=True, precomputed=precomp)
            h_map[h] = res["summary"]
            if skey == "s4":
                v4_summary_horizons[h] = res["summary"]
        suite_summary["strategies"][skey] = {
            **STRATEGY_METADATA[skey],
            "horizons": h_map,
        }

    _write_json(SUITE_SUMMARY_PATH, suite_summary)
    _write_json(
        SUMMARY_PATH,
        {
            "status": "SUCCESS",
            "generated_at": suite_summary["generated_at"],
            "strategy_name": STRATEGY_METADATA["s4"]["title"],
            "version": "4.0.0",
            "horizons": v4_summary_horizons,
        },
    )
    return suite_summary


def get_pair_strategy_backtest(strategy_key: str, horizon: str) -> Dict[str, Any]:
    skey = str(strategy_key or "s4").strip().lower()
    h_key = str(horizon or "1y").strip().lower()
    if skey not in STRATEGY_METADATA or h_key not in HORIZON_TRADING_DAYS:
        return {}
    path = STRATEGY_DATA_DIR / skey / f"backtest_{h_key}.json"
    if not path.exists() and skey == "s4":
        path = STRATEGY_DATA_DIR / f"backtest_{h_key}.json"
    cached = _read_json(path, default=None)
    if cached and cached.get("status") == "SUCCESS":
        return cached
    return run_pair_strategy_backtest(strategy_key=skey, horizon=h_key, save_artifacts=True)


def get_pair_suite_bundle() -> Dict[str, Any]:
    """Loads full cached S1..S4 x 1Y/3Y/5Y data cleanly for UI routes."""
    bundle: Dict[str, Dict[str, Any]] = {}
    for skey in ("s1", "s2", "s3", "s4"):
        bundle[skey] = {
            "meta": STRATEGY_METADATA[skey],
            "horizons": {h: get_pair_strategy_backtest(skey, h) for h in ("1y", "3y", "5y")},
        }
    return bundle


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out = run_all_suite_backtests(refresh_earnings=False)
    for skey, sdata in out["strategies"].items():
        h1, h3, h5 = sdata["horizons"]["1y"], sdata["horizons"]["3y"], sdata["horizons"]["5y"]
        print(
            f"{skey.upper()} | "
            f"1Y: {h1['net_return_pct']:+.2f}% ({h1['total_trades']}tr, WR {h1['win_rate_pct']}%, PF {h1['profit_factor']}, DD -{h1['max_drawdown_pct']}%) | "
            f"3Y: {h3['net_return_pct']:+.2f}% ({h3['total_trades']}tr, WR {h3['win_rate_pct']}%, PF {h3['profit_factor']}, DD -{h3['max_drawdown_pct']}%) | "
            f"5Y: {h5['net_return_pct']:+.2f}% ({h5['total_trades']}tr, WR {h5['win_rate_pct']}%, PF {h5['profit_factor']}, DD -{h5['max_drawdown_pct']}%)"
        )
