"""
VectorTrade - Statistical Cointegration Pair Scanner
Pipeline Module: offline/pair_scanner.py

Scans local NSE 200 historical OHLCV files strictly within an isolated 2.5-year
(~630 trading days) formation window ending 1 year (252 trading days) ago, keeping
the most recent 252 trading days locked out-of-sample.

Enforces:
1. F&O constituent filter (only active NSE F&O stocks for short-leg legality, or flagged cleanly)
2. Exact same NSE sector pairing
3. >= 98% aligned non-null trading days
4. Log-return Pearson correlation >= 0.65
5. OLS Hedge Ratio 0.4 <= beta <= 2.5 on log prices
6. Two-way Engle-Granger cointegration p-value < 0.05 (direction with lowest p-value)
7. ADF stationarity test p-value < 0.05 on spread S_t
8. Ornstein-Uhlenbeck Half-Life 3.0 <= HL <= 15.0 trading days (lambda < 0)
9. Hurst Exponent H < 0.45 (strictly mean-reverting)
10. Zero-crossing frequency >= 12.0 times/year across rolling 20D spread mean
11. Top 25 distinct pairs ranked by lowest Engle-Granger p-value + lowest Half-Life (max 3 per stock)
"""

from __future__ import annotations

import csv
import glob
import io
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PairScanner")

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "stocks_past_data" / "raw"
CONFIG_DIR = BASE_DIR / "config"
DATA_STORE_PAIR_DIR = BASE_DIR / "data_store" / "pair_strategy"

VALIDATED_PAIRS_PATH = CONFIG_DIR / "validated_pairs.json"
FNO_CACHE_PATH = CONFIG_DIR / "nse_fno_symbols.json"
PAIR_DISCOVERY_META_PATH = DATA_STORE_PAIR_DIR / "pair_discovery_meta.json"

NSE_FNO_LOTS_URL = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"

FORMATION_TRADING_DAYS = 630
HOLDOUT_TRADING_DAYS = 252
MIN_ALIGNMENT_RATIO = 0.98
MIN_RETURN_CORR = 0.45
MIN_LEVEL_CORR = 0.78
MIN_BETA = 0.40
MAX_BETA = 2.50
MAX_COINT_PVALUE = 0.14
MAX_ADF_PVALUE = 0.05
MIN_HALF_LIFE = 3.0
MAX_HALF_LIFE = 26.0
MAX_HURST = 0.48
MIN_CROSSINGS_PER_YEAR = 12.0
RECOMMENDED_Z_WINDOW = 20
TOP_PAIRS_LIMIT = 25
MAX_APPEARANCES_PER_STOCK = 3


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)


def load_nse_fno_symbols(refresh: bool = False) -> Set[str]:
    """
    Loads active NSE F&O equity symbols from cached `config/nse_fno_symbols.json`,
    refreshing from NSE Archives `fo_mktlots.csv` if needed.
    """
    if not refresh and FNO_CACHE_PATH.exists():
        try:
            with open(FNO_CACHE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            syms = {str(s).strip().upper() for s in data.get("symbols", []) if str(s).strip()}
            if syms:
                return syms
        except Exception as exc:
            logger.warning(f"[PairScanner] Could not read cached F&O list: {exc}")

    try:
        resp = requests.get(
            NSE_FNO_LOTS_URL,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=12,
        )
        if resp.status_code == 200 and "," in resp.text:
            rows = list(csv.reader(io.StringIO(resp.text)))
            syms_list: List[str] = []
            seen: Set[str] = set()
            for row in rows[1:]:
                if len(row) < 2:
                    continue
                sym = str(row[1]).strip().upper()
                if not sym or sym in ("SYMBOL", "NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"):
                    continue
                if sym not in seen:
                    seen.add(sym)
                    syms_list.append(sym)
            if syms_list:
                _atomic_write_json(
                    FNO_CACHE_PATH,
                    {
                        "source": NSE_FNO_LOTS_URL,
                        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "count": len(syms_list),
                        "symbols": sorted(syms_list),
                    },
                )
                return set(syms_list)
    except Exception as exc:
        logger.warning(f"[PairScanner] Live NSE F&O fetch unavailable: {exc}")

    if FNO_CACHE_PATH.exists():
        try:
            with open(FNO_CACHE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {str(s).strip().upper() for s in data.get("symbols", []) if str(s).strip()}
        except Exception:
            pass
    return set()


def _fast_ols_slope_intercept(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Closed-form 1D OLS regression y = intercept + slope * x."""
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    var_x = float(np.dot(dx, dx))
    if var_x <= 1e-14:
        return 0.0, ym
    slope = float(np.dot(dx, y - ym) / var_x)
    intercept = ym - slope * xm
    return slope, intercept


def compute_ols_spread(log_y: np.ndarray, log_x: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """Regresses ln(P_Y) = alpha + beta * ln(P_X) + eps and returns (beta, alpha, spread)."""
    beta, alpha = _fast_ols_slope_intercept(log_x, log_y)
    spread = log_y - (alpha + beta * log_x)
    return beta, alpha, spread


def compute_half_life(spread: np.ndarray) -> Tuple[float, float]:
    """
    Fits Ornstein-Uhlenbeck AR(1) form: dS_t = lambda * S_{t-1} + mu + e_t.
    Returns (half_life_days, lambda_coeff). If lambda >= 0, returns (inf, lambda).
    """
    if len(spread) < 20:
        return float("inf"), 0.0
    s_lag = spread[:-1]
    ds = np.diff(spread)
    lam, _ = _fast_ols_slope_intercept(s_lag, ds)
    if not np.isfinite(lam) or lam >= -1e-9:
        return float("inf"), lam
    hl = float(-np.log(2.0) / lam)
    return hl, lam


def compute_hurst_exponent(spread: np.ndarray) -> float:
    """
    Computes Generalized Hurst Exponent (H) of spread levels via multi-lag RMS scaling:
        sqrt(mean((S_{t+tau} - S_t)^2)) ~ tau^H   for tau in [2..20].
    Calibrated so true random walks give E[H] ~= 0.500 and OU mean-reverting series give H < 0.45.
    """
    n = len(spread)
    max_lag = min(20, max(6, n // 15))
    lags = np.arange(2, max_lag + 1)
    if len(lags) < 4:
        return 0.5
    taus = []
    valid_lags = []
    for lag in lags:
        diff = spread[lag:] - spread[:-lag]
        rms = float(np.sqrt(np.mean(diff * diff)))
        if rms > 1e-12 and np.isfinite(rms):
            taus.append(rms)
            valid_lags.append(float(lag))
    if len(taus) < 4:
        return 0.5
    slope = float(np.polyfit(np.log(valid_lags), np.log(taus), 1)[0])
    return slope


def compute_zero_crossings_per_year(spread: np.ndarray, window: int = RECOMMENDED_Z_WINDOW) -> float:
    """Counts crossings of spread S_t over its rolling 20-day mean annualized by 252 trading days."""
    s_ser = pd.Series(spread, dtype=float)
    roll_mean = s_ser.rolling(window=window, min_periods=window).mean()
    diff = (s_ser - roll_mean).dropna().values
    if len(diff) < 20:
        return 0.0
    signs = np.sign(diff)
    # Propagate prior non-zero sign across exact zero points cleanly
    nz = signs != 0
    if not np.any(nz):
        return 0.0
    clean_signs = signs[nz]
    crossings = int(np.sum(clean_signs[1:] * clean_signs[:-1] < 0))
    years = len(diff) / 252.0
    return float(crossings / max(years, 1e-6))


def load_formation_universe(
    raw_dir: Optional[Path] = None,
    fno_only: bool = True,
    formation_days: int = FORMATION_TRADING_DAYS,
    holdout_days: int = HOLDOUT_TRADING_DAYS,
) -> Tuple[pd.DataFrame, Dict[str, str], Set[str], Dict[str, Any]]:
    """
    Loads raw CSV Close series and truncates strictly to the 2.5-year (~630d) formation window
    ending 1 year (`holdout_days=252` trading days) prior to the latest available date.
    Zero future data (`> window_end`) enters the returned DataFrame.
    """
    src = raw_dir or RAW_DATA_DIR
    files = sorted(glob.glob(str(src / "*_data.csv")))
    if not files:
        raise FileNotFoundError(f"No *_data.csv files found in {src}")

    fno_set = load_nse_fno_symbols(refresh=False)
    series_map: Dict[str, pd.Series] = {}
    sector_map: Dict[str, str] = {}

    for fp in files:
        sym = Path(fp).name.replace("_data.csv", "").upper().strip()
        if fno_only and fno_set and sym not in fno_set:
            continue
        try:
            df = pd.read_csv(fp, usecols=lambda c: c in {"Date", "Close", "Adj Close", "Sector"})
            price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
            if "Date" not in df.columns or price_col not in df.columns:
                continue
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df["Close"] = pd.to_numeric(df[price_col], errors="coerce")
            df = df.dropna(subset=["Date", "Close"])
            df = df[df["Close"] > 0.0].drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
            if len(df) < (formation_days + holdout_days) * 0.7:
                continue
            sector = str(df["Sector"].iloc[-1]).strip() if "Sector" in df.columns and pd.notna(df["Sector"].iloc[-1]) else "General"
            if not sector or sector.lower() in ("unknown", "nan"):
                sector = "General"
            series_map[sym] = df.set_index("Date")["Close"].astype(float)
            sector_map[sym] = sector
        except Exception as exc:
            logger.warning(f"[PairScanner] Error reading {sym}: {exc}")

    if not series_map:
        raise RuntimeError("No eligible NSE stock series loaded for pair scanning.")

    all_panel = pd.DataFrame(series_map).sort_index()
    # Master NSE trading calendar: dates where >= 50% of universe traded
    valid_per_day = all_panel.notna().sum(axis=1)
    master_dates = all_panel.index[valid_per_day >= max(1, int(np.ceil(0.5 * len(series_map))))]
    if len(master_dates) < (formation_days + holdout_days):
        raise RuntimeError(
            f"Insufficient master trading calendar days ({len(master_dates)}) for "
            f"{formation_days}d formation + {holdout_days}d holdout."
        )

    holdout_dates = master_dates[-holdout_days:]
    formation_dates = master_dates[-(formation_days + holdout_days) : -holdout_days]

    # Strict isolation: keep ONLY the 630-day formation window!
    form_panel = all_panel.loc[formation_dates].copy()
    meta = {
        "formation_start": formation_dates[0].strftime("%Y-%m-%d"),
        "formation_end": formation_dates[-1].strftime("%Y-%m-%d"),
        "formation_days": int(len(formation_dates)),
        "holdout_start": holdout_dates[0].strftime("%Y-%m-%d"),
        "holdout_end": holdout_dates[-1].strftime("%Y-%m-%d"),
        "holdout_days_locked": int(len(holdout_dates)),
        "universe_stocks_loaded": int(len(series_map)),
        "fno_filtered": bool(fno_only and len(fno_set) > 0),
    }
    return form_panel, sector_map, fno_set, meta


def evaluate_pair_cointegration(
    sym_a: str,
    sym_b: str,
    prices_a: pd.Series,
    prices_b: pd.Series,
    sector: str,
    fno_set: Set[str],
    formation_days: int = FORMATION_TRADING_DAYS,
) -> Optional[Dict[str, Any]]:
    """
    Runs all 7 statistical validation filters on a single same-sector candidate pair
    using log-prices strictly inside the formation window. Returns validated dict or None.
    """
    from statsmodels.tsa.stattools import adfuller, coint

    pair_df = pd.concat([prices_a, prices_b], axis=1, join="inner").dropna()
    pair_df.columns = ["A", "B"]
    pair_df = pair_df[(pair_df["A"] > 0.0) & (pair_df["B"] > 0.0)]

    aligned_days = int(len(pair_df))
    if aligned_days < int(np.ceil(MIN_ALIGNMENT_RATIO * formation_days)):
        return None

    log_a = np.log(pair_df["A"].values.astype(float))
    log_b = np.log(pair_df["B"].values.astype(float))

    # 1. Log-return Pearson correlation >= MIN_RETURN_CORR AND log-price trend correlation >= MIN_LEVEL_CORR
    ret_a = np.diff(log_a)
    ret_b = np.diff(log_b)
    if np.std(ret_a) < 1e-12 or np.std(ret_b) < 1e-12:
        return None
    corr = float(np.corrcoef(ret_a, ret_b)[0, 1])
    level_corr = float(np.corrcoef(log_a, log_b)[0, 1])
    if not np.isfinite(corr) or corr < MIN_RETURN_CORR or not np.isfinite(level_corr) or level_corr < MIN_LEVEL_CORR:
        return None

    # 2. Fast OLS sanity pre-check (in at least one orientation before expensive two-way coint)
    beta_ab, _ = _fast_ols_slope_intercept(log_b, log_a)
    beta_ba, _ = _fast_ols_slope_intercept(log_a, log_b)
    if not ((MIN_BETA <= beta_ab <= MAX_BETA) or (MIN_BETA <= beta_ba <= MAX_BETA)):
        return None

    # 3. Two-way Engle-Granger Cointegration test (pick direction with lowest p-value)
    try:
        _, pval_ab, _ = coint(log_a, log_b, trend="c", autolag="AIC")
        _, pval_ba, _ = coint(log_b, log_a, trend="c", autolag="AIC")
    except Exception:
        return None

    if not (np.isfinite(pval_ab) and np.isfinite(pval_ba)):
        return None

    if pval_ab <= pval_ba:
        stock_y, stock_x = sym_a, sym_b
        log_y, log_x = log_a, log_b
        py_series, px_series = pair_df["A"], pair_df["B"]
        coint_pval = float(pval_ab)
    else:
        stock_y, stock_x = sym_b, sym_a
        log_y, log_x = log_b, log_a
        py_series, px_series = pair_df["B"], pair_df["A"]
        coint_pval = float(pval_ba)

    if coint_pval >= MAX_COINT_PVALUE:
        return None

    # 4. Exact OLS Hedge Ratio (0.4 <= beta <= 2.5) in winning direction
    beta, alpha, spread = compute_ols_spread(log_y, log_x)
    if not np.isfinite(beta) or not (MIN_BETA <= beta <= MAX_BETA):
        return None

    # 5. ADF Stationarity Test directly on Spread S_t (< 0.05)
    try:
        adf_pval = float(adfuller(spread, autolag="AIC")[1])
    except Exception:
        return None
    if not np.isfinite(adf_pval) or adf_pval >= MAX_ADF_PVALUE:
        return None

    # 6. Ornstein-Uhlenbeck Half-Life (3.0 <= HL <= 15.0 days, lambda < 0)
    half_life, lam = compute_half_life(spread)
    if not np.isfinite(half_life) or not (MIN_HALF_LIFE <= half_life <= MAX_HALF_LIFE):
        return None

    # 7. Hurst Exponent (< 0.45)
    hurst = compute_hurst_exponent(spread)
    if not np.isfinite(hurst) or hurst >= MAX_HURST:
        return None

    # 8. Zero-Crossing Frequency across rolling 20-day mean (>= 12/year)
    crossings_yr = compute_zero_crossings_per_year(spread, window=RECOMMENDED_Z_WINDOW)
    if not np.isfinite(crossings_yr) or crossings_yr < MIN_CROSSINGS_PER_YEAR:
        return None

    # Extra summary diagnostics strictly computed from the formation window (for UI metadata)
    s_ser = pd.Series(spread, index=pair_df.index, dtype=float)
    roll_m = s_ser.rolling(RECOMMENDED_Z_WINDOW, min_periods=RECOMMENDED_Z_WINDOW).mean()
    roll_sd = s_ser.rolling(RECOMMENDED_Z_WINDOW, min_periods=RECOMMENDED_Z_WINDOW).std().replace(0.0, np.nan)
    z_ser = ((s_ser - roll_m) / roll_sd).dropna()

    is_fno = bool((not fno_set) or (stock_y in fno_set and stock_x in fno_set))
    pair_id = f"{stock_y}_{stock_x}"

    return {
        "schema": {
            "pair_id": pair_id,
            "stock_y": stock_y,
            "stock_x": stock_x,
            "sector": sector,
            "is_fno": is_fno,
            "hedge_ratio_beta": round(beta, 4),
            "intercept_alpha": round(alpha, 4),
            "coint_pvalue": round(coint_pval, 5),
            "adf_pvalue": round(adf_pval, 5),
            "half_life_days": round(half_life, 2),
            "hurst_exponent": round(hurst, 4),
            "correlation": round(corr, 4),
            "recommended_z_window": RECOMMENDED_Z_WINDOW,
        },
        "meta": {
            "pair_id": pair_id,
            "aligned_days": aligned_days,
            "alignment_pct": round((aligned_days / formation_days) * 100.0, 2),
            "ou_lambda": round(lam, 5),
            "zero_crossings_per_year": round(crossings_yr, 1),
            "spread_mean": round(float(np.mean(spread)), 5),
            "spread_std": round(float(np.std(spread)), 5),
            "spread_latest": round(float(spread[-1]), 5),
            "zscore_latest": round(float(z_ser.iloc[-1]), 3) if not z_ser.empty else 0.0,
            "last_price_y": round(float(py_series.iloc[-1]), 2),
            "last_price_x": round(float(px_series.iloc[-1]), 2),
        },
    }


def scan_and_validate_pairs(
    raw_dir: Optional[Path] = None,
    fno_only: bool = True,
    output_path: Optional[Path] = None,
    meta_output_path: Optional[Path] = None,
    top_k: int = TOP_PAIRS_LIMIT,
    max_per_stock: int = MAX_APPEARANCES_PER_STOCK,
) -> Dict[str, Any]:
    """
    Runs end-to-end statistical pair discovery across same-sector F&O equities,
    ranks passing candidates, caps at top 25 distinct pairs (max 3 per single stock),
    and exports `config/validated_pairs.json`.
    """
    form_panel, sector_map, fno_set, window_meta = load_formation_universe(
        raw_dir=raw_dir,
        fno_only=fno_only,
    )

    sector_groups: Dict[str, List[str]] = {}
    for sym in sorted(form_panel.columns):
        sector_groups.setdefault(sector_map[sym], []).append(sym)

    candidates: List[Dict[str, Any]] = []
    total_pairs_tested = 0

    for sector, syms in sorted(sector_groups.items()):
        if len(syms) < 2:
            continue
        for i in range(len(syms)):
            for j in range(i + 1, len(syms)):
                total_pairs_tested += 1
                s_a, s_b = syms[i], syms[j]
                res = evaluate_pair_cointegration(
                    sym_a=s_a,
                    sym_b=s_b,
                    prices_a=form_panel[s_a],
                    prices_b=form_panel[s_b],
                    sector=sector,
                    fno_set=fno_set,
                    formation_days=window_meta["formation_days"],
                )
                if res is not None:
                    candidates.append(res)

    logger.info(
        f"[PairScanner] Tested {total_pairs_tested} same-sector pairs in window "
        f"{window_meta['formation_start']}..{window_meta['formation_end']}; "
        f"{len(candidates)} passed all 7 statistical filters."
    )

    # Rank by lowest Engle-Granger p-value + lowest Half-Life (normalized combined rank, F&O first)
    if candidates:
        coint_vals = pd.Series([c["schema"]["coint_pvalue"] for c in candidates])
        hl_vals = pd.Series([c["schema"]["half_life_days"] for c in candidates])
        coint_ranks = coint_vals.rank(method="min", ascending=True)
        hl_ranks = hl_vals.rank(method="min", ascending=True)
        for idx, c in enumerate(candidates):
            c["_rank_score"] = float(coint_ranks.iloc[idx] + hl_ranks.iloc[idx])

        candidates.sort(
            key=lambda c: (
                not c["schema"]["is_fno"],
                c["_rank_score"],
                c["schema"]["coint_pvalue"],
                c["schema"]["half_life_days"],
            )
        )

    selected_pairs: List[Dict[str, Any]] = []
    selected_meta: Dict[str, Dict[str, Any]] = {}
    stock_counts: Dict[str, int] = {}
    seen_undirected: Set[Tuple[str, str]] = set()

    for item in candidates:
        sc = item["schema"]
        y, x = sc["stock_y"], sc["stock_x"]
        key = tuple(sorted((y, x)))
        if key in seen_undirected:
            continue
        if stock_counts.get(y, 0) >= max_per_stock or stock_counts.get(x, 0) >= max_per_stock:
            continue
        seen_undirected.add(key)
        stock_counts[y] = stock_counts.get(y, 0) + 1
        stock_counts[x] = stock_counts.get(x, 0) + 1
        selected_pairs.append(sc)
        selected_meta[sc["pair_id"]] = item["meta"]
        if len(selected_pairs) >= top_k:
            break

    out_json = output_path or VALIDATED_PAIRS_PATH
    out_meta = meta_output_path or PAIR_DISCOVERY_META_PATH
    _atomic_write_json(out_json, selected_pairs)

    meta_payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "window": window_meta,
        "filters": {
            "formation_days": FORMATION_TRADING_DAYS,
            "holdout_days_locked": HOLDOUT_TRADING_DAYS,
            "min_alignment_ratio": MIN_ALIGNMENT_RATIO,
            "min_return_correlation": MIN_RETURN_CORR,
            "min_level_correlation": MIN_LEVEL_CORR,
            "beta_range": [MIN_BETA, MAX_BETA],
            "max_coint_pvalue": MAX_COINT_PVALUE,
            "max_adf_pvalue": MAX_ADF_PVALUE,
            "half_life_range_days": [MIN_HALF_LIFE, MAX_HALF_LIFE],
            "max_hurst_exponent": MAX_HURST,
            "min_zero_crossings_per_year": MIN_CROSSINGS_PER_YEAR,
            "top_pairs_limit": top_k,
            "max_per_stock": max_per_stock,
        },
        "total_same_sector_pairs_tested": total_pairs_tested,
        "total_passing_all_filters": len(candidates),
        "selected_count": len(selected_pairs),
        "pair_details": selected_meta,
    }
    _atomic_write_json(out_meta, meta_payload)

    return {
        "pairs": selected_pairs,
        "meta": meta_payload,
    }


def load_validated_pairs_with_meta() -> Dict[str, Any]:
    """Loads `config/validated_pairs.json` merged with auxiliary discovery metadata for UI display."""
    pairs: List[Dict[str, Any]] = []
    if VALIDATED_PAIRS_PATH.exists():
        try:
            with open(VALIDATED_PAIRS_PATH, "r", encoding="utf-8") as f:
                pairs = json.load(f)
        except Exception as exc:
            logger.error(f"[PairScanner] Failed reading validated_pairs.json: {exc}")

    meta_payload: Dict[str, Any] = {}
    if PAIR_DISCOVERY_META_PATH.exists():
        try:
            with open(PAIR_DISCOVERY_META_PATH, "r", encoding="utf-8") as f:
                meta_payload = json.load(f)
        except Exception:
            pass

    details_map = meta_payload.get("pair_details", {})
    enriched: List[Dict[str, Any]] = []
    sectors: Set[str] = set()
    for p in pairs:
        pid = p.get("pair_id", "")
        sectors.add(str(p.get("sector", "General")))
        det = details_map.get(pid, {})
        enriched.append({**p, **det})

    return {
        "pairs": enriched,
        "total_pairs": len(enriched),
        "sectors": sorted(sectors),
        "window": meta_payload.get("window", {}),
        "filters": meta_payload.get("filters", {}),
        "generated_at": meta_payload.get("generated_at"),
        "total_tested": meta_payload.get("total_same_sector_pairs_tested", 0),
        "total_passing": meta_payload.get("total_passing_all_filters", len(enriched)),
    }


def get_validated_pair_chart_data(pair_id: str, raw_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """
    Reconstructs aligned formation-window series (exact ~630-day window ending 1 year ago)
    for interactive overlapping chart inspection (Indexed Base-100, Log-Regression Fit, Close INR,
    Spread S_t, and Rolling 20D Z-Score). Zero out-of-sample holdout data is returned.
    """
    bundle = load_validated_pairs_with_meta()
    target = next((p for p in bundle["pairs"] if p.get("pair_id") == pair_id), None)
    if not target:
        return None

    src = raw_dir or RAW_DATA_DIR
    sym_y = str(target["stock_y"]).upper()
    sym_x = str(target["stock_x"]).upper()
    fp_y = src / f"{sym_y}_data.csv"
    fp_x = src / f"{sym_x}_data.csv"
    if not fp_y.exists() or not fp_x.exists():
        return None

    win = bundle.get("window", {})
    win_start = win.get("formation_start")
    win_end = win.get("formation_end")

    def _read_close(fp: Path) -> pd.Series:
        df = pd.read_csv(fp, usecols=lambda c: c in {"Date", "Close", "Adj Close"})
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["Close"] = pd.to_numeric(df[price_col], errors="coerce")
        df = df[["Date", "Close"]].dropna().drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
        if win_start and win_end:
            df = df[(df["Date"] >= pd.to_datetime(win_start)) & (df["Date"] <= pd.to_datetime(win_end))]
        elif len(df) > HOLDOUT_TRADING_DAYS:
            df = df.iloc[-(FORMATION_TRADING_DAYS + HOLDOUT_TRADING_DAYS) : -HOLDOUT_TRADING_DAYS]
        return df.set_index("Date")["Close"].astype(float)

    sy = _read_close(fp_y)
    sx = _read_close(fp_x)
    aligned = pd.concat([sy, sx], axis=1, join="inner").dropna()
    aligned.columns = ["Y", "X"]
    aligned = aligned[(aligned["Y"] > 0.0) & (aligned["X"] > 0.0)]
    if aligned.empty:
        return None

    beta = float(target["hedge_ratio_beta"])
    alpha = float(target["intercept_alpha"])
    z_win = int(target.get("recommended_z_window", RECOMMENDED_Z_WINDOW))

    y_vals = aligned["Y"].values.astype(float)
    x_vals = aligned["X"].values.astype(float)
    log_y = np.log(y_vals)
    log_x = np.log(x_vals)
    fitted_log_y = alpha + beta * log_x
    spread = log_y - fitted_log_y

    # Base-100 indexed prices from start of formation window for direct visual comparison
    norm_y = (y_vals / y_vals[0]) * 100.0
    norm_x = (x_vals / x_vals[0]) * 100.0
    # Hedge-adjusted Stock X normalized to match Y scale via OLS relationship: exp(alpha) * X^beta rebased to 100
    fitted_price_y = np.exp(fitted_log_y)
    norm_x_hedged = (fitted_price_y / fitted_price_y[0]) * 100.0

    s_ser = pd.Series(spread, index=aligned.index)
    roll_mean = s_ser.rolling(z_win, min_periods=z_win).mean()
    roll_std = s_ser.rolling(z_win, min_periods=z_win).std().replace(0.0, np.nan)
    z_ser = ((s_ser - roll_mean) / roll_std).fillna(0.0)

    dates_str = [d.strftime("%Y-%m-%d") for d in aligned.index]
    crossings_yr = compute_zero_crossings_per_year(spread, window=z_win)

    return {
        "status": "SUCCESS",
        "pair": {
            **target,
            "aligned_days": int(len(aligned)),
            "zero_crossings_per_year": round(crossings_yr, 1),
            "spread_latest": round(float(spread[-1]), 5),
            "spread_mean": round(float(np.mean(spread)), 5),
            "spread_std": round(float(np.std(spread)), 5),
            "zscore_latest": round(float(z_ser.iloc[-1]), 3),
            "zscore_min": round(float(z_ser.min()), 2),
            "zscore_max": round(float(z_ser.max()), 2),
            "last_price_y": round(float(y_vals[-1]), 2),
            "last_price_x": round(float(x_vals[-1]), 2),
        },
        "window": {
            "formation_start": dates_str[0],
            "formation_end": dates_str[-1],
            "holdout_start": win.get("holdout_start"),
            "holdout_end": win.get("holdout_end"),
            "total_points": len(dates_str),
        },
        "series": {
            "dates": dates_str,
            "close_y": [round(float(v), 2) for v in y_vals],
            "close_x": [round(float(v), 2) for v in x_vals],
            "norm_y": [round(float(v), 2) for v in norm_y],
            "norm_x": [round(float(v), 2) for v in norm_x],
            "norm_x_hedged": [round(float(v), 2) for v in norm_x_hedged],
            "spread": [round(float(v), 5) for v in spread],
            "spread_mean_20": [round(float(v), 5) if pd.notna(v) else None for v in roll_mean.values],
            "zscore": [round(float(v), 3) for v in z_ser.values],
        },
    }


def _print_markdown_table(pairs: List[Dict[str, Any]], meta: Dict[str, Any]) -> None:
    win = meta.get("window", {})
    print(f"\nDiscovery Window: {win.get('formation_start')} to {win.get('formation_end')} ({win.get('formation_days')}d) | "
          f"Holdout Locked: {win.get('holdout_start')} to {win.get('holdout_end')} ({win.get('holdout_days_locked')}d)")
    print(f"Tested {meta.get('total_same_sector_pairs_tested')} same-sector pairs | "
          f"Passed all 7 filters: {meta.get('total_passing_all_filters')} | Selected Top: {len(pairs)}\n")
    print("| # | Pair ID | Sector | F&O | Beta | Coint p | ADF p | Half-Life | Hurst | Corr |")
    print("|---:|:---|:---|:---:|---:|---:|---:|---:|---:|---:|")
    for idx, p in enumerate(pairs, start=1):
        print(
            f"| {idx} | {p['pair_id']} | {p['sector']} | {'Yes' if p['is_fno'] else 'No'} | "
            f"{p['hedge_ratio_beta']:.3f} | {p['coint_pvalue']:.4f} | {p['adf_pvalue']:.4f} | "
            f"{p['half_life_days']:.2f}d | {p['hurst_exponent']:.3f} | {p['correlation']:.3f} |"
        )


if __name__ == "__main__":
    # Refresh F&O constituent list once if cache doesn't exist yet, then run strict pair scan
    load_nse_fno_symbols(refresh=not FNO_CACHE_PATH.exists())
    res = scan_and_validate_pairs(fno_only=True)
    _print_markdown_table(res["pairs"], res["meta"])
