"""
IV-Surf LightGBM Classifier Training
=====================================
Trains a binary classifier: long (1) vs flat/short (0) for MES intraday.

Entry: 10:00 AM ET, Exit: 3:55 PM ET.
Label: MES return from 10:00 → 15:55 positive = 1, else 0.

Features: same 34 features as compute_live_features() in live_trader.py.
Options IV features computed from cached Polygon 0DTE chains where available,
zeroed otherwise. UVXY uses causal morning return (9:30→9:59).

Uses time-series split CV (NO shuffled CV).
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ET = ZoneInfo("US/Eastern")
DATA_DIR = Path(os.environ.get("IV_SURF_DATA_DIR",
                str(Path(__file__).resolve().parent / "data")))
MES_CSV = DATA_DIR / "mes" / "mes_1m.csv"
SPY_1M = DATA_DIR / "polygon_cache" / "SPY_1m.parquet"
OPTION_CACHE_DIR = DATA_DIR / "option_chain_cache"
OUTPUT_PATH = Path(__file__).resolve().parent / "iv_surf_model.pkl"

FEATURE_COLS = [
    "gap_pct", "gap_abs", "gap_dir",
    "prev_day_ret", "prev_day_abs_ret", "prev_day_range",
    "rvol_5d", "rvol_10d", "rvol_20d", "vol_of_vol_10d",
    "dow", "is_friday", "is_monday",
    "first_nm_ret", "first_nm_abs_ret", "vwap_dev", "or_range",
    "first_nm_vol", "vol_acceleration", "intraday_efficiency",
    "uvxy_ret", "uvxy_abs_ret",
    "atm_call_iv", "atm_put_iv", "iv_skew",
    "pc_ratio", "total_opt_vol",
    "iv_surface_level", "iv_smile_slope", "iv_smile_curvature",
    "iv_range", "iv_wing_asymmetry", "net_gamma_proxy",
    "iv_velocity",
]

PRED_TIME = time(10, 0)   # 10:00 AM ET
PRED_TIME_MIN = 600       # minutes from midnight
CLOSE_TIME = time(15, 55)  # 3:55 PM ET

OPTIONS_FEATURE_KEYS = [
    "atm_call_iv", "atm_put_iv", "iv_skew", "pc_ratio", "total_opt_vol",
    "iv_surface_level", "iv_smile_slope", "iv_smile_curvature",
    "iv_range", "iv_wing_asymmetry", "net_gamma_proxy", "iv_velocity",
]


# ─── Load MES data ──────────────────────────────────────────────────────────

def load_mes_1m() -> pd.DataFrame:
    """Load MES 1m bars, pick front-month contract per bar, convert to ET."""
    print("[1/7] Loading MES 1m data...")
    df = pd.read_csv(MES_CSV, parse_dates=["ts_event"])
    df["ts"] = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert(ET)
    df = df.sort_values(["ts", "volume"], ascending=[True, False])
    df = df.drop_duplicates(subset="ts", keep="first")
    df["date"] = df["ts"].dt.date
    df["t"] = df["ts"].dt.time
    print(f"    {len(df):,} bars, {df['date'].nunique()} days")
    return df


def get_mes_labels(mes: pd.DataFrame) -> pd.DataFrame:
    """For each trading day, get MES price at 10:00 and 15:55, compute label."""
    print("[2/7] Computing MES labels (10:00 → 15:55 direction)...")
    records = []
    for d, grp in mes.groupby("date"):
        after_pred = grp[grp["t"] >= PRED_TIME]
        if after_pred.empty:
            continue
        entry_bar = after_pred.iloc[0]
        entry_price = entry_bar["open"]

        before_close = grp[grp["t"] <= CLOSE_TIME]
        if before_close.empty:
            continue
        exit_bar = before_close.iloc[-1]
        exit_price = exit_bar["close"]

        ret = (exit_price - entry_price) / entry_price
        records.append({
            "date": d,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "ret": ret,
            "label": 1 if ret > 0 else 0,
        })

    labels = pd.DataFrame(records)
    n_pos = (labels["label"] == 1).sum()
    print(f"    {len(labels)} trading days, {n_pos} up ({n_pos/len(labels)*100:.1f}%), "
          f"{len(labels)-n_pos} down ({(len(labels)-n_pos)/len(labels)*100:.1f}%)")
    return labels


# ─── Load SPY data ──────────────────────────────────────────────────────────

def load_spy_1m() -> pd.DataFrame:
    """Load SPY 1m bars from parquet."""
    print("[3/7] Loading SPY 1m data...")
    df = pd.read_parquet(SPY_1M)
    df["ts"] = pd.to_datetime(df["timestamp"])
    if df["ts"].dt.tz is None:
        df["ts"] = df["ts"].dt.tz_localize(ET)
    else:
        df["ts"] = df["ts"].dt.tz_convert(ET)
    df = df.rename(columns={"open": "o", "high": "h", "low": "l", "close": "c", "volume": "vol"})
    df["date"] = df["ts"].dt.date
    df["t"] = df["ts"].dt.time
    df = df[(df["t"] >= time(9, 30)) & (df["t"] < time(16, 0))].copy()
    print(f"    {len(df):,} bars, {df['date'].nunique()} days")
    return df


def load_uvxy_daily() -> pd.DataFrame:
    """
    Load UVXY 1m bars from Polygon cache, compute causal morning return
    (9:30 open → 9:59 close) — exactly what live_trader.py uses.
    """
    import time as tm
    import requests

    cache_path = DATA_DIR / "polygon_cache" / "UVXY_1m_morning.parquet"

    if cache_path.exists():
        print("    Loading cached UVXY morning returns...")
        df = pd.read_parquet(cache_path)
        print(f"    {len(df)} days of UVXY morning returns")
        return df

    print("    Fetching UVXY 1m from Polygon (will cache)...")
    api_key = os.environ.get("POLYGON_API_KEY",
                              os.environ.get("POLYGON_API_KEY", ""))
    if not api_key:
        print("    WARNING: No Polygon API key — falling back to zeros for UVXY")
        return pd.DataFrame()

    all_bars = []
    start = datetime(2022, 1, 1)
    end = datetime(2026, 3, 1)
    current = start
    while current < end:
        month_end = (current.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        if month_end > end:
            month_end = end
        ds = current.strftime("%Y-%m-%d")
        de = month_end.strftime("%Y-%m-%d")

        for attempt in range(3):
            try:
                r = requests.get(
                    f"https://api.polygon.io/v2/aggs/ticker/UVXY/range/1/minute/{ds}/{de}",
                    params={"adjusted": "true", "sort": "asc", "limit": 50000,
                            "apiKey": api_key},
                    timeout=30,
                )
                if r.status_code == 429:
                    tm.sleep(12)
                    continue
                data = r.json()
                results = data.get("results", [])
                if results:
                    chunk = pd.DataFrame(results)
                    chunk["ts"] = pd.to_datetime(chunk["t"], unit="ms") \
                        .dt.tz_localize("UTC").dt.tz_convert(ET)
                    all_bars.append(chunk)
                break
            except Exception:
                if attempt < 2:
                    tm.sleep(2 ** (attempt + 1))

        current = month_end + timedelta(days=1)
        tm.sleep(0.15)

    if not all_bars:
        return pd.DataFrame()

    uvxy_1m = pd.concat(all_bars, ignore_index=True)
    uvxy_1m = uvxy_1m.rename(columns={"o": "open", "c": "close", "h": "high",
                                       "l": "low", "v": "vol"})
    uvxy_1m["date"] = uvxy_1m["ts"].dt.date
    uvxy_1m["t"] = uvxy_1m["ts"].dt.time

    morning = uvxy_1m[(uvxy_1m["t"] >= time(9, 30)) & (uvxy_1m["t"] < PRED_TIME)].copy()

    records = []
    for d, grp in morning.groupby("date"):
        if len(grp) == 0:
            continue
        grp = grp.sort_values("ts")
        open_price = grp.iloc[0]["open"]
        close_price = grp.iloc[-1]["close"]
        ret = (close_price - open_price) / open_price if open_price > 0 else 0
        records.append({"date": d, "uvxy_daily_ret": ret})

    result = pd.DataFrame(records)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(cache_path, index=False)
    print(f"    Cached {len(result)} days of UVXY morning returns to {cache_path}")
    return result


# ─── Options chain cache ────────────────────────────────────────────────────

def load_options_cache() -> dict:
    """
    Load all cached options chain parquets into a dict[date_str → DataFrame].
    Each DataFrame has columns: ts_str, o, h, l, c, vol, strike, cp.
    """
    print("[4/7] Loading options chain cache...")
    chains = {}
    if not OPTION_CACHE_DIR.exists():
        print("    No options cache directory found")
        return chains

    files = sorted(OPTION_CACHE_DIR.glob("*.parquet"))
    n_loaded = 0
    for f in files:
        try:
            df = pd.read_parquet(f)
            if df.empty:
                continue
            # Reconstruct ts from ts_str
            if "ts_str" in df.columns:
                df["ts"] = pd.to_datetime(df["ts_str"]).dt.tz_convert(ET)
            chains[f.stem] = df  # f.stem = "2024-03-25"
            n_loaded += 1
        except Exception:
            continue

    print(f"    {n_loaded} days with options data "
          f"({min(chains.keys()) if chains else '?'} → {max(chains.keys()) if chains else '?'})")
    return chains


# ─── IV surface feature computation (copied from live_trader.py) ────────────

def compute_options_features(chain: pd.DataFrame, spot: float) -> dict:
    """
    Compute IV surface features from options chain.
    Exact copy of _compute_options_features from live_trader.py,
    adapted for historical chain data.
    """
    features = {}

    # Filter chain to bars before prediction time (10:00 AM)
    if "ts" in chain.columns:
        mask = chain["ts"].dt.time < PRED_TIME
        recent = chain[mask]
    else:
        recent = chain

    if recent.empty:
        return {k: 0 for k in OPTIONS_FEATURE_KEYS}

    # Get last price for each strike/cp
    last_prices = recent.groupby(["strike", "cp"]).last().reset_index()

    # ATM IV (strikes within ±3 of spot)
    atm_range = 3
    atm_mask = abs(last_prices["strike"] - spot) <= atm_range

    calls = last_prices[(last_prices["cp"] == "C") & atm_mask]
    puts = last_prices[(last_prices["cp"] == "P") & atm_mask]

    # Brenner-Subrahmanyam IV approximation
    hours_to_close = (960 - PRED_TIME_MIN) / 60.0
    T = max(hours_to_close / (252 * 6.5), 1e-6)

    def _approx_iv(price, strike, spot_price, cp):
        if price <= 0.01:
            return 0
        intrinsic = max(0, spot_price - strike) if cp == "C" else max(0, strike - spot_price)
        time_val = max(price - intrinsic, 0.01)
        return time_val * np.sqrt(2 * np.pi / T) / spot_price

    if len(calls) > 0:
        ivs = [_approx_iv(r["c"], r["strike"], spot, "C") for _, r in calls.iterrows()]
        features["atm_call_iv"] = float(np.median([iv for iv in ivs if iv > 0]) if any(iv > 0 for iv in ivs) else 0)
    else:
        features["atm_call_iv"] = 0

    if len(puts) > 0:
        ivs = [_approx_iv(r["c"], r["strike"], spot, "P") for _, r in puts.iterrows()]
        features["atm_put_iv"] = float(np.median([iv for iv in ivs if iv > 0]) if any(iv > 0 for iv in ivs) else 0)
    else:
        features["atm_put_iv"] = 0

    # Skew (OTM put IV - OTM call IV)
    otm_puts = last_prices[(last_prices["cp"] == "P") & (last_prices["strike"] < spot - 3)]
    otm_calls = last_prices[(last_prices["cp"] == "C") & (last_prices["strike"] > spot + 3)]
    put_iv_med = np.median([_approx_iv(r["c"], r["strike"], spot, "P")
                            for _, r in otm_puts.iterrows()]) if len(otm_puts) > 0 else 0
    call_iv_med = np.median([_approx_iv(r["c"], r["strike"], spot, "C")
                             for _, r in otm_calls.iterrows()]) if len(otm_calls) > 0 else 0
    features["iv_skew"] = float(put_iv_med - call_iv_med) if put_iv_med > 0 and call_iv_med > 0 else 0

    # Flow
    if "vol" in last_prices.columns:
        put_vol = last_prices[last_prices["cp"] == "P"]["vol"].sum()
        call_vol = last_prices[last_prices["cp"] == "C"]["vol"].sum()
        features["pc_ratio"] = float(put_vol / call_vol) if call_vol > 0 else 1.0
        features["total_opt_vol"] = float(put_vol + call_vol)
    else:
        features["pc_ratio"] = 1.0
        features["total_opt_vol"] = 0

    # IV surface shape
    all_otm = []
    for _, r in last_prices.iterrows():
        strike = r["strike"]
        cp = r["cp"]
        if cp == "C" and strike <= spot:
            continue
        if cp == "P" and strike >= spot:
            continue
        iv = _approx_iv(r["c"], strike, spot, cp)
        if iv > 0:
            moneyness = (strike - spot) / spot
            all_otm.append((moneyness, iv))

    if len(all_otm) >= 3:
        m = np.array([x[0] for x in all_otm])
        iv_arr = np.array([x[1] for x in all_otm])

        features["iv_surface_level"] = float(np.mean(iv_arr))
        features["iv_range"] = float(np.max(iv_arr) - np.min(iv_arr))

        if len(m) >= 2:
            coeffs = np.polyfit(m, iv_arr, 1)
            features["iv_smile_slope"] = float(coeffs[0])
        else:
            features["iv_smile_slope"] = 0

        if len(m) >= 3:
            coeffs2 = np.polyfit(m, iv_arr, 2)
            features["iv_smile_curvature"] = float(coeffs2[0])
        else:
            features["iv_smile_curvature"] = 0

        left = [x[1] for x in all_otm if x[0] < 0]
        right = [x[1] for x in all_otm if x[0] > 0]
        features["iv_wing_asymmetry"] = float(
            np.mean(left) - np.mean(right)
        ) if left and right else 0

        gamma_sum = sum(
            r.get("vol", 1) / (iv_val * np.sqrt(T) * spot + 1e-8)
            for (_, r), (_, iv_val) in zip(last_prices.iterrows(),
                                            [(0, x[1]) for x in all_otm])
        ) if T > 0 else 0
        features["net_gamma_proxy"] = float(gamma_sum)
    else:
        for k in ["iv_surface_level", "iv_smile_slope", "iv_smile_curvature",
                   "iv_range", "iv_wing_asymmetry", "net_gamma_proxy"]:
            features[k] = 0

    features["iv_velocity"] = 0
    return features


# ─── Feature computation ────────────────────────────────────────────────────

def compute_features_for_day(spy_day: pd.DataFrame, prev_close: float,
                             prev_stats: dict, uvxy_ret: float,
                             day_of_week: int,
                             chain: pd.DataFrame | None = None) -> dict:
    """Replicate compute_live_features() from live_trader.py for one historical day."""
    features = {}
    if spy_day.empty:
        return features

    today_open = spy_day.iloc[0]["o"]

    # Gap features
    features["gap_pct"] = (today_open - prev_close) / prev_close if prev_close else 0
    features["gap_abs"] = abs(features["gap_pct"])
    features["gap_dir"] = 1 if features["gap_pct"] > 0 else (-1 if features["gap_pct"] < 0 else 0)

    # Previous day stats
    features["prev_day_ret"] = prev_stats.get("ret", 0)
    features["prev_day_abs_ret"] = abs(features["prev_day_ret"])
    features["prev_day_range"] = prev_stats.get("range", 0)

    # Realized vol
    features["rvol_5d"] = prev_stats.get("rvol_5d", 0.15)
    features["rvol_10d"] = prev_stats.get("rvol_10d", 0.15)
    features["rvol_20d"] = prev_stats.get("rvol_20d", 0.15)
    features["vol_of_vol_10d"] = prev_stats.get("vol_of_vol_10d", 0)

    # Calendar
    features["dow"] = day_of_week
    features["is_friday"] = 1 if day_of_week == 4 else 0
    features["is_monday"] = 1 if day_of_week == 0 else 0

    # Morning bars (9:30 → 10:00)
    morning = spy_day[spy_day["t"] < PRED_TIME]
    if len(morning) > 0:
        first_bar_open = morning.iloc[0]["o"]
        last_bar_close = morning.iloc[-1]["c"]
        features["first_nm_ret"] = (last_bar_close - first_bar_open) / first_bar_open
        features["first_nm_abs_ret"] = abs(features["first_nm_ret"])

        morning_high = morning["h"].max()
        morning_low = morning["l"].min()
        features["or_range"] = (morning_high - morning_low) / first_bar_open

        typical = (morning["h"] + morning["l"] + morning["c"]) / 3
        vol = morning["vol"].replace(0, np.nan)
        vwap = (typical * vol).sum() / vol.sum() if vol.sum() > 0 else last_bar_close
        features["vwap_dev"] = (last_bar_close - vwap) / vwap if vwap > 0 else 0

        features["first_nm_vol"] = float(vol.sum())
        mid = len(morning) // 2
        vol1 = vol.iloc[:mid].sum()
        vol2 = vol.iloc[mid:].sum()
        features["vol_acceleration"] = vol2 / vol1 if vol1 > 0 else 1.0

        total_range = morning_high - morning_low
        net_move = abs(last_bar_close - first_bar_open)
        features["intraday_efficiency"] = net_move / total_range if total_range > 0 else 0
    else:
        for k in ["first_nm_ret", "first_nm_abs_ret", "or_range", "vwap_dev",
                   "first_nm_vol", "vol_acceleration", "intraday_efficiency"]:
            features[k] = 0

    # UVXY — causal morning return (9:30 → 9:59)
    features["uvxy_ret"] = uvxy_ret
    features["uvxy_abs_ret"] = abs(uvxy_ret)

    # Options IV surface features
    if chain is not None and not chain.empty:
        opt_feats = compute_options_features(chain, today_open)
        features.update(opt_feats)
    else:
        for k in OPTIONS_FEATURE_KEYS:
            features[k] = 0

    return features


def build_feature_matrix(spy: pd.DataFrame, labels: pd.DataFrame,
                         uvxy: pd.DataFrame,
                         options_cache: dict | None = None) -> pd.DataFrame:
    """Build feature matrix aligned to label dates."""
    print("[5/7] Building feature matrix...")

    # Pre-compute daily stats for SPY
    spy_daily = spy.groupby("date").agg(
        o=("o", "first"), c=("c", "last"),
        h=("h", "max"), l=("l", "min"),
    ).reset_index()
    spy_daily = spy_daily.sort_values("date")
    spy_daily["ret"] = (spy_daily["c"] - spy_daily["o"]) / spy_daily["o"]
    spy_daily["range"] = (spy_daily["h"] - spy_daily["l"]) / spy_daily["o"]

    spy_daily["rvol_5d"] = spy_daily["ret"].rolling(5).std() * np.sqrt(252)
    spy_daily["rvol_10d"] = spy_daily["ret"].rolling(10).std() * np.sqrt(252)
    spy_daily["rvol_20d"] = spy_daily["ret"].rolling(20).std() * np.sqrt(252)
    spy_daily["vol_of_vol_10d"] = spy_daily["rvol_5d"].rolling(10).std()

    spy_daily_dict = {row["date"]: row for _, row in spy_daily.iterrows()}

    uvxy_dict = {}
    if not uvxy.empty:
        for _, row in uvxy.iterrows():
            uvxy_dict[row["date"]] = row["uvxy_daily_ret"]

    spy_by_date = {d: grp for d, grp in spy.groupby("date")}

    label_dates = sorted(labels["date"].tolist())
    all_dates_sorted = sorted(spy_daily_dict.keys())

    if options_cache is None:
        options_cache = {}

    n_with_opts = 0
    rows = []
    for d in label_dates:
        if d not in spy_by_date:
            continue

        spy_day = spy_by_date[d]

        idx = all_dates_sorted.index(d) if d in all_dates_sorted else -1
        if idx <= 0:
            continue

        prev_d = all_dates_sorted[idx - 1]
        prev_row = spy_daily_dict.get(prev_d, {})

        prev_close = prev_row.get("c", spy_day.iloc[0]["o"]) if isinstance(prev_row, dict) else prev_row["c"]
        prev_stats = {
            "ret": prev_row.get("ret", 0) if isinstance(prev_row, dict) else prev_row["ret"],
            "range": prev_row.get("range", 0) if isinstance(prev_row, dict) else prev_row["range"],
            "rvol_5d": prev_row.get("rvol_5d", 0.15) if isinstance(prev_row, dict) else prev_row["rvol_5d"],
            "rvol_10d": prev_row.get("rvol_10d", 0.15) if isinstance(prev_row, dict) else prev_row["rvol_10d"],
            "rvol_20d": prev_row.get("rvol_20d", 0.15) if isinstance(prev_row, dict) else prev_row["rvol_20d"],
            "vol_of_vol_10d": prev_row.get("vol_of_vol_10d", 0) if isinstance(prev_row, dict) else prev_row["vol_of_vol_10d"],
        }

        for k, v in prev_stats.items():
            if pd.isna(v):
                prev_stats[k] = 0.15 if "rvol" in k else 0

        dow = d.weekday() if hasattr(d, "weekday") else datetime.strptime(str(d), "%Y-%m-%d").weekday()
        uvxy_ret = uvxy_dict.get(d, 0)

        # Look up options chain for this date
        chain = options_cache.get(str(d))
        if chain is not None and not chain.empty:
            n_with_opts += 1

        feats = compute_features_for_day(spy_day, prev_close, prev_stats, uvxy_ret, dow, chain)
        if not feats:
            continue

        feats["date"] = d
        rows.append(feats)

    feat_df = pd.DataFrame(rows)
    merged = feat_df.merge(labels[["date", "label", "ret"]], on="date", how="inner")
    merged = merged.sort_values("date").reset_index(drop=True)
    print(f"    {len(merged)} samples ({n_with_opts} with options data, "
          f"{len(merged) - n_with_opts} without)")
    return merged


# ─── Training ────────────────────────────────────────────────────────────────

def train_model(df: pd.DataFrame):
    """Train LightGBM with time-series CV, save model."""
    print("[6/7] Training LightGBM with time-series CV...")

    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df["label"].values

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    n_splits = 5
    tscv = TimeSeriesSplit(n_splits=n_splits)

    aucs = []
    accs = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)

        model = lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.08,
            colsample_bytree=0.8,
            subsample=0.8,
            min_child_samples=15,
            random_state=42,
            verbosity=-1,
            n_jobs=-1,
        )
        model.fit(X_train_s, y_train,
                  eval_set=[(X_val_s, y_val)],
                  callbacks=[lgb.early_stopping(30, verbose=False)])

        proba = model.predict_proba(X_val_s)[:, 1]
        pred = (proba >= 0.52).astype(int)

        auc = roc_auc_score(y_val, proba)
        acc = accuracy_score(y_val, pred)
        aucs.append(auc)
        accs.append(acc)

        val_dates = df.iloc[val_idx]["date"]
        print(f"    Fold {fold+1}: train={len(train_idx)}, val={len(val_idx)} "
              f"({val_dates.iloc[0]} → {val_dates.iloc[-1]}), "
              f"AUC={auc:.4f}, Acc={acc:.4f}")

    mean_auc = np.mean(aucs)
    mean_acc = np.mean(accs)
    print(f"\n    Mean AUC: {mean_auc:.4f} (std {np.std(aucs):.4f})")
    print(f"    Mean Acc: {mean_acc:.4f} (std {np.std(accs):.4f})")

    # Train final model on ALL data
    print("\n[7/7] Training final model on all data...")
    scaler_final = StandardScaler()
    X_scaled = scaler_final.fit_transform(X)

    final_model = lgb.LGBMClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.08,
        colsample_bytree=0.8,
        subsample=0.8,
        min_child_samples=15,
        random_state=42,
        verbosity=-1,
        n_jobs=-1,
    )
    final_model.fit(X_scaled, y)

    importances = final_model.feature_importances_
    imp_order = np.argsort(importances)[::-1]
    print("\n    Top 15 features:")
    for i in imp_order[:15]:
        print(f"      {FEATURE_COLS[i]:30s} {importances[i]:5d}")

    with open(OUTPUT_PATH, "wb") as f:
        pickle.dump({
            "model": final_model,
            "scaler": scaler_final,
            "feature_cols": FEATURE_COLS,
        }, f)
    print(f"\n    Saved to {OUTPUT_PATH}")
    print(f"    CV AUC: {mean_auc:.4f}, CV Acc: {mean_acc:.4f}")

    return final_model, scaler_final


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    mes = load_mes_1m()
    labels = get_mes_labels(mes)
    spy = load_spy_1m()
    uvxy = load_uvxy_daily()
    options_cache = load_options_cache()

    df = build_feature_matrix(spy, labels, uvxy, options_cache)

    if len(df) < 100:
        print(f"ERROR: Only {len(df)} samples — need at least 100")
        sys.exit(1)

    train_model(df)


if __name__ == "__main__":
    main()
