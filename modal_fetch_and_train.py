"""
Modal script: fetch SPY 0DTE options from Polygon, compute features, train, backtest.
Runs in the cloud with better network throughput and no local rate limit pain.

Usage:
    POLYGON_API_KEY=xxx modal run modal_fetch_and_train.py
"""
import os
import modal

app = modal.App("iv-surf-fetch-train")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "pandas", "numpy", "requests", "lightgbm", "scikit-learn",
        "pyarrow", "scipy",
    )
)

vol = modal.Volume.from_name("iv-surf-data", create_if_missing=True)
VOLUME_PATH = "/data"
POLYGON_KEY = os.environ.get("POLYGON_API_KEY", "")


@app.function(
    image=image,
    volumes={VOLUME_PATH: vol},
    timeout=7200,  # 2 hours
    memory=4096,
)
def fetch_options():
    """Fetch all SPY 0DTE options chains from Polygon, save to volume."""
    import os
    import time as tm
    from datetime import date, time, timedelta
    from pathlib import Path
    from zoneinfo import ZoneInfo

    import pandas as pd
    import requests

    ET = ZoneInfo("US/Eastern")
    CACHE_DIR = Path(VOLUME_PATH) / "option_chain_cache"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    N_STRIKES = 5
    START_DATE = date(2024, 3, 25)
    END_DATE = date(2026, 2, 28)
    INTERVAL = 0.0  # no artificial rate limit — let Polygon tell us when to slow down

    def _get(url, params):
        params = {**params, "apiKey": POLYGON_KEY}
        for attempt in range(5):
            try:
                r = requests.get(url, params=params, timeout=45)
                if r.status_code == 429:
                    wait = 15 * (attempt + 1)
                    print(f"      429 — sleeping {wait}s", flush=True)
                    tm.sleep(wait)
                    continue
                if r.status_code in (500, 502, 503):
                    tm.sleep(5)
                    continue
                return r.json()
            except Exception:
                tm.sleep(5 * (attempt + 1))
        return {}

    # Generate trading days (weekdays) in range
    trading_days = []
    d = START_DATE
    while d <= END_DATE:
        if d.weekday() < 5:
            trading_days.append(d)
        d += timedelta(days=1)

    already = {f.stem for f in CACHE_DIR.iterdir() if f.suffix == ".parquet"}
    todo = [d for d in trading_days if d.isoformat() not in already]
    print(f"To fetch: {len(todo)} days (cached: {len(already)})", flush=True)

    # We also need SPY opens for ATM price. Fetch from Polygon daily.
    print("Fetching SPY daily for ATM prices...", flush=True)
    spy_opens = {}
    # Fetch SPY daily in yearly chunks
    for year in range(2024, 2027):
        data = _get(
            f"https://api.polygon.io/v2/aggs/ticker/SPY/range/1/day/{year}-01-01/{year}-12-31",
            {"adjusted": "true", "sort": "asc", "limit": 50000},
        )
        for r in data.get("results", []):
            d_str = pd.Timestamp(r["t"], unit="ms").strftime("%Y-%m-%d")
            spy_opens[d_str] = r["o"]
        tm.sleep(1)
    print(f"SPY opens: {len(spy_opens)} days", flush=True)

    t0 = tm.time()
    fetched = 0
    empty = 0

    for i, d in enumerate(todo):
        ds = d.isoformat()
        atm_price = spy_opens.get(ds)
        if atm_price is None:
            # Skip non-trading days (holidays etc)
            pd.DataFrame().to_parquet(CACHE_DIR / f"{ds}.parquet")
            empty += 1
            continue

        atm = round(atm_price)
        strikes = [atm + j for j in range(-N_STRIKES, N_STRIKES + 1)]
        frames = []

        for strike in strikes:
            for cp in ["C", "P"]:
                ticker = f"O:SPY{d:%y%m%d}{cp}{int(round(strike * 1000)):08d}"
                data = _get(
                    f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/minute/{ds}/{ds}",
                    {"adjusted": "true", "sort": "asc", "limit": 50000},
                )
                rows = data.get("results", [])
                if not rows:
                    continue
                df = pd.DataFrame(rows)
                df["ts"] = pd.to_datetime(df["t"], unit="ms") \
                    .dt.tz_localize("UTC").dt.tz_convert(ET)
                df = df.rename(columns={"o": "o", "h": "h", "l": "l", "c": "c", "v": "vol"})
                t_col = df["ts"].dt.time
                df = df[(t_col >= time(9, 30)) & (t_col < time(10, 0))].copy()
                if df.empty:
                    continue
                df["strike"] = strike
                df["cp"] = cp
                frames.append(df[["ts", "o", "h", "l", "c", "vol", "strike", "cp"]])

        if not frames:
            pd.DataFrame().to_parquet(CACHE_DIR / f"{ds}.parquet")
            empty += 1
        else:
            chain = pd.concat(frames, ignore_index=True)
            chain["ts_str"] = chain["ts"].dt.strftime("%Y-%m-%d %H:%M:%S%z")
            chain.drop(columns=["ts"], inplace=True)
            chain.to_parquet(CACHE_DIR / f"{ds}.parquet", index=False)

        fetched += 1
        if fetched % 20 == 0:
            elapsed = tm.time() - t0
            rate = fetched / elapsed * 60
            eta = (len(todo) - fetched) / rate if rate > 0 else 0
            print(f"  [{fetched}/{len(todo)}] {ds} — "
                  f"{rate:.1f} days/min, ETA {eta:.0f}min, "
                  f"{empty} empty", flush=True)

    vol.commit()
    elapsed = tm.time() - t0
    total_cached = len(list(CACHE_DIR.glob("*.parquet")))
    print(f"\nDone: {fetched} fetched ({empty} empty) in {elapsed/60:.0f}min")
    print(f"Total cached: {total_cached}", flush=True)
    return {"fetched": fetched, "empty": empty, "total": total_cached}


@app.function(
    image=image,
    volumes={VOLUME_PATH: vol},
    timeout=3600,
    memory=8192,
)
def train_and_backtest(spy_1m_bytes: bytes, mes_1m_bytes: bytes,
                       uvxy_morning_bytes: bytes,
                       local_cache_bytes: dict[str, bytes]):
    """
    Train model and run walk-forward backtest using options data from volume
    + local data uploaded as args.
    """
    import io
    import pickle
    import time as tm
    from datetime import date, datetime, time, timedelta
    from pathlib import Path
    from zoneinfo import ZoneInfo

    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score, accuracy_score
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.preprocessing import StandardScaler

    ET = ZoneInfo("US/Eastern")
    PRED_TIME = time(10, 0)
    PRED_TIME_MIN = 600
    CLOSE_TIME = time(15, 55)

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

    OPTIONS_KEYS = [
        "atm_call_iv", "atm_put_iv", "iv_skew", "pc_ratio", "total_opt_vol",
        "iv_surface_level", "iv_smile_slope", "iv_smile_curvature",
        "iv_range", "iv_wing_asymmetry", "net_gamma_proxy", "iv_velocity",
    ]

    # ─── Load data from bytes ───
    print("Loading data...", flush=True)
    spy = pd.read_parquet(io.BytesIO(spy_1m_bytes))
    spy["ts"] = pd.to_datetime(spy["timestamp"])
    if spy["ts"].dt.tz is None:
        spy["ts"] = spy["ts"].dt.tz_localize(ET)
    else:
        spy["ts"] = spy["ts"].dt.tz_convert(ET)
    spy = spy.rename(columns={"open": "o", "high": "h", "low": "l",
                               "close": "c", "volume": "vol"})
    spy["date"] = spy["ts"].dt.date
    spy["t"] = spy["ts"].dt.time
    spy = spy[(spy["t"] >= time(9, 30)) & (spy["t"] < time(16, 0))].copy()
    print(f"  SPY: {len(spy):,} bars, {spy['date'].nunique()} days", flush=True)

    mes = pd.read_csv(io.BytesIO(mes_1m_bytes), parse_dates=["ts_event"])
    mes["ts"] = pd.to_datetime(mes["ts_event"], utc=True).dt.tz_convert(ET)
    mes = mes.sort_values(["ts", "volume"], ascending=[True, False])
    mes = mes.drop_duplicates(subset="ts", keep="first")
    mes["date"] = mes["ts"].dt.date
    mes["t"] = mes["ts"].dt.time
    print(f"  MES: {len(mes):,} bars, {mes['date'].nunique()} days", flush=True)

    uvxy = pd.read_parquet(io.BytesIO(uvxy_morning_bytes))
    print(f"  UVXY: {len(uvxy)} days", flush=True)

    # ─── Load options cache from volume + local ───
    print("Loading options cache...", flush=True)
    options_cache = {}
    vol_cache = Path(VOLUME_PATH) / "option_chain_cache"
    if vol_cache.exists():
        for f in sorted(vol_cache.glob("*.parquet")):
            try:
                df = pd.read_parquet(f)
                if not df.empty and "ts_str" in df.columns:
                    df["ts"] = pd.to_datetime(df["ts_str"]).dt.tz_convert(ET)
                    options_cache[f.stem] = df
            except Exception:
                pass
    # Also load locally-uploaded cache
    for date_str, data in local_cache_bytes.items():
        if date_str in options_cache:
            continue
        try:
            df = pd.read_parquet(io.BytesIO(data))
            if not df.empty and "ts_str" in df.columns:
                df["ts"] = pd.to_datetime(df["ts_str"]).dt.tz_convert(ET)
                options_cache[date_str] = df
        except Exception:
            pass
    print(f"  Options: {len(options_cache)} days", flush=True)

    # ─── MES labels ───
    print("Computing labels...", flush=True)
    label_records = []
    for d, grp in mes.groupby("date"):
        after_pred = grp[grp["t"] >= PRED_TIME]
        if after_pred.empty:
            continue
        entry_price = after_pred.iloc[0]["open"]
        before_close = grp[grp["t"] <= CLOSE_TIME]
        if before_close.empty:
            continue
        exit_price = before_close.iloc[-1]["close"]
        ret = (exit_price - entry_price) / entry_price
        label_records.append({
            "date": d, "entry_price": entry_price,
            "exit_price": exit_price, "ret": ret,
            "label": 1 if ret > 0 else 0,
        })
    labels = pd.DataFrame(label_records)
    print(f"  Labels: {len(labels)} days, "
          f"{(labels['label']==1).sum()} up / {(labels['label']==0).sum()} down", flush=True)

    # ─── IV surface features ───
    def compute_options_features(chain, spot):
        features = {}
        if "ts" in chain.columns:
            recent = chain[chain["ts"].dt.time < PRED_TIME]
        else:
            recent = chain
        if recent.empty:
            return {k: 0 for k in OPTIONS_KEYS}

        last_prices = recent.groupby(["strike", "cp"]).last().reset_index()
        hours_to_close = (960 - PRED_TIME_MIN) / 60.0
        T = max(hours_to_close / (252 * 6.5), 1e-6)

        def _iv(price, strike, s, cp):
            if price <= 0.01:
                return 0
            intrinsic = max(0, s - strike) if cp == "C" else max(0, strike - s)
            tv = max(price - intrinsic, 0.01)
            return tv * np.sqrt(2 * np.pi / T) / s

        atm_mask = abs(last_prices["strike"] - spot) <= 3
        calls = last_prices[(last_prices["cp"] == "C") & atm_mask]
        puts = last_prices[(last_prices["cp"] == "P") & atm_mask]

        if len(calls) > 0:
            ivs = [_iv(r["c"], r["strike"], spot, "C") for _, r in calls.iterrows()]
            features["atm_call_iv"] = float(np.median([x for x in ivs if x > 0]) if any(x > 0 for x in ivs) else 0)
        else:
            features["atm_call_iv"] = 0
        if len(puts) > 0:
            ivs = [_iv(r["c"], r["strike"], spot, "P") for _, r in puts.iterrows()]
            features["atm_put_iv"] = float(np.median([x for x in ivs if x > 0]) if any(x > 0 for x in ivs) else 0)
        else:
            features["atm_put_iv"] = 0

        otm_p = last_prices[(last_prices["cp"] == "P") & (last_prices["strike"] < spot - 3)]
        otm_c = last_prices[(last_prices["cp"] == "C") & (last_prices["strike"] > spot + 3)]
        piv = np.median([_iv(r["c"], r["strike"], spot, "P") for _, r in otm_p.iterrows()]) if len(otm_p) > 0 else 0
        civ = np.median([_iv(r["c"], r["strike"], spot, "C") for _, r in otm_c.iterrows()]) if len(otm_c) > 0 else 0
        features["iv_skew"] = float(piv - civ) if piv > 0 and civ > 0 else 0

        if "vol" in last_prices.columns:
            pv = last_prices[last_prices["cp"] == "P"]["vol"].sum()
            cv = last_prices[last_prices["cp"] == "C"]["vol"].sum()
            features["pc_ratio"] = float(pv / cv) if cv > 0 else 1.0
            features["total_opt_vol"] = float(pv + cv)
        else:
            features["pc_ratio"] = 1.0
            features["total_opt_vol"] = 0

        all_otm = []
        for _, r in last_prices.iterrows():
            s, cp = r["strike"], r["cp"]
            if cp == "C" and s <= spot:
                continue
            if cp == "P" and s >= spot:
                continue
            iv = _iv(r["c"], s, spot, cp)
            if iv > 0:
                all_otm.append(((s - spot) / spot, iv))

        if len(all_otm) >= 3:
            m = np.array([x[0] for x in all_otm])
            iv_a = np.array([x[1] for x in all_otm])
            features["iv_surface_level"] = float(np.mean(iv_a))
            features["iv_range"] = float(np.max(iv_a) - np.min(iv_a))
            features["iv_smile_slope"] = float(np.polyfit(m, iv_a, 1)[0]) if len(m) >= 2 else 0
            features["iv_smile_curvature"] = float(np.polyfit(m, iv_a, 2)[0]) if len(m) >= 3 else 0
            left = [x[1] for x in all_otm if x[0] < 0]
            right = [x[1] for x in all_otm if x[0] > 0]
            features["iv_wing_asymmetry"] = float(np.mean(left) - np.mean(right)) if left and right else 0
            features["net_gamma_proxy"] = float(sum(
                r.get("vol", 1) / (iv_v * np.sqrt(T) * spot + 1e-8)
                for (_, r), (_, iv_v) in zip(last_prices.iterrows(), [(0, x[1]) for x in all_otm])
            )) if T > 0 else 0
        else:
            for k in ["iv_surface_level", "iv_smile_slope", "iv_smile_curvature",
                       "iv_range", "iv_wing_asymmetry", "net_gamma_proxy"]:
                features[k] = 0
        features["iv_velocity"] = 0
        return features

    # ─── Build features ───
    print("Building features...", flush=True)
    spy_daily = spy.groupby("date").agg(
        o=("o", "first"), c=("c", "last"), h=("h", "max"), l=("l", "min"),
    ).reset_index().sort_values("date")
    spy_daily["ret"] = (spy_daily["c"] - spy_daily["o"]) / spy_daily["o"]
    spy_daily["range"] = (spy_daily["h"] - spy_daily["l"]) / spy_daily["o"]
    spy_daily["rvol_5d"] = spy_daily["ret"].rolling(5).std() * np.sqrt(252)
    spy_daily["rvol_10d"] = spy_daily["ret"].rolling(10).std() * np.sqrt(252)
    spy_daily["rvol_20d"] = spy_daily["ret"].rolling(20).std() * np.sqrt(252)
    spy_daily["vol_of_vol_10d"] = spy_daily["rvol_5d"].rolling(10).std()

    spy_daily_dict = {row["date"]: row for _, row in spy_daily.iterrows()}
    uvxy_dict = {row["date"]: row["uvxy_daily_ret"] for _, row in uvxy.iterrows()} if not uvxy.empty else {}
    spy_by_date = {d: grp for d, grp in spy.groupby("date")}
    all_dates = sorted(spy_daily_dict.keys())

    n_with_opts = 0
    rows = []
    for d in sorted(labels["date"]):
        if d not in spy_by_date:
            continue
        idx = all_dates.index(d) if d in all_dates else -1
        if idx <= 0:
            continue
        prev_d = all_dates[idx - 1]
        prev_row = spy_daily_dict.get(prev_d, {})
        prev_close = prev_row["c"] if not isinstance(prev_row, dict) else prev_row.get("c", spy_by_date[d].iloc[0]["o"])

        prev_stats = {}
        for k in ["ret", "range", "rvol_5d", "rvol_10d", "rvol_20d", "vol_of_vol_10d"]:
            v = prev_row[k] if not isinstance(prev_row, dict) else prev_row.get(k, 0)
            prev_stats[k] = 0.15 if ("rvol" in k and pd.isna(v)) else (0 if pd.isna(v) else v)

        spy_day = spy_by_date[d]
        today_open = spy_day.iloc[0]["o"]
        morning = spy_day[spy_day["t"] < PRED_TIME]
        feats = {}

        feats["gap_pct"] = (today_open - prev_close) / prev_close if prev_close else 0
        feats["gap_abs"] = abs(feats["gap_pct"])
        feats["gap_dir"] = 1 if feats["gap_pct"] > 0 else (-1 if feats["gap_pct"] < 0 else 0)
        feats["prev_day_ret"] = prev_stats["ret"]
        feats["prev_day_abs_ret"] = abs(prev_stats["ret"])
        feats["prev_day_range"] = prev_stats["range"]
        feats["rvol_5d"] = prev_stats["rvol_5d"]
        feats["rvol_10d"] = prev_stats["rvol_10d"]
        feats["rvol_20d"] = prev_stats["rvol_20d"]
        feats["vol_of_vol_10d"] = prev_stats["vol_of_vol_10d"]
        feats["dow"] = d.weekday()
        feats["is_friday"] = 1 if d.weekday() == 4 else 0
        feats["is_monday"] = 1 if d.weekday() == 0 else 0

        if len(morning) > 0:
            fo = morning.iloc[0]["o"]
            lc = morning.iloc[-1]["c"]
            feats["first_nm_ret"] = (lc - fo) / fo
            feats["first_nm_abs_ret"] = abs(feats["first_nm_ret"])
            mh, ml = morning["h"].max(), morning["l"].min()
            feats["or_range"] = (mh - ml) / fo
            vol_s = morning["vol"].replace(0, np.nan)
            typical = (morning["h"] + morning["l"] + morning["c"]) / 3
            vwap = (typical * vol_s).sum() / vol_s.sum() if vol_s.sum() > 0 else lc
            feats["vwap_dev"] = (lc - vwap) / vwap if vwap > 0 else 0
            feats["first_nm_vol"] = float(vol_s.sum())
            mid = len(morning) // 2
            v1, v2 = vol_s.iloc[:mid].sum(), vol_s.iloc[mid:].sum()
            feats["vol_acceleration"] = v2 / v1 if v1 > 0 else 1.0
            tr = mh - ml
            feats["intraday_efficiency"] = abs(lc - fo) / tr if tr > 0 else 0
        else:
            for k in ["first_nm_ret", "first_nm_abs_ret", "or_range", "vwap_dev",
                       "first_nm_vol", "vol_acceleration", "intraday_efficiency"]:
                feats[k] = 0

        feats["uvxy_ret"] = uvxy_dict.get(d, 0)
        feats["uvxy_abs_ret"] = abs(feats["uvxy_ret"])

        chain = options_cache.get(str(d))
        if chain is not None and not chain.empty:
            feats.update(compute_options_features(chain, today_open))
            n_with_opts += 1
        else:
            for k in OPTIONS_KEYS:
                feats[k] = 0

        feats["date"] = d
        rows.append(feats)

    feat_df = pd.DataFrame(rows)
    df = feat_df.merge(labels[["date", "label", "ret", "entry_price", "exit_price"]],
                       on="date", how="inner").sort_values("date").reset_index(drop=True)
    print(f"  {len(df)} samples ({n_with_opts} with options data)", flush=True)

    # ─── Walk-forward backtest ───
    print("\n=== WALK-FORWARD BACKTEST ===", flush=True)
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M")
    months = sorted(df["month"].unique())
    MIN_TRAIN = 6

    POINT_VALUE = 5.0
    COMMISSION = 1.24
    LONG_THRESH = 0.52
    SHORT_THRESH = 0.48

    all_trades = []
    for i in range(MIN_TRAIN, len(months)):
        test_month = months[i]
        train_df = df[df["month"] < test_month]
        test_df = df[df["month"] == test_month]
        if len(train_df) < 50 or len(test_df) == 0:
            continue

        X_tr = np.nan_to_num(train_df[FEATURE_COLS].values.astype(np.float32))
        X_te = np.nan_to_num(test_df[FEATURE_COLS].values.astype(np.float32))
        y_tr = train_df["label"].values

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        model = lgb.LGBMClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.08,
            colsample_bytree=0.8, subsample=0.8, min_child_samples=15,
            random_state=42, verbosity=-1, n_jobs=-1,
        )
        model.fit(X_tr_s, y_tr)
        probs = model.predict_proba(X_te_s)[:, 1]

        for j, idx in enumerate(test_df.index):
            prob = probs[j]
            if prob >= LONG_THRESH:
                direction = 1
            elif prob < SHORT_THRESH:
                direction = -1
            else:
                continue
            row = df.loc[idx]
            pts = (row["exit_price"] - row["entry_price"]) * direction
            pnl = pts * POINT_VALUE - COMMISSION
            all_trades.append({
                "date": str(row["date"]), "direction": "LONG" if direction == 1 else "SHORT",
                "prob": prob, "entry": row["entry_price"], "exit": row["exit_price"],
                "pts": pts, "pnl": pnl, "month": str(test_month),
                "train_size": len(train_df),
                "has_options": str(row["date"]) in options_cache,
            })

    wf = pd.DataFrame(all_trades)

    # ─── Report ───
    results = {"n_samples": len(df), "n_with_options": n_with_opts}
    if wf.empty:
        results["wf_trades"] = 0
        print("NO WALK-FORWARD TRADES", flush=True)
    else:
        n = len(wf)
        wins = wf[wf["pnl"] > 0]
        losses = wf[wf["pnl"] <= 0]
        wr = len(wins) / n
        total_pnl = wf["pnl"].sum()
        gp = wins["pnl"].sum() if len(wins) else 0
        gl = abs(losses["pnl"].sum()) if len(losses) else 1
        pf = gp / gl if gl > 0 else float("inf")
        daily = wf.groupby("date")["pnl"].sum()
        sharpe = daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else 0
        eq = wf["pnl"].cumsum()
        max_dd = (eq - eq.cummax()).min()

        longs = wf[wf["direction"] == "LONG"]
        shorts = wf[wf["direction"] == "SHORT"]

        # Options vs no-options breakdown
        with_opts = wf[wf["has_options"] == True]
        without_opts = wf[wf["has_options"] == False]

        print(f"\n  Trades: {n} ({len(longs)} L, {len(shorts)} S)")
        print(f"  Win rate: {wr:.1%}")
        print(f"  Total P&L: ${total_pnl:,.2f}")
        print(f"  Avg P&L/trade: ${total_pnl/n:,.2f}")
        print(f"  Profit factor: {pf:.2f}")
        print(f"  Sharpe: {sharpe:.2f}")
        print(f"  Max DD: ${max_dd:,.2f}")
        print(f"  Long WR: {(longs['pnl']>0).mean():.1%} (${longs['pnl'].sum():,.2f})")
        print(f"  Short WR: {(shorts['pnl']>0).mean():.1%} (${shorts['pnl'].sum():,.2f})")

        if len(with_opts) > 0:
            print(f"\n  WITH options ({len(with_opts)} trades):")
            print(f"    WR: {(with_opts['pnl']>0).mean():.1%}, "
                  f"P&L: ${with_opts['pnl'].sum():,.2f}, "
                  f"EV: ${with_opts['pnl'].mean():,.2f}")
        if len(without_opts) > 0:
            print(f"  WITHOUT options ({len(without_opts)} trades):")
            print(f"    WR: {(without_opts['pnl']>0).mean():.1%}, "
                  f"P&L: ${without_opts['pnl'].sum():,.2f}, "
                  f"EV: ${without_opts['pnl'].mean():,.2f}")

        # Monthly
        wf2 = wf.copy()
        wf2["mo"] = pd.to_datetime(wf2["date"]).dt.to_period("M")
        monthly = wf2.groupby("mo").agg(trades=("pnl","count"), pnl=("pnl","sum"),
                                         wr=("pnl", lambda x: (x>0).mean()))
        print(f"\n  {'Month':>10s} {'N':>4s} {'P&L':>10s} {'WR':>5s}")
        for p, r in monthly.iterrows():
            print(f"  {str(p):>10s} {int(r['trades']):>4d} ${r['pnl']:>9,.2f} {r['wr']:>4.0%}")
        pm = (monthly["pnl"] > 0).sum()
        nm = (monthly["pnl"] <= 0).sum()
        print(f"  {pm} pos / {nm} neg months ({pm/(pm+nm):.0%})")

        results.update({
            "wf_trades": n, "wf_pnl": total_pnl, "wf_wr": wr,
            "wf_pf": pf, "wf_sharpe": sharpe, "wf_max_dd": max_dd,
        })

    # ─── Train final model and save ───
    print("\nTraining final model on all data...", flush=True)
    X_all = np.nan_to_num(df[FEATURE_COLS].values.astype(np.float32))
    y_all = df["label"].values
    scaler_f = StandardScaler()
    X_s = scaler_f.fit_transform(X_all)
    final = lgb.LGBMClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.08,
        colsample_bytree=0.8, subsample=0.8, min_child_samples=15,
        random_state=42, verbosity=-1, n_jobs=-1,
    )
    final.fit(X_s, y_all)

    imp = final.feature_importances_
    order = np.argsort(imp)[::-1]
    print("\n  Top 15 features:")
    for i in order[:15]:
        print(f"    {FEATURE_COLS[i]:30s} {imp[i]:5d}")

    model_pkl = pickle.dumps({
        "model": final, "scaler": scaler_f, "feature_cols": FEATURE_COLS,
    })
    results["model_pkl"] = model_pkl
    results["trades_csv"] = wf.to_csv(index=False) if not wf.empty else ""
    return results


@app.local_entrypoint()
def main():
    """Orchestrate: fetch options on Modal, then train+backtest."""
    import io
    from pathlib import Path

    DATA_DIR = Path(os.environ.get("IV_SURF_DATA_DIR",
                    str(Path(__file__).resolve().parent / "data")))

    # Step 1: Fetch options on Modal
    print("=" * 60)
    print("STEP 1: Fetching options chains on Modal...")
    print("=" * 60)
    fetch_result = fetch_options.remote()
    print(f"Fetch result: {fetch_result}")

    # Step 2: Upload local data and run train+backtest on Modal
    print("\n" + "=" * 60)
    print("STEP 2: Training + walk-forward backtest on Modal...")
    print("=" * 60)

    spy_bytes = (DATA_DIR / "polygon_cache" / "SPY_1m.parquet").read_bytes()
    mes_bytes = (DATA_DIR / "mes" / "mes_1m.csv").read_bytes()

    uvxy_path = DATA_DIR / "polygon_cache" / "UVXY_1m_morning.parquet"
    uvxy_bytes = uvxy_path.read_bytes() if uvxy_path.exists() else b""

    # Upload local option cache too (in case Modal fetch missed some)
    local_cache = {}
    local_cache_dir = DATA_DIR / "option_chain_cache"
    if local_cache_dir.exists():
        for f in local_cache_dir.glob("*.parquet"):
            try:
                data = f.read_bytes()
                if len(data) > 200:  # skip empty markers
                    local_cache[f.stem] = data
            except Exception:
                pass
    print(f"Uploading {len(local_cache)} local cache files...")

    result = train_and_backtest.remote(spy_bytes, mes_bytes, uvxy_bytes, local_cache)

    # Save results locally
    if result.get("model_pkl"):
        out = Path(__file__).resolve().parent / "iv_surf_model.pkl"
        out.write_bytes(result["model_pkl"])
        print(f"\nModel saved to {out}")

    if result.get("trades_csv"):
        out = Path(__file__).resolve().parent / "backtest_walkforward_trades.csv"
        out.write_text(result["trades_csv"])
        print(f"Trades saved to {out}")

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
