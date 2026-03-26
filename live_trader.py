"""
IV-Surf Intraday Live Trader
=============================
Intraday MES futures strategy using IV-surface features from the SPY options chain.
  - Entry: 10:00 AM ET (after 34 features computed from options chain)
  - Exit: 3:55 PM ET (no overnight hold)
  - Prop-firm friendly (T+0 P&L, no overnight margin)

Signal: LightGBM classifier on IV surface shape, GEX, options flow, and
        price/volume microstructure features.

Usage:
    python live_trader.py
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import pickle
import time as tm
from datetime import datetime, date, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

_SCRIPT_DIR = Path(__file__).parent
_DATA_DIR = Path(os.environ.get("IV_SURF_DATA_DIR",
                                 str(_SCRIPT_DIR / "data")))
_DATA_DIR.mkdir(parents=True, exist_ok=True)

ET = ZoneInfo("US/Eastern")
logger = logging.getLogger("iv_surf")
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s - %(message)s"
    ))
    logger.addHandler(h)

# ─── Config ──────────────────────────────────────────────────────────────────

POLYGON_KEY = os.environ.get("POLYGON_API_KEY", "")
POLYGON_BASE = "https://api.polygon.io"

# Timing
PRED_TIME_MIN = 600    # 10:00 AM ET
CLOSE_TIME_MIN = 955   # 3:55 PM ET

DRY_RUN = os.environ.get("IV_SURF_DRY_RUN", "true").lower() == "true"

# Signal log
SIGNAL_LOG = _DATA_DIR / "iv_surf_signals.jsonl"

def _log_signal(record: dict):
    try:
        SIGNAL_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(SIGNAL_LOG, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except Exception:
        pass

# Pool/state files
POOL_FILE = _DATA_DIR / "iv_surf_live_pool.json"
TRADES_FILE = _DATA_DIR / "iv_surf_trades.ndjson"
MODEL_FILE = _DATA_DIR / "iv_surf_model.pkl"

# Load seed config
_SEED_PATH = _SCRIPT_DIR / "pool_seed.json"
if _SEED_PATH.exists():
    with open(_SEED_PATH) as f:
        SEED_CONFIG = json.load(f)
else:
    SEED_CONFIG = {}

GENE_CONFIG = SEED_CONFIG.get("config", {
    "confidence_threshold": 0.52,
    "vol_skip_rv": 0,
    "pause_after_n_losses": 0,
    "cooldown_days": 1,
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.08,
    "colsample_bytree": 0.8,
    "subsample": 0.8,
    "min_child_samples": 15,
})


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _save_pool(pool: dict):
    with open(POOL_FILE, "w") as f:
        json.dump(pool, f, default=str, indent=2)


def _load_pool() -> dict:
    if POOL_FILE.exists():
        with open(POOL_FILE) as f:
            return json.load(f)
    return {}


def _log_trade(trade: dict):
    trade["ts"] = datetime.now(ET).isoformat()
    with open(TRADES_FILE, "a") as f:
        f.write(json.dumps(trade, default=str) + "\n")


def _polygon_get(url: str, params: dict) -> dict:
    import requests
    params["apiKey"] = POLYGON_KEY
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code == 429:
                tm.sleep(12)
                continue
            if r.status_code == 403:
                return {"_error": "forbidden"}
            return r.json()
        except Exception:
            if attempt < 2:
                tm.sleep(2 ** (attempt + 1))
    return {}


# ─── Feature Computation ─────────────────────────────────────────────────────

def _fetch_spy_bars(d: date):
    """Fetch today's SPY 1m bars from Polygon."""
    import pandas as pd
    ds = d.isoformat()
    data = _polygon_get(
        f"{POLYGON_BASE}/v2/aggs/ticker/SPY/range/1/minute/{ds}/{ds}",
        {"adjusted": "true", "sort": "asc", "limit": 50000},
    )
    results = data.get("results", [])
    if not results:
        logger.warning("[IVS] No SPY bars from Polygon")
        return pd.DataFrame()
    df = pd.DataFrame(results)
    df["ts"] = pd.to_datetime(df["t"], unit="ms").dt.tz_localize("UTC").dt.tz_convert(ET)
    df = df.rename(columns={"o": "o", "h": "h", "l": "l", "c": "c", "v": "vol"})
    t = df["ts"].dt.time
    df = df[(t >= time(9, 30)) & (t < time(16, 0))].copy()
    return df.reset_index(drop=True)


def _fetch_uvxy_bars(d: date):
    """Fetch UVXY 1m bars from Polygon."""
    import pandas as pd
    ds = d.isoformat()
    data = _polygon_get(
        f"{POLYGON_BASE}/v2/aggs/ticker/UVXY/range/1/minute/{ds}/{ds}",
        {"adjusted": "true", "sort": "asc", "limit": 50000},
    )
    results = data.get("results", [])
    if not results:
        return pd.DataFrame()
    df = pd.DataFrame(results)
    df["ts"] = pd.to_datetime(df["t"], unit="ms").dt.tz_localize("UTC").dt.tz_convert(ET)
    df = df.rename(columns={"o": "o", "h": "h", "l": "l", "c": "c", "v": "vol"})
    t = df["ts"].dt.time
    df = df[(t >= time(9, 30)) & (t < time(16, 0))].copy()
    return df.reset_index(drop=True)


def _fetch_options_chain(d: date, atm_price: float, n_strikes: int = 10):
    """Fetch 0DTE SPY options chain from Polygon."""
    import pandas as pd
    atm = round(atm_price)
    strikes = [atm + i for i in range(-n_strikes, n_strikes + 1)]

    all_frames = []
    for strike in strikes:
        for cp in ["C", "P"]:
            ticker = f"O:SPY{d:%y%m%d}{cp}{int(round(strike * 1000)):08d}"
            ds = d.isoformat()
            data = _polygon_get(
                f"{POLYGON_BASE}/v2/aggs/ticker/{ticker}/range/1/minute/{ds}/{ds}",
                {"adjusted": "true", "sort": "asc", "limit": 50000},
            )
            rows = data.get("results", [])
            if not rows:
                continue
            df = pd.DataFrame(rows)
            df["ts"] = pd.to_datetime(df["t"], unit="ms").dt.tz_localize("UTC").dt.tz_convert(ET)
            df = df.rename(columns={"o": "o", "h": "h", "l": "l", "c": "c", "v": "vol"})
            t = df["ts"].dt.time
            df = df[(t >= time(9, 30)) & (t < time(16, 0))].copy()
            df["strike"] = strike
            df["cp"] = cp
            all_frames.append(df)
            tm.sleep(0.12)  # rate limit

    if not all_frames:
        return pd.DataFrame()
    return pd.concat(all_frames, ignore_index=True)


def compute_live_features(spy_bars, uvxy_bars, chain, prev_close: float,
                           prev_day_stats: dict, pred_time_min: int = 600) -> dict:
    """
    Compute 34 features for live inference.
    pred_time_min=600 -> 10:00 AM ET.
    Returns dict of feature_name -> value.
    """
    features = {}
    if spy_bars.empty:
        return features

    # Pre-open features
    today_open = spy_bars.iloc[0]["o"]
    features["gap_pct"] = (today_open - prev_close) / prev_close if prev_close else 0
    features["gap_abs"] = abs(features["gap_pct"])
    features["gap_dir"] = 1 if features["gap_pct"] > 0 else (-1 if features["gap_pct"] < 0 else 0)

    features["prev_day_ret"] = prev_day_stats.get("ret", 0)
    features["prev_day_abs_ret"] = abs(features["prev_day_ret"])
    features["prev_day_range"] = prev_day_stats.get("range", 0)

    features["rvol_5d"] = prev_day_stats.get("rvol_5d", 0.15)
    features["rvol_10d"] = prev_day_stats.get("rvol_10d", 0.15)
    features["rvol_20d"] = prev_day_stats.get("rvol_20d", 0.15)
    features["vol_of_vol_10d"] = prev_day_stats.get("vol_of_vol_10d", 0)

    now = datetime.now(ET)
    features["dow"] = now.weekday()
    features["is_friday"] = 1 if now.weekday() == 4 else 0
    features["is_monday"] = 1 if now.weekday() == 0 else 0

    # Post-open features (9:30 -> pred_time)
    pred_time = time(pred_time_min // 60, pred_time_min % 60)
    mask = spy_bars["ts"].dt.time < pred_time
    morning = spy_bars[mask]

    if len(morning) > 0:
        first_bar_open = morning.iloc[0]["o"]
        last_bar_close = morning.iloc[-1]["c"]
        features["first_nm_ret"] = (last_bar_close - first_bar_open) / first_bar_open
        features["first_nm_abs_ret"] = abs(features["first_nm_ret"])

        morning_high = morning["h"].max()
        morning_low = morning["l"].min()
        features["or_range"] = (morning_high - morning_low) / first_bar_open

        if "vol" in morning.columns:
            typical = (morning["h"] + morning["l"] + morning["c"]) / 3
            vol = morning["vol"].replace(0, np.nan)
            vwap = (typical * vol).sum() / vol.sum() if vol.sum() > 0 else last_bar_close
            features["vwap_dev"] = (last_bar_close - vwap) / vwap if vwap > 0 else 0
            features["first_nm_vol"] = float(vol.sum())
            mid = len(morning) // 2
            vol1 = vol.iloc[:mid].sum()
            vol2 = vol.iloc[mid:].sum()
            features["vol_acceleration"] = vol2 / vol1 if vol1 > 0 else 1.0
        else:
            features["vwap_dev"] = 0
            features["first_nm_vol"] = 0
            features["vol_acceleration"] = 1.0

        total_range = morning_high - morning_low
        net_move = abs(last_bar_close - first_bar_open)
        features["intraday_efficiency"] = net_move / total_range if total_range > 0 else 0
    else:
        for k in ["first_nm_ret", "first_nm_abs_ret", "or_range", "vwap_dev",
                   "first_nm_vol", "vol_acceleration", "intraday_efficiency"]:
            features[k] = 0

    # UVXY features
    if not uvxy_bars.empty:
        uvxy_mask = uvxy_bars["ts"].dt.time < pred_time
        uvxy_morning = uvxy_bars[uvxy_mask]
        if len(uvxy_morning) > 0:
            features["uvxy_ret"] = (uvxy_morning.iloc[-1]["c"] - uvxy_morning.iloc[0]["o"]) / uvxy_morning.iloc[0]["o"]
            features["uvxy_abs_ret"] = abs(features["uvxy_ret"])
        else:
            features["uvxy_ret"] = 0
            features["uvxy_abs_ret"] = 0
    else:
        features["uvxy_ret"] = 0
        features["uvxy_abs_ret"] = 0

    # Options features (IV surface)
    if not chain.empty:
        _compute_options_features(features, chain, today_open, pred_time_min)
    else:
        for k in ["atm_call_iv", "atm_put_iv", "iv_skew", "pc_ratio", "total_opt_vol",
                   "iv_surface_level", "iv_smile_slope", "iv_smile_curvature",
                   "iv_range", "iv_wing_asymmetry", "net_gamma_proxy", "iv_velocity"]:
            features[k] = 0

    return features


def _compute_options_features(features: dict, chain, spot: float, pred_time_min: int):
    """Compute IV surface features from options chain."""
    pred_time = time(pred_time_min // 60, pred_time_min % 60)

    if "ts" in chain.columns:
        mask = chain["ts"].dt.time < pred_time
        recent = chain[mask]
    else:
        recent = chain

    if recent.empty:
        return

    last_prices = recent.groupby(["strike", "cp"]).last().reset_index()

    atm_range = 3
    atm_mask = abs(last_prices["strike"] - spot) <= atm_range
    calls = last_prices[(last_prices["cp"] == "C") & atm_mask]
    puts = last_prices[(last_prices["cp"] == "P") & atm_mask]

    # Brenner-Subrahmanyam IV approximation
    hours_to_close = (960 - pred_time_min) / 60.0
    T = max(hours_to_close / (252 * 6.5), 1e-6)

    def _approx_iv(price, strike, spot, cp):
        if price <= 0.01:
            return 0
        intrinsic = max(0, spot - strike) if cp == "C" else max(0, strike - spot)
        time_val = max(price - intrinsic, 0.01)
        return time_val * np.sqrt(2 * np.pi / T) / spot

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

    otm_puts = last_prices[(last_prices["cp"] == "P") & (last_prices["strike"] < spot - 3)]
    otm_calls = last_prices[(last_prices["cp"] == "C") & (last_prices["strike"] > spot + 3)]
    put_iv_med = np.median([_approx_iv(r["c"], r["strike"], spot, "P") for _, r in otm_puts.iterrows()]) if len(otm_puts) > 0 else 0
    call_iv_med = np.median([_approx_iv(r["c"], r["strike"], spot, "C") for _, r in otm_calls.iterrows()]) if len(otm_calls) > 0 else 0
    features["iv_skew"] = float(put_iv_med - call_iv_med) if put_iv_med > 0 and call_iv_med > 0 else 0

    if "vol" in last_prices.columns:
        put_vol = last_prices[last_prices["cp"] == "P"]["vol"].sum()
        call_vol = last_prices[last_prices["cp"] == "C"]["vol"].sum()
        features["pc_ratio"] = float(put_vol / call_vol) if call_vol > 0 else 1.0
        features["total_opt_vol"] = float(put_vol + call_vol)
    else:
        features["pc_ratio"] = 1.0
        features["total_opt_vol"] = 0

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
        iv = np.array([x[1] for x in all_otm])

        features["iv_surface_level"] = float(np.mean(iv))
        features["iv_range"] = float(np.max(iv) - np.min(iv))

        if len(m) >= 2:
            coeffs = np.polyfit(m, iv, 1)
            features["iv_smile_slope"] = float(coeffs[0])
        else:
            features["iv_smile_slope"] = 0

        if len(m) >= 3:
            coeffs2 = np.polyfit(m, iv, 2)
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
            for (_, r), (_, iv_val) in zip(last_prices.iterrows(), [(0, x[1]) for x in all_otm])
        ) if T > 0 else 0
        features["net_gamma_proxy"] = float(gamma_sum)
    else:
        for k in ["iv_surface_level", "iv_smile_slope", "iv_smile_curvature",
                   "iv_range", "iv_wing_asymmetry", "net_gamma_proxy"]:
            features[k] = 0

    features["iv_velocity"] = 0


# ─── Live Trader ─────────────────────────────────────────────────────────────

class IVSurfLiveTrader:
    """Async live trader for IV-Surface intraday strategy on MES."""

    def __init__(self, dry_run: bool = True):
        self.dry_run = dry_run
        self.model = None
        self.scaler = None
        self.feature_cols = SEED_CONFIG.get("features", [])
        self.config = GENE_CONFIG
        self.position = 0
        self.entry_price = None
        self.today_signal = None
        self._eod_done = False
        self.consecutive_losses = 0
        self.cooldown_until = None

    async def initialize(self):
        """Load model."""
        logger.info(f"[IVS] Initializing (dry_run={self.dry_run})")

        if MODEL_FILE.exists():
            try:
                with open(MODEL_FILE, "rb") as f:
                    saved = pickle.load(f)
                self.model = saved.get("model")
                self.scaler = saved.get("scaler")
                self.feature_cols = saved.get("feature_cols", self.feature_cols)
                logger.info(f"[IVS] Loaded model ({len(self.feature_cols)} features)")
            except Exception as e:
                logger.warning(f"[IVS] Failed to load model: {e}")

        if self.model is None:
            logger.info("[IVS] No model cached — will need training first")

        pool = _load_pool()
        pool.update({
            "status": "initialized",
            "dry_run": self.dry_run,
            "config": self.config,
            "model_loaded": self.model is not None,
        })
        _save_pool(pool)

    async def _wait_until(self, target_min: int):
        """Sleep until target time (minutes from midnight ET)."""
        while True:
            now = datetime.now(ET)
            current = now.hour * 60 + now.minute
            if current >= target_min:
                break
            wait = (target_min - current) * 60 - now.second
            await asyncio.sleep(max(1, min(wait, 60)))

    def _is_trading_day(self) -> bool:
        now = datetime.now(ET)
        return now.weekday() < 5

    async def generate_signal(self) -> dict | None:
        """Fetch live data, compute features, run model."""
        import pandas as pd

        today = datetime.now(ET).date()
        logger.info(f"[IVS] Generating signal for {today}")

        spy_bars = _fetch_spy_bars(today)
        if spy_bars.empty:
            logger.warning("[IVS] No SPY bars available")
            return None

        uvxy_bars = _fetch_uvxy_bars(today)
        spy_open = float(spy_bars.iloc[0]["o"])
        chain = _fetch_options_chain(today, spy_open)

        yesterday = today - timedelta(days=1)
        while yesterday.weekday() >= 5:
            yesterday -= timedelta(days=1)
        prev_bars = _fetch_spy_bars(yesterday)
        prev_close = float(prev_bars.iloc[-1]["c"]) if not prev_bars.empty else spy_open

        prev_stats = {}
        if not prev_bars.empty:
            prev_open = float(prev_bars.iloc[0]["o"])
            prev_stats["ret"] = (float(prev_bars.iloc[-1]["c"]) - prev_open) / prev_open
            prev_stats["range"] = (float(prev_bars["h"].max()) - float(prev_bars["l"].min())) / prev_open

        features = compute_live_features(
            spy_bars, uvxy_bars, chain, prev_close, prev_stats, PRED_TIME_MIN
        )

        if not features:
            logger.warning("[IVS] Feature computation failed")
            return None

        if self.model is None:
            logger.info("[IVS] No model — features computed but no prediction")
            return {"action": "no_model", "features": features, "spy_price": spy_open}

        X = pd.DataFrame([features])[self.feature_cols]
        if self.scaler is not None:
            X_scaled = self.scaler.transform(X)
        else:
            X_scaled = X.values

        prob = float(self.model.predict_proba(X_scaled)[0, 1])
        pred = 1 if prob >= 0.5 else 0

        conf_threshold = self.config.get("confidence_threshold", 0.52)
        if pred == 1 and prob < conf_threshold:
            logger.info(f"[IVS] Signal filtered: prob={prob:.3f} < {conf_threshold}")
            return {"action": "filtered", "prob": prob, "pred": pred}
        if pred == 0 and (1 - prob) < conf_threshold:
            logger.info(f"[IVS] Signal filtered: prob={prob:.3f}")
            return {"action": "filtered", "prob": prob, "pred": pred}

        if self.cooldown_until and today < self.cooldown_until:
            logger.info(f"[IVS] In cooldown until {self.cooldown_until}")
            return {"action": "cooldown", "prob": prob, "until": str(self.cooldown_until)}

        signal = {
            "action": "trade",
            "pred": pred,
            "direction": "LONG" if pred == 1 else "SHORT",
            "prob": prob,
            "spy_price": spy_open,
            "features": features,
            "date": today.isoformat(),
        }
        logger.info(f"[IVS] Signal: {signal['direction']} (prob={prob:.3f})")
        return signal

    async def run(self):
        """Main loop — signal at 10:00 AM, flatten at 3:55 PM."""
        await self.initialize()

        while True:
            now = datetime.now(ET)
            if not self._is_trading_day():
                logger.info("[IVS] Weekend — sleeping until Monday")
                await asyncio.sleep(3600)
                continue

            self._eod_done = False
            self.today_signal = None

            # Wait for 10:00 AM
            await self._wait_until(PRED_TIME_MIN)
            signal = await self.generate_signal()
            self.today_signal = signal

            if signal and signal.get("action") == "trade":
                logger.info(f"[IVS] Signal: {signal['direction']} (prob={signal['prob']:.3f})")
                _log_signal(signal)
                if not self.dry_run:
                    # Execute trade via your broker integration
                    logger.info("[IVS] Execute trade here (broker integration required)")
                self.position = 1 if signal["direction"] == "LONG" else -1
                self.entry_price = signal["spy_price"]

            # Wait for 3:55 PM — flatten
            await self._wait_until(CLOSE_TIME_MIN)
            if self.position != 0:
                logger.info("[IVS] Flattening position at close")
                self.position = 0
                self.entry_price = None

            # Sleep until next day
            await asyncio.sleep(600)


async def main():
    trader = IVSurfLiveTrader(dry_run=DRY_RUN)
    await trader.run()


if __name__ == "__main__":
    asyncio.run(main())
