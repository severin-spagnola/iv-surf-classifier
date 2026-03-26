"""
Fetch historical SPY 0DTE options chain from Polygon and cache per-day.
Only morning bars (9:30-10:00). ±5 strikes, sequential, 4s interval.

Usage:
    POLYGON_API_KEY=xxx python3 fetch_options_cache.py
"""
from __future__ import annotations

import os
import sys
import time as tm
from datetime import date, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

ET = ZoneInfo("US/Eastern")
DATA_DIR = Path(os.environ.get("IV_SURF_DATA_DIR",
                str(Path(__file__).resolve().parent / "data")))
SPY_1M = DATA_DIR / "polygon_cache" / "SPY_1m.parquet"
CACHE_DIR = DATA_DIR / "option_chain_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

POLYGON_KEY = os.environ.get("POLYGON_API_KEY", "")
BASE = "https://api.polygon.io"
N_STRIKES = 5
START_DATE = date(2024, 3, 25)
INTERVAL = 4.0  # seconds between API calls


def _get(url: str, params: dict) -> dict:
    params = {**params, "apiKey": POLYGON_KEY}
    for attempt in range(4):
        try:
            r = requests.get(url, params=params, timeout=45)
            if r.status_code == 429:
                wait = 30 * (attempt + 1)
                print(f"      429 — sleeping {wait}s", flush=True)
                tm.sleep(wait)
                continue
            if r.status_code in (403, 500, 502, 503):
                tm.sleep(5)
                continue
            return r.json()
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            tm.sleep(10 * (attempt + 1))
    return {}


def fetch_day(d: date, atm: float) -> pd.DataFrame:
    atm_r = round(atm)
    strikes = [atm_r + i for i in range(-N_STRIKES, N_STRIKES + 1)]
    frames = []
    for strike in strikes:
        for cp in ["C", "P"]:
            ticker = f"O:SPY{d:%y%m%d}{cp}{int(round(strike * 1000)):08d}"
            data = _get(
                f"{BASE}/v2/aggs/ticker/{ticker}/range/1/minute/{d}/{d}",
                {"adjusted": "true", "sort": "asc", "limit": 50000},
            )
            rows = data.get("results", [])
            if not rows:
                tm.sleep(INTERVAL)
                continue
            df = pd.DataFrame(rows)
            df["ts"] = pd.to_datetime(df["t"], unit="ms") \
                .dt.tz_localize("UTC").dt.tz_convert(ET)
            df = df.rename(columns={"o": "o", "h": "h", "l": "l", "c": "c", "v": "vol"})
            t_col = df["ts"].dt.time
            df = df[(t_col >= time(9, 30)) & (t_col < time(10, 0))].copy()
            if df.empty:
                tm.sleep(INTERVAL)
                continue
            df["strike"] = strike
            df["cp"] = cp
            frames.append(df[["ts", "o", "h", "l", "c", "vol", "strike", "cp"]])
            tm.sleep(INTERVAL)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def main():
    if not POLYGON_KEY:
        print("ERROR: Set POLYGON_API_KEY env var")
        sys.exit(1)

    print("Loading SPY opens...", flush=True)
    spy = pd.read_parquet(SPY_1M)
    spy["ts"] = pd.to_datetime(spy["timestamp"])
    if spy["ts"].dt.tz is None:
        spy["ts"] = spy["ts"].dt.tz_localize(ET)
    else:
        spy["ts"] = spy["ts"].dt.tz_convert(ET)
    spy["date"] = spy["ts"].dt.date
    spy_opens = spy.groupby("date")["open"].first().to_dict()

    days = sorted(d for d in spy_opens if d >= START_DATE)
    cached = {f.stem for f in CACHE_DIR.iterdir() if f.suffix == ".parquet"}
    todo = [d for d in days if d.isoformat() not in cached]
    print(f"To fetch: {len(todo)} (cached: {len(cached)})", flush=True)

    t0 = tm.time()
    for i, d in enumerate(todo):
        chain = fetch_day(d, spy_opens[d])
        if chain.empty:
            pd.DataFrame().to_parquet(CACHE_DIR / f"{d}.parquet")
        else:
            chain["ts_str"] = chain["ts"].dt.strftime("%Y-%m-%d %H:%M:%S%z")
            chain.drop(columns=["ts"], inplace=True)
            chain.to_parquet(CACHE_DIR / f"{d}.parquet", index=False)

        if (i + 1) % 5 == 0:
            elapsed = tm.time() - t0
            rate = (i + 1) / elapsed * 60
            eta = (len(todo) - i - 1) / rate if rate > 0 else 0
            print(f"  [{i+1}/{len(todo)}] {d} — "
                  f"{rate:.1f} days/min, ETA {eta:.0f}min", flush=True)

    print(f"\nDone: {len(todo)} days in {(tm.time()-t0)/60:.0f}min", flush=True)


if __name__ == "__main__":
    main()
