"""
IV-Surf Strategy Backtest
=========================
Walk-forward backtest: train on expanding window, predict next month, slide.
Also runs in-sample backtest with pre-trained model for comparison.

Entry: 10:00 AM ET, Exit: 3:55 PM ET.
Direction: prob >= 0.52 → long, prob < 0.48 → short, else flat.
MES $5/pt, $1.24 RT commission.
"""
from __future__ import annotations

import pickle
import warnings
from datetime import time
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# Import data loading + feature computation from train_model.py
from train_model import (
    FEATURE_COLS, load_mes_1m, get_mes_labels, load_spy_1m,
    load_uvxy_daily, load_options_cache, build_feature_matrix,
)

ET = ZoneInfo("US/Eastern")
MODEL_PATH = Path(__file__).resolve().parent / "iv_surf_model.pkl"

POINT_VALUE = 5.0       # $5 per MES point
COMMISSION = 1.24       # round-trip per contract
LONG_THRESH = 0.52
SHORT_THRESH = 0.48


# ─── Backtest engine ────────────────────────────────────────────────────────

def run_backtest(df: pd.DataFrame, preds: np.ndarray, probs: np.ndarray,
                 tag: str) -> pd.DataFrame:
    """
    Run backtest given predictions and probabilities.
    Returns trade-level DataFrame.
    """
    trades = []
    for i in range(len(df)):
        prob = probs[i]
        if prob >= LONG_THRESH:
            direction = 1
        elif prob < SHORT_THRESH:
            direction = -1
        else:
            continue  # flat

        entry = df.iloc[i]["entry_price"]
        exit_ = df.iloc[i]["exit_price"]
        pts = (exit_ - entry) * direction
        pnl = pts * POINT_VALUE - COMMISSION

        trades.append({
            "date": df.iloc[i]["date"],
            "direction": "LONG" if direction == 1 else "SHORT",
            "prob": prob,
            "entry": entry,
            "exit": exit_,
            "pts": pts,
            "pnl": pnl,
        })

    trades_df = pd.DataFrame(trades)
    if trades_df.empty:
        print(f"\n{'='*60}")
        print(f"  {tag}: NO TRADES")
        print(f"{'='*60}")
        return trades_df

    _print_report(trades_df, tag)
    return trades_df


def _print_report(trades: pd.DataFrame, tag: str):
    """Print backtest statistics."""
    n = len(trades)
    wins = trades[trades["pnl"] > 0]
    losses = trades[trades["pnl"] <= 0]
    wr = len(wins) / n if n else 0
    total_pnl = trades["pnl"].sum()
    gross_profit = wins["pnl"].sum() if len(wins) else 0
    gross_loss = abs(losses["pnl"].sum()) if len(losses) else 1
    pf = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    # Sharpe (daily P&L)
    daily_pnl = trades.groupby("date")["pnl"].sum()
    sharpe = (daily_pnl.mean() / daily_pnl.std() * np.sqrt(252)
              if daily_pnl.std() > 0 else 0)

    # Max drawdown
    equity = trades["pnl"].cumsum()
    peak = equity.cummax()
    dd = equity - peak
    max_dd = dd.min()

    # Direction breakdown
    longs = trades[trades["direction"] == "LONG"]
    shorts = trades[trades["direction"] == "SHORT"]

    print(f"\n{'='*60}")
    print(f"  {tag}")
    print(f"{'='*60}")
    dates = trades["date"]
    print(f"  Period: {dates.iloc[0]} → {dates.iloc[-1]}")
    print(f"  Trades: {n}  ({len(longs)} long, {len(shorts)} short)")
    print(f"  Win rate: {wr:.1%}")
    print(f"  Total P&L: ${total_pnl:,.2f}")
    print(f"  Avg P&L/trade: ${total_pnl/n:,.2f}")
    print(f"  Profit factor: {pf:.2f}")
    print(f"  Sharpe (ann): {sharpe:.2f}")
    print(f"  Max drawdown: ${max_dd:,.2f}")
    print(f"  Best trade: ${trades['pnl'].max():,.2f}")
    print(f"  Worst trade: ${trades['pnl'].min():,.2f}")

    if len(longs) > 0:
        l_wr = (longs["pnl"] > 0).mean()
        print(f"  Long WR: {l_wr:.1%} ({len(longs)} trades, ${longs['pnl'].sum():,.2f})")
    if len(shorts) > 0:
        s_wr = (shorts["pnl"] > 0).mean()
        print(f"  Short WR: {s_wr:.1%} ({len(shorts)} trades, ${shorts['pnl'].sum():,.2f})")

    # Monthly breakdown
    trades_copy = trades.copy()
    trades_copy["month"] = pd.to_datetime(trades_copy["date"]).dt.to_period("M")
    monthly = trades_copy.groupby("month").agg(
        trades=("pnl", "count"),
        pnl=("pnl", "sum"),
        wr=("pnl", lambda x: (x > 0).mean()),
    )
    print(f"\n  Monthly breakdown:")
    print(f"  {'Month':>10s} {'Trades':>6s} {'P&L':>10s} {'WR':>6s}")
    print(f"  {'-'*36}")
    for period, row in monthly.iterrows():
        print(f"  {str(period):>10s} {int(row['trades']):>6d} "
              f"${row['pnl']:>9,.2f} {row['wr']:>5.0%}")
    print(f"  {'-'*36}")
    pos_months = (monthly["pnl"] > 0).sum()
    neg_months = (monthly["pnl"] <= 0).sum()
    print(f"  {pos_months} positive months, {neg_months} negative months "
          f"({pos_months/(pos_months+neg_months):.0%} hit rate)")


# ─── Walk-forward ────────────────────────────────────────────────────────────

def walk_forward_backtest(df: pd.DataFrame) -> pd.DataFrame:
    """
    Walk-forward: train on expanding window, predict next month.
    Minimum 6 months training before first prediction.
    """
    print("\n" + "="*60)
    print("  WALK-FORWARD BACKTEST")
    print("="*60)

    df = df.copy()
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M")
    months = sorted(df["month"].unique())

    MIN_TRAIN_MONTHS = 6
    all_trades = []

    for i in range(MIN_TRAIN_MONTHS, len(months)):
        test_month = months[i]
        train_mask = df["month"] < test_month
        test_mask = df["month"] == test_month

        train_df = df[train_mask]
        test_df = df[test_mask]

        if len(train_df) < 50 or len(test_df) == 0:
            continue

        X_train = train_df[FEATURE_COLS].values.astype(np.float32)
        y_train = train_df["label"].values
        X_test = test_df[FEATURE_COLS].values.astype(np.float32)

        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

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
        model.fit(X_train_s, y_train)

        probs = model.predict_proba(X_test_s)[:, 1]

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
                "date": row["date"],
                "direction": "LONG" if direction == 1 else "SHORT",
                "prob": prob,
                "entry": row["entry_price"],
                "exit": row["exit_price"],
                "pts": pts,
                "pnl": pnl,
                "train_size": len(train_df),
                "month": str(test_month),
            })

    wf_trades = pd.DataFrame(all_trades)
    if wf_trades.empty:
        print("  No walk-forward trades generated!")
        return wf_trades

    _print_report(wf_trades, "WALK-FORWARD (out-of-sample)")
    return wf_trades


# ─── In-sample with pre-trained model ───────────────────────────────────────

def in_sample_backtest(df: pd.DataFrame) -> pd.DataFrame:
    """Run backtest using the pre-trained model on full period (in-sample reference)."""
    with open(MODEL_PATH, "rb") as f:
        saved = pickle.load(f)
    model = saved["model"]
    scaler = saved["scaler"]

    X = df[FEATURE_COLS].values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X_s = scaler.transform(X)

    probs = model.predict_proba(X_s)[:, 1]
    preds = (probs >= 0.5).astype(int)

    return run_backtest(df, preds, probs, "IN-SAMPLE (pre-trained model, full period)")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    # Load all data (reuses train_model.py functions)
    mes = load_mes_1m()
    labels = get_mes_labels(mes)
    spy = load_spy_1m()
    uvxy = load_uvxy_daily()
    options_cache = load_options_cache()
    df = build_feature_matrix(spy, labels, uvxy, options_cache)

    # Add entry/exit prices from labels
    label_lookup = labels.set_index("date")[["entry_price", "exit_price"]].to_dict("index")
    df["entry_price"] = df["date"].map(lambda d: label_lookup.get(d, {}).get("entry_price"))
    df["exit_price"] = df["date"].map(lambda d: label_lookup.get(d, {}).get("exit_price"))
    df = df.dropna(subset=["entry_price", "exit_price"]).reset_index(drop=True)

    print(f"\nDataset: {len(df)} days ({df['date'].iloc[0]} → {df['date'].iloc[-1]})")

    # 1) In-sample with pre-trained model
    is_trades = in_sample_backtest(df)

    # 2) Walk-forward (the real test)
    wf_trades = walk_forward_backtest(df)

    # Save trade logs
    out_dir = Path(__file__).resolve().parent
    if not is_trades.empty:
        is_trades.to_csv(out_dir / "backtest_insample_trades.csv", index=False)
    if not wf_trades.empty:
        wf_trades.to_csv(out_dir / "backtest_walkforward_trades.csv", index=False)
        print(f"\nTrade logs saved to {out_dir}")


if __name__ == "__main__":
    main()
