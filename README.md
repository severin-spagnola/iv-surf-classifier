# IV-Surf: Intraday MES Classifier Using IV Surface Features

A LightGBM binary classifier that predicts intraday MES (Micro E-mini S&P 500) futures direction using implied volatility surface features derived from the SPY 0DTE options chain.

## Strategy

- **Entry**: 10:00 AM ET daily
- **Exit**: 3:55 PM ET daily (no overnight hold)
- **Direction**: Long if model probability >= 0.52, short if < 0.48, flat otherwise
- **Instrument**: 1 MES contract ($5/point)
- **Commission**: $1.24 round-trip

## Features (34 total)

| Category | Features | Source |
|----------|----------|--------|
| **Gap** | gap_pct, gap_abs, gap_dir | SPY open vs prev close |
| **Previous day** | prev_day_ret, prev_day_abs_ret, prev_day_range | SPY daily |
| **Realized vol** | rvol_5d, rvol_10d, rvol_20d, vol_of_vol_10d | SPY daily rolling |
| **Calendar** | dow, is_friday, is_monday | Date |
| **Morning microstructure** | first_nm_ret, first_nm_abs_ret, vwap_dev, or_range, first_nm_vol, vol_acceleration, intraday_efficiency | SPY 1m 9:30-9:59 |
| **UVXY** | uvxy_ret, uvxy_abs_ret | UVXY 1m 9:30-9:59 |
| **IV surface** | atm_call_iv, atm_put_iv, iv_skew, pc_ratio, total_opt_vol, iv_surface_level, iv_smile_slope, iv_smile_curvature, iv_range, iv_wing_asymmetry, net_gamma_proxy, iv_velocity | SPY 0DTE options chain |

IV is approximated using the Brenner-Subrahmanyam method from option mid-prices.

## Walk-Forward Backtest Results

Monthly walk-forward: train on expanding window, predict next month, slide forward. **No shuffled CV.**

| Metric | Value |
|--------|-------|
| Period | Aug 2022 - Feb 2026 |
| Trades | 847 (467 long, 380 short) |
| Win rate | 48.8% |
| Total P&L | -$3,870 |
| Profit factor | 0.93 |
| Sharpe | -0.37 |
| Max drawdown | -$9,308 |
| Positive months | 17/43 (40%) |

**Conclusion: No out-of-sample edge.** The strategy was developed as a research exercise to test whether IV surface shape features predict intraday equity index direction. They do not, at least not with this feature set and approximation method.

### Breakdown: With vs Without Options Data

| Subset | Trades | WR | P&L | EV/trade |
|--------|--------|----|-----|----------|
| With options chain | 451 | 47.7% | -$1,339 | -$2.97 |
| Without options chain | 396 | 50.0% | -$2,531 | -$6.39 |

The IV surface features provide negligible lift. Price/volume microstructure features dominate importance but also lack predictive power.

## Data Leakage Audit

An independent audit identified and fixed a critical lookahead bias:

- **UVXY leak (fixed)**: The original training used today's UVXY close-to-close return as a feature at 10:00 AM, when that return isn't known until market close. Fixing this (using only the 9:30-9:59 AM morning return) collapsed the walk-forward from +$59,637 profit to -$3,870 loss. The entire apparent edge was the leak.
- **In-sample contamination (noted)**: The pre-trained model evaluated on its own training data showed 99.8% WR — textbook overfitting, flagged as reference only.
- **All other checks passed**: Morning bar filter is causal, rolling vol windows are backward-looking, walk-forward split is clean, labels don't leak into features.

## Architecture

```
iv-surf-classifier/
  live_trader.py           # Feature computation + live signal generation
  train_model.py           # Training pipeline (data loading, features, LightGBM)
  backtest.py              # Walk-forward + in-sample backtest engine
  fetch_options_cache.py   # Polygon API fetcher for SPY 0DTE options chains
  modal_fetch_and_train.py # Modal cloud runner (fetch + train + backtest)
  pool_seed.json           # Model hyperparameters and feature list
```

## Data Requirements

- **MES 1m bars**: Databento CSV (ts_event, open, high, low, close, volume, symbol)
- **SPY 1m bars**: Polygon parquet (timestamp, open, high, low, close, volume)
- **UVXY 1m bars**: Fetched from Polygon, cached as morning returns
- **SPY 0DTE options**: Fetched from Polygon per-strike 1m bars, cached per-day parquet
- **Polygon API key**: Required for options chain and UVXY data

## Usage

### Fetch historical options data
```bash
POLYGON_API_KEY=xxx python3 fetch_options_cache.py
```

### Train model
```bash
python3 train_model.py
```

### Run walk-forward backtest
```bash
python3 backtest.py
```

### Run everything on Modal (cloud)
```bash
modal run modal_fetch_and_train.py
```

### Live trading (dry run)
```bash
POLYGON_API_KEY=xxx python3 live_trader.py
```

## Requirements

- Python 3.12+
- lightgbm, scikit-learn, pandas, numpy, requests, pyarrow, scipy

## Lessons Learned

1. **UVXY daily return is not a causal feature at 10 AM** — you must use only the morning session return (9:30-9:59), not the full day.
2. **Brenner-Subrahmanyam IV approximation may be too crude** — real-time Greeks from an options data provider would be more accurate.
3. **Walk-forward is the only honest evaluation** — the in-sample backtest showed 99.8% WR vs 48.8% walk-forward. TimeSeriesSplit CV showed AUC ~0.49 (random).
4. **Options data availability is limited** — Polygon has SPY 0DTE 1m data from ~March 2024 onward, limiting the training window for IV features.
5. **Always audit for lookahead bias before celebrating results** — a single leaked feature turned a losing strategy into an apparent +$60K winner.
