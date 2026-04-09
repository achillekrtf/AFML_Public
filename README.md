# Advances in Financial Machine Learning — Applied to SPY

Implementation of key methods from Marcos Lopez de Prado's *Advances in Financial Machine Learning* (2018), with an original extension: **VIX-adaptive asymmetric triple barriers**.

Applied to **SPY** (S&P 500 ETF), 2010–2023.

---

## What This Project Does

Most ML approaches to stock prediction fail because they ignore how financial data actually works — labels are noisy, time series leak information across folds, and backtests are unrealistically optimistic.

This project implements Lopez de Prado's framework to address these problems, step by step:

| Step | Method | Why It Matters |
|------|--------|----------------|
| 1 | **Triple Barrier Labeling** | Structured labels that respect volatility instead of fixed-horizon returns |
| 2 | **VIX-Adaptive Barriers** | Asymmetric profit/loss thresholds based on market regime (my extension) |
| 3 | **Meta Labeling** | Decouples *direction* (simple model) from *confidence* (ML model) |
| 4 | **Purged Walk-Forward CV** | Time-respecting cross-validation with embargo gap to prevent leakage |
| 5 | **Ensemble Model** | RF + XGBoost blend with threshold optimized on Sharpe, not accuracy |
| 6 | **Realistic Backtest** | 1-day signal lag, transaction costs, probability-weighted position sizing |

---

## The VIX-Adaptive Triple Barrier — Original Contribution

Lopez de Prado's standard triple barrier uses symmetric, fixed multipliers. The problem: in high-volatility regimes, symmetric barriers generate too many timeouts (uninformative labels).

**My approach** adapts the barrier widths based on the VIX (CBOE Volatility Index):

```
High VIX (scared market):   PT = 2.0 x vol,  SL = 1.0 x vol   → let winners run, cut losses fast
Low VIX  (calm market):     PT = 1.5 x vol,  SL = 1.5 x vol   → balanced barriers
```

The regime threshold uses an **expanding median** of VIX (each day only sees past data — no look-ahead bias).

**Impact**: timeout labels drop from **22% to 2%**, meaning 98% of samples get a clear directional label instead of "I don't know."

<p align="center">
  <img src="figures/03_label_distribution.png" width="400" alt="Label distribution with VIX-adaptive barriers">
</p>

### Why VIX?

VIX directly measures implied volatility expectations. When VIX is elevated:
- Price swings are larger → profit targets should be wider to capture legitimate moves
- Reversals are sharper → stop-losses should be tighter to limit damage
- The asymmetry is the key insight: **not all volatility regimes deserve symmetric barriers**

---

## Results

The strategy achieves a **Sharpe ratio of 0.89** with only **36.5% average capital exposure** — meaning the rest is free for other uncorrelated strategies.

| Metric | Meta Strategy | Buy & Hold |
|--------|-------------|------------|
| Total Return | 16.7% | 27.4% |
| Sharpe Ratio | 0.89 | 0.58 |
| Max Drawdown | -8.9% | -24.5% |
| Avg Exposure | 36.5% | 100% |
| **Sharpe / Exposure** | **2.44** | **0.58** |

<p align="center">
  <img src="figures/08_backtest_curve.png" width="700" alt="Backtest results">
</p>

The raw return is lower than buy & hold — but per unit of capital deployed, the strategy is **4x more efficient** on a risk-adjusted basis. In a portfolio context, the 63.5% freed capital compounds this advantage.

### Honesty Check

- Without 1-day signal lag: Sharpe > 2.0 (unrealistic, look-ahead bias)
- With 1-day lag: Sharpe ~ 0.89 (honest)
- This gap is the #1 source of false alpha in financial ML papers

---

## Pipeline Overview

```
SPY Data (2010-2023) + VIX
        │
        ▼
Feature Engineering (12 technical features)
        │
        ▼
Triple Barrier Labeling ← VIX-Adaptive Asymmetric Thresholds
        │
        ▼
Primary Model (SMA5/SMA20 crossover) → direction (+1 / -1)
        │
        ▼
Meta Labeling: was the primary model correct? (1=yes, 0=no)
        │
        ▼
Purged Walk-Forward CV (4 splits, 2% embargo)
        │
        ▼
Ensemble: 50% Random Forest + 50% XGBoost
        │
        ▼
Threshold Optimization (maximize Sharpe on CV, not accuracy)
        │
        ▼
Backtest: 1-day lag + 5bps costs + position = meta probability
```

---

## Quick Start

```bash
# Clone
git clone https://github.com/achillekrtf/AFML_Public.git
cd AFML_Public

# Setup
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Run the notebook (interactive, with explanations)
jupyter notebook notebook.ipynb

# Or run the full pipeline (generates all figures)
python pipeline.py
```

### Example: Triple Barrier in 10 Lines

```python
for i in range(len(prices) - horizon):
    entry = prices[i]
    upper = entry * (1 + pt_mult * daily_vol[i])
    lower = entry * (1 - sl_mult * daily_vol[i])
    
    for j in range(1, horizon + 1):
        if prices[i + j] >= upper:
            labels[i] = +1; break      # profit-taking
        elif prices[i + j] <= lower:
            labels[i] = -1; break      # stop-loss
    # else: labels[i] = 0 (timeout)
```

### Example: VIX-Adaptive Thresholds

```python
# Expanding median avoids look-ahead bias
vix_median = vix.expanding(min_periods=60).median()
high_vix = vix >= vix_median

# Asymmetric barriers by regime
pt_mult = np.where(high_vix, 2.0, 1.5)  # wider PT in high vol
sl_mult = np.where(high_vix, 1.0, 1.5)  # tighter SL in high vol
```

### Example: Meta Labeling

```python
# Primary model says "buy" → did price actually go up?
# meta_label = 1 if primary was correct, 0 if wrong

# Meta model (RF + XGBoost) learns WHEN the primary model is right
# Output probability → position size (p=0.8 → 80% of capital)
```

---

## Key Design Decisions

**Why SMA crossover as the primary model?**
It's intentionally simple. Meta labeling works best when the primary model is interpretable and has decent recall — the meta model's job is to improve *precision* by filtering out bad signals. A complex primary model would make the meta layer redundant.

**Why optimize for Sharpe, not accuracy?**
A 51% accurate model can be highly profitable if it sizes positions correctly. Accuracy ignores the magnitude of wins vs losses. The optimal threshold (0.30) approves ~99% of trades — the value is in the continuous position sizing, not binary filtering.

**Why expanding window CV, not sliding?**
In finance, more training data is almost always better (markets evolve, but patterns compound). Expanding windows give later splits 4x more training data than early splits, matching how you'd actually deploy this in production.

**Why 1-day signal lag?**
You compute signals at market close on day *t*. The earliest you can trade is day *t+1*. Without this constraint, you're assuming you can act on information before you have it. This single constraint drops Sharpe from >2.0 to ~0.9.

---

## References

- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
  - Chapter 3: Triple Barrier Method, Meta Labeling
  - Chapter 7: Cross-Validation in Finance
  - Chapter 14: Backtesting
- CBOE VIX Index — regime detection for adaptive barriers

---

## License

MIT
