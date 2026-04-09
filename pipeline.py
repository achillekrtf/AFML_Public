"""
Full pipeline: Advances in Financial Machine Learning methods applied to SPY.
Implements triple barrier labeling with VIX-adaptive thresholds, meta labeling,
purged walk-forward CV, RF+XGBoost ensemble, and realistic backtesting.

Run: python pipeline.py
Output: figures/ directory with all visualizations
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from xgboost import XGBClassifier
import os

# ── Configuration ─────────────────────────────────────────────────────────────
TICKER = "SPY"
START = "2010-01-01"
END = "2023-12-31"
SEED = 42
HORIZON = 21
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(SEED)


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA DOWNLOAD
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 1: Downloading data")
print("=" * 60)

df = yf.download(TICKER, start=START, end=END, auto_adjust=True, progress=False)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
df.columns = ["open", "high", "low", "close", "volume"]
df["returns"] = df["close"].pct_change()
df.dropna(inplace=True)
print(f"Downloaded {len(df)} trading days for {TICKER}")

# Download VIX for adaptive barriers
vix_df = yf.download("^VIX", start=START, end=END, auto_adjust=True, progress=False)
if isinstance(vix_df.columns, pd.MultiIndex):
    vix_df.columns = vix_df.columns.get_level_values(0)
vix_df = vix_df[["Close"]].rename(columns={"Close": "vix"})
df = df.join(vix_df["vix"], how="left")
df["vix"] = df["vix"].ffill().bfill()
print(f"VIX data joined — median VIX: {df['vix'].median():.1f}")

# Plot: price and returns
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
axes[0].plot(df.index, df["close"], color="#1f77b4", linewidth=0.8)
axes[0].set_title(f"{TICKER} Closing Price", fontsize=14, fontweight="bold")
axes[0].set_ylabel("Price ($)")
axes[0].grid(True, alpha=0.3)
axes[1].plot(df.index, df["returns"], color="#2ca02c", linewidth=0.4, alpha=0.7)
axes[1].set_title("Daily Returns", fontsize=14, fontweight="bold")
axes[1].set_ylabel("Return")
axes[1].axhline(0, color="black", linewidth=0.5)
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_price_returns.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  -> Saved 01_price_returns.png")


# ══════════════════════════════════════════════════════════════════════════════
# 2. FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 2: Feature Engineering")
print("=" * 60)


def add_technical_features(data):
    """12 technical features: trend, momentum, volatility, microstructure, volume."""
    d = data.copy()
    d["sma_5"] = d["close"].rolling(5).mean()
    d["sma_20"] = d["close"].rolling(20).mean()
    d["sma_50"] = d["close"].rolling(50).mean()
    d["close_to_sma20"] = d["close"] / d["sma_20"] - 1
    d["sma5_to_sma20"] = d["sma_5"] / d["sma_20"] - 1
    d["volatility_20"] = d["returns"].rolling(20).std()
    d["momentum_5"] = d["close"].pct_change(5)
    d["momentum_20"] = d["close"].pct_change(20)
    delta = d["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    d["rsi_14"] = 100 - (100 / (1 + rs))
    d["abs_return"] = d["returns"].abs()
    d["range_pct"] = (d["high"] - d["low"]) / d["close"]
    d["close_position"] = (d["close"] - d["low"]) / (d["high"] - d["low"])
    d["close_position"] = d["close_position"].fillna(0.5)
    d["gap"] = d["open"] / d["close"].shift(1) - 1
    d["volume_sma20"] = d["volume"].rolling(20).mean()
    d["volume_ratio"] = d["volume"] / d["volume_sma20"]
    d["volume_direction"] = d["volume_ratio"] * np.sign(d["returns"])
    return d


df = add_technical_features(df)
feature_cols = [
    "close_to_sma20", "sma5_to_sma20", "volatility_20",
    "momentum_5", "momentum_20", "rsi_14", "abs_return",
    "range_pct", "close_position", "gap", "volume_ratio", "volume_direction"
]
df.dropna(inplace=True)
print(f"Features: {feature_cols}")
print(f"Dataset after feature engineering: {len(df)} rows")


# ══════════════════════════════════════════════════════════════════════════════
# 3. TRIPLE BARRIER METHOD WITH VIX-ADAPTIVE THRESHOLDS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 3: Triple Barrier Method (VIX-Adaptive)")
print("=" * 60)


def triple_barrier_label(data, horizon=21, pt_mult=1.5, sl_mult=1.5,
                         pt_mult_arr=None, sl_mult_arr=None):
    """
    Triple Barrier Method (Lopez de Prado, AFML Chapter 3).

    If pt_mult_arr / sl_mult_arr are provided (arrays), they override
    the scalar multipliers on a per-row basis (e.g. VIX-adaptive).
    """
    close = data["close"].values
    vol = data["volatility_20"].values
    labels = np.zeros(len(data))
    touch_type = []

    for i in range(len(data) - horizon):
        entry_price = close[i]
        daily_vol = vol[i]

        if np.isnan(daily_vol) or daily_vol == 0:
            labels[i] = 0
            touch_type.append("vertical")
            continue

        pt = pt_mult_arr[i] if pt_mult_arr is not None else pt_mult
        sl = sl_mult_arr[i] if sl_mult_arr is not None else sl_mult

        upper = entry_price * (1 + pt * daily_vol)
        lower = entry_price * (1 - sl * daily_vol)

        label = 0
        barrier = "vertical"
        for j in range(1, horizon + 1):
            if i + j >= len(close):
                break
            if close[i + j] >= upper:
                label = 1
                barrier = "upper"
                break
            elif close[i + j] <= lower:
                label = -1
                barrier = "lower"
                break

        labels[i] = label
        touch_type.append(barrier)

    for _ in range(len(data) - len(touch_type)):
        touch_type.append("vertical")
        labels[len(touch_type) - 1] = 0

    return labels, touch_type


# VIX-Adaptive Asymmetric Barriers
# Expanding median avoids look-ahead bias — each day only sees past VIX
vix_expanding_median = df["vix"].expanding(min_periods=60).median()
high_vix = (df["vix"] >= vix_expanding_median).values

PT_HIGH_VIX, SL_HIGH_VIX = 2.0, 1.0   # wide PT, tight SL
PT_LOW_VIX,  SL_LOW_VIX  = 1.5, 1.5   # balanced

pt_mult_arr = np.where(high_vix, PT_HIGH_VIX, PT_LOW_VIX)
sl_mult_arr = np.where(high_vix, SL_HIGH_VIX, SL_LOW_VIX)

print(f"High-VIX days: {high_vix.sum()} (PT={PT_HIGH_VIX}, SL={SL_HIGH_VIX})")
print(f"Low-VIX days:  {(~high_vix).sum()} (PT={PT_LOW_VIX}, SL={SL_LOW_VIX})")

labels, touch_types = triple_barrier_label(
    df, horizon=HORIZON, pt_mult_arr=pt_mult_arr, sl_mult_arr=sl_mult_arr
)
df["tb_label"] = labels.astype(int)

label_counts = df["tb_label"].value_counts().sort_index()
print(f"Label distribution:")
print(f"  -1 (stop-loss):     {label_counts.get(-1, 0)}")
print(f"   0 (timeout):       {label_counts.get(0, 0)}")
print(f"   1 (profit-taking): {label_counts.get(1, 0)}")

# Triple Barrier example visualization
fig, ax = plt.subplots(figsize=(12, 5))
example_idx = None
for idx_pos in range(200, len(df) - 25):
    if df["tb_label"].iloc[idx_pos] != 0:
        example_idx = idx_pos
        break
if example_idx is None:
    example_idx = 200

window = slice(example_idx, example_idx + 23)
example_close = df["close"].iloc[window]
entry_price = df["close"].iloc[example_idx]
daily_vol = df["volatility_20"].iloc[example_idx]
example_pt = pt_mult_arr[example_idx]
example_sl = sl_mult_arr[example_idx]

ax.plot(range(len(example_close)), example_close.values, "b-o", linewidth=2, markersize=4, label="Price path")
ax.axhline(entry_price * (1 + example_pt * daily_vol), color="green", linestyle="--", linewidth=2,
           label=f"Upper barrier (PT, mult={example_pt:.1f})")
ax.axhline(entry_price * (1 - example_sl * daily_vol), color="red", linestyle="--", linewidth=2,
           label=f"Lower barrier (SL, mult={example_sl:.1f})")
ax.axvline(HORIZON, color="orange", linestyle=":", linewidth=2, label="Vertical barrier")
ax.axhline(entry_price, color="gray", linestyle="-", linewidth=1, alpha=0.5, label="Entry price")
ax.fill_between(range(len(example_close)),
                entry_price * (1 + example_pt * daily_vol),
                entry_price * (1 - example_sl * daily_vol),
                alpha=0.08, color="blue")
ax.set_title("Triple Barrier Method — Example (VIX-Adaptive)", fontsize=14, fontweight="bold")
ax.set_xlabel("Days after entry")
ax.set_ylabel("Price ($)")
ax.legend(loc="best", fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_triple_barrier.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  -> Saved 02_triple_barrier.png")

# Label distribution
fig, ax = plt.subplots(figsize=(6, 4))
colors = ["#e74c3c", "#f39c12", "#27ae60"]
bars = ax.bar(["Stop-Loss (-1)", "Timeout (0)", "Profit-Taking (1)"],
              [label_counts.get(-1, 0), label_counts.get(0, 0), label_counts.get(1, 0)],
              color=colors, edgecolor="black", linewidth=0.5)
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2., height + 20,
            f"{int(height)}", ha="center", va="bottom", fontweight="bold")
ax.set_title("Triple Barrier Label Distribution (VIX-Adaptive)", fontsize=13, fontweight="bold")
ax.set_ylabel("Count")
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_label_distribution.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  -> Saved 03_label_distribution.png")


# ══════════════════════════════════════════════════════════════════════════════
# 4. META LABELING
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 4: Meta Labeling")
print("=" * 60)


def create_primary_model_signal(data):
    """Primary model: SMA5 / SMA20 crossover."""
    return np.where(data["sma_5"] > data["sma_20"], 1, -1)


def meta_label(primary_signal, true_label, forward_returns=None):
    """
    Meta Labeling (Lopez de Prado, AFML Chapter 3).
    Meta label = 1 if primary model was correct, 0 otherwise.
    Timeout rescue: if forward return matches primary signal direction.
    """
    meta = np.zeros(len(primary_signal))
    for i in range(len(primary_signal)):
        if true_label[i] == 0:
            if forward_returns is not None and i < len(forward_returns):
                ret = forward_returns[i]
                if not np.isnan(ret) and ret != 0 and np.sign(primary_signal[i]) == np.sign(ret):
                    meta[i] = 1
                else:
                    meta[i] = 0
            else:
                meta[i] = 0
        elif np.sign(primary_signal[i]) == np.sign(true_label[i]):
            meta[i] = 1
        else:
            meta[i] = 0
    return meta.astype(int)


df["primary_signal"] = create_primary_model_signal(df)
df["forward_return"] = df["close"].pct_change(HORIZON).shift(-HORIZON)
df["meta_label"] = meta_label(
    df["primary_signal"].values, df["tb_label"].values,
    forward_returns=df["forward_return"].values,
)

meta_counts = df["meta_label"].value_counts().sort_index()
print(f"Meta label distribution:")
print(f"  0 (don't trade): {meta_counts.get(0, 0)}")
print(f"  1 (trade):       {meta_counts.get(1, 0)}")

# Meta labeling schema
fig, ax = plt.subplots(figsize=(10, 5))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)
ax.axis("off")
ax.set_title("Meta Labeling Schema", fontsize=16, fontweight="bold", pad=20)
boxes = {
    "Primary Model\n(SMA Crossover)": (1.5, 4, "#3498db"),
    "Side\n(Buy / Sell)": (5, 4, "#2ecc71"),
    "Meta Model\n(RF + XGBoost)": (5, 1.5, "#e67e22"),
    "Size\n(Probability)": (8.5, 1.5, "#e74c3c"),
    "Triple Barrier\nLabels": (1.5, 1.5, "#9b59b6"),
}
for text, (x, y, color) in boxes.items():
    rect = mpatches.FancyBboxPatch((x - 0.9, y - 0.5), 1.8, 1.0,
                                    boxstyle="round,pad=0.1",
                                    facecolor=color, alpha=0.8, edgecolor="black")
    ax.add_patch(rect)
    ax.text(x, y, text, ha="center", va="center", fontsize=9, fontweight="bold", color="white")
arrow_props = dict(arrowstyle="->", color="black", linewidth=1.5)
ax.annotate("", xy=(4.1, 4), xytext=(2.4, 4), arrowprops=arrow_props)
ax.annotate("", xy=(4.1, 1.5), xytext=(2.4, 1.5), arrowprops=arrow_props)
ax.annotate("", xy=(5, 3.3), xytext=(5, 2.2), arrowprops=arrow_props)
ax.annotate("", xy=(7.6, 1.5), xytext=(5.9, 1.5), arrowprops=arrow_props)
ax.text(3.2, 4.4, "direction", fontsize=8, fontstyle="italic", ha="center")
ax.text(3.2, 1.9, "true labels", fontsize=8, fontstyle="italic", ha="center")
ax.text(5.4, 2.7, "features +\nside", fontsize=8, fontstyle="italic", ha="center")
ax.text(6.8, 1.9, "confidence", fontsize=8, fontstyle="italic", ha="center")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "04_meta_labeling_schema.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  -> Saved 04_meta_labeling_schema.png")


# ══════════════════════════════════════════════════════════════════════════════
# 5. PURGED WALK-FORWARD CROSS-VALIDATION
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 5: Purged Walk-Forward Cross-Validation")
print("=" * 60)


def purged_expanding_window_cv(n_samples, n_splits=5, embargo_pct=0.01):
    """Purged Expanding Window CV (Lopez de Prado, AFML Chapter 7)."""
    splits = []
    test_size = n_samples // n_splits
    embargo_size = int(n_samples * embargo_pct)
    for i in range(1, n_splits):
        test_start = i * test_size
        test_end = min((i + 1) * test_size, n_samples)
        train_end = max(0, test_start - embargo_size)
        if train_end <= 0:
            continue
        train_idx = np.arange(0, train_end)
        test_idx = np.arange(test_start, test_end)
        if len(train_idx) > 0 and len(test_idx) > 0:
            splits.append((train_idx, test_idx))
    return splits


splits = purged_expanding_window_cv(len(df), n_splits=5, embargo_pct=0.02)
print(f"Number of CV splits: {len(splits)}")
for i, (train_idx, test_idx) in enumerate(splits):
    print(f"  Split {i + 1}: train={len(train_idx):,}, test={len(test_idx):,}, "
          f"embargo gap={test_idx[0] - train_idx[-1] - 1} days")

# CV timeline visualization
fig, ax = plt.subplots(figsize=(12, 4))
colors_train = "#3498db"
colors_test = "#e74c3c"
colors_embargo = "#f39c12"
n = len(df)
for i, (train_idx, test_idx) in enumerate(splits):
    y = len(splits) - i
    ax.barh(y, len(train_idx) / n, left=train_idx[0] / n, height=0.6,
            color=colors_train, alpha=0.7, edgecolor="black", linewidth=0.5)
    embargo_start = train_idx[-1] / n
    embargo_width = (test_idx[0] - train_idx[-1]) / n
    ax.barh(y, embargo_width, left=embargo_start, height=0.6,
            color=colors_embargo, alpha=0.7, edgecolor="black", linewidth=0.5)
    ax.barh(y, len(test_idx) / n, left=test_idx[0] / n, height=0.6,
            color=colors_test, alpha=0.7, edgecolor="black", linewidth=0.5)
ax.set_yticks(range(1, len(splits) + 1))
ax.set_yticklabels([f"Split {len(splits) - i}" for i in range(len(splits))])
ax.set_xlabel("Timeline (normalized)", fontsize=11)
ax.set_title("Purged Walk-Forward Cross-Validation", fontsize=14, fontweight="bold")
legend_elements = [
    mpatches.Patch(facecolor=colors_train, alpha=0.7, label="Train"),
    mpatches.Patch(facecolor=colors_embargo, alpha=0.7, label="Embargo (purge gap)"),
    mpatches.Patch(facecolor=colors_test, alpha=0.7, label="Test"),
]
ax.legend(handles=legend_elements, loc="upper right", fontsize=9)
ax.grid(True, alpha=0.3, axis="x")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "05_walk_forward_cv.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  -> Saved 05_walk_forward_cv.png")


# ══════════════════════════════════════════════════════════════════════════════
# 6. MODEL TRAINING — RF + XGBoost Ensemble
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 6: Model Training (RF + XGBoost Ensemble)")
print("=" * 60)

meta_feature_cols = feature_cols + ["primary_signal"]
X = df[meta_feature_cols].values
y = df["meta_label"].values

train_idx, test_idx = splits[-1]
X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print(f"Training set: {len(X_train):,} samples")
print(f"Test set:     {len(X_test):,} samples")

rf = RandomForestClassifier(
    n_estimators=200, max_depth=6, min_samples_leaf=30,
    max_features="sqrt", random_state=SEED, n_jobs=-1
)
rf.fit(X_train, y_train)
rf_proba_test = rf.predict_proba(X_test)[:, 1]

xgb = XGBClassifier(
    n_estimators=200, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=30,
    random_state=SEED, use_label_encoder=False,
    eval_metric="logloss", verbosity=0,
)
xgb.fit(X_train, y_train)
xgb_proba_test = xgb.predict_proba(X_test)[:, 1]

ensemble_proba_test = 0.5 * rf_proba_test + 0.5 * xgb_proba_test
print(f"Ensemble accuracy: {accuracy_score(y_test, (ensemble_proba_test >= 0.5).astype(int)):.2%}")

# Threshold optimization via CV
print("\n--- Threshold Optimization (on CV splits, NOT test set) ---")


def backtest_sharpe_for_threshold(returns, primary_signal, meta_proba, threshold, tc=0.0005):
    raw_pos = np.where(
        (primary_signal == 1) & (meta_proba >= threshold), meta_proba, 0.0
    )
    raw_pos = pd.Series(raw_pos)
    position = raw_pos.shift(1).fillna(0)
    pos_change = position.diff().abs().fillna(0)
    strat_ret = returns * position - tc * pos_change
    if strat_ret.std() > 0:
        return (strat_ret.mean() / strat_ret.std()) * np.sqrt(252)
    return 0.0


thresholds = np.arange(0.30, 0.56, 0.02)
cv_sharpes_by_threshold = {t: [] for t in thresholds}

for tr_idx, te_idx in splits[:-1]:
    rf_cv = RandomForestClassifier(
        n_estimators=200, max_depth=6, min_samples_leaf=30,
        max_features="sqrt", random_state=SEED, n_jobs=-1
    )
    xgb_cv = XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=30,
        random_state=SEED, use_label_encoder=False,
        eval_metric="logloss", verbosity=0,
    )
    rf_cv.fit(X[tr_idx], y[tr_idx])
    xgb_cv.fit(X[tr_idx], y[tr_idx])
    ens_proba = (0.5 * rf_cv.predict_proba(X[te_idx])[:, 1]
                 + 0.5 * xgb_cv.predict_proba(X[te_idx])[:, 1])
    te_data = df.iloc[te_idx]
    for t in thresholds:
        s = backtest_sharpe_for_threshold(
            te_data["returns"].reset_index(drop=True),
            te_data["primary_signal"].reset_index(drop=True),
            pd.Series(ens_proba), t,
        )
        cv_sharpes_by_threshold[t].append(s)

mean_sharpes = {t: np.mean(v) for t, v in cv_sharpes_by_threshold.items()}
BEST_THRESHOLD = max(mean_sharpes, key=mean_sharpes.get)
print(f"Best threshold: {BEST_THRESHOLD:.2f} (mean CV Sharpe: {mean_sharpes[BEST_THRESHOLD]:.2f})")

# Plot threshold sweep
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(list(mean_sharpes.keys()), list(mean_sharpes.values()), "b-o", markersize=4)
ax.axvline(BEST_THRESHOLD, color="red", linestyle="--", label=f"Optimal: {BEST_THRESHOLD:.2f}")
ax.set_title("Threshold Optimization (CV Sharpe)", fontsize=14, fontweight="bold")
ax.set_xlabel("Meta Probability Threshold")
ax.set_ylabel("Mean CV Sharpe Ratio")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "09_threshold_optimization.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  -> Saved 09_threshold_optimization.png")

# Final predictions
ensemble_pred = (ensemble_proba_test >= BEST_THRESHOLD).astype(int)
ensemble_acc = accuracy_score(y_test, ensemble_pred)
print(f"\nFinal accuracy (threshold={BEST_THRESHOLD:.2f}): {ensemble_acc:.2%}")

# Feature importance
avg_imp = (rf.feature_importances_ + xgb.feature_importances_) / 2
feat_imp = pd.Series(avg_imp, index=meta_feature_cols).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(feat_imp.index, feat_imp.values, color="#3498db", edgecolor="black", linewidth=0.5)
ax.set_title("Feature Importance (RF + XGBoost Ensemble)", fontsize=14, fontweight="bold")
ax.set_xlabel("Importance (averaged)")
ax.grid(True, alpha=0.3, axis="x")
for bar, val in zip(bars, feat_imp.values):
    ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "06_feature_importance.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  -> Saved 06_feature_importance.png")

# Confusion matrix
ensemble_pred_50 = (ensemble_proba_test >= 0.50).astype(int)
cm = confusion_matrix(y_test, ensemble_pred_50)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Don't Trade (0)", "Trade (1)"],
            yticklabels=["Don't Trade (0)", "Trade (1)"])
ax.set_title("Confusion Matrix (threshold=0.50)", fontsize=13, fontweight="bold")
ax.set_ylabel("True Label")
ax.set_xlabel("Predicted Label")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "07_confusion_matrix.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  -> Saved 07_confusion_matrix.png")

# Cross-validated accuracy
print("\nCross-validated performance:")
cv_accuracies = []
for i, (tr_idx, te_idx) in enumerate(splits):
    rf_cv = RandomForestClassifier(
        n_estimators=200, max_depth=6, min_samples_leaf=30,
        max_features="sqrt", random_state=SEED, n_jobs=-1
    )
    xgb_cv = XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=30,
        random_state=SEED, use_label_encoder=False,
        eval_metric="logloss", verbosity=0,
    )
    rf_cv.fit(X[tr_idx], y[tr_idx])
    xgb_cv.fit(X[tr_idx], y[tr_idx])
    ens_proba = (0.5 * rf_cv.predict_proba(X[te_idx])[:, 1]
                 + 0.5 * xgb_cv.predict_proba(X[te_idx])[:, 1])
    cv_pred = (ens_proba >= BEST_THRESHOLD).astype(int)
    acc = accuracy_score(y[te_idx], cv_pred)
    cv_accuracies.append(acc)
    print(f"  Split {i + 1}: accuracy = {acc:.2%}")
print(f"  Mean: {np.mean(cv_accuracies):.2%} +/- {np.std(cv_accuracies):.2%}")


# ══════════════════════════════════════════════════════════════════════════════
# 7. BACKTEST — with Position Sizing
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 7: Backtest (Position Sizing)")
print("=" * 60)

test_data = df.iloc[test_idx].copy()
test_data["meta_pred"] = ensemble_pred
test_data["meta_proba"] = ensemble_proba_test

TC_PER_TRADE = 0.0005

# Position sizing: scale by meta probability
raw_position_sized = np.where(
    (test_data["primary_signal"].values == 1) & (ensemble_pred == 1),
    ensemble_proba_test, 0.0
)
test_data["position_sized"] = pd.Series(raw_position_sized, index=test_data.index).shift(1).fillna(0)

raw_position_binary = ((test_data["primary_signal"] == 1) & (test_data["meta_pred"] == 1)).astype(float)
test_data["position_binary"] = raw_position_binary.shift(1).fillna(0)

raw_primary_pos = (test_data["primary_signal"] == 1).astype(float)
test_data["primary_position"] = raw_primary_pos.shift(1).fillna(0)

test_data["sized_change"] = test_data["position_sized"].diff().abs().fillna(0)
test_data["binary_change"] = test_data["position_binary"].diff().abs().fillna(0)
test_data["primary_change"] = test_data["primary_position"].diff().abs().fillna(0)

test_data["strategy_return"] = (
    test_data["returns"] * test_data["position_sized"]
    - TC_PER_TRADE * test_data["sized_change"]
)
test_data["binary_return"] = (
    test_data["returns"] * test_data["position_binary"]
    - TC_PER_TRADE * test_data["binary_change"]
)
test_data["primary_only_return"] = (
    test_data["returns"] * test_data["primary_position"]
    - TC_PER_TRADE * test_data["primary_change"]
)
test_data["bh_return"] = test_data["returns"]

test_data["strategy_cum"] = (1 + test_data["strategy_return"]).cumprod()
test_data["binary_cum"] = (1 + test_data["binary_return"]).cumprod()
test_data["primary_cum"] = (1 + test_data["primary_only_return"]).cumprod()
test_data["bh_cum"] = (1 + test_data["bh_return"]).cumprod()


def max_drawdown(cum_returns):
    peak = cum_returns.expanding().max()
    return ((cum_returns - peak) / peak).min()


def calc_sharpe(returns):
    if returns.std() > 0:
        return (returns.mean() / returns.std()) * np.sqrt(252)
    return 0


strategy_total = test_data["strategy_cum"].iloc[-1] - 1
binary_total = test_data["binary_cum"].iloc[-1] - 1
primary_total = test_data["primary_cum"].iloc[-1] - 1
bh_total = test_data["bh_cum"].iloc[-1] - 1

strategy_sharpe = calc_sharpe(test_data["strategy_return"])
binary_sharpe = calc_sharpe(test_data["binary_return"])
primary_sharpe = calc_sharpe(test_data["primary_only_return"])
bh_sharpe = calc_sharpe(test_data["bh_return"])

strategy_mdd = max_drawdown(test_data["strategy_cum"])
binary_mdd = max_drawdown(test_data["binary_cum"])
primary_mdd = max_drawdown(test_data["primary_cum"])
bh_mdd = max_drawdown(test_data["bh_cum"])

active_days = test_data[test_data["position_sized"] > 0]
win_rate = (active_days["strategy_return"] > 0).mean() if len(active_days) > 0 else 0
avg_exposure = test_data["position_sized"].mean()
strategy_return_per_exposure = strategy_total / avg_exposure if avg_exposure > 0 else 0
strategy_sharpe_per_exposure = strategy_sharpe / avg_exposure if avg_exposure > 0 else 0

print(f"\n{'Metric':<25} {'Sized Meta':>14} {'Binary Meta':>14} {'Primary Only':>14} {'Buy & Hold':>12}")
print("-" * 81)
print(f"{'Total Return':<25} {strategy_total:>13.2%} {binary_total:>13.2%} {primary_total:>13.2%} {bh_total:>11.2%}")
print(f"{'Sharpe Ratio':<25} {strategy_sharpe:>14.2f} {binary_sharpe:>14.2f} {primary_sharpe:>14.2f} {bh_sharpe:>12.2f}")
print(f"{'Max Drawdown':<25} {strategy_mdd:>13.2%} {binary_mdd:>13.2%} {primary_mdd:>13.2%} {bh_mdd:>11.2%}")
print(f"{'Win Rate':<25} {win_rate:>13.2%}")
print(f"{'Avg Exposure':<25} {avg_exposure:>13.2%} {'':>14} {'':>14} {'100.00%':>12}")
print(f"{'Return / Exposure':<25} {strategy_return_per_exposure:>13.2%} {'':>14} {'':>14} {bh_total:>11.2%}")
print(f"{'Sharpe / Exposure':<25} {strategy_sharpe_per_exposure:>14.2f} {'':>14} {'':>14} {bh_sharpe:>12.2f}")

# Backtest curve
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(test_data.index, test_data["strategy_cum"], label="Meta + Position Sizing",
        color="#27ae60", linewidth=2)
ax.plot(test_data.index, test_data["binary_cum"], label="Meta Binary (no sizing)",
        color="#9b59b6", linewidth=1.5, linestyle=":")
ax.plot(test_data.index, test_data["primary_cum"], label="Primary Only",
        color="#e67e22", linewidth=1.5, linestyle="-.")
ax.plot(test_data.index, test_data["bh_cum"], label="Buy & Hold",
        color="#3498db", linewidth=1.5, linestyle="--")
ax.axhline(1, color="gray", linewidth=0.5, linestyle="-")
ax.set_title("Backtest: Position Sizing vs Binary vs Primary vs Buy & Hold", fontsize=13, fontweight="bold")
ax.set_ylabel("Cumulative Return")
ax.set_xlabel("Date")
ax.legend(fontsize=9, loc="upper left")
ax.grid(True, alpha=0.3)

textstr = (f"Sized Meta:   Sharpe {strategy_sharpe:.2f} | Return {strategy_total:.1%} | MDD {strategy_mdd:.1%}\n"
           f"Binary Meta:  Sharpe {binary_sharpe:.2f} | Return {binary_total:.1%} | MDD {binary_mdd:.1%}\n"
           f"Primary Only: Sharpe {primary_sharpe:.2f} | Return {primary_total:.1%} | MDD {primary_mdd:.1%}\n"
           f"Buy & Hold:   Sharpe {bh_sharpe:.2f} | Return {bh_total:.1%} | MDD {bh_mdd:.1%}\n"
           f"Avg exposure: {avg_exposure:.0%} | Threshold: {BEST_THRESHOLD:.2f}\n"
           f"Return/Exposure: {strategy_return_per_exposure:.1%} | Sharpe/Exposure: {strategy_sharpe_per_exposure:.2f}")
props = dict(boxstyle="round", facecolor="wheat", alpha=0.8)
ax.text(0.98, 0.03, textstr, transform=ax.transAxes, fontsize=8,
        verticalalignment="bottom", horizontalalignment="right",
        fontfamily="monospace", bbox=props)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "08_backtest_curve.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  -> Saved 08_backtest_curve.png")

print("\n" + "=" * 60)
print("Pipeline complete! All figures saved to figures/")
print("=" * 60)
