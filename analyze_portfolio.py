"""
analyze_portfolio.py — Risk Portfolio Visualization
Generates actuarial-style charts from the scored portfolio.
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

BASE_DIR = os.path.dirname(__file__)
OUT_DIR = os.path.join(BASE_DIR, "screenshots")
os.makedirs(OUT_DIR, exist_ok=True)

TIER_ORDER = ["Very Low", "Low", "Medium", "High", "Very High"]
TIER_COLORS = ["#2ecc71", "#27ae60", "#f39c12", "#e74c3c", "#8e44ad"]

df = pd.read_csv(os.path.join(BASE_DIR, "data", "scored_portfolio.csv"))
df["risk_tier"] = pd.Categorical(df["risk_tier"], categories=TIER_ORDER, ordered=True)

sns.set_theme(style="whitegrid", font_scale=1.05)

# --- 1. Risk Tier Distribution (bar) ---
fig, ax = plt.subplots(figsize=(8, 5))
counts = df["risk_tier"].value_counts().reindex(TIER_ORDER)
bars = ax.bar(TIER_ORDER, counts, color=TIER_COLORS, edgecolor="white", linewidth=1.2)
for bar, val in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 15,
            f"{val:,}", ha="center", va="bottom", fontweight="bold", fontsize=11)
ax.set_title("Risk Tier Distribution", fontsize=15, fontweight="bold", pad=12)
ax.set_ylabel("Policyholders")
ax.set_xlabel("Risk Tier")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "tier_distribution.png"), dpi=150)
plt.close()

# --- 2. Risk Score Histogram ---
fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(df["risk_score"], bins=40, kde=True, color="#3498db", ax=ax)
ax.axvline(df["risk_score"].mean(), color="#e74c3c", ls="--", lw=2,
           label=f"Mean: {df['risk_score'].mean():.1f}")
ax.legend(fontsize=11)
ax.set_title("Composite Risk Score Distribution", fontsize=15, fontweight="bold", pad=12)
ax.set_xlabel("Risk Score (1-100)")
ax.set_ylabel("Count")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "score_histogram.png"), dpi=150)
plt.close()

# --- 3. Factor Importance (horizontal bar) ---
from risk_model import WEIGHTS
fig, ax = plt.subplots(figsize=(8, 5))
factors = sorted(WEIGHTS.items(), key=lambda x: x[1], reverse=True)
names = [f.replace("_", " ").title() for f, _ in factors]
vals = [v for _, v in factors]
colors = sns.color_palette("viridis", len(factors))
ax.barh(names, vals, color=colors, edgecolor="white")
for i, v in enumerate(vals):
    ax.text(v + 0.005, i, f"{v:.0%}", va="center", fontweight="bold")
ax.set_title("Risk Factor Weights", fontsize=15, fontweight="bold", pad=12)
ax.set_xlabel("Weight")
ax.invert_yaxis()
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "factor_importance.png"), dpi=150)
plt.close()

# --- 4. Premium Distribution by Tier (box) ---
fig, ax = plt.subplots(figsize=(8, 5))
sns.boxplot(data=df, x="risk_tier", y="est_annual_premium", order=TIER_ORDER,
            hue="risk_tier", palette=TIER_COLORS, ax=ax, fliersize=2, legend=False)
ax.set_title("Estimated Annual Premium by Risk Tier", fontsize=15, fontweight="bold", pad=12)
ax.set_xlabel("Risk Tier")
ax.set_ylabel("Est. Annual Premium ($)")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "premium_distribution.png"), dpi=150)
plt.close()

print(f"Charts saved to {OUT_DIR}/")
for f in sorted(os.listdir(OUT_DIR)):
    if f.endswith(".png"):
        print(f"  - {f}")
