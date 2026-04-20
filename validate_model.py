"""
validate_model.py — Backtest the rule-based risk score against a synthetic
"observed claim" outcome, and compare to a logistic regression fit on the
same features. Produces calibration, ROC, lift, and gains charts.

The point isn't to claim the weights are right — it's to sanity-check that
a hand-tuned actuarial scorecard lines up with what a model trained on the
data would say. If they disagree heavily, either the weights are wrong or
the outcome model is.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.calibration import calibration_curve

from risk_model import compute_risk, assign_tier, WEIGHTS

BASE_DIR = os.path.dirname(__file__)
OUT_DIR = os.path.join(BASE_DIR, "screenshots")
os.makedirs(OUT_DIR, exist_ok=True)

RNG = np.random.default_rng(7)


def synthesize_outcomes(df):
    """
    Generate a synthetic "did this policyholder have a claim in the next 12
    months" outcome using a hazard model. The hazard correlates with the
    same factors that drive the risk score, but the mapping is nonlinear
    and noisy — so we're not grading our own homework.
    """
    # Per-factor log-odds contributions, hand-picked from loose actuarial priors
    dr_map = {"clean": -1.6, "minor": -0.1, "major": 0.9, "DUI": 1.7}
    cr_map = {"excellent": -0.9, "good": -0.3, "fair": 0.3, "poor": 0.9}
    vt_map = {"sedan": -0.3, "truck": 0.0, "SUV": 0.1, "sports": 0.6}

    log_odds = (
        -2.1
        + df["driving_record"].map(dr_map)
        + df["credit_tier"].map(cr_map)
        + df["vehicle_type"].map(vt_map)
        + 0.06 * np.maximum(0, 22 - df["age"])          # young driver
        + 0.03 * np.maximum(0, df["age"] - 68)          # elderly driver
        + 0.25 * df["prior_claims"]
        + 0.00004 * (df["annual_mileage"] - 12000)
        + 0.04 * np.maximum(0, 3 - df["years_licensed"])
        + 0.015 * np.maximum(0, 2026 - df["vehicle_year"] - 10)
    )
    # A bit of unobserved heterogeneity — the Bayesian "unknown factors" term
    log_odds += RNG.normal(0, 0.35, size=len(df))

    prob = 1 / (1 + np.exp(-log_odds))
    claim = (RNG.uniform(size=len(df)) < prob).astype(int)
    return prob, claim


def decile_lift(y_true, score):
    """Decile-level lift: how concentrated are actual claims by predicted score."""
    df = pd.DataFrame({"y": y_true, "s": score})
    df["decile"] = pd.qcut(df["s"], 10, labels=False, duplicates="drop")
    base = df["y"].mean()
    grp = df.groupby("decile")["y"].mean()
    return (grp / base).iloc[::-1].reset_index(drop=True)  # decile 10 first


def main():
    scored = pd.read_csv(os.path.join(BASE_DIR, "data", "scored_portfolio.csv"))

    # --- Synthesize claim outcomes ---
    true_prob, claim = synthesize_outcomes(scored)
    scored["claim_12mo"] = claim

    # --- Rule-based score as a probability proxy (0-1 via min-max) ---
    rule_prob = (scored["risk_score"] - scored["risk_score"].min()) / (
        scored["risk_score"].max() - scored["risk_score"].min()
    )

    # --- Logistic regression on the same features ---
    feat = pd.get_dummies(
        scored[[
            "age", "driving_record", "credit_tier", "vehicle_type",
            "vehicle_year", "years_licensed", "annual_mileage", "prior_claims",
        ]],
        columns=["driving_record", "credit_tier", "vehicle_type"],
        drop_first=True,
    )
    X_train, X_test, y_train, y_test, rule_train, rule_test = train_test_split(
        feat, claim, rule_prob, test_size=0.30, random_state=11, stratify=claim
    )
    scaler = StandardScaler()
    Xs_train = scaler.fit_transform(X_train)
    Xs_test = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=500, C=1.0)
    lr.fit(Xs_train, y_train)
    lr_prob_test = lr.predict_proba(Xs_test)[:, 1]

    auc_rule = roc_auc_score(y_test, rule_test)
    auc_lr = roc_auc_score(y_test, lr_prob_test)
    brier_rule = brier_score_loss(y_test, rule_test)
    brier_lr = brier_score_loss(y_test, lr_prob_test)

    # --- Chart 1: ROC comparison ---
    fpr_r, tpr_r, _ = roc_curve(y_test, rule_test)
    fpr_l, tpr_l, _ = roc_curve(y_test, lr_prob_test)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr_r, tpr_r, lw=2.3, label=f"Rule-based scorecard  AUC={auc_rule:.3f}")
    ax.plot(fpr_l, tpr_l, lw=2.3, label=f"Logistic regression   AUC={auc_lr:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC — scorecard vs. logistic regression", fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "roc_comparison.png"), dpi=150)
    plt.close()

    # --- Chart 2: Calibration plot ---
    frac_r, mean_r = calibration_curve(y_test, rule_test, n_bins=10, strategy="quantile")
    frac_l, mean_l = calibration_curve(y_test, lr_prob_test, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Perfect calibration")
    ax.plot(mean_r, frac_r, "o-", lw=2, label=f"Scorecard  Brier={brier_rule:.3f}")
    ax.plot(mean_l, frac_l, "s-", lw=2, label=f"Logit       Brier={brier_lr:.3f}")
    ax.set_xlabel("Predicted probability of claim")
    ax.set_ylabel("Observed claim rate")
    ax.set_title("Calibration — are predicted probabilities honest?", fontweight="bold")
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "calibration_plot.png"), dpi=150)
    plt.close()

    # --- Chart 3: Decile lift chart ---
    lift_r = decile_lift(y_test.values, rule_test.values)
    lift_l = decile_lift(y_test.values, lr_prob_test)
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(lift_r))
    w = 0.38
    ax.bar(x - w/2, lift_r, w, label="Scorecard", color="#3498db")
    ax.bar(x + w/2, lift_l, w, label="Logistic",  color="#e67e22")
    ax.axhline(1.0, color="k", lw=1, ls="--", alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"D{10-i}" for i in x])
    ax.set_ylabel("Lift vs. base rate")
    ax.set_xlabel("Predicted risk decile (D10 = highest)")
    ax.set_title("Decile lift — does the score concentrate risk correctly?", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "decile_lift.png"), dpi=150)
    plt.close()

    # --- Chart 4: Observed claim rate by rule-based tier ---
    tier_order = ["Very Low", "Low", "Medium", "High", "Very High"]
    tier_rate = (
        scored.groupby("risk_tier")["claim_12mo"].mean().reindex(tier_order) * 100
    )
    tier_expected = (
        scored.groupby("risk_tier")
        .apply(lambda d: rule_prob.loc[d.index].mean())
        .reindex(tier_order) * 100
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(tier_order))
    w = 0.38
    ax.bar(x - w/2, tier_expected, w, label="Scorecard-implied", color="#95a5a6")
    ax.bar(x + w/2, tier_rate,     w, label="Observed (12mo synth)", color="#e74c3c")
    for i, v in enumerate(tier_rate):
        ax.text(i + w/2, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(tier_order)
    ax.set_ylabel("Claim rate (%)")
    ax.set_title("Backtest — tier-level claim rate, predicted vs. observed", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "tier_backtest.png"), dpi=150)
    plt.close()

    # --- Console summary ---
    print("=" * 60)
    print("  BACKTEST — rule-based scorecard vs. logistic regression")
    print("=" * 60)
    print(f"  n test        : {len(y_test):,}")
    print(f"  base rate     : {y_test.mean()*100:.2f}%")
    print()
    print(f"  Scorecard AUC : {auc_rule:.3f}   Brier : {brier_rule:.3f}")
    print(f"  Logit     AUC : {auc_lr:.3f}   Brier : {brier_lr:.3f}")
    print()
    print("  Tier-level observed claim rate")
    for t, r, e in zip(tier_order, tier_rate, tier_expected):
        print(f"    {t:<10}  observed {r:5.1f}%   scorecard-implied {e:5.1f}%")
    print()
    print(f"  Charts written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
