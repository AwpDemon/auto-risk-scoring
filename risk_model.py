"""
risk_model.py — Auto Insurance Risk Scoring Engine
Applies weighted actuarial factors to calculate composite risk scores,
segment policyholders into tiers, and assign premium multipliers.
"""

import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(__file__)

# ============================================================
# FACTOR WEIGHTS & SCORING TABLES
# Each factor maps to a 0-100 sub-score; composite is weighted avg
# ============================================================

WEIGHTS = {
    "driving_record": 0.25,
    "age":            0.12,
    "credit_tier":    0.15,
    "prior_claims":   0.18,
    "vehicle_type":   0.08,
    "vehicle_age":    0.05,
    "years_licensed":  0.07,
    "annual_mileage": 0.10,
}

DRIVING_SCORES = {"clean": 15, "minor": 50, "major": 75, "DUI": 95}
CREDIT_SCORES  = {"excellent": 10, "good": 35, "fair": 65, "poor": 90}
VEHICLE_SCORES = {"sedan": 20, "truck": 35, "SUV": 40, "sports": 75}

TIER_THRESHOLDS = [
    (0,  20, "Very Low",  0.80),
    (20, 32, "Low",       0.95),
    (32, 45, "Medium",    1.10),
    (45, 60, "High",      1.55),
    (60, 101, "Very High", 2.50),
]

BASE_ANNUAL_PREMIUM = 1_450  # national average baseline


def score_age(age):
    """Young and elderly drivers carry higher risk."""
    if age < 20:   return 90
    if age < 25:   return 70
    if age < 30:   return 45
    if age < 45:   return 20
    if age < 65:   return 25
    if age < 75:   return 50
    return 70


def score_claims(n):
    return min(int(n * 30), 100)


def score_vehicle_age(year):
    age = 2026 - year
    if age <= 2:  return 20
    if age <= 5:  return 35
    if age <= 10: return 50
    return 70


def score_years_licensed(yrs):
    if yrs < 2:  return 85
    if yrs < 5:  return 60
    if yrs < 10: return 40
    return 15


def score_mileage(miles):
    if miles < 7500:  return 15
    if miles < 12000: return 30
    if miles < 18000: return 50
    if miles < 25000: return 70
    return 85


def compute_risk(row):
    """Return composite risk score (1-100) for a single policyholder."""
    sub = {
        "driving_record": DRIVING_SCORES[row["driving_record"]],
        "age":            score_age(row["age"]),
        "credit_tier":    CREDIT_SCORES[row["credit_tier"]],
        "prior_claims":   score_claims(row["prior_claims"]),
        "vehicle_type":   VEHICLE_SCORES[row["vehicle_type"]],
        "vehicle_age":    score_vehicle_age(row["vehicle_year"]),
        "years_licensed":  score_years_licensed(row["years_licensed"]),
        "annual_mileage": score_mileage(row["annual_mileage"]),
    }
    composite = sum(WEIGHTS[k] * sub[k] for k in WEIGHTS)
    return round(np.clip(composite, 1, 100), 1)


def assign_tier(score):
    for lo, hi, label, mult in TIER_THRESHOLDS:
        if lo <= score < hi:
            return label, mult
    return "Very High", 2.50


def main():
    src = os.path.join(BASE_DIR, "data", "policyholders.csv")
    df = pd.read_csv(src)

    df["risk_score"] = df.apply(compute_risk, axis=1)
    tier_data = df["risk_score"].apply(assign_tier)
    df["risk_tier"] = tier_data.apply(lambda x: x[0])
    df["premium_multiplier"] = tier_data.apply(lambda x: x[1])
    df["est_annual_premium"] = (BASE_ANNUAL_PREMIUM * df["premium_multiplier"]).round(2)

    out = os.path.join(BASE_DIR, "data", "scored_portfolio.csv")
    df.to_csv(out, index=False)

    # --- Summary ---
    print("=" * 60)
    print("  AUTO INSURANCE RISK SCORING — PORTFOLIO SUMMARY")
    print("=" * 60)
    print(f"\n  Policyholders scored : {len(df):,}")
    print(f"  Mean risk score      : {df['risk_score'].mean():.1f}")
    print(f"  Median risk score    : {df['risk_score'].median():.1f}")
    print(f"  Std deviation        : {df['risk_score'].std():.1f}\n")

    tier_summary = (
        df.groupby("risk_tier")
        .agg(
            count=("policy_id", "count"),
            avg_score=("risk_score", "mean"),
            avg_premium=("est_annual_premium", "mean"),
        )
        .reindex(["Very Low", "Low", "Medium", "High", "Very High"])
    )
    tier_summary["pct"] = (tier_summary["count"] / len(df) * 100).round(1)

    print("  TIER DISTRIBUTION")
    print("  " + "-" * 56)
    print(f"  {'Tier':<12} {'Count':>7} {'%':>7} {'Avg Score':>11} {'Avg Premium':>13}")
    print("  " + "-" * 56)
    for tier, row in tier_summary.iterrows():
        print(
            f"  {tier:<12} {int(row['count']):>7,} {row['pct']:>6.1f}%"
            f" {row['avg_score']:>10.1f}  ${row['avg_premium']:>11,.2f}"
        )
    print("  " + "-" * 56)

    total_premium = df["est_annual_premium"].sum()
    print(f"\n  Total portfolio premium : ${total_premium:>14,.2f}")
    print(f"  Output saved to        : {out}\n")


if __name__ == "__main__":
    main()
