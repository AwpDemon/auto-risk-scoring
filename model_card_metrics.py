"""
model_card_metrics.py: reproduce every number quoted in MODEL_CARD.md.

Runs the same synthetic-outcome backtest as validate_model.py (same seeds, same
70/30 split) and adds what a model card needs:
  - 95% bootstrap confidence intervals for AUC and Brier
  - recalibration of the scorecard (Platt and isotonic, fit on the train split)
  - tier-level claim rates on the held-out test split
  - slice metrics by gender (not a model input), age band and credit tier

Writes docs/model_card_metrics.json and screenshots/recalibration.png.
Prerequisite: python generate_data.py && python risk_model.py
"""

import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import validate_model  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TIER_ORDER = ["Very Low", "Low", "Medium", "High", "Very High"]
N_BOOT = 1000


def build_backtest():
    """Recreate validate_model.main()'s data, split and logit exactly."""
    scored = pd.read_csv(os.path.join(BASE_DIR, "data", "scored_portfolio.csv"))
    validate_model.RNG = np.random.default_rng(7)  # same draw as validate_model.py
    _, claim = validate_model.synthesize_outcomes(scored)
    scored["claim_12mo"] = claim

    rule_prob = (scored["risk_score"] - scored["risk_score"].min()) / (
        scored["risk_score"].max() - scored["risk_score"].min()
    )
    feat = pd.get_dummies(
        scored[["age", "driving_record", "credit_tier", "vehicle_type",
                "vehicle_year", "years_licensed", "annual_mileage", "prior_claims"]],
        columns=["driving_record", "credit_tier", "vehicle_type"],
        drop_first=True,
    )
    idx = np.arange(len(scored))
    X_tr, X_te, y_tr, y_te, r_tr, r_te, i_tr, i_te = train_test_split(
        feat, claim, rule_prob, idx, test_size=0.30, random_state=11, stratify=claim
    )
    scaler = StandardScaler()
    lr = LogisticRegression(max_iter=500, C=1.0).fit(scaler.fit_transform(X_tr), y_tr)
    lr_te = lr.predict_proba(scaler.transform(X_te))[:, 1]
    return scored, np.asarray(y_tr), np.asarray(y_te), np.asarray(r_tr), np.asarray(r_te), lr_te, i_te


def bootstrap_ci(y, preds: dict, seed=2026):
    """Paired bootstrap over test rows: CIs for each model and the AUC gap."""
    rng = np.random.default_rng(seed)
    n = len(y)
    out = {k: {"auc": [], "brier": []} for k in preds}
    gap = []
    for _ in range(N_BOOT):
        s = rng.integers(0, n, n)
        if y[s].min() == y[s].max():
            continue
        aucs = {}
        for k, p in preds.items():
            aucs[k] = roc_auc_score(y[s], p[s])
            out[k]["auc"].append(aucs[k])
            out[k]["brier"].append(brier_score_loss(y[s], p[s]))
        gap.append(aucs["logit"] - aucs["scorecard_raw"])
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {k: {m: ci(v) for m, v in d.items()} for k, d in out.items()}, ci(gap)


def ece(y, p, bins=10):
    """Expected calibration error with equal-count bins."""
    df = pd.DataFrame({"y": y, "p": p})
    df["b"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False)
    g = df.groupby("b").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((g["n"] / len(df) * (g["y"] - g["p"]).abs()).sum())


def slice_table(test_df, col, order=None):
    rows = []
    groups = order or sorted(test_df[col].unique())
    for g in groups:
        d = test_df[test_df[col] == g]
        if d.empty:
            continue
        auc = roc_auc_score(d["y"], d["score"]) if d["y"].nunique() == 2 else None
        rows.append({
            "group": str(g),
            "n": int(len(d)),
            "mean_score": round(float(d["score"].mean()), 1),
            "pct_high_or_very_high": round(float(d["risk_tier"].isin(["High", "Very High"]).mean() * 100), 1),
            "observed_claim_rate_pct": round(float(d["y"].mean() * 100), 1),
            "predicted_claim_rate_pct": round(float(d["p_iso"].mean() * 100), 1),
            "auc_within_group": round(float(auc), 3) if auc is not None else None,
        })
    return rows


def main():
    scored, y_tr, y_te, r_tr, r_te, lr_te, i_te = build_backtest()

    # Recalibration fit on TRAIN scorecard scores, evaluated on TEST.
    platt = LogisticRegression().fit(r_tr.reshape(-1, 1), y_tr)
    platt_te = platt.predict_proba(r_te.reshape(-1, 1))[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(r_tr, y_tr)
    iso_te = iso.predict(r_te)

    preds = {"scorecard_raw": r_te, "scorecard_platt": platt_te,
             "scorecard_isotonic": iso_te, "logit": lr_te}
    point = {k: {"auc": round(float(roc_auc_score(y_te, p)), 3),
                 "brier": round(float(brier_score_loss(y_te, p)), 3),
                 "ece": round(ece(y_te, p), 3),
                 "mean_predicted_pct": round(float(np.mean(p) * 100), 1)}
             for k, p in preds.items()}
    cis, gap_ci = bootstrap_ci(y_te, preds)

    test_df = scored.iloc[i_te].copy()
    test_df["y"] = y_te
    test_df["score"] = test_df["risk_score"]
    test_df["p_iso"] = iso_te
    test_df["age_band"] = pd.cut(test_df["age"], [0, 24, 64, 200], labels=["16-24", "25-64", "65+"])

    tiers = []
    for t in TIER_ORDER:
        d = test_df[test_df["risk_tier"] == t]
        tiers.append({"tier": t, "n": int(len(d)),
                      "observed_claim_rate_pct": round(float(d["y"].mean() * 100), 1),
                      "scorecard_implied_pct": round(float(r_te[test_df["risk_tier"].values == t].mean() * 100), 1),
                      "isotonic_pct": round(float(d["p_iso"].mean() * 100), 1)})

    report = {
        "data": {"policyholders": int(len(scored)), "test_rows": int(len(y_te)),
                 "train_rows": int(len(y_tr)), "test_base_rate_pct": round(float(y_te.mean() * 100), 2)},
        "metrics_test": point,
        "bootstrap_95ci_test": {"n_resamples": N_BOOT, **cis},
        "auc_gap_logit_minus_scorecard_95ci": gap_ci,
        "tiers_test": tiers,
        "slices_test": {
            "gender_not_a_model_input": slice_table(test_df, "gender", ["F", "M"]),
            "age_band": slice_table(test_df, "age_band", ["16-24", "25-64", "65+"]),
            "credit_tier": slice_table(test_df, "credit_tier", ["excellent", "good", "fair", "poor"]),
        },
    }
    os.makedirs(os.path.join(BASE_DIR, "docs"), exist_ok=True)
    out = os.path.join(BASE_DIR, "docs", "model_card_metrics.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Reliability diagram: raw vs recalibrated scorecard vs logit (test split).
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Perfect calibration")
    for key, label, marker in [("scorecard_raw", "Scorecard (min-max)", "o"),
                               ("scorecard_isotonic", "Scorecard + isotonic", "^"),
                               ("logit", "Logistic regression", "s")]:
        frac, mean = calibration_curve(y_te, preds[key], n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker + "-", lw=2,
                label=f"{label}  Brier={point[key]['brier']:.3f}  ECE={point[key]['ece']:.3f}")
    ax.set_xlabel("Predicted probability of claim")
    ax.set_ylabel("Observed claim rate (synthetic outcomes)")
    ax.set_title("Recalibrating the scorecard (test split, n=960)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(BASE_DIR, "screenshots", "recalibration.png"), dpi=150)
    plt.close()

    print(json.dumps({"metrics_test": point, "auc_gap_95ci": gap_ci}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
