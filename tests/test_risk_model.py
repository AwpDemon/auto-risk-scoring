import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import risk_model  # noqa: E402
from risk_model import TIER_THRESHOLDS, WEIGHTS, assign_tier, compute_risk  # noqa: E402

BEST = {"driving_record": "clean", "age": 50, "credit_tier": "excellent", "prior_claims": 0,
        "vehicle_type": "sedan", "vehicle_year": 2025, "years_licensed": 30, "annual_mileage": 5000}
WORST = {"driving_record": "DUI", "age": 18, "credit_tier": "poor", "prior_claims": 5,
         "vehicle_type": "sports", "vehicle_year": 2005, "years_licensed": 1, "annual_mileage": 40000}


def test_weights_sum_to_one():
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)


def test_tiers_are_contiguous_and_cover_0_to_100():
    assert TIER_THRESHOLDS[0][0] == 0
    assert TIER_THRESHOLDS[-1][1] > 100
    for (_, hi, _, _), (lo, _, _, _) in zip(TIER_THRESHOLDS, TIER_THRESHOLDS[1:]):
        assert hi == lo


def test_premium_multipliers_increase_with_risk():
    mults = [m for *_, m in TIER_THRESHOLDS]
    assert mults == sorted(mults)
    assert mults[0] == 0.80 and mults[-1] == 2.50


def test_tier_boundaries():
    assert assign_tier(19.9) == ("Very Low", 0.80)
    assert assign_tier(20.0) == ("Low", 0.95)
    assert assign_tier(60.0) == ("Very High", 2.50)


def test_score_bounds_and_ordering():
    best, worst = compute_risk(BEST), compute_risk(WORST)
    assert 1 <= best < worst <= 100
    assert assign_tier(best)[0] == "Very Low"
    assert assign_tier(worst)[0] == "Very High"


@pytest.mark.parametrize("factor,low,high", [
    ("driving_record", "clean", "DUI"),
    ("credit_tier", "excellent", "poor"),
    ("prior_claims", 0, 3),
    ("annual_mileage", 5000, 30000),
])
def test_each_factor_moves_score_in_the_right_direction(factor, low, high):
    a, b = dict(BEST), dict(BEST)
    a[factor], b[factor] = low, high
    assert compute_risk(a) < compute_risk(b)


def test_model_card_numbers_reproduce():
    """MODEL_CARD.md quotes these test-split numbers; fail loudly if they drift."""
    import model_card_metrics as mcm
    from sklearn.metrics import brier_score_loss, roc_auc_score

    scored, y_tr, y_te, r_tr, r_te, lr_te, _ = mcm.build_backtest()
    assert len(scored) == 3200 and len(y_te) == 960
    assert round(float(np.mean(y_te)) * 100, 2) == 11.15
    assert round(roc_auc_score(y_te, r_te), 3) == 0.827
    assert round(brier_score_loss(y_te, r_te), 3) == 0.117
    assert round(roc_auc_score(y_te, lr_te), 3) == 0.831
    assert round(brier_score_loss(y_te, lr_te), 3) == 0.074


def test_committed_metrics_json_matches_card():
    with open(os.path.join(ROOT, "docs", "model_card_metrics.json"), encoding="utf-8") as f:
        m = json.load(f)["metrics_test"]
    assert m["scorecard_platt"]["brier"] == 0.077
    assert m["scorecard_isotonic"]["brier"] == 0.077
    assert m["logit"]["auc"] == 0.831


def test_scored_portfolio_matches_engine():
    import pandas as pd
    df = pd.read_csv(os.path.join(ROOT, "data", "scored_portfolio.csv"))
    sample = df.sample(50, random_state=0)
    for _, row in sample.iterrows():
        assert compute_risk(row) == row["risk_score"]
        assert assign_tier(row["risk_score"])[0] == row["risk_tier"]
    assert risk_model.BASE_ANNUAL_PREMIUM == 1450
