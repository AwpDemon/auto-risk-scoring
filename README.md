# Auto Insurance Risk Model

[![model](https://github.com/AwpDemon/insurance-risk-model/actions/workflows/model.yml/badge.svg)](https://github.com/AwpDemon/insurance-risk-model/actions/workflows/model.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![python](https://img.shields.io/badge/python-3.11-blue)

> **Synthetic data.** All 3,200 policyholders and their claim outcomes are simulated (`generate_data.py`,
> `validate_model.py`). The metrics measure agreement with a simulated claims process, not real losses.
> See **[MODEL_CARD.md](MODEL_CARD.md)** for intended use, metrics with confidence intervals, fairness
> slices, and limitations.

**Highlights**
- Hand-tuned actuarial scorecard scores 3,200 synthetic policyholders into 5 risk tiers with corresponding premium multipliers (0.80×–2.50×).
- Backtest vs. logistic regression on synthesized 12-month claim outcomes: **scorecard AUC 0.83, logit AUC 0.83** — comparable ranking performance.
- Calibration finding: scorecard is a ranker, not a probability source (**Brier 0.117 vs logit's 0.074**). An isotonic calibration layer fit on the training split brings the scorecard to **Brier 0.077** (ECE 0.189 → 0.017) without changing its weights.
- Tier backtest is monotonic — observed claim rate rises **2% → 4% → 11% → 35% → 65%** across Very Low → Very High.

I'm part of Gamma Iota Sigma at UGA, which is the insurance/risk management fraternity. A lot of what we hear about in meetings is underwriting — how insurers decide what premium to charge someone based on their risk profile. I wanted to actually build a version of that, not just hear it described.

So this is a simplified auto insurance risk scoring engine. It takes a driver profile — age, driving record, credit tier, prior claims, vehicle type, annual mileage, years licensed — and runs it through a weighted scoring function to produce a 0–100 composite risk score, then maps that score to one of five tiers (Very Low through Very High) with a corresponding premium multiplier. The weights themselves came from reading about how actuaries generally think about these factors, plus some educated guessing. Driving record gets the most weight (25%), then prior claims (18%), credit (15%), age (12%), annual mileage (10%), years licensed (7%), vehicle type (8%), and vehicle age (5%). Total adds to 100%.

The data is synthetic — `generate_data.py` makes 3,200 synthetic policyholders with realistic-ish distributions. `risk_model.py` is the scoring engine. `analyze_portfolio.py` runs the model across the portfolio and produces the charts in `screenshots/`.

![Risk tier distribution](screenshots/tier_distribution.png)

![Factor importance](screenshots/factor_importance.png)

The follow-up question anyone paying actual premiums would ask is: does the scorecard actually predict who has a claim? `validate_model.py` backtests it. I synthesized a 12-month claim outcome using a separate hazard model (different functional form, added unobserved noise, so it's not grading its own homework), then compared the rule-based scorecard against a logistic regression fit on the same features.

![ROC — scorecard vs logistic regression](screenshots/roc_comparison.png)

The scorecard gets AUC 0.83 against the logit's 0.83 — essentially tied on ranking. That's the encouraging result: you can hand-tune a set of actuarial weights and get discrimination comparable to a model that saw the labels. What the scorecard *doesn't* get is calibration.

![Calibration plot](screenshots/calibration_plot.png)

The logit (Brier ~0.07) produces probabilities that match observed rates; the scorecard (Brier ~0.12) systematically over-predicts risk — the min-max normalization used to turn a 1-100 score into a probability doesn't know the base rate is ~11%. The scorecard ranks correctly but its "probabilities" are cosmetic. For a real pricing pipeline you'd keep the scorecard for communicability and overlay an isotonic calibration step on top. `model_card_metrics.py` does exactly that (fit on the training split, scored on the test split): Brier drops from 0.117 to 0.077 and ECE from 0.189 to 0.017, while AUC stays at 0.82-0.83.

![Recalibration](screenshots/recalibration.png)

![Tier-level backtest](screenshots/tier_backtest.png)

The backtest at tier level is what I'd actually show an underwriter: observed claim rate climbs monotonically from ~2% in Very Low to ~65% in Very High, which is what you want. The scorecard-implied column is the same over-prediction bias — ordering right, level wrong.

Running it (Python 3.12, pinned dependencies):

```bash
pip install -r requirements-dev.txt
python generate_data.py && python risk_model.py && python analyze_portfolio.py
python validate_model.py          # AUC/Brier backtest and charts
python model_card_metrics.py      # bootstrap CIs, recalibration, fairness slices -> docs/model_card_metrics.json
python -m pytest tests            # 12 tests, including a check that the model-card numbers reproduce
```

Biggest thing I took away from building it: a weighted-sum scorecard is surprisingly competitive on ranking, but calibrating probabilities is a separate problem from getting the rank order right. That's a distinction I hadn't appreciated until I plotted the two side by side.
