# Model card: auto insurance risk scorecard

> **All data is synthetic.** Policyholders come from `generate_data.py` and the "claims" are drawn from a
> separate simulated hazard model in `validate_model.py`. Every metric below measures agreement with
> that simulation, **not** real-world claim experience. This is a learning project, not a rating plan.

| | |
|---|---|
| Model | Hand-weighted 8-factor scorecard → 0-100 risk score → 5 tiers → premium multiplier (0.80x-2.50x) |
| Code | `risk_model.py` (engine), `validate_model.py` (backtest), `model_card_metrics.py` (numbers in this card) |
| Owner | Ali Askari (solo project) |
| Version | Weights as committed in `risk_model.py` (`WEIGHTS`, `TIER_THRESHOLDS`); card written 2026-10-10 |
| Reproduce | `pip install -r requirements.txt && python generate_data.py && python risk_model.py && python validate_model.py && python model_card_metrics.py` |

## 1. Intended use

- **Intended:** teaching and portfolio use. It shows how a transparent factor-based scorecard ranks risk,
  how to backtest it against a fitted model, and why ranking (discrimination) and probability accuracy
  (calibration) are separate problems.
- **Not intended:** pricing, underwriting, or any decision about a real person. The weights are
  educated guesses from general actuarial reading, not fitted to loss data. There is no rate filing,
  no actuarial sign-off, and no real data behind them.
- **Users:** students, interviewers, anyone learning scorecard and model-validation concepts.

## 2. How it works

Each factor maps to a 0-100 sub-score, and the composite is a weighted average:

| Factor | Weight | Direction |
|---|---|---|
| Driving record (clean / minor / major / DUI) | 25% | worse record → higher |
| Prior claims | 18% | 30 points per claim, capped at 100 |
| Credit tier | 15% | poorer credit → higher |
| Age | 12% | U-shaped: young and 75+ highest |
| Annual mileage | 10% | more miles → higher |
| Vehicle type | 8% | sports car highest |
| Years licensed | 7% | fewer years → higher |
| Vehicle age | 5% | older vehicle → higher |

Tiers are Very Low < 20 ≤ Low < 32 ≤ Medium < 45 ≤ High < 60 ≤ Very High, with multipliers
0.80 / 0.95 / 1.10 / 1.55 / 2.50 on a $1,450 base premium. Gender and ZIP code are generated in the
data but **not used** by the model.

## 3. Data

| | |
|---|---|
| Policyholders | 3,200 synthetic records (`generate_data.py`, seed 42). Age ~ N(42, 14) clipped to 16-85; driving record and vehicle type correlated with age; prior claims Poisson by driving record |
| Outcome | 12-month claim indicator from a **different** hazard model (`validate_model.py`, seed 7): different functional form plus N(0, 0.35) unobserved noise on the log-odds, so the scorecard is not graded against its own formula |
| Split | 70/30 stratified (`random_state=11`): 2,240 train / 960 test; test base rate **11.15%** |
| What the logistic regression sees | The same 8 inputs (one-hot categoricals, standardized), fit on train |

The outcome model shares the scorecard's *factor directions* by design, so good AUC here only shows the
scorecard is consistent with the simulation's assumptions. It does not show those assumptions are true.

## 4. Metrics (held-out test split, n = 960)

Produced by `python model_card_metrics.py` → `docs/model_card_metrics.json`. 95% intervals are from 1,000
paired bootstrap resamples of the test rows. ECE = expected calibration error (10 equal-count bins).

| Model | AUC (95% CI) | Brier (95% CI) | ECE | Mean predicted |
|---|---|---|---|---|
| Scorecard, min-max scaled (as shipped) | **0.827** (0.783-0.869) | 0.117 (0.109-0.125) | 0.189 | 30.1% |
| Scorecard + Platt scaling | 0.827 (0.783-0.869) | 0.077 (0.065-0.090) | 0.027 | 11.6% |
| Scorecard + isotonic regression | 0.824 (0.781-0.866) | **0.077** (0.065-0.090) | **0.017** | 11.8% |
| Logistic regression (fit on train) | **0.831** (0.786-0.876) | 0.074 (0.061-0.086) | 0.019 | 11.4% |

Observed base rate: 11.15%. The AUC gap (logit minus scorecard) has a 95% CI of **-0.017 to +0.027**,
so the two rank risk equally well within sampling error.

**Findings**
1. **Ranking is good; the raw probabilities are not.** The min-max-scaled score averages 30% predicted vs
   an 11% observed rate (ECE 0.189), because min-max scaling knows nothing about the base rate.
2. **Recalibration fixes it without touching the weights.** A one-parameter Platt fit or an isotonic
   map, trained on the training split, brings Brier from 0.117 to 0.077 and ECE from 0.189 to 0.017-0.027,
   close to the logit. In a real setting you would keep the scorecard for explainability and put a
   calibration layer on top.

![Recalibration](screenshots/recalibration.png)

**Tier backtest (test split)**

| Tier | n | Observed claim rate | Scorecard-implied | After isotonic |
|---|---|---|---|---|
| Very Low | 77 | 1.3% | 7.9% | 1.3% |
| Low | 472 | 3.4% | 20.1% | 4.2% |
| Medium | 269 | 11.5% | 37.2% | 11.2% |
| High | 117 | 34.2% | 58.0% | 38.6% |
| Very High | 25 | 76.0% | 78.8% | 68.2% |

Observed rates rise monotonically across tiers. Very High has only 25 test policies, so its rate is noisy.
(The README's tier chart uses all 3,200 policies: 1.7 / 4.0 / 11.1 / 35.1 / 65.4%.)

## 5. Fairness considerations

The scorecard uses **age** and **credit tier** directly. Both are common auto rating factors, and both
are sensitive:

- **Credit-based insurance scores** correlate with income and race in real populations. Several US states
  restrict or prohibit credit in auto rating (California, for example). A real rating plan would need a
  state-by-state review and an explanation for adverse-action notices.
- **Age** loads heavily on young drivers by design. In the test split, 46.8% of drivers aged 16-24 land in
  High/Very High vs 10.9% of 25-64s, which matches their simulated claim rate (23.4% vs 9.8%).
- **Gender and ZIP code** are not model inputs. ZIP code in particular is a known proxy for protected
  characteristics, which is one reason it was left out.

Slice metrics on the test split (`slices_test` in the JSON; predicted = isotonic-calibrated):

| Slice | n | % High/Very High | Observed claim rate | Predicted | AUC within group |
|---|---|---|---|---|---|
| Female | 483 | 16.4% | 12.4% | 12.8% | 0.849 |
| Male | 477 | 13.2% | 9.9% | 10.8% | 0.798 |
| Age 16-24 | 111 | 46.8% | 23.4% | 28.9% | 0.832 |
| Age 25-64 | 799 | 10.9% | 9.8% | 9.6% | 0.822 |
| Age 65+ | 50 | 6.0% | 6.0% | 8.6% | 0.865 |
| Credit excellent | 174 | 7.5% | 5.7% | 7.1% | 0.864 |
| Credit good | 354 | 9.9% | 6.8% | 8.9% | 0.811 |
| Credit fair | 288 | 18.1% | 13.5% | 14.3% | 0.766 |
| Credit poor | 144 | 29.2% | 23.6% | 19.5% | 0.821 |

How to read this honestly:
- **Gender is generated independently of every other variable**, so any female/male gap here is sampling
  noise (for % High/Very High, a two-proportion test gives z ≈ 1.4, not significant). On real data this
  slice could show proxy effects; this synthetic data cannot.
- Calibration within slices is reasonable except **credit-poor** (under-predicted 19.5% vs 23.6%) and
  **age 16-24** (over-predicted 28.9% vs 23.4%). Small slices (65+, n = 50) have wide uncertainty.
- Because the simulated outcome itself depends on credit and age, the scorecard "agreeing" with it says
  nothing about whether using those factors is fair. That is a policy and legal question, not a metric.

## 6. Limitations

- **Synthetic data and a synthetic outcome.** No real exposure, losses, severity, or claim development.
  The model predicts claim *occurrence* only; real pricing models frequency **and** severity (for example
  a Poisson-Gamma or Tweedie GLM) with exposure offsets.
- **Hand-set weights.** They are not estimated, so there are no standard errors and no significance tests.
- **One simulated world.** Results depend on the generator's seeds and assumptions. A different hazard
  model would change every number.
- **Premium multipliers** are illustrative and not derived from expected loss costs.
- **No temporal validation.** A random split, not out-of-time.

## 7. If this were used for real: monitoring and governance

Mapped loosely to the NIST AI RMF functions:
- **Govern:** a named model owner, change control on `WEIGHTS`/`TIER_THRESHOLDS`, a state-by-state
  regulatory review of every rating factor, and a documented adverse-action explanation per factor.
- **Map:** document the intended population, excluded uses, and the protected-class proxies above.
- **Measure:** quarterly actual-vs-expected claim rates by tier and by slice; calibration (Brier/ECE)
  after the isotonic layer; population stability index (PSI) of the score distribution against the
  training baseline (investigate above 0.25).
- **Manage:** refit the calibration layer when A/E drifts outside a tolerance band, re-validate the
  weights annually on real loss data, and keep a rollback to the previous version.

## 8. Next steps

Fit a frequency/severity GLM on a real public dataset (for example the French motor TPL dataset,
freMTPL2) and compare it with this scorecard. That is the planned follow-up project.
