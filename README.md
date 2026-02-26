# Auto Insurance Risk Scoring Model

A Python-based actuarial risk scoring engine that evaluates auto insurance applicants across eight weighted factors, assigns composite risk scores (1--100), segments policyholders into five underwriting tiers, and calculates premium multipliers.

Built as a portfolio demonstration of insurance analytics and risk classification methodology.

## Methodology

### Risk Factors & Weights

| Factor | Weight | Rationale |
|--------|--------|-----------|
| Driving Record | 25% | Strongest predictor of future claims |
| Prior Claims | 18% | Direct loss history indicator |
| Credit Tier | 15% | Actuarially correlated with claim frequency |
| Age | 12% | Young/elderly drivers have higher loss ratios |
| Annual Mileage | 10% | Exposure-based -- more miles = more risk |
| Vehicle Type | 8% | Sports cars cost more to repair and are driven faster |
| Years Licensed | 7% | Experience reduces accident probability |
| Vehicle Age | 5% | Older vehicles lack modern safety features |

Each factor produces a sub-score (0--100). The composite risk score is the weighted average of all sub-scores.

### Tier Classification

| Tier | Score Range | Premium Multiplier | Description |
|------|------------|-------------------|-------------|
| Very Low | 0--19 | 0.80x | Preferred risk -- best rates |
| Low | 20--31 | 0.95x | Standard preferred |
| Medium | 32--44 | 1.10x | Standard risk |
| High | 45--59 | 1.55x | Substandard -- surcharge applied |
| Very High | 60--100 | 2.50x | High risk -- significant surcharge |

Base annual premium: **$1,450** (national average baseline).

## Usage

```bash
# 1. Generate synthetic policyholder data (3,200 records)
python generate_data.py

# 2. Score the portfolio and output tier assignments
python risk_model.py

# 3. Generate visualization charts
python analyze_portfolio.py
```

### Requirements

- Python 3.10+
- pandas, numpy, matplotlib, seaborn

```bash
pip install pandas numpy matplotlib seaborn
```

## Sample Output

```
============================================================
  AUTO INSURANCE RISK SCORING — PORTFOLIO SUMMARY
============================================================

  Policyholders scored : 3,200
  Mean risk score      : 32.8
  Median risk score    : 30.4
  Std deviation        : 11.0

  TIER DISTRIBUTION
  --------------------------------------------------------
  Tier           Count       %   Avg Score   Avg Premium
  --------------------------------------------------------
  Very Low         234    7.3%       17.9  $   1,160.00
  Low            1,569   49.0%       26.3  $   1,377.50
  Medium           940   29.4%       37.4  $   1,595.00
  High             379   11.8%       51.0  $   2,247.50
  Very High         78    2.4%       65.4  $   3,625.00
  --------------------------------------------------------

  Total portfolio premium : $  5,066,590.00
```

## Visualizations

### Risk Tier Distribution
![Tier Distribution](screenshots/tier_distribution.png)

### Composite Risk Score Distribution
![Score Histogram](screenshots/score_histogram.png)

### Risk Factor Weights
![Factor Importance](screenshots/factor_importance.png)

### Estimated Annual Premium by Tier
![Premium Distribution](screenshots/premium_distribution.png)

## Project Structure

```
auto-risk-scoring/
├── README.md
├── generate_data.py       # Synthetic data generator (3,200 policyholders)
├── risk_model.py          # Weighted scoring engine & tier classification
├── analyze_portfolio.py   # Portfolio visualization suite
├── data/
│   ├── policyholders.csv      # Raw policyholder attributes
│   └── scored_portfolio.csv   # Scored output with tiers & premiums
└── screenshots/
    ├── tier_distribution.png
    ├── score_histogram.png
    ├── factor_importance.png
    └── premium_distribution.png
```

## Author

**Ali Askari** -- [github.com/awpdemon](https://github.com/awpdemon)
