# Auto Risk Scoring

After doing the insurance analytics project, I wanted to try building the actual scoring side — how do insurance companies decide what risk tier to put a customer in?

This is a simplified risk scoring model that takes driver data (age, driving history, vehicle type, claims history) and assigns a risk tier. Not production-grade, but it helped me understand the math behind underwriting decisions.

## How it works

- `generate_data.py` — creates synthetic driver profiles (since I obviously don't have real customer data)
- `risk_model.py` — the scoring engine. Weighs factors like age, claims history, and vehicle type to produce a risk score and tier (low/medium/high)
- `analyze_portfolio.py` — runs the model across a portfolio and generates summary stats
- `screenshots/` — sample output

## What I was trying to learn

- How weighted scoring models work in insurance
- How different risk factors interact (young driver + sports car = very different score than young driver + sedan)
- Basic portfolio analysis — what does the distribution of risk tiers look like across a customer base?

## To run

```bash
python generate_data.py    # creates sample data
python risk_model.py       # scores each profile
python analyze_portfolio.py # summary stats + charts
```

## Context

Built this alongside my GIS (Gamma Iota Sigma) membership at UGA. The fraternity focuses on insurance/risk management, and I wanted hands-on experience to go with the speaker events and workshops.
