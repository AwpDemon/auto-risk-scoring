# Auto Insurance Risk Model

I'm part of Gamma Iota Sigma at UGA, which is the insurance/risk management fraternity. A lot of what we hear about in meetings is underwriting — how insurers decide what premium to charge someone based on their risk profile. I wanted to actually build a version of that, not just hear it described.

So this is a simplified auto insurance risk scoring engine. It takes a driver profile — age, driving record, credit tier, prior claims, vehicle type, annual mileage, years licensed — and runs it through a weighted scoring function to produce a 0–100 composite risk score, then maps that score to one of five tiers (Very Low through Very High) with a corresponding premium multiplier. The weights themselves came from reading about how actuaries generally think about these factors, plus some educated guessing. Driving record gets the most weight (25%), then prior claims (18%), credit (15%), age (12%), annual mileage (10%), years licensed (7%), vehicle type (8%), and vehicle age (5%). Total adds to 100%.

The data is synthetic — `generate_data.py` makes 10,000 synthetic policyholders with realistic-ish distributions. `risk_model.py` is the scoring engine. `analyze_portfolio.py` runs the model across the portfolio and produces the charts in `screenshots/`.

![Risk Tier Distribution](screenshots/tier_distribution.png)

![Factor Importance](screenshots/factor_importance.png)

Running it yourself: `pip install -r requirements.txt`, then `python generate_data.py && python risk_model.py && python analyze_portfolio.py`.

Biggest thing I took away from building it: the premium you pay isn't one number — it's a weighted sum of factors, and a single change (a DUI, a new sports car) can shift you two tiers at once because several factors are correlated.
