"""
generate_data.py — Synthetic Policyholder Data Generator
Generates realistic auto insurance policyholder records for risk modeling.
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)
N = 3200

# --- Age distribution (skewed toward 25-55 working adults) ---
age = np.clip(np.random.normal(42, 14, N).astype(int), 16, 85)

# --- Gender ---
gender = np.random.choice(["M", "F"], N, p=[0.52, 0.48])

# --- Driving record (correlated with age) ---
def assign_driving_record(age):
    if age < 25:
        return np.random.choice(
            ["clean", "minor", "major", "DUI"], p=[0.45, 0.30, 0.15, 0.10]
        )
    elif age < 40:
        return np.random.choice(
            ["clean", "minor", "major", "DUI"], p=[0.60, 0.25, 0.10, 0.05]
        )
    else:
        return np.random.choice(
            ["clean", "minor", "major", "DUI"], p=[0.70, 0.20, 0.07, 0.03]
        )

driving_record = np.array([assign_driving_record(a) for a in age])

# --- Vehicle type (correlated with age) ---
def assign_vehicle(age):
    if age < 30:
        return np.random.choice(
            ["sedan", "SUV", "sports", "truck"], p=[0.35, 0.20, 0.30, 0.15]
        )
    else:
        return np.random.choice(
            ["sedan", "SUV", "sports", "truck"], p=[0.35, 0.30, 0.10, 0.25]
        )

vehicle_type = np.array([assign_vehicle(a) for a in age])

# --- Vehicle year (newer vehicles more common) ---
vehicle_year = np.clip(
    np.random.normal(2019, 5, N).astype(int), 2000, 2026
)

# --- Zip code (sample of US zips representing urban/suburban/rural) ---
zip_codes = [
    "10001", "90210", "60614", "77001", "85001",  # urban
    "30301", "02101", "98101", "33101", "75201",  # metro
    "43001", "52001", "67001", "83001", "59001",  # rural
]
zip_code = np.random.choice(zip_codes, N)

# --- Credit tier ---
credit_tier = np.random.choice(
    ["excellent", "good", "fair", "poor"], N, p=[0.20, 0.35, 0.30, 0.15]
)

# --- Years licensed (correlated with age) ---
years_licensed = np.clip((age - 16 + np.random.normal(0, 2, N)).astype(int), 0, 60)

# --- Annual mileage ---
annual_mileage = np.clip(
    np.random.normal(13500, 5000, N).astype(int), 2000, 45000
)

# --- Prior claims (Poisson, rate varies by driving record) ---
claim_rates = {"clean": 0.3, "minor": 0.8, "major": 1.5, "DUI": 2.2}
prior_claims = np.array([
    np.random.poisson(claim_rates[dr]) for dr in driving_record
])

# --- Build dataframe ---
df = pd.DataFrame({
    "policy_id": [f"POL-{i:05d}" for i in range(1, N + 1)],
    "age": age,
    "gender": gender,
    "driving_record": driving_record,
    "vehicle_type": vehicle_type,
    "vehicle_year": vehicle_year,
    "zip_code": zip_code,
    "credit_tier": credit_tier,
    "years_licensed": years_licensed,
    "annual_mileage": annual_mileage,
    "prior_claims": prior_claims,
})

out_path = os.path.join(os.path.dirname(__file__), "data", "policyholders.csv")
df.to_csv(out_path, index=False)
print(f"Generated {len(df):,} policyholder records -> {out_path}")
print(f"\nSample:\n{df.head(10).to_string(index=False)}")
