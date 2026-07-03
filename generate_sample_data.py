"""
generate_sample_data.py

The original dataset (data.gov.in, "Agriculture Crop Production in India 2001-2014")
is distributed via a Google Drive link and is too large / access-restricted to fetch
automatically in this environment. This script generates a synthetic dataset that
mirrors the real schema and realistic value ranges, so the rest of the pipeline
(preprocessing, training, evaluation) runs end-to-end out of the box.

To use the REAL dataset instead:
  1. Download it from the link in README.md
  2. Save it as data/crop_production.csv with the same column names
  3. Delete/skip this script - train.py will use whatever CSV is in data/
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

STATES = ["Punjab", "Uttar Pradesh", "Maharashtra", "West Bengal", "Bihar",
          "Andhra Pradesh", "Karnataka", "Tamil Nadu", "Gujarat", "Madhya Pradesh"]
CROPS = {
    "Rice": ("Kharif", 2.2, 0.6),
    "Wheat": ("Rabi", 3.0, 0.5),
    "Maize": ("Kharif", 2.5, 0.7),
    "Sugarcane": ("Whole Year", 70.0, 8.0),
    "Cotton": ("Kharif", 0.4, 0.15),
    "Groundnut": ("Kharif", 1.2, 0.4),
    "Soyabean": ("Kharif", 1.1, 0.3),
    "Bajra": ("Kharif", 1.0, 0.3),
}
SEASONS = {"Rice": "Kharif", "Wheat": "Rabi", "Maize": "Kharif", "Sugarcane": "Whole Year",
           "Cotton": "Kharif", "Groundnut": "Kharif", "Soyabean": "Kharif", "Bajra": "Kharif"}

rows = []
for year in range(2001, 2015):
    for state in STATES:
        # each state grows a random subset of crops each year
        n_crops = RNG.integers(4, 8)
        chosen = RNG.choice(list(CROPS.keys()), size=n_crops, replace=False)
        for crop in chosen:
            season, base_yield, yield_std = CROPS[crop]
            area = RNG.uniform(500, 50000)  # hectares
            rainfall = RNG.normal(1100, 250)  # mm, affects yield
            rainfall = max(rainfall, 200)
            # yield responds positively to rainfall up to a point, then flattens/drops
            rainfall_factor = 1 + 0.15 * np.tanh((rainfall - 900) / 400)
            trend_factor = 1 + 0.01 * (year - 2001)  # slow tech/yield improvement over years
            noise = RNG.normal(1, yield_std / base_yield * 0.3)
            yield_t_per_ha = max(base_yield * rainfall_factor * trend_factor * noise, 0.1)
            production = area * yield_t_per_ha
            cost_per_ha = RNG.uniform(15000, 60000)

            rows.append({
                "State": state,
                "Crop": crop,
                "Season": season,
                "Year": year,
                "Area_Hectares": round(area, 1),
                "Rainfall_mm": round(rainfall, 1),
                "Cost_Per_Hectare_INR": round(cost_per_ha, 1),
                "Yield_Tonnes_Per_Hectare": round(yield_t_per_ha, 3),
                "Production_Tonnes": round(production, 1),
            })

df = pd.DataFrame(rows)
df.to_csv("data/crop_production.csv", index=False)
print(f"Generated {len(df)} rows -> data/crop_production.csv")
print(df.head())
