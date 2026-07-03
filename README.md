# Crop Production Prediction in India 🌾

Predicts crop production (in tonnes) across Indian states using historical
agriculture data — area under cultivation, rainfall, cultivation cost, crop
type, season, and state.

## Problem Statement

India's agriculture sector supports over a billion people, and better
forecasts of crop production help with supply planning, pricing, and
resource allocation. This project builds a regression model that predicts
crop production from measurable inputs (land area, rainfall, cost, crop
type, and location).

## Dataset

Real source: [data.gov.in — Agriculture Crop Production in India, 2001–2014](https://drive.google.com/file/d/1zfqvs8-mAO6E0JpgvhBdueNx8Th03pUp/view?usp=sharing)

This repo ships with a **synthetic dataset** (`src/generate_sample_data.py`)
that mirrors the real schema and realistic value ranges, since the original
is only distributed as a Drive link. To use the real data, download it,
save it as `data/crop_production.csv` with matching column names, and skip
the generation script.

| Column | Type | Description |
|---|---|---|
| State | string | State where crop is grown |
| Crop | string | Crop name |
| Season | string | Kharif / Rabi / Whole Year |
| Year | int | 2001–2014 |
| Area_Hectares | float | Area under cultivation |
| Rainfall_mm | float | Regional rainfall |
| Cost_Per_Hectare_INR | float | Cultivation cost |
| Yield_Tonnes_Per_Hectare | float | Yield (derived) |
| Production_Tonnes | float | **Target** — total production |

## Approach

1. **Preprocessing**: one-hot encode categoricals (State, Crop, Season),
   standardize numeric features (Year, Area, Rainfall, Cost).
2. **Model**: `RandomForestRegressor` (300 trees) inside an sklearn
   `Pipeline`, trained on an 80/20 train/test split.
3. **Evaluation**: MAE, RMSE, R² on held-out test data.

## Results

| Metric | Value |
|---|---|
| MAE | ~19,400 tonnes |
| RMSE | ~60,000 tonnes |
| R² | ~0.99 |

![Actual vs Predicted](outputs/actual_vs_predicted.png)
![Feature Importance](outputs/feature_importance.png)

(Numbers are on the bundled synthetic data — re-run on the real dataset for
production numbers, which will show more noise than this synthetic set.)

## Project Structure

```
crop-production-prediction/
├── data/                        # CSV data (generated or real)
├── src/
│   ├── generate_sample_data.py  # synthetic data generator
│   └── train.py                 # preprocessing + training + evaluation
├── outputs/                     # metrics.json, plots, saved model
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
python src/generate_sample_data.py   # or supply your own data/crop_production.csv
python src/train.py
```

Outputs (`metrics.json`, plots, `model.joblib`) are written to `outputs/`.

## Learnings

- Rainfall and area under cultivation are the strongest predictors of
  production, more than year-over-year technology trend.
- One-hot encoding + tree ensembles handle mixed categorical/numeric
  agricultural data well without heavy feature engineering.
- Synthetic-but-realistic data generation is a practical way to build and
  test a full pipeline before the real dataset is available.

## Next Steps

- Swap in the real data.gov.in dataset and re-validate metrics.
- Add cross-validation and hyperparameter tuning (e.g. `GridSearchCV`).
- Try gradient boosting (XGBoost/LightGBM) as a stronger baseline.
